"""Phase 3B (v18): Clean Pure-2D Geodesic Multi-View AttachNet (`mv2d_geo`).

100% geometric (0% intensity), 100% pure FOR-wood weights.
Reads geodesic-pruned `cache_mv_v18/{split}/{tid}.npz` (`mv` (6, 7, L, 48)) and
trains `MV2DAttachNet(in_ch=7, width=112)` directly without 1D `geo_prof` shortcutting:
  - Res2DLight trunk + symmetric `(L+R, L*R, amax, std)` pooling across U & 6 views
  - Width=112 Multi-Scale Dilated ResUNet + 2-layer BiGRU + dual prob / sub-cm `dz` heads
  - Fast batched `B=2` flip TTA inside multi-scale `(0.96, 1.0, 1.04)` inference

Usage:
  e:\\coda\\.venv\\Scripts\\python.exe src/whorl_mv2d_v7.py cv --split 5f --save-test --tag mv2d_geo_fi --epochs 50 --steps 25 --bs 8 --seeds 3 --seed0 10 --se-weight 0.25 --sigma-fi 0.022 --sigma-se 0.020 --upper-prob 0.25
  e:\\coda\\.venv\\Scripts\\python.exe src/whorl_mv2d_v7.py cv --split grp --tag mv2d_geo_fi --epochs 50 --steps 25 --bs 8 --seeds 3 --seed0 10 --se-weight 0.25 --sigma-fi 0.022 --sigma-se 0.020 --upper-prob 0.25
"""
import os

os.environ["PYTHONWARNINGS"] = "ignore"

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

torch.backends.cudnn.benchmark = False

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
import evalcv as E
import stem_diam as SD
import whorl_mv2d_v3 as MV3
import whorl_mv2d_v6 as MV6


def load_geo_mv_trees(split: str, refs=None):
    """Load geodesic-pruned multi-view tensors without 1D geo_prof shortcut."""
    trees = {}
    for f in sorted((ROOT / "cache_mv_v18" / split).glob("*.npz")):
        tid = f.stem
        if SD.source_of(tid) not in ("FI", "SE"):
            continue
        d = np.load(f)
        Z = np.sort(refs.get(tid, np.zeros(0))) if refs is not None else np.zeros(0)
        trees[tid] = dict(
            mv=d["mv"],
            zb=d["zb"].astype(np.float32),
            H=float(d["H"]),
            Z=Z.astype(np.float32),
        )
    return trees


@torch.no_grad()
def predict_mv2d_v7(net, tree, mu, sd, dev):
    """Batched 2x flip TTA over 3 vertical scale factors (0.96, 1.00, 1.04)."""
    net.eval()
    raw = tree["mv"].astype(np.float32)
    normed = (raw - mu[None, :, None, None]) / sd[None, :, None, None]
    x_seq = torch.from_numpy(np.transpose(normed, (2, 0, 1, 3))).to(dev)
    p_seq = torch.from_numpy(MV6.pos1d_capped(tree["zb"], tree["H"])).unsqueeze(0).to(dev)
    L = x_seq.shape[0]
    acc_p = np.zeros(L, dtype=np.float64)
    acc_dz = np.zeros(L, dtype=np.float64)
    n_tta = 0

    for sf in (0.96, 1.0, 1.04):
        Ls = max(16, int(round(L * sf)))
        if Ls == L:
            xs = x_seq.unsqueeze(0)
            ps = p_seq
        else:
            V, C, U = x_seq.shape[1], x_seq.shape[2], x_seq.shape[3]
            xf = x_seq.permute(1, 2, 3, 0).reshape(1, V * C * U, L)
            xs = F.interpolate(xf, size=Ls, mode="linear", align_corners=False).reshape(1, V, C, U, Ls).permute(0, 4, 1, 2, 3)
            ps = F.interpolate(p_seq, size=Ls, mode="linear", align_corners=False).clone()
            ps[:, 1, :] = torch.clamp(ps[:, 1, :] * sf, 0.35, 4.0)
            ps[:, 2, :] = torch.clamp(ps[:, 2, :] * sf, 0.10, 1.5)

        pad = (4 - Ls % 4) % 4
        x_in = F.pad(xs, (0, 0, 0, 0, 0, 0, 0, pad)) if pad else xs
        p_in = F.pad(ps, (0, pad)) if pad else ps

        xb_pair = torch.cat([x_in, torch.flip(x_in, dims=(-1,))], dim=0).bfloat16()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, dz = net(xb_pair, p_in.expand(2, -1, -1))
            pr = torch.sigmoid(lg)[:, :Ls].mean(dim=0, keepdim=True)
            dz_m = (dz[:, :Ls] / sf).mean(dim=0, keepdim=True)
        if Ls != L:
            pr = F.interpolate(pr.unsqueeze(1), size=L, mode="linear", align_corners=False).squeeze(1)
            dz_m = F.interpolate(dz_m.unsqueeze(1), size=L, mode="linear", align_corners=False).squeeze(1)
        acc_p += pr[0].float().cpu().numpy() * 2.0
        acc_dz += dz_m[0].float().cpu().numpy() * 2.0
        n_tta += 2

    return (acc_p / n_tta).astype(np.float32), (acc_dz / n_tta).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cv"])
    ap.add_argument("--split", choices=["5f", "grp"], default="5f")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed0", type=int, default=10)
    ap.add_argument("--se-weight", type=float, default=0.25)
    ap.add_argument("--sigma-fi", type=float, default=0.022)
    ap.add_argument("--sigma-se", type=float, default=0.020)
    ap.add_argument("--upper-prob", type=float, default=0.25)
    ap.add_argument("--save-test", action="store_true")
    ap.add_argument("--tag", default="mv2d_geo_fi")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (ROOT / "preds").mkdir(exist_ok=True)
    t0 = time.time()

    b = pd.read_csv(DATA / "train" / "branch_references.csv")
    b["TreeID"] = b["TreeID"].astype(str)
    refs = {k: g["Z"].values for k, g in b.groupby("TreeID")}

    trees = load_geo_mv_trees("train", refs)
    ids = sorted(trees)
    mu, sd = MV3.compute_norm_stats(trees, ids)

    if a.split == "5f":
        fold = E.grids()["fold"]
        folds_map = {f: [i for i in ids if fold[i] == f] for f in range(5)}
    else:
        folds_map = MV3.paired_grp_splits(ids)

    test_trees = load_geo_mv_trees("test") if a.save_test else None
    te_ids_all = sorted(test_trees) if test_trees is not None else []
    ps_te = {i: np.zeros(len(test_trees[i]["zb"]), dtype=np.float64) for i in te_ids_all} if test_trees is not None else None
    dz_te = {i: np.zeros(len(test_trees[i]["zb"]), dtype=np.float64) for i in te_ids_all} if test_trees is not None else None
    n_te_models = len(folds_map) * a.seeds

    oof = {}
    oof_dz = {}
    for f_k, te_ids in sorted(folds_map.items()):
        te_set = set(te_ids)
        tr_ids = [i for i in ids if i not in te_set]
        gdata = MV6.prepare_gpu_mv6(trees, tr_ids, mu, sd, a.sigma_fi, a.sigma_se, dev)
        ps = {i: np.zeros(len(trees[i]["zb"]), dtype=np.float32) for i in te_ids}
        dzs = {i: np.zeros(len(trees[i]["zb"]), dtype=np.float32) for i in te_ids}
        for s in range(a.seed0, a.seed0 + a.seeds):
            net = MV6.train_mv2d_v6(
                gdata, a.epochs, dev, seed=s + 100 * f_k,
                steps_per_epoch=a.steps, bs=a.bs, se_weight=a.se_weight,
                upper_prob=a.upper_prob,
            )
            for i in te_ids:
                p_i, d_i = predict_mv2d_v7(net, trees[i], mu, sd, dev)
                ps[i] += p_i / a.seeds
                dzs[i] += d_i / a.seeds
            if ps_te is not None:
                for i in te_ids_all:
                    p_t, d_t = predict_mv2d_v7(net, test_trees[i], mu, sd, dev)
                    ps_te[i] += p_t / n_te_models
                    dz_te[i] += d_t / n_te_models
        del gdata
        torch.cuda.empty_cache()
        oof.update(ps)
        oof_dz.update(dzs)
        print(f"[{a.tag}] {a.split} fold {f_k+1}/{len(folds_map)} ({len(te_ids)} te) {time.time()-t0:.1f}s", flush=True)

    suf = "_grp" if (a.split == "grp" and not a.tag.endswith("_grp")) else ""
    out_p = ROOT / "preds" / f"oof_{a.tag}{suf}.npz"
    out_dz = ROOT / "preds" / f"oof_dz_{a.tag}{suf}.npz"
    np.savez_compressed(out_p, **{k: v.astype(np.float32) for k, v in oof.items()})
    np.savez_compressed(out_dz, **{k: v.astype(np.float32) for k, v in oof_dz.items()})
    print(f"Saved {out_p} & {out_dz} ({len(oof)} trees) in {time.time()-t0:.1f}s", flush=True)
    MV3.eval_solo_and_bias(oof, trees, refs)
    MV6._eval_mae_and_dz(oof, oof_dz, trees, refs)

    if ps_te is not None:
        te_p = ROOT / "preds" / f"test_heat_{a.tag}.npz"
        te_dz = ROOT / "preds" / f"test_dz_{a.tag}.npz"
        np.savez_compressed(te_p, **{k: v.astype(np.float32) for k, v in ps_te.items()})
        np.savez_compressed(te_dz, **{k: v.astype(np.float32) for k, v in dz_te.items()})
        print(f"Saved 5-fold bagged {te_p} & {te_dz} ({len(ps_te)} trees) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
