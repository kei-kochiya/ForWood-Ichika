"""Phase 4A (v17): Top-Masked 0%-Intensity 1D Deep Ensemble with Bark-Attachment Profiles (`cnn1d_att_tm`).

Loads pure 100% geometric features on 1-cm grid for TLS trees (`FI` & `SE`):
- `cache2` geometry (`0..58`, zero intensity col 59, zero raw pos cols 60..61) + `[stem_r*10, rel, log10(n_points)/7]`
- `cache6` 36-sector relief pooled channels (`65..78`, 14 cols)
- `cache6_rc` re-centered stem geometry + relief (`0..58` + `65..78`, 73 cols)
- `wood3d_prof` 2.5 cm PCA wood/linear/radial/pitch profiles (`12` cols)
- NEW `attach_prof` 3D branch-ray bark-attachment Hough + azimuth-consensus + stub profiles (`18` cols)
- Separate upper-capped positional tensor `pos1d_capped`

Trains 2 backbones (`UNetAttn1D` + `UNetBiGRU1D`, 3 seeds each = 6 models) with:
- Exact top-masked BCE + 0.15 Masked Soft-Dice loss (`zb <= max_gt_z + 0.08`)
- Sharper Gaussians (`sigma_fi=0.022`, `sigma_se=0.020`), FI-strong sampling (`se_weight=0.30`)
- Zero Z-scale blur on FI (`f=1.0`), mild `0.72..1.18x` on SE, `25%` upper-crown crop bias

Usage:
  python src/whorl_1d_v17.py cv --split 5f --save-test --tag cnn1d_att_tm --epochs 50 --se-weight 0.30 --sigma-fi 0.022 --sigma-se 0.020
  python src/whorl_1d_v17.py cv --split grp --tag cnn1d_att_tm --epochs 50 --se-weight 0.30 --sigma-fi 0.022 --sigma-se 0.020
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
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cudnn.benchmark = False

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
import evalcv as E
import stem_diam as SD
import whorl_1d_v16 as W16
import whorl_mv2d_v3 as MV3

CROP = W16.CROP


def _align_prof(zb, p_zb, M):
    if len(p_zb) == len(zb) and np.max(np.abs(p_zb - zb)) <= 1e-4:
        return M.astype(np.float32)
    return np.column_stack([np.interp(zb, p_zb, M[:, j]) for j in range(M.shape[1])]).astype(np.float32)


def load_1d_att_trees(split: str, refs=None):
    w3d = dict(np.load(ROOT / "preds" / f"wood3d_prof_{split}.npz"))
    att = dict(np.load(ROOT / "preds" / f"attach_prof_{split}.npz"))
    trees = {}
    geo_c2_idx = list(range(59)) + [62, 63, 64]
    for f in sorted((ROOT / "cache6" / split).glob("*.npz")):
        tid = f.stem
        if SD.source_of(tid) not in ("FI", "SE"):
            continue
        d6 = np.load(f)
        d6r = np.load(ROOT / "cache6_rc" / split / f"{tid}.npz")
        zb = d6["zb"].astype(np.float32)
        X6 = d6["X"].astype(np.float32)
        X6r = d6r["X"].astype(np.float32)
        W_al = _align_prof(zb, w3d[f"{tid}_zb"], w3d[f"{tid}_W"].astype(np.float32))
        A_al = _align_prof(zb, att[f"{tid}_zb"], att[f"{tid}_A"].astype(np.float32))
        X_geo = np.hstack([X6[:, geo_c2_idx], X6[:, 65:], X6r[:, :59], X6r[:, 65:], W_al, A_al]).astype(np.float32)
        Z = np.sort(refs.get(tid, np.zeros(0))) if refs is not None else np.zeros(0)
        trees[tid] = dict(X=X_geo, zb=zb, H=float(d6["H"]), Z=Z.astype(np.float32))
    return trees


@torch.no_grad()
def batches_gpu_1d_v17(gdata, sample_probs, bs, upper_prob, dev):
    N, Lmax, C = gdata["N"], gdata["Lmax"], gdata["C"]
    lens = gdata["lens"]
    idx = torch.multinomial(sample_probs, bs, replacement=True)
    is_se_b = gdata["is_se_dev"][idx]

    # Zero Z-scale blur on FI (f=1.0); 0.72..1.18x on SE
    u_sc = torch.rand(bs, device=dev)
    f = torch.where(is_se_b, 0.72 + 0.46 * u_sc, torch.ones_like(u_sc))

    lens_f = lens[idx].float()
    max_lbl = torch.minimum(lens_f - 1.0, gdata["max_gt_idx"][idx] + 20.0)
    span = CROP / f
    max_s = torch.clamp(max_lbl - span, min=0.0)

    lo_up = torch.minimum(0.45 * gdata["max_gt_idx"][idx], max_s)
    r_pos = torch.rand(bs, device=dev)
    use_up = torch.rand(bs, device=dev) < upper_prob
    s0 = torch.where(use_up, lo_up + r_pos * (max_s - lo_up), r_pos * max_s)

    ar = torch.arange(CROP, device=dev, dtype=torch.float32)[None, :]
    u = s0[:, None] + ar / f[:, None]
    zb = gdata["z0"][idx][:, None] + u * gdata["binw"]
    valid = ((u <= (lens_f[:, None] - 1.0)) & (zb <= (gdata["z_max_gt"][idx][:, None] + 0.08))).float()

    u_c = torch.clamp(u, min=0.0, max=float(Lmax - 1))
    i0 = torch.minimum(u_c.long(), torch.clamp(lens[idx][:, None] - 2, min=0))
    i1 = torch.clamp(i0 + 1, max=Lmax - 1)
    w_ = u_c - i0.float()

    b_idx = idx[:, None]
    X_t = gdata["X"]
    xb = (X_t[b_idx, i0] * (1.0 - w_[:, :, None]) + X_t[b_idx, i1] * w_[:, :, None]).transpose(1, 2).contiguous()
    if torch.rand(1, device=dev).item() < 0.8:
        xb = xb * (1.0 + 0.04 * torch.randn(bs, C, 1, device=dev))
        xb = xb + (0.04 * torch.randn_like(xb))

    P_t = gdata["P"]
    pb = (P_t[b_idx, i0] * (1.0 - w_[:, :, None]) + P_t[b_idx, i1] * w_[:, :, None]).transpose(1, 2).clone()
    pb[:, 0, :] = torch.clamp(pb[:, 0, :], 0.0, 0.68)
    pb[:, 1, :] = torch.clamp(pb[:, 1, :] * f[:, None], 0.35, 4.0)
    pb[:, 2, :] = torch.clamp(pb[:, 2, :] * f[:, None], 0.10, 1.5)

    Z_sub = gdata["Z"][idx]
    dist = torch.abs(zb[:, :, None] - Z_sub[:, None, :]) * f[:, None, None] / gdata["sig"][idx][:, None, None]
    y_tgt = torch.exp(-0.5 * (dist ** 2)).amax(dim=-1) * valid
    return xb, pb, y_tgt, valid


def train_1d_v17(arch: str, gdata, epochs: int, dev, seed: int, steps_per_epoch: int, bs: int, se_weight: float, upper_prob: float):
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_se = int(gdata["is_se"].sum())
    n_fi = int((~gdata["is_se"]).sum())
    w_se = se_weight / max(n_se, 1)
    w_fi = (1.0 - se_weight) / max(n_fi, 1)
    probs = torch.tensor([w_se if s else w_fi for s in gdata["is_se"]], dtype=torch.float32, device=dev)

    cls = W16.UNetAttn1D if arch == "attn" else W16.UNetBiGRU1D
    net = cls(in_ch=gdata["C"], pos_ch=3, width=128).to(dev)
    ema = cls(in_ch=gdata["C"], pos_ch=3, width=128).to(dev)
    ema.load_state_dict(net.state_dict())
    ema.requires_grad_(False)

    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2.5e-3, total_steps=epochs * steps_per_epoch, pct_start=0.1)

    for _ in range(epochs):
        net.train()
        for _ in range(steps_per_epoch):
            xb, pb, yb, vb = batches_gpu_1d_v17(gdata, probs, bs, upper_prob=upper_prob, dev=dev)
            w = (1.0 + 3.0 * (yb > 0.3).float()) * vb
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = net(xb, pb)
                loss_bce = (F.binary_cross_entropy_with_logits(logits.float(), yb, reduction="none") * w).sum() / w.sum().clamp_min(1.0)
                p_m = torch.sigmoid(logits.float()) * vb
                y_m = yb.float() * vb
                loss_dice = 1.0 - (2.0 * (p_m * y_m).sum() + 1e-4) / (p_m.sum() + y_m.sum() + 1e-4)
                loss = loss_bce + 0.15 * loss_dice
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), net.parameters()):
                    pe.mul_(0.995).add_(p, alpha=0.005)
                for be, b in zip(ema.buffers(), net.buffers()):
                    be.copy_(b)
    return ema


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cv"])
    ap.add_argument("--split", choices=["5f", "grp"], default="5f")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--se-weight", type=float, default=0.30)
    ap.add_argument("--sigma-fi", type=float, default=0.022)
    ap.add_argument("--sigma-se", type=float, default=0.020)
    ap.add_argument("--upper-prob", type=float, default=0.25)
    ap.add_argument("--save-test", action="store_true")
    ap.add_argument("--tag", default="cnn1d_att_tm")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (ROOT / "preds").mkdir(exist_ok=True)
    t0 = time.time()

    b = pd.read_csv(DATA / "train" / "branch_references.csv")
    b["TreeID"] = b["TreeID"].astype(str)
    refs = {k: g["Z"].values for k, g in b.groupby("TreeID")}

    trees = load_1d_att_trees("train", refs)
    ids = sorted(trees)
    mu, sd = W16.compute_norm_stats(trees, ids)
    models_spec = [("attn", 0), ("attn", 1), ("attn", 2), ("gru", 3), ("gru", 4), ("gru", 5)]

    folds_map = (
        {f: [i for i in ids if E.grids()["fold"][i] == f] for f in range(5)}
        if a.split == "5f"
        else MV3.paired_grp_splits(ids)
    )
    test_trees = load_1d_att_trees("test") if a.save_test else None
    te_ids_all = sorted(test_trees) if test_trees is not None else []
    ps_te = {i: np.zeros(len(test_trees[i]["zb"]), dtype=np.float64) for i in te_ids_all} if test_trees is not None else None
    n_te_models = len(folds_map) * len(models_spec)

    oof = {}
    for f_k, te_ids in sorted(folds_map.items()):
        te_set = set(te_ids)
        tr_ids = [i for i in ids if i not in te_set]
        gdata = W16.prepare_gpu_1d(trees, tr_ids, mu, sd, a.sigma_fi, a.sigma_se, dev)
        ps = {i: np.zeros(len(trees[i]["zb"]), dtype=np.float32) for i in te_ids}
        for arch, s in models_spec:
            net = train_1d_v17(arch, gdata, a.epochs, dev, seed=s + 100 * f_k, steps_per_epoch=a.steps, bs=a.bs, se_weight=a.se_weight, upper_prob=a.upper_prob)
            for i in te_ids:
                ps[i] += W16.predict_1d(net, trees[i], mu, sd, dev) / len(models_spec)
            if ps_te is not None:
                for i in te_ids_all:
                    ps_te[i] += W16.predict_1d(net, test_trees[i], mu, sd, dev) / n_te_models
        del gdata
        torch.cuda.empty_cache()
        oof.update(ps)
        print(f"[{a.tag}] {a.split} fold {f_k+1}/{len(folds_map)} ({len(te_ids)} te) {time.time()-t0:.1f}s", flush=True)

    out_name = f"oof_{a.tag}_grp.npz" if (a.split == "grp" and not a.tag.endswith("_grp")) else f"oof_{a.tag}.npz"
    out_p = ROOT / "preds" / out_name
    np.savez_compressed(out_p, **{k: v.astype(np.float32) for k, v in oof.items()})
    print(f"Saved {out_p} ({len(oof)} trees) in {time.time()-t0:.1f}s", flush=True)
    MV3.eval_solo_and_bias(oof, trees, refs)

    if ps_te is not None:
        te_p = ROOT / "preds" / f"test_heat_{a.tag}.npz"
        np.savez_compressed(te_p, **{k: v.astype(np.float32) for k, v in ps_te.items()})
        print(f"Saved 5-fold bagged {te_p} ({len(ps_te)} trees) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
