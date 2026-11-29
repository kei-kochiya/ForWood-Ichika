"""MV2DNetV4: Vertical-Scale-Jittered & Upper-Crown-Biased 6-View Geometry+3D Detector.

Upgrades over whorl_mv2d_v3:
1. Per-species Z-scale augmentation (`FI: 0.85..1.15x`, `SE: 0.60..1.20x`) with consistent scaling
   of height-positional channels (`H - zb`, `H/25`) and output-space Gaussian target width `sigma`
   so tall SE trees (`18-22 m`) explicitly teach young test SE whorl spacing (`6-13 m`).
2. Upper-crown crop bias (`30%` of batches sampled from `z >= 0.45*H`) boosting thin upper-crown
   detection (targeting SE top-of-crown blackouts and upper FI recall).
3. SE-balanced sampling (`se_weight = 0.75`) + direct 5-fold bagged test export (`--save-test`)
   during `5f` CV so test predictions align 1-to-1 with 5f OOF without extra training.

Usage:
  e:\\coda\\.venv\\Scripts\\python.exe src/whorl_mv2d_v4.py cv --split 5f  --save-test --tag mv2d_tls4_ms
  e:\\coda\\.venv\\Scripts\\python.exe src/whorl_mv2d_v4.py cv --split grp --tag mv2d_tls4_ms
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
import whorl_mv2d_v3 as MV3

CROP = MV3.CROP


def prepare_gpu_mv4(trees, ids, mu, sd, sigma_fi, sigma_se, dev):
    gdata = MV3.prepare_gpu_mv(trees, ids, mu, sd, sigma_fi, sigma_se, dev)
    gdata["is_se_dev"] = torch.from_numpy(gdata["is_se"]).to(dev)
    return gdata


@torch.no_grad()
def batches_gpu_mv4(gdata, sample_probs, bs, upper_prob, dev):
    N, Lmax = gdata["N"], gdata["Lmax"]
    lens = gdata["lens"]
    idx = torch.multinomial(sample_probs, bs, replacement=True)
    is_se_b = gdata["is_se_dev"][idx]

    # Per-species Z-scale jitter: SE simulates 0.60x..1.20x height/spacing; FI 0.85x..1.15x
    u_sc = torch.rand(bs, device=dev)
    f = torch.where(is_se_b, 0.60 + 0.60 * u_sc, 0.85 + 0.30 * u_sc)

    lens_f = lens[idx].float()
    span = CROP / f
    max_s = torch.clamp(lens_f - 1.0 - span, min=0.0)

    # 30% of crops focus on upper half (z >= 0.45*H) to sharpen top-of-crown whorls
    lo_up = torch.minimum(0.45 * lens_f, max_s)
    r_pos = torch.rand(bs, device=dev)
    use_up = torch.rand(bs, device=dev) < upper_prob
    s0_rand = r_pos * max_s
    s0_up = lo_up + r_pos * (max_s - lo_up)
    s0 = torch.where(use_up, s0_up, s0_rand)

    ar = torch.arange(CROP, device=dev, dtype=torch.float32)[None, :]
    u = s0[:, None] + ar / f[:, None]
    valid = (u <= (lens_f[:, None] - 1.0)).float()
    u_c = torch.clamp(u, min=0.0, max=float(Lmax - 1))
    i0 = torch.minimum(u_c.long(), torch.clamp(lens[idx][:, None] - 2, min=0))
    i1 = torch.clamp(i0 + 1, max=Lmax - 1)
    w_ = u_c - i0.float()

    MV_t = gdata["MV"]
    b_idx = idx[:, None]
    mv0 = MV_t[b_idx, i0].bfloat16()
    mv1 = MV_t[b_idx, i1].bfloat16()
    w_bf = w_.bfloat16()[:, :, None, None, None]
    xb = mv0 * (1.0 - w_bf) + mv1 * w_bf

    # Random view cyclic permutation + horizontal L/R mirror
    V = xb.shape[2]
    for bi in range(bs):
        sh = int(torch.randint(0, V, (1,), device=dev).item())
        if sh:
            xb[bi] = torch.roll(xb[bi], shifts=sh, dims=1)
        if torch.rand(1, device=dev).item() < 0.5:
            xb[bi] = torch.flip(xb[bi], dims=(-1,))

    if torch.rand(1, device=dev).item() < 0.8:
        xb = xb + (0.04 * torch.randn_like(xb))

    # Interpolate positional encoding and scale (H - zb, H/25) consistently with Z-stretch f
    P_t = gdata["P"]
    p0 = P_t[b_idx, i0]
    p1 = P_t[b_idx, i1]
    pb = (p0 * (1.0 - w_[:, :, None]) + p1 * w_[:, :, None]).transpose(1, 2).clone()
    pb[:, 1, :] = torch.clamp(pb[:, 1, :] * f[:, None], 0.0, 4.0)
    pb[:, 2, :] = pb[:, 2, :] * f[:, None]

    # Output-space distance keeps constant Gaussian std `sig` in scaled coordinates
    zb = gdata["z0"][idx][:, None] + u * gdata["binw"]
    Z_sub = gdata["Z"][idx]
    dist = torch.abs(zb[:, :, None] - Z_sub[:, None, :]) * f[:, None, None] / gdata["sig"][idx][:, None, None]
    y_tgt = torch.exp(-0.5 * (dist ** 2)).amax(dim=-1) * valid
    return xb, pb, y_tgt, valid


def train_mv2d_v4(trees, tr_ids, mu, sd, epochs, dev, seed, steps_per_epoch, bs, se_weight, sigma_fi, sigma_se, upper_prob=0.30, gdata=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if gdata is None:
        gdata = prepare_gpu_mv4(trees, tr_ids, mu, sd, sigma_fi, sigma_se, dev)

    n_se = int(gdata["is_se"].sum())
    n_fi = int((~gdata["is_se"]).sum())
    w_se = se_weight / max(n_se, 1)
    w_fi = (1.0 - se_weight) / max(n_fi, 1)
    probs = torch.tensor([w_se if s else w_fi for s in gdata["is_se"]], dtype=torch.float32, device=dev)

    net = MV3.MV2DNetV3(in_ch=gdata["C"], width=96).to(dev)
    ema = MV3.MV2DNetV3(in_ch=gdata["C"], width=96).to(dev)
    ema.load_state_dict(net.state_dict())
    ema.requires_grad_(False)

    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2.5e-3, total_steps=epochs * steps_per_epoch, pct_start=0.1)

    for _ in range(epochs):
        net.train()
        for _ in range(steps_per_epoch):
            xb, pb, yb, vb = batches_gpu_mv4(gdata, probs, bs, upper_prob=upper_prob, dev=dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = net(xb, pb)
                loss = (F.binary_cross_entropy_with_logits(logits, yb.to(logits.dtype), reduction="none") * vb).sum() / vb.sum().clamp_min(1.0)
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


@torch.no_grad()
def predict_mv2d_v4(net, tree, mu, sd, dev):
    net.eval()
    raw = tree["mv"].astype(np.float32)
    normed = (raw - mu[None, :, None, None]) / sd[None, :, None, None]
    x_seq = torch.from_numpy(np.transpose(normed, (2, 0, 1, 3))).to(dev)
    p_seq = torch.from_numpy(MV3._pos1d(tree["zb"], tree["H"])).unsqueeze(0).to(dev)
    L = x_seq.shape[0]
    acc = np.zeros(L, dtype=np.float64)
    n_tta = 0

    for sf in (0.95, 1.0, 1.05):
        Ls = max(16, int(round(L * sf)))
        if Ls == L:
            xs = x_seq.unsqueeze(0)
            ps = p_seq
        else:
            V, C, U = x_seq.shape[1], x_seq.shape[2], x_seq.shape[3]
            xf = x_seq.permute(1, 2, 3, 0).reshape(1, V * C * U, L)
            xs = F.interpolate(xf, size=Ls, mode="linear", align_corners=False).reshape(1, V, C, U, Ls).permute(0, 4, 1, 2, 3)
            ps = F.interpolate(p_seq, size=Ls, mode="linear", align_corners=False)

        pad = (4 - Ls % 4) % 4
        x_in = F.pad(xs, (0, 0, 0, 0, 0, 0, 0, pad)) if pad else xs
        p_in = F.pad(ps, (0, pad)) if pad else ps

        for flip_u in (False, True):
            xi = torch.flip(x_in, dims=(-1,)) if flip_u else x_in
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pr = torch.sigmoid(net(xi.bfloat16(), p_in))[:, :Ls]
            if Ls != L:
                pr = F.interpolate(pr.unsqueeze(1), size=L, mode="linear", align_corners=False).squeeze(1)
            acc += pr[0].float().cpu().numpy()
            n_tta += 1

    return (acc / n_tta).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cv", "fit"])
    ap.add_argument("--split", choices=["5f", "grp"], default="5f")
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--se-weight", type=float, default=0.75)
    ap.add_argument("--sigma-fi", type=float, default=0.030)
    ap.add_argument("--sigma-se", type=float, default=0.024)
    ap.add_argument("--upper-prob", type=float, default=0.30)
    ap.add_argument("--save-test", action="store_true")
    ap.add_argument("--tag", default="mv2d_tls4_ms")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (ROOT / "preds").mkdir(exist_ok=True)
    t0 = time.time()

    b = pd.read_csv(DATA / "train" / "branch_references.csv")
    b["TreeID"] = b["TreeID"].astype(str)
    refs = {k: g["Z"].values for k, g in b.groupby("TreeID")}

    trees = MV3.load_mv_trees("train", refs)
    ids = sorted(trees)
    mu, sd = MV3.compute_norm_stats(trees, ids)

    if a.mode == "cv":
        if a.split == "5f":
            fold = E.grids()["fold"]
            folds_map = {f: [i for i in ids if fold[i] == f] for f in range(5)}
        else:
            folds_map = MV3.paired_grp_splits(ids)

        test_trees = MV3.load_mv_trees("test") if a.save_test else None
        te_ids_all = sorted(test_trees) if test_trees is not None else []
        ps_te = {i: np.zeros(len(test_trees[i]["zb"]), dtype=np.float64) for i in te_ids_all} if test_trees is not None else None
        n_te_models = len(folds_map) * a.seeds

        oof = {}
        for f_k, te_ids in sorted(folds_map.items()):
            te_set = set(te_ids)
            tr_ids = [i for i in ids if i not in te_set]
            gdata = prepare_gpu_mv4(trees, tr_ids, mu, sd, a.sigma_fi, a.sigma_se, dev)
            ps = {i: np.zeros(len(trees[i]["zb"]), dtype=np.float32) for i in te_ids}
            for s in range(a.seed0, a.seed0 + a.seeds):
                net = train_mv2d_v4(
                    trees, tr_ids, mu, sd, a.epochs, dev, seed=s + 100 * f_k,
                    steps_per_epoch=a.steps, bs=a.bs, se_weight=a.se_weight,
                    sigma_fi=a.sigma_fi, sigma_se=a.sigma_se, upper_prob=a.upper_prob,
                    gdata=gdata,
                )
                for i in te_ids:
                    ps[i] += predict_mv2d_v4(net, trees[i], mu, sd, dev) / a.seeds
                if ps_te is not None:
                    for i in te_ids_all:
                        ps_te[i] += predict_mv2d_v4(net, test_trees[i], mu, sd, dev) / n_te_models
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
    else:
        test_trees = MV3.load_mv_trees("test")
        tids = sorted(test_trees)
        gdata = prepare_gpu_mv4(trees, ids, mu, sd, a.sigma_fi, a.sigma_se, dev)
        ps = {i: np.zeros(len(test_trees[i]["zb"]), dtype=np.float32) for i in tids}
        for s in range(a.seed0, a.seed0 + a.seeds):
            net = train_mv2d_v4(
                trees, ids, mu, sd, a.epochs, dev, seed=s + 777,
                steps_per_epoch=a.steps, bs=a.bs, se_weight=a.se_weight,
                sigma_fi=a.sigma_fi, sigma_se=a.sigma_se, upper_prob=a.upper_prob,
                gdata=gdata,
            )
            for i in tids:
                ps[i] += predict_mv2d_v4(net, test_trees[i], mu, sd, dev) / a.seeds
            print(f"[{a.tag}] fit seed {s} {time.time()-t0:.1f}s", flush=True)
        out_p = ROOT / "preds" / f"test_heat_{a.tag}.npz"
        np.savez_compressed(out_p, **{k: v.astype(np.float32) for k, v in ps.items()})
        print(f"Saved {out_p} ({len(ps)} trees) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
