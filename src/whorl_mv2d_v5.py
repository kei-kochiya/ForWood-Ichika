"""Phase 2B (v16): Top-Masked Multi-Scale MV2DNetV5 (`mv2d_tls5_tm`) with 0% intensity.

Fixes the SE/FI upper-crown hard shutoff root cause:
1. Top-masked BCE loss (`valid = (u <= lens-1) & (zb <= max_gt_z + 0.08)`): preserves negative
   supervision on bare lower stems while removing fake negative supervision above `max_gt_z`.
2. Upper-capped positional channels (`zr <= 0.68`, `(H-z)/10 >= 0.35`) consistently at train & inference.
3. Per-species Z-scale jitter (`SE: 0.60..1.20x`, `FI: 0.85..1.15x`) + `30%` upper-crown crop bias
   inside `[0.45*z_max_gt, z_max_gt]` + 5-fold bagged `--save-test` export.

Usage:
  python src/whorl_mv2d_v5.py cv --split 5f --save-test --tag mv2d_tls5_tm
  python src/whorl_mv2d_v5.py cv --split grp --tag mv2d_tls5_tm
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

CROP = MV3.CROP


def pos1d_capped(zb, H):
    """Upper-capped positional encoding preventing height-ratio shutoff prior."""
    Hm = max(float(H), 1.0)
    return np.stack(
        [
            np.minimum(zb / Hm, 0.68),
            np.clip((Hm - zb) / 10.0, 0.35, 4.0),
            np.full_like(zb, min(Hm / 25.0, 1.5)),
        ],
        axis=0,
    ).astype(np.float32)


def prepare_gpu_mv5(trees, ids, mu, sd, sigma_fi, sigma_se, dev):
    N = len(ids)
    V, C, _, U = trees[ids[0]]["mv"].shape
    lens_np = np.array([len(trees[i]["zb"]) for i in ids], dtype=np.int64)
    Lmax = max(int(lens_np.max()), CROP)
    MV_pad = np.zeros((N, Lmax, V, C, U), dtype=np.float16)
    P_pad = np.zeros((N, Lmax, 3), dtype=np.float32)
    z0_np = np.zeros(N, dtype=np.float32)
    zmax_gt_np = np.zeros(N, dtype=np.float32)
    max_gt_idx_np = np.zeros(N, dtype=np.float32)
    sig_np = np.zeros(N, dtype=np.float32)
    is_se_np = np.zeros(N, dtype=np.bool_)
    max_z = max((len(trees[i]["Z"]) for i in ids), default=1)
    max_z = max(max_z, 1)
    Z_pad = np.full((N, max_z), 1e6, dtype=np.float32)
    binw = float(trees[ids[0]]["zb"][1] - trees[ids[0]]["zb"][0])
    mu_r = mu[None, :, None, None]
    sd_r = sd[None, :, None, None]

    for k, tid in enumerate(ids):
        t = trees[tid]
        n = len(t["zb"])
        normed = ((t["mv"].astype(np.float32) - mu_r) / sd_r).astype(np.float16)
        MV_pad[k, :n] = np.transpose(normed, (2, 0, 1, 3))
        P_pad[k, :n] = pos1d_capped(t["zb"], t["H"]).T
        z0 = float(t["zb"][0])
        z0_np[k] = z0
        zg_m = float(t["Z"].max()) if len(t["Z"]) else float(t["zb"][-1])
        zmax_gt_np[k] = zg_m
        max_gt_idx_np[k] = float(min(n - 1, max(16, int(round((zg_m - z0) / binw)) + 8)))
        is_se = SD.source_of(tid) == "SE"
        is_se_np[k] = is_se
        sig_np[k] = sigma_se if is_se else sigma_fi
        if len(t["Z"]):
            Z_pad[k, : len(t["Z"])] = t["Z"]

    return dict(
        MV=torch.from_numpy(MV_pad).to(dev),
        P=torch.from_numpy(P_pad).to(dev),
        lens=torch.from_numpy(lens_np).to(dev),
        Z=torch.from_numpy(Z_pad).to(dev),
        z0=torch.from_numpy(z0_np).to(dev),
        z_max_gt=torch.from_numpy(zmax_gt_np).to(dev),
        max_gt_idx=torch.from_numpy(max_gt_idx_np).to(dev),
        sig=torch.from_numpy(sig_np).to(dev),
        is_se=is_se_np,
        is_se_dev=torch.from_numpy(is_se_np).to(dev),
        binw=binw,
        Lmax=Lmax,
        N=N,
        C=C,
    )


@torch.no_grad()
def batches_gpu_mv5(gdata, sample_probs, bs, upper_prob, dev):
    N, Lmax = gdata["N"], gdata["Lmax"]
    lens = gdata["lens"]
    idx = torch.multinomial(sample_probs, bs, replacement=True)
    is_se_b = gdata["is_se_dev"][idx]

    # Per-species Z-scale jitter: SE simulates 0.60x..1.20x; FI 0.85x..1.15x
    u_sc = torch.rand(bs, device=dev)
    f = torch.where(is_se_b, 0.60 + 0.60 * u_sc, 0.85 + 0.30 * u_sc)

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

    MV_t = gdata["MV"]
    b_idx = idx[:, None]
    mv0 = MV_t[b_idx, i0].bfloat16()
    mv1 = MV_t[b_idx, i1].bfloat16()
    w_bf = w_.bfloat16()[:, :, None, None, None]
    xb = mv0 * (1.0 - w_bf) + mv1 * w_bf

    V = xb.shape[2]
    for bi in range(bs):
        sh = int(torch.randint(0, V, (1,), device=dev).item())
        if sh:
            xb[bi] = torch.roll(xb[bi], shifts=sh, dims=1)
        if torch.rand(1, device=dev).item() < 0.5:
            xb[bi] = torch.flip(xb[bi], dims=(-1,))

    if torch.rand(1, device=dev).item() < 0.8:
        xb = xb + (0.04 * torch.randn_like(xb))

    P_t = gdata["P"]
    p0 = P_t[b_idx, i0]
    p1 = P_t[b_idx, i1]
    pb = (p0 * (1.0 - w_[:, :, None]) + p1 * w_[:, :, None]).transpose(1, 2).clone()
    pb[:, 0, :] = torch.clamp(pb[:, 0, :], 0.0, 0.68)
    pb[:, 1, :] = torch.clamp(pb[:, 1, :] * f[:, None], 0.35, 4.0)
    pb[:, 2, :] = torch.clamp(pb[:, 2, :] * f[:, None], 0.10, 1.5)

    Z_sub = gdata["Z"][idx]
    dist = torch.abs(zb[:, :, None] - Z_sub[:, None, :]) * f[:, None, None] / gdata["sig"][idx][:, None, None]
    y_tgt = torch.exp(-0.5 * (dist ** 2)).amax(dim=-1) * valid
    return xb, pb, y_tgt, valid


def train_mv2d_v5(trees, tr_ids, mu, sd, epochs, dev, seed, steps_per_epoch, bs, se_weight, sigma_fi, sigma_se, upper_prob=0.30, gdata=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if gdata is None:
        gdata = prepare_gpu_mv5(trees, tr_ids, mu, sd, sigma_fi, sigma_se, dev)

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
            xb, pb, yb, vb = batches_gpu_mv5(gdata, probs, bs, upper_prob=upper_prob, dev=dev)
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
def predict_mv2d_v5(net, tree, mu, sd, dev):
    net.eval()
    raw = tree["mv"].astype(np.float32)
    normed = (raw - mu[None, :, None, None]) / sd[None, :, None, None]
    x_seq = torch.from_numpy(np.transpose(normed, (2, 0, 1, 3))).to(dev)
    p_seq = torch.from_numpy(pos1d_capped(tree["zb"], tree["H"])).unsqueeze(0).to(dev)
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
            ps = F.interpolate(p_seq, size=Ls, mode="linear", align_corners=False).clone()
            ps[:, 1, :] = torch.clamp(ps[:, 1, :] * sf, 0.35, 4.0)
            ps[:, 2, :] = torch.clamp(ps[:, 2, :] * sf, 0.10, 1.5)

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
    ap.add_argument("--tag", default="mv2d_tls5_tm")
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
            gdata = prepare_gpu_mv5(trees, tr_ids, mu, sd, a.sigma_fi, a.sigma_se, dev)
            ps = {i: np.zeros(len(trees[i]["zb"]), dtype=np.float32) for i in te_ids}
            for s in range(a.seed0, a.seed0 + a.seeds):
                net = train_mv2d_v5(
                    trees, tr_ids, mu, sd, a.epochs, dev, seed=s + 100 * f_k,
                    steps_per_epoch=a.steps, bs=a.bs, se_weight=a.se_weight,
                    sigma_fi=a.sigma_fi, sigma_se=a.sigma_se, upper_prob=a.upper_prob,
                    gdata=gdata,
                )
                for i in te_ids:
                    ps[i] += predict_mv2d_v5(net, trees[i], mu, sd, dev) / a.seeds
                if ps_te is not None:
                    for i in te_ids_all:
                        ps_te[i] += predict_mv2d_v5(net, test_trees[i], mu, sd, dev) / n_te_models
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
        gdata = prepare_gpu_mv5(trees, ids, mu, sd, a.sigma_fi, a.sigma_se, dev)
        ps = {i: np.zeros(len(test_trees[i]["zb"]), dtype=np.float32) for i in tids}
        for s in range(a.seed0, a.seed0 + a.seeds):
            net = train_mv2d_v5(
                trees, ids, mu, sd, a.epochs, dev, seed=s + 777,
                steps_per_epoch=a.steps, bs=a.bs, se_weight=a.se_weight,
                sigma_fi=a.sigma_fi, sigma_se=a.sigma_se, upper_prob=a.upper_prob,
                gdata=gdata,
            )
            for i in tids:
                ps[i] += predict_mv2d_v5(net, test_trees[i], mu, sd, dev) / a.seeds
            print(f"[{a.tag}] fit seed {s} {time.time()-t0:.1f}s", flush=True)
        out_p = ROOT / "preds" / f"test_heat_{a.tag}.npz"
        np.savez_compressed(out_p, **{k: v.astype(np.float32) for k, v in ps.items()})
        print(f"Saved {out_p} ({len(ps)} trees) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
