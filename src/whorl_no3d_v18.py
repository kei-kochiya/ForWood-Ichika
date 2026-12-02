"""Phase 4A (v18): Domain-Adapted 3D Geometry Models & GeoProf GBDT for Norway (`NO`).

100% pure FOR-wood weights, 0% `.laz` intensity, strictly leakage-free on BOTH `5f` & `16-plot LOPO`!
Trains TWO 3D architectures over ALL 189 FOR-wood trees (33 NO trees @ 60% + 156 TLS FI/SE
trees @ 40% with on-the-fly GPU synthetic UAV degradation):
  1. `pset3d_no`: PointSet3DAttachNet on continuous 3D point-set slabs (`cache_pset_v18`) + `geo_prof_v18`
  2. `attach3d_no`: Cyl3DAttachNet(in_ch=11) on geodesic-pruned cylindrical tensors (`cache_cyl_v18`)
AND extracts `no_geoprof_v18` (LightGBM + HistGB trained purely on `NO` 24-col `geo_prof_v18` + `cache_no` ray/shell tabular features).

GPU upload trick: computes `(mu, sd)` strictly on the invariant 156 TLS trees (zero held-out NO leakage!)
and uploads all 189 trees to GPU ONCE per backbone, masking held-out NO folds in sampling probs ->
16-plot LOPO completes in minutes with zero CPU->GPU thrashing!

Usage:
  e:\\coda\\.venv\\Scripts\\python.exe src/whorl_no3d_v18.py --mode all
"""
import os

os.environ["PYTHONWARNINGS"] = "ignore"

import argparse
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

torch.backends.cudnn.benchmark = False

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
import evalcv as E
import no_tabular as NT
import stem_diam as SD
import whorl_attach3d as WA
import whorl_cyl3d as C3D
import whorl_pointset3d as PS3

CROP = 1024
CROP2 = 512


def _no_splits(no_ids, fold_map):
    sp_5f = {f: [k for k in no_ids if fold_map[k] == f] for f in range(5)}
    plots = sorted({k.split("_")[0] for k in no_ids})
    sp_lp = {pi: [k for k in no_ids if k.split("_")[0] == pl] for pi, pl in enumerate(plots)}
    return sp_5f, sp_lp


def _eval_no_auc(name: str, preds: dict, trees: dict, refs: dict, no_ids: list[str]):
    ys, ps, tree_aucs = [], [], []
    for k in no_ids:
        zb = trees[k]["zb"]
        zr = refs[k]
        m = zb <= (zr[-1] + 0.05)
        y = (np.min(np.abs(zb[m, None] - zr[None, :]), axis=1) <= 0.05).astype(np.int32)
        p = preds[k][m]
        ys.append(y)
        ps.append(p)
        if y.sum() > 0 and y.sum() < len(y):
            tree_aucs.append(float(roc_auc_score(y, p)))
    y_all = np.concatenate(ys)
    p_all = np.concatenate(ps)
    auc = float(roc_auc_score(y_all, p_all))
    ap = float(average_precision_score(y_all, p_all))
    print(f"  [{name:22s}] NO ROC-AUC={auc:.4f} (tree-med={np.median(tree_aucs):.4f}) | AP={ap:.4f}", flush=True)
    return auc, ap


def _load_all_pset_189(split: str, refs=None):
    gprof = dict(np.load(ROOT / "preds" / f"geo_prof_v18_{split}.npz"))
    trees = {}
    for f in sorted((ROOT / "cache_pset_v18" / split).glob("*.npz")):
        tid = f.stem
        if split == "test" and SD.source_of(tid) != "NO":
            continue
        d = np.load(f)
        Z = np.sort(refs.get(tid, np.zeros(0))) if refs is not None else np.zeros(0)
        trees[tid] = dict(
            P=d["P"],
            G=gprof[f"{tid}_G"].astype(np.float32),
            zb=d["zb"].astype(np.float32),
            zb2=d["zb2"].astype(np.float32),
            H=float(d["H"]),
            Z=Z.astype(np.float32),
        )
    return trees


def _load_all_cyl_189(split: str, refs=None):
    trees = {}
    for f in sorted((ROOT / "cache_cyl_v18" / split).glob("*.npz")):
        tid = f.stem
        if split == "test" and SD.source_of(tid) != "NO":
            continue
        d = np.load(f)
        Z = np.sort(refs.get(tid, np.zeros(0))) if refs is not None else np.zeros(0)
        trees[tid] = dict(cyl=d["cyl"], zb=d["zb"].astype(np.float32), H=float(d["H"]), Z=Z.astype(np.float32))
    return trees


@torch.no_grad()
def _batches_pset_no(gdata, is_no_dev, probs, bs, dev):
    N, Lmax, L2max = gdata["N"], gdata["Lmax"], gdata["L2max"]
    lens, lens2 = gdata["lens"], gdata["lens2"]
    idx = torch.multinomial(probs, bs, replacement=True)
    no_b = is_no_dev[idx]

    # Mild Z-scale jitter (0.85..1.15) on all trees for UAV scale robustness
    f = 0.85 + 0.30 * torch.rand(bs, device=dev)
    lens_f = lens[idx].float()
    max_lbl = torch.minimum(lens_f - 1.0, gdata["max_gt_idx"][idx] + 20.0)
    span = CROP / f
    max_s = torch.clamp(max_lbl - span, min=0.0)
    s0 = torch.rand(bs, device=dev) * max_s

    ar = torch.arange(CROP, device=dev, dtype=torch.float32)[None, :]
    u = s0[:, None] + ar / f[:, None]
    zb = gdata["z0"][idx][:, None] + u * gdata["binw"]
    valid = ((u <= (lens_f[:, None] - 1.0)) & (zb <= (gdata["z_max_gt"][idx][:, None] + 0.08))).float()

    u_c = torch.clamp(u, min=0.0, max=float(Lmax - 1))
    i0 = torch.minimum(u_c.long(), torch.clamp(lens[idx][:, None] - 2, min=0))
    i1 = torch.clamp(i0 + 1, max=Lmax - 1)
    w_ = u_c - i0.float()
    b_idx = idx[:, None]

    G_t = gdata["G"]
    gb = (G_t[b_idx, i0].bfloat16() * (1.0 - w_.bfloat16()[:, :, None]) + G_t[b_idx, i1].bfloat16() * w_.bfloat16()[:, :, None])
    P_t = gdata["Pos"]
    pb = (P_t[b_idx, i0] * (1.0 - w_[:, :, None]) + P_t[b_idx, i1] * w_[:, :, None]).transpose(1, 2).clone()
    pb[:, 0, :] = torch.clamp(pb[:, 0, :], 0.0, 0.68)
    pb[:, 1, :] = torch.clamp(pb[:, 1, :] * f[:, None], 0.35, 4.0)
    pb[:, 2, :] = torch.clamp(pb[:, 2, :] * f[:, None], 0.10, 1.5)

    u2 = 0.5 * u[:, ::2]
    l2_max_i = torch.clamp(lens2[idx][:, None] - 1, min=0)
    i2 = torch.minimum(torch.clamp(torch.round(u2).long(), min=0, max=L2max - 1), l2_max_i)
    ptb = gdata["Pt"][b_idx, i2].bfloat16().clone()
    valid_p = ptb.abs().sum(dim=-1) > 1e-6

    # Continuous SO(2) azimuth rotation
    ang = 2.0 * np.pi * torch.rand(bs, device=dev)
    ca = torch.cos(ang).bfloat16()[:, None, None]
    sa = torch.sin(ang).bfloat16()[:, None, None]
    c_old = ptb[..., 1].clone()
    s_old = ptb[..., 2].clone()
    ptb[..., 1] = c_old * ca - s_old * sa
    ptb[..., 2] = c_old * sa + s_old * ca

    # Synthetic UAV degradation on TLS batches (heavy random dropout + sector occlusion + z jitter)
    drop_r = torch.rand(bs, CROP2, ptb.shape[2], device=dev)
    p_uav = 0.45 + 0.37 * torch.rand(bs, 1, 1, device=dev)
    h_frac = torch.linspace(1.0, 0.0, CROP2, device=dev)[None, :, None]
    p_drop_tls = torch.clamp(p_uav + 0.15 * h_frac, 0.25, 0.90)
    # Single-side sector occlusion on TLS (mask half-space shifted by random angle)
    occ_ang = 2.0 * np.pi * torch.rand(bs, 1, 1, device=dev)
    proj_occ = ptb[..., 1].float() * torch.cos(occ_ang) + ptb[..., 2].float() * torch.sin(occ_ang)
    sec_drop = (proj_occ < (-0.15 + 0.30 * torch.rand(bs, 1, 1, device=dev))) & (torch.rand(bs, CROP2, ptb.shape[2], device=dev) < 0.70)

    p_drop = torch.where(no_b[:, None, None], torch.full((bs, 1, 1), 0.12, device=dev), p_drop_tls)
    keep_m = (drop_r > p_drop) & valid_p & (no_b[:, None, None] | (~sec_drop))
    ptb = ptb * keep_m.unsqueeze(-1).bfloat16()

    # UAV vertical Z uncertainty noise on TLS batches
    tls_u = (~no_b).bfloat16()[:, None, None]
    if torch.rand(1, device=dev).item() < 0.85:
        ptb[..., 3] = ptb[..., 3] + (0.04 * tls_u) * torch.randn_like(ptb[..., 3])
        ptb = ptb + (0.03 * torch.randn_like(ptb)) * keep_m.unsqueeze(-1).bfloat16()
        gb = gb + (0.04 * torch.randn_like(gb))

    Z_sub = gdata["Z"][idx]
    diff_z = Z_sub[:, None, :] - zb[:, :, None]
    abs_diff = torch.abs(diff_z)
    dist = abs_diff * f[:, None, None] / 0.045  # Fixed UAV uncertainty sigma = 4.5 cm
    y_tgt = torch.exp(-0.5 * (dist ** 2)).amax(dim=-1) * valid
    return ptb, gb, pb, y_tgt, valid


def _train_pset_no(gdata, is_no_dev, tr_mask_dev, epochs, dev, seed, steps_per_epoch, bs, no_weight=0.60):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_no = int((is_no_dev & tr_mask_dev).sum().item())
    n_tls = int((~is_no_dev & tr_mask_dev).sum().item())
    w_no = no_weight / max(n_no, 1)
    w_tls = (1.0 - no_weight) / max(n_tls, 1)
    probs = torch.where(tr_mask_dev, torch.where(is_no_dev, w_no, w_tls), torch.zeros(1, device=dev))

    net = PS3.PointSet3DAttachNet(pt_ch=12, g_ch=24, width=112, pos_ch=3).to(dev)
    ema = PS3.PointSet3DAttachNet(pt_ch=12, g_ch=24, width=112, pos_ch=3).to(dev)
    ema.load_state_dict(net.state_dict())
    ema.requires_grad_(False)

    opt = torch.optim.AdamW(net.parameters(), lr=1.4e-3, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch, eta_min=5e-5)

    for _ in range(epochs):
        net.train()
        for _ in range(steps_per_epoch):
            ptb, gb, pb, yb, vb = _batches_pset_no(gdata, is_no_dev, probs, bs, dev)
            w = (1.0 + 2.5 * (yb > 0.3).float()) * vb
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = net(ptb, gb, pb)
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


@torch.no_grad()
def _batches_attach_no(gdata, is_no_dev, probs, bs, dev):
    N, Lmax = gdata["N"], gdata["Lmax"]
    lens = gdata["lens"]
    idx = torch.multinomial(probs, bs, replacement=True)
    no_b = is_no_dev[idx]

    f = 0.85 + 0.30 * torch.rand(bs, device=dev)
    lens_f = lens[idx].float()
    max_lbl = torch.minimum(lens_f - 1.0, gdata["max_gt_idx"][idx] + 20.0)
    span = CROP / f
    max_s = torch.clamp(max_lbl - span, min=0.0)
    s0 = torch.rand(bs, device=dev) * max_s

    ar = torch.arange(CROP, device=dev, dtype=torch.float32)[None, :]
    u = s0[:, None] + ar / f[:, None]
    zb = gdata["z0"][idx][:, None] + u * gdata["binw"]
    valid = ((u <= (lens_f[:, None] - 1.0)) & (zb <= (gdata["z_max_gt"][idx][:, None] + 0.08))).float()

    u_c = torch.clamp(u, min=0.0, max=float(Lmax - 1))
    i0 = torch.minimum(u_c.long(), torch.clamp(lens[idx][:, None] - 2, min=0))
    i1 = torch.clamp(i0 + 1, max=Lmax - 1)
    w_ = u_c - i0.float()

    X_t = gdata["X"]
    b_idx = idx[:, None]
    xb = X_t[b_idx, i0].bfloat16() * (1.0 - w_.bfloat16()[:, :, None, None, None]) + X_t[b_idx, i1].bfloat16() * w_.bfloat16()[:, :, None, None, None]

    A = xb.shape[-1]
    for bi in range(bs):
        sh = int(torch.randint(0, A, (1,), device=dev).item())
        if sh:
            xb[bi] = torch.roll(xb[bi], shifts=sh, dims=-1)
        if torch.rand(1, device=dev).item() < 0.5:
            xb[bi] = torch.flip(xb[bi], dims=(-1,))
        if not bool(no_b[bi].item()):
            # Synthetic UAV sector occlusion & inner-trunk attenuation on TLS batches
            k_drop = int(torch.randint(4, 11, (1,), device=dev).item())
            a0 = int(torch.randint(0, A, (1,), device=dev).item())
            az_idx = [(a0 + j) % A for j in range(k_drop)]
            xb[bi, :, :, :, az_idx] = 0.0
            xb[bi, :, :, :2, :] *= float(0.20 + 0.50 * torch.rand(1).item())

    if torch.rand(1, device=dev).item() < 0.8:
        xb = xb + (0.04 * torch.randn_like(xb))

    P_t = gdata["P"]
    pb = (P_t[b_idx, i0] * (1.0 - w_[:, :, None]) + P_t[b_idx, i1] * w_[:, :, None]).transpose(1, 2).clone()
    pb[:, 0, :] = torch.clamp(pb[:, 0, :], 0.0, 0.68)
    pb[:, 1, :] = torch.clamp(pb[:, 1, :] * f[:, None], 0.35, 4.0)
    pb[:, 2, :] = torch.clamp(pb[:, 2, :] * f[:, None], 0.10, 1.5)

    Z_sub = gdata["Z"][idx]
    abs_diff = torch.abs(Z_sub[:, None, :] - zb[:, :, None])
    dist = abs_diff * f[:, None, None] / 0.045
    y_tgt = torch.exp(-0.5 * (dist ** 2)).amax(dim=-1) * valid
    return xb, pb, y_tgt, valid


def _train_attach_no(gdata, is_no_dev, tr_mask_dev, epochs, dev, seed, steps_per_epoch, bs, no_weight=0.60):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_no = int((is_no_dev & tr_mask_dev).sum().item())
    n_tls = int((~is_no_dev & tr_mask_dev).sum().item())
    w_no = no_weight / max(n_no, 1)
    w_tls = (1.0 - no_weight) / max(n_tls, 1)
    probs = torch.where(tr_mask_dev, torch.where(is_no_dev, w_no, w_tls), torch.zeros(1, device=dev))

    net = WA.Cyl3DAttachNet(in_ch=gdata["C"], width=96).to(dev)
    ema = WA.Cyl3DAttachNet(in_ch=gdata["C"], width=96).to(dev)
    ema.load_state_dict(net.state_dict())
    ema.requires_grad_(False)

    opt = torch.optim.AdamW(net.parameters(), lr=1.4e-3, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch, eta_min=5e-5)

    for _ in range(epochs):
        net.train()
        for _ in range(steps_per_epoch):
            xb, pb, yb, vb = _batches_attach_no(gdata, is_no_dev, probs, bs, dev)
            w = (1.0 + 2.5 * (yb > 0.3).float()) * vb
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = net(xb, pb)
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


def run_pset3d_no(refs, fold_map, dev):
    t0 = time.time()
    trees = _load_all_pset_189("train", refs)
    te_trees = _load_all_pset_189("test", None)
    all_ids = sorted(trees)
    tls_ids = [i for i in all_ids if SD.source_of(i) in ("FI", "SE")]
    no_ids = [i for i in all_ids if SD.source_of(i) == "NO"]
    id2idx = {i: k for k, i in enumerate(all_ids)}
    is_no_dev = torch.tensor([SD.source_of(i) == "NO" for i in all_ids], dtype=torch.bool, device=dev)

    # Strict invariance: stats computed purely on fixed 156 TLS trees (zero NO fold/plot leakage!)
    mu_p, sd_p, mu_g, sd_g = PS3.compute_norm_stats_pset(trees, tls_ids)
    gdata = PS3.prepare_gpu_pset(trees, all_ids, mu_p, sd_p, mu_g, sd_g, 0.045, 0.045, dev)
    sp_5f, sp_lp = _no_splits(no_ids, fold_map)

    oof_5f = {}
    te_ids_all = sorted(te_trees)
    ps_te = {i: np.zeros(len(te_trees[i]["zb"]), dtype=np.float64) for i in te_ids_all}
    seeds_5f = 3
    n_te_m = 5 * seeds_5f
    for fk, te_ids in sorted(sp_5f.items()):
        tr_m = torch.ones(len(all_ids), dtype=torch.bool, device=dev)
        for tid in te_ids:
            tr_m[id2idx[tid]] = False
        ps = {i: np.zeros(len(trees[i]["zb"]), dtype=np.float32) for i in te_ids}
        for s in range(seeds_5f):
            net = _train_pset_no(gdata, is_no_dev, tr_m, epochs=38, dev=dev, seed=10 + 100 * fk + s, steps_per_epoch=28, bs=8)
            for i in te_ids:
                p_i, _ = PS3.predict_pset3d(net, trees[i], mu_p, sd_p, mu_g, sd_g, dev)
                ps[i] += p_i / seeds_5f
            for i in te_ids_all:
                p_t, _ = PS3.predict_pset3d(net, te_trees[i], mu_p, sd_p, mu_g, sd_g, dev)
                ps_te[i] += p_t / n_te_m
        oof_5f.update(ps)
        print(f"[pset3d_no 5f] fold {fk+1}/5 ({len(te_ids)} NO te) {time.time()-t0:.1f}s", flush=True)

    np.savez_compressed(ROOT / "preds" / "oof_pset3d_no.npz", **{k: v.astype(np.float32) for k, v in oof_5f.items()})
    np.savez_compressed(ROOT / "preds" / "test_heat_pset3d_no.npz", **{k: v.astype(np.float32) for k, v in ps_te.items()})
    _eval_no_auc("pset3d_no 5f", oof_5f, trees, refs, no_ids)

    oof_lp = {}
    seeds_lp = 2
    for pi, te_ids in sorted(sp_lp.items()):
        tr_m = torch.ones(len(all_ids), dtype=torch.bool, device=dev)
        for tid in te_ids:
            tr_m[id2idx[tid]] = False
        ps = {i: np.zeros(len(trees[i]["zb"]), dtype=np.float32) for i in te_ids}
        for s in range(seeds_lp):
            net = _train_pset_no(gdata, is_no_dev, tr_m, epochs=28, dev=dev, seed=500 + 30 * pi + s, steps_per_epoch=24, bs=8)
            for i in te_ids:
                p_i, _ = PS3.predict_pset3d(net, trees[i], mu_p, sd_p, mu_g, sd_g, dev)
                ps[i] += p_i / seeds_lp
        oof_lp.update(ps)
        if (pi + 1) % 4 == 0 or (pi + 1) == len(sp_lp):
            print(f"[pset3d_no lopo] plot {pi+1}/{len(sp_lp)} {time.time()-t0:.1f}s", flush=True)

    np.savez_compressed(ROOT / "preds" / "oof_pset3d_no_lopo.npz", **{k: v.astype(np.float32) for k, v in oof_lp.items()})
    _eval_no_auc("pset3d_no LOPO", oof_lp, trees, refs, no_ids)
    del gdata
    torch.cuda.empty_cache()


def run_attach3d_no(refs, fold_map, dev):
    t0 = time.time()
    trees = _load_all_cyl_189("train", refs)
    te_trees = _load_all_cyl_189("test", None)
    all_ids = sorted(trees)
    tls_ids = [i for i in all_ids if SD.source_of(i) in ("FI", "SE")]
    no_ids = [i for i in all_ids if SD.source_of(i) == "NO"]
    id2idx = {i: k for k, i in enumerate(all_ids)}
    is_no_dev = torch.tensor([SD.source_of(i) == "NO" for i in all_ids], dtype=torch.bool, device=dev)

    mu, sd = C3D.compute_norm_stats(trees, tls_ids)
    gdata = WA.prepare_gpu_attach(trees, all_ids, mu, sd, 0.045, 0.045, dev)
    sp_5f, sp_lp = _no_splits(no_ids, fold_map)

    oof_5f = {}
    te_ids_all = sorted(te_trees)
    ps_te = {i: np.zeros(len(te_trees[i]["zb"]), dtype=np.float64) for i in te_ids_all}
    seeds_5f = 3
    n_te_m = 5 * seeds_5f
    for fk, te_ids in sorted(sp_5f.items()):
        tr_m = torch.ones(len(all_ids), dtype=torch.bool, device=dev)
        for tid in te_ids:
            tr_m[id2idx[tid]] = False
        ps = {i: np.zeros(len(trees[i]["zb"]), dtype=np.float32) for i in te_ids}
        for s in range(seeds_5f):
            net = _train_attach_no(gdata, is_no_dev, tr_m, epochs=38, dev=dev, seed=20 + 100 * fk + s, steps_per_epoch=28, bs=8)
            for i in te_ids:
                p_i, _ = WA.predict_attach3d(net, trees[i], mu, sd, dev)
                ps[i] += p_i / seeds_5f
            for i in te_ids_all:
                p_t, _ = WA.predict_attach3d(net, te_trees[i], mu, sd, dev)
                ps_te[i] += p_t / n_te_m
        oof_5f.update(ps)
        print(f"[attach3d_no 5f] fold {fk+1}/5 ({len(te_ids)} NO te) {time.time()-t0:.1f}s", flush=True)

    np.savez_compressed(ROOT / "preds" / "oof_attach3d_no.npz", **{k: v.astype(np.float32) for k, v in oof_5f.items()})
    np.savez_compressed(ROOT / "preds" / "test_heat_attach3d_no.npz", **{k: v.astype(np.float32) for k, v in ps_te.items()})
    _eval_no_auc("attach3d_no 5f", oof_5f, trees, refs, no_ids)

    oof_lp = {}
    seeds_lp = 2
    for pi, te_ids in sorted(sp_lp.items()):
        tr_m = torch.ones(len(all_ids), dtype=torch.bool, device=dev)
        for tid in te_ids:
            tr_m[id2idx[tid]] = False
        ps = {i: np.zeros(len(trees[i]["zb"]), dtype=np.float32) for i in te_ids}
        for s in range(seeds_lp):
            net = _train_attach_no(gdata, is_no_dev, tr_m, epochs=28, dev=dev, seed=600 + 30 * pi + s, steps_per_epoch=24, bs=8)
            for i in te_ids:
                p_i, _ = WA.predict_attach3d(net, trees[i], mu, sd, dev)
                ps[i] += p_i / seeds_lp
        oof_lp.update(ps)
        if (pi + 1) % 4 == 0 or (pi + 1) == len(sp_lp):
            print(f"[attach3d_no lopo] plot {pi+1}/{len(sp_lp)} {time.time()-t0:.1f}s", flush=True)

    np.savez_compressed(ROOT / "preds" / "oof_attach3d_no_lopo.npz", **{k: v.astype(np.float32) for k, v in oof_lp.items()})
    _eval_no_auc("attach3d_no LOPO", oof_lp, trees, refs, no_ids)
    del gdata
    torch.cuda.empty_cache()


def _make_geoprof_no_feats(split: str, tid: str, gprof_d: dict):
    zb_t, X_tab = NT.make_feats(split, tid)
    g_zb = gprof_d[f"{tid}_zb"].astype(np.float32)
    G = gprof_d[f"{tid}_G"].astype(np.float32)
    if len(g_zb) != len(zb_t) or np.max(np.abs(g_zb - zb_t)) > 1e-4:
        G = np.column_stack([np.interp(zb_t, g_zb, G[:, j]) for j in range(G.shape[1])]).astype(np.float32)

    g4 = gaussian_filter1d(G, 4.0, axis=0, mode="nearest")
    g12 = gaussian_filter1d(G, 12.0, axis=0, mode="nearest")
    lp12 = np.roll(g4, 12, axis=0); lp12[:12] = g4[0]
    lm12 = np.roll(g4, -12, axis=0); lm12[-12:] = g4[-1]
    lp25 = np.roll(g4, 25, axis=0); lp25[:25] = g4[0]
    lm25 = np.roll(g4, -25, axis=0); lm25[-25:] = g4[-1]
    F_g = np.hstack([G, g4, g4 - g12, 0.5 * (lp12 + lm12), lp12 - lm12, 0.5 * (lp25 + lm25), X_tab]).astype(np.float32)
    return zb_t, F_g


def run_geoprof_no_gbdt(refs, fold_map):
    t0 = time.time()
    gp_tr = dict(np.load(ROOT / "preds" / "geo_prof_v18_train.npz"))
    gp_te = dict(np.load(ROOT / "preds" / "geo_prof_v18_test.npz"))
    no_tr = sorted(k for k in fold_map if SD.source_of(k) == "NO" and k in refs)
    no_te = sorted(p.stem for p in (ROOT / "cache_no" / "test").glob("*.npz"))

    tr_f = {k: _make_geoprof_no_feats("train", k, gp_tr) for k in no_tr}
    te_f = {k: _make_geoprof_no_feats("test", k, gp_te) for k in no_te}
    sp_5f, sp_lp = _no_splits(no_tr, fold_map)

    def _fit_eval(splits_dict, eval_te=False):
        oof = {}
        te_acc = {k: np.zeros(len(te_f[k][0]), dtype=np.float64) for k in no_te} if eval_te else None
        n_sp = len(splits_dict)
        for fk, ev_k in sorted(splits_dict.items()):
            ev_set = set(ev_k)
            tr_k = [k for k in no_tr if k not in ev_set]
            Xtr, ytr = [], []
            for k in tr_k:
                zb, X = tr_f[k]
                zr = refs[k]
                sl = slice(None, None, 2)
                zbs = zb[sl]
                dmin = np.min(np.abs(zbs[:, None] - zr[None, :]), axis=1)
                m = zbs <= (zr[-1] + 0.05)
                Xtr.append(X[sl][m])
                ytr.append((dmin[m] <= 0.05).astype(np.float32))
            Xtr = np.vstack(Xtr)
            ytr = np.concatenate(ytr)
            m_lgb = lgb.LGBMClassifier(
                n_estimators=260, learning_rate=0.025, num_leaves=15, min_child_samples=80,
                subsample=0.75, subsample_freq=1, colsample_bytree=0.25, reg_lambda=35.0, reg_alpha=2.5,
                random_state=301 + fk, n_jobs=6, verbose=-1,
            ).fit(Xtr, ytr)
            m_hgb = HistGradientBoostingClassifier(
                max_iter=200, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=80,
                l2_regularization=30.0, random_state=401 + fk,
            ).fit(Xtr, ytr)
            for k in ev_k:
                zb, Xk = tr_f[k]
                pr = 0.55 * m_lgb.predict_proba(Xk)[:, 1] + 0.45 * m_hgb.predict_proba(Xk)[:, 1]
                oof[k] = np.where(zb < 0.70, 0.0, pr).astype(np.float32)
            if eval_te:
                for k in no_te:
                    zb, Xk = te_f[k]
                    pr = 0.55 * m_lgb.predict_proba(Xk)[:, 1] + 0.45 * m_hgb.predict_proba(Xk)[:, 1]
                    te_acc[k] += np.where(zb < 0.70, 0.0, pr) / n_sp
        return oof, te_acc

    oof_5, te_5 = _fit_eval(sp_5f, eval_te=True)
    oof_l, _ = _fit_eval(sp_lp, eval_te=False)
    np.savez_compressed(ROOT / "preds" / "oof_no_geoprof_v18.npz", **{k: v.astype(np.float32) for k, v in oof_5.items()})
    np.savez_compressed(ROOT / "preds" / "oof_no_geoprof_v18_lopo.npz", **{k: v.astype(np.float32) for k, v in oof_l.items()})
    np.savez_compressed(ROOT / "preds" / "test_heat_no_geoprof_v18.npz", **{k: v.astype(np.float32) for k, v in te_5.items()})
    dummy_trees = {k: {"zb": tr_f[k][0]} for k in no_tr}
    _eval_no_auc("no_geoprof_v18 5f", oof_5, dummy_trees, refs, no_tr)
    _eval_no_auc("no_geoprof_v18 LOPO", oof_l, dummy_trees, refs, no_tr)
    print(f"Saved no_geoprof_v18 in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pset", "attach", "gbdt", "all"], default="all")
    a = ap.parse_args()

    b = pd.read_csv(DATA / "train" / "branch_references.csv")
    b["TreeID"] = b["TreeID"].astype(str)
    refs = {k: g["Z"].values for k, g in b.groupby("TreeID")}
    fold_map = E.grids()["fold"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if a.mode in ("pset", "all"):
        run_pset3d_no(refs, fold_map, dev)
    if a.mode in ("attach", "all"):
        run_attach3d_no(refs, fold_map, dev)
    if a.mode in ("gbdt", "all"):
        run_geoprof_no_gbdt(refs, fold_map)


if __name__ == "__main__":
    main()
