"""Phase 1.3: Joint 1D Monotone Neural Taper Network (PyTorch) for Stem Profile Estimation.

Evaluates strictly out-of-fold under BOTH 5-fold Tree-CV and Unseen-Group CV (6-plot FI LOPO,
5-site SE LOSO, 16-plot NO LOPO), optimizing exact competition evaluation-height MSE.
Generates preds/stem_nn_{train_5f,train_grp,test}.npz if run directly.

Usage: python src/stem_nn.py
"""
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import eval_stem as ES
import eval_stem_v7 as EV7
import stem_diam as SD
import stem_v3 as S3
import stem_v4 as S4


DZ = 0.10
MAX_LEN = 352  # 35.2 m, divisible by 8 for 2-level UNet


class ResBlock1D(nn.Module):
    def __init__(self, c, d=1, drop=0.15):
        super().__init__()
        self.c1 = nn.Conv1d(c, c, 3, padding=d, dilation=d)
        self.n1 = nn.GroupNorm(8, c)
        self.c2 = nn.Conv1d(c, c, 3, padding=d, dilation=d)
        self.n2 = nn.GroupNorm(8, c)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        h = self.drop(F.gelu(self.n1(self.c1(x))))
        h = self.n2(self.c2(h))
        return F.gelu(x + h)


class StemCurveNet(nn.Module):
    """1D Residual UNet + BiGRU predicting exact non-increasing stem curves on 10-cm grid."""

    def __init__(self, c_in, w=48, drop=0.15):
        super().__init__()
        self.inp = nn.Sequential(nn.Conv1d(c_in, w, 5, padding=2), nn.GroupNorm(8, w), nn.GELU())
        self.enc1 = nn.Sequential(ResBlock1D(w, 1, drop), ResBlock1D(w, 2, drop))
        self.d1 = nn.Conv1d(w, w, 4, stride=2, padding=1)
        self.enc2 = nn.Sequential(ResBlock1D(w, 1, drop), ResBlock1D(w, 2, drop))
        self.d2 = nn.Conv1d(w, w, 4, stride=2, padding=1)
        self.bot = nn.Sequential(ResBlock1D(w, 1, drop), ResBlock1D(w, 2, drop))
        self.gru = nn.GRU(w, w // 2, batch_first=True, bidirectional=True)
        self.gn = nn.GroupNorm(8, w)
        self.u2 = nn.ConvTranspose1d(w, w, 4, stride=2, padding=1)
        self.m2 = nn.Conv1d(2 * w, w, 3, padding=1)
        self.u1 = nn.ConvTranspose1d(w, w, 4, stride=2, padding=1)
        self.m1 = nn.Conv1d(2 * w, w, 3, padding=1)
        self.dec = ResBlock1D(w, 1, drop)
        # Head predicts log-scale residual correction & monotone taper curve blend
        self.head_res = nn.Conv1d(w, 1, 3, padding=1)
        self.head_dec = nn.Conv1d(w, 1, 3, padding=1)
        self.head_tip = nn.Linear(w, 1)

    def forward(self, x, base_tap, mask_tree):
        """x: (B, C, L), base_tap: (B, L), mask_tree: (B, L) 1.0 for z <= H+0.5 else 0.0."""
        h0 = self.inp(x)
        s1 = self.enc1(h0)
        s2 = self.enc2(F.gelu(self.d1(s1)))
        b = self.bot(F.gelu(self.d2(s2)))
        bg, _ = self.gru(b.transpose(1, 2))
        b = b + self.gn(bg.transpose(1, 2))
        u2 = F.gelu(self.m2(torch.cat([self.u2(b), s2], dim=1)))
        u1 = F.gelu(self.m1(torch.cat([self.u1(u2), s1], dim=1)))
        h = self.dec(u1)

        # Residual prediction over prior taper curve
        res = self.head_res(h).squeeze(1) * 0.10
        d_res = base_tap + res

        # Strictly non-increasing top-down cumulative taper branch
        raw_dec = F.softplus(self.head_dec(h).squeeze(1) - 3.5) * mask_tree * 0.05  # ~0.001..0.05 m per 10cm
        # Reverse cumsum from tree top down to z=0
        d_mono = torch.flip(torch.cumsum(torch.flip(raw_dec, dims=[1]), dim=1), dims=[1])
        # Pooled tree feature for tip diameter
        m_sum = mask_tree.sum(dim=1, keepdim=True).clamp(min=1.0)
        h_pool = (h * mask_tree.unsqueeze(1)).sum(dim=2) / m_sum
        d_tip = F.softplus(self.head_tip(h_pool) - 3.0) * 0.02 + 0.003
        d_mono = d_mono + d_tip

        pred = 0.5 * d_res + 0.5 * d_mono
        return torch.clamp(pred, min=0.002), d_mono


def build_fise_tree_tensor(tid, t, cyl_d, qp_t, whorl_h, grid_z=None):
    """Build dense (MAX_LEN, C) tensor & base taper curve for one FI/SE tree."""
    if grid_z is None:
        grid_z = np.arange(0.0, MAX_LEN * DZ - 1e-6, DZ)
    H = float(t["H"])
    gz = cyl_d[f"{tid}_gz"]
    gf = cyl_d[f"{tid}_feats"]
    ab = cyl_d[f"{tid}_taper_ab"]  # [a_cyl, b_cyl, a_low2]
    pz = cyl_d[f"{tid}_pz"]
    pp = cyl_d[f"{tid}_pipe_prof"]  # [cr50, cr75, cr90, sqrt_vol, out_above_frac]
    pg = cyl_d[f"{tid}_pipe_glob"]

    # Interpolate cyl_v2 features
    f_cyl = np.column_stack([np.interp(grid_z, gz, gf[:, j]) for j in range(gf.shape[1])])
    p_prof = np.column_stack([np.interp(grid_z, pz, pp[:, j]) for j in range(pp.shape[1])])

    # SR & srel from cache
    dsr = 2.0 * np.interp(grid_z, t["sz"], t["sr"])
    srel = np.interp(grid_z, t["sz"], t["srel"])

    # qprof from fise_qprof
    qz, qq = qp_t
    f_qp = np.column_stack([np.interp(grid_z, qz, qq[:, j]) for j in range(4)])  # q10, q25, q50, q75

    # Adaptive taper & Kozak basis
    rem = np.clip((H - grid_z) / max(0.75 * H, 0.5), 0.0, 2.0)
    tap_adapt = ab[0] * (rem ** ab[1])
    tap_72 = ab[0] * (rem ** 0.72)
    u = np.clip(grid_z / max(H, 1.0), 0.0, 1.0)
    xk = np.clip((1.0 - np.sqrt(u)) / (1.0 - np.sqrt(0.10)), 0.0, 1.6)
    kozak = ab[2] * (xk ** 0.85)

    # Whorl heatmap on 1cm grid -> smoothed 1cm then interpolated to 10cm grid
    zb_w = np.arange(0.0, len(whorl_h)) * 0.01 if len(whorl_h) > int(H * 60) else np.arange(0.0, len(whorl_h)) * 0.02
    ws3 = gaussian_filter1d(whorl_h.astype(np.float32), sigma=3.0)
    ws8 = gaussian_filter1d(whorl_h.astype(np.float32), sigma=8.0)
    wh_i = np.interp(grid_z, zb_w, ws3)
    wh_s = np.interp(grid_z, zb_w, ws8)

    mask = (grid_z <= H + 0.5).astype(np.float32)
    is_se = 1.0 if SD.source_of(tid) == "SE" else 0.0

    X = np.column_stack([
        f_cyl[:, :4] - tap_adapt[:, None],   # c50, brkM, sec50, c35 diffs (4)
        f_cyl[:, 9:11] - tap_adapt[:, None], # env_cyl, env_p35 diffs (2)
        f_cyl[:, 4:9],                       # az_cov, bark_frac, resid, shift, tilt (5)
        dsr - tap_adapt,                     # sr diff (1)
        srel,                                # (1)
        f_qp[:, :3] - tap_adapt[:, None],    # qp q10, q25, q50 diffs (3)
        tap_adapt,                           # (1)
        tap_72 - tap_adapt,                  # (1)
        kozak - tap_adapt,                   # (1)
        p_prof[:, 0], p_prof[:, 1], p_prof[:, 2], p_prof[:, 3] / 10.0, p_prof[:, 4],  # pipe (5)
        wh_i, wh_s,                          # whorls (2)
        grid_z / max(H, 1.0),                # rel z (1)
        np.clip(H - grid_z, 0.0, 35.0) / 10.0,  # (1)
        np.full(MAX_LEN, H / 25.0),          # (1)
        (grid_z >= pg[4]).astype(np.float32),  # in crown (1)
        np.full(MAX_LEN, is_se),             # (1)
        mask,                                # (1)
    ]).astype(np.float32)
    return X * mask[:, None], tap_adapt.astype(np.float32), mask


def eval_grid_targets(zr, dr):
    """Exact scorer evaluation heights h = [0.6, 1.3, 2, 3, ...] within [zr.min, zr.max]."""
    h = np.concatenate([[0.6, 1.3], np.arange(2.0, np.floor(zr.max()) + 1e-9, 1.0)])
    h = h[(h >= zr.min() - 1e-9) & (h <= zr.max() + 1e-9)]
    d_ref = np.interp(h, zr, dr)
    return h.astype(np.float32), d_ref.astype(np.float32)


def train_predict_split(tids_tr, tids_val, items, refs2, epochs=110, seeds=(0, 1, 2), dev="cuda"):
    """Train StemCurveNet on tids_tr and predict smoothed monotone curve on tids_val."""
    X_tr = np.stack([items[t][0] for t in tids_tr])  # (N, L, C)
    mu = X_tr.mean(axis=(0, 1), keepdims=True)
    sd = np.maximum(X_tr.std(axis=(0, 1), keepdims=True), 1e-3)
    X_tr_n = np.transpose((X_tr - mu) / sd, (0, 2, 1))
    B_tr = np.stack([items[t][1] for t in tids_tr])
    M_tr = np.stack([items[t][2] for t in tids_tr])

    # Precompute exact eval-height & ref-row sparse linear indices + values
    h_idx_l, h_ref_l = [], []
    for t in tids_tr:
        h, d_ref = eval_grid_targets(*refs2[t])
        # Also add ref rows for slightly denser height supervision
        zr, dr = refs2[t]
        h_all = np.concatenate([h, zr])
        d_all = np.concatenate([d_ref, dr])
        # Linear interpolation index and fraction on 10cm grid
        idx_f = np.clip(h_all / DZ, 0.0, MAX_LEN - 1.001)
        h_idx_l.append(idx_f.astype(np.float32))
        h_ref_l.append(d_all.astype(np.float32))

    X_va = np.stack([items[t][0] for t in tids_val])
    X_va_n = np.transpose((X_va - mu) / sd, (0, 2, 1))
    B_va = np.stack([items[t][1] for t in tids_val])
    M_va = np.stack([items[t][2] for t in tids_val])

    xt = torch.tensor(X_tr_n, device=dev)
    bt = torch.tensor(B_tr, device=dev)
    mt = torch.tensor(M_tr, device=dev)
    xv = torch.tensor(X_va_n, device=dev)
    bv = torch.tensor(B_va, device=dev)
    mv = torch.tensor(M_va, device=dev)

    # Pad supervision points cleanly into tensors
    max_p = max(len(x) for x in h_idx_l)
    p_i0 = torch.zeros((len(tids_tr), max_p), dtype=torch.long, device=dev)
    p_fr = torch.zeros((len(tids_tr), max_p), dtype=torch.float32, device=dev)
    p_tg = torch.zeros((len(tids_tr), max_p), dtype=torch.float32, device=dev)
    p_wt = torch.zeros((len(tids_tr), max_p), dtype=torch.float32, device=dev)
    for bi, (hf, df) in enumerate(zip(h_idx_l, h_ref_l)):
        np_b = len(hf)
        i0 = np.floor(hf).astype(np.int64)
        p_i0[bi, :np_b] = torch.tensor(i0, device=dev)
        p_fr[bi, :np_b] = torch.tensor(hf - i0, device=dev)
        p_tg[bi, :np_b] = torch.tensor(df, device=dev)
        # Weight eval points vs raw ref points (~50/50)
        nh = len(eval_grid_targets(*refs2[tids_tr[bi]])[0])
        w_arr = np.ones(np_b, dtype=np.float32)
        w_arr[:nh] = 1.5
        w_arr[nh:] = 0.5
        p_wt[bi, :np_b] = torch.tensor(w_arr, device=dev)

    preds_sum = np.zeros((len(tids_val), MAX_LEN), dtype=np.float64)
    c_in = X_tr_n.shape[1]
    b_rows = torch.arange(len(tids_tr), device=dev)[:, None]

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = StemCurveNet(c_in, w=48, drop=0.18).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

        net.train()
        bs = min(32, len(tids_tr))
        n_tr = len(tids_tr)
        for ep in range(epochs):
            perm = torch.randperm(n_tr, device=dev)
            for s in range(0, n_tr, bs):
                idx = perm[s:s + bs]
                pred, d_mono = net(xt[idx], bt[idx], mt[idx])
                bi_p0 = p_i0[idx]
                bi_fr = p_fr[idx]
                # Linearly interpolate pred at supervision heights
                p_val = (1.0 - bi_fr) * pred.gather(1, bi_p0) + bi_fr * pred.gather(1, bi_p0 + 1)
                loss_eval = (((p_val - p_tg[idx]) ** 2) * p_wt[idx]).sum() / p_wt[idx].sum().clamp(min=1.0)
                pm_val = (1.0 - bi_fr) * d_mono.gather(1, bi_p0) + bi_fr * d_mono.gather(1, bi_p0 + 1)
                loss_mono = (((pm_val - p_tg[idx]) ** 2) * p_wt[idx]).sum() / p_wt[idx].sum().clamp(min=1.0)
                # Gentle 2nd-difference curvature penalty
                d2 = pred[:, 2:] - 2.0 * pred[:, 1:-1] + pred[:, :-2]
                m2 = mt[idx, 2:] * mt[idx, 1:-1] * mt[idx, :-2]
                loss_sm = ((d2 ** 2) * m2).sum() / m2.sum().clamp(min=1.0)
                loss = 0.75 * loss_eval + 0.25 * loss_mono + 2.0 * loss_sm
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()

        net.eval()
        with torch.no_grad():
            pv, _ = net(xv, bv, mv)
            preds_sum += pv.cpu().numpy()

    preds = preds_sum / len(seeds)
    grid_z = np.arange(0.0, MAX_LEN * DZ - 1e-6, DZ)
    out = {}
    for i, tid in enumerate(tids_val):
        zz = ES.grid(items[tid][3], 0.5)
        D = np.interp(zz, grid_z, preds[i])
        D = ES.iso_dec(np.maximum(D, 0.005), np.ones(len(zz)))
        out[tid] = (zz, D)
    return out


def main():
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"StemCurveNet device={dev}", flush=True)
    trees = SD.load("train")
    test = SD.load("test")
    refs2, _ = ES.read_refs(ES.V2)
    w = ES.test_weights(trees, refs2, test)
    c2_tr = S3.load_c2("train")
    fise_tr = sorted([t for t in trees if SD.source_of(t) in ("FI", "SE") and t in refs2])
    qp_tr = S3.extract_fise_qprof("train", fise_tr, c2_tr)
    cyl_tr = np.load(ROOT / "preds" / "stem_cyl_v2_train.npz")
    oof_w = dict(np.load(ROOT / "preds" / "oof_v10_pure.npz"))

    items = {}
    for tid in fise_tr:
        X, b, m = build_fise_tree_tensor(tid, trees[tid], cyl_tr, qp_tr[tid], oof_w[tid])
        items[tid] = (X, b, m, trees[tid])

    if "--save" in sys.argv:
        profs_5f = {}
        split_5f = {t: zlib.crc32(t.encode()) % 5 for t in fise_tr}
        for sv in sorted(set(split_5f.values())):
            tr = [t for t in fise_tr if split_5f[t] != sv]
            va = [t for t in fise_tr if split_5f[t] == sv]
            profs_5f.update(train_predict_split(tr, va, items, refs2, epochs=80, seeds=(0, 1), dev=dev))
        for src in ("FI", "SE"):
            e = np.concatenate([ES.eval_points(refs2[t], profs_5f[t])[0] for t in fise_tr if SD.source_of(t) == src])
            print(f"  StemCurveNet 5f  {src}: rmse={np.sqrt(np.mean(e**2)):.5f} bias={np.mean(e):+.5f}", flush=True)

        profs_grp = {}
        split_grp = {t: EV7.group_of(t) for t in fise_tr}
        for sv in sorted(set(split_grp.values())):
            tr = [t for t in fise_tr if split_grp[t] != sv]
            va = [t for t in fise_tr if split_grp[t] == sv]
            profs_grp.update(train_predict_split(tr, va, items, refs2, epochs=80, seeds=(0, 1), dev=dev))
        for src in ("FI", "SE"):
            e = np.concatenate([ES.eval_points(refs2[t], profs_grp[t])[0] for t in fise_tr if SD.source_of(t) == src])
            print(f"  StemCurveNet grp {src}: rmse={np.sqrt(np.mean(e**2)):.5f} bias={np.mean(e):+.5f}", flush=True)

        # Predict test trees
        c2_te = S3.load_c2("test")
        fise_te = sorted([t for t in test if SD.source_of(t) in ("FI", "SE")])
        qp_te = S3.extract_fise_qprof("test", fise_te, c2_te)
        cyl_te = np.load(ROOT / "preds" / "stem_cyl_v2_test.npz")
        te_w = dict(np.load(ROOT / "preds" / "test_heat_v10_pure.npz"))
        items_all = dict(items)
        for tid in fise_te:
            X, b, m = build_fise_tree_tensor(tid, test[tid], cyl_te, qp_te[tid], te_w[tid])
            items_all[tid] = (X, b, m, test[tid])
        profs_te = train_predict_split(fise_tr, fise_te, items_all, refs2, epochs=80, seeds=(0, 1), dev=dev)

        save_d = {}
        for tid, (zz, D) in profs_5f.items():
            save_d[f"5f_z_{tid}"] = zz.astype(np.float32)
            save_d[f"5f_d_{tid}"] = D.astype(np.float32)
        for tid, (zz, D) in profs_grp.items():
            save_d[f"grp_z_{tid}"] = zz.astype(np.float32)
            save_d[f"grp_d_{tid}"] = D.astype(np.float32)
        for tid, (zz, D) in profs_te.items():
            save_d[f"te_z_{tid}"] = zz.astype(np.float32)
            save_d[f"te_d_{tid}"] = D.astype(np.float32)
        np.savez_compressed(ROOT / "preds" / "stem_nn_fise.npz", **save_d)
        print(f"Saved preds/stem_nn_fise.npz in {time.time()-t0:.1f}s", flush=True)
        return

    for mode in ("5f", "grp"):
        split_t = {t: (zlib.crc32(t.encode()) % 5 if mode == "5f" else EV7.group_of(t)) for t in fise_tr}
        profs = {}
        for sv in sorted(set(split_t.values())):
            tr = [t for t in fise_tr if split_t[t] != sv]
            va = [t for t in fise_tr if split_t[t] == sv]
            profs.update(train_predict_split(tr, va, items, refs2, epochs=110, seeds=(0, 1, 2), dev=dev))
        for src in ("FI", "SE"):
            e = np.concatenate([ES.eval_points(refs2[t], profs[t])[0] for t in fise_tr if SD.source_of(t) == src])
            print(f"  StemCurveNet {mode:3s} {src}: rmse={np.sqrt(np.mean(e**2)):.5f} mae={np.mean(np.abs(e)):.5f} bias={np.mean(e):+.5f}", flush=True)
    print(f"Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
