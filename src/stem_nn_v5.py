"""Phase 4A (v16): 0%-Intensity Scale-Invariant StemCurveNet-v5 (FI/SE) & StemCurveNet-NO-v2 (NO).

Key design guarantees:
1. Strictly 0% .laz intensity across every tensor channel (drops cyl4 f3[:, 13:15] and nv3 prof[:, 7]).
2. Dimensionless scale-invariant representations (diameter ratios normalized by tree anchor,
   relative height z/H & (1-z/H)^0.72, zero raw z or H in meters).
3. Multiplicative log-ratio head `d_res = anchor * exp(0.45 * tanh(res))` blended with a normalized
   top-down monotone taper branch `d_mono = anchor_dbh * (r_mono + d_tip_rel)`.
4. Diameter-scale jitter training augmentation (`s ~ Uniform(0.70, 1.15)` FI/SE, `(0.75, 1.15)` NO)
   so thinner test stems extrapolate cleanly without positive upper-crown bias.
5. Split-matched v16_pure whorl heatmaps (`oof_v16_pure` / `_grp`, `test_heat_v16_pure`).

Usage:
  e:\\coda\\.venv\\Scripts\\python.exe src/stem_nn_v5.py
"""
import os

os.environ["PYTHONWARNINGS"] = "ignore"

import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d
from sklearn.ensemble import HistGradientBoostingRegressor

torch.backends.cudnn.benchmark = False

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import eval_stem as ES
import eval_stem_v7 as EV7
import eval_stem_var as EV
import stem_diam as SD
import stem_nn as SNN
import stem_v3 as S3

DZ = SNN.DZ
MAX_LEN = SNN.MAX_LEN
GRID_Z = np.arange(0.0, MAX_LEN * DZ - 1e-6, DZ, dtype=np.float64)


class StemCurveNetV5(nn.Module):
    """Scale-invariant 1D ResUNet + BiGRU with multiplicative log-ratio & monotone branches."""

    def __init__(self, c_in: int, w: int = 48, drop: float = 0.18):
        super().__init__()
        self.inp = nn.Sequential(nn.Conv1d(c_in, w, 5, padding=2), nn.GroupNorm(8, w), nn.GELU())
        self.enc1 = nn.Sequential(SNN.ResBlock1D(w, 1, drop), SNN.ResBlock1D(w, 2, drop))
        self.d1 = nn.Conv1d(w, w, 4, stride=2, padding=1)
        self.enc2 = nn.Sequential(SNN.ResBlock1D(w, 1, drop), SNN.ResBlock1D(w, 2, drop))
        self.d2 = nn.Conv1d(w, w, 4, stride=2, padding=1)
        self.bot = nn.Sequential(SNN.ResBlock1D(w, 1, drop), SNN.ResBlock1D(w, 2, drop))
        self.gru = nn.GRU(w, w // 2, batch_first=True, bidirectional=True)
        self.gn = nn.GroupNorm(8, w)
        self.u2 = nn.ConvTranspose1d(w, w, 4, stride=2, padding=1)
        self.m2 = nn.Conv1d(2 * w, w, 3, padding=1)
        self.u1 = nn.ConvTranspose1d(w, w, 4, stride=2, padding=1)
        self.m1 = nn.Conv1d(2 * w, w, 3, padding=1)
        self.dec = SNN.ResBlock1D(w, 1, drop)
        self.head_res = nn.Conv1d(w, 1, 3, padding=1)
        self.head_dec = nn.Conv1d(w, 1, 3, padding=1)
        self.head_tip = nn.Linear(w, 1)

    def forward(self, x, anchor, anchor_dbh, mask_tree):
        """x: (B, C, L), anchor: (B, L), anchor_dbh: (B,), mask_tree: (B, L)."""
        h0 = self.inp(x)
        s1 = self.enc1(h0)
        s2 = self.enc2(F.gelu(self.d1(s1)))
        b = self.bot(F.gelu(self.d2(s2)))
        bg, _ = self.gru(b.transpose(1, 2))
        b = b + self.gn(bg.transpose(1, 2))
        u2 = F.gelu(self.m2(torch.cat([self.u2(b), s2], dim=1)))
        u1 = F.gelu(self.m1(torch.cat([self.u1(u2), s1], dim=1)))
        h = self.dec(u1)

        delta = 0.45 * torch.tanh(self.head_res(h).squeeze(1))
        d_res = anchor * torch.exp(delta)

        raw_dec = F.softplus(self.head_dec(h).squeeze(1) - 3.5) * mask_tree * 0.15
        r_mono = torch.flip(torch.cumsum(torch.flip(raw_dec, dims=[1]), dim=1), dims=[1])
        m_sum = mask_tree.sum(dim=1, keepdim=True).clamp(min=1.0)
        h_pool = (h * mask_tree.unsqueeze(1)).sum(dim=2) / m_sum
        d_tip_rel = F.softplus(self.head_tip(h_pool) - 3.5) * 0.10 + 0.01
        d_mono = anchor_dbh.unsqueeze(1) * (r_mono + d_tip_rel)

        pred = torch.clamp(0.55 * d_res + 0.45 * d_mono, min=0.002)
        return pred, d_mono


def _whorl_feats_1d(wh: np.ndarray, zb_h: np.ndarray, grid_z: np.ndarray, mask: np.ndarray) -> np.ndarray:
    zb = zb_h.astype(np.float64)
    w_raw = np.asarray(wh, dtype=np.float64)
    if len(w_raw) != len(zb):
        zb = np.linspace(float(zb[0]), float(zb[-1]), len(w_raw))
    w_s3 = gaussian_filter1d(w_raw.astype(np.float32), sigma=3.0).astype(np.float64)
    w_s8 = gaussian_filter1d(w_raw.astype(np.float32), sigma=8.0).astype(np.float64)
    wz3 = np.interp(grid_z, zb, w_s3) * mask
    wz8 = np.interp(grid_z, zb, w_s8) * mask
    rev_cum = np.cumsum(wz3[::-1])[::-1] * 0.05
    return np.column_stack([wz3, wz8, rev_cum]).astype(np.float32)


def _ratio(d_col: np.ndarray, anchor: np.ndarray, lo: float = -1.5, hi: float = 1.5) -> np.ndarray:
    return np.clip(d_col / anchor - 1.0, lo, hi).astype(np.float32)


def build_fise_v5_tensor(tid, t, cyl4_d, cyl5_d, w3d_d, qp_t, whorl_h, zb_h):
    """Build strictly 0%-intensity, multiplicatively scale-invariant FI/SE tensor."""
    H = max(float(t["H"]), 1.0)
    mask = (GRID_Z <= H + 0.5).astype(np.float32)

    gz = cyl4_d[f"{tid}_gz"].astype(np.float64)
    gf = cyl4_d[f"{tid}_feats"].astype(np.float64)
    f3 = cyl4_d[f"{tid}_f3"].astype(np.float64)
    ab = cyl4_d[f"{tid}_taper_ab"].astype(np.float64)
    pz = cyl4_d[f"{tid}_pz"].astype(np.float64)
    pp = cyl4_d[f"{tid}_pipe_prof"].astype(np.float64)
    pg = cyl4_d[f"{tid}_pipe_glob"].astype(np.float64)
    g3 = cyl4_d[f"{tid}_g3"].astype(np.float64)

    gf_g = np.column_stack([np.interp(GRID_Z, gz, gf[:, j]) for j in range(gf.shape[1])])
    f3_g = np.column_stack([np.interp(GRID_Z, gz, f3[:, j]) for j in range(f3.shape[1])])
    pp_g = np.column_stack([np.interp(GRID_Z, pz, pp[:, j]) for j in range(pp.shape[1])])

    gz5 = cyl5_d[f"{tid}_gz"].astype(np.float64)
    f5 = cyl5_d[f"{tid}_v5_f"].astype(np.float64)
    f5_g = np.column_stack([np.interp(GRID_Z, gz5, f5[:, j]) for j in range(f5.shape[1])])

    dsr = 2.0 * np.interp(GRID_Z, t["sz"], t["sr"])
    srel = np.interp(GRID_Z, t["sz"], t["srel"])
    qz, qq = qp_t
    qp_g = np.column_stack([np.interp(GRID_Z, qz, qq[:, j]) for j in range(3)])

    zr = GRID_Z / H
    rem = np.clip(1.0 - zr, 0.0, 2.0)
    rem_t = np.clip((H - GRID_Z) / max(0.75 * H, 0.5), 0.0, 2.0)
    tap_adapt = ab[0] * (rem_t ** ab[1])
    tap_72 = ab[0] * (rem_t ** 0.72)
    u = np.clip(zr, 0.0, 1.0)
    xk = np.clip((1.0 - np.sqrt(u)) / (1.0 - np.sqrt(0.10)), 0.0, 1.6)
    kozak = ab[2] * (xk ** 0.85)

    # Smooth monotone anchor blending adaptive taper & cyl4 monotone bark envelope
    anchor = ES.iso_dec(np.maximum(0.5 * tap_adapt + 0.5 * gf_g[:, 9], 0.015), np.ones(MAX_LEN)).astype(np.float64)
    anchor_dbh = max(float(np.interp(1.3, GRID_Z, anchor)), 0.02)

    w_zb = w3d_d[f"{tid}_zb"].astype(np.float64)
    w_W = w3d_d[f"{tid}_W"].astype(np.float64)
    w_sel = np.column_stack([np.interp(GRID_Z, w_zb, w_W[:, c]) for c in (0, 1, 5, 8)])
    wf = _whorl_feats_1d(whorl_h, zb_h, GRID_Z, mask)

    # Strictly 0% intensity (skip f3[:, 13:15] and g3[2:4]) and zero raw z/H
    cols = [
        # cyl4 diameter ratios (6)
        *[_ratio(gf_g[:, j], anchor) for j in (0, 1, 2, 3, 9, 10)],
        # cyl4 quality + normalized geometry (5)
        gf_g[:, 4], gf_g[:, 5], np.clip(gf_g[:, 6] / anchor, 0.0, 2.0),
        np.clip(gf_g[:, 7] / anchor, 0.0, 2.0), gf_g[:, 8],
        # cyl4 f3 diameter ratios excluding intensity cols 13:15 (6)
        *[_ratio(f3_g[:, j], anchor) for j in (4, 5, 7, 8, 11, 2)],
        # cyl4 f3 dimensionless wood/azimuth + normalized pipe-voxel ratios (4)
        f3_g[:, 6], f3_g[:, 10],
        np.clip(f3_g[:, 15] / max(float(g3[0]), 0.1), 0.0, 2.0),
        np.clip(f3_g[:, 16] / max(float(g3[1]), 0.1), 0.0, 2.0),
        # cyl5 3D-wood diameter ratios (8)
        *[_ratio(f5_g[:, j], anchor) for j in (0, 1, 2, 3, 4, 5, 12, 13)],
        # cyl5 quality & normalized caliper geometry (6)
        f5_g[:, 6], _ratio(f5_g[:, 7], anchor), f5_g[:, 8], f5_g[:, 9], f5_g[:, 10],
        np.clip(f5_g[:, 11] / anchor, 0.0, 2.0),
        # cache sr, qprof, taper basis ratios (9)
        _ratio(dsr, anchor), srel,
        *[_ratio(qp_g[:, j], anchor) for j in range(3)],
        _ratio(tap_adapt, anchor), _ratio(tap_72, anchor), _ratio(kozak, anchor),
        pp_g[:, 0], pp_g[:, 1], pp_g[:, 2],
        np.clip(pp_g[:, 3] / max(float(pp_g[0, 3]), 0.1), 0.0, 2.0), pp_g[:, 4],
        # wood3d & v16_pure whorls (7)
        w_sel[:, 0], w_sel[:, 1], w_sel[:, 2], w_sel[:, 3],
        wf[:, 0], wf[:, 1], wf[:, 2],
        # dimensionless position & species (6)
        np.clip(zr, 0.0, 1.5), np.clip(rem, 0.0, 1.0), np.clip(rem, 0.0, 1.0) ** 0.72,
        (GRID_Z >= pg[4]).astype(np.float32),
        np.full(MAX_LEN, 1.0 if SD.source_of(tid) == "SE" else 0.0, dtype=np.float32),
        mask,
    ]
    X = np.column_stack(cols).astype(np.float32) * mask[:, None]
    assert np.all(np.isfinite(X)), f"Non-finite v5 FI/SE tensor on {tid}"
    return X, anchor.astype(np.float32), np.float32(anchor_dbh), mask


def _fit_stage1_priors(trees, test, r, tids_eval_tr, tids_eval_te):
    tids_all = sorted(trees)
    X8, y8, _, g8, _ = SD.train_rows(trees, r)
    hx_l, hy_l, hg_l = [], [], []
    for tid, gr in r.groupby("TreeID"):
        if tid in trees:
            hx_l.append(EV.honly_feats(trees[tid], tid, gr.Z.values))
            hy_l.append(gr.D.values)
            hg_l += [tid] * len(gr)
    Xh, yh = np.vstack(hx_l), np.concatenate(hy_l)

    def _fit_hgb(m_tr):
        return HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
            min_samples_leaf=20, l2_regularization=1.0, random_state=0,
        ).fit(Xh[m_tr], yh[m_tr])

    fold_t = {t: zlib.crc32(t.encode()) % 5 for t in tids_all}
    f8 = np.array([fold_t[t] for t in g8])
    fh = np.array([fold_t[t] for t in hg_l])
    m8_5 = [SD.model().fit(X8[f8 != k], y8[f8 != k]) for k in range(5)]
    mh_5 = [_fit_hgb(fh != k) for k in range(5)]

    pri5 = {}
    for t in tids_eval_tr:
        f = fold_t[t]
        F8, df = SD.feats(trees[t], t, GRID_Z)
        d8 = np.maximum(df + m8_5[f].predict(F8), 0.005)
        dh = np.maximum(mh_5[f].predict(EV.honly_feats(trees[t], t, GRID_Z)), 0.005)
        pri5[t] = (d8, dh)

    prite = {}
    for t in tids_eval_te:
        F8, df = SD.feats(test[t], t, GRID_Z)
        d8 = np.mean([np.maximum(df + m.predict(F8), 0.005) for m in m8_5], axis=0)
        dh = np.mean([np.maximum(m.predict(EV.honly_feats(test[t], t, GRID_Z)), 0.005) for m in mh_5], axis=0)
        prite[t] = (d8, dh)

    grp_t = {t: EV7.group_of(t) for t in tids_all}
    g8_grp = np.array([grp_t[t] for t in g8])
    gh_grp = np.array([grp_t[t] for t in hg_l])
    prigrp = {}
    for g_val in sorted({grp_t[t] for t in tids_eval_tr}):
        m8_g = SD.model().fit(X8[g8_grp != g_val], y8[g8_grp != g_val])
        mh_g = _fit_hgb(gh_grp != g_val)
        for t in tids_eval_tr:
            if grp_t[t] != g_val:
                continue
            F8, df = SD.feats(trees[t], t, GRID_Z)
            d8 = np.maximum(df + m8_g.predict(F8), 0.005)
            dh = np.maximum(mh_g.predict(EV.honly_feats(trees[t], t, GRID_Z)), 0.005)
            prigrp[t] = (d8, dh)

    return pri5, prigrp, prite


def build_no_v2_tensor(tid, t, no_rich_t, c4_no, nv3_no, d8, dh, whorl_h, zb_h):
    """Build strictly 0%-intensity, scale-invariant UAV NO tensor (excludes nv3 prof[:, 7])."""
    H = max(float(t["H"]), 1.0)
    mask = (GRID_Z <= H + 0.5).astype(np.float32)

    anchor = ES.iso_dec(np.maximum(0.6 * d8 + 0.4 * dh, 0.015), np.ones(MAX_LEN)).astype(np.float64)
    anchor_dbh = max(float(np.interp(1.3, GRID_Z, anchor)), 0.02)

    zr = GRID_Z / H
    rem = np.clip(1.0 - zr, 0.0, 1.5)
    r50 = rem ** 0.50
    r72 = rem ** 0.72
    r90 = rem ** 0.90
    u = np.clip(zr, 0.0, 1.0)
    xk = np.clip((1.0 - np.sqrt(u)) / (1.0 - np.sqrt(0.10)), 0.0, 1.6)

    lq = S3.no_local_q(t, no_rich_t, GRID_Z)
    dsr = 2.0 * np.interp(GRID_Z, t["sz"], t["sr"])
    srel = np.interp(GRID_Z, t["sz"], t["srel"])

    qf = no_rich_t["glob"]
    ng = c4_no[f"{tid}_g"]
    nz, nf = c4_no[f"{tid}_z"], c4_no[f"{tid}_f"]
    nf21 = np.interp(GRID_Z, nz, nf[:, 21])
    nf25 = np.interp(GRID_Z, nz, nf[:, 25])
    nf21_n = np.clip(nf21 / max(float(nf21.max()), 0.1), 0.0, 2.0)
    nf25_n = np.clip(nf25 / max(float(nf25.max()), 0.1), 0.0, 2.0)

    pz = nv3_no[f"{tid}_gz"]
    pf = nv3_no[f"{tid}_prof"]
    gv3 = nv3_no[f"{tid}_glob"]
    # Strictly cols 0..6 (pure voxel/CPA geometry; excludes col 7 intensity `int_in`!)
    pv = np.column_stack([np.interp(GRID_Z, pz, pf[:, j]) for j in range(7)])
    pv_n = np.column_stack([np.clip(pv[:, j] / max(float(pv[:, j].max()), 0.1), 0.0, 2.0) for j in range(7)])

    wf = _whorl_feats_1d(whorl_h, zb_h, GRID_Z, mask)

    cols = [
        _ratio(d8, anchor), _ratio(dh, anchor), _ratio(dsr, anchor), srel,
        _ratio(lq[:, 0], anchor), _ratio(lq[:, 1], anchor), lq[:, 2], lq[:, 3],
        # Lower-stem diameter proxy taper ratios vs anchor
        *[_ratio(float(gv3[j]) * r72, anchor) for j in (10, 11, 12)],
        *[_ratio(float(qf[j]) * r72, anchor) for j in (1, 8, 11, 15)],
        *[_ratio(float(ng[j]) * r72, anchor) for j in (7, 8, 13)],
        # Normalized 3D voxel & CPA profiles (zero raw scale)
        *[pv_n[:, j] for j in range(7)],
        nf21_n, nf25_n,
        # Dimensionless foliage/crown scalars (g[13..18]) & ratios to anchor_dbh
        np.full(MAX_LEN, float(gv3[10]) / anchor_dbh - 1.0, dtype=np.float32),
        np.full(MAX_LEN, float(gv3[11]) / anchor_dbh - 1.0, dtype=np.float32),
        *[np.full(MAX_LEN, float(gv3[j]), dtype=np.float32) for j in range(13, 19)],
        # Whorls & dimensionless height
        wf[:, 0], wf[:, 1], wf[:, 2],
        np.clip(zr, 0.0, 1.5), np.clip(rem, 0.0, 1.0), r50, r72, r90,
        np.maximum(zr - 0.75, 0.0), np.maximum(zr - 0.85, 0.0), xk, mask,
    ]
    X = np.column_stack(cols).astype(np.float32) * mask[:, None]
    assert np.all(np.isfinite(X)), f"Non-finite NO v2 tensor on {tid}"
    return X, anchor.astype(np.float32), np.float32(anchor_dbh), mask


def train_predict_v5(
    tids_tr, tids_val, items, refs2, epochs=95, seeds=(0, 1, 2),
    scale_jitter=(0.70, 1.15), dev="cuda",
):
    X_tr = np.stack([items[t][0] for t in tids_tr])
    mu = X_tr.mean(axis=(0, 1), keepdims=True)
    sd = np.maximum(X_tr.std(axis=(0, 1), keepdims=True), 1e-3)
    X_tr_n = np.transpose((X_tr - mu) / sd, (0, 2, 1))
    A_tr = np.stack([items[t][1] for t in tids_tr])
    D_tr = np.array([items[t][2] for t in tids_tr], dtype=np.float32)
    M_tr = np.stack([items[t][3] for t in tids_tr])

    h_idx_l, h_ref_l, h_wt_l = [], [], []
    for t in tids_tr:
        h, d_ref = SNN.eval_grid_targets(*refs2[t])
        zr, dr = refs2[t]
        h_all = np.concatenate([h, zr])
        d_all = np.concatenate([d_ref, dr])
        w_all = np.empty(len(h_all), dtype=np.float32)
        w_all[:len(h)] = 1.5
        w_all[len(h):] = 0.5
        h_idx_l.append(np.clip(h_all / DZ, 0.0, MAX_LEN - 1.001).astype(np.float32))
        h_ref_l.append(d_all.astype(np.float32))
        h_wt_l.append(w_all)

    X_va = np.stack([items[t][0] for t in tids_val])
    X_va_n = np.transpose((X_va - mu) / sd, (0, 2, 1))
    A_va = torch.tensor(np.stack([items[t][1] for t in tids_val]), device=dev)
    D_va = torch.tensor(np.array([items[t][2] for t in tids_val], dtype=np.float32), device=dev)
    M_va = torch.tensor(np.stack([items[t][3] for t in tids_val]), device=dev)
    xv = torch.tensor(X_va_n, device=dev)

    xt = torch.tensor(X_tr_n, device=dev)
    at = torch.tensor(A_tr, device=dev)
    dt = torch.tensor(D_tr, device=dev)
    mt = torch.tensor(M_tr, device=dev)

    max_p = max(len(x) for x in h_idx_l)
    n_tr = len(tids_tr)
    p_i0 = torch.zeros((n_tr, max_p), dtype=torch.long, device=dev)
    p_fr = torch.zeros((n_tr, max_p), dtype=torch.float32, device=dev)
    p_tg = torch.zeros((n_tr, max_p), dtype=torch.float32, device=dev)
    p_wt = torch.zeros((n_tr, max_p), dtype=torch.float32, device=dev)
    for bi, (hf, df, wf) in enumerate(zip(h_idx_l, h_ref_l, h_wt_l)):
        np_b = len(hf)
        i0 = np.floor(hf).astype(np.int64)
        p_i0[bi, :np_b] = torch.tensor(i0, device=dev)
        p_fr[bi, :np_b] = torch.tensor(hf - i0, device=dev)
        p_tg[bi, :np_b] = torch.tensor(df, device=dev)
        p_wt[bi, :np_b] = torch.tensor(wf, device=dev)

    preds_sum = np.zeros((len(tids_val), MAX_LEN), dtype=np.float64)
    c_in = X_tr_n.shape[1]
    s_lo, s_hi = scale_jitter

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = StemCurveNetV5(c_in, w=48, drop=0.18).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

        net.train()
        bs = min(32, n_tr)
        for _ in range(epochs):
            perm = torch.randperm(n_tr, device=dev)
            for s in range(0, n_tr, bs):
                idx = perm[s:s + bs]
                s_jit = s_lo + (s_hi - s_lo) * torch.rand(len(idx), device=dev)
                x_b = xt[idx] + 0.015 * torch.randn_like(xt[idx]) * mt[idx].unsqueeze(1)
                a_b = at[idx] * s_jit.unsqueeze(1)
                d_b = dt[idx] * s_jit
                tg_b = p_tg[idx] * s_jit.unsqueeze(1)

                pred, d_mono = net(x_b, a_b, d_b, mt[idx])
                bi_p0, bi_fr, w_b = p_i0[idx], p_fr[idx], p_wt[idx]
                w_sum = w_b.sum().clamp(min=1.0)
                p_val = (1.0 - bi_fr) * pred.gather(1, bi_p0) + bi_fr * pred.gather(1, bi_p0 + 1)
                loss_mse = (((p_val - tg_b) ** 2) * w_b).sum() / w_sum
                loss_hub = (F.smooth_l1_loss(p_val, tg_b, reduction="none", beta=0.008) * w_b).sum() / w_sum
                loss_eval = 0.70 * loss_mse + 0.30 * loss_hub

                pm_val = (1.0 - bi_fr) * d_mono.gather(1, bi_p0) + bi_fr * d_mono.gather(1, bi_p0 + 1)
                loss_mono = (((pm_val - tg_b) ** 2) * w_b).sum() / w_sum

                pred_rel = pred / d_b.unsqueeze(1).clamp(min=0.02)
                d2_rel = pred_rel[:, 2:] - 2.0 * pred_rel[:, 1:-1] + pred_rel[:, :-2]
                m2 = mt[idx, 2:] * mt[idx, 1:-1] * mt[idx, :-2]
                loss_sm = ((d2_rel ** 2) * m2).sum() / m2.sum().clamp(min=1.0)

                loss = 0.75 * loss_eval + 0.25 * loss_mono + 0.12 * loss_sm
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()

        net.eval()
        with torch.no_grad():
            pv, _ = net(xv, A_va, D_va, M_va)
            preds_sum += pv.cpu().numpy()

    preds = preds_sum / len(seeds)
    out = {}
    for i, tid in enumerate(tids_val):
        zz = ES.grid(items[tid][4], 0.5)
        D = np.interp(zz, GRID_Z, preds[i])
        out[tid] = (zz, ES.iso_dec(np.maximum(D, 0.005), np.ones(len(zz))))
    return out


def _save_nn_npz(path: Path, profs_5f, profs_grp, profs_te):
    save_d = {}
    for pfx, profs in (("5f", profs_5f), ("grp", profs_grp), ("te", profs_te)):
        for tid, (zz, D) in profs.items():
            save_d[f"{pfx}_z_{tid}"] = zz.astype(np.float32)
            save_d[f"{pfx}_d_{tid}"] = D.astype(np.float32)
    np.savez_compressed(path, **save_d)


def main():
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"stem_nn_v5 device={dev}", flush=True)

    trees = SD.load("train")
    test = SD.load("test")
    refs2, r = ES.read_refs(ES.V2)
    c2_tr = S3.load_c2("train")
    c2_te = S3.load_c2("test")

    wh5_tr = dict(np.load(ROOT / "preds" / "oof_v16_pure.npz"))
    whg_tr = dict(np.load(ROOT / "preds" / "oof_v16_pure_grp.npz"))
    wh_te = dict(np.load(ROOT / "preds" / "test_heat_v16_pure.npz"))

    # ------------------------------------------------------------------
    # PART 1: StemCurveNet-v5 (FI & SE)
    # ------------------------------------------------------------------
    fise_tr = sorted(t for t in trees if SD.source_of(t) in ("FI", "SE") and t in refs2)
    fise_te = sorted(t for t in test if SD.source_of(t) in ("FI", "SE"))
    qp_tr = S3.extract_fise_qprof("train", fise_tr, c2_tr)
    qp_te = S3.extract_fise_qprof("test", fise_te, c2_te)
    c4_tr = dict(np.load(ROOT / "preds" / "stem_cyl_v4_train.npz"))
    c4_te = dict(np.load(ROOT / "preds" / "stem_cyl_v4_test.npz"))
    c5_tr = dict(np.load(ROOT / "preds" / "stem_cyl_v5_train.npz"))
    c5_te = dict(np.load(ROOT / "preds" / "stem_cyl_v5_test.npz"))
    w3_tr = dict(np.load(ROOT / "preds" / "wood3d_prof_train.npz"))
    w3_te = dict(np.load(ROOT / "preds" / "wood3d_prof_test.npz"))

    items_5f, items_grp = {}, {}
    for tid in fise_tr:
        zb_t = c2_tr[tid]["zb"]
        items_5f[tid] = build_fise_v5_tensor(tid, trees[tid], c4_tr, c5_tr, w3_tr, qp_tr[tid], wh5_tr[tid], zb_t) + (trees[tid],)
        items_grp[tid] = build_fise_v5_tensor(tid, trees[tid], c4_tr, c5_tr, w3_tr, qp_tr[tid], whg_tr[tid], zb_t) + (trees[tid],)
    for tid in fise_te:
        zb_t = c2_te[tid]["zb"]
        items_5f[tid] = build_fise_v5_tensor(tid, test[tid], c4_te, c5_te, w3_te, qp_te[tid], wh_te[tid], zb_t) + (test[tid],)

    split_5f = {t: zlib.crc32(t.encode()) % 5 for t in fise_tr}
    profs_5f = {}
    te_acc = {t: [] for t in fise_te}
    for sv in range(5):
        tr = [t for t in fise_tr if split_5f[t] != sv]
        va = [t for t in fise_tr if split_5f[t] == sv]
        fp = train_predict_v5(tr, va + fise_te, items_5f, refs2, epochs=95, seeds=(0, 1, 2), scale_jitter=(0.70, 1.15), dev=dev)
        for t in va:
            profs_5f[t] = fp[t]
        for t in fise_te:
            te_acc[t].append(fp[t][1])

    profs_te = {}
    for t in fise_te:
        zz = ES.grid(test[t], 0.5)
        profs_te[t] = (zz, ES.iso_dec(np.maximum(np.mean(te_acc[t], axis=0), 0.005), np.ones(len(zz))))

    split_grp = {t: EV7.group_of(t) for t in fise_tr}
    profs_grp = {}
    for sv in sorted(set(split_grp.values())):
        tr = [t for t in fise_tr if split_grp[t] != sv]
        va = [t for t in fise_tr if split_grp[t] == sv]
        profs_grp.update(train_predict_v5(tr, va, items_grp, refs2, epochs=95, seeds=(0, 1, 2), scale_jitter=(0.70, 1.15), dev=dev))

    for src in ("FI", "SE"):
        e5 = np.concatenate([ES.eval_points(refs2[t], profs_5f[t])[0] for t in fise_tr if SD.source_of(t) == src])
        eg = np.concatenate([ES.eval_points(refs2[t], profs_grp[t])[0] for t in fise_tr if SD.source_of(t) == src])
        print(f"  StemCurveNet-v5 {src} | 5f rmse={np.sqrt(np.mean(e5**2)):.5f} bias={np.mean(e5):+.5f} | grp rmse={np.sqrt(np.mean(eg**2)):.5f} bias={np.mean(eg):+.5f}", flush=True)
    _save_nn_npz(ROOT / "preds" / "stem_nn_v5.npz", profs_5f, profs_grp, profs_te)

    # ------------------------------------------------------------------
    # PART 2: StemCurveNet-NO-v2 (UAV NO)
    # ------------------------------------------------------------------
    no_tr = sorted(t for t in trees if SD.source_of(t) == "NO" and t in refs2)
    no_te = sorted(t for t in test if SD.source_of(t) == "NO")
    no_d_tr = S3.extract_no_rich("train", no_tr, c2_tr)
    no_d_te = S3.extract_no_rich("test", no_te, c2_te)
    c4_no_tr = dict(np.load(ROOT / "preds" / "no_stem_c4_train.npz"))
    c4_no_te = dict(np.load(ROOT / "preds" / "no_stem_c4_test.npz"))
    for tid in no_te:
        g_arr = c4_no_te[f"{tid}_g"].copy()
        g_arr[13] = min(float(g_arr[13]), 0.20)
        c4_no_te[f"{tid}_g"] = g_arr
    nv3_tr = dict(np.load(ROOT / "preds" / "no_stem_v3_train.npz"))
    nv3_te = dict(np.load(ROOT / "preds" / "no_stem_v3_test.npz"))

    pri5, prigrp, prite = _fit_stage1_priors(trees, test, r, no_tr, no_te)
    no_5f, no_grp = {}, {}
    for t in no_tr:
        zb_n = np.load(ROOT / "cache_no" / "train" / f"{t}.npz")["zb"]
        no_5f[t] = build_no_v2_tensor(t, trees[t], no_d_tr[t], c4_no_tr, nv3_tr, *pri5[t], wh5_tr[t], zb_n) + (trees[t],)
        no_grp[t] = build_no_v2_tensor(t, trees[t], no_d_tr[t], c4_no_tr, nv3_tr, *prigrp[t], whg_tr[t], zb_n) + (trees[t],)
    for t in no_te:
        zb_n = np.load(ROOT / "cache_no" / "test" / f"{t}.npz")["zb"]
        no_5f[t] = build_no_v2_tensor(t, test[t], no_d_te[t], c4_no_te, nv3_te, *prite[t], wh_te[t], zb_n) + (test[t],)

    no_sp5 = {t: zlib.crc32(t.encode()) % 5 for t in no_tr}
    no_p5 = {}
    no_te_acc = {t: [] for t in no_te}
    for sv in range(5):
        tr = [t for t in no_tr if no_sp5[t] != sv]
        va = [t for t in no_tr if no_sp5[t] == sv]
        fp = train_predict_v5(tr, va + no_te, no_5f, refs2, epochs=90, seeds=(0, 1, 2), scale_jitter=(0.75, 1.15), dev=dev)
        for t in va:
            no_p5[t] = fp[t]
        for t in no_te:
            no_te_acc[t].append(fp[t][1])

    no_pte = {}
    for t in no_te:
        zz = ES.grid(test[t], 0.5)
        no_pte[t] = (zz, ES.iso_dec(np.maximum(np.mean(no_te_acc[t], axis=0), 0.005), np.ones(len(zz))))

    no_spg = {t: EV7.group_of(t) for t in no_tr}
    no_pgrp = {}
    for sv in sorted(set(no_spg.values())):
        tr = [t for t in no_tr if no_spg[t] != sv]
        va = [t for t in no_tr if no_spg[t] == sv]
        no_pgrp.update(train_predict_v5(tr, va, no_grp, refs2, epochs=90, seeds=(0, 1, 2), scale_jitter=(0.75, 1.15), dev=dev))

    e5_no = np.concatenate([ES.eval_points(refs2[t], no_p5[t])[0] for t in no_tr])
    eg_no = np.concatenate([ES.eval_points(refs2[t], no_pgrp[t])[0] for t in no_tr])
    print(f"  StemCurveNet-NO-v2 NO | 5f rmse={np.sqrt(np.mean(e5_no**2)):.5f} bias={np.mean(e5_no):+.5f} | LOPO rmse={np.sqrt(np.mean(eg_no**2)):.5f} bias={np.mean(eg_no):+.5f}", flush=True)
    _save_nn_npz(ROOT / "preds" / "stem_nn_no_v2.npz", no_p5, no_pgrp, no_pte)
    print(f"Saved stem_nn_v5.npz and stem_nn_no_v2.npz in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
