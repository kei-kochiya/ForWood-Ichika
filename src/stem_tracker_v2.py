"""Phase 1.1: Smooth 3D Stem Centerline + 3D Surface-Normal Bark Filter + Perpendicular-Plane
Circle Fitting + Outer-Crown Pipe-Model Profiles for FI and SE trees.

Generates preds/stem_cyl_v2_{train,test}.npz.
Usage:
  python src/stem_tracker_v2.py test4          # quick sanity check on 218, 424, 229, 715
  python src/stem_tracker_v2.py [train|test|all]
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import laspy
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
import eval_stem as ES
import stem_diam as SD
import stem_v3 as S3


def _fit_huber_spline(zg, vals, w, H):
    """Fit a regularized cubic B-spline that follows genuine gentle stem sweep without branch jumps."""
    m = np.isfinite(vals) & (w > 0)
    if m.sum() < 4:
        ok = np.isfinite(vals)
        if ok.any():
            return np.interp(zg, zg[ok], vals[ok])
        return np.zeros_like(zg)

    zt = zg[m] / max(H, 1.0)
    yt = vals[m]
    wt = w[m].copy()

    knots = np.linspace(0.06, 0.94, 8)
    def basis(u):
        cols = [np.ones_like(u), u, u * u, u * u * u]
        for k in knots:
            cols.append(np.maximum(u - k, 0.0) ** 3)
        return np.column_stack(cols)

    Phi = basis(zt)
    P_full = basis(zg / max(H, 1.0))
    pen = np.diag([0.0, 0.0, 0.2, 0.8] + [1.5] * len(knots))
    D2 = np.diff(P_full, n=2, axis=0)
    R_smooth = (D2.T @ D2) * (4.0 * np.mean(wt)) + pen * (0.1 * np.mean(wt))

    w_cur = wt
    beta = np.zeros(Phi.shape[1])
    for _ in range(4):
        Aw = Phi * w_cur[:, None]
        H_mat = Phi.T @ Aw + R_smooth
        beta = np.linalg.solve(H_mat, Aw.T @ yt)
        res = np.abs(yt - Phi @ beta)
        delta = 0.02
        huber = np.where(res <= delta, 1.0, delta / np.maximum(res, 1e-6))
        w_cur = wt * huber

    return P_full @ beta


def _fit_circle_reg_irls(ux, uy, w, az_cov, init_r=None):
    """Regularized Kasa init + Huber-IRLS Gauss-Newton geometric circle fit."""
    n = len(ux)
    if n < 5:
        return 0.0, 0.0, np.nan, 0.05

    lam = 0.04 + 0.25 * max(0.0, 0.75 - az_cov)
    w_cur = np.asarray(w, dtype=np.float64).copy()
    rhs_b = ux * ux + uy * uy
    A = np.column_stack([2.0 * ux, 2.0 * uy, np.ones(n, dtype=np.float64)])
    reg = np.diag([lam, lam, 0.0])

    cx, cy, R = 0.0, 0.0, float(init_r) if init_r is not None else 0.12
    for _ in range(3):
        Aw = A * w_cur[:, None]
        try:
            sol = np.linalg.solve(A.T @ Aw + reg, Aw.T @ rhs_b)
        except np.linalg.LinAlgError:
            return 0.0, 0.0, np.nan, 0.05
        cx, cy = float(sol[0]), float(sol[1])
        sh = float(np.hypot(cx, cy))
        if sh > 0.08:
            cx *= 0.08 / sh
            cy *= 0.08 / sh
        R = float(np.sqrt(max(cx * cx + cy * cy + float(sol[2]), 1e-6)))
        res = np.abs(np.hypot(ux - cx, uy - cy) - R)
        delta = 0.012
        w_cur = np.asarray(w, dtype=np.float64) * np.where(res <= delta, 1.0, delta / np.maximum(res, 1e-6))

    reg_gn = np.diag([lam * 2.0, lam * 2.0, 0.0])
    for _ in range(4):
        dx = ux - cx
        dy = uy - cy
        d = np.hypot(dx, dy) + 1e-9
        res = d - R
        delta = 0.012
        wg = np.asarray(w, dtype=np.float64) * np.where(np.abs(res) <= delta, 1.0, delta / np.maximum(np.abs(res), 1e-6))
        J = np.column_stack([-dx / d, -dy / d, -np.ones(n, dtype=np.float64)])
        Jw = J * wg[:, None]
        g = Jw.T @ (-res) - reg_gn @ np.array([cx, cy, 0.0])
        H_gn = Jw.T @ J + reg_gn
        try:
            step = np.linalg.solve(H_gn, g)
        except np.linalg.LinAlgError:
            break
        cx += float(step[0])
        cy += float(step[1])
        R = max(0.008, R + float(step[2]))
        sh = float(np.hypot(cx, cy))
        if sh > 0.08:
            cx *= 0.08 / sh
            cy *= 0.08 / sh
        if np.abs(step).max() < 1e-5:
            break

    res_final = np.abs(np.hypot(ux - cx, uy - cy) - R)
    return cx, cy, R, float(np.median(res_final))


def _sector_stats_and_fit(ux, uy, init_r=None, q_pct=50.0, iqr_cut=0.030):
    """24-sector quantiles + clean-sector selection + Huber-IRLS circle fit."""
    if len(ux) < 8:
        return None
    r = np.hypot(ux, uy)
    ang = np.arctan2(uy, ux)
    bins = ((ang + np.pi) / (2.0 * np.pi) * 24).astype(np.int32) % 24

    sx_l, sy_l, w_l, cln_idx, sec_r = [], [], [], [], []
    for s in range(24):
        ms = bins == s
        if ms.sum() >= 2:
            rs = r[ms]
            p25, pq, p75 = np.percentile(rs, [25, q_pct, 75])
            iq = p75 - p25
            lo_q = max(10.0, q_pct - 15.0)
            hi_q = min(90.0, q_pct + 15.0)
            q_lo, q_hi = np.percentile(rs, [lo_q, hi_q])
            in_b = (rs >= q_lo - 1e-6) & (rs <= q_hi + 1e-6)
            if in_b.any():
                px = float(np.median(ux[ms][in_b]))
                py = float(np.median(uy[ms][in_b]))
            else:
                im = int(np.argmin(np.abs(rs - pq)))
                px, py = float(ux[ms][im]), float(uy[ms][im])
            sx_l.append(px)
            sy_l.append(py)
            w_l.append(1.0 / (iq + 0.015))
            if iq < iqr_cut:
                cln_idx.append(len(sx_l) - 1)
                sec_r.append(2.0 * float(pq))

    n_pop = len(sx_l)
    az_cov = float(n_pop) / 24.0
    use = cln_idx if len(cln_idx) >= 6 else (list(range(n_pop)) if n_pop >= 8 else [])
    if not use:
        return None
    ux_u = np.array([sx_l[j] for j in use], dtype=np.float64)
    uy_u = np.array([sy_l[j] for j in use], dtype=np.float64)
    w_u = np.array([w_l[j] for j in use], dtype=np.float64)
    cx, cy, R, res = _fit_circle_reg_irls(ux_u, uy_u, w_u, float(len(use)) / 24.0, init_r=init_r)
    if not np.isfinite(R):
        return None
    d_sec = float(np.median(sec_r)) if sec_r else float(2.0 * np.median(np.hypot(ux_u, uy_u)))
    return cx, cy, R, res, az_cov, float(len(cln_idx)) / 24.0, d_sec


def track_smooth_centerline(x, y, z, d2, H):
    """Build a C^2-smooth, jump-free 3D centerline (gz, cx_s, cy_s) from 0 to H+0.5."""
    zg = np.arange(0.25, H + 0.55, 0.25)
    sz0, sx0, sy0, sr0, srel0 = d2["sz"], d2["sx"], d2["sy"], d2["sr"], d2["srel"]
    cx0 = np.interp(zg, sz0, sx0)
    cy0 = np.interp(zg, sz0, sy0)
    r0 = np.interp(zg, sz0, sr0)
    rel0 = np.interp(zg, sz0, srel0)

    oz = np.argsort(z)
    zs, xs, ys = z[oz], x[oz], y[oz]

    cx_obs = np.full(len(zg), np.nan)
    cy_obs = np.full(len(zg), np.nan)
    w_obs = np.zeros(len(zg), dtype=np.float64)
    r_obs = np.full(len(zg), np.nan)

    m_anc = (zg >= 0.8) & (zg <= 0.45 * H) & (rel0 > 0.3)
    if m_anc.sum() < 3:
        m_anc = (zg >= 0.5) & (zg <= 0.40 * H)
    anc_x = float(np.median(cx0[m_anc])) if m_anc.any() else float(np.median(cx0))
    anc_y = float(np.median(cy0[m_anc])) if m_anc.any() else float(np.median(cy0))

    lo_a = np.searchsorted(zs, zg - 0.14)
    hi_a = np.searchsorted(zs, zg + 0.14)

    for i, zi in enumerate(zg):
        if zi < 0.4 or zi > 0.58 * H:
            continue
        a, b = lo_a[i], hi_a[i]
        if b - a < 20:
            continue
        if np.hypot(cx0[i] - anc_x, cy0[i] - anc_y) > 0.45 and rel0[i] < 0.5:
            hx, hy = anc_x, anc_y
        else:
            hx, hy = float(cx0[i]), float(cy0[i])
        xm, ym = xs[a:b] - hx, ys[a:b] - hy
        near = np.hypot(xm, ym) < 0.40
        if near.sum() < 20:
            continue
        fit = _sector_stats_and_fit(xm[near], ym[near], init_r=r0[i], q_pct=45.0)
        if fit is not None:
            ox, oy, R, res, az, cfr, _ = fit
            if az >= 0.45 and res < 0.030 and 0.025 <= R <= 0.45:
                cx_obs[i] = hx + ox
                cy_obs[i] = hy + oy
                r_obs[i] = R
                w_obs[i] = (az * az) * (cfr + 0.15) / (res + 0.01)

    ok_lo = np.isfinite(cx_obs)
    if ok_lo.sum() < 4:
        w_fb = np.where(zg <= 0.65 * H, np.maximum(rel0, 0.05), np.maximum(rel0, 0.01) * 0.25)
        return zg, _fit_huber_spline(zg, cx0, w_fb, H), _fit_huber_spline(zg, cy0, w_fb, H)

    cx_lo = _fit_huber_spline(zg, cx_obs, w_obs, H)
    cy_lo = _fit_huber_spline(zg, cy_obs, w_obs, H)
    jump = np.hypot(cx_obs - cx_lo, cy_obs - cy_lo) > 0.08
    w_obs[jump] = 0.0
    cx_obs[jump] = np.nan
    cy_obs[jump] = np.nan

    m_low_r = np.isfinite(r_obs) & (zg >= 0.12 * H) & (zg <= 0.50 * H)
    if m_low_r.sum() >= 3:
        rem_l = np.clip((H - zg[m_low_r]) / max(0.75 * H, 0.5), 0.03, 1.8) ** 0.72
        a_low = float(np.sum(rem_l * r_obs[m_low_r]) / max(np.sum(rem_l * rem_l), 1e-6))
    else:
        a_low = float(np.median(r0[m_anc])) if m_anc.any() else 0.15

    ok_idx = np.flatnonzero(np.isfinite(cx_obs))
    start_i = int(ok_idx[-1]) if len(ok_idx) else 2
    cx_cur = float(cx_obs[start_i])
    cy_cur = float(cy_obs[start_i])

    j0 = max(0, start_i - 6)
    dz_t = max(zg[start_i] - zg[j0], 0.5)
    vx = float(np.clip((cx_lo[start_i] - cx_lo[j0]) / dz_t, -0.18, 0.18))
    vy = float(np.clip((cy_lo[start_i] - cy_lo[j0]) / dz_t, -0.18, 0.18))

    for i in range(start_i + 1, len(zg)):
        zi = zg[i]
        dz = zi - zg[i - 1]
        cx_pred = cx_cur + vx * dz
        cy_pred = cy_cur + vy * dz
        r_prior = max(0.020, a_low * (max((H - zi) / max(0.75 * H, 0.5), 0.03) ** 0.72))

        a, b = lo_a[i], hi_a[i]
        if b - a >= 15:
            xm, ym = xs[a:b] - cx_pred, ys[a:b] - cy_pred
            corr = np.hypot(xm, ym) < max(r_prior + 0.14, 0.24)
            if corr.sum() >= 15:
                fit = _sector_stats_and_fit(xm[corr], ym[corr], init_r=r_prior, q_pct=45.0)
                if fit is not None:
                    ox, oy, R, res, az, cfr, _ = fit
                    if az >= 0.40 and res < 0.030 and 0.50 * r_prior <= R <= 1.45 * r_prior + 0.025:
                        cx_obs[i] = cx_pred + float(np.clip(ox, -0.06, 0.06))
                        cy_obs[i] = cy_pred + float(np.clip(oy, -0.06, 0.06))
                        w_obs[i] = (az * az) * (cfr + 0.15) / (res + 0.015) * 0.70
                        vx = float(np.clip(0.82 * vx + 0.18 * ((cx_obs[i] - cx_cur) / dz), -0.22, 0.22))
                        vy = float(np.clip(0.82 * vy + 0.18 * ((cy_obs[i] - cy_cur) / dz), -0.22, 0.22))
                        cx_cur, cy_cur = cx_obs[i], cy_obs[i]
                        continue
        cx_cur, cy_cur = cx_pred, cy_pred

    cx_s = _fit_huber_spline(zg, cx_obs, w_obs, H)
    cy_s = _fit_huber_spline(zg, cy_obs, w_obs, H)
    jump2 = np.hypot(cx_obs - cx_s, cy_obs - cy_s) > 0.07
    if jump2.any() and (~jump2 & np.isfinite(cx_obs)).sum() >= 5:
        w2 = w_obs.copy()
        w2[jump2] = 0.0
        cx_s = _fit_huber_spline(zg, cx_obs, w2, H)
        cy_s = _fit_huber_spline(zg, cy_obs, w2, H)

    return zg, cx_s, cy_s


def voxel_downsample_centroids(P, vox=0.015):
    q = np.floor(P / vox).astype(np.int64)
    q -= q.min(axis=0, keepdims=True)
    keys = (q[:, 0] << 40) + (q[:, 1] << 20) + q[:, 2]
    ord_k = np.argsort(keys)
    ks = keys[ord_k]
    Ps = P[ord_k]
    _, idx, cnt = np.unique(ks, return_index=True, return_counts=True)
    return np.add.reduceat(Ps, idx, axis=0) / cnt[:, None]


def filter_vertical_bark(P_near, zg, cx_s, cy_s, vox=0.015, k_nn=12):
    if len(P_near) < 30:
        return P_near, np.ones(len(P_near), dtype=bool)
    Pv = voxel_downsample_centroids(P_near, vox=vox)
    if len(Pv) < k_nn + 2:
        return Pv, np.ones(len(Pv), dtype=bool)

    tree = cKDTree(Pv)
    _, nn_idx = tree.query(Pv, k=min(k_nn, len(Pv)), workers=1)
    nbrs = Pv[nn_idx]
    dP = nbrs - nbrs.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", dP, dP)
    _, evecs = np.linalg.eigh(cov)
    normals = evecs[:, :, 0]

    cx = np.interp(Pv[:, 2], zg, cx_s)
    cy = np.interp(Pv[:, 2], zg, cy_s)
    dx = Pv[:, 0] - cx
    dy = Pv[:, 1] - cy
    rad = np.hypot(dx, dy)
    nz = np.abs(normals[:, 2])
    rad_align = np.abs(dx * normals[:, 0] + dy * normals[:, 1]) / np.maximum(rad, 1e-6)
    is_bark = (nz < 0.38) & (rad_align > 0.60)
    return Pv, is_bark


def _taper_fill(gz, arr, ref_curve):
    """Fill missing/rejected slices smoothly using observed ratio to ref_curve."""
    out = arr.copy()
    valid = np.isfinite(out)
    if not valid.any():
        return ref_curve.copy()
    if valid.sum() == 1:
        rat = float(out[valid][0]) / max(float(ref_curve[valid][0]), 0.01)
        return np.clip(ref_curve * np.clip(rat, 0.7, 1.4), 0.005, 0.70)
    ratios = np.clip(out[valid] / np.maximum(ref_curve[valid], 0.01), 0.65, 1.45)
    r_int = np.interp(gz, gz[valid], ratios)
    z_top = float(gz[valid].max())
    above = gz > z_top
    if above.any():
        decay = np.exp(-np.maximum(gz[above] - z_top, 0.0) / 2.5)
        r_int[above] = 1.0 + (r_int[above] - 1.0) * decay
    return np.where(valid, out, np.clip(ref_curve * r_int, 0.005, 0.70))


def extract_tree(split: str, tid: str, t_meta, d2):
    las = laspy.read(str(DATA / split / "laz" / f"{tid}.laz"))
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)
    H = float(t_meta["H"])

    # 1. Smooth C^2 centerline
    zg, cx_s, cy_s = track_smooth_centerline(x, y, z, d2, H)
    dxdz = np.gradient(cx_s, zg)
    dydz = np.gradient(cy_s, zg)

    cx_pts = np.interp(z, zg, cx_s)
    cy_pts = np.interp(z, zg, cy_s)
    rad_pts = np.hypot(x - cx_pts, y - cy_pts)

    # 2. Outer-crown Pipe-Model profile (0.25m bins, rad < 3.5m)
    pz = np.arange(0.25, H + 0.55, 0.25)
    m_cr = rad_pts < 3.5
    zp_c, rp_c = z[m_cr], rad_pts[m_cr]
    oz_c = np.argsort(zp_c)
    zp_c, rp_c = zp_c[oz_c], rp_c[oz_c]
    lo_c = np.searchsorted(zp_c, pz - 0.25)
    hi_c = np.searchsorted(zp_c, pz + 0.25)
    cr50 = np.zeros(len(pz), dtype=np.float64)
    cr75 = np.zeros(len(pz), dtype=np.float64)
    cr90 = np.zeros(len(pz), dtype=np.float64)
    out_cnt = np.zeros(len(pz), dtype=np.float64)
    for i, (a, b) in enumerate(zip(lo_c, hi_c)):
        if b - a >= 10:
            cr50[i], cr75[i], cr90[i] = np.percentile(rp_c[a:b], [50, 75, 90])
            out_cnt[i] = float((rp_c[a:b] > 0.35).sum())

    vol_slice = np.pi * (cr75 ** 2) * 0.25
    cum_vol_above = np.cumsum(vol_slice[::-1])[::-1]
    sqrt_vol_above = np.sqrt(cum_vol_above)
    tot_out = max(float(out_cnt.sum()), 1.0)
    out_above_frac = np.sqrt(np.cumsum(out_cnt[::-1])[::-1] / tot_out)

    m_cb = (pz >= 2.0) & (cr75 > 0.45)
    zc_pipe = float(pz[m_cb][0]) if m_cb.any() else float(t_meta["z_crown"]) if np.isfinite(t_meta["z_crown"]) else 0.65 * H
    pipe_glob = np.array([
        float(np.max(cr50)), float(np.max(cr75)), float(np.max(cr90)),
        float(cum_vol_above[0]), zc_pipe, (H - zc_pipe) / max(H, 1.0),
        float(np.interp(0.50 * H, pz, cr75)), float(np.interp(0.75 * H, pz, cr75)),
    ], dtype=np.float32)
    pipe_prof = np.column_stack([cr50, cr75, cr90, sqrt_vol_above, out_above_frac]).astype(np.float32)

    # 3. Near-axis 3D normal bark filter on 1.5 cm voxel grid
    m_near = rad_pts < 0.45
    P_near = np.column_stack([x[m_near], y[m_near], z[m_near]])
    Pv, is_bark = filter_vertical_bark(P_near, zg, cx_s, cy_s, vox=0.015, k_nn=12)

    ov = np.argsort(Pv[:, 2])
    Pv = Pv[ov]
    is_bark = is_bark[ov]
    zv = Pv[:, 2]

    gz = np.arange(0.3, H + 0.51, 0.20)
    ng = len(gz)
    d_cyl_p50 = np.full(ng, np.nan)
    d_cyl_p35 = np.full(ng, np.nan)
    d_bark_med = np.full(ng, np.nan)
    d_sec_p50 = np.full(ng, np.nan)
    az_cov_b = np.zeros(ng, dtype=np.float64)
    bark_frac = np.zeros(ng, dtype=np.float64)
    cyl_resid = np.full(ng, 0.05)
    cyl_shift = np.zeros(ng, dtype=np.float64)
    tilt_rad = np.arctan(np.hypot(np.interp(gz, zg, dxdz), np.interp(gz, zg, dydz)))

    lo_v = np.searchsorted(zv, gz - 0.12)
    hi_v = np.searchsorted(zv, gz + 0.12)

    def slice_perp_xy(P_sl, zi):
        tx = float(np.interp(zi, zg, dxdz))
        ty = float(np.interp(zi, zg, dydz))
        cx_i = float(np.interp(zi, zg, cx_s))
        cy_i = float(np.interp(zi, zg, cy_s))
        t = np.array([tx, ty, 1.0], dtype=np.float64)
        t /= np.linalg.norm(t)
        e1 = np.array([1.0, 0.0, -t[0] / t[2]], dtype=np.float64)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(t, e1)
        dp = P_sl - np.array([cx_i, cy_i, zi], dtype=np.float64)
        return dp @ e1, dp @ e2

    # Pass 1: lower stem [0.10H, 0.48H] to anchor clean taper prior a_low
    r_p1 = np.full(ng, np.nan)
    w_p1 = np.zeros(ng, dtype=np.float64)
    for i, zi in enumerate(gz):
        if zi < 0.08 * H or zi > 0.50 * H:
            continue
        a, b = lo_v[i], hi_v[i]
        if b - a < 10:
            continue
        ux, uy = slice_perp_xy(Pv[a:b], zi)
        bk = is_bark[a:b]
        u_x, u_y = (ux[bk], uy[bk]) if bk.sum() >= 10 else (ux, uy)
        rr = np.hypot(u_x, u_y)
        keep = rr < 0.40
        if keep.sum() >= 10:
            fit = _sector_stats_and_fit(u_x[keep], u_y[keep], q_pct=45.0)
            if fit is not None and fit[4] >= 0.45 and fit[3] < 0.025:
                r_p1[i] = fit[2]
                w_p1[i] = fit[4] * (fit[5] + 0.1)

    m_p1 = np.isfinite(r_p1) & (gz >= 0.12 * H) & (gz <= 0.48 * H)
    if m_p1.sum() >= 3:
        rem1 = np.clip((H - gz[m_p1]) / max(0.75 * H, 0.5), 0.03, 1.8) ** 0.72
        a_low = float(np.sum(w_p1[m_p1] * rem1 * r_p1[m_p1]) / max(np.sum(w_p1[m_p1] * rem1 * rem1), 1e-6))
    else:
        a_low = float(np.interp(0.20 * H, t_meta["sz"], t_meta["sr"])) * ((0.75 / 0.80) ** 0.72)

    r_prior_all = np.maximum(0.015, a_low * (np.clip((H - gz) / max(0.75 * H, 0.5), 0.02, 2.0) ** 0.72))

    # Pass 2: Local shift + corridor-guarded tilt-corrected fit with strict quality gate
    lo_vw = np.searchsorted(zv, gz - 0.18)
    hi_vw = np.searchsorted(zv, gz + 0.18)
    for i, zi in enumerate(gz):
        a, b = lo_v[i], hi_v[i]
        if b - a < 10:
            a, b = lo_vw[i], hi_vw[i]
        if b - a < 8:
            continue

        ux, uy = slice_perp_xy(Pv[a:b], zi)
        bk = is_bark[a:b]
        prior_r = float(r_prior_all[i])

        # Gentle local re-center within wide prior before corridor cut so minor stem sweep does not clip one side
        pre_keep = np.hypot(ux, uy) < max(prior_r + 0.12, 0.22)
        cx_l, cy_l = 0.0, 0.0
        if (bk & pre_keep).sum() >= 10:
            pre_fit = _sector_stats_and_fit(ux[bk & pre_keep], uy[bk & pre_keep], init_r=prior_r, q_pct=45.0)
            if pre_fit is not None and pre_fit[4] >= 0.45 and pre_fit[3] < 0.025:
                cx_l = float(np.clip(pre_fit[0], -0.06, 0.06))
                cy_l = float(np.clip(pre_fit[1], -0.06, 0.06))

        rp = np.hypot(ux - cx_l, uy - cy_l)
        r_lo = max(0.010, 0.65 * prior_r - 0.02)
        r_hi = max(0.06, 1.32 * prior_r + 0.03)
        corr = (rp >= r_lo) & (rp <= r_hi)
        if corr.sum() < 8:
            continue

        bark_frac[i] = float((bk & corr).sum()) / max(int(corr.sum()), 1)
        m_fit = (bk & corr) if (bk & corr).sum() >= 10 else corr
        if m_fit.sum() < 8:
            continue

        ux_u, uy_u = ux[m_fit], uy[m_fit]
        fit50 = _sector_stats_and_fit(ux_u, uy_u, init_r=prior_r, q_pct=50.0, iqr_cut=0.030)
        fit35 = _sector_stats_and_fit(ux_u, uy_u, init_r=prior_r, q_pct=35.0, iqr_cut=0.030)
        if fit50 is not None:
            cx_o, cy_o, R50, res, az, cfr, ds50 = fit50
            d50 = 2.0 * R50
            # Strict quality gate: reject partial 1-sided branch-pulled fits!
            if az >= 0.45 and res < 0.024 and (1.10 * prior_r) <= d50 <= (2.60 * prior_r + 0.03):
                d_cyl_p50[i] = float(np.clip(d50, 0.01, 0.70))
                d_sec_p50[i] = float(np.clip(ds50, 0.01, 0.70))
                d_bark_med[i] = 2.0 * float(np.median(np.hypot(ux_u - cx_o, uy_u - cy_o)))
                az_cov_b[i] = az
                cyl_resid[i] = res
                cyl_shift[i] = float(np.hypot(cx_o, cy_o))
                if fit35 is not None:
                    d_cyl_p35[i] = float(np.clip(2.0 * fit35[2], 0.01, 0.70))
                else:
                    d_cyl_p35[i] = d_cyl_p50[i]

    # Taper-shape gap fill (replaces rejected/unobserved crown slices smoothly via anchored 2-param/prior taper)
    rel_gz = gz / max(H, 1.0)
    m_tp = np.isfinite(d_cyl_p50) & (rel_gz >= 0.12) & (rel_gz <= 0.78)
    rem_g = np.clip((H - gz) / max(0.75 * H, 0.5), 0.02, 1.8)
    if m_tp.sum() >= 5:
        wt = np.maximum(az_cov_b[m_tp] * (bark_frac[m_tp] + 0.15), 0.05) / (cyl_resid[m_tp] + 0.01)
        u_t = np.log(rem_g[m_tp])
        y_t = np.log(d_cyl_p50[m_tp])
        lam_b = 4.0 * float(np.mean(wt))
        sw, su, sy = float(np.sum(wt)), float(np.sum(wt * u_t)), float(np.sum(wt * y_t))
        suu = float(np.sum(wt * u_t * u_t)) + lam_b
        suy = float(np.sum(wt * u_t * y_t)) + lam_b * 0.72
        det = sw * suu - su * su
        if abs(det) > 1e-8:
            b_cyl = float(np.clip((sw * suy - su * sy) / det, 0.48, 1.02))
            a_cyl = float(np.clip(np.exp((sy - b_cyl * su) / sw), 0.02, 0.70))
        else:
            b_cyl, a_cyl = 0.72, 2.0 * a_low
    else:
        b_cyl, a_cyl = 0.72, 2.0 * a_low

    tap_ref = np.maximum(0.010, a_cyl * (rem_g ** b_cyl))
    d_cyl_p50 = _taper_fill(gz, d_cyl_p50, tap_ref)
    d_cyl_p35 = _taper_fill(gz, d_cyl_p35, tap_ref)
    d_bark_med = _taper_fill(gz, d_bark_med, tap_ref)
    d_sec_p50 = _taper_fill(gz, d_sec_p50, tap_ref)

    idx15 = int(np.searchsorted(gz, 0.15 * H))
    env_cyl = d_cyl_p50.copy()
    env_p35 = d_cyl_p35.copy()
    if idx15 < ng:
        c_sm = np.convolve(np.pad(env_cyl, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
        p_sm = np.convolve(np.pad(env_p35, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
        env_cyl[idx15:] = np.minimum.accumulate(c_sm[idx15:])
        env_p35[idx15:] = np.minimum.accumulate(p_sm[idx15:])

    feats = np.column_stack([
        d_cyl_p50, d_bark_med, d_sec_p50, d_cyl_p35,
        az_cov_b, bark_frac, cyl_resid, cyl_shift,
        tilt_rad, env_cyl, env_p35,
    ]).astype(np.float32)

    return dict(
        zg=zg.astype(np.float32),
        cx=cx_s.astype(np.float32),
        cy=cy_s.astype(np.float32),
        gz=gz.astype(np.float32),
        feats=feats,
        pz=pz.astype(np.float32),
        pipe_prof=pipe_prof,
        pipe_glob=pipe_glob,
        taper_ab=np.array([a_cyl, b_cyl, 2.0 * a_low], dtype=np.float32),
    )


def run_test4():
    trees = SD.load("train")
    c2_tr = S3.load_c2("train")
    refs, _ = ES.read_refs(ES.V2)
    sec2 = dict(np.load(ROOT / "preds" / "fise_sec_v2_train.npz"))
    for tid in ["218", "424", "229", "715"]:
        t0 = time.time()
        res = extract_tree("train", tid, trees[tid], c2_tr[tid])
        zg, cx, cy = res["zg"], res["cx"], res["cy"]
        dxdz = np.gradient(cx, zg)
        dydz = np.gradient(cy, zg)
        max_tilt = float(np.degrees(np.arctan(np.hypot(dxdz, dydz))).max())
        zr, dr = refs[tid]
        dc = np.interp(zr, res["gz"], res["feats"][:, 0])
        dc35 = np.interp(zr, res["gz"], res["feats"][:, 3])
        env = np.interp(zr, res["gz"], res["feats"][:, 9])
        ds = 2.0 * np.interp(zr, trees[tid]["sz"], trees[tid]["sr"])
        dc_v2 = np.interp(zr, sec2[f"{tid}_z"], sec2[f"{tid}_f"][:, 4])
        print(
            f"FI {tid}: t={time.time()-t0:.2f}s tilt={max_tilt:.1f} | "
            f"sr={np.sqrt(np.mean((ds-dr)**2)):.4f}({np.mean(ds-dr):+.4f}) "
            f"v2={np.sqrt(np.mean((dc_v2-dr)**2)):.4f} "
            f"c50={np.sqrt(np.mean((dc-dr)**2)):.4f}({np.mean(dc-dr):+.4f}) "
            f"c35={np.sqrt(np.mean((dc35-dr)**2)):.4f}({np.mean(dc35-dr):+.4f}) "
            f"env={np.sqrt(np.mean((env-dr)**2)):.4f}({np.mean(env-dr):+.4f})",
            flush=True,
        )


def _worker_extract(args):
    mode, tid, t_meta, d2 = args
    r = extract_tree(mode, tid, t_meta, d2)
    return tid, r


def extract_split(mode: str):
    out_p = ROOT / "preds" / f"stem_cyl_v2_{mode}.npz"
    t0 = time.time()
    trees = SD.load(mode)
    c2_d = S3.load_c2(mode)
    tids = sorted(t for t in trees if SD.source_of(t) in ("FI", "SE"))
    tasks = [(mode, tid, trees[tid], c2_d[tid]) for tid in tids]
    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    res_all = {}
    max_tilts = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for tid, r in ex.map(_worker_extract, tasks, chunksize=2):
            dxdz = np.gradient(r["cx"], r["zg"])
            dydz = np.gradient(r["cy"], r["zg"])
            max_tilts.append(float(np.degrees(np.arctan(np.hypot(dxdz, dydz))).max()))
            for k, v in r.items():
                res_all[f"{tid}_{k}"] = v
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, **res_all)
    print(f"Saved {out_p} ({len(tids)} trees, {n_workers} workers, med/max tilt={np.median(max_tilts):.1f}/{np.max(max_tilts):.1f} deg) in {time.time()-t0:.1f}s", flush=True)


def diag_train():
    trees = SD.load("train")
    refs, _ = ES.read_refs(ES.V2)
    d = np.load(ROOT / "preds" / "stem_cyl_v2_train.npz")
    sec2 = dict(np.load(ROOT / "preds" / "fise_sec_v2_train.npz"))
    for src in ("FI", "SE"):
        for nm, lo_r, hi_r in (("low<0.45H", 0.0, 0.45), ("mid", 0.45, 0.55), ("high>=0.55H", 0.55, 1.5), ("ALL", 0.0, 1.5)):
            e_sr, e_v2, e_c50, e_c35, e_bm, e_env = [], [], [], [], [], []
            for tid in sorted(refs):
                if SD.source_of(tid) != src or tid not in trees:
                    continue
                zr, dr = refs[tid]
                H = float(trees[tid]["H"])
                m = (zr / H >= lo_r) & (zr / H < hi_r)
                if not m.any():
                    continue
                zm, dm = zr[m], dr[m]
                gz = d[f"{tid}_gz"]
                gf = d[f"{tid}_feats"]
                e_sr.append(2.0 * np.interp(zm, trees[tid]["sz"], trees[tid]["sr"]) - dm)
                e_v2.append(np.interp(zm, sec2[f"{tid}_z"], sec2[f"{tid}_f"][:, 4]) - dm)
                e_c50.append(np.interp(zm, gz, gf[:, 0]) - dm)
                e_c35.append(np.interp(zm, gz, gf[:, 3]) - dm)
                e_bm.append(np.interp(zm, gz, gf[:, 1]) - dm)
                e_env.append(np.interp(zm, gz, gf[:, 9]) - dm)
            def _st(el):
                ea = np.concatenate(el)
                return f"{np.sqrt(np.mean(ea**2)):.4f}({np.mean(ea):+.4f})"
            print(f"{src} {nm:11s}: sr={_st(e_sr)} | secv2={_st(e_v2)} | c50={_st(e_c50)} | c35={_st(e_c35)} | brkM={_st(e_bm)} | env={_st(e_env)}")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode == "test4":
        run_test4()
        return
    if mode in ("train", "all"):
        extract_split("train")
        diag_train()
    if mode in ("test", "all"):
        extract_split("test")


if __name__ == "__main__":
    main()
