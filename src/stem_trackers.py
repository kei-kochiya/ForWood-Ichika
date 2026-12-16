"""Stem geometry & cylindrical diameter trackers (`stem_tracker_v2`..`stem_tracker_v5`)."""
import os
os.environ["PYTHONWARNINGS"] = "ignore"

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import laspy
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import medfilt
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
from stem_extract import SD, ES
from stem_helpers import S3


# ==========================================================================
# Stage module: stem_tracker_v2.py (st2)
# ==========================================================================

'Phase 1.1: Smooth 3D Stem Centerline + 3D Surface-Normal Bark Filter + Perpendicular-Plane\nCircle Fitting + Outer-Crown Pipe-Model Profiles for FI and SE trees.\n\nGenerates preds/stem_cyl_v2_{train,test}.npz.\nUsage:\n  python src/stem_tracker_v2.py test4          # quick sanity check on 218, 424, 229, 715\n  python src/stem_tracker_v2.py [train|test|all]\n'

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
    R_smooth = D2.T @ D2 * (4.0 * np.mean(wt)) + pen * (0.1 * np.mean(wt))
    w_cur = wt
    beta = np.zeros(Phi.shape[1])
    for _ in range(4):
        Aw = Phi * w_cur[:, None]
        H_mat = Phi.T @ Aw + R_smooth
        beta = np.linalg.solve(H_mat, Aw.T @ yt)
        res = np.abs(yt - Phi @ beta)
        delta = 0.02
        huber = np.where(res <= delta, 1.0, delta / np.maximum(res, 1e-06))
        w_cur = wt * huber
    return P_full @ beta

def _fit_circle_reg_irls(ux, uy, w, az_cov, init_r=None):
    """Regularized Kasa init + Huber-IRLS Gauss-Newton geometric circle fit."""
    n = len(ux)
    if n < 5:
        return (0.0, 0.0, np.nan, 0.05)
    lam = 0.04 + 0.25 * max(0.0, 0.75 - az_cov)
    w_cur = np.asarray(w, dtype=np.float64).copy()
    rhs_b = ux * ux + uy * uy
    A = np.column_stack([2.0 * ux, 2.0 * uy, np.ones(n, dtype=np.float64)])
    reg = np.diag([lam, lam, 0.0])
    cx, cy, R = (0.0, 0.0, float(init_r) if init_r is not None else 0.12)
    for _ in range(3):
        Aw = A * w_cur[:, None]
        try:
            sol = np.linalg.solve(A.T @ Aw + reg, Aw.T @ rhs_b)
        except np.linalg.LinAlgError:
            return (0.0, 0.0, np.nan, 0.05)
        cx, cy = (float(sol[0]), float(sol[1]))
        sh = float(np.hypot(cx, cy))
        if sh > 0.08:
            cx *= 0.08 / sh
            cy *= 0.08 / sh
        R = float(np.sqrt(max(cx * cx + cy * cy + float(sol[2]), 1e-06)))
        res = np.abs(np.hypot(ux - cx, uy - cy) - R)
        delta = 0.012
        w_cur = np.asarray(w, dtype=np.float64) * np.where(res <= delta, 1.0, delta / np.maximum(res, 1e-06))
    reg_gn = np.diag([lam * 2.0, lam * 2.0, 0.0])
    for _ in range(4):
        dx = ux - cx
        dy = uy - cy
        d = np.hypot(dx, dy) + 1e-09
        res = d - R
        delta = 0.012
        wg = np.asarray(w, dtype=np.float64) * np.where(np.abs(res) <= delta, 1.0, delta / np.maximum(np.abs(res), 1e-06))
        J = np.column_stack([-dx / d, -dy / d, -np.ones(n, dtype=np.float64)])
        Jw = J * wg[:, None]
        g = Jw.T @ -res - reg_gn @ np.array([cx, cy, 0.0])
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
        if np.abs(step).max() < 1e-05:
            break
    res_final = np.abs(np.hypot(ux - cx, uy - cy) - R)
    return (cx, cy, R, float(np.median(res_final)))

def _sector_stats_and_fit(ux, uy, init_r=None, q_pct=50.0, iqr_cut=0.03):
    """24-sector quantiles + clean-sector selection + Huber-IRLS circle fit."""
    if len(ux) < 8:
        return None
    r = np.hypot(ux, uy)
    ang = np.arctan2(uy, ux)
    bins = ((ang + np.pi) / (2.0 * np.pi) * 24).astype(np.int32) % 24
    sx_l, sy_l, w_l, cln_idx, sec_r = ([], [], [], [], [])
    for s in range(24):
        ms = bins == s
        if ms.sum() >= 2:
            rs = r[ms]
            p25, pq, p75 = np.percentile(rs, [25, q_pct, 75])
            iq = p75 - p25
            lo_q = max(10.0, q_pct - 15.0)
            hi_q = min(90.0, q_pct + 15.0)
            q_lo, q_hi = np.percentile(rs, [lo_q, hi_q])
            in_b = (rs >= q_lo - 1e-06) & (rs <= q_hi + 1e-06)
            if in_b.any():
                px = float(np.median(ux[ms][in_b]))
                py = float(np.median(uy[ms][in_b]))
            else:
                im = int(np.argmin(np.abs(rs - pq)))
                px, py = (float(ux[ms][im]), float(uy[ms][im]))
            sx_l.append(px)
            sy_l.append(py)
            w_l.append(1.0 / (iq + 0.015))
            if iq < iqr_cut:
                cln_idx.append(len(sx_l) - 1)
                sec_r.append(2.0 * float(pq))
    n_pop = len(sx_l)
    az_cov = float(n_pop) / 24.0
    use = cln_idx if len(cln_idx) >= 6 else list(range(n_pop)) if n_pop >= 8 else []
    if not use:
        return None
    ux_u = np.array([sx_l[j] for j in use], dtype=np.float64)
    uy_u = np.array([sy_l[j] for j in use], dtype=np.float64)
    w_u = np.array([w_l[j] for j in use], dtype=np.float64)
    cx, cy, R, res = _fit_circle_reg_irls(ux_u, uy_u, w_u, float(len(use)) / 24.0, init_r=init_r)
    if not np.isfinite(R):
        return None
    d_sec = float(np.median(sec_r)) if sec_r else float(2.0 * np.median(np.hypot(ux_u, uy_u)))
    return (cx, cy, R, res, az_cov, float(len(cln_idx)) / 24.0, d_sec)

def track_smooth_centerline(x, y, z, d2, H):
    """Build a C^2-smooth, jump-free 3D centerline (gz, cx_s, cy_s) from 0 to H+0.5."""
    zg = np.arange(0.25, H + 0.55, 0.25)
    sz0, sx0, sy0, sr0, srel0 = (d2['sz'], d2['sx'], d2['sy'], d2['sr'], d2['srel'])
    cx0 = np.interp(zg, sz0, sx0)
    cy0 = np.interp(zg, sz0, sy0)
    r0 = np.interp(zg, sz0, sr0)
    rel0 = np.interp(zg, sz0, srel0)
    oz = np.argsort(z)
    zs, xs, ys = (z[oz], x[oz], y[oz])
    cx_obs = np.full(len(zg), np.nan)
    cy_obs = np.full(len(zg), np.nan)
    w_obs = np.zeros(len(zg), dtype=np.float64)
    r_obs = np.full(len(zg), np.nan)
    m_anc = (zg >= 0.8) & (zg <= 0.45 * H) & (rel0 > 0.3)
    if m_anc.sum() < 3:
        m_anc = (zg >= 0.5) & (zg <= 0.4 * H)
    anc_x = float(np.median(cx0[m_anc])) if m_anc.any() else float(np.median(cx0))
    anc_y = float(np.median(cy0[m_anc])) if m_anc.any() else float(np.median(cy0))
    lo_a = np.searchsorted(zs, zg - 0.14)
    hi_a = np.searchsorted(zs, zg + 0.14)
    for i, zi in enumerate(zg):
        if zi < 0.4 or zi > 0.58 * H:
            continue
        a, b = (lo_a[i], hi_a[i])
        if b - a < 20:
            continue
        if np.hypot(cx0[i] - anc_x, cy0[i] - anc_y) > 0.45 and rel0[i] < 0.5:
            hx, hy = (anc_x, anc_y)
        else:
            hx, hy = (float(cx0[i]), float(cy0[i]))
        xm, ym = (xs[a:b] - hx, ys[a:b] - hy)
        near = np.hypot(xm, ym) < 0.4
        if near.sum() < 20:
            continue
        fit = _sector_stats_and_fit(xm[near], ym[near], init_r=r0[i], q_pct=45.0)
        if fit is not None:
            ox, oy, R, res, az, cfr, _ = fit
            if az >= 0.45 and res < 0.03 and (0.025 <= R <= 0.45):
                cx_obs[i] = hx + ox
                cy_obs[i] = hy + oy
                r_obs[i] = R
                w_obs[i] = az * az * (cfr + 0.15) / (res + 0.01)
    ok_lo = np.isfinite(cx_obs)
    if ok_lo.sum() < 4:
        w_fb = np.where(zg <= 0.65 * H, np.maximum(rel0, 0.05), np.maximum(rel0, 0.01) * 0.25)
        return (zg, _fit_huber_spline(zg, cx0, w_fb, H), _fit_huber_spline(zg, cy0, w_fb, H))
    cx_lo = _fit_huber_spline(zg, cx_obs, w_obs, H)
    cy_lo = _fit_huber_spline(zg, cy_obs, w_obs, H)
    jump = np.hypot(cx_obs - cx_lo, cy_obs - cy_lo) > 0.08
    w_obs[jump] = 0.0
    cx_obs[jump] = np.nan
    cy_obs[jump] = np.nan
    m_low_r = np.isfinite(r_obs) & (zg >= 0.12 * H) & (zg <= 0.5 * H)
    if m_low_r.sum() >= 3:
        rem_l = np.clip((H - zg[m_low_r]) / max(0.75 * H, 0.5), 0.03, 1.8) ** 0.72
        a_low = float(np.sum(rem_l * r_obs[m_low_r]) / max(np.sum(rem_l * rem_l), 1e-06))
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
        r_prior = max(0.02, a_low * max((H - zi) / max(0.75 * H, 0.5), 0.03) ** 0.72)
        a, b = (lo_a[i], hi_a[i])
        if b - a >= 15:
            xm, ym = (xs[a:b] - cx_pred, ys[a:b] - cy_pred)
            corr = np.hypot(xm, ym) < max(r_prior + 0.14, 0.24)
            if corr.sum() >= 15:
                fit = _sector_stats_and_fit(xm[corr], ym[corr], init_r=r_prior, q_pct=45.0)
                if fit is not None:
                    ox, oy, R, res, az, cfr, _ = fit
                    if az >= 0.4 and res < 0.03 and (0.5 * r_prior <= R <= 1.45 * r_prior + 0.025):
                        cx_obs[i] = cx_pred + float(np.clip(ox, -0.06, 0.06))
                        cy_obs[i] = cy_pred + float(np.clip(oy, -0.06, 0.06))
                        w_obs[i] = az * az * (cfr + 0.15) / (res + 0.015) * 0.7
                        vx = float(np.clip(0.82 * vx + 0.18 * ((cx_obs[i] - cx_cur) / dz), -0.22, 0.22))
                        vy = float(np.clip(0.82 * vy + 0.18 * ((cy_obs[i] - cy_cur) / dz), -0.22, 0.22))
                        cx_cur, cy_cur = (cx_obs[i], cy_obs[i])
                        continue
        cx_cur, cy_cur = (cx_pred, cy_pred)
    cx_s = _fit_huber_spline(zg, cx_obs, w_obs, H)
    cy_s = _fit_huber_spline(zg, cy_obs, w_obs, H)
    jump2 = np.hypot(cx_obs - cx_s, cy_obs - cy_s) > 0.07
    if jump2.any() and (~jump2 & np.isfinite(cx_obs)).sum() >= 5:
        w2 = w_obs.copy()
        w2[jump2] = 0.0
        cx_s = _fit_huber_spline(zg, cx_obs, w2, H)
        cy_s = _fit_huber_spline(zg, cy_obs, w2, H)
    return (zg, cx_s, cy_s)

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
        return (P_near, np.ones(len(P_near), dtype=bool))
    Pv = voxel_downsample_centroids(P_near, vox=vox)
    if len(Pv) < k_nn + 2:
        return (Pv, np.ones(len(Pv), dtype=bool))
    tree = cKDTree(Pv)
    _, nn_idx = tree.query(Pv, k=min(k_nn, len(Pv)), workers=1)
    nbrs = Pv[nn_idx]
    dP = nbrs - nbrs.mean(axis=1, keepdims=True)
    cov = np.einsum('nki,nkj->nij', dP, dP)
    _, evecs = np.linalg.eigh(cov)
    normals = evecs[:, :, 0]
    cx = np.interp(Pv[:, 2], zg, cx_s)
    cy = np.interp(Pv[:, 2], zg, cy_s)
    dx = Pv[:, 0] - cx
    dy = Pv[:, 1] - cy
    rad = np.hypot(dx, dy)
    nz = np.abs(normals[:, 2])
    rad_align = np.abs(dx * normals[:, 0] + dy * normals[:, 1]) / np.maximum(rad, 1e-06)
    is_bark = (nz < 0.38) & (rad_align > 0.6)
    return (Pv, is_bark)

def _taper_fill(gz, arr, ref_curve):
    """Fill missing/rejected slices smoothly using observed ratio to ref_curve."""
    out = arr.copy()
    valid = np.isfinite(out)
    if not valid.any():
        return ref_curve.copy()
    if valid.sum() == 1:
        rat = float(out[valid][0]) / max(float(ref_curve[valid][0]), 0.01)
        return np.clip(ref_curve * np.clip(rat, 0.7, 1.4), 0.005, 0.7)
    ratios = np.clip(out[valid] / np.maximum(ref_curve[valid], 0.01), 0.65, 1.45)
    r_int = np.interp(gz, gz[valid], ratios)
    z_top = float(gz[valid].max())
    above = gz > z_top
    if above.any():
        decay = np.exp(-np.maximum(gz[above] - z_top, 0.0) / 2.5)
        r_int[above] = 1.0 + (r_int[above] - 1.0) * decay
    return np.where(valid, out, np.clip(ref_curve * r_int, 0.005, 0.7))

def extract_tree(split: str, tid: str, t_meta, d2):
    las = laspy.read(str(DATA / split / 'laz' / f'{tid}.laz'))
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)
    H = float(t_meta['H'])
    zg, cx_s, cy_s = track_smooth_centerline(x, y, z, d2, H)
    dxdz = np.gradient(cx_s, zg)
    dydz = np.gradient(cy_s, zg)
    cx_pts = np.interp(z, zg, cx_s)
    cy_pts = np.interp(z, zg, cy_s)
    rad_pts = np.hypot(x - cx_pts, y - cy_pts)
    pz = np.arange(0.25, H + 0.55, 0.25)
    m_cr = rad_pts < 3.5
    zp_c, rp_c = (z[m_cr], rad_pts[m_cr])
    oz_c = np.argsort(zp_c)
    zp_c, rp_c = (zp_c[oz_c], rp_c[oz_c])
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
    vol_slice = np.pi * cr75 ** 2 * 0.25
    cum_vol_above = np.cumsum(vol_slice[::-1])[::-1]
    sqrt_vol_above = np.sqrt(cum_vol_above)
    tot_out = max(float(out_cnt.sum()), 1.0)
    out_above_frac = np.sqrt(np.cumsum(out_cnt[::-1])[::-1] / tot_out)
    m_cb = (pz >= 2.0) & (cr75 > 0.45)
    zc_pipe = float(pz[m_cb][0]) if m_cb.any() else float(t_meta['z_crown']) if np.isfinite(t_meta['z_crown']) else 0.65 * H
    pipe_glob = np.array([float(np.max(cr50)), float(np.max(cr75)), float(np.max(cr90)), float(cum_vol_above[0]), zc_pipe, (H - zc_pipe) / max(H, 1.0), float(np.interp(0.5 * H, pz, cr75)), float(np.interp(0.75 * H, pz, cr75))], dtype=np.float32)
    pipe_prof = np.column_stack([cr50, cr75, cr90, sqrt_vol_above, out_above_frac]).astype(np.float32)
    m_near = rad_pts < 0.45
    P_near = np.column_stack([x[m_near], y[m_near], z[m_near]])
    Pv, is_bark = filter_vertical_bark(P_near, zg, cx_s, cy_s, vox=0.015, k_nn=12)
    ov = np.argsort(Pv[:, 2])
    Pv = Pv[ov]
    is_bark = is_bark[ov]
    zv = Pv[:, 2]
    gz = np.arange(0.3, H + 0.51, 0.2)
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
        return (dp @ e1, dp @ e2)
    r_p1 = np.full(ng, np.nan)
    w_p1 = np.zeros(ng, dtype=np.float64)
    for i, zi in enumerate(gz):
        if zi < 0.08 * H or zi > 0.5 * H:
            continue
        a, b = (lo_v[i], hi_v[i])
        if b - a < 10:
            continue
        ux, uy = slice_perp_xy(Pv[a:b], zi)
        bk = is_bark[a:b]
        u_x, u_y = (ux[bk], uy[bk]) if bk.sum() >= 10 else (ux, uy)
        rr = np.hypot(u_x, u_y)
        keep = rr < 0.4
        if keep.sum() >= 10:
            fit = _sector_stats_and_fit(u_x[keep], u_y[keep], q_pct=45.0)
            if fit is not None and fit[4] >= 0.45 and (fit[3] < 0.025):
                r_p1[i] = fit[2]
                w_p1[i] = fit[4] * (fit[5] + 0.1)
    m_p1 = np.isfinite(r_p1) & (gz >= 0.12 * H) & (gz <= 0.48 * H)
    if m_p1.sum() >= 3:
        rem1 = np.clip((H - gz[m_p1]) / max(0.75 * H, 0.5), 0.03, 1.8) ** 0.72
        a_low = float(np.sum(w_p1[m_p1] * rem1 * r_p1[m_p1]) / max(np.sum(w_p1[m_p1] * rem1 * rem1), 1e-06))
    else:
        a_low = float(np.interp(0.2 * H, t_meta['sz'], t_meta['sr'])) * (0.75 / 0.8) ** 0.72
    r_prior_all = np.maximum(0.015, a_low * np.clip((H - gz) / max(0.75 * H, 0.5), 0.02, 2.0) ** 0.72)
    lo_vw = np.searchsorted(zv, gz - 0.18)
    hi_vw = np.searchsorted(zv, gz + 0.18)
    for i, zi in enumerate(gz):
        a, b = (lo_v[i], hi_v[i])
        if b - a < 10:
            a, b = (lo_vw[i], hi_vw[i])
        if b - a < 8:
            continue
        ux, uy = slice_perp_xy(Pv[a:b], zi)
        bk = is_bark[a:b]
        prior_r = float(r_prior_all[i])
        pre_keep = np.hypot(ux, uy) < max(prior_r + 0.12, 0.22)
        cx_l, cy_l = (0.0, 0.0)
        if (bk & pre_keep).sum() >= 10:
            pre_fit = _sector_stats_and_fit(ux[bk & pre_keep], uy[bk & pre_keep], init_r=prior_r, q_pct=45.0)
            if pre_fit is not None and pre_fit[4] >= 0.45 and (pre_fit[3] < 0.025):
                cx_l = float(np.clip(pre_fit[0], -0.06, 0.06))
                cy_l = float(np.clip(pre_fit[1], -0.06, 0.06))
        rp = np.hypot(ux - cx_l, uy - cy_l)
        r_lo = max(0.01, 0.65 * prior_r - 0.02)
        r_hi = max(0.06, 1.32 * prior_r + 0.03)
        corr = (rp >= r_lo) & (rp <= r_hi)
        if corr.sum() < 8:
            continue
        bark_frac[i] = float((bk & corr).sum()) / max(int(corr.sum()), 1)
        m_fit = bk & corr if (bk & corr).sum() >= 10 else corr
        if m_fit.sum() < 8:
            continue
        ux_u, uy_u = (ux[m_fit], uy[m_fit])
        fit50 = _sector_stats_and_fit(ux_u, uy_u, init_r=prior_r, q_pct=50.0, iqr_cut=0.03)
        fit35 = _sector_stats_and_fit(ux_u, uy_u, init_r=prior_r, q_pct=35.0, iqr_cut=0.03)
        if fit50 is not None:
            cx_o, cy_o, R50, res, az, cfr, ds50 = fit50
            d50 = 2.0 * R50
            if az >= 0.45 and res < 0.024 and (1.1 * prior_r <= d50 <= 2.6 * prior_r + 0.03):
                d_cyl_p50[i] = float(np.clip(d50, 0.01, 0.7))
                d_sec_p50[i] = float(np.clip(ds50, 0.01, 0.7))
                d_bark_med[i] = 2.0 * float(np.median(np.hypot(ux_u - cx_o, uy_u - cy_o)))
                az_cov_b[i] = az
                cyl_resid[i] = res
                cyl_shift[i] = float(np.hypot(cx_o, cy_o))
                if fit35 is not None:
                    d_cyl_p35[i] = float(np.clip(2.0 * fit35[2], 0.01, 0.7))
                else:
                    d_cyl_p35[i] = d_cyl_p50[i]
    rel_gz = gz / max(H, 1.0)
    m_tp = np.isfinite(d_cyl_p50) & (rel_gz >= 0.12) & (rel_gz <= 0.78)
    rem_g = np.clip((H - gz) / max(0.75 * H, 0.5), 0.02, 1.8)
    if m_tp.sum() >= 5:
        wt = np.maximum(az_cov_b[m_tp] * (bark_frac[m_tp] + 0.15), 0.05) / (cyl_resid[m_tp] + 0.01)
        u_t = np.log(rem_g[m_tp])
        y_t = np.log(d_cyl_p50[m_tp])
        lam_b = 4.0 * float(np.mean(wt))
        sw, su, sy = (float(np.sum(wt)), float(np.sum(wt * u_t)), float(np.sum(wt * y_t)))
        suu = float(np.sum(wt * u_t * u_t)) + lam_b
        suy = float(np.sum(wt * u_t * y_t)) + lam_b * 0.72
        det = sw * suu - su * su
        if abs(det) > 1e-08:
            b_cyl = float(np.clip((sw * suy - su * sy) / det, 0.48, 1.02))
            a_cyl = float(np.clip(np.exp((sy - b_cyl * su) / sw), 0.02, 0.7))
        else:
            b_cyl, a_cyl = (0.72, 2.0 * a_low)
    else:
        b_cyl, a_cyl = (0.72, 2.0 * a_low)
    tap_ref = np.maximum(0.01, a_cyl * rem_g ** b_cyl)
    d_cyl_p50 = _taper_fill(gz, d_cyl_p50, tap_ref)
    d_cyl_p35 = _taper_fill(gz, d_cyl_p35, tap_ref)
    d_bark_med = _taper_fill(gz, d_bark_med, tap_ref)
    d_sec_p50 = _taper_fill(gz, d_sec_p50, tap_ref)
    idx15 = int(np.searchsorted(gz, 0.15 * H))
    env_cyl = d_cyl_p50.copy()
    env_p35 = d_cyl_p35.copy()
    if idx15 < ng:
        c_sm = np.convolve(np.pad(env_cyl, 1, mode='edge'), [0.25, 0.5, 0.25], mode='valid')
        p_sm = np.convolve(np.pad(env_p35, 1, mode='edge'), [0.25, 0.5, 0.25], mode='valid')
        env_cyl[idx15:] = np.minimum.accumulate(c_sm[idx15:])
        env_p35[idx15:] = np.minimum.accumulate(p_sm[idx15:])
    feats = np.column_stack([d_cyl_p50, d_bark_med, d_sec_p50, d_cyl_p35, az_cov_b, bark_frac, cyl_resid, cyl_shift, tilt_rad, env_cyl, env_p35]).astype(np.float32)
    return dict(zg=zg.astype(np.float32), cx=cx_s.astype(np.float32), cy=cy_s.astype(np.float32), gz=gz.astype(np.float32), feats=feats, pz=pz.astype(np.float32), pipe_prof=pipe_prof, pipe_glob=pipe_glob, taper_ab=np.array([a_cyl, b_cyl, 2.0 * a_low], dtype=np.float32))

def run_test4():
    trees = SD.load('train')
    c2_tr = S3.load_c2('train')
    refs, _ = ES.read_refs(ES.V2)
    sec2 = dict(np.load(ROOT / 'preds' / 'fise_sec_v2_train.npz'))
    for tid in ['218', '424', '229', '715']:
        t0 = time.time()
        res = extract_tree('train', tid, trees[tid], c2_tr[tid])
        zg, cx, cy = (res['zg'], res['cx'], res['cy'])
        dxdz = np.gradient(cx, zg)
        dydz = np.gradient(cy, zg)
        max_tilt = float(np.degrees(np.arctan(np.hypot(dxdz, dydz))).max())
        zr, dr = refs[tid]
        dc = np.interp(zr, res['gz'], res['feats'][:, 0])
        dc35 = np.interp(zr, res['gz'], res['feats'][:, 3])
        env = np.interp(zr, res['gz'], res['feats'][:, 9])
        ds = 2.0 * np.interp(zr, trees[tid]['sz'], trees[tid]['sr'])
        dc_v2 = np.interp(zr, sec2[f'{tid}_z'], sec2[f'{tid}_f'][:, 4])
        print(f'FI {tid}: t={time.time() - t0:.2f}s tilt={max_tilt:.1f} | sr={np.sqrt(np.mean((ds - dr) ** 2)):.4f}({np.mean(ds - dr):+.4f}) v2={np.sqrt(np.mean((dc_v2 - dr) ** 2)):.4f} c50={np.sqrt(np.mean((dc - dr) ** 2)):.4f}({np.mean(dc - dr):+.4f}) c35={np.sqrt(np.mean((dc35 - dr) ** 2)):.4f}({np.mean(dc35 - dr):+.4f}) env={np.sqrt(np.mean((env - dr) ** 2)):.4f}({np.mean(env - dr):+.4f})', flush=True)

def _worker_extract(args):
    mode, tid, t_meta, d2 = args
    r = extract_tree(mode, tid, t_meta, d2)
    return (tid, r)

def extract_split_st2(mode: str):
    out_p = ROOT / 'preds' / f'stem_cyl_v2_{mode}.npz'
    t0 = time.time()
    trees = SD.load(mode)
    c2_d = S3.load_c2(mode)
    tids = sorted((t for t in trees if SD.source_of(t) in ('FI', 'SE')))
    tasks = [(mode, tid, trees[tid], c2_d[tid]) for tid in tids]
    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    res_all = {}
    max_tilts = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for tid, r in ex.map(_worker_extract, tasks, chunksize=2):
            dxdz = np.gradient(r['cx'], r['zg'])
            dydz = np.gradient(r['cy'], r['zg'])
            max_tilts.append(float(np.degrees(np.arctan(np.hypot(dxdz, dydz))).max()))
            for k, v in r.items():
                res_all[f'{tid}_{k}'] = v
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, **res_all)
    print(f'Saved {out_p} ({len(tids)} trees, {n_workers} workers, med/max tilt={np.median(max_tilts):.1f}/{np.max(max_tilts):.1f} deg) in {time.time() - t0:.1f}s', flush=True)

def diag_train_st2():
    trees = SD.load('train')
    refs, _ = ES.read_refs(ES.V2)
    d = np.load(ROOT / 'preds' / 'stem_cyl_v2_train.npz')
    sec2 = dict(np.load(ROOT / 'preds' / 'fise_sec_v2_train.npz'))
    for src in ('FI', 'SE'):
        for nm, lo_r, hi_r in (('low<0.45H', 0.0, 0.45), ('mid', 0.45, 0.55), ('high>=0.55H', 0.55, 1.5), ('ALL', 0.0, 1.5)):
            e_sr, e_v2, e_c50, e_c35, e_bm, e_env = ([], [], [], [], [], [])
            for tid in sorted(refs):
                if SD.source_of(tid) != src or tid not in trees:
                    continue
                zr, dr = refs[tid]
                H = float(trees[tid]['H'])
                m = (zr / H >= lo_r) & (zr / H < hi_r)
                if not m.any():
                    continue
                zm, dm = (zr[m], dr[m])
                gz = d[f'{tid}_gz']
                gf = d[f'{tid}_feats']
                e_sr.append(2.0 * np.interp(zm, trees[tid]['sz'], trees[tid]['sr']) - dm)
                e_v2.append(np.interp(zm, sec2[f'{tid}_z'], sec2[f'{tid}_f'][:, 4]) - dm)
                e_c50.append(np.interp(zm, gz, gf[:, 0]) - dm)
                e_c35.append(np.interp(zm, gz, gf[:, 3]) - dm)
                e_bm.append(np.interp(zm, gz, gf[:, 1]) - dm)
                e_env.append(np.interp(zm, gz, gf[:, 9]) - dm)

            def _st(el):
                ea = np.concatenate(el)
                return f'{np.sqrt(np.mean(ea ** 2)):.4f}({np.mean(ea):+.4f})'
            print(f'{src} {nm:11s}: sr={_st(e_sr)} | secv2={_st(e_v2)} | c50={_st(e_c50)} | c35={_st(e_c35)} | brkM={_st(e_bm)} | env={_st(e_env)}')

def main_st2():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if mode == 'test4':
        run_test4()
        return
    if mode in ('train', 'all'):
        extract_split_st2('train')
        diag_train_st2()
    if mode in ('test', 'all'):
        extract_split_st2('test')


# ==========================================================================
# Stage module: stem_tracker_v3.py (st3)
# ==========================================================================

'Phase 1.1b: Intensity-Gated Bark Filtering, Smooth-Centerline Sector Quantiles,\nRelaxed Upper-Crown Is-Bark Fits, and 3D Occupied Voxel/CPA Pipe-Model for FI & SE\n(preds/stem_cyl_v3_{train,test}.npz).\n\nReuses verified C^2 smooth centerlines from preds/stem_cyl_v2_{train,test}.npz.\nUsage: python src/stem_tracker_v3.py [train|test|all]\n'

def _vox_cpa_profiles_fise(dx, dy, z, gz, res: float, min_z: float):
    m = (z >= min_z) & (np.hypot(dx, dy) < 3.5)
    if not m.any():
        ng = len(gz)
        return (np.zeros(ng, np.float64), np.zeros(ng, np.float64))
    vx = np.clip(np.floor(dx[m] / res).astype(np.int64) + 512, 0, 1023)
    vy = np.clip(np.floor(dy[m] / res).astype(np.int64) + 512, 0, 1023)
    vz = np.clip(np.floor(z[m] / res).astype(np.int64) + 16, 0, 4095)
    keys3d = vz << 20 | vx << 10 | vy
    uv = np.unique(keys3d)
    uz = ((uv >> 20) - 16 + 0.5) * res
    uxy = uv & (1 << 20) - 1
    ord_xy = np.argsort(uxy)
    s_xy = uxy[ord_xy]
    s_z = uz[ord_xy]
    _, first_i = np.unique(s_xy, return_index=True)
    max_z_xy = np.maximum.reduceat(s_z, first_i)
    uz_s = np.sort(uz)
    mz_s = np.sort(max_z_xy)
    vox_ab = (len(uz_s) - np.searchsorted(uz_s, gz, side='left')) * res ** 3
    cpa_ab = (len(mz_s) - np.searchsorted(mz_s, gz, side='left')) * res ** 2
    return (vox_ab, cpa_ab)

def voxel_bark_intensity(P_near, I_raw, I_norm, zg, cx_s, cy_s, vox=0.015, k_nn=12):
    if len(P_near) < 30:
        return (P_near, I_raw, I_norm, np.ones(len(P_near), dtype=bool))
    q = np.floor(P_near / vox).astype(np.int64)
    q -= q.min(axis=0, keepdims=True)
    keys = (q[:, 0] << 40) + (q[:, 1] << 20) + q[:, 2]
    ord_k = np.argsort(keys)
    ks = keys[ord_k]
    Ps = P_near[ord_k]
    Irs = I_raw[ord_k]
    Ins = I_norm[ord_k]
    _, idx, cnt = np.unique(ks, return_index=True, return_counts=True)
    Pv = np.add.reduceat(Ps, idx, axis=0) / cnt[:, None]
    Irv = np.add.reduceat(Irs, idx) / cnt
    Inv = np.add.reduceat(Ins, idx) / cnt
    if len(Pv) < k_nn + 2:
        return (Pv, Irv, Inv, np.ones(len(Pv), dtype=bool))
    tree = cKDTree(Pv)
    _, nn_idx = tree.query(Pv, k=min(k_nn, len(Pv)), workers=1)
    nbrs = Pv[nn_idx]
    dP = nbrs - nbrs.mean(axis=1, keepdims=True)
    cov = np.einsum('nki,nkj->nij', dP, dP)
    _, evecs = np.linalg.eigh(cov)
    normals = evecs[:, :, 0]
    cx = np.interp(Pv[:, 2], zg, cx_s)
    cy = np.interp(Pv[:, 2], zg, cy_s)
    dx = Pv[:, 0] - cx
    dy = Pv[:, 1] - cy
    rad = np.hypot(dx, dy)
    nz = np.abs(normals[:, 2])
    rad_align = np.abs(dx * normals[:, 0] + dy * normals[:, 1]) / np.maximum(rad, 1e-06)
    is_bark = (nz < 0.38) & (rad_align > 0.6)
    return (Pv, Irv, Inv, is_bark)

def extract_tree_v3(args):
    split, tid, H, zg, cx_s, cy_s, gz2, gf2, ab2 = args
    src = SD.source_of(tid)
    las = laspy.read(str(DATA / split / 'laz' / f'{tid}.laz'))
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)
    inten = np.asarray(las.intensity, dtype=np.float64)
    p10, p50, p90 = np.percentile(inten, [10, 50, 90])
    i_norm = np.clip((inten - p50) / max(p90 - p10, 1.0), -4.0, 4.0)
    zg = zg.astype(np.float64)
    cx_s = cx_s.astype(np.float64)
    cy_s = cy_s.astype(np.float64)
    gz = gz2.astype(np.float64)
    ng = len(gz)
    dxdz = np.gradient(cx_s, zg)
    dydz = np.gradient(cy_s, zg)
    cx_pts = np.interp(z, zg, cx_s)
    cy_pts = np.interp(z, zg, cy_s)
    dx_pts = x - cx_pts
    dy_pts = y - cy_pts
    rad_pts = np.hypot(dx_pts, dy_pts)
    vox25, cpa25 = _vox_cpa_profiles_fise(dx_pts, dy_pts, z, gz, 0.25, 0.25 * H)
    sqrt_vox25 = np.sqrt(vox25)
    sqrt_cpa25 = np.sqrt(cpa25)
    m_near = rad_pts < 0.45
    P_near = np.column_stack([x[m_near], y[m_near], z[m_near]])
    Pv, Irv, Inv, is_bark = voxel_bark_intensity(P_near, inten[m_near], i_norm[m_near], zg, cx_s, cy_s, vox=0.015, k_nn=12)
    ov = np.argsort(Pv[:, 2])
    Pv, Irv, Inv, is_bark = (Pv[ov], Irv[ov], Inv[ov], is_bark[ov])
    zv = Pv[:, 2]
    c50_v = np.interp(zv, gz, gf2[:, 0].astype(np.float64))
    rv_p = np.hypot(Pv[:, 0] - np.interp(zv, zg, cx_s), Pv[:, 1] - np.interp(zv, zg, cy_s))
    ml = is_bark & (zv >= 0.8) & (zv <= min(4.0, 0.35 * H)) & (np.abs(rv_p - 0.5 * c50_v) < 0.03)
    il_p25 = float(np.percentile(Irv[ml], 25)) if ml.sum() >= 15 else float(np.percentile(Irv, 50))
    il_p50 = float(np.percentile(Irv[ml], 50)) if ml.sum() >= 15 else float(np.percentile(Irv, 50))
    m_out = (rad_pts >= 0.18) & (rad_pts < 1.0)
    zo = z[m_out]
    io = i_norm[m_out]
    oo = np.argsort(zo)
    zo, io = (zo[oo], io[oo])
    m_sc = rad_pts < 0.35
    zs_raw = z[m_sc]
    dxs_raw, dys_raw, r_raw = (dx_pts[m_sc], dy_pts[m_sc], rad_pts[m_sc])
    oraw = np.argsort(zs_raw)
    zs_raw, dxs_raw, dys_raw, r_raw = (zs_raw[oraw], dxs_raw[oraw], dys_raw[oraw], r_raw[oraw])
    q10_sc = np.full(ng, np.nan)
    q25_sc = np.full(ng, np.nan)
    cmed_sc = np.full(ng, np.nan)
    cfrac_sc = np.zeros(ng, dtype=np.float64)
    c50_wood = np.full(ng, np.nan)
    c35_wood = np.full(ng, np.nan)
    wood_frac = np.zeros(ng, dtype=np.float64)
    c50_rel = np.full(ng, np.nan)
    c35_rel = np.full(ng, np.nan)
    az_rel = np.zeros(ng, dtype=np.float64)
    i_bark_norm = np.zeros(ng, dtype=np.float64)
    i_out_diff = np.zeros(ng, dtype=np.float64)
    lo_s = np.searchsorted(zs_raw, gz - 0.25)
    hi_s = np.searchsorted(zs_raw, gz + 0.25)
    lo_v = np.searchsorted(zv, gz - 0.14)
    hi_v = np.searchsorted(zv, gz + 0.14)
    lo_vw = np.searchsorted(zv, gz - 0.2)
    hi_vw = np.searchsorted(zv, gz + 0.2)
    lo_o = np.searchsorted(zo, gz - 0.25)
    hi_o = np.searchsorted(zo, gz + 0.25)
    c50_v2 = gf2[:, 0].astype(np.float64)
    c35_v2 = gf2[:, 3].astype(np.float64)
    rem_g = np.clip((H - gz) / max(0.75 * H, 0.5), 0.02, 1.8)
    tap_ref = np.maximum(0.01, float(ab2[0]) * rem_g ** float(ab2[1]))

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
        return (dp @ e1, dp @ e2)
    for i, zi in enumerate(gz):
        prior_r = 0.5 * c50_v2[i]
        as_, bs_ = (lo_s[i], hi_s[i])
        if bs_ - as_ >= 16:
            rm, dxm, dym = (r_raw[as_:bs_], dxs_raw[as_:bs_], dys_raw[as_:bs_])
            ang = ((np.arctan2(dym, dxm) + np.pi) / (2.0 * np.pi) * 16).astype(np.int32) % 16
            s10, s25, cln = ([], [], [])
            for s in range(16):
                ms = ang == s
                if ms.sum() >= 3:
                    p10_s, p25_s, p75_s = np.percentile(rm[ms], [10, 25, 75])
                    s10.append(2.0 * p10_s)
                    s25.append(2.0 * p25_s)
                    if p75_s - p10_s < 0.05:
                        cln.append(2.0 * p25_s)
            if s10:
                q10_sc[i] = float(np.median(s10))
                q25_sc[i] = float(np.median(s25))
                cmed_sc[i] = float(np.median(cln)) if len(cln) >= 3 else q25_sc[i]
                cfrac_sc[i] = float(len(cln)) / 16.0
        ao, bo = (lo_o[i], hi_o[i])
        i_out_m = float(np.median(io[ao:bo])) if bo - ao >= 8 else 0.0
        a, b = (lo_v[i], hi_v[i])
        if b - a < 10:
            a, b = (lo_vw[i], hi_vw[i])
        if b - a < 8:
            i_out_diff[i] = -i_out_m
            continue
        ux, uy = slice_perp_xy(Pv[a:b], zi)
        bk = is_bark[a:b]
        ir = Irv[a:b]
        inm = Inv[a:b]
        pre_keep = np.hypot(ux, uy) < max(prior_r + 0.14, 0.24)
        cx_l, cy_l = (0.0, 0.0)
        if (bk & pre_keep).sum() >= 10:
            pf = _sector_stats_and_fit(ux[bk & pre_keep], uy[bk & pre_keep], init_r=prior_r, q_pct=45.0)
            if pf is not None and pf[4] >= 0.35 and (pf[3] < 0.03):
                cx_l = float(np.clip(pf[0], -0.06, 0.06))
                cy_l = float(np.clip(pf[1], -0.06, 0.06))
        rp = np.hypot(ux - cx_l, uy - cy_l)
        r_lo_t = max(0.01, 0.65 * prior_r - 0.02)
        r_hi_t = max(0.06, 1.32 * prior_r + 0.03)
        corr_t = bk & (rp >= r_lo_t) & (rp <= r_hi_t)
        if corr_t.sum() >= 8:
            i_bark_norm[i] = float(np.median(inm[corr_t]))
            i_out_diff[i] = i_bark_norm[i] - i_out_m
            if src == 'SE':
                wm = corr_t & (ir >= 0.7 * il_p25)
                wood_frac[i] = float(wm.sum()) / max(int(corr_t.sum()), 1)
                use_w = wm if wm.sum() >= 8 else corr_t
            else:
                wm = corr_t & (ir >= 0.45 * il_p25)
                wood_frac[i] = float(wm.sum()) / max(int(corr_t.sum()), 1)
                use_w = wm if wm.sum() >= 10 else corr_t
            f50w = _sector_stats_and_fit(ux[use_w], uy[use_w], init_r=prior_r, q_pct=50.0, iqr_cut=0.03)
            f35w = _sector_stats_and_fit(ux[use_w], uy[use_w], init_r=prior_r, q_pct=35.0, iqr_cut=0.03)
            if f50w is not None and f50w[4] >= 0.35 and (f50w[3] < 0.028):
                d50w = 2.0 * f50w[2]
                if 1.05 * prior_r <= d50w <= 2.65 * prior_r + 0.03:
                    c50_wood[i] = float(np.clip(d50w, 0.01, 0.7))
                    c35_wood[i] = float(np.clip(2.0 * f35w[2], 0.01, 0.7)) if f35w is not None else c50_wood[i]
        r_lo_r = max(0.01, 0.55 * prior_r - 0.02)
        r_hi_r = max(0.07, 1.55 * prior_r + 0.04)
        corr_r = bk & (rp >= r_lo_r) & (rp <= r_hi_r)
        if corr_r.sum() >= 8:
            f50r = _sector_stats_and_fit(ux[corr_r], uy[corr_r], init_r=prior_r, q_pct=50.0, iqr_cut=0.032)
            f35r = _sector_stats_and_fit(ux[corr_r], uy[corr_r], init_r=prior_r, q_pct=35.0, iqr_cut=0.032)
            if f50r is not None and f50r[4] >= 0.28 and (f50r[3] < 0.032):
                d50r = 2.0 * f50r[2]
                if 1.0 * prior_r <= d50r <= 3.0 * prior_r + 0.04:
                    c50_rel[i] = float(np.clip(d50r, 0.01, 0.7))
                    c35_rel[i] = float(np.clip(2.0 * f35r[2], 0.01, 0.7)) if f35r is not None else c50_rel[i]
                    az_rel[i] = f50r[4]
    q10_sc = _taper_fill(gz, q10_sc, c35_v2)
    q25_sc = _taper_fill(gz, q25_sc, c50_v2)
    cmed_sc = _taper_fill(gz, cmed_sc, c50_v2)
    c50_wood = _taper_fill(gz, c50_wood, c50_v2)
    c35_wood = _taper_fill(gz, c35_wood, c35_v2)
    c50_rel = _taper_fill(gz, c50_rel, tap_ref)
    c35_rel = _taper_fill(gz, c35_rel, tap_ref)
    idx15 = int(np.searchsorted(gz, 0.15 * H))
    env_wood = c50_wood.copy()
    env_rel = c50_rel.copy()
    env_sc = cmed_sc.copy()
    if idx15 < ng:
        for arr in (env_wood, env_rel, env_sc):
            sm = np.convolve(np.pad(arr, 1, mode='edge'), [0.25, 0.5, 0.25], mode='valid')
            arr[idx15:] = np.minimum.accumulate(sm[idx15:])
    feats3 = np.column_stack([q10_sc, q25_sc, cmed_sc, cfrac_sc, c50_wood, c35_wood, wood_frac, env_wood, c50_rel, c35_rel, az_rel, env_rel, env_sc, i_bark_norm, i_out_diff, sqrt_vox25, sqrt_cpa25]).astype(np.float32)
    return (tid, feats3, np.array([float(sqrt_vox25[0]), float(sqrt_cpa25[0]), il_p25, il_p50], dtype=np.float32))

def extract_split_st3(mode: str):
    out_p = ROOT / 'preds' / f'stem_cyl_v3_{mode}.npz'
    t0 = time.time()
    trees = SD.load(mode)
    cyl2 = np.load(ROOT / 'preds' / f'stem_cyl_v2_{mode}.npz')
    tids = sorted((t for t in trees if SD.source_of(t) in ('FI', 'SE')))
    tasks = [(mode, tid, float(trees[tid]['H']), cyl2[f'{tid}_zg'], cyl2[f'{tid}_cx'], cyl2[f'{tid}_cy'], cyl2[f'{tid}_gz'], cyl2[f'{tid}_feats'], cyl2[f'{tid}_taper_ab']) for tid in tids]
    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    res = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for tid, f3, g3 in ex.map(extract_tree_v3, tasks, chunksize=2):
            res[f'{tid}_f3'] = f3
            res[f'{tid}_g3'] = g3
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, **res)
    print(f'Saved {out_p} ({len(tids)} trees, f3_cols={f3.shape[1]}) in {time.time() - t0:.1f}s', flush=True)

def diag_train_st3():
    trees = SD.load('train')
    refs, _ = ES.read_refs(ES.V2)
    c2 = np.load(ROOT / 'preds' / 'stem_cyl_v2_train.npz')
    c3 = np.load(ROOT / 'preds' / 'stem_cyl_v3_train.npz')
    for src in ('FI', 'SE'):
        for nm, lo_r, hi_r in (('low<0.45H', 0.0, 0.45), ('high>=0.55H', 0.55, 1.5), ('ALL', 0.0, 1.5)):
            e_c50, e_wood, e_rel, e_sc = ([], [], [], [])
            for tid in sorted(refs):
                if SD.source_of(tid) != src or tid not in trees:
                    continue
                zr, dr = refs[tid]
                H = float(trees[tid]['H'])
                m = (zr / H >= lo_r) & (zr / H < hi_r)
                if not m.any():
                    continue
                zm, dm = (zr[m], dr[m])
                gz = c2[f'{tid}_gz']
                gf = c2[f'{tid}_feats']
                f3 = c3[f'{tid}_f3']
                e_c50.append(np.interp(zm, gz, gf[:, 0]) - dm)
                e_sc.append(np.interp(zm, gz, f3[:, 2]) - dm)
                e_wood.append(np.interp(zm, gz, f3[:, 4]) - dm)
                e_rel.append(np.interp(zm, gz, f3[:, 8]) - dm)

            def _st(el):
                ea = np.concatenate(el)
                return f'{np.sqrt(np.mean(ea ** 2)):.4f}({np.mean(ea):+.4f})'
            print(f'{src} {nm:11s}: c50_v2={_st(e_c50)} | wood={_st(e_wood)} | rel={_st(e_rel)} | sc_med={_st(e_sc)}')

def main_st3():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if mode in ('train', 'all'):
        extract_split_st3('train')
        diag_train_st3()
    if mode in ('test', 'all'):
        extract_split_st3('test')


# ==========================================================================
# Stage module: stem_tracker_v4.py (st4)
# ==========================================================================

os.environ['PYTHONWARNINGS'] = 'ignore'

def track_hybrid_centerline(d2, H: float):
    """Build outlier-cleaned smooth centerline on 0.25m zg from cache2 (median err FI~4.5mm, SE~1.7mm)."""
    sz = d2['sz'].astype(np.float64)
    sx = d2['sx'].astype(np.float64)
    sy = d2['sy'].astype(np.float64)
    srel = d2['srel'].astype(np.float64)
    k = min(11, len(sz) if len(sz) % 2 == 1 else len(sz) - 1)
    if k >= 3:
        mx = medfilt(sx, k)
        my = medfilt(sy, k)
        res = np.hypot(sx - mx, sy - my)
        ok = (res < 0.045) & (srel > 0.1)
        if ok.sum() < 5:
            ok = res < 0.08
        if ok.sum() >= 3:
            sx = np.interp(sz, sz[ok], sx[ok])
            sy = np.interp(sz, sz[ok], sy[ok])
    ker = np.exp(-0.5 * (np.arange(-6, 7) / 3.0) ** 2)
    ker /= ker.sum()
    pad = min(6, max(len(sz) - 1, 0))
    if pad > 0:
        sx_s = np.convolve(np.pad(sx, 6, mode='edge'), ker, mode='valid')
        sy_s = np.convolve(np.pad(sy, 6, mode='edge'), ker, mode='valid')
    else:
        sx_s, sy_s = (sx, sy)
    zg = np.arange(0.25, H + 0.55, 0.25)
    return (zg, np.interp(zg, sz, sx_s), np.interp(zg, sz, sy_s))

def filter_vertical_bark_v4(P_near, I_raw, I_norm, zg, cx_s, cy_s, is_se: bool):
    """Species/density-matched voxelization + 3D normal bark filter keeping intensity aligned."""
    if len(P_near) < 30:
        return (P_near, I_raw, I_norm, np.ones(len(P_near), dtype=bool))
    vox = 0.0085 if is_se else 0.012
    k_nn = 14 if is_se else 12
    q = np.floor(P_near / vox).astype(np.int64)
    q -= q.min(axis=0, keepdims=True)
    keys = (q[:, 0] << 40) + (q[:, 1] << 20) + q[:, 2]
    ord_k = np.argsort(keys)
    ks = keys[ord_k]
    Ps = P_near[ord_k]
    Irs = I_raw[ord_k]
    Ins = I_norm[ord_k]
    _, idx, cnt = np.unique(ks, return_index=True, return_counts=True)
    Pv = np.add.reduceat(Ps, idx, axis=0) / cnt[:, None]
    Irv = np.add.reduceat(Irs, idx) / cnt
    Inv = np.add.reduceat(Ins, idx) / cnt
    if len(Pv) < k_nn + 2:
        return (Pv, Irv, Inv, np.ones(len(Pv), dtype=bool))
    tree = cKDTree(Pv)
    _, nn_idx = tree.query(Pv, k=min(k_nn, len(Pv)), workers=1)
    nbrs = Pv[nn_idx]
    dP = nbrs - nbrs.mean(axis=1, keepdims=True)
    cov = np.einsum('nki,nkj->nij', dP, dP)
    _, evecs = np.linalg.eigh(cov)
    normals = evecs[:, :, 0]
    cx = np.interp(Pv[:, 2], zg, cx_s)
    cy = np.interp(Pv[:, 2], zg, cy_s)
    dx = Pv[:, 0] - cx
    dy = Pv[:, 1] - cy
    rad = np.hypot(dx, dy)
    nz = np.abs(normals[:, 2])
    rad_align = np.abs(dx * normals[:, 0] + dy * normals[:, 1]) / np.maximum(rad, 1e-06)
    nz_cut = 0.34 if is_se else 0.38
    ra_cut = 0.65 if is_se else 0.6
    is_bark = (nz < nz_cut) & (rad_align > ra_cut)
    return (Pv, Irv, Inv, is_bark)

def extract_tree_v4(split: str, tid: str, t_meta, d2):
    src = SD.source_of(tid)
    las = laspy.read(str(DATA / split / 'laz' / f'{tid}.laz'))
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)
    inten = np.asarray(las.intensity, dtype=np.float64)
    H = float(t_meta['H'])
    p10, p50, p90 = np.percentile(inten, [10, 50, 90])
    i_norm = np.clip((inten - p50) / max(p90 - p10, 1.0), -4.0, 4.0)
    zg, cx_s, cy_s = track_hybrid_centerline(d2, H)
    dxdz = np.clip(np.gradient(cx_s, zg), -0.22, 0.22)
    dydz = np.clip(np.gradient(cy_s, zg), -0.22, 0.22)
    cx_pts = np.interp(z, zg, cx_s)
    cy_pts = np.interp(z, zg, cy_s)
    dx_pts = x - cx_pts
    dy_pts = y - cy_pts
    rad_pts = np.hypot(dx_pts, dy_pts)
    pz = np.arange(0.25, H + 0.55, 0.25)
    m_cr = rad_pts < 3.5
    zp_c, rp_c = (z[m_cr], rad_pts[m_cr])
    oz_c = np.argsort(zp_c)
    zp_c, rp_c = (zp_c[oz_c], rp_c[oz_c])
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
    vol_slice = np.pi * cr75 ** 2 * 0.25
    cum_vol_above = np.cumsum(vol_slice[::-1])[::-1]
    sqrt_vol_above = np.sqrt(cum_vol_above)
    tot_out = max(float(out_cnt.sum()), 1.0)
    out_above_frac = np.sqrt(np.cumsum(out_cnt[::-1])[::-1] / tot_out)
    m_cb = (pz >= 2.0) & (cr75 > 0.45)
    zc_pipe = float(pz[m_cb][0]) if m_cb.any() else float(t_meta['z_crown']) if np.isfinite(t_meta['z_crown']) else 0.65 * H
    pipe_glob = np.array([float(np.max(cr50)), float(np.max(cr75)), float(np.max(cr90)), float(cum_vol_above[0]), zc_pipe, (H - zc_pipe) / max(H, 1.0), float(np.interp(0.5 * H, pz, cr75)), float(np.interp(0.75 * H, pz, cr75))], dtype=np.float32)
    pipe_prof = np.column_stack([cr50, cr75, cr90, sqrt_vol_above, out_above_frac]).astype(np.float32)
    is_se = src == 'SE'
    m_near = rad_pts < 0.45
    P_near = np.column_stack([x[m_near], y[m_near], z[m_near]])
    Pv, Irv, Inv, is_bark = filter_vertical_bark_v4(P_near, inten[m_near], i_norm[m_near], zg, cx_s, cy_s, is_se=is_se)
    ov = np.argsort(Pv[:, 2])
    Pv, Irv, Inv, is_bark = (Pv[ov], Irv[ov], Inv[ov], is_bark[ov])
    zv = Pv[:, 2]
    gz = np.arange(0.3, H + 0.51, 0.2)
    ng = len(gz)
    vox25, cpa25 = _vox_cpa_profiles_fise(dx_pts, dy_pts, z, gz, 0.25, 0.25 * H)
    sqrt_vox25 = np.sqrt(vox25)
    sqrt_cpa25 = np.sqrt(cpa25)
    d_cyl_p50 = np.full(ng, np.nan)
    d_cyl_p35 = np.full(ng, np.nan)
    d_bark_med = np.full(ng, np.nan)
    d_sec_p50 = np.full(ng, np.nan)
    az_cov_b = np.zeros(ng, dtype=np.float64)
    bark_frac = np.zeros(ng, dtype=np.float64)
    cyl_resid = np.full(ng, 0.05)
    cyl_shift = np.zeros(ng, dtype=np.float64)
    tilt_rad = np.arctan(np.hypot(np.interp(gz, zg, dxdz), np.interp(gz, zg, dydz)))
    half_z = 0.1 if is_se else 0.12
    lo_v = np.searchsorted(zv, gz - half_z)
    hi_v = np.searchsorted(zv, gz + half_z)
    lo_vw = np.searchsorted(zv, gz - 0.18)
    hi_vw = np.searchsorted(zv, gz + 0.18)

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
        return (dp @ e1, dp @ e2)
    r_p1 = np.full(ng, np.nan)
    w_p1 = np.zeros(ng, dtype=np.float64)
    for i, zi in enumerate(gz):
        if zi < 0.08 * H or zi > 0.5 * H:
            continue
        a, b = (lo_v[i], hi_v[i])
        if b - a < 10:
            continue
        ux, uy = slice_perp_xy(Pv[a:b], zi)
        bk = is_bark[a:b]
        u_x, u_y = (ux[bk], uy[bk]) if bk.sum() >= 10 else (ux, uy)
        rr = np.hypot(u_x, u_y)
        keep = rr < 0.4
        if keep.sum() >= 10:
            fit = _sector_stats_and_fit(u_x[keep], u_y[keep], q_pct=42.0)
            if fit is not None and fit[4] >= 0.45 and (fit[3] < 0.025):
                r_p1[i] = fit[2]
                w_p1[i] = fit[4] * (fit[5] + 0.1)
    m_p1 = np.isfinite(r_p1) & (gz >= 0.12 * H) & (gz <= 0.48 * H)
    if m_p1.sum() >= 3:
        rem1 = np.clip((H - gz[m_p1]) / max(0.75 * H, 0.5), 0.03, 1.8) ** 0.72
        a_low = float(np.sum(w_p1[m_p1] * rem1 * r_p1[m_p1]) / max(np.sum(w_p1[m_p1] * rem1 * rem1), 1e-06))
    else:
        a_low = float(np.interp(0.2 * H, t_meta['sz'], t_meta['sr'])) * (0.75 / 0.8) ** 0.72
    r_prior_all = np.maximum(0.015, a_low * np.clip((H - gz) / max(0.75 * H, 0.5), 0.02, 2.0) ** 0.72)
    rec_lim = 0.02 if is_se else 0.03
    q_main = 42.0 if is_se else 48.0
    q_low = 32.0 if is_se else 35.0
    iqr_c = 0.023 if is_se else 0.028
    d_cap = 2.6 * float(r_prior_all[0]) + 0.04
    for i, zi in enumerate(gz):
        a, b = (lo_v[i], hi_v[i])
        if b - a < 10:
            a, b = (lo_vw[i], hi_vw[i])
        if b - a < 8:
            continue
        ux, uy = slice_perp_xy(Pv[a:b], zi)
        bk = is_bark[a:b]
        prior_r = float(r_prior_all[i])
        pre_keep = np.hypot(ux, uy) < max(prior_r + 0.12, 0.22)
        cx_l, cy_l = (0.0, 0.0)
        if (bk & pre_keep).sum() >= 10:
            pre_fit = _sector_stats_and_fit(ux[bk & pre_keep], uy[bk & pre_keep], init_r=prior_r, q_pct=42.0)
            if pre_fit is not None and pre_fit[4] >= 0.45 and (pre_fit[3] < 0.025):
                cx_l = float(np.clip(pre_fit[0], -rec_lim, rec_lim))
                cy_l = float(np.clip(pre_fit[1], -rec_lim, rec_lim))
        rp = np.hypot(ux - cx_l, uy - cy_l)
        r_lo = max(0.01, (0.7 if is_se else 0.65) * prior_r - 0.015)
        r_hi_base = max(0.055, (1.24 if is_se else 1.32) * prior_r + (0.018 if is_se else 0.025))
        r_hi = min(r_hi_base, 0.55 * d_cap + 0.015) if is_se and zi > 0.2 * H else r_hi_base
        corr = (rp >= r_lo) & (rp <= r_hi)
        if corr.sum() < 8:
            continue
        bark_frac[i] = float((bk & corr).sum()) / max(int(corr.sum()), 1)
        m_fit = bk & corr if (bk & corr).sum() >= 10 else corr
        if m_fit.sum() < 8:
            continue
        ux_u, uy_u = (ux[m_fit], uy[m_fit])
        fit50 = _sector_stats_and_fit(ux_u, uy_u, init_r=prior_r, q_pct=q_main, iqr_cut=iqr_c)
        fit35 = _sector_stats_and_fit(ux_u, uy_u, init_r=prior_r, q_pct=q_low, iqr_cut=iqr_c)
        if fit50 is not None:
            cx_o, cy_o, R50, res, az, _, ds50 = fit50
            d50 = 2.0 * R50
            d_hi = min(2.35 * prior_r + 0.02, d_cap + 0.012) if is_se and zi > 0.2 * H else 2.55 * prior_r + 0.025
            if az >= 0.45 and res < 0.023 and (1.1 * prior_r <= d50 <= d_hi):
                d_cyl_p50[i] = float(np.clip(d50, 0.01, 0.7))
                d_sec_p50[i] = float(np.clip(ds50, 0.01, 0.7))
                d_bark_med[i] = 2.0 * float(np.median(np.hypot(ux_u - cx_o, uy_u - cy_o)))
                az_cov_b[i] = az
                cyl_resid[i] = res
                cyl_shift[i] = float(np.hypot(cx_o, cy_o))
                d_cyl_p35[i] = float(np.clip(2.0 * fit35[2], 0.01, 0.7)) if fit35 is not None else d_cyl_p50[i]
                if is_se and zi >= 0.18 * H:
                    d_cap = min(d_cap, 0.5 * d_cap + 0.5 * d_cyl_p50[i] + 0.005)
    ok_d = np.isfinite(d_cyl_p50)
    if is_se and ok_d.sum() >= 5:
        v_idx = np.flatnonzero(ok_d)
        vv = d_cyl_p50[v_idx]
        mv = medfilt(vv, min(5, len(vv) if len(vv) % 2 == 1 else len(vv) - 1))
        bad = vv > np.maximum(1.1 * mv, mv + 0.01)
        if bad.any():
            b_idx = v_idx[bad]
            d_cyl_p50[b_idx] = np.nan
            d_cyl_p35[b_idx] = np.nan
            d_bark_med[b_idx] = np.nan
            d_sec_p50[b_idx] = np.nan
    rel_gz = gz / max(H, 1.0)
    m_tp = np.isfinite(d_cyl_p50) & (rel_gz >= 0.12) & (rel_gz <= 0.78)
    rem_g = np.clip((H - gz) / max(0.75 * H, 0.5), 0.02, 1.8)
    if m_tp.sum() >= 5:
        wt = np.maximum(az_cov_b[m_tp] * (bark_frac[m_tp] + 0.15), 0.05) / (cyl_resid[m_tp] + 0.01)
        if is_se:
            wt *= np.exp(-np.maximum(rel_gz[m_tp] - 0.52, 0.0) * 1.5)
        u_t = np.log(rem_g[m_tp])
        y_t = np.log(d_cyl_p50[m_tp])
        lam_b = (8.0 if is_se else 4.0) * float(np.mean(wt))
        sw, su, sy = (float(np.sum(wt)), float(np.sum(wt * u_t)), float(np.sum(wt * y_t)))
        suu = float(np.sum(wt * u_t * u_t)) + lam_b
        suy = float(np.sum(wt * u_t * y_t)) + lam_b * 0.72
        det = sw * suu - su * su
        if abs(det) > 1e-08:
            b_lo, b_hi = (0.54, 1.0) if is_se else (0.48, 1.02)
            b_cyl = float(np.clip((sw * suy - su * sy) / det, b_lo, b_hi))
            a_cyl = float(np.clip(np.exp((sy - b_cyl * su) / sw), 0.02, 0.7))
        else:
            b_cyl, a_cyl = (0.72, 2.0 * a_low)
    else:
        b_cyl, a_cyl = (0.72, 2.0 * a_low)
    tap_ref = np.maximum(0.01, a_cyl * rem_g ** b_cyl)
    d_cyl_p50 = _taper_fill(gz, d_cyl_p50, tap_ref)
    d_cyl_p35 = _taper_fill(gz, d_cyl_p35, tap_ref)
    d_bark_med = _taper_fill(gz, d_bark_med, tap_ref)
    d_sec_p50 = _taper_fill(gz, d_sec_p50, tap_ref)
    idx15 = int(np.searchsorted(gz, 0.15 * H))
    env_cyl = d_cyl_p50.copy()
    env_p35 = d_cyl_p35.copy()
    if idx15 < ng:
        c_sm = np.convolve(np.pad(env_cyl, 1, mode='edge'), [0.25, 0.5, 0.25], mode='valid')
        p_sm = np.convolve(np.pad(env_p35, 1, mode='edge'), [0.25, 0.5, 0.25], mode='valid')
        env_cyl[idx15:] = np.minimum.accumulate(c_sm[idx15:])
        env_p35[idx15:] = np.minimum.accumulate(p_sm[idx15:])
    feats = np.column_stack([d_cyl_p50, d_bark_med, d_sec_p50, d_cyl_p35, az_cov_b, bark_frac, cyl_resid, cyl_shift, tilt_rad, env_cyl, env_p35]).astype(np.float32)
    c50_v = np.interp(zv, gz, d_cyl_p50)
    rv_p = np.hypot(Pv[:, 0] - np.interp(zv, zg, cx_s), Pv[:, 1] - np.interp(zv, zg, cy_s))
    ml = is_bark & (zv >= 0.8) & (zv <= min(4.0, 0.35 * H)) & (np.abs(rv_p - 0.5 * c50_v) < 0.03)
    il_p25 = float(np.percentile(Irv[ml], 25)) if ml.sum() >= 15 else float(np.percentile(Irv, 50))
    il_p50 = float(np.percentile(Irv[ml], 50)) if ml.sum() >= 15 else float(np.percentile(Irv, 50))
    m_out = (rad_pts >= 0.18) & (rad_pts < 1.0)
    zo, io = (z[m_out], i_norm[m_out])
    oo = np.argsort(zo)
    zo, io = (zo[oo], io[oo])
    m_sc = rad_pts < 0.35
    zs_raw, dxs_raw, dys_raw, r_raw = (z[m_sc], dx_pts[m_sc], dy_pts[m_sc], rad_pts[m_sc])
    oraw = np.argsort(zs_raw)
    zs_raw, dxs_raw, dys_raw, r_raw = (zs_raw[oraw], dxs_raw[oraw], dys_raw[oraw], r_raw[oraw])
    q10_sc = np.full(ng, np.nan)
    q25_sc = np.full(ng, np.nan)
    cmed_sc = np.full(ng, np.nan)
    cfrac_sc = np.zeros(ng, dtype=np.float64)
    c50_wood = np.full(ng, np.nan)
    c35_wood = np.full(ng, np.nan)
    wood_frac = np.zeros(ng, dtype=np.float64)
    c50_rel = np.full(ng, np.nan)
    c35_rel = np.full(ng, np.nan)
    az_rel = np.zeros(ng, dtype=np.float64)
    i_bark_norm = np.zeros(ng, dtype=np.float64)
    i_out_diff = np.zeros(ng, dtype=np.float64)
    lo_s = np.searchsorted(zs_raw, gz - 0.25)
    hi_s = np.searchsorted(zs_raw, gz + 0.25)
    lo_v3 = np.searchsorted(zv, gz - 0.14)
    hi_v3 = np.searchsorted(zv, gz + 0.14)
    lo_vw3 = np.searchsorted(zv, gz - 0.2)
    hi_vw3 = np.searchsorted(zv, gz + 0.2)
    lo_o = np.searchsorted(zo, gz - 0.25)
    hi_o = np.searchsorted(zo, gz + 0.25)
    for i, zi in enumerate(gz):
        prior_r = 0.5 * d_cyl_p50[i]
        as_, bs_ = (lo_s[i], hi_s[i])
        if bs_ - as_ >= 16:
            rm, dxm, dym = (r_raw[as_:bs_], dxs_raw[as_:bs_], dys_raw[as_:bs_])
            ang = ((np.arctan2(dym, dxm) + np.pi) / (2.0 * np.pi) * 16).astype(np.int32) % 16
            s10, s25, cln = ([], [], [])
            for s in range(16):
                ms = ang == s
                if ms.sum() >= 3:
                    p10_s, p25_s, p75_s = np.percentile(rm[ms], [10, 25, 75])
                    s10.append(2.0 * p10_s)
                    s25.append(2.0 * p25_s)
                    if p75_s - p10_s < 0.05:
                        cln.append(2.0 * p25_s)
            if s10:
                q10_sc[i] = float(np.median(s10))
                q25_sc[i] = float(np.median(s25))
                cmed_sc[i] = float(np.median(cln)) if len(cln) >= 3 else q25_sc[i]
                cfrac_sc[i] = float(len(cln)) / 16.0
        ao, bo = (lo_o[i], hi_o[i])
        i_out_m = float(np.median(io[ao:bo])) if bo - ao >= 8 else 0.0
        a, b = (lo_v3[i], hi_v3[i])
        if b - a < 10:
            a, b = (lo_vw3[i], hi_vw3[i])
        if b - a < 8:
            i_out_diff[i] = -i_out_m
            continue
        ux, uy = slice_perp_xy(Pv[a:b], zi)
        bk = is_bark[a:b]
        ir = Irv[a:b]
        inm = Inv[a:b]
        pre_keep = np.hypot(ux, uy) < max(prior_r + 0.14, 0.24)
        cx_l, cy_l = (0.0, 0.0)
        if (bk & pre_keep).sum() >= 10:
            pf = _sector_stats_and_fit(ux[bk & pre_keep], uy[bk & pre_keep], init_r=prior_r, q_pct=45.0)
            if pf is not None and pf[4] >= 0.35 and (pf[3] < 0.03):
                cx_l = float(np.clip(pf[0], -rec_lim, rec_lim))
                cy_l = float(np.clip(pf[1], -rec_lim, rec_lim))
        rp = np.hypot(ux - cx_l, uy - cy_l)
        r_lo_t = max(0.01, 0.65 * prior_r - 0.02)
        r_hi_t = max(0.06, 1.32 * prior_r + 0.03)
        corr_t = bk & (rp >= r_lo_t) & (rp <= r_hi_t)
        if corr_t.sum() >= 8:
            i_bark_norm[i] = float(np.median(inm[corr_t]))
            i_out_diff[i] = i_bark_norm[i] - i_out_m
            if src == 'SE':
                wm = corr_t & (ir >= 0.7 * il_p25)
                wood_frac[i] = float(wm.sum()) / max(int(corr_t.sum()), 1)
                use_w = wm if wm.sum() >= 8 else corr_t
            else:
                wm = corr_t & (ir >= 0.45 * il_p25)
                wood_frac[i] = float(wm.sum()) / max(int(corr_t.sum()), 1)
                use_w = wm if wm.sum() >= 10 else corr_t
            f50w = _sector_stats_and_fit(ux[use_w], uy[use_w], init_r=prior_r, q_pct=q_main, iqr_cut=0.028)
            f35w = _sector_stats_and_fit(ux[use_w], uy[use_w], init_r=prior_r, q_pct=q_low, iqr_cut=0.028)
            if f50w is not None and f50w[4] >= 0.35 and (f50w[3] < 0.028):
                d50w = 2.0 * f50w[2]
                if 1.05 * prior_r <= d50w <= 2.65 * prior_r + 0.03:
                    c50_wood[i] = float(np.clip(d50w, 0.01, 0.7))
                    c35_wood[i] = float(np.clip(2.0 * f35w[2], 0.01, 0.7)) if f35w is not None else c50_wood[i]
        r_lo_r = max(0.01, 0.55 * prior_r - 0.02)
        r_hi_r = max(0.07, 1.55 * prior_r + 0.04)
        corr_r = bk & (rp >= r_lo_r) & (rp <= r_hi_r)
        if corr_r.sum() >= 8:
            f50r = _sector_stats_and_fit(ux[corr_r], uy[corr_r], init_r=prior_r, q_pct=q_main, iqr_cut=0.03)
            f35r = _sector_stats_and_fit(ux[corr_r], uy[corr_r], init_r=prior_r, q_pct=q_low, iqr_cut=0.03)
            if f50r is not None and f50r[4] >= 0.28 and (f50r[3] < 0.032):
                d50r = 2.0 * f50r[2]
                if 1.0 * prior_r <= d50r <= 3.0 * prior_r + 0.04:
                    c50_rel[i] = float(np.clip(d50r, 0.01, 0.7))
                    c35_rel[i] = float(np.clip(2.0 * f35r[2], 0.01, 0.7)) if f35r is not None else c50_rel[i]
                    az_rel[i] = f50r[4]
    q10_sc = _taper_fill(gz, q10_sc, d_cyl_p35)
    q25_sc = _taper_fill(gz, q25_sc, d_cyl_p50)
    cmed_sc = _taper_fill(gz, cmed_sc, d_cyl_p50)
    c50_wood = _taper_fill(gz, c50_wood, d_cyl_p50)
    c35_wood = _taper_fill(gz, c35_wood, d_cyl_p35)
    c50_rel = _taper_fill(gz, c50_rel, tap_ref)
    c35_rel = _taper_fill(gz, c35_rel, tap_ref)
    env_wood = c50_wood.copy()
    env_rel = c50_rel.copy()
    env_sc = cmed_sc.copy()
    if idx15 < ng:
        for arr in (env_wood, env_rel, env_sc):
            sm = np.convolve(np.pad(arr, 1, mode='edge'), [0.25, 0.5, 0.25], mode='valid')
            arr[idx15:] = np.minimum.accumulate(sm[idx15:])
    f3 = np.column_stack([q10_sc, q25_sc, cmed_sc, cfrac_sc, c50_wood, c35_wood, wood_frac, env_wood, c50_rel, c35_rel, az_rel, env_rel, env_sc, i_bark_norm, i_out_diff, sqrt_vox25, sqrt_cpa25]).astype(np.float32)
    g3 = np.array([float(sqrt_vox25[0]), float(sqrt_cpa25[0]), il_p25, il_p50], dtype=np.float32)
    return dict(zg=zg.astype(np.float32), cx=cx_s.astype(np.float32), cy=cy_s.astype(np.float32), gz=gz.astype(np.float32), feats=feats, pz=pz.astype(np.float32), pipe_prof=pipe_prof, pipe_glob=pipe_glob, taper_ab=np.array([a_cyl, b_cyl, 2.0 * a_low], dtype=np.float32), f3=f3, g3=g3)

def _worker_v4(args):
    mode, tid, t_meta, d2 = args
    return (tid, extract_tree_v4(mode, tid, t_meta, d2))

def extract_split_st4(mode: str):
    out_p = ROOT / 'preds' / f'stem_cyl_v4_{mode}.npz'
    t0 = time.time()
    trees = SD.load(mode)
    c2_d = S3.load_c2(mode)
    tids = sorted((t for t in trees if SD.source_of(t) in ('FI', 'SE')))
    tasks = [(mode, tid, trees[tid], c2_d[tid]) for tid in tids]
    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    res_all = {}
    max_tilts = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for tid, r in ex.map(_worker_v4, tasks, chunksize=2):
            dxdz = np.gradient(r['cx'], r['zg'])
            dydz = np.gradient(r['cy'], r['zg'])
            max_tilts.append(float(np.degrees(np.arctan(np.hypot(dxdz, dydz))).max()))
            for k, v in r.items():
                res_all[f'{tid}_{k}'] = v
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, **res_all)
    print(f'Saved {out_p} ({len(tids)} trees, {n_workers} workers, med/max tilt={np.median(max_tilts):.1f}/{np.max(max_tilts):.1f} deg) in {time.time() - t0:.1f}s', flush=True)

def diag_train_st4():
    trees = SD.load('train')
    refs, df = ES.read_refs(ES.V2)
    df = df.copy()
    df['TreeID'] = df['TreeID'].astype(str)
    d = np.load(ROOT / 'preds' / 'stem_cyl_v4_train.npz')
    xy_meds = {}
    for src in ('FI', 'SE'):
        sub = df[df['source'] == src]
        errs = []
        for tid, g in sub.groupby('TreeID'):
            if f'{tid}_zg' not in d:
                continue
            cx = np.interp(g['Z'].values, d[f'{tid}_zg'], d[f'{tid}_cx'])
            cy = np.interp(g['Z'].values, d[f'{tid}_zg'], d[f'{tid}_cy'])
            errs.append(np.hypot(cx - g['X'].values, cy - g['Y'].values))
        ea = np.concatenate(errs)
        xy_meds[src] = float(np.median(ea))
        print(f'{src} XY err: med={xy_meds[src]:.4f}m p90={np.percentile(ea, 90):.4f}m p99={np.percentile(ea, 99):.4f}m max={ea.max():.4f}m >0.1m={np.mean(ea > 0.1) * 100:.2f}%', flush=True)
    c50_all = {}
    for src in ('FI', 'SE'):
        for nm, lo_r, hi_r in (('low<0.45H', 0.0, 0.45), ('mid', 0.45, 0.55), ('high>=0.55H', 0.55, 1.5), ('ALL', 0.0, 1.5)):
            e_sr, e_c50, e_c35, e_bm, e_env, e_wood, e_sc = ([], [], [], [], [], [], [])
            for tid in sorted(refs):
                if SD.source_of(tid) != src or tid not in trees:
                    continue
                zr, dr = refs[tid]
                H = float(trees[tid]['H'])
                m = (zr / H >= lo_r) & (zr / H < hi_r)
                if not m.any():
                    continue
                zm, dm = (zr[m], dr[m])
                gz = d[f'{tid}_gz']
                gf = d[f'{tid}_feats']
                f3 = d[f'{tid}_f3']
                e_sr.append(2.0 * np.interp(zm, trees[tid]['sz'], trees[tid]['sr']) - dm)
                e_c50.append(np.interp(zm, gz, gf[:, 0]) - dm)
                e_c35.append(np.interp(zm, gz, gf[:, 3]) - dm)
                e_bm.append(np.interp(zm, gz, gf[:, 1]) - dm)
                e_env.append(np.interp(zm, gz, gf[:, 9]) - dm)
                e_wood.append(np.interp(zm, gz, f3[:, 4]) - dm)
                e_sc.append(np.interp(zm, gz, f3[:, 2]) - dm)

            def _st(el):
                ea = np.concatenate(el)
                return f'{np.sqrt(np.mean(ea ** 2)):.4f}({np.mean(ea):+.4f})'
            if nm == 'ALL':
                c50_all[src] = float(np.sqrt(np.mean(np.concatenate(e_c50) ** 2)))
            print(f'{src} {nm:11s}: sr={_st(e_sr)} | c50={_st(e_c50)} | c35={_st(e_c35)} | env={_st(e_env)} | wood={_st(e_wood)} | sc={_st(e_sc)}', flush=True)
    assert xy_meds['FI'] <= 0.0055, f"FI XY med too high: {xy_meds['FI']:.4f}"
    assert xy_meds['SE'] <= 0.0025, f"SE XY med too high: {xy_meds['SE']:.4f}"
    assert c50_all['FI'] < 0.0128, f"FI c50 too high: {c50_all['FI']:.4f}"
    assert c50_all['SE'] < 0.008, f"SE c50 too high: {c50_all['SE']:.4f}"
    print(f"PASS v4 gates: FI XY med={xy_meds['FI']:.4f}, SE XY med={xy_meds['SE']:.4f}, FI c50={c50_all['FI']:.4f}, SE c50={c50_all['SE']:.4f}", flush=True)

def main_st4():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if mode in ('train', 'all'):
        extract_split_st4('train')
        diag_train_st4()
    if mode in ('test', 'all'):
        extract_split_st4('test')


# ==========================================================================
# Stage module: stem_tracker_v5.py (st5)
# ==========================================================================

'Phase 4.1: 3D-Wood Structure-Tensor & Sway-Invariant Minimum-Width Caliper Tracker (stem_cyl_v5).\n\nTargets upper-crown FI branch inflation (Z = 14-22 m) and multi-scan wind-sway peanut distortion:\n1. Reuses exact stem_cyl_v4 hybrid centerline & tangent (`zg, cx, cy`).\n2. 3D structure-tensor voxel filter (`VOX=0.025 m, KNN=16`): keeps woody bark (`sph < 0.28`, `|n_z| < 0.45`)\n   while quantifying foliage clutter fraction `fol_clutter`.\n3. Computes 14 clean geometry features per 0.20 m slice (`v5_f`), including calibrated 18-angle\n   minimum/median trimmed calipers (`d_caliper_min`, `d_caliper_p15`, `d_caliper_med`), PCA minor-axis\n   diameter (`d_minor_pca`), elongation (`ecc_w3d`), woody Huber-IRLS circle (`c50_w3d`), inner\n   16-sector quantiles (`q35_w3d`, `q20_w3d`), and monotone upper envelopes (`env_w3d`, `env_cal_min`).\n\nUsage:\n  e:\\coda\\.venv\\Scripts\\python.exe src/stem_tracker_v5.py all\n'

os.environ['PYTHONWARNINGS'] = 'ignore'

VOX = 0.025

KNN = 16

CALIPER_NORM = 0.9510565

THETAS = np.linspace(0.0, np.pi, 18, endpoint=False)

COS_T = np.cos(THETAS)[None, :]

SIN_T = np.sin(THETAS)[None, :]

def extract_tree_v5(split: str, tid: str, t_meta, c4_data: dict):
    src = SD.source_of(tid)
    is_se = src == 'SE'
    H = float(t_meta['H'])
    zg = c4_data[f'{tid}_zg'].astype(np.float64)
    cx_s = c4_data[f'{tid}_cx'].astype(np.float64)
    cy_s = c4_data[f'{tid}_cy'].astype(np.float64)
    gz = c4_data[f'{tid}_gz'].astype(np.float64)
    c4_f = c4_data[f'{tid}_feats'].astype(np.float64)
    c4_c50 = c4_f[:, 0]
    c4_env = c4_f[:, 9]
    ng = len(gz)
    las = laspy.read(str(DATA / split / 'laz' / f'{tid}.laz'))
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)
    cx_pts = np.interp(z, zg, cx_s)
    cy_pts = np.interp(z, zg, cy_s)
    rad_pts = np.hypot(x - cx_pts, y - cy_pts)
    m_near = rad_pts < 0.5
    if m_near.sum() >= 20:
        Pn = np.column_stack([x[m_near], y[m_near], z[m_near]])
        q = np.floor(Pn / VOX).astype(np.int64)
        q -= q.min(axis=0, keepdims=True)
        keys = (q[:, 0] << 40) + (q[:, 1] << 20) + q[:, 2]
        ok_ord = np.argsort(keys)
        ks = keys[ok_ord]
        Ps = Pn[ok_ord]
        _, idx, cnt = np.unique(ks, return_index=True, return_counts=True)
        Pv = np.add.reduceat(Ps, idx, axis=0) / cnt[:, None]
    else:
        Pv = np.column_stack([x[m_near], y[m_near], z[m_near]])
    if len(Pv) >= KNN + 2:
        tree = cKDTree(Pv)
        _, nn = tree.query(Pv, k=KNN, workers=1)
        nbrs = Pv[nn]
        dP = nbrs - nbrs.mean(axis=1, keepdims=True)
        cov = np.einsum('nki,nkj->nij', dP, dP)
        evals, evecs = np.linalg.eigh(cov)
        evals = np.maximum(evals, 0.0)
        sph = evals[:, 0] / (evals[:, 2] + 1e-09)
        nz = np.abs(evecs[:, 2, 0])
        is_wood = (sph < 0.28) & (nz < 0.45)
    else:
        is_wood = np.ones(len(Pv), dtype=bool)
    ov = np.argsort(Pv[:, 2])
    Pv = Pv[ov]
    is_wood = is_wood[ov]
    zv = Pv[:, 2]
    dxdz = np.clip(np.gradient(cx_s, zg), -0.22, 0.22)
    dydz = np.clip(np.gradient(cy_s, zg), -0.22, 0.22)

    def slice_perp_xy(P_sl, zi):
        tx = float(np.interp(zi, zg, dxdz))
        ty = float(np.interp(zi, zg, dydz))
        cx_i = float(np.interp(zi, zg, cx_s))
        cy_i = float(np.interp(zi, zg, cy_s))
        t_v = np.array([tx, ty, 1.0], dtype=np.float64)
        t_v /= np.linalg.norm(t_v)
        e1 = np.array([1.0, 0.0, -t_v[0] / t_v[2]], dtype=np.float64)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(t_v, e1)
        dp = P_sl - np.array([cx_i, cy_i, zi], dtype=np.float64)
        return (dp @ e1, dp @ e2)
    c50_w3d = np.full(ng, np.nan)
    q35_w3d = np.full(ng, np.nan)
    q20_w3d = np.full(ng, np.nan)
    d_cal_min = np.full(ng, np.nan)
    d_cal_p15 = np.full(ng, np.nan)
    d_cal_med = np.full(ng, np.nan)
    ecc_w3d = np.ones(ng, dtype=np.float64)
    d_min_pca = np.full(ng, np.nan)
    wood_frac = np.zeros(ng, dtype=np.float64)
    fol_clutter = np.zeros(ng, dtype=np.float64)
    az_cov_w = np.zeros(ng, dtype=np.float64)
    res_w3d = np.full(ng, 0.03, dtype=np.float64)
    lo_v = np.searchsorted(zv, gz - 0.25)
    hi_v = np.searchsorted(zv, gz + 0.25)
    rec_lim = 0.025 if is_se else 0.035
    for i, zi in enumerate(gz):
        a, b = (lo_v[i], hi_v[i])
        prior_r = max(0.5 * float(c4_c50[i]), 0.008)
        if b - a < 10:
            continue
        ux, uy = slice_perp_xy(Pv[a:b], zi)
        wk = is_wood[a:b]
        rp0 = np.hypot(ux, uy)
        m_fol = (rp0 >= max(0.5 * prior_r, 0.01)) & (rp0 <= prior_r + 0.3)
        if m_fol.any():
            fol_clutter[i] = float((~wk[m_fol]).sum()) / float(m_fol.sum())
        use_w = wk if wk.sum() >= 10 else np.ones(len(ux), dtype=bool)
        r_lo = max(0.008, 0.55 * prior_r - 0.015)
        r_hi = max(0.065, 1.45 * prior_r + 0.035)
        corr0 = use_w & (rp0 >= r_lo) & (rp0 <= r_hi)
        cx_l, cy_l = (0.0, 0.0)
        if corr0.sum() >= 10:
            pre = _sector_stats_and_fit(ux[corr0], uy[corr0], init_r=prior_r, q_pct=42.0)
            if pre is not None and pre[4] >= 0.3 and (pre[3] < 0.032):
                cx_l = float(np.clip(pre[0], -rec_lim, rec_lim))
                cy_l = float(np.clip(pre[1], -rec_lim, rec_lim))
        rp = np.hypot(ux - cx_l, uy - cy_l)
        all_corr = (rp >= r_lo) & (rp <= r_hi)
        if all_corr.any():
            wood_frac[i] = float((wk & all_corr).sum()) / float(all_corr.sum())
        cw = use_w & all_corr
        if cw.sum() < 8:
            continue
        uxw = ux[cw] - cx_l
        uyw = uy[cw] - cy_l
        rpw = rp[cw]
        ang = ((np.arctan2(uyw, uxw) + np.pi) / (2.0 * np.pi) * 16).astype(np.int32) % 16
        s20, s35 = ([], [])
        occ_sec = 0
        for s_idx in range(16):
            ms = ang == s_idx
            if ms.sum() >= 2:
                occ_sec += 1
                p20_v, p35_v = np.percentile(rpw[ms], [20, 35])
                s20.append(2.0 * p20_v)
                s35.append(2.0 * p35_v)
            elif ms.sum() == 1:
                s20.append(2.0 * float(rpw[ms][0]))
                s35.append(2.0 * float(rpw[ms][0]))
        az_cov_w[i] = float(occ_sec) / 16.0
        if s20:
            q20_w3d[i] = float(np.clip(np.median(s20), 0.005, 0.7))
            q35_w3d[i] = float(np.clip(np.median(s35), 0.005, 0.7))
        q_main = 42.0 if is_se else 48.0
        iqr_c = 0.025 if is_se else 0.03
        fit = _sector_stats_and_fit(ux[cw], uy[cw], init_r=prior_r, q_pct=q_main, iqr_cut=iqr_c)
        if fit is not None and fit[4] >= 0.3 and (fit[3] < 0.035):
            d_c = 2.0 * fit[2]
            if 0.95 * prior_r <= d_c <= 2.8 * prior_r + 0.04:
                c50_w3d[i] = float(np.clip(d_c, 0.005, 0.7))
                res_w3d[i] = float(fit[3])
        r_hi_t = max(0.06, 1.35 * prior_r + 0.025)
        ct = cw & (rp <= r_hi_t)
        if ct.sum() >= 10:
            xt = ux[ct] - cx_l
            yt = uy[ct] - cy_l
            proj = xt[:, None] * COS_T + yt[:, None] * SIN_T
            spans = (np.percentile(proj, 90, axis=0) - np.percentile(proj, 10, axis=0)) / CALIPER_NORM
            d_cal_min[i] = float(np.clip(spans.min(), 0.005, 0.7))
            d_cal_p15[i] = float(np.clip(np.percentile(spans, 15), 0.005, 0.7))
            d_cal_med[i] = float(np.clip(np.median(spans), 0.005, 0.7))
            ecc_w3d[i] = float(np.clip(spans.max() / max(spans.min(), 0.0001), 1.0, 4.0))
            ev = np.linalg.eigvalsh(np.cov(xt, yt))
            d_min_pca[i] = float(np.clip(2.0 * np.sqrt(2.0 * max(float(ev[0]), 1e-08)), 0.005, 0.7))
    c50_w3d = _taper_fill(gz, c50_w3d, c4_c50)
    q35_w3d = _taper_fill(gz, q35_w3d, c50_w3d)
    q20_w3d = _taper_fill(gz, q20_w3d, q35_w3d)
    d_cal_min = _taper_fill(gz, d_cal_min, c50_w3d)
    d_cal_p15 = _taper_fill(gz, d_cal_p15, c50_w3d)
    d_cal_med = _taper_fill(gz, d_cal_med, c50_w3d)
    d_min_pca = _taper_fill(gz, d_min_pca, c50_w3d)
    env_w3d = c50_w3d.copy()
    env_cal_min = d_cal_p15.copy()
    idx15 = int(np.searchsorted(gz, 0.15 * H))
    if idx15 < ng:
        for arr in (env_w3d, env_cal_min):
            sm = np.convolve(np.pad(arr, 1, mode='edge'), [0.25, 0.5, 0.25], mode='valid')
            arr[idx15:] = np.minimum.accumulate(sm[idx15:])
    v5_f = np.column_stack([c50_w3d, q35_w3d, q20_w3d, d_cal_min, d_cal_p15, d_cal_med, ecc_w3d, d_min_pca, wood_frac, fol_clutter, az_cov_w, res_w3d, env_w3d, env_cal_min]).astype(np.float32)
    assert np.all(np.isfinite(v5_f)), f'Non-finite v5_f in {tid}'
    return dict(gz=gz.astype(np.float32), v5_f=v5_f)

def _worker(args):
    split, tid, t_meta, c4_sub = args
    return (tid, extract_tree_v5(split, tid, t_meta, c4_sub))

def extract_split_st5(split: str):
    t0 = time.time()
    trees = SD.load(split)
    c4_npz = dict(np.load(ROOT / 'preds' / f'stem_cyl_v4_{split}.npz'))
    tids = sorted((t for t in trees if SD.source_of(t) in ('FI', 'SE')))
    tasks = []
    for tid in tids:
        c4_sub = {f'{tid}_zg': c4_npz[f'{tid}_zg'], f'{tid}_cx': c4_npz[f'{tid}_cx'], f'{tid}_cy': c4_npz[f'{tid}_cy'], f'{tid}_gz': c4_npz[f'{tid}_gz'], f'{tid}_feats': c4_npz[f'{tid}_feats']}
        tasks.append((split, tid, trees[tid], c4_sub))
    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    out_d = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for tid, r in ex.map(_worker, tasks, chunksize=2):
            for k, v in r.items():
                out_d[f'{tid}_{k}'] = v
    out_p = ROOT / 'preds' / f'stem_cyl_v5_{split}.npz'
    np.savez_compressed(out_p, **out_d)
    print(f'Saved {out_p} ({len(tids)} trees, {out_p.stat().st_size / 1000000.0:.2f} MB) in {time.time() - t0:.1f}s', flush=True)

def diag_train_st5():
    trees = SD.load('train')
    refs, _ = ES.read_refs(ES.V2)
    c2 = dict(np.load(ROOT / 'preds' / 'stem_cyl_v2_train.npz'))
    c4 = dict(np.load(ROOT / 'preds' / 'stem_cyl_v4_train.npz'))
    c5 = dict(np.load(ROOT / 'preds' / 'stem_cyl_v5_train.npz'))
    for src in ('FI', 'SE'):
        print(f'\n=== stem_cyl_v5 vs v2/v4 Diagnostics ({src}) ===', flush=True)
        tids = sorted((t for t in refs if SD.source_of(t) == src and t in trees))
        z_bins = [(0, 5), (5, 10), (10, 15), (15, 20), (20, 26), (0, 35)]
        for lo, hi in z_bins:
            label = f'Z[{lo:2d},{hi:2d})' if hi < 35 else 'ALL      '
            e_dict = {nm: [] for nm in ('c2_env', 'c4_c50', 'c4_env', 'c50_w3d', 'env_w3d', 'cal_min', 'cal_p15', 'env_cal')}
            for t in tids:
                zr, dr = refs[t]
                m = (zr >= lo) & (zr < hi)
                if not m.any():
                    continue
                zm, dm = (zr[m], dr[m])
                gz4 = c4[f'{t}_gz']
                f4 = c4[f'{t}_feats']
                gz5 = c5[f'{t}_gz']
                f5 = c5[f'{t}_v5_f']
                e_dict['c2_env'].append(np.interp(zm, c2[f'{t}_gz'], c2[f'{t}_feats'][:, 9]) - dm)
                e_dict['c4_c50'].append(np.interp(zm, gz4, f4[:, 0]) - dm)
                e_dict['c4_env'].append(np.interp(zm, gz4, f4[:, 9]) - dm)
                e_dict['c50_w3d'].append(np.interp(zm, gz5, f5[:, 0]) - dm)
                e_dict['env_w3d'].append(np.interp(zm, gz5, f5[:, 12]) - dm)
                e_dict['cal_min'].append(np.interp(zm, gz5, f5[:, 3]) - dm)
                e_dict['cal_p15'].append(np.interp(zm, gz5, f5[:, 4]) - dm)
                e_dict['env_cal'].append(np.interp(zm, gz5, f5[:, 13]) - dm)
            if not e_dict['c4_env']:
                continue
            fmt_p = []
            for nm, el in e_dict.items():
                ea = np.concatenate(el)
                fmt_p.append(f'{nm}={np.sqrt(np.mean(ea ** 2)):.4f}({np.mean(ea):+.4f})')
            print(f'  {label}: ' + ' | '.join(fmt_p), flush=True)
        e_up = {nm: [] for nm in ('c2_env', 'c4_env', 'c50_w3d', 'env_w3d', 'cal_min', 'cal_p15', 'env_cal')}
        for t in tids:
            zr, dr = refs[t]
            H = float(trees[t]['H'])
            m = zr / H >= 0.55
            if not m.any():
                continue
            zm, dm = (zr[m], dr[m])
            gz4 = c4[f'{t}_gz']
            f4 = c4[f'{t}_feats']
            gz5 = c5[f'{t}_gz']
            f5 = c5[f'{t}_v5_f']
            e_up['c2_env'].append(np.interp(zm, c2[f'{t}_gz'], c2[f'{t}_feats'][:, 9]) - dm)
            e_up['c4_env'].append(np.interp(zm, gz4, f4[:, 9]) - dm)
            e_up['c50_w3d'].append(np.interp(zm, gz5, f5[:, 0]) - dm)
            e_up['env_w3d'].append(np.interp(zm, gz5, f5[:, 12]) - dm)
            e_up['cal_min'].append(np.interp(zm, gz5, f5[:, 3]) - dm)
            e_up['cal_p15'].append(np.interp(zm, gz5, f5[:, 4]) - dm)
            e_up['env_cal'].append(np.interp(zm, gz5, f5[:, 13]) - dm)
        print('  z/H>=0.55: ' + ' | '.join((f'{nm}={np.sqrt(np.mean(np.concatenate(el) ** 2)):.4f}({np.mean(np.concatenate(el)):+.4f})' for nm, el in e_up.items())), flush=True)

def main_st5():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if mode in ('train', 'all'):
        extract_split_st5('train')
        diag_train_st5()
    if mode in ('test', 'all'):
        extract_split_st5('test')

ST2 = SimpleNamespace(_fit_circle_reg_irls=_fit_circle_reg_irls, _fit_huber_spline=_fit_huber_spline, _sector_stats_and_fit=_sector_stats_and_fit, _taper_fill=_taper_fill, _worker_extract=_worker_extract, diag_train=diag_train_st2, extract_split=extract_split_st2, extract_tree=extract_tree, filter_vertical_bark=filter_vertical_bark, main=main_st2, run_test4=run_test4, track_smooth_centerline=track_smooth_centerline, voxel_downsample_centroids=voxel_downsample_centroids)
ST3 = SimpleNamespace(_vox_cpa_profiles_fise=_vox_cpa_profiles_fise, diag_train=diag_train_st3, extract_split=extract_split_st3, extract_tree_v3=extract_tree_v3, main=main_st3, voxel_bark_intensity=voxel_bark_intensity)
ST4 = SimpleNamespace(_worker_v4=_worker_v4, diag_train=diag_train_st4, extract_split=extract_split_st4, extract_tree_v4=extract_tree_v4, filter_vertical_bark_v4=filter_vertical_bark_v4, main=main_st4, track_hybrid_centerline=track_hybrid_centerline)
ST5 = SimpleNamespace(CALIPER_NORM=CALIPER_NORM, COS_T=COS_T, KNN=KNN, SIN_T=SIN_T, THETAS=THETAS, VOX=VOX, _worker=_worker, diag_train=diag_train_st5, extract_split=extract_split_st5, extract_tree_v5=extract_tree_v5, main=main_st5)

if __name__ == "__main__":
    if "--stage" not in sys.argv and ("-h" in sys.argv or "--help" in sys.argv):
        print("usage:", Path(sys.argv[0]).name, "--stage {v2,v3,v4,v5} [stage args...]")
        raise SystemExit(0)
    _ap = argparse.ArgumentParser(add_help=False)
    _ap.add_argument("--stage", choices=["v2", "v3", "v4", "v5"], required=True)
    _a, _rest = _ap.parse_known_args()
    sys.argv = [sys.argv[0], *_rest]
    if _a.stage == "v2":
        main_st2()
    elif _a.stage == "v3":
        main_st3()
    elif _a.stage == "v4":
        main_st4()
    elif _a.stage == "v5":
        main_st5()
