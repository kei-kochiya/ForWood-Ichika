import os

os.environ["PYTHONWARNINGS"] = "ignore"

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import laspy
import numpy as np
import pandas as pd
from scipy.signal import medfilt
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_stem as ES
import stem_diam as SD
import stem_tracker_v2 as ST2
import stem_tracker_v3 as ST3
import stem_v3 as S3

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"


def track_hybrid_centerline(d2, H: float):
    """Build outlier-cleaned smooth centerline on 0.25m zg from cache2 (median err FI~4.5mm, SE~1.7mm)."""
    sz = d2["sz"].astype(np.float64)
    sx = d2["sx"].astype(np.float64)
    sy = d2["sy"].astype(np.float64)
    srel = d2["srel"].astype(np.float64)

    k = min(11, len(sz) if len(sz) % 2 == 1 else len(sz) - 1)
    if k >= 3:
        mx = medfilt(sx, k)
        my = medfilt(sy, k)
        res = np.hypot(sx - mx, sy - my)
        ok = (res < 0.045) & (srel > 0.10)
        if ok.sum() < 5:
            ok = res < 0.08
        if ok.sum() >= 3:
            sx = np.interp(sz, sz[ok], sx[ok])
            sy = np.interp(sz, sz[ok], sy[ok])

    ker = np.exp(-0.5 * (np.arange(-6, 7) / 3.0) ** 2)
    ker /= ker.sum()
    pad = min(6, max(len(sz) - 1, 0))
    if pad > 0:
        sx_s = np.convolve(np.pad(sx, 6, mode="edge"), ker, mode="valid")
        sy_s = np.convolve(np.pad(sy, 6, mode="edge"), ker, mode="valid")
    else:
        sx_s, sy_s = sx, sy

    zg = np.arange(0.25, H + 0.55, 0.25)
    return (
        zg,
        np.interp(zg, sz, sx_s),
        np.interp(zg, sz, sy_s),
    )


def filter_vertical_bark_v4(P_near, I_raw, I_norm, zg, cx_s, cy_s, is_se: bool):
    """Species/density-matched voxelization + 3D normal bark filter keeping intensity aligned."""
    if len(P_near) < 30:
        return P_near, I_raw, I_norm, np.ones(len(P_near), dtype=bool)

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
        return Pv, Irv, Inv, np.ones(len(Pv), dtype=bool)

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
    nz_cut = 0.34 if is_se else 0.38
    ra_cut = 0.65 if is_se else 0.60
    is_bark = (nz < nz_cut) & (rad_align > ra_cut)
    return Pv, Irv, Inv, is_bark


def extract_tree_v4(split: str, tid: str, t_meta, d2):
    src = SD.source_of(tid)
    las = laspy.read(str(DATA / split / "laz" / f"{tid}.laz"))
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)
    inten = np.asarray(las.intensity, dtype=np.float64)
    H = float(t_meta["H"])

    p10, p50, p90 = np.percentile(inten, [10, 50, 90])
    i_norm = np.clip((inten - p50) / max(p90 - p10, 1.0), -4.0, 4.0)

    # 1. Hybrid outlier-cleaned smooth centerline (no spline drift!)
    zg, cx_s, cy_s = track_hybrid_centerline(d2, H)
    dxdz = np.clip(np.gradient(cx_s, zg), -0.22, 0.22)
    dydz = np.clip(np.gradient(cy_s, zg), -0.22, 0.22)

    cx_pts = np.interp(z, zg, cx_s)
    cy_pts = np.interp(z, zg, cy_s)
    dx_pts = x - cx_pts
    dy_pts = y - cy_pts
    rad_pts = np.hypot(dx_pts, dy_pts)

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

    # 3. Species-tailored 3D normal bark filter + intensity
    is_se = src == "SE"
    m_near = rad_pts < 0.45
    P_near = np.column_stack([x[m_near], y[m_near], z[m_near]])
    Pv, Irv, Inv, is_bark = filter_vertical_bark_v4(
        P_near, inten[m_near], i_norm[m_near], zg, cx_s, cy_s, is_se=is_se
    )
    ov = np.argsort(Pv[:, 2])
    Pv, Irv, Inv, is_bark = Pv[ov], Irv[ov], Inv[ov], is_bark[ov]
    zv = Pv[:, 2]

    gz = np.arange(0.3, H + 0.51, 0.20)
    ng = len(gz)
    vox25, cpa25 = ST3._vox_cpa_profiles_fise(dx_pts, dy_pts, z, gz, 0.25, 0.25 * H)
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

    half_z = 0.10 if is_se else 0.12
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
        return dp @ e1, dp @ e2

    # Pass 1: lower stem [0.08H, 0.50H] -> anchored taper prior a_low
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
            fit = ST2._sector_stats_and_fit(u_x[keep], u_y[keep], q_pct=42.0)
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

    rec_lim = 0.020 if is_se else 0.030
    q_main = 42.0 if is_se else 48.0
    q_low = 32.0 if is_se else 35.0
    iqr_c = 0.023 if is_se else 0.028
    d_cap = 2.6 * float(r_prior_all[0]) + 0.04

    for i, zi in enumerate(gz):
        a, b = lo_v[i], hi_v[i]
        if b - a < 10:
            a, b = lo_vw[i], hi_vw[i]
        if b - a < 8:
            continue

        ux, uy = slice_perp_xy(Pv[a:b], zi)
        bk = is_bark[a:b]
        prior_r = float(r_prior_all[i])

        pre_keep = np.hypot(ux, uy) < max(prior_r + 0.12, 0.22)
        cx_l, cy_l = 0.0, 0.0
        if (bk & pre_keep).sum() >= 10:
            pre_fit = ST2._sector_stats_and_fit(ux[bk & pre_keep], uy[bk & pre_keep], init_r=prior_r, q_pct=42.0)
            if pre_fit is not None and pre_fit[4] >= 0.45 and pre_fit[3] < 0.025:
                cx_l = float(np.clip(pre_fit[0], -rec_lim, rec_lim))
                cy_l = float(np.clip(pre_fit[1], -rec_lim, rec_lim))

        rp = np.hypot(ux - cx_l, uy - cy_l)
        r_lo = max(0.010, (0.70 if is_se else 0.65) * prior_r - 0.015)
        r_hi_base = max(0.055, (1.24 if is_se else 1.32) * prior_r + (0.018 if is_se else 0.025))
        r_hi = min(r_hi_base, 0.55 * d_cap + 0.015) if (is_se and zi > 0.20 * H) else r_hi_base
        corr = (rp >= r_lo) & (rp <= r_hi)
        if corr.sum() < 8:
            continue

        bark_frac[i] = float((bk & corr).sum()) / max(int(corr.sum()), 1)
        m_fit = (bk & corr) if (bk & corr).sum() >= 10 else corr
        if m_fit.sum() < 8:
            continue

        ux_u, uy_u = ux[m_fit], uy[m_fit]
        fit50 = ST2._sector_stats_and_fit(ux_u, uy_u, init_r=prior_r, q_pct=q_main, iqr_cut=iqr_c)
        fit35 = ST2._sector_stats_and_fit(ux_u, uy_u, init_r=prior_r, q_pct=q_low, iqr_cut=iqr_c)
        if fit50 is not None:
            cx_o, cy_o, R50, res, az, _, ds50 = fit50
            d50 = 2.0 * R50
            d_hi = min(2.35 * prior_r + 0.020, d_cap + 0.012) if (is_se and zi > 0.20 * H) else (2.55 * prior_r + 0.025)
            if az >= 0.45 and res < 0.023 and (1.10 * prior_r) <= d50 <= d_hi:
                d_cyl_p50[i] = float(np.clip(d50, 0.01, 0.70))
                d_sec_p50[i] = float(np.clip(ds50, 0.01, 0.70))
                d_bark_med[i] = 2.0 * float(np.median(np.hypot(ux_u - cx_o, uy_u - cy_o)))
                az_cov_b[i] = az
                cyl_resid[i] = res
                cyl_shift[i] = float(np.hypot(cx_o, cy_o))
                d_cyl_p35[i] = float(np.clip(2.0 * fit35[2], 0.01, 0.70)) if fit35 is not None else d_cyl_p50[i]
                if is_se and zi >= 0.18 * H:
                    d_cap = min(d_cap, 0.5 * d_cap + 0.5 * d_cyl_p50[i] + 0.005)

    # Despike isolated whorl-branch blowups on SE vs local 5-slice median before fitting taper
    ok_d = np.isfinite(d_cyl_p50)
    if is_se and ok_d.sum() >= 5:
        v_idx = np.flatnonzero(ok_d)
        vv = d_cyl_p50[v_idx]
        mv = medfilt(vv, min(5, len(vv) if len(vv) % 2 == 1 else len(vv) - 1))
        bad = vv > np.maximum(1.10 * mv, mv + 0.010)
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
        sw, su, sy = float(np.sum(wt)), float(np.sum(wt * u_t)), float(np.sum(wt * y_t))
        suu = float(np.sum(wt * u_t * u_t)) + lam_b
        suy = float(np.sum(wt * u_t * y_t)) + lam_b * 0.72
        det = sw * suu - su * su
        if abs(det) > 1e-8:
            b_lo, b_hi = (0.54, 1.00) if is_se else (0.48, 1.02)
            b_cyl = float(np.clip((sw * suy - su * sy) / det, b_lo, b_hi))
            a_cyl = float(np.clip(np.exp((sy - b_cyl * su) / sw), 0.02, 0.70))
        else:
            b_cyl, a_cyl = 0.72, 2.0 * a_low
    else:
        b_cyl, a_cyl = 0.72, 2.0 * a_low

    tap_ref = np.maximum(0.010, a_cyl * (rem_g ** b_cyl))
    d_cyl_p50 = ST2._taper_fill(gz, d_cyl_p50, tap_ref)
    d_cyl_p35 = ST2._taper_fill(gz, d_cyl_p35, tap_ref)
    d_bark_med = ST2._taper_fill(gz, d_bark_med, tap_ref)
    d_sec_p50 = ST2._taper_fill(gz, d_sec_p50, tap_ref)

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

    # 4. Extended f3 features (same schema as stem_cyl_v3 on accurate centerline)
    c50_v = np.interp(zv, gz, d_cyl_p50)
    rv_p = np.hypot(Pv[:, 0] - np.interp(zv, zg, cx_s), Pv[:, 1] - np.interp(zv, zg, cy_s))
    ml = is_bark & (zv >= 0.8) & (zv <= min(4.0, 0.35 * H)) & (np.abs(rv_p - 0.5 * c50_v) < 0.03)
    il_p25 = float(np.percentile(Irv[ml], 25)) if ml.sum() >= 15 else float(np.percentile(Irv, 50))
    il_p50 = float(np.percentile(Irv[ml], 50)) if ml.sum() >= 15 else float(np.percentile(Irv, 50))

    m_out = (rad_pts >= 0.18) & (rad_pts < 1.00)
    zo, io = z[m_out], i_norm[m_out]
    oo = np.argsort(zo)
    zo, io = zo[oo], io[oo]

    m_sc = rad_pts < 0.35
    zs_raw, dxs_raw, dys_raw, r_raw = z[m_sc], dx_pts[m_sc], dy_pts[m_sc], rad_pts[m_sc]
    oraw = np.argsort(zs_raw)
    zs_raw, dxs_raw, dys_raw, r_raw = zs_raw[oraw], dxs_raw[oraw], dys_raw[oraw], r_raw[oraw]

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
    lo_vw3 = np.searchsorted(zv, gz - 0.20)
    hi_vw3 = np.searchsorted(zv, gz + 0.20)
    lo_o = np.searchsorted(zo, gz - 0.25)
    hi_o = np.searchsorted(zo, gz + 0.25)

    for i, zi in enumerate(gz):
        prior_r = 0.5 * d_cyl_p50[i]

        as_, bs_ = lo_s[i], hi_s[i]
        if bs_ - as_ >= 16:
            rm, dxm, dym = r_raw[as_:bs_], dxs_raw[as_:bs_], dys_raw[as_:bs_]
            ang = ((np.arctan2(dym, dxm) + np.pi) / (2.0 * np.pi) * 16).astype(np.int32) % 16
            s10, s25, cln = [], [], []
            for s in range(16):
                ms = ang == s
                if ms.sum() >= 3:
                    p10_s, p25_s, p75_s = np.percentile(rm[ms], [10, 25, 75])
                    s10.append(2.0 * p10_s)
                    s25.append(2.0 * p25_s)
                    if (p75_s - p10_s) < 0.05:
                        cln.append(2.0 * p25_s)
            if s10:
                q10_sc[i] = float(np.median(s10))
                q25_sc[i] = float(np.median(s25))
                cmed_sc[i] = float(np.median(cln)) if len(cln) >= 3 else q25_sc[i]
                cfrac_sc[i] = float(len(cln)) / 16.0

        ao, bo = lo_o[i], hi_o[i]
        i_out_m = float(np.median(io[ao:bo])) if bo - ao >= 8 else 0.0

        a, b = lo_v3[i], hi_v3[i]
        if b - a < 10:
            a, b = lo_vw3[i], hi_vw3[i]
        if b - a < 8:
            i_out_diff[i] = -i_out_m
            continue

        ux, uy = slice_perp_xy(Pv[a:b], zi)
        bk = is_bark[a:b]
        ir = Irv[a:b]
        inm = Inv[a:b]

        pre_keep = np.hypot(ux, uy) < max(prior_r + 0.14, 0.24)
        cx_l, cy_l = 0.0, 0.0
        if (bk & pre_keep).sum() >= 10:
            pf = ST2._sector_stats_and_fit(ux[bk & pre_keep], uy[bk & pre_keep], init_r=prior_r, q_pct=45.0)
            if pf is not None and pf[4] >= 0.35 and pf[3] < 0.030:
                cx_l = float(np.clip(pf[0], -rec_lim, rec_lim))
                cy_l = float(np.clip(pf[1], -rec_lim, rec_lim))

        rp = np.hypot(ux - cx_l, uy - cy_l)
        r_lo_t = max(0.010, 0.65 * prior_r - 0.02)
        r_hi_t = max(0.060, 1.32 * prior_r + 0.03)
        corr_t = bk & (rp >= r_lo_t) & (rp <= r_hi_t)
        if corr_t.sum() >= 8:
            i_bark_norm[i] = float(np.median(inm[corr_t]))
            i_out_diff[i] = i_bark_norm[i] - i_out_m
            if src == "SE":
                wm = corr_t & (ir >= 0.70 * il_p25)
                wood_frac[i] = float(wm.sum()) / max(int(corr_t.sum()), 1)
                use_w = wm if wm.sum() >= 8 else corr_t
            else:
                wm = corr_t & (ir >= 0.45 * il_p25)
                wood_frac[i] = float(wm.sum()) / max(int(corr_t.sum()), 1)
                use_w = wm if wm.sum() >= 10 else corr_t

            f50w = ST2._sector_stats_and_fit(ux[use_w], uy[use_w], init_r=prior_r, q_pct=q_main, iqr_cut=0.028)
            f35w = ST2._sector_stats_and_fit(ux[use_w], uy[use_w], init_r=prior_r, q_pct=q_low, iqr_cut=0.028)
            if f50w is not None and f50w[4] >= 0.35 and f50w[3] < 0.028:
                d50w = 2.0 * f50w[2]
                if (1.05 * prior_r) <= d50w <= (2.65 * prior_r + 0.03):
                    c50_wood[i] = float(np.clip(d50w, 0.01, 0.70))
                    c35_wood[i] = float(np.clip(2.0 * f35w[2], 0.01, 0.70)) if f35w is not None else c50_wood[i]

        r_lo_r = max(0.010, 0.55 * prior_r - 0.02)
        r_hi_r = max(0.070, 1.55 * prior_r + 0.04)
        corr_r = bk & (rp >= r_lo_r) & (rp <= r_hi_r)
        if corr_r.sum() >= 8:
            f50r = ST2._sector_stats_and_fit(ux[corr_r], uy[corr_r], init_r=prior_r, q_pct=q_main, iqr_cut=0.030)
            f35r = ST2._sector_stats_and_fit(ux[corr_r], uy[corr_r], init_r=prior_r, q_pct=q_low, iqr_cut=0.030)
            if f50r is not None and f50r[4] >= 0.28 and f50r[3] < 0.032:
                d50r = 2.0 * f50r[2]
                if (1.00 * prior_r) <= d50r <= (3.00 * prior_r + 0.04):
                    c50_rel[i] = float(np.clip(d50r, 0.01, 0.70))
                    c35_rel[i] = float(np.clip(2.0 * f35r[2], 0.01, 0.70)) if f35r is not None else c50_rel[i]
                    az_rel[i] = f50r[4]

    q10_sc = ST2._taper_fill(gz, q10_sc, d_cyl_p35)
    q25_sc = ST2._taper_fill(gz, q25_sc, d_cyl_p50)
    cmed_sc = ST2._taper_fill(gz, cmed_sc, d_cyl_p50)
    c50_wood = ST2._taper_fill(gz, c50_wood, d_cyl_p50)
    c35_wood = ST2._taper_fill(gz, c35_wood, d_cyl_p35)
    c50_rel = ST2._taper_fill(gz, c50_rel, tap_ref)
    c35_rel = ST2._taper_fill(gz, c35_rel, tap_ref)

    env_wood = c50_wood.copy()
    env_rel = c50_rel.copy()
    env_sc = cmed_sc.copy()
    if idx15 < ng:
        for arr in (env_wood, env_rel, env_sc):
            sm = np.convolve(np.pad(arr, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
            arr[idx15:] = np.minimum.accumulate(sm[idx15:])

    f3 = np.column_stack([
        q10_sc, q25_sc, cmed_sc, cfrac_sc,
        c50_wood, c35_wood, wood_frac, env_wood,
        c50_rel, c35_rel, az_rel, env_rel, env_sc,
        i_bark_norm, i_out_diff,
        sqrt_vox25, sqrt_cpa25,
    ]).astype(np.float32)

    g3 = np.array([float(sqrt_vox25[0]), float(sqrt_cpa25[0]), il_p25, il_p50], dtype=np.float32)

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
        f3=f3,
        g3=g3,
    )


def _worker_v4(args):
    mode, tid, t_meta, d2 = args
    return tid, extract_tree_v4(mode, tid, t_meta, d2)


def extract_split(mode: str):
    out_p = ROOT / "preds" / f"stem_cyl_v4_{mode}.npz"
    t0 = time.time()
    trees = SD.load(mode)
    c2_d = S3.load_c2(mode)
    tids = sorted(t for t in trees if SD.source_of(t) in ("FI", "SE"))
    tasks = [(mode, tid, trees[tid], c2_d[tid]) for tid in tids]
    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    res_all = {}
    max_tilts = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for tid, r in ex.map(_worker_v4, tasks, chunksize=2):
            dxdz = np.gradient(r["cx"], r["zg"])
            dydz = np.gradient(r["cy"], r["zg"])
            max_tilts.append(float(np.degrees(np.arctan(np.hypot(dxdz, dydz))).max()))
            for k, v in r.items():
                res_all[f"{tid}_{k}"] = v
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, **res_all)
    print(
        f"Saved {out_p} ({len(tids)} trees, {n_workers} workers, "
        f"med/max tilt={np.median(max_tilts):.1f}/{np.max(max_tilts):.1f} deg) "
        f"in {time.time()-t0:.1f}s",
        flush=True,
    )


def diag_train():
    trees = SD.load("train")
    refs, df = ES.read_refs(ES.V2)
    df = df.copy()
    df["TreeID"] = df["TreeID"].astype(str)
    d = np.load(ROOT / "preds" / "stem_cyl_v4_train.npz")

    # 1. Centerline XY accuracy check
    xy_meds = {}
    for src in ("FI", "SE"):
        sub = df[df["source"] == src]
        errs = []
        for tid, g in sub.groupby("TreeID"):
            if f"{tid}_zg" not in d:
                continue
            cx = np.interp(g["Z"].values, d[f"{tid}_zg"], d[f"{tid}_cx"])
            cy = np.interp(g["Z"].values, d[f"{tid}_zg"], d[f"{tid}_cy"])
            errs.append(np.hypot(cx - g["X"].values, cy - g["Y"].values))
        ea = np.concatenate(errs)
        xy_meds[src] = float(np.median(ea))
        print(
            f"{src} XY err: med={xy_meds[src]:.4f}m p90={np.percentile(ea, 90):.4f}m "
            f"p99={np.percentile(ea, 99):.4f}m max={ea.max():.4f}m >0.1m={np.mean(ea > 0.1)*100:.2f}%",
            flush=True,
        )

    # 2. Diameter RMSE check
    c50_all = {}
    for src in ("FI", "SE"):
        for nm, lo_r, hi_r in (("low<0.45H", 0.0, 0.45), ("mid", 0.45, 0.55), ("high>=0.55H", 0.55, 1.5), ("ALL", 0.0, 1.5)):
            e_sr, e_c50, e_c35, e_bm, e_env, e_wood, e_sc = [], [], [], [], [], [], []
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
                f3 = d[f"{tid}_f3"]
                e_sr.append(2.0 * np.interp(zm, trees[tid]["sz"], trees[tid]["sr"]) - dm)
                e_c50.append(np.interp(zm, gz, gf[:, 0]) - dm)
                e_c35.append(np.interp(zm, gz, gf[:, 3]) - dm)
                e_bm.append(np.interp(zm, gz, gf[:, 1]) - dm)
                e_env.append(np.interp(zm, gz, gf[:, 9]) - dm)
                e_wood.append(np.interp(zm, gz, f3[:, 4]) - dm)
                e_sc.append(np.interp(zm, gz, f3[:, 2]) - dm)

            def _st(el):
                ea = np.concatenate(el)
                return f"{np.sqrt(np.mean(ea**2)):.4f}({np.mean(ea):+.4f})"

            if nm == "ALL":
                c50_all[src] = float(np.sqrt(np.mean(np.concatenate(e_c50) ** 2)))
            print(
                f"{src} {nm:11s}: sr={_st(e_sr)} | c50={_st(e_c50)} | c35={_st(e_c35)} | "
                f"env={_st(e_env)} | wood={_st(e_wood)} | sc={_st(e_sc)}",
                flush=True,
            )

    assert xy_meds["FI"] <= 0.0055, f"FI XY med too high: {xy_meds['FI']:.4f}"
    assert xy_meds["SE"] <= 0.0025, f"SE XY med too high: {xy_meds['SE']:.4f}"
    assert c50_all["FI"] < 0.0128, f"FI c50 too high: {c50_all['FI']:.4f}"
    assert c50_all["SE"] < 0.0080, f"SE c50 too high: {c50_all['SE']:.4f}"
    print(
        f"PASS v4 gates: FI XY med={xy_meds['FI']:.4f}, SE XY med={xy_meds['SE']:.4f}, "
        f"FI c50={c50_all['FI']:.4f}, SE c50={c50_all['SE']:.4f}",
        flush=True,
    )


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("train", "all"):
        extract_split("train")
        diag_train()
    if mode in ("test", "all"):
        extract_split("test")


if __name__ == "__main__":
    main()
