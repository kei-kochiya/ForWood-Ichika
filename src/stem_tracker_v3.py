"""Phase 1.1b: Intensity-Gated Bark Filtering, Smooth-Centerline Sector Quantiles,
Relaxed Upper-Crown Is-Bark Fits, and 3D Occupied Voxel/CPA Pipe-Model for FI & SE
(preds/stem_cyl_v3_{train,test}.npz).

Reuses verified C^2 smooth centerlines from preds/stem_cyl_v2_{train,test}.npz.
Usage: python src/stem_tracker_v3.py [train|test|all]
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
import stem_tracker_v2 as ST2


def _vox_cpa_profiles_fise(dx, dy, z, gz, res: float, min_z: float):
    m = (z >= min_z) & (np.hypot(dx, dy) < 3.5)
    if not m.any():
        ng = len(gz)
        return np.zeros(ng, np.float64), np.zeros(ng, np.float64)
    vx = np.clip(np.floor(dx[m] / res).astype(np.int64) + 512, 0, 1023)
    vy = np.clip(np.floor(dy[m] / res).astype(np.int64) + 512, 0, 1023)
    vz = np.clip(np.floor(z[m] / res).astype(np.int64) + 16, 0, 4095)
    keys3d = (vz << 20) | (vx << 10) | vy
    uv = np.unique(keys3d)
    uz = ((uv >> 20) - 16 + 0.5) * res
    uxy = uv & ((1 << 20) - 1)
    ord_xy = np.argsort(uxy)
    s_xy = uxy[ord_xy]
    s_z = uz[ord_xy]
    _, first_i = np.unique(s_xy, return_index=True)
    max_z_xy = np.maximum.reduceat(s_z, first_i)
    uz_s = np.sort(uz)
    mz_s = np.sort(max_z_xy)
    vox_ab = (len(uz_s) - np.searchsorted(uz_s, gz, side="left")) * (res ** 3)
    cpa_ab = (len(mz_s) - np.searchsorted(mz_s, gz, side="left")) * (res ** 2)
    return vox_ab, cpa_ab


def voxel_bark_intensity(P_near, I_raw, I_norm, zg, cx_s, cy_s, vox=0.015, k_nn=12):
    if len(P_near) < 30:
        return P_near, I_raw, I_norm, np.ones(len(P_near), dtype=bool)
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
    is_bark = (nz < 0.38) & (rad_align > 0.60)
    return Pv, Irv, Inv, is_bark


def extract_tree_v3(args):
    split, tid, H, zg, cx_s, cy_s, gz2, gf2, ab2 = args
    src = SD.source_of(tid)
    las = laspy.read(str(DATA / split / "laz" / f"{tid}.laz"))
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)
    inten = np.asarray(las.intensity, dtype=np.float64)

    # Winsorized per-tree intensity normalization (handles FI 65522 outlier & site gain)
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

    # 1. Density-invariant 0.25m CPA & 3D occupied voxel Pipe-Model profiles
    vox25, cpa25 = _vox_cpa_profiles_fise(dx_pts, dy_pts, z, gz, 0.25, 0.25 * H)
    sqrt_vox25 = np.sqrt(vox25)
    sqrt_cpa25 = np.sqrt(cpa25)

    # 2. Voxelized bark normals + intensity
    m_near = rad_pts < 0.45
    P_near = np.column_stack([x[m_near], y[m_near], z[m_near]])
    Pv, Irv, Inv, is_bark = voxel_bark_intensity(
        P_near, inten[m_near], i_norm[m_near], zg, cx_s, cy_s, vox=0.015, k_nn=12
    )
    ov = np.argsort(Pv[:, 2])
    Pv, Irv, Inv, is_bark = Pv[ov], Irv[ov], Inv[ov], is_bark[ov]
    zv = Pv[:, 2]

    # Lower-trunk verified bark intensity
    c50_v = np.interp(zv, gz, gf2[:, 0].astype(np.float64))
    rv_p = np.hypot(Pv[:, 0] - np.interp(zv, zg, cx_s), Pv[:, 1] - np.interp(zv, zg, cy_s))
    ml = is_bark & (zv >= 0.8) & (zv <= min(4.0, 0.35 * H)) & (np.abs(rv_p - 0.5 * c50_v) < 0.03)
    il_p25 = float(np.percentile(Irv[ml], 25)) if ml.sum() >= 15 else float(np.percentile(Irv, 50))
    il_p50 = float(np.percentile(Irv[ml], 50)) if ml.sum() >= 15 else float(np.percentile(Irv, 50))

    # Outer-ring intensity contrast on raw points (0.20..1.00 m around stem)
    m_out = (rad_pts >= 0.18) & (rad_pts < 1.00)
    zo = z[m_out]
    io = i_norm[m_out]
    oo = np.argsort(zo)
    zo, io = zo[oo], io[oo]

    # Pre-sort near raw points for smooth-centerline 16-sector quantiles
    m_sc = rad_pts < 0.35
    zs_raw = z[m_sc]
    dxs_raw, dys_raw, r_raw = dx_pts[m_sc], dy_pts[m_sc], rad_pts[m_sc]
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
    lo_v = np.searchsorted(zv, gz - 0.14)
    hi_v = np.searchsorted(zv, gz + 0.14)
    lo_vw = np.searchsorted(zv, gz - 0.20)
    hi_vw = np.searchsorted(zv, gz + 0.20)
    lo_o = np.searchsorted(zo, gz - 0.25)
    hi_o = np.searchsorted(zo, gz + 0.25)

    c50_v2 = gf2[:, 0].astype(np.float64)
    c35_v2 = gf2[:, 3].astype(np.float64)
    rem_g = np.clip((H - gz) / max(0.75 * H, 0.5), 0.02, 1.8)
    tap_ref = np.maximum(0.010, float(ab2[0]) * (rem_g ** float(ab2[1])))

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

    for i, zi in enumerate(gz):
        prior_r = 0.5 * c50_v2[i]

        # A. Smooth-centerline 16-sector quantiles (zero centerline jumps!)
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

        # Outer-ring intensity reference
        ao, bo = lo_o[i], hi_o[i]
        i_out_m = float(np.median(io[ao:bo])) if bo - ao >= 8 else 0.0

        # B. Is-Bark + Intensity-Gated & Relaxed Perpendicular Circle Fits
        a, b = lo_v[i], hi_v[i]
        if b - a < 10:
            a, b = lo_vw[i], hi_vw[i]
        if b - a < 8:
            i_out_diff[i] = -i_out_m
            continue

        ux, uy = slice_perp_xy(Pv[a:b], zi)
        bk = is_bark[a:b]
        ir = Irv[a:b]
        inm = Inv[a:b]

        # Local re-center on is_bark
        pre_keep = np.hypot(ux, uy) < max(prior_r + 0.14, 0.24)
        cx_l, cy_l = 0.0, 0.0
        if (bk & pre_keep).sum() >= 10:
            pf = ST2._sector_stats_and_fit(ux[bk & pre_keep], uy[bk & pre_keep], init_r=prior_r, q_pct=45.0)
            if pf is not None and pf[4] >= 0.35 and pf[3] < 0.030:
                cx_l = float(np.clip(pf[0], -0.06, 0.06))
                cy_l = float(np.clip(pf[1], -0.06, 0.06))

        rp = np.hypot(ux - cx_l, uy - cy_l)
        # Corridor 1: Intensity-gated is_bark (tight corridor)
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
                # For FI: bark has slightly different I from upper foliage; keep top 75% by intensity closeness to il_p50 or >= 0.55*il_p25
                wm = corr_t & (ir >= 0.45 * il_p25)
                wood_frac[i] = float(wm.sum()) / max(int(corr_t.sum()), 1)
                use_w = wm if wm.sum() >= 10 else corr_t

            f50w = ST2._sector_stats_and_fit(ux[use_w], uy[use_w], init_r=prior_r, q_pct=50.0, iqr_cut=0.030)
            f35w = ST2._sector_stats_and_fit(ux[use_w], uy[use_w], init_r=prior_r, q_pct=35.0, iqr_cut=0.030)
            if f50w is not None and f50w[4] >= 0.35 and f50w[3] < 0.028:
                d50w = 2.0 * f50w[2]
                if (1.05 * prior_r) <= d50w <= (2.65 * prior_r + 0.03):
                    c50_wood[i] = float(np.clip(d50w, 0.01, 0.70))
                    c35_wood[i] = float(np.clip(2.0 * f35w[2], 0.01, 0.70)) if f35w is not None else c50_wood[i]

        # Corridor 2: Relaxed is_bark (catches true upper-crown bark rings like 729 at 0.66-0.75H)
        r_lo_r = max(0.010, 0.55 * prior_r - 0.02)
        r_hi_r = max(0.070, 1.55 * prior_r + 0.04)
        corr_r = bk & (rp >= r_lo_r) & (rp <= r_hi_r)
        if corr_r.sum() >= 8:
            f50r = ST2._sector_stats_and_fit(ux[corr_r], uy[corr_r], init_r=prior_r, q_pct=50.0, iqr_cut=0.032)
            f35r = ST2._sector_stats_and_fit(ux[corr_r], uy[corr_r], init_r=prior_r, q_pct=35.0, iqr_cut=0.032)
            if f50r is not None and f50r[4] >= 0.28 and f50r[3] < 0.032:
                d50r = 2.0 * f50r[2]
                if (1.00 * prior_r) <= d50r <= (3.00 * prior_r + 0.04):
                    c50_rel[i] = float(np.clip(d50r, 0.01, 0.70))
                    c35_rel[i] = float(np.clip(2.0 * f35r[2], 0.01, 0.70)) if f35r is not None else c50_rel[i]
                    az_rel[i] = f50r[4]

    q10_sc = ST2._taper_fill(gz, q10_sc, c35_v2)
    q25_sc = ST2._taper_fill(gz, q25_sc, c50_v2)
    cmed_sc = ST2._taper_fill(gz, cmed_sc, c50_v2)
    c50_wood = ST2._taper_fill(gz, c50_wood, c50_v2)
    c35_wood = ST2._taper_fill(gz, c35_wood, c35_v2)
    c50_rel = ST2._taper_fill(gz, c50_rel, tap_ref)
    c35_rel = ST2._taper_fill(gz, c35_rel, tap_ref)

    idx15 = int(np.searchsorted(gz, 0.15 * H))
    env_wood = c50_wood.copy()
    env_rel = c50_rel.copy()
    env_sc = cmed_sc.copy()
    if idx15 < ng:
        for arr in (env_wood, env_rel, env_sc):
            sm = np.convolve(np.pad(arr, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
            arr[idx15:] = np.minimum.accumulate(sm[idx15:])

    feats3 = np.column_stack([
        q10_sc, q25_sc, cmed_sc, cfrac_sc,
        c50_wood, c35_wood, wood_frac, env_wood,
        c50_rel, c35_rel, az_rel, env_rel, env_sc,
        i_bark_norm, i_out_diff,
        sqrt_vox25, sqrt_cpa25,
    ]).astype(np.float32)

    return tid, feats3, np.array([float(sqrt_vox25[0]), float(sqrt_cpa25[0]), il_p25, il_p50], dtype=np.float32)


def extract_split(mode: str):
    out_p = ROOT / "preds" / f"stem_cyl_v3_{mode}.npz"
    t0 = time.time()
    trees = SD.load(mode)
    cyl2 = np.load(ROOT / "preds" / f"stem_cyl_v2_{mode}.npz")
    tids = sorted(t for t in trees if SD.source_of(t) in ("FI", "SE"))
    tasks = [
        (
            mode, tid, float(trees[tid]["H"]),
            cyl2[f"{tid}_zg"], cyl2[f"{tid}_cx"], cyl2[f"{tid}_cy"],
            cyl2[f"{tid}_gz"], cyl2[f"{tid}_feats"], cyl2[f"{tid}_taper_ab"],
        )
        for tid in tids
    ]
    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    res = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for tid, f3, g3 in ex.map(extract_tree_v3, tasks, chunksize=2):
            res[f"{tid}_f3"] = f3
            res[f"{tid}_g3"] = g3
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, **res)
    print(f"Saved {out_p} ({len(tids)} trees, f3_cols={f3.shape[1]}) in {time.time()-t0:.1f}s", flush=True)


def diag_train():
    trees = SD.load("train")
    refs, _ = ES.read_refs(ES.V2)
    c2 = np.load(ROOT / "preds" / "stem_cyl_v2_train.npz")
    c3 = np.load(ROOT / "preds" / "stem_cyl_v3_train.npz")
    for src in ("FI", "SE"):
        for nm, lo_r, hi_r in (("low<0.45H", 0.0, 0.45), ("high>=0.55H", 0.55, 1.5), ("ALL", 0.0, 1.5)):
            e_c50, e_wood, e_rel, e_sc = [], [], [], []
            for tid in sorted(refs):
                if SD.source_of(tid) != src or tid not in trees:
                    continue
                zr, dr = refs[tid]
                H = float(trees[tid]["H"])
                m = (zr / H >= lo_r) & (zr / H < hi_r)
                if not m.any():
                    continue
                zm, dm = zr[m], dr[m]
                gz = c2[f"{tid}_gz"]
                gf = c2[f"{tid}_feats"]
                f3 = c3[f"{tid}_f3"]
                e_c50.append(np.interp(zm, gz, gf[:, 0]) - dm)
                e_sc.append(np.interp(zm, gz, f3[:, 2]) - dm)
                e_wood.append(np.interp(zm, gz, f3[:, 4]) - dm)
                e_rel.append(np.interp(zm, gz, f3[:, 8]) - dm)
            def _st(el):
                ea = np.concatenate(el)
                return f"{np.sqrt(np.mean(ea**2)):.4f}({np.mean(ea):+.4f})"
            print(f"{src} {nm:11s}: c50_v2={_st(e_c50)} | wood={_st(e_wood)} | rel={_st(e_rel)} | sc_med={_st(e_sc)}")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("train", "all"):
        extract_split("train")
        diag_train()
    if mode in ("test", "all"):
        extract_split("test")


if __name__ == "__main__":
    main()
