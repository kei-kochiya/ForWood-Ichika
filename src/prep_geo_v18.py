"""Phase 1 (v18): Unified 3D Geodesic-Pruned Point-Set, Cylindrical & Multi-View Extractor.

100% geometric (0% intensity!), zero external pretrained weights.
Processes ALL 253 trees (`189` train = `128 FI + 28 SE + 33 NO`; `64` test = `45 FI + 12 SE + 7 NO`):
  1. 3D Voxel-Graph Geodesic Pruning (`vox=0.08m` TLS / `0.12m` NO) breaking ground bridges
     (`z < 0.80m`) while preserving upper crowns (`z >= 0.50*H`) -> eliminates Plot 2xx
     neighbor-trunk clutter (`228/223` >84-100%, `226` >56%) with >99.9% target retention.
  2. 2.2-cm voxel centroid PCA + continuous outward branch-ray bark attachment `z_att`.
  3. Saves FOUR outputs per split (`train`, `test`):
     - `cache_pset_v18/{split}/{tid}.npz`: continuous 12-feat 3D point-set slabs `(L2, 64, 12)`
       at 2-cm stride (10-cm overlapping windows, stratified 4-shell sampling to K=64).
     - `cache_cyl_v18/{split}/{tid}.npz`: 11-ch cylindrical tensor `(11, L, 8, 24)` float16
       (10 geodesic-pruned attach3d channels + Ch 10 upper-crown woody contrast).
     - `cache_mv_v18/{split}/{tid}.npz`: 7-ch multi-view 2D tensor `(6, 7, L, 48)` float16
       (neighbor-trunk-free 6-view projections with signed ray attachment & slope).
     - `preds/geo_prof_v18_{split}.npz`: permanent compact 24-col 1D geometry profile `(L, 24)`
       including 18-col `attach_prof` + crown-base LCB (`cum_opp_up`, `z_rel_lcb`, `opp_ratio_max`)
       + pruning/detour (`pruned_frac_z`, `mean_detour_z`) + `upper_norm_wood`.

Usage:
  e:\\coda\\.venv\\Scripts\\python.exe src/prep_geo_v18.py
"""
import os

os.environ["PYTHONWARNINGS"] = "ignore"

import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import laspy
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prep_mv_cyl import PM1 as PM
from stem_extract import SD

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"

DR_EDGES = np.array([-0.10, 0.03, 0.08, 0.16, 0.28, 0.45, 0.68, 0.95, 1.25], dtype=np.float64)
NR = len(DR_EDGES) - 1  # 8 radial rings
NAZ = 24                # 24 azimuth bins
VOX_SIZE = 0.022
KNN = 16
ATT_BANDS = np.array([0.03, 0.10, 0.28, 0.68, 1.15], dtype=np.float64)

ANGLES = np.radians((0.0, 30.0, 60.0, 90.0, 120.0, 150.0))
U_EDGES = PM.U_EDGES
NU = len(U_EDGES) - 1   # 48

SHELL_EDGES = np.array([-0.12, 0.08, 0.28, 0.65, 1.40], dtype=np.float64)
K_SLAB = 64
K_SHELL = 16


def _geodesic_prune(dx, dy, z, r, dr, H, is_no: bool):
    """Build 26-connected voxel graph from stem surface seeds; return kept mask & detour."""
    vox = 0.12 if is_no else 0.08
    d_lim = 2.40 if is_no else 2.00
    low_cut = 0.80

    n_all = len(z)
    keep = (r <= 1.75) & ((z >= low_cut) | (dr < 0.45))
    detour = np.zeros(n_all, dtype=np.float32)

    m_gr = keep & (z >= low_cut)
    raw_low_out = int(((z >= 1.0) & (z < 0.50 * H) & (r > 0.60) & (r <= 1.75)).sum())
    raw_near = int(((dr < 0.50) & (r <= 1.75)).sum())

    idx_gr = np.flatnonzero(m_gr)
    if len(idx_gr) >= 32:
        P = np.column_stack([dx[idx_gr], dy[idx_gr], z[idx_gr]])
        q = np.floor(P / vox).astype(np.int64)
        q -= q.min(axis=0, keepdims=True)
        keys = (q[:, 0] << 40) + (q[:, 1] << 20) + q[:, 2]
        uk, inv = np.unique(keys, return_inverse=True)
        uq = np.column_stack([uk >> 40, (uk >> 20) & ((1 << 20) - 1), uk & ((1 << 20) - 1)])

        rows, cols, wts = [], [], []
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                for oz in (-1, 0, 1):
                    if (ox, oy, oz) <= (0, 0, 0):
                        continue
                    nq = uq + np.array([ox, oy, oz], dtype=np.int64)
                    ok = (nq >= 0).all(axis=1)
                    if not ok.any():
                        continue
                    nk = (nq[ok, 0] << 40) + (nq[ok, 1] << 20) + nq[ok, 2]
                    pos = np.searchsorted(uk, nk)
                    hit = (pos < len(uk)) & (uk[np.minimum(pos, len(uk) - 1)] == nk)
                    if hit.any():
                        d = float(np.sqrt(ox * ox + oy * oy + oz * oz) * vox)
                        rows.append(np.flatnonzero(ok)[hit])
                        cols.append(pos[hit])
                        wts.append(np.full(int(hit.sum()), d, dtype=np.float32))

        if rows:
            n_v = len(uk)
            r_all = np.concatenate(rows + cols)
            c_all = np.concatenate(cols + rows)
            w_all = np.concatenate(wts + wts)
            adj = csr_matrix((w_all, (r_all, c_all)), shape=(n_v, n_v))

            dr_g = dr[idx_gr]
            seed_pts = dr_g < 0.08
            if seed_pts.sum() < 10:
                thr_r = float(np.percentile(r[idx_gr], 8))
                seed_pts = r[idx_gr] <= max(thr_r, 0.25)
            seed_vox = np.unique(inv[seed_pts])
            dist_v = dijkstra(adj, directed=False, indices=seed_vox, min_only=True, limit=d_lim + 0.30)
            dg = dist_v[inv]

            z_g = z[idx_gr]
            if is_no:
                # Sparse UAV crowns can have isolated branch tips; fall back if overly pruned
                keep_g = (dg <= d_lim) | (z_g >= 0.40 * H) | (dr_g < 0.30)
                if keep_g.mean() < 0.55:
                    keep_g = np.ones(len(idx_gr), dtype=bool)
            else:
                keep_g = (dg <= d_lim) | (z_g >= 0.50 * H) | (dr_g < 0.25)

            keep[idx_gr] = keep_g
            det_g = np.where(
                (z_g < 0.50 * H) & np.isfinite(dg),
                np.clip(dg - np.maximum(dr_g, 0.0), 0.0, 1.50),
                0.0,
            ).astype(np.float32)
            detour[idx_gr] = det_g

    kept_low_out = int(((z >= 1.0) & (z < 0.50 * H) & (r > 0.60) & (r <= 1.75) & keep).sum())
    kept_near = int(((dr < 0.50) & (r <= 1.75) & keep).sum())
    near_ret = kept_near / max(raw_near, 1)
    tot_ret = keep.sum() / max(int((r <= 1.75).sum()), 1)
    return keep, detour, (raw_low_out, kept_low_out, near_ret, tot_ret)


def _sample_pointset_slabs(zv, drv, angv, z_attv, lin, sph, vr_out, vz_out, slope_v, det_v, log_vcnt, zb2):
    """Sample deterministic stratified K=64 continuous points per 10-cm slab on 2-cm zb2 grid."""
    L2 = len(zb2)
    P_slab = np.zeros((L2, K_SLAB, 12), dtype=np.float16)
    valid_cnt = np.zeros(L2, dtype=np.uint8)
    if len(zv) == 0:
        return P_slab, valid_cnt

    # Filter to slab shell bounds dr in [-0.12, 1.40) and normalize log_vcnt smoothly along Z
    m_in = (drv >= SHELL_EDGES[0]) & (drv < SHELL_EDGES[-1])
    if not m_in.any():
        return P_slab, valid_cnt

    zv = zv[m_in]
    drv = drv[m_in]
    angv = angv[m_in]
    z_attv = z_attv[m_in]
    lin = lin[m_in]
    sph = sph[m_in]
    vr_out = vr_out[m_in]
    vz_out = vz_out[m_in]
    slope_v = slope_v[m_in]
    det_v = det_v[m_in]
    log_vcnt = log_vcnt[m_in]

    ord_z = np.argsort(zv, kind="mergesort")
    zv = zv[ord_z]
    drv = drv[ord_z]
    angv = angv[ord_z]
    z_attv = z_attv[ord_z]
    lin = lin[ord_z]
    sph = sph[ord_z]
    vr_out = vr_out[ord_z]
    vz_out = vz_out[ord_z]
    slope_v = slope_v[ord_z]
    det_v = det_v[ord_z]
    log_vcnt = log_vcnt[ord_z]

    cos_a = np.cos(angv)
    sin_a = np.sin(angv)
    wood_sal = lin * vr_out * (1.0 - sph) + 0.18 * log_vcnt

    lo_idx = np.searchsorted(zv, zb2 - 0.05, side="left")
    hi_idx = np.searchsorted(zv, zb2 + 0.05, side="right")

    for j in range(L2):
        a, b = int(lo_idx[j]), int(hi_idx[j])
        n_loc = b - a
        if n_loc <= 0:
            continue
        zc = float(zb2[j])
        # Slice arrays
        d_s = drv[a:b]
        ca_s = cos_a[a:b]
        sa_s = sin_a[a:b]
        dz_s = np.clip((zv[a:b] - zc) / 0.05, -1.0, 1.0)
        zatt_s = np.clip((z_attv[a:b] - zc) / 0.10, -2.5, 2.5)
        l_s = lin[a:b]
        sp_s = sph[a:b]
        vr_s = vr_out[a:b]
        vz_s = vz_out[a:b]
        sl_s = slope_v[a:b]
        dt_s = det_v[a:b]
        nv_s = log_vcnt[a:b] - float(log_vcnt[a:b].mean())
        sal_s = wood_sal[a:b]
        ang_s = angv[a:b]

        if n_loc <= K_SLAB:
            sel = np.arange(n_loc, dtype=np.int32)
        else:
            sh = np.clip(np.searchsorted(SHELL_EDGES, d_s, side="right") - 1, 0, 3)
            used = np.zeros(n_loc, dtype=bool)
            chosen = []
            for si in range(4):
                idxs = np.flatnonzero(sh == si)
                m = len(idxs)
                if m == 0:
                    continue
                if m <= K_SHELL:
                    chosen.append(idxs)
                    used[idxs] = True
                else:
                    # Top K_SHELL//2 by woody salience + remainder evenly spaced in azimuth
                    o_sal = idxs[np.argsort(-sal_s[idxs], kind="mergesort")]
                    top_half = o_sal[: K_SHELL // 2]
                    rem = o_sal[K_SHELL // 2 :]
                    o_ang = rem[np.argsort(ang_s[rem], kind="mergesort")]
                    pick_pos = np.linspace(0, len(o_ang) - 1, K_SHELL - len(top_half), dtype=np.int32)
                    pk = np.concatenate([top_half, o_ang[pick_pos]])
                    chosen.append(pk)
                    used[pk] = True
            sel = np.concatenate(chosen) if chosen else np.empty(0, dtype=np.int32)
            if len(sel) < K_SLAB:
                rem_all = np.flatnonzero(~used)
                if len(rem_all):
                    need = min(K_SLAB - len(sel), len(rem_all))
                    o_rem = rem_all[np.argsort(-sal_s[rem_all], kind="mergesort")[:need]]
                    sel = np.concatenate([sel, o_rem])
            elif len(sel) > K_SLAB:
                sel = sel[:K_SLAB]

        cnt_k = min(len(sel), K_SLAB)
        valid_cnt[j] = np.uint8(cnt_k)
        # Re-normalize log_vcnt relative to slab mean
        feat_mat = np.column_stack([
            d_s[sel],
            ca_s[sel],
            sa_s[sel],
            dz_s[sel],
            zatt_s[sel],
            l_s[sel],
            sp_s[sel],
            vr_s[sel],
            vz_s[sel],
            sl_s[sel],
            dt_s[sel],
            nv_s[sel],
        ]).astype(np.float16)
        P_slab[j, :cnt_k] = feat_mat

    return P_slab, valid_cnt


def _extract_tree_v18(args):
    split, tid, zg, cx_s, cy_s, gz, r_stem_g, zb, H, is_no = args
    L = len(zb)
    binw = float(zb[1] - zb[0])
    z0 = float(zb[0])
    zb2 = zb[::2].astype(np.float32)

    las = laspy.read(str(DATA / split / "laz" / f"{tid}.laz"))
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)
    # 0% intensity strictly enforced — never touch las.intensity!

    dx = x - np.interp(z, zg, cx_s)
    dy = y - np.interp(z, zg, cy_s)
    r = np.hypot(dx, dy)
    dr = r - np.interp(z, gz, r_stem_g)

    # Raw point histogram per 1-cm height slice (for pruned_frac_z)
    iz_all = np.floor((z - (z0 - 0.5 * binw)) / binw).astype(np.int32)
    vh = (iz_all >= 0) & (iz_all < L) & (r <= 1.75)
    raw_z_cnt = np.bincount(iz_all[vh], minlength=L).astype(np.float32) if vh.any() else np.zeros(L, dtype=np.float32)

    keep_geo, detour_all, prune_stats = _geodesic_prune(dx, dy, z, r, dr, H, is_no)
    kept_z_cnt = np.bincount(iz_all[vh & keep_geo], minlength=L).astype(np.float32) if (vh & keep_geo).any() else np.zeros(L, dtype=np.float32)
    pruned_frac_z = np.where(raw_z_cnt > 0, (raw_z_cnt - kept_z_cnt) / np.maximum(raw_z_cnt, 1.0), 0.0).astype(np.float32)

    # Restrict working arrays to geodesic-pruned subset inside r <= 1.75
    m_work = (iz_all >= 0) & (iz_all < L) & keep_geo
    x_w = x[m_work]; y_w = y[m_work]; z_w = z[m_work]
    dx_w = dx[m_work]; dy_w = dy[m_work]; r_w = r[m_work]; dr_w = dr[m_work]
    det_w = detour_all[m_work]
    iz_w = iz_all[m_work]

    # Mean detour of outer points (dr > 0.25) along Z
    m_det = dr_w > 0.25
    if m_det.any():
        dc = np.bincount(iz_w[m_det], minlength=L).astype(np.float32)
        ds = np.bincount(iz_w[m_det], weights=det_w[m_det], minlength=L).astype(np.float32)
        mean_detour_z = np.where(dc > 0, ds / np.maximum(dc, 1.0), 0.0).astype(np.float32)
    else:
        mean_detour_z = np.zeros(L, dtype=np.float32)

    # ---- CYLINDRICAL CHANNEL 0: height-normalized log raw point counts ----
    nn_tot = L * NR * NAZ
    m_cyl_pt = (dr_w >= DR_EDGES[0]) & (dr_w < DR_EDGES[-1])
    pt_cnt = np.zeros((L, NR, NAZ), dtype=np.float32)
    if m_cyl_pt.any():
        ir = np.clip(np.searchsorted(DR_EDGES, dr_w[m_cyl_pt], side="right") - 1, 0, NR - 1)
        ia = np.floor((np.arctan2(dy_w[m_cyl_pt], dx_w[m_cyl_pt]) + np.pi) / (2.0 * np.pi) * NAZ).astype(np.int32) % NAZ
        flat = (iz_w[m_cyl_pt] * NR + ir) * NAZ + ia
        pt_cnt = np.bincount(flat, minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)
    lp = np.log1p(pt_cnt)
    bg_pt = uniform_filter1d(lp.mean(axis=(1, 2), keepdims=True), size=41, axis=0, mode="nearest")
    norm_log_pt = lp - bg_pt

    # ---- BARK BUMP CHANNEL 9 & INNER STUB PROFILES ----
    bark_ch = np.zeros((L, NR, NAZ), dtype=np.float32)
    stub_prof = np.zeros((L, 3), dtype=np.float32)
    m_bark = (dr_w >= -0.04) & (dr_w < 0.10)
    if m_bark.any():
        iz_b = iz_w[m_bark]
        dr_b = dr_w[m_bark]
        ia_b = np.floor((np.arctan2(dy_w[m_bark], dx_w[m_bark]) + np.pi) / (2.0 * np.pi) * NAZ).astype(np.int32) % NAZ
        fb = iz_b * NAZ + ia_b
        bc_ia = np.bincount(fb, minlength=L * NAZ).astype(np.float64).reshape(L, NAZ)
        bs_ia = np.bincount(fb, weights=dr_b, minlength=L * NAZ).astype(np.float64).reshape(L, NAZ)
        bmax_ia = np.full(L * NAZ, -0.04, dtype=np.float64)
        np.maximum.at(bmax_ia, fb, dr_b)
        bmax_ia = bmax_ia.reshape(L, NAZ)
        s_z = uniform_filter1d(bs_ia.sum(axis=1), size=41, axis=0, mode="nearest")
        c_z = uniform_filter1d(bc_ia.sum(axis=1), size=41, axis=0, mode="nearest")
        bg_b = np.where(c_z > 0.5, s_z / np.maximum(c_z, 1.0), 0.0)[:, None]
        has_b = bc_ia > 0
        bump_mean = np.where(has_b, bs_ia / np.maximum(bc_ia, 1.0) - bg_b, 0.0)
        bump_max = np.where(has_b, np.clip(bmax_ia - bg_b, -0.05, 0.12), 0.0)
        bark_ch[:, 0, :] = bump_mean.astype(np.float32)
        bark_ch[:, 1, :] = bump_max.astype(np.float32)
        for row_i in range(L):
            act = has_b[row_i]
            if act.any():
                vals = bump_mean[row_i, act]
                stub_prof[row_i, 0] = float(vals.max())
                stub_prof[row_i, 1] = float(vals.mean())
                stub_prof[row_i, 2] = float(np.percentile(vals, 90))

    # ---- 2.2-CM VOXEL PCA + BRANCH-RAY ATTACHMENT (r <= 1.75 GEODESIC-PRUNED) ----
    vox_cnt = np.zeros((L, NR, NAZ), dtype=np.float32)
    sum_lin = np.zeros((L, NR, NAZ), dtype=np.float32)
    sum_rad = np.zeros((L, NR, NAZ), dtype=np.float32)
    sum_sph = np.zeros((L, NR, NAZ), dtype=np.float32)
    sum_wood = np.zeros((L, NR, NAZ), dtype=np.float32)
    sum_pitch = np.zeros((L, NR, NAZ), dtype=np.float32)
    sum_slope = np.zeros((L, NR, NAZ), dtype=np.float32)
    att_cnt = np.zeros((L, NR, NAZ), dtype=np.float32)

    att_band_raw = np.zeros((L, 4), dtype=np.float32)
    att_az_mat = np.zeros((L, NAZ), dtype=np.float32)
    slope_mean_z = np.zeros(L, dtype=np.float32)
    slope_std_z = np.zeros(L, dtype=np.float32)
    upper_norm_wood = np.zeros(L, dtype=np.float32)

    P_slab = np.zeros((len(zb2), K_SLAB, 12), dtype=np.float16)
    valid_cnt = np.zeros(len(zb2), dtype=np.uint8)

    Pv = None
    dx_v = dy_v = drv = zv = iz_v = mv_v = None
    wood_v = sph_v = pitch_v = slope_v = w_att_v = None
    iz_att = m_att = None

    if len(x_w) >= 16:
        P_all = np.column_stack([x_w, y_w, z_w])
        q = np.floor(P_all / VOX_SIZE).astype(np.int64)
        q -= q.min(axis=0, keepdims=True)
        keys = (q[:, 0] << 40) + (q[:, 1] << 20) + q[:, 2]
        ord_k = np.argsort(keys)
        ks = keys[ord_k]
        Ps = P_all[ord_k]
        ds = det_w[ord_k]
        _, idx, cnt = np.unique(ks, return_index=True, return_counts=True)
        Pv = np.add.reduceat(Ps, idx, axis=0) / cnt[:, None]
        det_v = (np.add.reduceat(ds, idx, axis=0) / cnt).astype(np.float32)
        log_vcnt = np.log1p(cnt.astype(np.float32))

        k_use = min(KNN, len(Pv))
        if k_use >= 6:
            tree = cKDTree(Pv)
            _, nn = tree.query(Pv, k=k_use, workers=1)
            nbrs = Pv[nn]
            dP = nbrs - nbrs.mean(axis=1, keepdims=True)
            cov = np.einsum("nki,nkj->nij", dP, dP)
            evals, evecs = np.linalg.eigh(cov)
            evals = np.maximum(evals, 0.0)
            e0, e1, e2 = evals[:, 0], evals[:, 1], evals[:, 2]
            v2 = evecs[:, :, 2]

            zv = Pv[:, 2]
            dx_v = Pv[:, 0] - np.interp(zv, zg, cx_s)
            dy_v = Pv[:, 1] - np.interp(zv, zg, cy_s)
            rv = np.hypot(dx_v, dy_v)
            drv = rv - np.interp(zv, gz, r_stem_g)
            ang_v = np.arctan2(dy_v, dx_v)

            lin_v = ((e2 - e1) / (e2 + 1e-9)).astype(np.float32)
            sph_v = (e0 / (e2 + 1e-9)).astype(np.float32)
            dot = dx_v * v2[:, 0] + dy_v * v2[:, 1]
            sgn = np.where(dot >= 0.0, 1.0, -1.0)
            vz_out = (v2[:, 2] * sgn).astype(np.float32)
            vr_out = (np.abs(dot) / (rv + 1e-6)).astype(np.float32)
            pitch_v = (1.0 - np.abs(v2[:, 2])).astype(np.float32)
            wood_v = (lin_v * vr_out * (1.0 - sph_v)).astype(np.float32)
            slope_v = np.clip(vz_out / np.maximum(vr_out, 0.35), -1.25, 1.25).astype(np.float32)
            z_att_v = zv - slope_v * drv

            # Sample continuous 3D Point-Set slabs (r < 1.40, dr in [-0.12, 1.40))
            P_slab, valid_cnt = _sample_pointset_slabs(
                zv, drv, ang_v, z_att_v, lin_v, sph_v, vr_out, vz_out, slope_v, det_v, log_vcnt, zb2
            )

            iz_v = np.floor((zv - (z0 - 0.5 * binw)) / binw).astype(np.int32)
            mv_v = (iz_v >= 0) & (iz_v < L)
            mcyl = mv_v & (drv >= DR_EDGES[0]) & (drv < DR_EDGES[-1])
            if mcyl.any():
                ia_c = np.floor((ang_v[mcyl] + np.pi) / (2.0 * np.pi) * NAZ).astype(np.int32) % NAZ
                ir_c = np.clip(np.searchsorted(DR_EDGES, drv[mcyl], side="right") - 1, 0, NR - 1)
                fv = (iz_v[mcyl] * NR + ir_c) * NAZ + ia_c
                vox_cnt = np.bincount(fv, minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)
                sum_lin = np.bincount(fv, weights=lin_v[mcyl], minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)
                sum_rad = np.bincount(fv, weights=vr_out[mcyl], minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)
                sum_sph = np.bincount(fv, weights=sph_v[mcyl], minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)
                sum_wood = np.bincount(fv, weights=wood_v[mcyl], minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)
                sum_pitch = np.bincount(fv, weights=pitch_v[mcyl], minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)
                sum_slope = np.bincount(fv, weights=slope_v[mcyl], minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)

            # Upper-crown density-normalized wood signal in dr in [0.04, 0.65]
            m_upw = mv_v & (drv >= 0.04) & (drv < 0.65)
            if m_upw.any():
                wz = np.bincount(iz_v[m_upw], weights=wood_v[m_upw] * np.exp(-det_v[m_upw] / 0.5), minlength=L).astype(np.float32)
                lw = np.log1p(wz)
                bg_lw = uniform_filter1d(lw, size=61, mode="nearest")
                upper_norm_wood = np.where(lw > 0, (lw - bg_lw) / np.maximum(bg_lw, 0.08), 0.0).astype(np.float32)

            iz_att = np.floor((z_att_v - (z0 - 0.5 * binw)) / binw).astype(np.int32)
            # Slightly softer linearity gate on sparse UAV NO so thin outer twigs register
            lin_thr = 0.25 if is_no else 0.35
            rad_thr = 0.28 if is_no else 0.35
            sph_thr = 0.35 if is_no else 0.28
            m_att = (
                (iz_att >= 0) & (iz_att < L)
                & (drv >= 0.025) & (drv < 1.15)
                & (lin_v > lin_thr) & (vr_out > rad_thr) & (sph_v < sph_thr)
            )
            w_att_v = (lin_v * vr_out * (1.0 - sph_v) * np.exp(-np.maximum(drv, 0.0) / 0.55) * np.exp(-det_v / 0.60)).astype(np.float64)
            if m_att.any():
                w_a = w_att_v[m_att]
                ir_a = np.clip(np.searchsorted(DR_EDGES, drv[m_att], side="right") - 1, 0, NR - 1)
                ia_a = np.floor((ang_v[m_att] + np.pi) / (2.0 * np.pi) * NAZ).astype(np.int32) % NAZ
                iza = iz_att[m_att]
                fa = (iza * NR + ir_a) * NAZ + ia_a
                att_cnt = np.bincount(fa, weights=w_a, minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)

                ib4 = np.clip(np.searchsorted(ATT_BANDS, drv[m_att], side="right") - 1, 0, 3)
                att_band_raw = np.log1p(
                    np.bincount(iza * 4 + ib4, weights=w_a, minlength=L * 4).astype(np.float32).reshape(L, 4)
                )
                att_az_mat = np.log1p(
                    np.bincount(iza * NAZ + ia_a, weights=w_a, minlength=L * NAZ).astype(np.float32).reshape(L, NAZ)
                )

                sl_a = slope_v[m_att]
                sw_z = np.bincount(iza, weights=w_a, minlength=L)
                ss1 = np.bincount(iza, weights=w_a * sl_a, minlength=L)
                ss2 = np.bincount(iza, weights=w_a * sl_a * sl_a, minlength=L)
                has_w = sw_z > 1e-4
                mu_sl = np.where(has_w, ss1 / np.maximum(sw_z, 1e-4), 0.0)
                sd_sl = np.where(has_w, np.sqrt(np.maximum(ss2 / np.maximum(sw_z, 1e-4) - mu_sl * mu_sl, 0.0)), 0.0)
                slope_mean_z = mu_sl.astype(np.float32)
                slope_std_z = sd_sl.astype(np.float32)
        else:
            Pv = None

    denom = np.maximum(vox_cnt, 1.0)
    mean_lin = sum_lin / denom
    mean_rad = sum_rad / denom
    mean_sph = sum_sph / denom
    mean_wood = sum_wood / denom
    mean_pitch = sum_pitch / denom
    mean_slope = np.clip(sum_slope / denom, -1.25, 1.25)
    log_vox = np.log1p(vox_cnt)

    lp_att = np.log1p(att_cnt)
    bg_att = uniform_filter1d(lp_att.mean(axis=(1, 2), keepdims=True), size=41, axis=0, mode="nearest")
    attach_vote_2d = lp_att - bg_att

    # Ch 10: height-normalized woody contrast across 61-cm baseline (rescues upper-crown SE & variable-density NO)
    wood_z_m = mean_wood.mean(axis=2, keepdims=True)
    bg_w61 = uniform_filter1d(wood_z_m, size=61, axis=0, mode="nearest")
    wood_contrast = np.where(vox_cnt > 0, (mean_wood - bg_w61) / np.maximum(bg_w61, 0.04), 0.0).astype(np.float32)

    cyl = np.stack(
        [
            norm_log_pt,
            log_vox,
            mean_lin,
            mean_rad,
            mean_sph,
            mean_wood,
            mean_pitch,
            attach_vote_2d,
            mean_slope,
            bark_ch,
            wood_contrast,
        ],
        axis=0,
    ).astype(np.float16)

    # ---- GEODESIC-PRUNED MULTI-VIEW 2D (6, 7, L, 48) ----
    V = len(ANGLES)
    mv = np.zeros((V, 7, L, NU), dtype=np.float16)
    n_cells = L * NU
    for vi, ang in enumerate(ANGLES):
        ca, sa = float(np.cos(ang)), float(np.sin(ang))
        u_p = dx_w * ca + dy_w * sa
        v_p = -dx_w * sa + dy_w * ca
        mp = (u_p >= U_EDGES[0]) & (u_p < U_EDGES[-1])
        pt_cnt_m = np.zeros((L, NU), dtype=np.float32)
        depth_std = np.zeros((L, NU), dtype=np.float32)
        if mp.any():
            iu = np.clip(np.searchsorted(U_EDGES, u_p[mp], side="right") - 1, 0, NU - 1)
            fl = iz_w[mp] * NU + iu
            cnt_f = np.bincount(fl, minlength=n_cells).astype(np.float64)
            s1 = np.bincount(fl, weights=v_p[mp], minlength=n_cells)
            s2 = np.bincount(fl, weights=v_p[mp] * v_p[mp], minlength=n_cells)
            den = np.maximum(cnt_f, 1.0)
            var = np.where(cnt_f >= 2.0, np.maximum(s2 / den - (s1 / den) ** 2, 0.0), 0.0)
            pt_cnt_m = cnt_f.astype(np.float32).reshape(L, NU)
            depth_std = np.sqrt(var).astype(np.float32).reshape(L, NU)

        lp_m = np.log1p(pt_cnt_m)
        bg_m = uniform_filter1d(lp_m.mean(axis=1, keepdims=True), size=41, axis=0, mode="nearest")
        norm_log_m = np.where(pt_cnt_m > 0, lp_m / np.maximum(bg_m, 0.1), 0.0).astype(np.float32)

        mw = np.zeros((L, NU), dtype=np.float32)
        ms = np.zeros((L, NU), dtype=np.float32)
        mp_v = np.zeros((L, NU), dtype=np.float32)
        msl = np.zeros((L, NU), dtype=np.float32)
        if Pv is not None and mv_v is not None and mv_v.any():
            uv = dx_v[mv_v] * ca + dy_v[mv_v] * sa
            muv = (uv >= U_EDGES[0]) & (uv < U_EDGES[-1])
            if muv.any():
                idx_m = np.flatnonzero(mv_v)[muv]
                iuv = np.clip(np.searchsorted(U_EDGES, uv[muv], side="right") - 1, 0, NU - 1)
                fv_m = iz_v[idx_m] * NU + iuv
                vc = np.maximum(np.bincount(fv_m, minlength=n_cells).astype(np.float32), 1.0)
                mw = (np.bincount(fv_m, weights=wood_v[idx_m], minlength=n_cells) / vc).astype(np.float32).reshape(L, NU)
                ms = (np.bincount(fv_m, weights=sph_v[idx_m], minlength=n_cells) / vc).astype(np.float32).reshape(L, NU)
                mp_v = (np.bincount(fv_m, weights=pitch_v[idx_m], minlength=n_cells) / vc).astype(np.float32).reshape(L, NU)
                msl = np.clip((np.bincount(fv_m, weights=slope_v[idx_m], minlength=n_cells) / vc).astype(np.float32).reshape(L, NU), -1.25, 1.25)

        att_mv = np.zeros((L, NU), dtype=np.float32)
        if Pv is not None and m_att is not None and m_att.any():
            ua = dx_v[m_att] * ca + dy_v[m_att] * sa
            mua = (ua >= U_EDGES[0]) & (ua < U_EDGES[-1])
            if mua.any():
                idx_a = np.flatnonzero(m_att)[mua]
                iua = np.clip(np.searchsorted(U_EDGES, ua[mua], side="right") - 1, 0, NU - 1)
                fa_m = iz_att[idx_a] * NU + iua
                att_raw = np.bincount(fa_m, weights=w_att_v[idx_a], minlength=n_cells).astype(np.float32).reshape(L, NU)
                lp_a = np.log1p(att_raw)
                bg_a = uniform_filter1d(lp_a.mean(axis=1, keepdims=True), size=41, axis=0, mode="nearest")
                att_mv = (lp_a - bg_a).astype(np.float32)

        mv[vi, 0] = norm_log_m.astype(np.float16)
        mv[vi, 1] = depth_std.astype(np.float16)
        mv[vi, 2] = mw.astype(np.float16)
        mv[vi, 3] = ms.astype(np.float16)
        mv[vi, 4] = mp_v.astype(np.float16)
        mv[vi, 5] = att_mv.astype(np.float16)
        mv[vi, 6] = msl.astype(np.float16)

    # ---- COMPACT 24-COL GEO_PROF (18-col attach_prof + 6 crown-base / pruning / contrast cols) ----
    att_band_rel = (att_band_raw - uniform_filter1d(att_band_raw, size=41, axis=0, mode="nearest")).astype(np.float32)
    az_frac = (att_az_mat > 0.15).mean(axis=1).astype(np.float32)
    opp_conv = np.minimum(att_az_mat, np.roll(att_az_mat, NAZ // 2, axis=1)).max(axis=1).astype(np.float32)
    max_az = att_az_mat.max(axis=1).astype(np.float32)
    top3_az = np.sort(att_az_mat, axis=1)[:, -3:].sum(axis=1).astype(np.float32)
    az_std = att_az_mat.std(axis=1).astype(np.float32)

    opp_sm = uniform_filter1d(opp_conv, size=51, mode="nearest")
    tot_opp = float(opp_conv.sum())
    cum_opp_up = (np.cumsum(opp_conv) / max(tot_opp, 1e-4)).astype(np.float32) if tot_opp > 1e-4 else np.zeros(L, dtype=np.float32)
    p95_opp = float(np.percentile(opp_sm, 95)) if len(opp_sm) else 0.0
    lcb_hits = np.flatnonzero(opp_sm >= 0.15 * max(p95_opp, 0.05))
    z_lcb = float(zb[lcb_hits[0]]) if len(lcb_hits) else float(0.45 * H)
    z_rel_lcb = np.clip((zb - z_lcb) / 5.0, -2.0, 4.0).astype(np.float32)
    opp_ratio_max = (opp_conv / max(p95_opp, 0.05)).astype(np.float32)

    G = np.column_stack([
        att_band_raw,
        att_band_rel,
        az_frac,
        opp_conv,
        max_az,
        top3_az,
        az_std,
        slope_mean_z,
        slope_std_z,
        stub_prof,
        cum_opp_up,
        z_rel_lcb,
        opp_ratio_max,
        pruned_frac_z,
        mean_detour_z,
        upper_norm_wood,
    ]).astype(np.float32)
    assert G.shape == (L, 24), f"Unexpected G shape {G.shape} on {tid}"
    assert np.all(np.isfinite(G)) and np.all(np.isfinite(P_slab)) and np.all(np.isfinite(cyl)) and np.all(np.isfinite(mv)), f"Non-finite output on {tid}"

    for sub_dir, payload in (
        ("cache_pset_v18", dict(P=P_slab, valid_cnt=valid_cnt, zb=zb, zb2=zb2, H=np.float32(H))),
        ("cache_cyl_v18", dict(cyl=cyl, zb=zb, H=np.float32(H))),
        ("cache_mv_v18", dict(mv=mv, zb=zb, H=np.float32(H))),
    ):
        d_out = ROOT / sub_dir / split
        d_out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d_out / f"{tid}.npz", **payload)

    return tid, zb, G, prune_stats


def extract_split(split: str):
    t0 = time.time()
    cyl4 = np.load(ROOT / "preds" / f"stem_cyl_v4_{split}.npz")
    tids = sorted(p.stem for p in (DATA / split / "laz").glob("*.laz"))
    tasks = []
    for tid in tids:
        is_no = SD.source_of(tid) == "NO"
        if is_no:
            d_no = np.load(ROOT / "cache_no" / split / f"{tid}.npz")
            zb = d_no["zb"].astype(np.float32)
            H = float(d_no["H"])
            zg = d_no["sz4"].astype(np.float64)
            cx_s = d_no["sx4"].astype(np.float64)
            cy_s = d_no["sy4"].astype(np.float64)
            gz = zg
            # NOTE: sr4 in cache_no is ALREADY stem radius in meters!
            r_stem_g = d_no["sr4"].astype(np.float64)
        else:
            d2 = np.load(ROOT / "cache2" / split / f"{tid}.npz")
            zb = d2["zb"].astype(np.float32)
            H = float(d2["H"])
            zg = cyl4[f"{tid}_zg"].astype(np.float64)
            cx_s = cyl4[f"{tid}_cx"].astype(np.float64)
            cy_s = cyl4[f"{tid}_cy"].astype(np.float64)
            gz = cyl4[f"{tid}_gz"].astype(np.float64)
            r_stem_g = 0.5 * cyl4[f"{tid}_feats"][:, 0].astype(np.float64)
        tasks.append((split, tid, zg, cx_s, cy_s, gz, r_stem_g, zb, H, is_no))

    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    prof = {}
    watch = {"226", "228", "223", "230", "317", "626", "west_008", "plot23_tree10", "plot11_tree16"}
    low_ret = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for tid, zb, G, ps in ex.map(_extract_tree_v18, tasks, chunksize=2):
            prof[f"{tid}_zb"] = zb
            prof[f"{tid}_G"] = G
            raw_lo, kept_lo, near_ret, tot_ret = ps
            if near_ret < 0.95:
                low_ret.append((tid, near_ret, tot_ret))
            if tid in watch:
                print(
                    f"  [prune {split:5s} {tid:14s}] near_ret={near_ret*100:5.1f}% tot={tot_ret*100:5.1f}% | low_out {raw_lo:6d}->{kept_lo:6d}",
                    flush=True,
                )

    out_p = ROOT / "preds" / f"geo_prof_v18_{split}.npz"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, **prof)
    sz_pset = sum(f.stat().st_size for f in (ROOT / "cache_pset_v18" / split).glob("*.npz")) / 1e6
    sz_cyl = sum(f.stat().st_size for f in (ROOT / "cache_cyl_v18" / split).glob("*.npz")) / 1e6
    sz_mv = sum(f.stat().st_size for f in (ROOT / "cache_mv_v18" / split).glob("*.npz")) / 1e6
    print(
        f"Saved {split} ({len(tids)} trees) in {time.time()-t0:.1f}s | "
        f"pset={sz_pset:.1f}MB cyl={sz_cyl:.1f}MB mv={sz_mv:.1f}MB prof={out_p.stat().st_size/1e6:.1f}MB",
        flush=True,
    )
    if low_ret:
        print(f"  WARNING near_ret < 95% on {len(low_ret)} trees: {low_ret[:8]}", flush=True)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("train", "all"):
        extract_split("train")
    if mode in ("test", "all"):
        extract_split("test")
    tot_gb = sum(f.stat().st_size for f in ROOT.rglob("*") if f.is_file()) / (1024 ** 3)
    print(f"Total workspace disk usage: {tot_gb:.3f} GB", flush=True)
    assert tot_gb < 10.5, f"Disk budget exceeded: {tot_gb:.3f} GB"


if __name__ == "__main__":
    if "-h" in sys.argv or "--help" in sys.argv:
        print(__doc__)
        raise SystemExit(0)
    main()
