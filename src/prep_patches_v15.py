"""Phase 2.1: Multi-Modal 5mm 2D + Continuous 3D + v14-Anchored 1D Patch Extractor for v15.

Generates strictly leak-free, 0%-intensity candidate patches anchored on clean v14 peaks:
  - `preds/patches_v15_train_5f.npz`  (uses 5-fold OOF heatmaps)
  - `preds/patches_v15_train_grp.npz` (uses Unseen-Group `_grp` OOF heatmaps)
  - `preds/patches_v15_test.npz`      (uses test heatmaps)

Each candidate carries:
  - `p2d`: (9, 65, 18) float16 at DZ_STEP=0.005 m x 18 radial bins (`RHO_EDGES`)
  - `p3d`: (256, 8)    float16 continuous 3D geometry around `stem_cyl_v4` centerline
  - `p1d`: (12, 65)    float16 aligned `[v14, v5, g2, mv4, mv3, c3t, c3s]` + 5 `wood3d_prof` channels
  - `S`:   (32,)       float32 shift-safe scalar features (`zr_bot=min(z/H, 0.70)`)

Usage:
  e:\\coda\\.venv\\Scripts\\python.exe src/prep_patches_v15.py
"""
import os

os.environ["PYTHONWARNINGS"] = "ignore"

import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import laspy
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
import evalcv as E
import prep_patches as PP
import score_v2 as S_MOD
import whorl_mv2d_v3 as MV3
from ensemble import src_of

DZ_STEP = 0.005
N_DZ = 65
DZ_HALF = 0.5 * N_DZ * DZ_STEP  # 0.1625 m -> centers -0.160..+0.160
DZ_OFFS = np.arange(-(N_DZ // 2), (N_DZ // 2) + 1, dtype=np.float64) * DZ_STEP

RHO_EDGES = np.asarray(PP.RHO_EDGES, dtype=np.float64)
N_RHO = len(RHO_EDGES) - 1  # 18
RHO_CENTERS = 0.5 * (RHO_EDGES[:-1] + RHO_EDGES[1:])

N_PTS = 256
FI_PLOTS = (1, 2, 3, 4, 6, 7)
SITES = ("center", "edge", "north", "road", "west")

SCALAR_COLS_V15 = [
    "h_v14", "h_v5", "h_g2", "h_mv4",
    "h_mv3", "h_c3t", "h_c3s", "sharp_v14",
    "sharp_mv4", "sharp_v5", "d_min_nb", "h_rel_nb",
    "d_prev_nb", "d_next_nb", "h_prev_nb", "h_next_nb",
    "zr_bot", "dist_top_clip", "is_se",
    "w_in_wood", "w_mid_wood", "w_out_wood", "w_az_cov", "w_wood_rel", "w_in_sph",
    "w_in_wood_sharp", "w_mid_wood_sharp", "w_az_cov_sharp", "w_rad_ratio",
    "r_bark", "pts_local_log", "sec6_max",
]


def _subbin_z(h: np.ndarray, zb: np.ndarray, pk: np.ndarray) -> np.ndarray:
    dz = float(zb[1] - zb[0])
    out = np.empty(len(pk), dtype=np.float64)
    for j, i in enumerate(pk):
        if 0 < i < len(h) - 1:
            a, b, c = float(h[i - 1]), float(h[i]), float(h[i + 1])
            den = a - 2.0 * b + c
            off = 0.5 * (a - c) / den if abs(den) > 1e-9 else 0.0
            out[j] = float(zb[i]) + float(np.clip(off, -0.45, 0.45)) * dz
        else:
            out[j] = float(zb[i])
    return out


def _bgsub_5mm(M: np.ndarray) -> np.ndarray:
    s_wide = uniform_filter1d(M, 25, axis=0, mode="nearest")
    s_mid = uniform_filter1d(M, 7, axis=0, mode="nearest")
    return np.maximum(M - (25.0 * s_wide - 7.0 * s_mid) / 18.0, 0.0).astype(np.float32)


def _sharp_at(arr: np.ndarray, zb: np.ndarray, zc: float, hw_m: float) -> float:
    i = int(np.clip(np.searchsorted(zb, zc), 0, len(zb) - 1))
    val = float(np.interp(zc, zb, arr))
    dz = float(zb[1] - zb[0])
    rad = max(1, int(round(hw_m / dz)))
    lo, hi = max(0, i - rad), min(len(zb), i + rad + 1)
    return float(val - arr[lo:hi].mean())


def _extract_tree_worker(task):
    (
        tid, base_split, is_se, fold_v, pl_v, sid_v, grp_v,
        H, zb, c_zg, c_cx, c_cy, sz, sr, w3d_zb, w3d_W,
        h_mv4, h_mv3, h_c3t, h_c3s, h_v14, h_v5, h_g2, gt,
    ) = task

    hp = h_v14.astype(np.float32)
    if is_se:
        thr, dist_c, z_min_c = 0.08, 4, 0.35
    else:
        thr, dist_c, z_min_c = 0.10, 6, 0.50

    pk_all, _ = find_peaks(hp, height=thr, distance=dist_c)
    pzs_all = _subbin_z(hp, zb, pk_all)
    keep = pzs_all >= z_min_c
    pk = pk_all[keep]
    pzs = pzs_all[keep]
    if len(pk) == 0:
        vb = np.flatnonzero(zb >= z_min_c)
        bi = int(vb[np.argmax(hp[vb])]) if len(vb) else int(np.argmax(hp))
        pk = np.array([bi], dtype=np.int64)
        pzs = np.array([float(zb[bi])], dtype=np.float64)

    # Read 100% intensity-free XYZ coordinates from raw .laz
    las = laspy.read(str(DATA / base_split / "laz" / f"{tid}.laz"))
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)

    oz = np.argsort(z)
    x = x[oz]
    y = y[oz]
    z = z[oz]

    cx_pts = np.interp(z, c_zg, c_cx)
    cy_pts = np.interp(z, c_zg, c_cy)
    dx_pts = x - cx_pts
    dy_pts = y - cy_pts
    r_pts = np.hypot(dx_pts, dy_pts)
    r_stem_pts = np.clip(np.interp(z, sz, sr), 0.015, 0.35)
    rho_pts = r_pts - r_stem_pts
    th_pts = np.arctan2(dy_pts, dx_pts)

    n_cand = len(pk)
    p2d = np.zeros((n_cand, 9, N_DZ, N_RHO), dtype=np.float16)
    p3d = np.zeros((n_cand, N_PTS, 8), dtype=np.float16)
    p1d = np.zeros((n_cand, 12, N_DZ), dtype=np.float16)
    S_mat = np.zeros((n_cand, len(SCALAR_COLS_V15)), dtype=np.float32)

    h_v14_pk = np.zeros(n_cand, dtype=np.float32)
    y_gt = np.zeros(n_cand, dtype=np.uint8)
    d_gt = np.zeros(n_cand, dtype=np.float32)
    y_loc = np.zeros(n_cand, dtype=np.uint8)

    w_cols_idx = [0, 1, 2, 8, 10]  # w_in_wood, w_mid_wood, w_out_wood, w_az_cov, w_wood_rel
    zb0, zb1 = float(zb[0]), float(zb[-1])
    rho_w = np.sqrt(np.maximum(RHO_CENTERS, 0.0) / 0.25)[None, :]

    lo_idx = np.searchsorted(z, pzs - DZ_HALF, side="left")
    hi_idx = np.searchsorted(z, pzs + DZ_HALF, side="right")

    for j in range(n_cand):
        zc = float(pzs[j])
        i_bin = int(pk[j])
        h_v14_pk[j] = float(hp[i_bin])
        a, b = int(lo_idx[j]), int(hi_idx[j])

        # Slice points in vertical patch window
        dz_w = z[a:b] - zc
        rho_w_pts = rho_pts[a:b]
        dz_b = np.floor((dz_w + DZ_HALF) / DZ_STEP).astype(np.int32)
        r_b = np.searchsorted(RHO_EDGES, rho_w_pts, side="right") - 1
        m2 = (dz_b >= 0) & (dz_b < N_DZ) & (r_b >= 0) & (r_b < N_RHO)

        if m2.any():
            sec18 = np.floor((th_pts[a:b][m2] + np.pi) / (2.0 * np.pi) * 18.0).astype(np.int32) % 18
            flat = (dz_b[m2] * N_RHO + r_b[m2]) * 18 + sec18
            cnt18 = np.bincount(flat, minlength=N_DZ * N_RHO * 18).reshape(N_DZ, N_RHO, 18)
        else:
            cnt18 = np.zeros((N_DZ, N_RHO, 18), dtype=np.int64)

        cnt = cnt18.sum(axis=2).astype(np.float32)
        log1p_cnt = np.log1p(cnt)
        bgsub_cnt = _bgsub_5mm(log1p_cnt)

        w6_0 = cnt18.reshape(N_DZ, N_RHO, 6, 3).sum(axis=3)
        az6_cov = (w6_0 > 0).mean(axis=2).astype(np.float32)
        az18_cov = (cnt18 > 0).mean(axis=2).astype(np.float32)

        w3_sym = np.zeros((N_DZ, N_RHO), dtype=np.float32)
        opp_sym = np.zeros((N_DZ, N_RHO), dtype=np.float32)
        for sh in (0, 1, 2):
            c_sh = np.roll(cnt18, sh, axis=2) if sh else cnt18
            w6 = c_sh.reshape(N_DZ, N_RHO, 6, 3).sum(axis=3)
            ws = np.sort(w6, axis=2)
            w3_sym += np.log1p(ws[:, :, -3].astype(np.float32))
            opp_sym += np.log1p(np.minimum(w6[:, :, :3], w6[:, :, 3:]).mean(axis=2).astype(np.float32))
        w3_sym /= 3.0
        opp_sym /= 3.0

        sec_iso = np.where(cnt > 0.0, 1.0 - w6_0.max(axis=2).astype(np.float32) / (cnt + 1.0), 0.0)
        rad_out_cnt = (log1p_cnt * rho_w).astype(np.float32)
        fine_sharp = np.maximum(log1p_cnt - uniform_filter1d(log1p_cnt, 5, axis=0, mode="nearest"), 0.0)

        p2d[j, 0] = log1p_cnt
        p2d[j, 1] = bgsub_cnt
        p2d[j, 2] = az6_cov
        p2d[j, 3] = w3_sym
        p2d[j, 4] = opp_sym
        p2d[j, 5] = az18_cov
        p2d[j, 6] = sec_iso
        p2d[j, 7] = rad_out_cnt
        p2d[j, 8] = fine_sharp

        # 3D continuous point-set (256, 8)
        m3 = m2 & (rho_w_pts <= 0.70)
        idx3 = np.flatnonzero(m3)
        n_loc = len(idx3)
        if n_loc > 0:
            if n_loc > N_PTS:
                seed = zlib.crc32(f"{tid}_{j}_{base_split}".encode()) & 0xFFFFFFFF
                rng = np.random.default_rng(seed)
                sel = idx3[np.sort(rng.choice(n_loc, N_PTS, replace=False))]
            else:
                sel = idx3
            k_n = len(sel)
            dx_s = dx_pts[a:b][sel]
            dy_s = dy_pts[a:b][sel]
            dz_s = dz_w[sel]
            rho_s = rho_w_pts[sel]
            rn_s = r_pts[a:b][sel] / np.maximum(r_stem_pts[a:b][sel], 0.02)
            db_s = np.clip(dz_b[sel], 0, N_DZ - 1)
            rb_s = np.clip(r_b[sel], 0, N_RHO - 1)
            p3d[j, :k_n, 0] = dx_s
            p3d[j, :k_n, 1] = dy_s
            p3d[j, :k_n, 2] = dz_s
            p3d[j, :k_n, 3] = rho_s
            p3d[j, :k_n, 4] = rn_s
            p3d[j, :k_n, 5] = log1p_cnt[db_s, rb_s] / 4.0
            p3d[j, :k_n, 6] = az6_cov[db_s, rb_s]
            p3d[j, :k_n, 7] = 1.0

        # 1D aligned context (12, 65) at 5 mm: [v14, v5, g2, mv4, mv3, c3t, c3s] + 5 wood3d
        z_grid = zc + DZ_OFFS
        in_bnd = ((z_grid >= zb0) & (z_grid <= zb1)).astype(np.float32)
        for hi_c, arr_h in enumerate((hp, h_v5, h_g2, h_mv4, h_mv3, h_c3t, h_c3s)):
            p1d[j, hi_c] = np.interp(z_grid, zb, arr_h) * in_bnd
        for ci, wc in enumerate(w_cols_idx):
            p1d[j, 7 + ci] = np.interp(z_grid, w3d_zb, w3d_W[:, wc])

        # 32 shift-safe scalars
        dp = zc - float(pzs[j - 1]) if j > 0 else 1.0
        dn = float(pzs[j + 1]) - zc if j < n_cand - 1 else 1.0
        hp_prev = float(hp[pk[j - 1]]) if j > 0 else 0.0
        hn_next = float(hp[pk[j + 1]]) if j < n_cand - 1 else 0.0

        w_vals = [float(np.interp(zc, w3d_zb, w3d_W[:, wc])) for wc in (0, 1, 2, 8, 10, 5)]
        S_mat[j, 0] = float(hp[i_bin])
        S_mat[j, 1] = float(np.interp(zc, zb, h_v5))
        S_mat[j, 2] = float(np.interp(zc, zb, h_g2))
        S_mat[j, 3] = float(np.interp(zc, zb, h_mv4))
        S_mat[j, 4] = float(np.interp(zc, zb, h_mv3))
        S_mat[j, 5] = float(np.interp(zc, zb, h_c3t))
        S_mat[j, 6] = float(np.interp(zc, zb, h_c3s))
        S_mat[j, 7] = _sharp_at(hp, zb, zc, 0.05)
        S_mat[j, 8] = _sharp_at(h_mv4, zb, zc, 0.06)
        S_mat[j, 9] = _sharp_at(h_v5, zb, zc, 0.05)
        S_mat[j, 10] = float(min(dp, dn))
        S_mat[j, 11] = float(hp[i_bin] - max(hp_prev if dp < 0.12 else 0.0, hn_next if dn < 0.12 else 0.0))
        S_mat[j, 12] = float(min(dp, 1.0))
        S_mat[j, 13] = float(min(dn, 1.0))
        S_mat[j, 14] = hp_prev
        S_mat[j, 15] = hn_next
        S_mat[j, 16] = float(min(zc / max(H, 1.0), 0.70))
        S_mat[j, 17] = float(min(max(H - zc, 0.0), 6.0) / 6.0)
        S_mat[j, 18] = float(is_se)
        S_mat[j, 19:25] = w_vals
        S_mat[j, 25] = _sharp_at(w3d_W[:, 0], w3d_zb, zc, 0.08)
        S_mat[j, 26] = _sharp_at(w3d_W[:, 1], w3d_zb, zc, 0.08)
        S_mat[j, 27] = _sharp_at(w3d_W[:, 8], w3d_zb, zc, 0.08)
        S_mat[j, 28] = float(w_vals[1] / (w_vals[0] + 0.05))
        S_mat[j, 29] = float(np.clip(np.interp(zc, sz, sr), 0.015, 0.35))
        S_mat[j, 30] = float(np.log1p(n_loc))
        S_mat[j, 31] = float(az6_cov[30:35, :10].max())

        if gt is not None and len(gt):
            diffs = gt - zc
            bi = int(np.argmin(np.abs(diffs)))
            dg = float(diffs[bi])
            d_gt[j] = dg
            y_gt[j] = 1 if abs(dg) <= (S_MOD.TOL + S_MOD.EPS) else 0
            y_loc[j] = 1 if (abs(dg) <= 0.10 + 1e-6 and hp[i_bin] >= 0.15) else 0

    meta = dict(
        k=np.array([tid] * n_cand),
        z=pzs.astype(np.float32),
        h_v14=h_v14_pk,
        is_se=np.full(n_cand, is_se, dtype=np.uint8),
        fold=np.full(n_cand, fold_v, dtype=np.int8),
        pl=np.full(n_cand, pl_v, dtype=np.int8),
        sid=np.full(n_cand, sid_v, dtype=np.int8),
        grp_fold=np.full(n_cand, grp_v, dtype=np.int8),
        y_gt=y_gt,
        d_gt=d_gt,
        y_loc_mask=y_loc,
    )
    return tid, p2d, p3d, p1d, S_mat, meta


def _load_hmap(path: Path, ids, zb_map):
    d = dict(np.load(path))
    out = {}
    for tid in ids:
        zb = zb_map[tid]
        arr = np.asarray(d[tid], dtype=np.float32) if tid in d else np.zeros(len(zb), dtype=np.float32)
        if len(arr) != len(zb):
            src_zb = np.linspace(float(zb[0]), float(zb[-1]), len(arr), dtype=np.float64)
            arr = np.interp(zb, src_zb, arr).astype(np.float32)
        out[tid] = arr
    return out


def build_split(split_mode: str, refs, fold_map, grp_map):
    t0 = time.time()
    base_split = "test" if split_mode == "test" else "train"
    c6_dir = ROOT / "cache6" / base_split
    ids = sorted(p.stem for p in c6_dir.glob("*.npz") if src_of(p.stem) in ("FI", "SE"))

    zb_map, H_map, sz_map, sr_map = {}, {}, {}, {}
    for tid in ids:
        c6 = np.load(c6_dir / f"{tid}.npz")
        zb_map[tid] = c6["zb"].astype(np.float64)
        H_map[tid] = float(c6["H"])
        sz_map[tid] = c6["sz"].astype(np.float64)
        sr_map[tid] = c6["sr"].astype(np.float64)

    c4 = dict(np.load(ROOT / "preds" / f"stem_cyl_v4_{base_split}.npz"))
    w3d = dict(np.load(ROOT / "preds" / f"wood3d_prof_{base_split}.npz"))

    if split_mode == "train_5f":
        mv4 = _load_hmap(ROOT / "preds" / "oof_mv2d_tls4_ms.npz", ids, zb_map)
        mv3 = _load_hmap(ROOT / "preds" / "oof_mv2d_tls3.npz", ids, zb_map)
        c3t = _load_hmap(ROOT / "preds" / "oof_cyl3d_tls1.npz", ids, zb_map)
        c3s = _load_hmap(ROOT / "preds" / "oof_cyl3d_se1.npz", ids, zb_map)
        fi14 = _load_hmap(ROOT / "preds" / "oof_fi_v14.npz", ids, zb_map)
        se14 = _load_hmap(ROOT / "preds" / "oof_se_v14.npz", ids, zb_map)
        v5 = _load_hmap(ROOT / "preds" / "oof_v5.npz", ids, zb_map)
        g2 = _load_hmap(ROOT / "preds" / "oof_mv2d_tls2_geo.npz", ids, zb_map)
    elif split_mode == "train_grp":
        mv4 = _load_hmap(ROOT / "preds" / "oof_mv2d_tls4_ms_grp.npz", ids, zb_map)
        mv3 = _load_hmap(ROOT / "preds" / "oof_mv2d_tls3_grp.npz", ids, zb_map)
        c3t = _load_hmap(ROOT / "preds" / "oof_cyl3d_tls1_grp.npz", ids, zb_map)
        c3s = _load_hmap(ROOT / "preds" / "oof_cyl3d_se1_grp.npz", ids, zb_map)
        fi14 = _load_hmap(ROOT / "preds" / "oof_fi_v14_grp.npz", ids, zb_map)
        se14 = _load_hmap(ROOT / "preds" / "oof_se_v14_grp.npz", ids, zb_map)
        v5 = _load_hmap(ROOT / "preds" / "oof_v5.npz", ids, zb_map)
        g2 = _load_hmap(ROOT / "preds" / "oof_mv2d_tls2_geo.npz", ids, zb_map)
    else:
        mv4 = _load_hmap(ROOT / "preds" / "test_heat_mv2d_tls4_ms.npz", ids, zb_map)
        mv3 = _load_hmap(ROOT / "preds" / "test_heat_mv2d_tls3.npz", ids, zb_map)
        c3t = _load_hmap(ROOT / "preds" / "test_heat_cyl3d_tls1.npz", ids, zb_map)
        c3s = _load_hmap(ROOT / "preds" / "test_heat_cyl3d_se1.npz", ids, zb_map)
        fi14 = _load_hmap(ROOT / "preds" / "test_heat_fi_v14.npz", ids, zb_map)
        se14 = _load_hmap(ROOT / "preds" / "test_heat_se_v14.npz", ids, zb_map)
        v5 = _load_hmap(ROOT / "preds" / "test_heat_v5.npz", ids, zb_map)
        g2 = _load_hmap(ROOT / "preds" / "test_heat_mv2d_tls2_geo.npz", ids, zb_map)

    tasks = []
    for tid in ids:
        is_se = 1 if src_of(tid) == "SE" else 0
        fold_v = int(fold_map[tid]) if base_split == "train" else -1
        pl_v = FI_PLOTS.index(int(tid) // 100) if (base_split == "train" and not is_se) else -1
        sid_v = SITES.index(tid.split("_")[0]) if (base_split == "train" and is_se) else -1
        grp_v = int(grp_map[tid]) if base_split == "train" else -1
        h_v14 = se14[tid] if is_se else fi14[tid]
        gt = refs[tid] if (base_split == "train" and tid in refs) else None
        tasks.append((
            tid, base_split, is_se, fold_v, pl_v, sid_v, grp_v,
            H_map[tid], zb_map[tid],
            c4[f"{tid}_zg"].astype(np.float64), c4[f"{tid}_cx"].astype(np.float64), c4[f"{tid}_cy"].astype(np.float64),
            sz_map[tid], sr_map[tid],
            w3d[f"{tid}_zb"].astype(np.float64), w3d[f"{tid}_W"].astype(np.float32),
            mv4[tid], mv3[tid], c3t[tid], c3s[tid], h_v14, v5[tid], g2[tid], gt,
        ))

    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    res = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for item in ex.map(_extract_tree_worker, tasks, chunksize=4):
            res.append(item)

    p2d = np.concatenate([r[1] for r in res], axis=0)
    p3d = np.concatenate([r[2] for r in res], axis=0)
    p1d = np.concatenate([r[3] for r in res], axis=0)
    S_mat = np.concatenate([r[4] for r in res], axis=0)

    out = dict(p2d=p2d, p3d=p3d, p1d=p1d, S=S_mat, scalar_cols=np.array(SCALAR_COLS_V15))
    for mk in res[0][5]:
        out[mk] = np.concatenate([r[5][mk] for r in res], axis=0)

    for arr_nm in ("p2d", "p3d", "p1d", "S", "z", "d_gt"):
        assert np.all(np.isfinite(out[arr_nm])), f"Non-finite values in {split_mode}/{arr_nm}"
    assert len(set(out["k"].tolist())) == len(ids), f"Missing trees in {split_mode}"

    if base_split == "train":
        for src_nm, is_s in (("FI", 0), ("SE", 1)):
            ks_s = [tid for tid in ids if (1 if src_of(tid) == "SE" else 0) == is_s]
            h5 = h12 = tot = 0
            for tid in ks_s:
                m = out["k"] == tid
                cz = out["z"][m]
                gt = refs[tid]
                md = np.min(np.abs(gt[:, None] - cz[None, :]), axis=1)
                h5 += int((md <= 0.05 + 1e-9).sum())
                h12 += int((md <= 0.12 + 1e-9).sum())
                tot += len(gt)
            nc = int((out["is_se"] == is_s).sum())
            print(
                f"  [{split_mode:9s}] {src_nm}: {len(ks_s)} trees, {nc} cands ({nc/len(ks_s):.1f}/tr) | "
                f"recall @5cm={100*h5/tot:.2f}% @12cm={100*h12/tot:.2f}%",
                flush=True,
            )
    else:
        print(f"  [{split_mode:9s}] {len(ids)} test trees, {len(out['z'])} cands", flush=True)

    out_p = ROOT / "preds" / f"patches_v15_{split_mode}.npz"
    np.savez_compressed(out_p, **out)
    mb = out_p.stat().st_size / 1e6
    print(f"Saved {out_p} ({mb:.2f} MB) in {time.time()-t0:.1f}s", flush=True)
    return mb


def main():
    G = E.grids()
    fold_map = G["fold"]
    b = pd.read_csv(DATA / "train" / "branch_references.csv")
    b["TreeID"] = b["TreeID"].astype(str)
    refs = {k: np.sort(g["Z"].values) for k, g in b.groupby("TreeID")}
    tls_ids = sorted(k for k in G["g2"] if src_of(k) in ("FI", "SE"))
    grp_splits = MV3.paired_grp_splits(tls_ids)
    grp_map = {k: f for f, ks in grp_splits.items() for k in ks}

    tot_mb = 0.0
    for sm in ("train_5f", "train_grp", "test"):
        tot_mb += build_split(sm, refs, fold_map, grp_map)
    print(f"Total patches_v15_* disk size: {tot_mb:.2f} MB", flush=True)
    assert tot_mb < 350.0, f"patches_v15 total size {tot_mb:.2f} MB exceeds 350 MB limit!"


if __name__ == "__main__":
    main()
