"""TLS 2D multi-view + 1D local patch builders (`prep_patches`, `prep_patches_v15`)."""
import os
os.environ["PYTHONWARNINGS"] = "ignore"

import argparse
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import laspy
import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
import train_whorl_1d_base as W
from core import E, S, src_of
from prep_caches import P6
from train_mv2d_v1_v4 import MV3


# ==========================================================================
# Stage module: prep_patches.py (p10)
# ==========================================================================

'Extract high-resolution raw .laz 2D (dz, rho) branch-ray patches + aligned 1D heatmaps + TLS-LR scalars.\n\n100% CPU multiprocessing (~15-25s total for all 156 TLS train + 57 TLS test trees).\nZero GPU usage during extraction so Docker workloads are unaffected.\n\nUsage:\n  e:\\coda\\.venv\\Scripts\\python.exe src/prep_patches.py [--workers 4]\n'

SITES = ('center', 'edge', 'north', 'road', 'west')

HEAT_TAGS = ('v5', 'd2rm', 'gru1', 'n1', 'nrm2', 'unet2', 'se_ug1', 'tls_2cm_ug1')

SCALAR_COLS = ['h_v5', 'd2rm', 'gru1', 'n1', 'nrm2', 'unet2', 'se_ug1', 'tls_2cm_ug1', 'sharp5', 'd_min_nb', 'h_rel_nb', 'zr', 'w3_1', 'opp_1', 'r31_1', 'w3_0', 'opp_0', 'r_bark', 'H', 'rem_rel', 'is_se']

N_DZ = 65

DZ_STEP_p10 = 0.0075

DZ_HALF = 0.5 * N_DZ * DZ_STEP_p10

DZ_GRID = (np.arange(N_DZ, dtype=np.float64) - 32.0) * DZ_STEP_p10

RHO_EDGES_p10 = np.array([-0.03, -0.01, 0.0, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.1, 0.13, 0.16, 0.2, 0.25, 0.3, 0.38, 0.48, 0.6, 0.8], dtype=np.float64)

N_RHO = len(RHO_EDGES_p10) - 1

NS = 36

SZ = 0.05

def _w6_stats(M):
    L = M.shape[0]
    w1 = np.zeros(L, np.float32)
    w3 = np.zeros(L, np.float32)
    opp = np.zeros(L, np.float32)
    for sh in (0, 2, 4):
        Ms = np.roll(M, sh, axis=1) if sh else M
        w = Ms.reshape(L, 6, 6).max(axis=2)
        ws = np.sort(w, axis=1)
        w1 += ws[:, -1]
        w3 += ws[:, -3]
        opp += np.minimum(w[:, :3], w[:, 3:]).mean(axis=1)
    inv = 1.0 / 3.0
    return (w1 * inv, w3 * inv, opp * inv)

def _bgsub(M):
    s31 = uniform_filter1d(M, 31, axis=0, mode='nearest')
    s9 = uniform_filter1d(M, 9, axis=0, mode='nearest')
    return np.maximum(M - (31.0 * s31 - 9.0 * s9) / 22.0, 0.0).astype(np.float32)

def _subbin_z_p10(h, zb, pk):
    dz = float(zb[1] - zb[0])
    out = np.empty(len(pk), np.float64)
    for j, i in enumerate(pk):
        if 0 < i < len(h) - 1:
            a, b, c = (float(h[i - 1]), float(h[i]), float(h[i + 1]))
            den = a - 2.0 * b + c
            off = 0.5 * (a - c) / den if abs(den) > 1e-09 else 0.0
            out[j] = float(zb[i]) + float(np.clip(off, -0.45, 0.45)) * dz
        else:
            out[j] = float(zb[i])
    return out

def _safe_surface(ci, sec, rho, nzc):
    m = np.abs(rho) < 0.05
    g = pd.DataFrame({'c': ci[m], 's': sec[m], 'r': rho[m]}).groupby(['c', 's']).r.median()
    M = np.full((nzc, NS), np.nan)
    M[g.index.get_level_values(0), g.index.get_level_values(1)] = g.values
    Srf = pd.DataFrame(M).rolling(9, center=True, min_periods=2).median().values
    row = np.zeros(nzc, dtype=np.float64)
    has_fin = np.isfinite(Srf).any(axis=1)
    if has_fin.any():
        row[has_fin] = np.nanmedian(Srf[has_fin], axis=1)
    return np.where(np.isfinite(Srf), Srf, row[:, None])

def _process_tree(job):
    split, tid, heats_tree, fold_id, gt = job
    import laspy
    c6 = np.load(ROOT / 'cache6' / split / f'{tid}.npz')
    zb = c6['zb'].astype(np.float64)
    H = float(c6['H'])
    R = c6['R'].astype(np.float32)
    h_v5 = heats_tree['v5']
    is_se = 1 if src_of(tid) == 'SE' else 0
    dist_cand = 5 if is_se else 8
    pk_all, _ = find_peaks(h_v5, height=0.1, distance=dist_cand)
    pzs_all = _subbin_z_p10(h_v5, zb, pk_all)
    keep_c = pzs_all >= 0.35
    pk = pk_all[keep_c]
    pzs = pzs_all[keep_c]
    if len(pk) == 0:
        valid_b = np.flatnonzero(zb >= 0.35)
        bi = int(valid_b[np.argmax(h_v5[valid_b])]) if len(valid_b) else int(np.argmax(h_v5))
        pk = np.array([bi], dtype=np.int64)
        pzs = np.array([float(zb[bi])], dtype=np.float64)
    w1_1, w3_1, opp_1 = _w6_stats(maximum_filter1d(_bgsub(R[:, :, 1]), 5, axis=0))
    w1_0, w3_0, opp_0 = _w6_stats(maximum_filter1d(_bgsub(R[:, :, 0]), 5, axis=0))
    las = laspy.read(str(DATA / split / 'laz' / f'{tid}.laz'))
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)
    ax = np.interp(z, c6['sz'], c6['sx'])
    ay = np.interp(z, c6['sz'], c6['sy'])
    sr = np.interp(z, c6['sz'], c6['sr'])
    dx, dy = (x - ax, y - ay)
    rho = np.hypot(dx, dy) - sr
    sec = ((np.arctan2(dy, dx) + np.pi) / (2.0 * np.pi) * NS).astype(np.int32) % NS
    nzc = int(np.ceil((zb[-1] + 0.01) / SZ)) + 1
    ks = (rho > -0.08) & (rho < 0.35)
    ci_s = np.clip((z[ks] / SZ).astype(np.int32), 0, nzc - 1)
    Srf = _safe_surface(ci_s, sec[ks], rho[ks], nzc)
    mp = (rho >= -0.05) & (rho < 0.85)
    zm = z[mp]
    rm = rho[mp]
    sm = sec[mp]
    u = np.clip(zm / SZ - 0.5, 0.0, nzc - 1.0)
    i0 = np.minimum(u.astype(np.int32), nzc - 2)
    w = u - i0
    em = rm - ((1.0 - w) * Srf[i0, sm] + w * Srf[i0 + 1, sm])
    ok = (em >= -0.03) & (em < 0.8)
    zo = zm[ok]
    eo = em[ok]
    so = sm[ok]
    ord_z = np.argsort(zo)
    zo, eo, so = (zo[ord_z], eo[ord_z], so[ord_z])
    ro_bin = np.clip(np.searchsorted(RHO_EDGES_p10, eo, side='right') - 1, 0, N_RHO - 1)
    nc = len(pk)
    patches = np.zeros((nc, 6, N_DZ, N_RHO), dtype=np.float16)
    hpatch = np.zeros((nc, len(HEAT_TAGS), N_DZ), dtype=np.float16)
    scalars = np.zeros((nc, len(SCALAR_COLS)), dtype=np.float32)
    d_gt = np.zeros(nc, dtype=np.float32)
    y_cls = np.zeros(nc, dtype=np.int64)
    has_loc = np.zeros(nc, dtype=np.int64)
    w0_all = (so // 6).astype(np.int32)
    w1_all = ((so + 3) % NS // 6).astype(np.int32)
    stack_h = np.stack([heats_tree[t] for t in HEAT_TAGS], axis=0)
    for j, i in enumerate(pk):
        zc = float(pzs[j])
        dp = zc - float(pzs[j - 1]) if j > 0 else 1.0
        dn = float(pzs[j + 1]) - zc if j < nc - 1 else 1.0
        hp = float(h_v5[pk[j - 1]]) if j > 0 else 0.0
        hn = float(h_v5[pk[j + 1]]) if j < nc - 1 else 0.0
        lo5, hi5 = (max(0, i - 5), min(len(h_v5), i + 6))
        lo2, hi2 = (max(0, i - 2), min(len(h_v5), i + 3))
        r_b = float(np.interp(zc, c6['sz'], c6['sr']))
        scalars[j] = [float(h_v5[i]), float(heats_tree['d2rm'][lo2:hi2].max()), float(heats_tree['gru1'][lo2:hi2].max()), float(heats_tree['n1'][lo2:hi2].max()), float(heats_tree['nrm2'][lo2:hi2].max()), float(heats_tree['unet2'][lo2:hi2].max()), float(heats_tree['se_ug1'][lo2:hi2].max()), float(heats_tree['tls_2cm_ug1'][lo2:hi2].max()), float(h_v5[i] - h_v5[lo5:hi5].mean()), float(min(dp, dn)), float(h_v5[i] - max(hp if dp < 0.12 else 0.0, hn if dn < 0.12 else 0.0)), float(zc / max(H, 1.0)), float(w3_1[i]), float(opp_1[i]), float(w3_1[i] / (w1_1[i] + 0.05)), float(w3_0[i]), float(opp_0[i]), r_b, H, float((H - zc) / max(H, 1.0)), float(is_se)]
        zg = zc + DZ_GRID
        u_h = (zg - float(zb[0])) / 0.01
        hi0 = np.clip(np.floor(u_h).astype(np.int32), 0, len(zb) - 2)
        wh = u_h - hi0
        out_b = (u_h < 0.0) | (u_h > len(zb) - 1.0)
        hp_j = stack_h[:, hi0] * (1.0 - wh) + stack_h[:, hi0 + 1] * wh
        hp_j[:, out_b] = 0.0
        hpatch[j] = hp_j.astype(np.float16)
        a_i = int(np.searchsorted(zo, zc - DZ_HALF, side='left'))
        b_i = int(np.searchsorted(zo, zc + DZ_HALF, side='left'))
        if b_i > a_i:
            zb_bin = np.floor((zo[a_i:b_i] - (zc - DZ_HALF)) / DZ_STEP_p10).astype(np.int32)
            valid = (zb_bin >= 0) & (zb_bin < N_DZ)
            zb_bin = zb_bin[valid]
            rb = ro_bin[a_i:b_i][valid]
            W0 = np.zeros((N_DZ, N_RHO, 6), dtype=np.float32)
            W1 = np.zeros((N_DZ, N_RHO, 6), dtype=np.float32)
            np.add.at(W0, (zb_bin, rb, w0_all[a_i:b_i][valid]), 1.0)
            np.add.at(W1, (zb_bin, rb, w1_all[a_i:b_i][valid]), 1.0)
            tot = W0.sum(axis=-1)
            ch0 = np.log1p(tot)
            ch1 = tot / (tot.mean(axis=0, keepdims=True) + 0.5)
            ch2 = 0.5 * ((W0 > 0).mean(axis=-1) + (W1 > 0).mean(axis=-1))
            Ws0 = np.sort(W0, axis=-1)
            Ws1 = np.sort(W1, axis=-1)
            ch3 = 0.5 * (np.log1p(Ws0[:, :, -1]) + np.log1p(Ws1[:, :, -1]))
            ch4 = 0.5 * (np.log1p(Ws0[:, :, -3]) + np.log1p(Ws1[:, :, -3]))
            ch5 = 0.5 * (np.log1p(np.minimum(W0[:, :, :3], W0[:, :, 3:]).mean(axis=-1)) + np.log1p(np.minimum(W1[:, :, :3], W1[:, :, 3:]).mean(axis=-1)))
            patches[j] = np.stack([ch0, ch1, ch2, ch3, ch4, ch5], axis=0).astype(np.float16)
        if gt is not None and len(gt) > 0:
            diffs = gt - zc
            gj = int(np.argmin(np.abs(diffs)))
            dg = float(diffs[gj])
            d_gt[j] = dg
            y_cls[j] = 1 if abs(dg) <= S.TOL + S.EPS else 0
            has_loc[j] = 1 if abs(dg) <= 0.12 else 0
    site_id = SITES.index(tid.split('_')[0]) if is_se else -1
    plot_id = int(tid) // 100 if not is_se else -1
    return dict(tid=tid, nc=nc, patches=patches, hpatch=hpatch, scalars=scalars, z=pzs.astype(np.float64), is_se=np.full(nc, is_se, np.int64), fold=np.full(nc, fold_id, np.int64), site=np.full(nc, site_id, np.int64), plot=np.full(nc, plot_id, np.int64), k_arr=np.array([tid] * nc), d_gt=d_gt, y_cls=y_cls, has_loc=has_loc)

def build_split_p10(split, fold_map, refs, workers=4):
    t0 = time.time()
    c2_dir = ROOT / 'cache2' / split
    tls_ids = sorted((p.stem for p in c2_dir.glob('*.npz') if src_of(p.stem) in ('FI', 'SE')))
    pfx = 'oof' if split == 'train' else 'test_heat'
    loaded = {t: dict(np.load(ROOT / 'preds' / f'{pfx}_{t}.npz')) for t in HEAT_TAGS}
    jobs = []
    for k in tls_ids:
        zb2 = np.load(c2_dir / f'{k}.npz')['zb']
        heats_k = {}
        zb1 = None
        for t in HEAT_TAGS:
            v = np.asarray(loaded[t][k], np.float32)
            if len(v) == len(zb2):
                heats_k[t] = v
            else:
                if zb1 is None:
                    zb1 = np.load(ROOT / 'cache' / split / f'{k}.npz')['zb']
                heats_k[t] = np.interp(zb2, zb1, v).astype(np.float32)
        jobs.append((split, k, heats_k, int(fold_map.get(k, -1)), refs.get(k) if refs else None))
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    with Pool(workers) as pool:
        res = list(pool.map(_process_tree, jobs))
    out = dict(patches=np.concatenate([r['patches'] for r in res], axis=0), hpatch=np.concatenate([r['hpatch'] for r in res], axis=0), scalars=np.concatenate([r['scalars'] for r in res], axis=0), z=np.concatenate([r['z'] for r in res], axis=0), is_se=np.concatenate([r['is_se'] for r in res], axis=0), fold=np.concatenate([r['fold'] for r in res], axis=0), site=np.concatenate([r['site'] for r in res], axis=0), plot=np.concatenate([r['plot'] for r in res], axis=0), k=np.concatenate([r['k_arr'] for r in res], axis=0).astype(str), d_gt=np.concatenate([r['d_gt'] for r in res], axis=0), y_cls=np.concatenate([r['y_cls'] for r in res], axis=0), has_loc=np.concatenate([r['has_loc'] for r in res], axis=0), scalar_cols=np.array(SCALAR_COLS), heat_tags=np.array(HEAT_TAGS))
    assert not np.isnan(out['patches']).any(), 'NaN in patches!'
    assert not np.isnan(out['hpatch']).any(), 'NaN in hpatch!'
    assert not np.isnan(out['scalars']).any(), 'NaN in scalars!'
    out_p = ROOT / 'preds' / f'tls_patches_{split}.npz'
    np.savez_compressed(out_p, **out)
    print(f"[{split}] saved {out_p.name} in {time.time() - t0:.1f}s | N={len(out['z'])} (FI={(out['is_se'] == 0).sum()}, SE={(out['is_se'] == 1).sum()}) | patches={out['patches'].shape} hpatch={out['hpatch'].shape} scalars={out['scalars'].shape} | y_cls+={out['y_cls'].sum()} has_loc={out['has_loc'].sum()}", flush=True)

def main_p10():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    labels = DATA / 'train/branch_references.csv'
    b = pd.read_csv(labels)
    b['TreeID'] = b.TreeID.astype(str)
    refs = {k: np.sort(g.Z.values.astype(np.float64)) for k, g in b.groupby('TreeID')}
    src = dict(zip(b.TreeID, b.source))
    all_ids = sorted((p.stem for p in (ROOT / 'cache2/train').glob('*.npz')))
    fold_map = W.folds_for(all_ids, src)
    build_split_p10('train', fold_map, refs, workers=args.workers)
    build_split_p10('test', {}, None, workers=args.workers)


# ==========================================================================
# Stage module: prep_patches_v15.py (p15)
# ==========================================================================

'Phase 2.1: Multi-Modal 5mm 2D + Continuous 3D + v14-Anchored 1D Patch Extractor for v15.\n\nGenerates strictly leak-free, 0%-intensity candidate patches anchored on clean v14 peaks:\n  - `preds/patches_v15_train_5f.npz`  (uses 5-fold OOF heatmaps)\n  - `preds/patches_v15_train_grp.npz` (uses Unseen-Group `_grp` OOF heatmaps)\n  - `preds/patches_v15_test.npz`      (uses test heatmaps)\n\nEach candidate carries:\n  - `p2d`: (9, 65, 18) float16 at DZ_STEP=0.005 m x 18 radial bins (`RHO_EDGES`)\n  - `p3d`: (256, 8)    float16 continuous 3D geometry around `stem_cyl_v4` centerline\n  - `p1d`: (12, 65)    float16 aligned `[v14, v5, g2, mv4, mv3, c3t, c3s]` + 5 `wood3d_prof` channels\n  - `S`:   (32,)       float32 shift-safe scalar features (`zr_bot=min(z/H, 0.70)`)\n\nUsage:\n  e:\\coda\\.venv\\Scripts\\python.exe src/prep_patches_v15.py\n'

os.environ['PYTHONWARNINGS'] = 'ignore'

DZ_STEP_p15 = 0.005

DZ_OFFS = np.arange(-(N_DZ // 2), N_DZ // 2 + 1, dtype=np.float64) * DZ_STEP_p15

RHO_EDGES_p15 = np.asarray(RHO_EDGES_p10, dtype=np.float64)

RHO_CENTERS = 0.5 * (RHO_EDGES_p15[:-1] + RHO_EDGES_p15[1:])

N_PTS = 256

FI_PLOTS = (1, 2, 3, 4, 6, 7)

SCALAR_COLS_V15 = ['h_v14', 'h_v5', 'h_g2', 'h_mv4', 'h_mv3', 'h_c3t', 'h_c3s', 'sharp_v14', 'sharp_mv4', 'sharp_v5', 'd_min_nb', 'h_rel_nb', 'd_prev_nb', 'd_next_nb', 'h_prev_nb', 'h_next_nb', 'zr_bot', 'dist_top_clip', 'is_se', 'w_in_wood', 'w_mid_wood', 'w_out_wood', 'w_az_cov', 'w_wood_rel', 'w_in_sph', 'w_in_wood_sharp', 'w_mid_wood_sharp', 'w_az_cov_sharp', 'w_rad_ratio', 'r_bark', 'pts_local_log', 'sec6_max']

def _subbin_z_p15(h: np.ndarray, zb: np.ndarray, pk: np.ndarray) -> np.ndarray:
    dz = float(zb[1] - zb[0])
    out = np.empty(len(pk), dtype=np.float64)
    for j, i in enumerate(pk):
        if 0 < i < len(h) - 1:
            a, b, c = (float(h[i - 1]), float(h[i]), float(h[i + 1]))
            den = a - 2.0 * b + c
            off = 0.5 * (a - c) / den if abs(den) > 1e-09 else 0.0
            out[j] = float(zb[i]) + float(np.clip(off, -0.45, 0.45)) * dz
        else:
            out[j] = float(zb[i])
    return out

def _bgsub_5mm(M: np.ndarray) -> np.ndarray:
    s_wide = uniform_filter1d(M, 25, axis=0, mode='nearest')
    s_mid = uniform_filter1d(M, 7, axis=0, mode='nearest')
    return np.maximum(M - (25.0 * s_wide - 7.0 * s_mid) / 18.0, 0.0).astype(np.float32)

def _sharp_at(arr: np.ndarray, zb: np.ndarray, zc: float, hw_m: float) -> float:
    i = int(np.clip(np.searchsorted(zb, zc), 0, len(zb) - 1))
    val = float(np.interp(zc, zb, arr))
    dz = float(zb[1] - zb[0])
    rad = max(1, int(round(hw_m / dz)))
    lo, hi = (max(0, i - rad), min(len(zb), i + rad + 1))
    return float(val - arr[lo:hi].mean())

def _extract_tree_worker(task):
    tid, base_split, is_se, fold_v, pl_v, sid_v, grp_v, H, zb, c_zg, c_cx, c_cy, sz, sr, w3d_zb, w3d_W, h_mv4, h_mv3, h_c3t, h_c3s, h_v14, h_v5, h_g2, gt = task
    hp = h_v14.astype(np.float32)
    if is_se:
        thr, dist_c, z_min_c = (0.08, 4, 0.35)
    else:
        thr, dist_c, z_min_c = (0.1, 6, 0.5)
    pk_all, _ = find_peaks(hp, height=thr, distance=dist_c)
    pzs_all = _subbin_z_p15(hp, zb, pk_all)
    keep = pzs_all >= z_min_c
    pk = pk_all[keep]
    pzs = pzs_all[keep]
    if len(pk) == 0:
        vb = np.flatnonzero(zb >= z_min_c)
        bi = int(vb[np.argmax(hp[vb])]) if len(vb) else int(np.argmax(hp))
        pk = np.array([bi], dtype=np.int64)
        pzs = np.array([float(zb[bi])], dtype=np.float64)
    las = laspy.read(str(DATA / base_split / 'laz' / f'{tid}.laz'))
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
    w_cols_idx = [0, 1, 2, 8, 10]
    zb0, zb1 = (float(zb[0]), float(zb[-1]))
    rho_w = np.sqrt(np.maximum(RHO_CENTERS, 0.0) / 0.25)[None, :]
    lo_idx = np.searchsorted(z, pzs - DZ_HALF, side='left')
    hi_idx = np.searchsorted(z, pzs + DZ_HALF, side='right')
    for j in range(n_cand):
        zc = float(pzs[j])
        i_bin = int(pk[j])
        h_v14_pk[j] = float(hp[i_bin])
        a, b = (int(lo_idx[j]), int(hi_idx[j]))
        dz_w = z[a:b] - zc
        rho_w_pts = rho_pts[a:b]
        dz_b = np.floor((dz_w + DZ_HALF) / DZ_STEP_p15).astype(np.int32)
        r_b = np.searchsorted(RHO_EDGES_p15, rho_w_pts, side='right') - 1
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
        fine_sharp = np.maximum(log1p_cnt - uniform_filter1d(log1p_cnt, 5, axis=0, mode='nearest'), 0.0)
        p2d[j, 0] = log1p_cnt
        p2d[j, 1] = bgsub_cnt
        p2d[j, 2] = az6_cov
        p2d[j, 3] = w3_sym
        p2d[j, 4] = opp_sym
        p2d[j, 5] = az18_cov
        p2d[j, 6] = sec_iso
        p2d[j, 7] = rad_out_cnt
        p2d[j, 8] = fine_sharp
        m3 = m2 & (rho_w_pts <= 0.7)
        idx3 = np.flatnonzero(m3)
        n_loc = len(idx3)
        if n_loc > 0:
            if n_loc > N_PTS:
                seed = zlib.crc32(f'{tid}_{j}_{base_split}'.encode()) & 4294967295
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
        z_grid = zc + DZ_OFFS
        in_bnd = ((z_grid >= zb0) & (z_grid <= zb1)).astype(np.float32)
        for hi_c, arr_h in enumerate((hp, h_v5, h_g2, h_mv4, h_mv3, h_c3t, h_c3s)):
            p1d[j, hi_c] = np.interp(z_grid, zb, arr_h) * in_bnd
        for ci, wc in enumerate(w_cols_idx):
            p1d[j, 7 + ci] = np.interp(z_grid, w3d_zb, w3d_W[:, wc])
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
        S_mat[j, 16] = float(min(zc / max(H, 1.0), 0.7))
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
            y_gt[j] = 1 if abs(dg) <= S.TOL + S.EPS else 0
            y_loc[j] = 1 if abs(dg) <= 0.1 + 1e-06 and hp[i_bin] >= 0.15 else 0
    meta = dict(k=np.array([tid] * n_cand), z=pzs.astype(np.float32), h_v14=h_v14_pk, is_se=np.full(n_cand, is_se, dtype=np.uint8), fold=np.full(n_cand, fold_v, dtype=np.int8), pl=np.full(n_cand, pl_v, dtype=np.int8), sid=np.full(n_cand, sid_v, dtype=np.int8), grp_fold=np.full(n_cand, grp_v, dtype=np.int8), y_gt=y_gt, d_gt=d_gt, y_loc_mask=y_loc)
    return (tid, p2d, p3d, p1d, S_mat, meta)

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

def build_split_p15(split_mode: str, refs, fold_map, grp_map):
    t0 = time.time()
    base_split = 'test' if split_mode == 'test' else 'train'
    c6_dir = ROOT / 'cache6' / base_split
    ids = sorted((p.stem for p in c6_dir.glob('*.npz') if src_of(p.stem) in ('FI', 'SE')))
    zb_map, H_map, sz_map, sr_map = ({}, {}, {}, {})
    for tid in ids:
        c6 = np.load(c6_dir / f'{tid}.npz')
        zb_map[tid] = c6['zb'].astype(np.float64)
        H_map[tid] = float(c6['H'])
        sz_map[tid] = c6['sz'].astype(np.float64)
        sr_map[tid] = c6['sr'].astype(np.float64)
    c4 = dict(np.load(ROOT / 'preds' / f'stem_cyl_v4_{base_split}.npz'))
    w3d = dict(np.load(ROOT / 'preds' / f'wood3d_prof_{base_split}.npz'))
    if split_mode == 'train_5f':
        mv4 = _load_hmap(ROOT / 'preds' / 'oof_mv2d_tls4_ms.npz', ids, zb_map)
        mv3 = _load_hmap(ROOT / 'preds' / 'oof_mv2d_tls3.npz', ids, zb_map)
        c3t = _load_hmap(ROOT / 'preds' / 'oof_cyl3d_tls1.npz', ids, zb_map)
        c3s = _load_hmap(ROOT / 'preds' / 'oof_cyl3d_se1.npz', ids, zb_map)
        fi14 = _load_hmap(ROOT / 'preds' / 'oof_fi_v14.npz', ids, zb_map)
        se14 = _load_hmap(ROOT / 'preds' / 'oof_se_v14.npz', ids, zb_map)
        v5 = _load_hmap(ROOT / 'preds' / 'oof_v5.npz', ids, zb_map)
        g2 = _load_hmap(ROOT / 'preds' / 'oof_mv2d_tls2_geo.npz', ids, zb_map)
    elif split_mode == 'train_grp':
        mv4 = _load_hmap(ROOT / 'preds' / 'oof_mv2d_tls4_ms_grp.npz', ids, zb_map)
        mv3 = _load_hmap(ROOT / 'preds' / 'oof_mv2d_tls3_grp.npz', ids, zb_map)
        c3t = _load_hmap(ROOT / 'preds' / 'oof_cyl3d_tls1_grp.npz', ids, zb_map)
        c3s = _load_hmap(ROOT / 'preds' / 'oof_cyl3d_se1_grp.npz', ids, zb_map)
        fi14 = _load_hmap(ROOT / 'preds' / 'oof_fi_v14_grp.npz', ids, zb_map)
        se14 = _load_hmap(ROOT / 'preds' / 'oof_se_v14_grp.npz', ids, zb_map)
        v5 = _load_hmap(ROOT / 'preds' / 'oof_v5.npz', ids, zb_map)
        g2 = _load_hmap(ROOT / 'preds' / 'oof_mv2d_tls2_geo.npz', ids, zb_map)
    else:
        mv4 = _load_hmap(ROOT / 'preds' / 'test_heat_mv2d_tls4_ms.npz', ids, zb_map)
        mv3 = _load_hmap(ROOT / 'preds' / 'test_heat_mv2d_tls3.npz', ids, zb_map)
        c3t = _load_hmap(ROOT / 'preds' / 'test_heat_cyl3d_tls1.npz', ids, zb_map)
        c3s = _load_hmap(ROOT / 'preds' / 'test_heat_cyl3d_se1.npz', ids, zb_map)
        fi14 = _load_hmap(ROOT / 'preds' / 'test_heat_fi_v14.npz', ids, zb_map)
        se14 = _load_hmap(ROOT / 'preds' / 'test_heat_se_v14.npz', ids, zb_map)
        v5 = _load_hmap(ROOT / 'preds' / 'test_heat_v5.npz', ids, zb_map)
        g2 = _load_hmap(ROOT / 'preds' / 'test_heat_mv2d_tls2_geo.npz', ids, zb_map)
    tasks = []
    for tid in ids:
        is_se = 1 if src_of(tid) == 'SE' else 0
        fold_v = int(fold_map[tid]) if base_split == 'train' else -1
        pl_v = FI_PLOTS.index(int(tid) // 100) if base_split == 'train' and (not is_se) else -1
        sid_v = SITES.index(tid.split('_')[0]) if base_split == 'train' and is_se else -1
        grp_v = int(grp_map[tid]) if base_split == 'train' else -1
        h_v14 = se14[tid] if is_se else fi14[tid]
        gt = refs[tid] if base_split == 'train' and tid in refs else None
        tasks.append((tid, base_split, is_se, fold_v, pl_v, sid_v, grp_v, H_map[tid], zb_map[tid], c4[f'{tid}_zg'].astype(np.float64), c4[f'{tid}_cx'].astype(np.float64), c4[f'{tid}_cy'].astype(np.float64), sz_map[tid], sr_map[tid], w3d[f'{tid}_zb'].astype(np.float64), w3d[f'{tid}_W'].astype(np.float32), mv4[tid], mv3[tid], c3t[tid], c3s[tid], h_v14, v5[tid], g2[tid], gt))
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
    for arr_nm in ('p2d', 'p3d', 'p1d', 'S', 'z', 'd_gt'):
        assert np.all(np.isfinite(out[arr_nm])), f'Non-finite values in {split_mode}/{arr_nm}'
    assert len(set(out['k'].tolist())) == len(ids), f'Missing trees in {split_mode}'
    if base_split == 'train':
        for src_nm, is_s in (('FI', 0), ('SE', 1)):
            ks_s = [tid for tid in ids if (1 if src_of(tid) == 'SE' else 0) == is_s]
            h5 = h12 = tot = 0
            for tid in ks_s:
                m = out['k'] == tid
                cz = out['z'][m]
                gt = refs[tid]
                md = np.min(np.abs(gt[:, None] - cz[None, :]), axis=1)
                h5 += int((md <= 0.05 + 1e-09).sum())
                h12 += int((md <= 0.12 + 1e-09).sum())
                tot += len(gt)
            nc = int((out['is_se'] == is_s).sum())
            print(f'  [{split_mode:9s}] {src_nm}: {len(ks_s)} trees, {nc} cands ({nc / len(ks_s):.1f}/tr) | recall @5cm={100 * h5 / tot:.2f}% @12cm={100 * h12 / tot:.2f}%', flush=True)
    else:
        print(f"  [{split_mode:9s}] {len(ids)} test trees, {len(out['z'])} cands", flush=True)
    out_p = ROOT / 'preds' / f'patches_v15_{split_mode}.npz'
    np.savez_compressed(out_p, **out)
    mb = out_p.stat().st_size / 1000000.0
    print(f'Saved {out_p} ({mb:.2f} MB) in {time.time() - t0:.1f}s', flush=True)
    return mb

def main_p15():
    G = E.grids()
    fold_map = G['fold']
    b = pd.read_csv(DATA / 'train' / 'branch_references.csv')
    b['TreeID'] = b['TreeID'].astype(str)
    refs = {k: np.sort(g['Z'].values) for k, g in b.groupby('TreeID')}
    tls_ids = sorted((k for k in G['g2'] if src_of(k) in ('FI', 'SE')))
    grp_splits = MV3.paired_grp_splits(tls_ids)
    grp_map = {k: f for f, ks in grp_splits.items() for k in ks}
    tot_mb = 0.0
    for sm in ('train_5f', 'train_grp', 'test'):
        tot_mb += build_split_p15(sm, refs, fold_map, grp_map)
    print(f'Total patches_v15_* disk size: {tot_mb:.2f} MB', flush=True)
    assert tot_mb < 350.0, f'patches_v15 total size {tot_mb:.2f} MB exceeds 350 MB limit!'

PP = SimpleNamespace(DZ_GRID=DZ_GRID, DZ_HALF=DZ_HALF, DZ_STEP=DZ_STEP_p10, HEAT_TAGS=HEAT_TAGS, NS=NS, N_DZ=N_DZ, N_RHO=N_RHO, RHO_EDGES=RHO_EDGES_p10, SCALAR_COLS=SCALAR_COLS, SITES=SITES, SZ=SZ, _bgsub=_bgsub, _process_tree=_process_tree, _safe_surface=_safe_surface, _subbin_z=_subbin_z_p10, _w6_stats=_w6_stats, build_split=build_split_p10, main=main_p10)
PP15 = SimpleNamespace(DZ_OFFS=DZ_OFFS, DZ_STEP=DZ_STEP_p15, FI_PLOTS=FI_PLOTS, N_PTS=N_PTS, RHO_CENTERS=RHO_CENTERS, RHO_EDGES=RHO_EDGES_p15, SCALAR_COLS_V15=SCALAR_COLS_V15, _bgsub_5mm=_bgsub_5mm, _extract_tree_worker=_extract_tree_worker, _load_hmap=_load_hmap, _sharp_at=_sharp_at, _subbin_z=_subbin_z_p15, build_split=build_split_p15, main=main_p15)

if __name__ == "__main__":
    if "--stage" not in sys.argv and ("-h" in sys.argv or "--help" in sys.argv):
        print("usage:", Path(sys.argv[0]).name, "--stage {v10,v15} [stage args...]")
        raise SystemExit(0)
    _ap = argparse.ArgumentParser(add_help=False)
    _ap.add_argument("--stage", choices=["v10", "v15"], required=True)
    _a, _rest = _ap.parse_known_args()
    sys.argv = [sys.argv[0], *_rest]
    if _a.stage == "v10":
        main_p10()
    elif _a.stage == "v15":
        main_p15()
