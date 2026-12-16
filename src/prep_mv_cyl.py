"""Multi-view, cylindrical, and branch-attachment 3D/2D feature cache extractors."""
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
from scipy.ndimage import uniform_filter1d
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
from stem_extract import SD


# ==========================================================================
# Stage module: prep_mv2d.py (pm1)
# ==========================================================================

'Phase 2.1: Multi-View 2D Orthogonal Side-Projection Cache (BranchPoseNet-inspired).\n\nProjects each tree around its upgraded smooth 3D centerline onto V=4 vertical planes\n(0, 45, 90, 135 deg), binning on exact 1-cm height zb x 48 symmetric horizontal offset bins u.\n\nGenerates cache_mv2d/{train,test}/<TreeID>.npz (compressed float16).\nUsage: python src/prep_mv2d.py [train|test|all]\n'

ANGLES_pm1 = np.array([0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0], dtype=np.float64)

POS_EDGES = np.array([0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2, 0.22, 0.24, 0.28, 0.32, 0.38, 0.45, 0.54, 0.65, 0.78, 0.92, 1.08, 1.25, 1.45, 1.75], dtype=np.float64)

U_EDGES_pm1 = np.concatenate([-POS_EDGES[:0:-1], POS_EDGES])

W_BINS = len(U_EDGES_pm1) - 1

def _hist2d_fast(hb, ub, nb):
    """Fast vectorized 2D histogram via bincount."""
    idx = hb * W_BINS + ub
    return np.bincount(idx, minlength=nb * W_BINS).astype(np.float32).reshape(nb, W_BINS)

def build_one_tree_pm1(args):
    split, tid, cyl_vals = args
    d2 = np.load(ROOT / 'cache2' / split / f'{tid}.npz')
    zb = d2['zb'].astype(np.float32)
    nb = len(zb)
    binw = float(zb[1] - zb[0])
    z0 = float(zb[0])
    H = float(d2['H'])
    src = SD.source_of(tid)
    las = laspy.read(str(DATA / split / 'laz' / f'{tid}.laz'))
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)
    if src == 'NO':
        cno = np.load(ROOT / 'cache_no' / split / f'{tid}.npz')
        zg, cx_s, cy_s = (cno['sz4'].astype(np.float64), cno['sx4'].astype(np.float64), cno['sy4'].astype(np.float64))
        rz, rr_s = (zg, cno['sr4'].astype(np.float64))
        cls = np.asarray(las.classification, dtype=np.uint8)
    else:
        zg, cx_s, cy_s, gz, d_c50 = cyl_vals
        rz, rr_s = (gz.astype(np.float64), 0.5 * d_c50.astype(np.float64))
        cls = None
    dx = x - np.interp(z, zg, cx_s)
    dy = y - np.interp(z, zg, cy_s)
    rad = np.hypot(dx, dy)
    r_stem = np.interp(z, rz, rr_s)
    in_r = rad < 2.15
    dx, dy, z, rad, r_stem = (dx[in_r], dy[in_r], z[in_r], rad[in_r], r_stem[in_r])
    if cls is not None:
        cls = cls[in_r]
    hb_all = np.clip(np.floor((z - z0) / binw).astype(np.int32), 0, nb - 1)
    n_ch = 6 if src == 'NO' else 4
    mv = np.zeros((4, n_ch, nb, W_BINS), dtype=np.float16)
    for vi, th in enumerate(ANGLES_pm1):
        ct, st = (float(np.cos(th)), float(np.sin(th)))
        u = dx * ct + dy * st
        v = np.abs(-dx * st + dy * ct)
        ub_all = np.digitize(u, U_EDGES_pm1) - 1
        valid_u = (ub_all >= 0) & (ub_all < W_BINS)
        if src != 'NO':
            m_wide = valid_u & (v < 1.0)
            m_thin = valid_u & (v < 0.25)
            m_br = valid_u & (v < 0.45) & (rad > r_stem + 0.015)
            C_thin = _hist2d_fast(hb_all[m_thin], ub_all[m_thin], nb)
            C_wide = _hist2d_fast(hb_all[m_wide], ub_all[m_wide], nb)
            C_br = _hist2d_fast(hb_all[m_br], ub_all[m_br], nb)
            loc_t = uniform_filter1d(C_thin, size=41, axis=0, mode='nearest') + 0.5
            mv[vi, 0] = np.log1p(C_thin).astype(np.float16)
            mv[vi, 1] = np.log1p(C_wide).astype(np.float16)
            mv[vi, 2] = np.clip(C_thin / loc_t, 0.0, 20.0).astype(np.float16)
            mv[vi, 3] = np.log1p(C_br).astype(np.float16)
        else:
            for ci, cval in enumerate((4, 6, 5)):
                mc = valid_u & (cls == cval)
                mc_thin = mc & (v < 0.4)
                mc_wide = mc & (v < 1.3)
                Ct = _hist2d_fast(hb_all[mc_thin], ub_all[mc_thin], nb)
                Cw = _hist2d_fast(hb_all[mc_wide], ub_all[mc_wide], nb)
                lt = uniform_filter1d(Ct, size=41, axis=0, mode='nearest') + 0.25
                lw = uniform_filter1d(Cw, size=41, axis=0, mode='nearest') + 0.25
                mv[vi, 2 * ci] = np.clip(Ct / lt, 0.0, 20.0).astype(np.float16)
                mv[vi, 2 * ci + 1] = np.clip(Cw / lw, 0.0, 20.0).astype(np.float16)
    out_p = ROOT / 'cache_mv2d' / split / f'{tid}.npz'
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, mv=mv, zb=zb, H=np.float32(H))
    return (tid, int(out_p.stat().st_size))

def build_split_pm1(mode: str):
    t0 = time.time()
    cyl = np.load(ROOT / 'preds' / f'stem_cyl_v2_{mode}.npz')
    tids = sorted((p.stem for p in (DATA / mode / 'laz').glob('*.laz')))
    tasks = []
    for tid in tids:
        if SD.source_of(tid) == 'NO':
            tasks.append((mode, tid, None))
        else:
            tasks.append((mode, tid, (cyl[f'{tid}_zg'], cyl[f'{tid}_cx'], cyl[f'{tid}_cy'], cyl[f'{tid}_gz'], cyl[f'{tid}_feats'][:, 0])))
    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    tot_b = 0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for _, sz in ex.map(build_one_tree_pm1, tasks, chunksize=4):
            tot_b += sz
    print(f'Built cache_mv2d/{mode}: {len(tids)} trees, {tot_b / (1024 * 1024):.1f} MB in {time.time() - t0:.1f}s', flush=True)

def main_pm1():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if mode in ('train', 'all'):
        build_split_pm1('train')
    if mode in ('test', 'all'):
        build_split_pm1('test')


# ==========================================================================
# Stage module: prep_mv2d_v2_geo.py (pm2g)
# ==========================================================================

'Phase 1 (v13): Pure-Geometry Multi-View 2D Side-Projection Cache for FI & SE (V=8 angles, Zero Intensity).\n\nProjects each FI/SE tree around its smooth C^2 3D centerline onto V=8 vertical planes\n(0, 22.5, ..., 157.5 deg) on exact 1-cm height zb x 48 symmetric horizontal offset bins u.\n\nChannels (4 pure-geometry ch/view):\n  log1p(C_thin), log1p(C_wide), C_thin/loc41, log1p(C_br)\n\nGenerates cache_mv2d_geo/{train,test}/<TreeID>.npz (compressed float16).\nUsage: python src/prep_mv2d_v2_geo.py [train|test|all]\n'

ANGLES_pm2g = np.linspace(0.0, np.pi, 8, endpoint=False, dtype=np.float64)

U_EDGES_pm2g = np.concatenate([-POS_EDGES[:0:-1], POS_EDGES])

def _hist2d_w(hb, ub, nb):
    idx = hb * W_BINS + ub
    return np.bincount(idx, minlength=nb * W_BINS).astype(np.float32).reshape(nb, W_BINS)

def build_one_tree_pm2g(args):
    split, tid, cyl_vals = args
    d2 = np.load(ROOT / 'cache2' / split / f'{tid}.npz')
    zb = d2['zb'].astype(np.float32)
    nb = len(zb)
    binw = float(zb[1] - zb[0])
    z0 = float(zb[0])
    H = float(d2['H'])
    las = laspy.read(str(DATA / split / 'laz' / f'{tid}.laz'))
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)
    zg, cx_s, cy_s, gz, d_c50 = cyl_vals
    dx = x - np.interp(z, zg, cx_s)
    dy = y - np.interp(z, zg, cy_s)
    rad = np.hypot(dx, dy)
    r_stem = np.interp(z, gz.astype(np.float64), 0.5 * d_c50.astype(np.float64))
    in_r = rad < 2.15
    dx, dy, z, rad, r_stem = (dx[in_r], dy[in_r], z[in_r], rad[in_r], r_stem[in_r])
    hb_all = np.clip(np.floor((z - z0) / binw).astype(np.int32), 0, nb - 1)
    mv = np.zeros((8, 4, nb, W_BINS), dtype=np.float16)
    for vi, th in enumerate(ANGLES_pm2g):
        ct, st = (float(np.cos(th)), float(np.sin(th)))
        u = dx * ct + dy * st
        v = np.abs(-dx * st + dy * ct)
        ub_all = np.digitize(u, U_EDGES_pm2g) - 1
        valid_u = (ub_all >= 0) & (ub_all < W_BINS)
        m_wide = valid_u & (v < 1.0)
        m_thin = valid_u & (v < 0.25)
        m_br = valid_u & (v < 0.45) & (rad > r_stem + 0.015)
        C_thin = _hist2d_w(hb_all[m_thin], ub_all[m_thin], nb)
        C_wide = _hist2d_w(hb_all[m_wide], ub_all[m_wide], nb)
        C_br = _hist2d_w(hb_all[m_br], ub_all[m_br], nb)
        loc_t = uniform_filter1d(C_thin, size=41, axis=0, mode='nearest') + 0.5
        mv[vi, 0] = np.log1p(C_thin).astype(np.float16)
        mv[vi, 1] = np.log1p(C_wide).astype(np.float16)
        mv[vi, 2] = np.clip(C_thin / loc_t, 0.0, 20.0).astype(np.float16)
        mv[vi, 3] = np.log1p(C_br).astype(np.float16)
    out_p = ROOT / 'cache_mv2d_geo' / split / f'{tid}.npz'
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, mv=mv, zb=zb, H=np.float32(H))
    return (tid, int(out_p.stat().st_size))

def build_split_pm2g(mode: str):
    t0 = time.time()
    cyl = np.load(ROOT / 'preds' / f'stem_cyl_v2_{mode}.npz')
    tids = sorted((p.stem for p in (DATA / mode / 'laz').glob('*.laz') if SD.source_of(p.stem) in ('FI', 'SE')))
    tasks = [(mode, tid, (cyl[f'{tid}_zg'], cyl[f'{tid}_cx'], cyl[f'{tid}_cy'], cyl[f'{tid}_gz'], cyl[f'{tid}_feats'][:, 0])) for tid in tids]
    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    tot_b = 0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for _, sz in ex.map(build_one_tree_pm2g, tasks, chunksize=4):
            tot_b += sz
    print(f'Built cache_mv2d_geo/{mode}: {len(tids)} trees, {tot_b / (1024 * 1024):.1f} MB in {time.time() - t0:.1f}s', flush=True)

def main_pm2g():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if mode in ('train', 'all'):
        build_split_pm2g('train')
    if mode in ('test', 'all'):
        build_split_pm2g('test')


# ==========================================================================
# Stage module: prep_mv2d_v3.py (pm3)
# ==========================================================================

os.environ['PYTHONWARNINGS'] = 'ignore'

ANGLES_DEG = (0.0, 30.0, 60.0, 90.0, 120.0, 150.0)

ANGLES_pm3 = np.radians(ANGLES_DEG)

U_EDGES_pm3 = U_EDGES_pm1

NU = len(U_EDGES_pm3) - 1

VOX_SIZE_pm3 = 0.025

KNN = 16

def _extract_tree_mv2d_v3(args):
    split, tid, zg, cx_s, cy_s = args
    c2 = np.load(ROOT / 'cache2' / split / f'{tid}.npz')
    zb = c2['zb'].astype(np.float32)
    H = float(c2['H'])
    L = len(zb)
    binw = float(zb[1] - zb[0])
    z0 = float(zb[0])
    las = laspy.read(str(DATA / split / 'laz' / f'{tid}.laz'))
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)
    zg = zg.astype(np.float64)
    cx_s = cx_s.astype(np.float64)
    cy_s = cy_s.astype(np.float64)
    dx = x - np.interp(z, zg, cx_s)
    dy = y - np.interp(z, zg, cy_s)
    r = np.hypot(dx, dy)
    iz = np.floor((z - (z0 - 0.5 * binw)) / binw).astype(np.int32)
    m_pt = (iz >= 0) & (iz < L) & (r <= 1.75)
    Pv = None
    if m_pt.sum() >= 16:
        P = np.column_stack([x[m_pt], y[m_pt], z[m_pt]])
        q = np.floor(P / VOX_SIZE_pm3).astype(np.int64)
        q -= q.min(axis=0, keepdims=True)
        keys = (q[:, 0] << 40) + (q[:, 1] << 20) + q[:, 2]
        ord_k = np.argsort(keys)
        ks = keys[ord_k]
        Ps = P[ord_k]
        _, idx, cnt = np.unique(ks, return_index=True, return_counts=True)
        Pv = np.add.reduceat(Ps, idx, axis=0) / cnt[:, None]
        if len(Pv) >= KNN:
            tree = cKDTree(Pv)
            _, nn = tree.query(Pv, k=KNN, workers=1)
            nbrs = Pv[nn]
            dP = nbrs - nbrs.mean(axis=1, keepdims=True)
            cov = np.einsum('nki,nkj->nij', dP, dP)
            evals, evecs = np.linalg.eigh(cov)
            evals = np.maximum(evals, 0.0)
            e0, e1, e2 = (evals[:, 0], evals[:, 1], evals[:, 2])
            v2 = evecs[:, :, 2]
            zv = Pv[:, 2]
            dx_v = Pv[:, 0] - np.interp(zv, zg, cx_s)
            dy_v = Pv[:, 1] - np.interp(zv, zg, cy_s)
            rv = np.hypot(dx_v, dy_v)
            lin_v = (e2 - e1) / (e2 + 1e-09)
            sph_v = e0 / (e2 + 1e-09)
            rad_v = np.abs(dx_v * v2[:, 0] + dy_v * v2[:, 1]) / (rv + 1e-06)
            pitch_v = 1.0 - np.abs(v2[:, 2])
            wood_v = lin_v * rad_v * (1.0 - sph_v)
            iz_v = np.floor((zv - (z0 - 0.5 * binw)) / binw).astype(np.int32)
            mv_v = (iz_v >= 0) & (iz_v < L)
        else:
            Pv = None
    V = len(ANGLES_pm3)
    mv = np.zeros((V, 5, L, NU), dtype=np.float16)
    n_cells = L * NU
    iz_p = iz[m_pt]
    dx_p, dy_p = (dx[m_pt], dy[m_pt])
    for vi, ang in enumerate(ANGLES_pm3):
        ca, sa = (float(np.cos(ang)), float(np.sin(ang)))
        u_p = dx_p * ca + dy_p * sa
        v_p = -dx_p * sa + dy_p * ca
        mp = (u_p >= U_EDGES_pm3[0]) & (u_p < U_EDGES_pm3[-1])
        pt_cnt = np.zeros((L, NU), dtype=np.float32)
        depth_std = np.zeros((L, NU), dtype=np.float32)
        if mp.any():
            iu = np.clip(np.searchsorted(U_EDGES_pm3, u_p[mp], side='right') - 1, 0, NU - 1)
            fl = iz_p[mp] * NU + iu
            cnt_f = np.bincount(fl, minlength=n_cells).astype(np.float64)
            s1 = np.bincount(fl, weights=v_p[mp], minlength=n_cells)
            s2 = np.bincount(fl, weights=v_p[mp] * v_p[mp], minlength=n_cells)
            den = np.maximum(cnt_f, 1.0)
            var = np.where(cnt_f >= 2.0, np.maximum(s2 / den - (s1 / den) ** 2, 0.0), 0.0)
            pt_cnt = cnt_f.astype(np.float32).reshape(L, NU)
            depth_std = np.sqrt(var).astype(np.float32).reshape(L, NU)
        lp = np.log1p(pt_cnt)
        bg = uniform_filter1d(lp.mean(axis=1, keepdims=True), size=41, axis=0, mode='nearest')
        norm_log_pt = np.where(pt_cnt > 0, lp / np.maximum(bg, 0.1), 0.0).astype(np.float32)
        mean_w = np.zeros((L, NU), dtype=np.float32)
        mean_s = np.zeros((L, NU), dtype=np.float32)
        mean_p = np.zeros((L, NU), dtype=np.float32)
        if Pv is not None and mv_v.any():
            uv = dx_v[mv_v] * ca + dy_v[mv_v] * sa
            muv = (uv >= U_EDGES_pm3[0]) & (uv < U_EDGES_pm3[-1])
            if muv.any():
                idx_m = np.flatnonzero(mv_v)[muv]
                iuv = np.clip(np.searchsorted(U_EDGES_pm3, uv[muv], side='right') - 1, 0, NU - 1)
                fv = iz_v[idx_m] * NU + iuv
                vc = np.maximum(np.bincount(fv, minlength=n_cells).astype(np.float32), 1.0)
                mean_w = (np.bincount(fv, weights=wood_v[idx_m], minlength=n_cells) / vc).astype(np.float32).reshape(L, NU)
                mean_s = (np.bincount(fv, weights=sph_v[idx_m], minlength=n_cells) / vc).astype(np.float32).reshape(L, NU)
                mean_p = (np.bincount(fv, weights=pitch_v[idx_m], minlength=n_cells) / vc).astype(np.float32).reshape(L, NU)
        mv[vi, 0] = norm_log_pt.astype(np.float16)
        mv[vi, 1] = depth_std.astype(np.float16)
        mv[vi, 2] = mean_w.astype(np.float16)
        mv[vi, 3] = mean_s.astype(np.float16)
        mv[vi, 4] = mean_p.astype(np.float16)
    out_dir = ROOT / 'cache_mv2d_v3' / split
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f'{tid}.npz', mv=mv, zb=zb, H=np.float32(H))
    return tid

def extract_split_pm3(split: str):
    t0 = time.time()
    cyl4 = np.load(ROOT / 'preds' / f'stem_cyl_v4_{split}.npz')
    tids = sorted((p.stem for p in (ROOT / 'cache2' / split).glob('*.npz') if SD.source_of(p.stem) in ('FI', 'SE')))
    tasks = [(split, tid, cyl4[f'{tid}_zg'], cyl4[f'{tid}_cx'], cyl4[f'{tid}_cy']) for tid in tids]
    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        list(ex.map(_extract_tree_mv2d_v3, tasks, chunksize=2))
    cache_sz = sum((f.stat().st_size for f in (ROOT / 'cache_mv2d_v3' / split).glob('*.npz'))) / 1000000.0
    print(f'Saved {split}: {len(tids)} mv2d_v3 ({cache_sz:.1f} MB) in {time.time() - t0:.1f}s', flush=True)

def main_pm3():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if mode in ('train', 'all'):
        extract_split_pm3('train')
    if mode in ('test', 'all'):
        extract_split_pm3('test')
    tot_gb = sum((f.stat().st_size for f in ROOT.rglob('*') if f.is_file())) / 1024 ** 3
    print(f'Total workspace disk usage: {tot_gb:.3f} GB', flush=True)
    assert tot_gb < 11.5, f'Disk budget exceeded: {tot_gb:.3f} GB'


# ==========================================================================
# Stage module: prep_mv2d_v4.py (pm4)
# ==========================================================================

'Phase 1B (v17): FI-Specialist Bark-Attachment Multi-View 2D Extractor (`prep_mv2d_v4.py`).\n\nExtracts 100% geometric (0% intensity), 7-channel 6-view 2D cylindrical projections on\ncentered 1-cm height slices `zb` using refreshed `stem_cyl_v4` centerlines + bark radius:\n  Ch 0: norm_log_pt (raw point counts / 41-cm mean)\n  Ch 1: depth_std (out-of-plane v spread)\n  Ch 2: mean_wood (2.2 cm voxel PCA wood score)\n  Ch 3: mean_sph (2.2 cm voxel PCA sphericity)\n  Ch 4: mean_pitch (2.2 cm voxel horizontal pitch)\n  Ch 5: attach_vote_mv (woody branch voxels back-projected along ray onto z_attach)\n  Ch 6: signed_slope_mv (radially outward signed slope [-1.25, +1.25])\n\nSaves temporary `cache_mv2d_v4/{train,test}/{tid}.npz` (`mv` (6, 7, L, 48) float16, `zb`, `H`).\n\nUsage:\n  e:\\coda\\.venv\\Scripts\\python.exe src/prep_mv2d_v4.py\n'

os.environ['PYTHONWARNINGS'] = 'ignore'

ANGLES_pm4 = np.radians(ANGLES_DEG)

U_EDGES_pm4 = U_EDGES_pm1

VOX_SIZE_pm4 = 0.022

def _extract_tree_mv2d_v4(args):
    split, tid, zg, cx_s, cy_s, gz, c50_g = args
    c2 = np.load(ROOT / 'cache2' / split / f'{tid}.npz')
    zb = c2['zb'].astype(np.float32)
    H = float(c2['H'])
    L = len(zb)
    binw = float(zb[1] - zb[0])
    z0 = float(zb[0])
    las = laspy.read(str(DATA / split / 'laz' / f'{tid}.laz'))
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)
    zg = zg.astype(np.float64)
    cx_s = cx_s.astype(np.float64)
    cy_s = cy_s.astype(np.float64)
    gz = gz.astype(np.float64)
    r_stem_g = 0.5 * c50_g.astype(np.float64)
    dx = x - np.interp(z, zg, cx_s)
    dy = y - np.interp(z, zg, cy_s)
    r = np.hypot(dx, dy)
    iz = np.floor((z - (z0 - 0.5 * binw)) / binw).astype(np.int32)
    m_pt = (iz >= 0) & (iz < L) & (r <= 1.75)
    Pv = None
    dx_v = dy_v = iz_v = mv_v = None
    wood_v = sph_v = pitch_v = slope_v = None
    m_att = iz_att = w_att = None
    if m_pt.sum() >= 16:
        P = np.column_stack([x[m_pt], y[m_pt], z[m_pt]])
        q = np.floor(P / VOX_SIZE_pm4).astype(np.int64)
        q -= q.min(axis=0, keepdims=True)
        keys = (q[:, 0] << 40) + (q[:, 1] << 20) + q[:, 2]
        ord_k = np.argsort(keys)
        ks = keys[ord_k]
        Ps = P[ord_k]
        _, idx, cnt = np.unique(ks, return_index=True, return_counts=True)
        Pv = np.add.reduceat(Ps, idx, axis=0) / cnt[:, None]
        if len(Pv) >= KNN:
            tree = cKDTree(Pv)
            _, nn = tree.query(Pv, k=KNN, workers=1)
            nbrs = Pv[nn]
            dP = nbrs - nbrs.mean(axis=1, keepdims=True)
            cov = np.einsum('nki,nkj->nij', dP, dP)
            evals, evecs = np.linalg.eigh(cov)
            evals = np.maximum(evals, 0.0)
            e0, e1, e2 = (evals[:, 0], evals[:, 1], evals[:, 2])
            v2 = evecs[:, :, 2]
            zv = Pv[:, 2]
            dx_v = Pv[:, 0] - np.interp(zv, zg, cx_s)
            dy_v = Pv[:, 1] - np.interp(zv, zg, cy_s)
            rv = np.hypot(dx_v, dy_v)
            drv = rv - np.interp(zv, gz, r_stem_g)
            lin_v = (e2 - e1) / (e2 + 1e-09)
            sph_v = e0 / (e2 + 1e-09)
            dot = dx_v * v2[:, 0] + dy_v * v2[:, 1]
            sgn = np.where(dot >= 0.0, 1.0, -1.0)
            vz_out = v2[:, 2] * sgn
            rad_v = np.abs(dot) / (rv + 1e-06)
            pitch_v = 1.0 - np.abs(v2[:, 2])
            wood_v = lin_v * rad_v * (1.0 - sph_v)
            slope_v = np.clip(vz_out / np.maximum(rad_v, 0.35), -1.25, 1.25)
            iz_v = np.floor((zv - (z0 - 0.5 * binw)) / binw).astype(np.int32)
            mv_v = (iz_v >= 0) & (iz_v < L)
            z_att = zv - slope_v * drv
            iz_att = np.floor((z_att - (z0 - 0.5 * binw)) / binw).astype(np.int32)
            m_att = (iz_att >= 0) & (iz_att < L) & (drv >= 0.025) & (drv < 1.15) & (lin_v > 0.35) & (rad_v > 0.35) & (sph_v < 0.28)
            w_att = (lin_v * rad_v * (1.0 - sph_v) * np.exp(-np.maximum(drv, 0.0) / 0.55)).astype(np.float64)
        else:
            Pv = None
    V = len(ANGLES_pm4)
    mv = np.zeros((V, 7, L, NU), dtype=np.float16)
    n_cells = L * NU
    iz_p = iz[m_pt]
    dx_p, dy_p = (dx[m_pt], dy[m_pt])
    for vi, ang in enumerate(ANGLES_pm4):
        ca, sa = (float(np.cos(ang)), float(np.sin(ang)))
        u_p = dx_p * ca + dy_p * sa
        v_p = -dx_p * sa + dy_p * ca
        mp = (u_p >= U_EDGES_pm4[0]) & (u_p < U_EDGES_pm4[-1])
        pt_cnt = np.zeros((L, NU), dtype=np.float32)
        depth_std = np.zeros((L, NU), dtype=np.float32)
        if mp.any():
            iu = np.clip(np.searchsorted(U_EDGES_pm4, u_p[mp], side='right') - 1, 0, NU - 1)
            fl = iz_p[mp] * NU + iu
            cnt_f = np.bincount(fl, minlength=n_cells).astype(np.float64)
            s1 = np.bincount(fl, weights=v_p[mp], minlength=n_cells)
            s2 = np.bincount(fl, weights=v_p[mp] * v_p[mp], minlength=n_cells)
            den = np.maximum(cnt_f, 1.0)
            var = np.where(cnt_f >= 2.0, np.maximum(s2 / den - (s1 / den) ** 2, 0.0), 0.0)
            pt_cnt = cnt_f.astype(np.float32).reshape(L, NU)
            depth_std = np.sqrt(var).astype(np.float32).reshape(L, NU)
        lp = np.log1p(pt_cnt)
        bg = uniform_filter1d(lp.mean(axis=1, keepdims=True), size=41, axis=0, mode='nearest')
        norm_log_pt = np.where(pt_cnt > 0, lp / np.maximum(bg, 0.1), 0.0).astype(np.float32)
        mean_w = np.zeros((L, NU), dtype=np.float32)
        mean_s = np.zeros((L, NU), dtype=np.float32)
        mean_p = np.zeros((L, NU), dtype=np.float32)
        mean_sl = np.zeros((L, NU), dtype=np.float32)
        if Pv is not None and mv_v.any():
            uv = dx_v[mv_v] * ca + dy_v[mv_v] * sa
            muv = (uv >= U_EDGES_pm4[0]) & (uv < U_EDGES_pm4[-1])
            if muv.any():
                idx_m = np.flatnonzero(mv_v)[muv]
                iuv = np.clip(np.searchsorted(U_EDGES_pm4, uv[muv], side='right') - 1, 0, NU - 1)
                fv = iz_v[idx_m] * NU + iuv
                vc = np.maximum(np.bincount(fv, minlength=n_cells).astype(np.float32), 1.0)
                mean_w = (np.bincount(fv, weights=wood_v[idx_m], minlength=n_cells) / vc).astype(np.float32).reshape(L, NU)
                mean_s = (np.bincount(fv, weights=sph_v[idx_m], minlength=n_cells) / vc).astype(np.float32).reshape(L, NU)
                mean_p = (np.bincount(fv, weights=pitch_v[idx_m], minlength=n_cells) / vc).astype(np.float32).reshape(L, NU)
                mean_sl = np.clip((np.bincount(fv, weights=slope_v[idx_m], minlength=n_cells) / vc).astype(np.float32).reshape(L, NU), -1.25, 1.25)
        att_mv = np.zeros((L, NU), dtype=np.float32)
        if Pv is not None and m_att.any():
            ua = dx_v[m_att] * ca + dy_v[m_att] * sa
            mua = (ua >= U_EDGES_pm4[0]) & (ua < U_EDGES_pm4[-1])
            if mua.any():
                idx_a = np.flatnonzero(m_att)[mua]
                iua = np.clip(np.searchsorted(U_EDGES_pm4, ua[mua], side='right') - 1, 0, NU - 1)
                fa = iz_att[idx_a] * NU + iua
                att_raw = np.bincount(fa, weights=w_att[idx_a], minlength=n_cells).astype(np.float32).reshape(L, NU)
                lp_a = np.log1p(att_raw)
                bg_a = uniform_filter1d(lp_a.mean(axis=1, keepdims=True), size=41, axis=0, mode='nearest')
                att_mv = (lp_a - bg_a).astype(np.float32)
        mv[vi, 0] = norm_log_pt.astype(np.float16)
        mv[vi, 1] = depth_std.astype(np.float16)
        mv[vi, 2] = mean_w.astype(np.float16)
        mv[vi, 3] = mean_s.astype(np.float16)
        mv[vi, 4] = mean_p.astype(np.float16)
        mv[vi, 5] = att_mv.astype(np.float16)
        mv[vi, 6] = mean_sl.astype(np.float16)
    out_dir = ROOT / 'cache_mv2d_v4' / split
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f'{tid}.npz', mv=mv, zb=zb, H=np.float32(H))
    return tid

def extract_split_pm4(split: str):
    t0 = time.time()
    cyl4 = np.load(ROOT / 'preds' / f'stem_cyl_v4_{split}.npz')
    tids = sorted((p.stem for p in (ROOT / 'cache2' / split).glob('*.npz') if SD.source_of(p.stem) in ('FI', 'SE')))
    tasks = [(split, tid, cyl4[f'{tid}_zg'], cyl4[f'{tid}_cx'], cyl4[f'{tid}_cy'], cyl4[f'{tid}_gz'], cyl4[f'{tid}_feats'][:, 0]) for tid in tids]
    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        list(ex.map(_extract_tree_mv2d_v4, tasks, chunksize=2))
    cache_sz = sum((f.stat().st_size for f in (ROOT / 'cache_mv2d_v4' / split).glob('*.npz'))) / 1000000.0
    print(f'Saved {split}: {len(tids)} mv2d_v4 ({cache_sz:.1f} MB) in {time.time() - t0:.1f}s', flush=True)

def main_pm4():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if mode in ('train', 'all'):
        extract_split_pm4('train')
    if mode in ('test', 'all'):
        extract_split_pm4('test')
    tot_gb = sum((f.stat().st_size for f in ROOT.rglob('*') if f.is_file())) / 1024 ** 3
    print(f'Total workspace disk usage: {tot_gb:.3f} GB', flush=True)
    assert tot_gb < 11.5, f'Disk budget exceeded: {tot_gb:.3f} GB'


# ==========================================================================
# Stage module: prep_cyl3d.py (pc3)
# ==========================================================================

os.environ['PYTHONWARNINGS'] = 'ignore'

DR_EDGES = np.array([-0.1, 0.03, 0.08, 0.16, 0.28, 0.45, 0.68, 0.95, 1.25], dtype=np.float64)

NR = len(DR_EDGES) - 1

NAZ = 24

VOX_SIZE_pc3 = 0.025

def _extract_tree_cyl3d(args):
    split, tid, zg, cx_s, cy_s, gz, c50_g = args
    c2 = np.load(ROOT / 'cache2' / split / f'{tid}.npz')
    zb = c2['zb'].astype(np.float32)
    H = float(c2['H'])
    L = len(zb)
    binw = float(zb[1] - zb[0])
    z0 = float(zb[0])
    las = laspy.read(str(DATA / split / 'laz' / f'{tid}.laz'))
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)
    zg = zg.astype(np.float64)
    cx_s = cx_s.astype(np.float64)
    cy_s = cy_s.astype(np.float64)
    gz = gz.astype(np.float64)
    r_stem_g = 0.5 * c50_g.astype(np.float64)
    cx_pts = np.interp(z, zg, cx_s)
    cy_pts = np.interp(z, zg, cy_s)
    dx = x - cx_pts
    dy = y - cy_pts
    r = np.hypot(dx, dy)
    r_stem = np.interp(z, gz, r_stem_g)
    dr = r - r_stem
    iz = np.floor((z - (z0 - 0.5 * binw)) / binw).astype(np.int32)
    valid_h = (iz >= 0) & (iz < L)
    m_pt = valid_h & (dr >= DR_EDGES[0]) & (dr < DR_EDGES[-1])
    pt_cnt = np.zeros((L, NR, NAZ), dtype=np.float32)
    if m_pt.any():
        ir = np.searchsorted(DR_EDGES, dr[m_pt], side='right') - 1
        ir = np.clip(ir, 0, NR - 1)
        ang = np.arctan2(dy[m_pt], dx[m_pt])
        ia = np.floor((ang + np.pi) / (2.0 * np.pi) * NAZ).astype(np.int32) % NAZ
        flat = (iz[m_pt] * NR + ir) * NAZ + ia
        pt_cnt = np.bincount(flat, minlength=L * NR * NAZ).astype(np.float32).reshape(L, NR, NAZ)
    lp = np.log1p(pt_cnt)
    bg_pt = uniform_filter1d(lp.mean(axis=(1, 2), keepdims=True), size=41, axis=0, mode='nearest')
    norm_log_pt = lp - bg_pt
    m_pca = valid_h & (r < 1.35)
    vox_cnt = np.zeros((L, NR, NAZ), dtype=np.float32)
    sum_lin = np.zeros((L, NR, NAZ), dtype=np.float32)
    sum_rad = np.zeros((L, NR, NAZ), dtype=np.float32)
    sum_sph = np.zeros((L, NR, NAZ), dtype=np.float32)
    sum_wood = np.zeros((L, NR, NAZ), dtype=np.float32)
    sum_pitch = np.zeros((L, NR, NAZ), dtype=np.float32)
    if m_pca.sum() >= 16:
        P = np.column_stack([x[m_pca], y[m_pca], z[m_pca]])
        q = np.floor(P / VOX_SIZE_pc3).astype(np.int64)
        q -= q.min(axis=0, keepdims=True)
        keys = (q[:, 0] << 40) + (q[:, 1] << 20) + q[:, 2]
        ord_k = np.argsort(keys)
        ks = keys[ord_k]
        Ps = P[ord_k]
        _, idx, cnt = np.unique(ks, return_index=True, return_counts=True)
        Pv = np.add.reduceat(Ps, idx, axis=0) / cnt[:, None]
        if len(Pv) >= KNN:
            tree = cKDTree(Pv)
            _, nn = tree.query(Pv, k=KNN, workers=1)
            nbrs = Pv[nn]
            dP = nbrs - nbrs.mean(axis=1, keepdims=True)
            cov = np.einsum('nki,nkj->nij', dP, dP)
            evals, evecs = np.linalg.eigh(cov)
            evals = np.maximum(evals, 0.0)
            e0, e1, e2 = (evals[:, 0], evals[:, 1], evals[:, 2])
            v2 = evecs[:, :, 2]
            zv = Pv[:, 2]
            cx_v = np.interp(zv, zg, cx_s)
            cy_v = np.interp(zv, zg, cy_s)
            dx_v = Pv[:, 0] - cx_v
            dy_v = Pv[:, 1] - cy_v
            rv = np.hypot(dx_v, dy_v)
            drv = rv - np.interp(zv, gz, r_stem_g)
            lin = (e2 - e1) / (e2 + 1e-09)
            sph = e0 / (e2 + 1e-09)
            rad_align = np.abs(dx_v * v2[:, 0] + dy_v * v2[:, 1]) / (rv + 1e-06)
            pitch_h = 1.0 - np.abs(v2[:, 2])
            wood_score = lin * rad_align * (1.0 - sph)
            iz_v = np.floor((zv - (z0 - 0.5 * binw)) / binw).astype(np.int32)
            mv = (iz_v >= 0) & (iz_v < L) & (drv >= DR_EDGES[0]) & (drv < DR_EDGES[-1])
            if mv.any():
                ir_v = np.clip(np.searchsorted(DR_EDGES, drv[mv], side='right') - 1, 0, NR - 1)
                ia_v = np.floor((np.arctan2(dy_v[mv], dx_v[mv]) + np.pi) / (2.0 * np.pi) * NAZ).astype(np.int32) % NAZ
                fv = (iz_v[mv] * NR + ir_v) * NAZ + ia_v
                nn_tot = L * NR * NAZ
                vox_cnt = np.bincount(fv, minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)
                sum_lin = np.bincount(fv, weights=lin[mv], minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)
                sum_rad = np.bincount(fv, weights=rad_align[mv], minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)
                sum_sph = np.bincount(fv, weights=sph[mv], minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)
                sum_wood = np.bincount(fv, weights=wood_score[mv], minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)
                sum_pitch = np.bincount(fv, weights=pitch_h[mv], minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)
    denom = np.maximum(vox_cnt, 1.0)
    mean_lin = sum_lin / denom
    mean_rad = sum_rad / denom
    mean_sph = sum_sph / denom
    mean_wood = sum_wood / denom
    mean_pitch = sum_pitch / denom
    log_vox = np.log1p(vox_cnt)
    cyl = np.stack([norm_log_pt, log_vox, mean_lin, mean_rad, mean_sph, mean_wood, mean_pitch], axis=0).astype(np.float16)

    def _ring_mean(sum_arr, r_lo, r_hi):
        s = sum_arr[:, r_lo:r_hi, :].sum(axis=(1, 2))
        c = np.maximum(vox_cnt[:, r_lo:r_hi, :].sum(axis=(1, 2)), 1.0)
        return (s / c).astype(np.float32)
    w_in_wood = _ring_mean(sum_wood, 1, 3)
    w_mid_wood = _ring_mean(sum_wood, 3, 5)
    w_out_wood = _ring_mean(sum_wood, 5, 8)
    w_in_lin = _ring_mean(sum_lin, 1, 3)
    w_mid_lin = _ring_mean(sum_lin, 3, 5)
    w_in_sph = _ring_mean(sum_sph, 1, 3)
    w_in_rad = _ring_mean(sum_rad, 1, 3)
    w_in_pitch = _ring_mean(sum_pitch, 1, 3)
    bz_sum_w = sum_wood[:, 1:5, :].sum(axis=1)
    bz_cnt = vox_cnt[:, 1:5, :].sum(axis=1)
    bz_mean_w = bz_sum_w / np.maximum(bz_cnt, 1.0)
    has_vox = bz_cnt > 0
    w_az_cov = ((has_vox & (bz_mean_w > 0.25)).sum(axis=1) / float(NAZ)).astype(np.float32)
    w_wood_std = bz_mean_w.std(axis=1).astype(np.float32)
    w_in_mid = w_in_wood + w_mid_wood
    w_wood_rel = (w_in_mid - uniform_filter1d(w_in_mid, size=41, axis=0, mode='nearest')).astype(np.float32)
    bz_lv = np.log1p(bz_cnt.sum(axis=1)).astype(np.float32)
    w_vox_rel = (bz_lv - uniform_filter1d(bz_lv, size=41, axis=0, mode='nearest')).astype(np.float32)
    W = np.column_stack([w_in_wood, w_mid_wood, w_out_wood, w_in_lin, w_mid_lin, w_in_sph, w_in_rad, w_in_pitch, w_az_cov, w_wood_std, w_wood_rel, w_vox_rel]).astype(np.float32)
    out_dir = ROOT / 'cache_cyl3d' / split
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f'{tid}.npz', cyl=cyl, zb=zb, H=np.float32(H))
    return (tid, zb, W)

def extract_split_pc3(split: str):
    t0 = time.time()
    cyl4 = np.load(ROOT / 'preds' / f'stem_cyl_v4_{split}.npz')
    tids = sorted((p.stem for p in (ROOT / 'cache2' / split).glob('*.npz') if SD.source_of(p.stem) in ('FI', 'SE')))
    tasks = [(split, tid, cyl4[f'{tid}_zg'], cyl4[f'{tid}_cx'], cyl4[f'{tid}_cy'], cyl4[f'{tid}_gz'], cyl4[f'{tid}_feats'][:, 0]) for tid in tids]
    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    prof = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for tid, zb, W in ex.map(_extract_tree_cyl3d, tasks, chunksize=2):
            prof[f'{tid}_zb'] = zb
            prof[f'{tid}_W'] = W
    out_p = ROOT / 'preds' / f'wood3d_prof_{split}.npz'
    np.savez_compressed(out_p, **prof)
    cache_sz = sum((f.stat().st_size for f in (ROOT / 'cache_cyl3d' / split).glob('*.npz'))) / 1000000.0
    print(f'Saved {split}: {len(tids)} cyl3d ({cache_sz:.1f} MB) + {out_p} in {time.time() - t0:.1f}s', flush=True)

def main_pc3():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if mode in ('train', 'all'):
        extract_split_pc3('train')
    if mode in ('test', 'all'):
        extract_split_pc3('test')
    tot_gb = sum((f.stat().st_size for f in ROOT.rglob('*') if f.is_file())) / 1024 ** 3
    print(f'Total workspace disk usage: {tot_gb:.3f} GB', flush=True)
    assert tot_gb < 11.5, f'Disk budget exceeded: {tot_gb:.3f} GB'


# ==========================================================================
# Stage module: prep_attach3d.py (pa3)
# ==========================================================================

'Phase 1 (v17): 3D Branch-Ray Bark-Attachment Tensor & Compact Profile Extractor.\n\nExtracts 100% geometric (0% intensity) 3D cylindrical tensors on 1-cm height slices\ncentered on refreshed `stem_cyl_v4` centerlines + bark radii:\n  Channels 0..6: pure-geo cylindrical structure-tensor channels (matching `prep_cyl3d.py`,\n                 upgraded to VOX_SIZE=0.022 m for sharper branch isolation)\n  Channel 7 (`attach_vote_2d`): woody branch voxels back-projected along their radially\n                 outward principal eigenvector `v2_out` onto bark height `z_attach = z - slope * dr`\n  Channel 8 (`signed_slope`): radially outward branch slope `clip(vz_out / max(vr_out, 0.35), -1.25, 1.25)`\n  Channel 9 (`bark_bump_dr`): near-bark collar point radial protrusion (`dr in [-0.04, 0.10]`)\n                 relative to 41-cm vertical moving baseline (detects dead stubs on bare trunks)\n\nOutputs:\n  - Temporary `cache_attach3d/{train,test}/{tid}.npz` (`cyl` (10, L, 8, 24) float16, `zb`, `H`)\n  - Compact permanent `preds/attach_prof_{train,test}.npz` (`{tid}_zb`, `{tid}_A` (L, 18) float32)\n\nUsage:\n  e:\\coda\\.venv\\Scripts\\python.exe src/prep_attach3d.py\n'

os.environ['PYTHONWARNINGS'] = 'ignore'

VOX_SIZE_pa3 = 0.022

ATT_BANDS = np.array([0.03, 0.1, 0.28, 0.68, 1.15], dtype=np.float64)

def _extract_tree_attach3d(args):
    split, tid, zg, cx_s, cy_s, gz, c50_g = args
    c2 = np.load(ROOT / 'cache2' / split / f'{tid}.npz')
    zb = c2['zb'].astype(np.float32)
    H = float(c2['H'])
    L = len(zb)
    binw = float(zb[1] - zb[0])
    z0 = float(zb[0])
    las = laspy.read(str(DATA / split / 'laz' / f'{tid}.laz'))
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)
    zg = zg.astype(np.float64)
    cx_s = cx_s.astype(np.float64)
    cy_s = cy_s.astype(np.float64)
    gz = gz.astype(np.float64)
    r_stem_g = 0.5 * c50_g.astype(np.float64)
    dx = x - np.interp(z, zg, cx_s)
    dy = y - np.interp(z, zg, cy_s)
    r = np.hypot(dx, dy)
    dr = r - np.interp(z, gz, r_stem_g)
    iz = np.floor((z - (z0 - 0.5 * binw)) / binw).astype(np.int32)
    valid_h = (iz >= 0) & (iz < L)
    nn_tot = L * NR * NAZ
    m_pt = valid_h & (dr >= DR_EDGES[0]) & (dr < DR_EDGES[-1])
    pt_cnt = np.zeros((L, NR, NAZ), dtype=np.float32)
    if m_pt.any():
        ir = np.clip(np.searchsorted(DR_EDGES, dr[m_pt], side='right') - 1, 0, NR - 1)
        ang = np.arctan2(dy[m_pt], dx[m_pt])
        ia = np.floor((ang + np.pi) / (2.0 * np.pi) * NAZ).astype(np.int32) % NAZ
        flat = (iz[m_pt] * NR + ir) * NAZ + ia
        pt_cnt = np.bincount(flat, minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)
    lp = np.log1p(pt_cnt)
    bg_pt = uniform_filter1d(lp.mean(axis=(1, 2), keepdims=True), size=41, axis=0, mode='nearest')
    norm_log_pt = lp - bg_pt
    bark_ch = np.zeros((L, NR, NAZ), dtype=np.float32)
    stub_prof = np.zeros((L, 3), dtype=np.float32)
    m_bark = valid_h & (dr >= -0.04) & (dr < 0.1)
    if m_bark.any():
        iz_b = iz[m_bark]
        dr_b = dr[m_bark]
        ang_b = np.arctan2(dy[m_bark], dx[m_bark])
        ia_b = np.floor((ang_b + np.pi) / (2.0 * np.pi) * NAZ).astype(np.int32) % NAZ
        fb = iz_b * NAZ + ia_b
        bc_ia = np.bincount(fb, minlength=L * NAZ).astype(np.float64).reshape(L, NAZ)
        bs_ia = np.bincount(fb, weights=dr_b, minlength=L * NAZ).astype(np.float64).reshape(L, NAZ)
        bmax_ia = np.full(L * NAZ, -0.04, dtype=np.float64)
        np.maximum.at(bmax_ia, fb, dr_b)
        bmax_ia = bmax_ia.reshape(L, NAZ)
        s_z = uniform_filter1d(bs_ia.sum(axis=1), size=41, axis=0, mode='nearest')
        c_z = uniform_filter1d(bc_ia.sum(axis=1), size=41, axis=0, mode='nearest')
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
    m_pca = valid_h & (r < 1.4)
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
    if m_pca.sum() >= 16:
        P = np.column_stack([x[m_pca], y[m_pca], z[m_pca]])
        q = np.floor(P / VOX_SIZE_pa3).astype(np.int64)
        q -= q.min(axis=0, keepdims=True)
        keys = (q[:, 0] << 40) + (q[:, 1] << 20) + q[:, 2]
        ord_k = np.argsort(keys)
        ks = keys[ord_k]
        Ps = P[ord_k]
        _, idx, cnt = np.unique(ks, return_index=True, return_counts=True)
        Pv = np.add.reduceat(Ps, idx, axis=0) / cnt[:, None]
        if len(Pv) >= KNN:
            tree = cKDTree(Pv)
            _, nn = tree.query(Pv, k=KNN, workers=1)
            nbrs = Pv[nn]
            dP = nbrs - nbrs.mean(axis=1, keepdims=True)
            cov = np.einsum('nki,nkj->nij', dP, dP)
            evals, evecs = np.linalg.eigh(cov)
            evals = np.maximum(evals, 0.0)
            e0, e1, e2 = (evals[:, 0], evals[:, 1], evals[:, 2])
            v2 = evecs[:, :, 2]
            zv = Pv[:, 2]
            dx_v = Pv[:, 0] - np.interp(zv, zg, cx_s)
            dy_v = Pv[:, 1] - np.interp(zv, zg, cy_s)
            rv = np.hypot(dx_v, dy_v)
            drv = rv - np.interp(zv, gz, r_stem_g)
            lin = (e2 - e1) / (e2 + 1e-09)
            sph = e0 / (e2 + 1e-09)
            dot = dx_v * v2[:, 0] + dy_v * v2[:, 1]
            sgn = np.where(dot >= 0.0, 1.0, -1.0)
            vz_out = v2[:, 2] * sgn
            vr_out = np.abs(dot) / (rv + 1e-06)
            pitch_h = 1.0 - np.abs(v2[:, 2])
            wood_score = lin * vr_out * (1.0 - sph)
            slope_v = np.clip(vz_out / np.maximum(vr_out, 0.35), -1.25, 1.25)
            iz_v = np.floor((zv - (z0 - 0.5 * binw)) / binw).astype(np.int32)
            ia_all = np.floor((np.arctan2(dy_v, dx_v) + np.pi) / (2.0 * np.pi) * NAZ).astype(np.int32) % NAZ
            mv = (iz_v >= 0) & (iz_v < L) & (drv >= DR_EDGES[0]) & (drv < DR_EDGES[-1])
            if mv.any():
                ir_v = np.clip(np.searchsorted(DR_EDGES, drv[mv], side='right') - 1, 0, NR - 1)
                fv = (iz_v[mv] * NR + ir_v) * NAZ + ia_all[mv]
                vox_cnt = np.bincount(fv, minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)
                sum_lin = np.bincount(fv, weights=lin[mv], minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)
                sum_rad = np.bincount(fv, weights=vr_out[mv], minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)
                sum_sph = np.bincount(fv, weights=sph[mv], minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)
                sum_wood = np.bincount(fv, weights=wood_score[mv], minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)
                sum_pitch = np.bincount(fv, weights=pitch_h[mv], minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)
                sum_slope = np.bincount(fv, weights=slope_v[mv], minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)
            z_att = zv - slope_v * drv
            iz_att = np.floor((z_att - (z0 - 0.5 * binw)) / binw).astype(np.int32)
            m_att = (iz_att >= 0) & (iz_att < L) & (drv >= 0.025) & (drv < 1.15) & (lin > 0.35) & (vr_out > 0.35) & (sph < 0.28)
            if m_att.any():
                w_att = (lin[m_att] * vr_out[m_att] * (1.0 - sph[m_att]) * np.exp(-drv[m_att] / 0.55)).astype(np.float64)
                ir_a = np.clip(np.searchsorted(DR_EDGES, drv[m_att], side='right') - 1, 0, NR - 1)
                ia_a = ia_all[m_att]
                iza = iz_att[m_att]
                fa = (iza * NR + ir_a) * NAZ + ia_a
                att_cnt = np.bincount(fa, weights=w_att, minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)
                ib4 = np.clip(np.searchsorted(ATT_BANDS, drv[m_att], side='right') - 1, 0, 3)
                att_band_raw = np.log1p(np.bincount(iza * 4 + ib4, weights=w_att, minlength=L * 4).astype(np.float32).reshape(L, 4))
                att_az_mat = np.log1p(np.bincount(iza * NAZ + ia_a, weights=w_att, minlength=L * NAZ).astype(np.float32).reshape(L, NAZ))
                sl_a = slope_v[m_att]
                sw_z = np.bincount(iza, weights=w_att, minlength=L)
                ss1 = np.bincount(iza, weights=w_att * sl_a, minlength=L)
                ss2 = np.bincount(iza, weights=w_att * sl_a * sl_a, minlength=L)
                has_w = sw_z > 0.0001
                mu_sl = np.where(has_w, ss1 / np.maximum(sw_z, 0.0001), 0.0)
                sd_sl = np.where(has_w, np.sqrt(np.maximum(ss2 / np.maximum(sw_z, 0.0001) - mu_sl * mu_sl, 0.0)), 0.0)
                slope_mean_z = mu_sl.astype(np.float32)
                slope_std_z = sd_sl.astype(np.float32)
    denom = np.maximum(vox_cnt, 1.0)
    mean_lin = sum_lin / denom
    mean_rad = sum_rad / denom
    mean_sph = sum_sph / denom
    mean_wood = sum_wood / denom
    mean_pitch = sum_pitch / denom
    mean_slope = np.clip(sum_slope / denom, -1.25, 1.25)
    log_vox = np.log1p(vox_cnt)
    lp_att = np.log1p(att_cnt)
    bg_att = uniform_filter1d(lp_att.mean(axis=(1, 2), keepdims=True), size=41, axis=0, mode='nearest')
    attach_vote_2d = lp_att - bg_att
    cyl = np.stack([norm_log_pt, log_vox, mean_lin, mean_rad, mean_sph, mean_wood, mean_pitch, attach_vote_2d, mean_slope, bark_ch], axis=0).astype(np.float16)
    att_band_rel = (att_band_raw - uniform_filter1d(att_band_raw, size=41, axis=0, mode='nearest')).astype(np.float32)
    az_frac = (att_az_mat > 0.15).mean(axis=1).astype(np.float32)
    opp_conv = np.minimum(att_az_mat, np.roll(att_az_mat, NAZ // 2, axis=1)).max(axis=1).astype(np.float32)
    max_az = att_az_mat.max(axis=1).astype(np.float32)
    top3_az = np.sort(att_az_mat, axis=1)[:, -3:].sum(axis=1).astype(np.float32)
    az_std = att_az_mat.std(axis=1).astype(np.float32)
    A = np.column_stack([att_band_raw, att_band_rel, az_frac, opp_conv, max_az, top3_az, az_std, slope_mean_z, slope_std_z, stub_prof]).astype(np.float32)
    assert A.shape == (L, 18), f'Unexpected attach_prof shape {A.shape} on {tid}'
    out_dir = ROOT / 'cache_attach3d' / split
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f'{tid}.npz', cyl=cyl, zb=zb, H=np.float32(H))
    return (tid, zb, A)

def extract_split_pa3(split: str):
    t0 = time.time()
    cyl4 = np.load(ROOT / 'preds' / f'stem_cyl_v4_{split}.npz')
    tids = sorted((p.stem for p in (ROOT / 'cache2' / split).glob('*.npz') if SD.source_of(p.stem) in ('FI', 'SE')))
    tasks = [(split, tid, cyl4[f'{tid}_zg'], cyl4[f'{tid}_cx'], cyl4[f'{tid}_cy'], cyl4[f'{tid}_gz'], cyl4[f'{tid}_feats'][:, 0]) for tid in tids]
    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    prof = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for tid, zb, A in ex.map(_extract_tree_attach3d, tasks, chunksize=2):
            assert np.all(np.isfinite(A)), f'Non-finite attach_prof on {tid}'
            prof[f'{tid}_zb'] = zb
            prof[f'{tid}_A'] = A
    out_p = ROOT / 'preds' / f'attach_prof_{split}.npz'
    np.savez_compressed(out_p, **prof)
    cache_sz = sum((f.stat().st_size for f in (ROOT / 'cache_attach3d' / split).glob('*.npz'))) / 1000000.0
    print(f'Saved {split}: {len(tids)} attach3d ({cache_sz:.1f} MB) + {out_p} in {time.time() - t0:.1f}s', flush=True)

def main_pa3():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if mode in ('train', 'all'):
        extract_split_pa3('train')
    if mode in ('test', 'all'):
        extract_split_pa3('test')
    tot_gb = sum((f.stat().st_size for f in ROOT.rglob('*') if f.is_file())) / 1024 ** 3
    print(f'Total workspace disk usage: {tot_gb:.3f} GB', flush=True)
    assert tot_gb < 11.5, f'Disk budget exceeded: {tot_gb:.3f} GB'

PM1 = SimpleNamespace(ANGLES=ANGLES_pm1, POS_EDGES=POS_EDGES, U_EDGES=U_EDGES_pm1, W_BINS=W_BINS, _hist2d_fast=_hist2d_fast, build_one_tree=build_one_tree_pm1, build_split=build_split_pm1, main=main_pm1)
PM2G = SimpleNamespace(ANGLES=ANGLES_pm2g, U_EDGES=U_EDGES_pm2g, _hist2d_w=_hist2d_w, build_one_tree=build_one_tree_pm2g, build_split=build_split_pm2g, main=main_pm2g)
PM3 = SimpleNamespace(ANGLES=ANGLES_pm3, ANGLES_DEG=ANGLES_DEG, KNN=KNN, NU=NU, U_EDGES=U_EDGES_pm3, VOX_SIZE=VOX_SIZE_pm3, _extract_tree_mv2d_v3=_extract_tree_mv2d_v3, extract_split=extract_split_pm3, main=main_pm3)
PM4 = SimpleNamespace(ANGLES=ANGLES_pm4, U_EDGES=U_EDGES_pm4, VOX_SIZE=VOX_SIZE_pm4, _extract_tree_mv2d_v4=_extract_tree_mv2d_v4, extract_split=extract_split_pm4, main=main_pm4)
PC3 = SimpleNamespace(DR_EDGES=DR_EDGES, NAZ=NAZ, NR=NR, VOX_SIZE=VOX_SIZE_pc3, _extract_tree_cyl3d=_extract_tree_cyl3d, extract_split=extract_split_pc3, main=main_pc3)
PA3 = SimpleNamespace(ATT_BANDS=ATT_BANDS, VOX_SIZE=VOX_SIZE_pa3, _extract_tree_attach3d=_extract_tree_attach3d, extract_split=extract_split_pa3, main=main_pa3)
PM = PM1

if __name__ == "__main__":
    if "--stage" not in sys.argv and ("-h" in sys.argv or "--help" in sys.argv):
        print("usage:", Path(sys.argv[0]).name, "--stage {mv1,mv2g,mv3,mv4,cyl3d,attach3d} [stage args...]")
        raise SystemExit(0)
    _ap = argparse.ArgumentParser(add_help=False)
    _ap.add_argument("--stage", choices=["mv1", "mv2g", "mv3", "mv4", "cyl3d", "attach3d"], required=True)
    _a, _rest = _ap.parse_known_args()
    sys.argv = [sys.argv[0], *_rest]
    if _a.stage == "mv1":
        main_pm1()
    elif _a.stage == "mv2g":
        main_pm2g()
    elif _a.stage == "mv3":
        main_pm3()
    elif _a.stage == "mv4":
        main_pm4()
    elif _a.stage == "cyl3d":
        main_pc3()
    elif _a.stage == "attach3d":
        main_pa3()
