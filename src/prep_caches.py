"""Base 1D/radial/NO/TLS cache builders & Tree 226 centerline audit/refresh."""
import os
os.environ["PYTHONWARNINGS"] = "ignore"

import argparse
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import laspy
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, uniform_filter, uniform_filter1d

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
from prep_mv_cyl import PC3
from stem_extract import ES, ESW, SD, SEC2 as EFS2, fit_stem_multi
from stem_trackers import ST2, ST3, ST4, ST5
fit_stem = fit_stem_multi


# ==========================================================================
# Stage module: prep.py (p1)
# ==========================================================================

'Per-tree preprocessing for FOR-wood: stem axis/radius (stem.py) + height-resolved whorl features on a 2-cm grid.\n\nusage: python src/prep.py [train|test|all] [--workers 4]\nWrites cache/<split>/<TreeID>.npz with: zb (bin centres), X (bins x channels, float32), stem arrays (z, x, y, r, reliable), H, n_points.'

BIN_p1 = 0.02

RHO_EDGES = np.array([-0.04, -0.015, 0.0, 0.015, 0.03, 0.05, 0.08, 0.12, 0.17, 0.24, 0.33, 0.45, 0.62, 0.85, 1.2, 1.8, 3.0])

NSECT = 12

def features_p1(P, st):
    z = P[:, 2]
    H = st['H']
    top = max(H, z.max()) + 0.02
    zb_edges = np.arange(0.0, top + BIN_p1, BIN_p1)
    nb = len(zb_edges) - 1
    zb = zb_edges[:-1] + BIN_p1 / 2
    ax_x = np.interp(z, st['z'], st['x'])
    ax_y = np.interp(z, st['z'], st['y'])
    rr = np.interp(z, st['z'], st['r'])
    dx, dy = (P[:, 0] - ax_x, P[:, 1] - ax_y)
    d = np.hypot(dx, dy)
    rho = d - rr
    hb = np.clip(((z - 0.0) / BIN_p1).astype(int), 0, nb - 1)
    rb = np.digitize(rho, RHO_EDGES) - 1
    okr = (rb >= 0) & (rb < len(RHO_EDGES) - 1)
    C = np.zeros((nb, len(RHO_EDGES) - 1), np.float64)
    np.add.at(C, (hb[okr], rb[okr]), 1.0)
    zone = (rho > 0.03) & (rho < 0.45)
    sect = ((np.arctan2(dy[zone], dx[zone]) + np.pi) / (2 * np.pi) * NSECT).astype(int) % NSECT
    S = np.zeros((nb, NSECT))
    np.add.at(S, (hb[zone], sect), 1.0)
    occ = (S > 0).sum(1) / NSECT
    conc = S.max(1) / np.maximum(S.sum(1), 1)
    msum = np.zeros(nb)
    np.add.at(msum, hb[zone], rho[zone])
    mrho = msum / np.maximum(S.sum(1), 1)
    pop = C.sum(1) > 0
    scale = C[pop].mean(0) + 0.001 if pop.any() else np.ones(C.shape[1])
    Cn = np.log1p(C / scale)
    tot = np.log1p(C.sum(1) / (C.sum(1)[pop].mean() + 0.001))
    stem_r = np.interp(zb, st['z'], st['r'])
    rel = np.interp(zb, st['z'], st['reliable'].astype(float))
    X = np.column_stack([Cn, tot, occ, conc, mrho, zb / max(H, 1.0), np.clip(H - zb, 0, 40) / 10.0, stem_r * 10, rel, np.full(nb, np.log10(max(len(P), 1)) / 7.0)]).astype(np.float32)
    return (zb.astype(np.float32), X)

def one_p1(args):
    split, tid = args
    out = ROOT / 'cache' / split / f'{tid}.npz'
    if out.exists():
        return (tid, 'cached')
    import laspy
    pass
    t0 = time.time()
    f = laspy.read(str(DATA / split / 'laz' / f'{tid}.laz'))
    P = np.vstack([f.x, f.y, f.z]).T
    st = fit_stem(P)
    if not np.isfinite(st['r']).any():
        return (tid, 'NO STEM')
    zb, X = features_p1(P, st)
    np.savez_compressed(out, zb=zb, X=X, sz=st['z'], sx=st['x'], sy=st['y'], sr=st['r'], srel=st['reliable'], H=st['H'], n_points=len(P), z_crown=st.get('z_crown', np.nan), z_top_fit=st.get('z_top_fit', np.nan))
    return (tid, f'{time.time() - t0:.1f}s bins {len(zb)}')

def main_p1():
    split = sys.argv[1] if len(sys.argv) > 1 else 'all'
    workers = int(sys.argv[sys.argv.index('--workers') + 1]) if '--workers' in sys.argv else 4
    jobs = []
    for sp in ['train', 'test'] if split == 'all' else [split]:
        (ROOT / 'cache' / sp).mkdir(parents=True, exist_ok=True)
        jobs += [(sp, f[:-4]) for f in sorted(os.listdir(DATA / sp / 'laz')) if f.endswith('.laz')]
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
    with Pool(workers) as pool:
        for i, (tid, msg) in enumerate(pool.imap_unordered(one_p1, jobs), 1):
            print(f'[{i}/{len(jobs)}] {tid}: {msg}', flush=True)


# ==========================================================================
# Stage module: prep2.py (p2)
# ==========================================================================

'Feature prep v2 for FOR-wood whorls: crown-axis refinement + 1-cm bins + rotation-invariant angular histograms + intensity.\n\nusage: python src/prep2.py [train|test|all] [--workers 4]   -> cache2/<split>/<TreeID>.npz (same keys as prep.py)'

BIN_p2 = 0.01

BANDS = [(0.0, 0.05), (0.05, 0.15), (0.15, 0.45)]

def crown_axis(P, st, step=0.05):
    """Above the last circle fit, follow the stem by iterated median re-centring of points within 12 cm (30-cm slabs);
    below it keep the circle-fit axis. Returns smoothed x(z), y(z) on st['z']."""
    z = st['z']
    x = st['x'].copy()
    y = st['y'].copy()
    ztop = st.get('z_top_fit', None)
    if ztop is None or not np.isfinite(ztop):
        return (x, y)
    order = np.argsort(P[:, 2])
    Pz = P[order]
    zs = Pz[:, 2]
    k0 = int(np.searchsorted(z, ztop))
    k0 = min(max(k0, 1), len(z) - 1)
    cx, cy = (x[k0 - 1], y[k0 - 1])
    mx, my = ([], [])
    for k in range(k0, len(z)):
        a, b = np.searchsorted(zs, [z[k] - 0.15, z[k] + 0.15])
        Q = Pz[a:b, :2]
        for _ in range(3):
            if len(Q) == 0:
                break
            d = np.hypot(Q[:, 0] - cx, Q[:, 1] - cy)
            near = Q[d < 0.12]
            if len(near) < 5:
                break
            nx, ny = np.median(near, 0)
            sh = np.hypot(nx - cx, ny - cy)
            if sh > 0.03:
                nx, ny = (cx + (nx - cx) * 0.03 / sh, cy + (ny - cy) * 0.03 / sh)
            cx, cy = (nx, ny)
        mx.append(cx)
        my.append(cy)
    if mx:
        mx, my = (np.array(mx), np.array(my))
        ker = np.ones(9) / 9
        if len(mx) > 9:
            mx = np.convolve(np.pad(mx, 4, mode='edge'), ker, mode='valid')
            my = np.convolve(np.pad(my, 4, mode='edge'), ker, mode='valid')
        x[k0:], y[k0:] = (mx, my)
    return (x, y)

def features_p2(P, st, intensity=None):
    z = P[:, 2]
    H = st['H']
    top = max(H, z.max()) + BIN_p2
    nb = int(np.ceil(top / BIN_p2))
    zb = (np.arange(nb) + 0.5) * BIN_p2
    ax_x = np.interp(z, st['z'], st['ax'])
    ax_y = np.interp(z, st['z'], st['ay'])
    rr = np.interp(z, st['z'], st['r'])
    dx, dy = (P[:, 0] - ax_x, P[:, 1] - ax_y)
    d = np.hypot(dx, dy)
    rho = d - rr
    hb = np.clip((z / BIN_p2).astype(int), 0, nb - 1)
    rb = np.digitize(rho, RHO_EDGES) - 1
    okr = (rb >= 0) & (rb < len(RHO_EDGES) - 1)
    C = np.zeros((nb, len(RHO_EDGES) - 1))
    np.add.at(C, (hb[okr], rb[okr]), 1.0)
    pop = C.sum(1) > 0
    scale = C[pop].mean(0) + 0.001 if pop.any() else np.ones(C.shape[1])
    feats = [np.log1p(C / scale), np.log1p(C.sum(1) / (C.sum(1)[pop].mean() + 0.001))[:, None]]
    ang = ((np.arctan2(dy, dx) + np.pi) / (2 * np.pi) * NSECT).astype(int) % NSECT
    for lo, hi in BANDS:
        m = (rho > lo) & (rho <= hi)
        S = np.zeros((nb, NSECT))
        np.add.at(S, (hb[m], ang[m]), 1.0)
        tot = S.sum(1, keepdims=True)
        Ss = -np.sort(-S, axis=1) / np.maximum(tot, 1)
        feats += [Ss, ((S > 0).sum(1) / NSECT)[:, None], np.log1p(tot / (tot[pop].mean() + 0.001))]
    if intensity is not None:
        m = (rho > -0.02) & (rho < 0.08)
        si = np.zeros(nb)
        ni = np.zeros(nb)
        np.add.at(si, hb[m], intensity[m])
        np.add.at(ni, hb[m], 1)
        mi = si / np.maximum(ni, 1)
        ref = np.median(mi[ni > 0]) if (ni > 0).any() else 1.0
        feats.append(np.where(ni > 0, mi / (ref + 1e-06) - 1, 0)[:, None])
    else:
        feats.append(np.zeros((nb, 1)))
    stem_r = np.interp(zb, st['z'], st['r'])
    rel = np.interp(zb, st['z'], st['reliable'].astype(float))
    feats.append(np.column_stack([zb / max(H, 1.0), np.clip(H - zb, 0, 40) / 10.0, stem_r * 10, rel, np.full(nb, np.log10(max(len(P), 1)) / 7.0)]))
    return (zb.astype(np.float32), np.hstack(feats).astype(np.float32))

def one_p2(args):
    split, tid = args
    out = ROOT / 'cache2' / split / f'{tid}.npz'
    if out.exists():
        return (tid, 'cached')
    import laspy
    pass
    t0 = time.time()
    f = laspy.read(str(DATA / split / 'laz' / f'{tid}.laz'))
    P = np.vstack([f.x, f.y, f.z]).T
    inten = np.asarray(f.intensity, dtype=np.float64) if 'intensity' in f.point_format.dimension_names else None
    if inten is not None and (not np.any(inten)):
        inten = None
    c1 = ROOT / 'cache' / split / f'{tid}.npz'
    if c1.exists():
        d1 = np.load(c1)
        st = dict(z=d1['sz'], x=d1['sx'], y=d1['sy'], r=d1['sr'], reliable=d1['srel'], H=float(d1['H']), z_crown=float(d1['z_crown']), z_top_fit=float(d1['z_top_fit']) if 'z_top_fit' in d1 else np.nan)
    else:
        st = fit_stem(P)
    if not np.isfinite(st['r']).any():
        return (tid, 'NO STEM')
    st['ax'], st['ay'] = crown_axis(P, st)
    zb, X = features_p2(P, st, inten)
    np.savez_compressed(out, zb=zb, X=X, sz=st['z'], sx=st['ax'], sy=st['ay'], sr=st['r'], srel=st['reliable'], H=st['H'], n_points=len(P), z_crown=st.get('z_crown', np.nan))
    return (tid, f'{time.time() - t0:.1f}s bins {len(zb)} ch {X.shape[1]}')

def main_p2():
    split = sys.argv[1] if len(sys.argv) > 1 else 'all'
    workers = int(sys.argv[sys.argv.index('--workers') + 1]) if '--workers' in sys.argv else 4
    jobs = []
    for sp in ['train', 'test'] if split == 'all' else [split]:
        (ROOT / 'cache2' / sp).mkdir(parents=True, exist_ok=True)
        jobs += [(sp, f[:-4]) for f in sorted(os.listdir(DATA / sp / 'laz')) if f.endswith('.laz')]
    with Pool(workers) as pool:
        for i, (tid, msg) in enumerate(pool.imap_unordered(one_p2, jobs), 1):
            print(f'[{i}/{len(jobs)}] {tid}: {msg}', flush=True)


# ==========================================================================
# Stage module: prep6.py (p6)
# ==========================================================================

"Feature prep v6: v2 (1-cm) features + azimuth-resolved stem-surface relief channels -> cache6/.\n\nBelow the live crown a whorl is often only a few dead stubs: 1-3 cm bumps on the bark at one or two azimuths. Histograms that\npool all azimuths per height bin (v1/v2) bury such a bump under the stem's own out-of-roundness (+-1-2 cm around a circle fit).\nHere the stem surface is modelled per azimuth sector: a running median of the surface radius along z (+-20 cm) in 36 sectors,\nso the residual e = rho - surface(z, sector) is ~0 on clean bark and > 1 cm on stubs and branch bases. Counts of points in\nresidual bands, divided by the local point density, give a relief map f(z, sector); it is smoothed 3x3 (circular in azimuth)\nand pooled over azimuth into per-height channels (max, top-3 mean, mean, number of distinct bump sectors) plus coverage.\nThe pooled channels are appended to cache2's X (same 1-cm grid), and the full relief map is kept as R (float16) for 2-D models.\nUses the stem axis/radius already fitted by prep2 (cache2), so no stem refit.\n\nusage: python src/prep6.py [train|test|all] [--workers 3] [--base cache --out cache7]   (2-cm grid version)\n"

BIN_p6 = 0.01

BASE, OUT = ('cache2', 'cache6')

NS = 36

SZ = 0.05

EBANDS = [(0.01, 0.03), (0.03, 0.08), (0.08, 0.3)]

def surface(zc_idx, sec, rho, nzc):
    """running-median stem-surface offset per (5-cm cell, sector) from near-surface points; NaN-safe, filled across sectors"""
    import pandas as pd
    m = np.abs(rho) < 0.05
    g = pd.DataFrame({'c': zc_idx[m], 's': sec[m], 'r': rho[m]}).groupby(['c', 's']).r.median()
    M = np.full((nzc, NS), np.nan)
    M[g.index.get_level_values(0), g.index.get_level_values(1)] = g.values
    S = pd.DataFrame(M).rolling(9, center=True, min_periods=2).median().values
    row = np.nanmedian(np.where(np.isfinite(S), S, np.nan), axis=1) if np.isfinite(S).any() else np.zeros(nzc)
    row = np.where(np.isfinite(row), row, 0.0)
    return np.where(np.isfinite(S), S, row[:, None])

def relief(P, d):
    from scipy.ndimage import uniform_filter, uniform_filter1d
    zb = d['zb']
    nb = len(zb)
    z = P[:, 2]
    BIN = round(float(zb[1] - zb[0]), 3)
    ax = np.interp(z, d['sz'], d['sx'])
    ay = np.interp(z, d['sz'], d['sy'])
    rr = np.interp(z, d['sz'], d['sr'])
    dx, dy = (P[:, 0] - ax, P[:, 1] - ay)
    rho = np.hypot(dx, dy) - rr
    keep = (rho > -0.08) & (rho < 0.35)
    z, dx, dy, rho = (z[keep], dx[keep], dy[keep], rho[keep])
    sec = ((np.arctan2(dy, dx) + np.pi) / (2 * np.pi) * NS).astype(int) % NS
    nzc = int(np.ceil((zb[-1] + BIN) / SZ)) + 1
    ci = np.clip((z / SZ).astype(int), 0, nzc - 1)
    S = surface(ci, sec, rho, nzc)
    u = np.clip(z / SZ - 0.5, 0, nzc - 1)
    i0 = np.minimum(u.astype(int), nzc - 2)
    w = u - i0
    e = rho - ((1 - w) * S[i0, sec] + w * S[i0 + 1, sec])
    hb = np.clip((z / BIN).astype(int), 0, nb - 1)
    allc = np.zeros((nb, NS))
    m = (e > -0.03) & (e < 0.3)
    np.add.at(allc, (hb[m], sec[m]), 1.0)
    dens = uniform_filter1d(allc, 2 * int(round(0.1 / BIN)) + 1, axis=0, mode='nearest')
    R = []
    for lo, hi in EBANDS:
        c = np.zeros((nb, NS))
        m = (e >= lo) & (e < hi)
        np.add.at(c, (hb[m], sec[m]), 1.0)
        R.append(uniform_filter(c / (dens + 1.0), size=(3, 3), mode=('nearest', 'wrap')))
    R = np.stack(R, -1)
    feats = []
    for k in range(R.shape[2]):
        f = R[:, :, k]
        fs = -np.sort(-f, axis=1)
        thr = np.quantile(f[dens > 0.5], 0.95) if (dens > 0.5).any() else np.inf
        lm = (f >= np.roll(f, 1, 1)) & (f > np.roll(f, -1, 1)) & (f > thr)
        feats += [fs[:, 0], fs[:, :3].mean(1), f.mean(1), lm.sum(1).astype(float)]
    feats += [np.log1p(dens.mean(1)), (dens < 0.5).mean(1)]
    return (np.column_stack(feats).astype(np.float32), R.astype(np.float16))

def one_p6(args):
    split, tid, base, outd = args
    out = ROOT / outd / split / f'{tid}.npz'
    if out.exists():
        return (tid, 'cached')
    import laspy
    t0 = time.time()
    d = dict(np.load(ROOT / base / split / f'{tid}.npz'))
    f = laspy.read(str(DATA / split / 'laz' / f'{tid}.laz'))
    P = np.vstack([f.x, f.y, f.z]).T
    F, R = relief(P, d)
    d['X'] = np.hstack([d['X'], F]).astype(np.float32)
    d['R'] = R
    np.savez_compressed(out, **d)
    return (tid, f"{time.time() - t0:.1f}s ch {d['X'].shape[1]}")

def main_p6():
    base, outd = (sys.argv[sys.argv.index('--base') + 1], sys.argv[sys.argv.index('--out') + 1]) if '--base' in sys.argv else (BASE, OUT)
    split = sys.argv[1] if len(sys.argv) > 1 else 'all'
    workers = int(sys.argv[sys.argv.index('--workers') + 1]) if '--workers' in sys.argv else 3
    jobs = []
    for sp in ['train', 'test'] if split == 'all' else [split]:
        (ROOT / outd / sp).mkdir(parents=True, exist_ok=True)
        jobs += [(sp, f[:-4], base, outd) for f in sorted(os.listdir(DATA / sp / 'laz')) if f.endswith('.laz')]
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    with Pool(workers) as pool:
        for i, (tid, msg) in enumerate(pool.imap_unordered(one_p6, jobs), 1):
            print(f'[{i}/{len(jobs)}] {tid}: {msg}', flush=True)


# ==========================================================================
# Stage module: prep_rc6.py (pr6)
# ==========================================================================

'Phase 2.3: Re-Centered 1-cm Branch Relief Cache (cache6_rc/) for FI and SE trees.\n\nRecomputes BOTH prep2 radial/angular features AND prep6 36-sector relief map R\nstrictly centered on the smooth jump-free 3D centerline and unbiased env_cyl radius\nfrom stem_tracker_v2.py (fixing FI Plot-2 and leaning-tree axis jumps!).\n\nUsage: python src/prep_rc6.py [train|test|all]\n'

def build_one(args):
    split, tid, zg, cx, cy, gz, d_env = args
    d_old = dict(np.load(ROOT / 'cache2' / split / f'{tid}.npz'))
    H = float(d_old['H'])
    zb_old = d_old['zb'].astype(np.float32)
    las = laspy.read(str(DATA / split / 'laz' / f'{tid}.laz'))
    P = np.vstack([las.x, las.y, las.z]).T
    inten = np.asarray(las.intensity, dtype=np.float64)
    sz = zg.astype(np.float64)
    rr = 0.5 * np.interp(sz, gz.astype(np.float64), d_env.astype(np.float64))
    st_rc = dict(z=sz, ax=cx.astype(np.float64), ay=cy.astype(np.float64), r=rr, reliable=np.ones(len(sz), dtype=bool), H=H)
    zb_new, X2 = features_p2(P, st_rc, intensity=inten)
    if len(X2) != len(zb_old):
        X2_fix = np.column_stack([np.interp(zb_old, zb_new, X2[:, j]) for j in range(X2.shape[1])]).astype(np.float32)
    else:
        X2_fix = X2
    d_rc = dict(zb=zb_old, sz=sz, sx=cx.astype(np.float64), sy=cy.astype(np.float64), sr=rr, srel=np.ones(len(sz), dtype=bool), H=H, n_points=int(len(P)), z_crown=d_old['z_crown'])
    F6, R6 = relief(P, d_rc)
    X_full = np.hstack([X2_fix, F6]).astype(np.float32)
    out = ROOT / 'cache6_rc' / split / f'{tid}.npz'
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, zb=zb_old, X=X_full, R=R6.astype(np.float16), H=np.float64(H), n_points=np.int64(len(P)), z_crown=d_old['z_crown'])
    return (tid, int(out.stat().st_size))

def build_split(mode: str):
    t0 = time.time()
    cyl = np.load(ROOT / 'preds' / f'stem_cyl_v2_{mode}.npz')
    tids = sorted((p.stem for p in (DATA / mode / 'laz').glob('*.laz') if SD.source_of(p.stem) in ('FI', 'SE')))
    tasks = [(mode, tid, cyl[f'{tid}_zg'], cyl[f'{tid}_cx'], cyl[f'{tid}_cy'], cyl[f'{tid}_gz'], cyl[f'{tid}_feats'][:, 9]) for tid in tids]
    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    tot_b = 0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for _, sz in ex.map(build_one, tasks, chunksize=2):
            tot_b += sz
    print(f'Built cache6_rc/{mode}: {len(tids)} trees, {tot_b / (1024 * 1024):.1f} MB in {time.time() - t0:.1f}s', flush=True)

def main_pr6():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if mode in ('train', 'all'):
        build_split('train')
    if mode in ('test', 'all'):
        build_split('test')


# ==========================================================================
# Stage module: prep_no.py (pno)
# ==========================================================================

'Dedicated NO (Norway spruce UAV-LS) 1-cm feature cache using LAS semantic classes 4/5/6 and cone-focused branches.\n\nAll 33 NO train trees and 7 NO test trees contain clean semantic classification labels:\n  - class 4: stem & woody collars\n  - class 5: live crown / foliage / live branches\n  - class 6: dead / lower woody branches\n\nBuilds cache_no/{train,test}/<TreeID>.npz on the exact same 1-cm zb grid as cache2/.\nusage: python src/prep_no.py [train|test|all]\n'

def is_no(tid: str) -> bool:
    return bool(re.fullmatch('plot\\d+_tree\\d+', tid))

def fit_class4_axis(x, y, z, cls, d2):
    """Robust stem centerline (sx4, sy4) and radius sr4 anchored on LAS class 4 (stem) points."""
    H = float(d2['H'])
    m4 = cls == 4
    z4, x4, y4 = (z[m4], x[m4], y[m4])
    zg = np.arange(0.25, H + 0.51, 0.25)
    sx4 = np.full(len(zg), np.nan)
    sy4 = np.full(len(zg), np.nan)
    sr4 = np.full(len(zg), np.nan)
    for i, zi in enumerate(zg):
        ms = np.abs(z4 - zi) < 0.45
        if ms.sum() >= 8:
            xm, ym = (x4[ms], y4[ms])
            mx, my = (float(np.median(xm)), float(np.median(ym)))
            for rad_cut in (0.3, 0.2):
                near = np.hypot(xm - mx, ym - my) < rad_cut
                if near.sum() >= 5:
                    mx, my = (float(np.median(xm[near])), float(np.median(ym[near])))
            d_near = np.hypot(xm - mx, ym - my)
            near = d_near < 0.22
            if near.sum() >= 5:
                sx4[i] = mx
                sy4[i] = my
                sr4[i] = float(np.percentile(d_near[near], 35))
    ok = np.isfinite(sx4)
    if ok.sum() >= 3:
        cx_g = np.interp(zg, zg[ok], sx4[ok])
        cy_g = np.interp(zg, zg[ok], sy4[ok])
        r_g = np.interp(zg, zg[ok], sr4[ok])
        cx_g = gaussian_filter1d(cx_g, sigma=1.5, mode='nearest')
        cy_g = gaussian_filter1d(cy_g, sigma=1.5, mode='nearest')
        r_g = gaussian_filter1d(r_g, sigma=2.0, mode='nearest')
        return (zg.astype(np.float32), cx_g.astype(np.float32), cy_g.astype(np.float32), r_g.astype(np.float32))
    return (d2['sz'], d2['sx'], d2['sy'], d2['sr'])

def build_tree(split: str, tid: str):
    d2 = dict(np.load(ROOT / 'cache2' / split / f'{tid}.npz'))
    las = laspy.read(str(DATA / split / 'laz' / f'{tid}.laz'))
    x = np.asarray(las.x, np.float64)
    y = np.asarray(las.y, np.float64)
    z = np.asarray(las.z, np.float64)
    cls = np.asarray(las.classification, np.int32)
    inten = np.asarray(las.intensity, np.float64)
    ret_n = np.asarray(las.return_number, np.float64)
    num_r = np.asarray(las.number_of_returns, np.float64)
    zb = d2['zb'].astype(np.float32)
    nb = len(zb)
    binw = round(float(zb[1] - zb[0]), 4)
    H = float(d2['H'])
    zg, sx4, sy4, sr4 = fit_class4_axis(x, y, z, cls, d2)
    cx = np.interp(z, zg, sx4)
    cy = np.interp(z, zg, sy4)
    rr = np.interp(z, zg, sr4)
    dx = x - cx
    dy = y - cy
    rad = np.hypot(dx, dy)
    rho = np.maximum(0.0, rad - rr)
    ang = ((np.arctan2(dy, dx) + np.pi) / (2.0 * np.pi) * NS).astype(np.int32) % NS
    feats = []

    def add_class_shells(cval, edges, slopes):
        mc = cls == cval
        zc, rc, rhc = (z[mc], rad[mc], rho[mc])
        for sl in slopes:
            zproj = zc - sl * rhc
            hb = np.clip(np.floor(zproj / binw).astype(np.int32), 0, nb - 1)
            rb = np.digitize(rc, edges) - 1
            ok = (rb >= 0) & (rb < len(edges) - 1)
            C = np.zeros((nb, len(edges) - 1), dtype=np.float32)
            np.add.at(C, (hb[ok], rb[ok]), 1.0)
            loc = uniform_filter1d(C, size=41, axis=0, mode='nearest') + 0.25
            rel = C / loc
            tot_m = C.mean(0, keepdims=True) + 0.001
            c_log = np.log1p(C / tot_m)
            c_sm3 = gaussian_filter1d(rel, sigma=2.5, axis=0, mode='nearest')
            c_bg = gaussian_filter1d(rel, sigma=18.0, axis=0, mode='nearest')
            feats.append(c_log)
            feats.append(c_sm3)
            feats.append(c_sm3 - c_bg)
    add_class_shells(4, np.array([0.0, 0.1, 0.2, 0.35, 0.65]), (0.0, 0.28))
    add_class_shells(6, np.array([0.0, 0.15, 0.35, 0.65, 1.15]), (0.0, 0.28))
    add_class_shells(5, np.array([0.0, 0.18, 0.38, 0.7, 1.25, 2.1]), (0.0, 0.28))
    bands_spec = [(4, 0.0, 0.18, 0.0), (4, 0.1, 0.55, 0.28), (6, 0.05, 0.45, 0.28), (6, 0.4, 1.15, 0.28), (5, 0.05, 0.45, 0.28), (5, 0.4, 1.15, 0.28)]
    R_list = []
    for cval, r0, r1, sl in bands_spec:
        m = (cls == cval) & (rad >= r0) & (rad < r1)
        zproj = z[m] - sl * rho[m]
        hb = np.clip(np.floor(zproj / binw).astype(np.int32), 0, nb - 1)
        sec = ang[m]
        G = np.zeros((nb, NS), dtype=np.float32)
        np.add.at(G, (hb, sec), 1.0)
        dens = uniform_filter1d(G, size=31, axis=0, mode='nearest') + 0.5
        Gn = uniform_filter(G / dens, size=(3, 3), mode=('nearest', 'wrap'))
        R_list.append(Gn)
        gs = -np.sort(-Gn, axis=1)
        act = (Gn > 0.35).mean(1)
        lm = ((Gn >= np.roll(Gn, 1, 1)) & (Gn > np.roll(Gn, -1, 1)) & (Gn > 0.45)).sum(1) / 10.0
        feats.append(np.column_stack([gs[:, 0], gs[:, :3].mean(1), gs[:, :6].mean(1), Gn.mean(1), act, lm]))
    R = np.stack(R_list, axis=-1).astype(np.float16)
    m5_all = cls == 5
    z5p = z[m5_all] - 0.28 * rho[m5_all]
    r5p = rad[m5_all]
    ord5 = np.argsort(z5p)
    z5s, r5s = (z5p[ord5], r5p[ord5])
    gz_q = np.arange(0.0, float(zb[-1]) + 0.05, 0.04)
    lo5 = np.searchsorted(z5s, gz_q - 0.05)
    hi5 = np.searchsorted(z5s, gz_q + 0.05)
    rq = np.zeros((len(gz_q), 5), dtype=np.float32)
    for i, (a, b_) in enumerate(zip(lo5, hi5)):
        if b_ - a >= 4:
            rq[i] = np.percentile(r5s[a:b_], [10, 25, 50, 75, 90])
    rq_z = np.column_stack([np.interp(zb, gz_q, rq[:, j]) for j in range(5)]).astype(np.float32)
    rq_det = rq_z - gaussian_filter1d(rq_z, sigma=18.0, axis=0, mode='nearest')
    ret_feats = []
    for mask_r in [(cls == 5) & (ret_n == 1) & (rad < 1.5), (cls == 6) & (ret_n == 1) & (rad < 1.2), (num_r > 1) & (rad < 1.2), (cls == 5) & (rad < 0.45), (cls == 4) & (rad < 0.35)]:
        zp_r = z[mask_r] - 0.28 * rho[mask_r]
        hb_r = np.clip(np.floor(zp_r / binw).astype(np.int32), 0, nb - 1)
        cr = np.zeros(nb, dtype=np.float32)
        np.add.at(cr, hb_r, 1.0)
        lc = np.log1p(cr)
        lc_s = gaussian_filter1d(lc, 3.0, mode='nearest')
        lc_bg = gaussian_filter1d(lc, 18.0, mode='nearest')
        ret_feats.append(np.column_stack([lc_s, lc_s - lc_bg]))
    feats.append(np.hstack([rq_z, rq_det] + ret_feats).astype(np.float32))
    m_in = rad < 0.75
    hb_in = np.clip(np.floor((z[m_in] - 0.28 * rho[m_in]) / binw).astype(np.int32), 0, nb - 1)
    cnt = np.zeros(nb, dtype=np.float32)
    s_int = np.zeros(nb, dtype=np.float32)
    s_r1 = np.zeros(nb, dtype=np.float32)
    s_rm = np.zeros(nb, dtype=np.float32)
    s_c4 = np.zeros(nb, dtype=np.float32)
    s_c6 = np.zeros(nb, dtype=np.float32)
    np.add.at(cnt, hb_in, 1.0)
    np.add.at(s_int, hb_in, inten[m_in].astype(np.float32))
    np.add.at(s_r1, hb_in, (ret_n[m_in] == 1).astype(np.float32))
    np.add.at(s_rm, hb_in, (num_r[m_in] > 1).astype(np.float32))
    np.add.at(s_c4, hb_in, (cls[m_in] == 4).astype(np.float32))
    np.add.at(s_c6, hb_in, (cls[m_in] == 6).astype(np.float32))
    c_safe = np.maximum(cnt, 1.0)
    m_int = s_int / c_safe
    ref_int = float(np.median(m_int[cnt > 0])) if (cnt > 0).any() else 1.0
    int_rel = np.where(cnt > 0, m_int / max(ref_int, 1.0) - 1.0, 0.0)
    int_loc = gaussian_filter1d(int_rel, 3.0) - gaussian_filter1d(int_rel, 20.0)
    sr4_z = np.interp(zb, zg, sr4)
    meta = np.column_stack([np.log1p(cnt), int_rel, int_loc, s_r1 / c_safe, s_rm / c_safe, s_c4 / c_safe, s_c6 / c_safe, zb / max(H, 1.0), np.clip(H - zb, 0.0, 40.0) / 10.0, sr4_z * 10.0, np.full(nb, np.log10(max(len(x), 1)) / 6.0)]).astype(np.float32)
    feats.append(meta)
    X_no = np.hstack(feats).astype(np.float32)
    out_p = ROOT / 'cache_no' / split / f'{tid}.npz'
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, zb=zb, X=X_no, R=R, sz4=zg, sx4=sx4, sy4=sy4, sr4=sr4, H=np.float32(H), n_points=np.int32(len(x)))
    return (X_no.shape, R.shape)

def main_pno():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    splits = ['train', 'test'] if mode == 'all' else [mode]
    t0 = time.time()
    n = 0
    for sp in splits:
        tids = sorted((p.stem for p in (DATA / sp / 'laz').glob('*.laz') if is_no(p.stem)))
        for tid in tids:
            xs, rs = build_tree(sp, tid)
            n += 1
        print(f'Built cache_no/{sp}: {len(tids)} trees (X={xs}, R={rs}) in {time.time() - t0:.1f}s', flush=True)


# ==========================================================================
# Stage module: audit_centerline_v16.py (aud16)
# ==========================================================================

'Dry-run audit of upgraded center- & top-aware `stem.fit_stem_multi` across all TLS train (156) & test (57) trees.\n\nCompares new low-stem center (sx, sy) at z=1.3m against existing `cache2/<split>/<tid>.npz`, checks train GT\ndiameter & XY regressions against `stem_references.csv`, and writes `preds/v16_shifted_ids.json`.\n'

def _audit_one(args):
    split, tid = args
    d2 = np.load(ROOT / 'cache2' / split / f'{tid}.npz')
    las = laspy.read(str(DATA / split / 'laz' / f'{tid}.laz'))
    P = np.vstack([las.x, las.y, las.z]).astype(np.float64).T
    st = fit_stem_multi(P)
    bx = 0.5 * float(P[:, 0].min() + P[:, 0].max())
    by = 0.5 * float(P[:, 1].min() + P[:, 1].max())
    sz_o, sx_o, sy_o, sr_o = (d2['sz'], d2['sx'], d2['sy'], d2['sr'])
    ci_o = int(np.argmin(np.abs(sz_o - 1.3)))
    ox, oy = (float(sx_o[ci_o]), float(sy_o[ci_o]))
    if not np.isfinite(st['r']).any():
        return dict(split=split, tid=tid, ok=False, shift=999.0, ox=ox, oy=oy, nx=ox, ny=oy)
    sz_n, sx_n, sy_n, sr_n = (st['z'], st['x'], st['y'], st['r'])
    ci_n = int(np.argmin(np.abs(sz_n - 1.3)))
    nx, ny = (float(sx_n[ci_n]), float(sy_n[ci_n]))
    shift = float(np.hypot(nx - ox, ny - oy))
    d_ctr_old = float(np.hypot(ox - bx, oy - by))
    d_ctr_new = float(np.hypot(nx - bx, ny - by))
    col_old = P[np.hypot(P[:, 0] - ox, P[:, 1] - oy) < 1.0, 2]
    col_new = P[np.hypot(P[:, 0] - nx, P[:, 1] - ny) < 1.0, 2]
    zmax_old = float(np.percentile(col_old, 99.5)) if len(col_old) >= 20 else 0.0
    zmax_new = float(np.percentile(col_new, 99.5)) if len(col_new) >= 20 else 0.0
    return dict(split=split, tid=tid, ok=True, shift=shift, ox=ox, oy=oy, nx=nx, ny=ny, bx=bx, by=by, d_ctr_old=d_ctr_old, d_ctr_new=d_ctr_new, zmax_old=zmax_old, zmax_new=zmax_new, d13_old=2.0 * float(sr_o[ci_o]), d13_new=2.0 * float(sr_n[ci_n]), nrel=int(st['reliable'].sum()), sz_n=sz_n, sx_n=sx_n, sy_n=sy_n, sr_n=sr_n)

def main_aud16():
    t0 = time.time()
    refs, df_r = ES.read_refs(ES.V2)
    df_r = df_r.copy()
    df_r['TreeID'] = df_r['TreeID'].astype(str)
    jobs = []
    for sp in ('train', 'test'):
        tids = sorted((p.stem for p in (DATA / sp / 'laz').glob('*.laz') if SD.source_of(p.stem) in ('FI', 'SE')))
        jobs.extend([(sp, t) for t in tids])
    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    rows = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for r in ex.map(_audit_one, jobs, chunksize=2):
            rows.append(r)
    shifted = []
    for sp in ('train', 'test'):
        sp_rows = [r for r in rows if r['split'] == sp]
        sh = [r for r in sp_rows if r['shift'] > 0.2 or not r['ok']]
        print(f'\n=== Dry-Run Centerline Audit ({sp}: {len(sp_rows)} TLS trees) | shifted(>0.20m)={len(sh)} ===')
        for r in sh:
            print(f"  {r['tid']:12s}: ok={r['ok']} shift={r['shift']:.3f}m | old=({r['ox']:.2f},{r['oy']:.2f}) d_ctr={r['d_ctr_old']:.2f} zmax={r['zmax_old']:.2f} D13={r['d13_old']:.3f} -> new=({r['nx']:.2f},{r['ny']:.2f}) d_ctr={r['d_ctr_new']:.2f} zmax={r['zmax_new']:.2f} D13={r['d13_new']:.3f} nrel={r['nrel']}")
            shifted.append(dict(split=sp, tid=r['tid'], shift=r['shift'], old=[r['ox'], r['oy']], new=[r['nx'], r['ny']]))
        if sp == 'train':
            e_old, e_new, xy_old, xy_new = ([], [], [], [])
            for r in sp_rows:
                tid = r['tid']
                if tid not in refs or not r['ok']:
                    continue
                d2 = np.load(ROOT / 'cache2' / 'train' / f'{tid}.npz')
                zr, dr = refs[tid]
                e_old.append(2.0 * np.interp(zr, d2['sz'], d2['sr']) - dr)
                e_new.append(2.0 * np.interp(zr, r['sz_n'], r['sr_n']) - dr)
                g = df_r[df_r['TreeID'] == tid]
                if len(g):
                    zg_r = g['Z'].values
                    xy_old.append(np.hypot(np.interp(zg_r, d2['sz'], d2['sx']) - g['X'].values, np.interp(zg_r, d2['sz'], d2['sy']) - g['Y'].values))
                    xy_new.append(np.hypot(np.interp(zg_r, r['sz_n'], r['sx_n']) - g['X'].values, np.interp(zg_r, r['sz_n'], r['sy_n']) - g['Y'].values))
            ro = float(np.sqrt(np.mean(np.concatenate(e_old) ** 2)))
            rn = float(np.sqrt(np.mean(np.concatenate(e_new) ** 2)))
            xmo = float(np.median(np.concatenate(xy_old)))
            xmn = float(np.median(np.concatenate(xy_new)))
            print(f'  Train GT check: D rmse old={ro:.5f} -> new={rn:.5f} | XY med old={xmo:.4f} -> new={xmn:.4f}')
    out_p = ROOT / 'preds' / 'v16_shifted_ids.json'
    with open(out_p, 'w', encoding='utf-8') as f:
        json.dump(dict(shifted=shifted), f, indent=2)
    print(f'\nSaved {out_p} ({len(shifted)} shifted trees) in {time.time() - t0:.1f}s', flush=True)


# ==========================================================================
# Stage module: refresh_shifted_caches_v16.py (ref16)
# ==========================================================================

'Phase 1.2 (v16): Refresh ALL downstream per-tree caches & `.npz` keys strictly for shifted trees.\n\nReads `preds/v16_shifted_ids.json` from `audit_centerline_v16.py`. For every shifted `(split, tid)` only\n(leaving all unshifted trees untouched):\n  1. `cache/<split>/<tid>.npz` (`prep.one`)\n  2. `cache2/<split>/<tid>.npz` (`prep2.one`)\n  3. `cache6/<split>/<tid>.npz` (`prep6.one`)\n  4. `preds/stem_cyl_v2_<split>.npz` + `cache6_rc/<split>/<tid>.npz` (`prep_rc6.build_one`)\n  5. `preds/fise_sec_<split>.npz` & `preds/fise_sec_v2_<split>.npz`\n  6. `preds/stem_cyl_v3_<split>.npz` & `preds/stem_sway_<split>.npz`\n  7. `preds/stem_cyl_v4_<split>.npz`\n  8. `preds/stem_cyl_v5_<split>.npz`\n  9. `preds/wood3d_prof_<split>.npz` (`prep_cyl3d._extract_tree_cyl3d`)\n\nThen verifies multi-trunk centerline alignment on `stem_cyl_v4_test.npz` (0/45 FI wrong-trunk locks).\n'

def _atomic_update_npz(npz_path: Path, updates: dict):
    d = dict(np.load(npz_path))
    d.update(updates)
    tmp = npz_path.with_name(npz_path.stem + '.tmp.npz')
    np.savez_compressed(tmp, **d)
    os.replace(tmp, npz_path)

def _compute_fise_sec_one(split: str, tid: str, t_meta: dict, d2: dict):
    las = laspy.read(str(DATA / split / 'laz' / f'{tid}.laz'))
    x = np.asarray(las.x, np.float64)
    y = np.asarray(las.y, np.float64)
    z = np.asarray(las.z, np.float64)
    cx0 = np.interp(z, d2['sz'], d2['sx'])
    cy0 = np.interp(z, d2['sz'], d2['sy'])
    rad = np.hypot(x - cx0, y - cy0)
    ang = np.arctan2(y - cy0, x - cx0)
    keep = rad < 0.35
    z, rad, ang = (z[keep], rad[keep], ang[keep])
    gz = np.arange(0.3, float(t_meta['H']) + 0.51, 0.25)
    feats = np.zeros((len(gz), 6), dtype=np.float32)
    bins_all = ((ang + np.pi) / (2 * np.pi) * 16).astype(np.int32) % 16
    order = np.argsort(z)
    zs, rs, bs = (z[order], rad[order], bins_all[order])
    lo = np.searchsorted(zs, gz - 0.25)
    hi = np.searchsorted(zs, gz + 0.25)
    for i, (a, b) in enumerate(zip(lo, hi)):
        d_fb = 2.0 * float(np.interp(gz[i], t_meta['sz'], t_meta['sr']))
        if b - a < 16:
            feats[i] = [d_fb, d_fb, d_fb, d_fb, 0.0, 0.1]
            continue
        r_m, b_m = (rs[a:b], bs[a:b])
        s15, s25, s50, cln, iqrs = ([], [], [], [], [])
        for s in range(16):
            ms = b_m == s
            if ms.sum() >= 3:
                p15, p25, p50, p75 = np.percentile(r_m[ms], [15, 25, 50, 75])
                s15.append(2 * p15)
                s25.append(2 * p25)
                s50.append(2 * p50)
                iq = p75 - p15
                iqrs.append(iq)
                if iq < 0.05:
                    cln.append(2 * p25)
        q15 = float(np.median(s15)) if s15 else d_fb
        q25 = float(np.median(s25)) if s25 else d_fb
        q50 = float(np.median(s50)) if s50 else d_fb
        dc = float(np.median(cln)) if len(cln) >= 3 else q25
        feats[i] = [q15, q25, q50, dc, float(len(cln)) / 16.0, float(np.median(iqrs)) if iqrs else 0.1]
    return {f'{tid}_z': gz.astype(np.float32), f'{tid}_f': feats}

def _compute_fise_sec_v2_one(split: str, tid: str, t_meta: dict, d2: dict):
    H = float(t_meta['H'])
    las = laspy.read(str(DATA / split / 'laz' / f'{tid}.laz'))
    x = np.asarray(las.x, np.float64)
    y = np.asarray(las.y, np.float64)
    z = np.asarray(las.z, np.float64)
    cx0 = np.interp(z, d2['sz'], d2['sx'])
    cy0 = np.interp(z, d2['sz'], d2['sy'])
    dx0 = x - cx0
    dy0 = y - cy0
    rad0 = np.hypot(dx0, dy0)
    keep = rad0 < 0.35
    zk, dxk, dyk, rk, cx0k, cy0k = (z[keep], dx0[keep], dy0[keep], rad0[keep], cx0[keep], cy0[keep])
    angk = np.arctan2(dyk, dxk)
    bins0 = ((angk + np.pi) / (2.0 * np.pi) * 16).astype(np.int32) % 16
    ord_z = np.argsort(zk)
    zs, dxs, dys, rs, bs, cx0s, cy0s = (zk[ord_z], dxk[ord_z], dyk[ord_z], rk[ord_z], bins0[ord_z], cx0k[ord_z], cy0k[ord_z])
    xs, ys = (cx0s + dxs, cy0s + dys)
    gz = np.arange(0.3, H + 0.51, 0.25)
    feats = np.zeros((len(gz), 9), dtype=np.float32)
    lo = np.searchsorted(zs, gz - 0.25)
    hi = np.searchsorted(zs, gz + 0.25)
    for i, (a, b) in enumerate(zip(lo, hi)):
        d_fb = 2.0 * float(np.interp(gz[i], t_meta['sz'], t_meta['sr']))
        if b - a < 16:
            feats[i] = [d_fb, d_fb, d_fb, 0.0, d_fb, 0.05, 0.0, 0.0, d_fb]
            continue
        dx_m, dy_m, r_m, b_m, x_m, y_m = (dxs[a:b], dys[a:b], rs[a:b], bs[a:b], xs[a:b], ys[a:b])
        cx_ref, cy_ref = (float(np.mean(cx0s[a:b])), float(np.mean(cy0s[a:b])))
        ux_all, uy_all, w_all, clean_idx = ([], [], [], [])
        for s in range(16):
            ms = b_m == s
            if ms.sum() >= 3:
                rs_sec = r_m[ms]
                p10, p15, p30, p75 = np.percentile(rs_sec, [10, 15, 30, 75])
                iq = p75 - p15
                in_band = (rs_sec >= p10 - 1e-06) & (rs_sec <= p30 + 1e-06)
                if in_band.any():
                    px, py = (float(np.median(dx_m[ms][in_band])), float(np.median(dy_m[ms][in_band])))
                else:
                    idx_med = int(np.argmin(np.abs(rs_sec - np.percentile(rs_sec, 20))))
                    px, py = (float(dx_m[ms][idx_med]), float(dy_m[ms][idx_med]))
                ux_all.append(px)
                uy_all.append(py)
                w_all.append(1.0 / (iq + 0.02))
                if iq < 0.05:
                    clean_idx.append(len(ux_all) - 1)
        n_pop = len(ux_all)
        az_cov = float(n_pop) / 16.0
        use_idx = clean_idx if len(clean_idx) >= 5 else list(range(n_pop)) if n_pop >= 5 else []
        if use_idx:
            ux_u = np.array([ux_all[j] for j in use_idx], dtype=np.float64)
            uy_u = np.array([uy_all[j] for j in use_idx], dtype=np.float64)
            w_u = np.array([w_all[j] for j in use_idx], dtype=np.float64)
            cx_off, cy_off, R_fit, c_resid = EFS2.fit_reg_circle_irls(ux_u, uy_u, w_u, float(len(use_idx)) / 16.0)
            if np.isfinite(R_fit):
                d_circ = float(np.clip(2.0 * R_fit, 0.01, 0.7))
                c_shift = float(np.hypot(cx_off, cy_off))
            else:
                cx_off, cy_off, d_circ, c_resid, c_shift = (0.0, 0.0, d_fb, 0.05, 0.0)
        else:
            cx_off, cy_off, d_circ, c_resid, c_shift = (0.0, 0.0, d_fb, 0.05, 0.0)
        dx_rc, dy_rc = (x_m - (cx_ref + cx_off), y_m - (cy_ref + cy_off))
        r_rc = np.hypot(dx_rc, dy_rc)
        b_rc = ((np.arctan2(dy_rc, dx_rc) + np.pi) / (2.0 * np.pi) * 16).astype(np.int32) % 16
        s10, s25, cln = ([], [], [])
        for s in range(16):
            ms = b_rc == s
            if ms.sum() >= 3:
                p10, p25, p75 = np.percentile(r_rc[ms], [10, 25, 75])
                s10.append(2.0 * p10)
                s25.append(2.0 * p25)
                if p75 - p10 < 0.05:
                    cln.append(2.0 * p25)
        q10_rc = float(np.median(s10)) if s10 else d_fb
        q25_rc = float(np.median(s25)) if s25 else d_fb
        cmed_rc = float(np.median(cln)) if len(cln) >= 3 else q25_rc
        cfrac_rc = float(len(cln)) / 16.0
        m_ring = r_rc < max(0.5 * d_circ + 0.08, 0.16)
        inner_d = 2.0 * float(np.percentile(r_rc[m_ring], 15)) if m_ring.sum() >= 10 else q10_rc
        feats[i] = [q10_rc, q25_rc, cmed_rc, cfrac_rc, d_circ, c_resid, c_shift, az_cov, inner_d]
    return {f'{tid}_z': gz.astype(np.float32), f'{tid}_f': feats}

def main_ref16():
    t0 = time.time()
    _sp_p = ROOT / 'preds' / 'v16_shifted_ids.json'
    info = json.loads(_sp_p.read_text(encoding='utf-8')) if _sp_p.exists() else {'shifted': []}
    shifted = info['shifted']
    if not shifted:
        print('No shifted trees to refresh.')
        return
    for item in shifted:
        sp, tid = (item['split'], item['tid'])
        print(f'\nRefreshing all caches for shifted ({sp}, {tid})...', flush=True)
        for cache_dir in ('cache', 'cache2', 'cache6', 'cache6_rc'):
            p = ROOT / cache_dir / sp / f'{tid}.npz'
            if p.exists():
                p.unlink()
        print('  prep1:', one_p1((sp, tid)), flush=True)
        print('  prep2:', one_p2((sp, tid)), flush=True)
        print('  prep6:', one_p6((sp, tid, 'cache2', 'cache6')), flush=True)
        trees = SD.load(sp)
        t_meta = trees[tid]
        d2 = np.load(ROOT / 'cache2' / sp / f'{tid}.npz')
        r2 = ST2.extract_tree(sp, tid, t_meta, d2)
        _atomic_update_npz(ROOT / 'preds' / f'stem_cyl_v2_{sp}.npz', {f'{tid}_{k}': v for k, v in r2.items()})
        print(f'  stem_cyl_v2 + prep_rc6:', build_one((sp, tid, r2['zg'], r2['cx'], r2['cy'], r2['gz'], r2['feats'][:, 9])), flush=True)
        _atomic_update_npz(ROOT / 'preds' / f'fise_sec_{sp}.npz', _compute_fise_sec_one(sp, tid, t_meta, d2))
        _atomic_update_npz(ROOT / 'preds' / f'fise_sec_v2_{sp}.npz', _compute_fise_sec_v2_one(sp, tid, t_meta, d2))
        _, f3, g3 = ST3.extract_tree_v3((sp, tid, float(t_meta['H']), r2['zg'], r2['cx'], r2['cy'], r2['gz'], r2['feats'], r2['taper_ab']))
        _atomic_update_npz(ROOT / 'preds' / f'stem_cyl_v3_{sp}.npz', {f'{tid}_f3': f3, f'{tid}_g3': g3})
        _, gz_sw, arr_sw = ESW._one_tree((sp, tid, r2['zg'], r2['cx'], r2['cy'], r2['gz'], r2['feats'][:, 0]))
        _atomic_update_npz(ROOT / 'preds' / f'stem_sway_{sp}.npz', {f'{tid}_gz': gz_sw, f'{tid}_sway': arr_sw})
        r4 = ST4.extract_tree_v4(sp, tid, t_meta, d2)
        c4_upd = {f'{tid}_{k}': v for k, v in r4.items()}
        _atomic_update_npz(ROOT / 'preds' / f'stem_cyl_v4_{sp}.npz', c4_upd)
        r5 = ST5.extract_tree_v5(sp, tid, t_meta, c4_upd)
        _atomic_update_npz(ROOT / 'preds' / f'stem_cyl_v5_{sp}.npz', {f'{tid}_{k}': v for k, v in r5.items()})
        _, zb_w, W_w = PC3._extract_tree_cyl3d((sp, tid, r4['zg'], r4['cx'], r4['cy'], r4['gz'], r4['feats'][:, 0]))
        _atomic_update_npz(ROOT / 'preds' / f'wood3d_prof_{sp}.npz', {f'{tid}_zb': zb_w, f'{tid}_W': W_w})
        print(f'  Completed refresh for ({sp}, {tid}) in {time.time() - t0:.1f}s', flush=True)
    c4_te = np.load(ROOT / 'preds' / 'stem_cyl_v4_test.npz')
    bad = []
    for p in sorted((DATA / 'test' / 'laz').glob('*.laz')):
        tid = p.stem
        if not tid.isdigit():
            continue
        zg, cx, cy, gz, f4 = (c4_te[f'{tid}_zg'], c4_te[f'{tid}_cx'], c4_te[f'{tid}_cy'], c4_te[f'{tid}_gz'], c4_te[f'{tid}_feats'])
        ci = int(np.argmin(np.abs(zg - 1.3)))
        gi = int(np.argmin(np.abs(gz - 1.3)))
        h = laspy.open(str(p)).header
        bx, by = (0.5 * (h.mins[0] + h.maxs[0]), 0.5 * (h.mins[1] + h.maxs[1]))
        dist = float(np.hypot(cx[ci] - bx, cy[ci] - by))
        if tid == '226':
            print(f'\nVERIFY Tree 226 stem_cyl_v4_test: cx,cy@1.3=({cx[ci]:.3f},{cy[ci]:.3f}) dist_ctr={dist:.3f}m env_c@1.3={f4[gi, 9]:.4f}m c50@1.3={f4[gi, 0]:.4f}m')
        if dist > 1.5:
            las = laspy.read(str(p))
            x, y, z = (np.asarray(las.x), np.asarray(las.y), np.asarray(las.z))
            m = (z - z.min() > 1.0) & (z - z.min() < 5.0)
            if (np.hypot(x[m] - bx, y[m] - by) < 0.8).sum() > 5000:
                bad.append((tid, round(dist, 2)))
    print(f'VERIFY FI test potential wrong-trunk locks: {len(bad)} -> {bad}')
    assert len(bad) == 0, f'Unexpected wrong-trunk lock remains: {bad}'

P1 = SimpleNamespace(BIN=BIN_p1, NSECT=NSECT, RHO_EDGES=RHO_EDGES, features=features_p1, main=main_p1, one=one_p1)
P2 = SimpleNamespace(BANDS=BANDS, BIN=BIN_p2, crown_axis=crown_axis, features=features_p2, main=main_p2, one=one_p2)
P6 = SimpleNamespace(BIN=BIN_p6, EBANDS=EBANDS, NS=NS, SZ=SZ, main=main_p6, one=one_p6, relief=relief, surface=surface)
PR6 = SimpleNamespace(build_one=build_one, build_split=build_split, main=main_pr6)
PNO = SimpleNamespace(build_tree=build_tree, fit_class4_axis=fit_class4_axis, is_no=is_no, main=main_pno)
AUD16 = SimpleNamespace(_audit_one=_audit_one, main=main_aud16)
REF16 = SimpleNamespace(_atomic_update_npz=_atomic_update_npz, _compute_fise_sec_one=_compute_fise_sec_one, _compute_fise_sec_v2_one=_compute_fise_sec_v2_one, main=main_ref16)

if __name__ == "__main__":
    if "--stage" not in sys.argv and ("-h" in sys.argv or "--help" in sys.argv):
        print("usage:", Path(sys.argv[0]).name, "--stage {prep1,prep2,prep6,rc6,no,audit16,refresh16} [stage args...]")
        raise SystemExit(0)
    _ap = argparse.ArgumentParser(add_help=False)
    _ap.add_argument("--stage", choices=["prep1", "prep2", "prep6", "rc6", "no", "audit16", "refresh16"], required=True)
    _a, _rest = _ap.parse_known_args()
    sys.argv = [sys.argv[0], *_rest]
    if _a.stage == "prep1":
        main_p1()
    elif _a.stage == "prep2":
        main_p2()
    elif _a.stage == "prep6":
        main_p6()
    elif _a.stage == "rc6":
        main_pr6()
    elif _a.stage == "no":
        main_pno()
    elif _a.stage == "audit16":
        main_aud16()
    elif _a.stage == "refresh16":
        main_ref16()
