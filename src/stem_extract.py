"""Stem multi-seed fitting, calibration, evaluation diagnostics, and geometric feature extractors."""
import os
os.environ["PYTHONWARNINGS"] = "ignore"

import argparse
import re
import sys
import time
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import laspy
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
warnings.filterwarnings("ignore")


def _S3():
    from stem_helpers import S3
    return S3


def _S4():
    from stem_helpers import S4
    return S4


def _S6():
    from stem_helpers import S6
    return S6


# ==========================================================================
# Stage module: stem.py (st0)
# ==========================================================================

'Stem axis + radius tracking for single-tree point clouds (FOR-wood).\n\nfit_stem(P) -> dict(z, x, y, r, ok, n): per 5-cm slab centre z, the smoothed stem-axis centre (x, y), the smoothed stem radius r,\nwhether the slab had an accepted circle fit, and the number of points used. RANSAC circle fits in slabs, tracked upward and\ndownward from a robust start near breast height, adaptive slab thickness for sparse (UAV) clouds, then robust smoothing.'

STEP = 0.05

def circle_lsq(Q):
    """Kasa algebraic fit, then 5 Gauss-Newton steps on geometric distance."""
    x, y = (Q[:, 0], Q[:, 1])
    A = np.column_stack([x, y, np.ones_like(x)])
    bvec = x * x + y * y
    try:
        c = np.linalg.lstsq(A, bvec, rcond=None)[0]
    except np.linalg.LinAlgError:
        return None
    cx, cy = (c[0] / 2, c[1] / 2)
    r = np.sqrt(max(c[2] + cx * cx + cy * cy, 1e-12))
    for _ in range(5):
        dx, dy = (x - cx, y - cy)
        d = np.hypot(dx, dy) + 1e-12
        J = np.column_stack([-dx / d, -dy / d, -np.ones_like(d)])
        res = d - r
        try:
            step = np.linalg.lstsq(J, -res, rcond=None)[0]
        except np.linalg.LinAlgError:
            break
        cx, cy, r = (cx + step[0], cy + step[1], r + step[2])
        if np.abs(step).max() < 1e-05:
            break
    return (cx, cy, abs(r))

def ransac_circle(Q, rmin, rmax, tol, rng, iters=300, center_hint=None, max_shift=None):
    n = len(Q)
    if n < 6:
        return None
    i = rng.integers(0, n, size=(iters, 3))
    p1, p2, p3 = (Q[i[:, 0]], Q[i[:, 1]], Q[i[:, 2]])
    ax, ay, bx, by, cx_, cy_ = (p1[:, 0], p1[:, 1], p2[:, 0], p2[:, 1], p3[:, 0], p3[:, 1])
    d = 2 * (ax * (by - cy_) + bx * (cy_ - ay) + cx_ * (ay - by))
    ok = np.abs(d) > 1e-09
    a2, b2, c2 = (ax * ax + ay * ay, bx * bx + by * by, cx_ * cx_ + cy_ * cy_)
    ux = np.where(ok, (a2 * (by - cy_) + b2 * (cy_ - ay) + c2 * (ay - by)) / np.where(ok, d, 1), np.nan)
    uy = np.where(ok, (a2 * (cx_ - bx) + b2 * (ax - cx_) + c2 * (bx - ax)) / np.where(ok, d, 1), np.nan)
    rr = np.hypot(ax - ux, ay - uy)
    good = ok & (rr >= rmin) & (rr <= rmax)
    if center_hint is not None and max_shift is not None:
        good &= np.hypot(ux - center_hint[0], uy - center_hint[1]) <= max_shift
    if not good.any():
        return None
    ux, uy, rr = (ux[good], uy[good], rr[good])
    best, best_n = (None, -1)
    for s in range(0, len(ux), 64):
        D = np.abs(np.hypot(Q[None, :, 0] - ux[s:s + 64, None], Q[None, :, 1] - uy[s:s + 64, None]) - rr[s:s + 64, None])
        cnt = (D < tol).sum(1)
        k = int(cnt.argmax())
        if cnt[k] > best_n:
            best_n, best = (int(cnt[k]), (ux[s + k], uy[s + k], rr[s + k]))
    inl = np.abs(np.hypot(Q[:, 0] - best[0], Q[:, 1] - best[1]) - best[2]) < tol
    if inl.sum() < 6:
        return None
    f = circle_lsq(Q[inl])
    if f is None or not rmin <= f[2] <= rmax:
        return None
    inl = np.abs(np.hypot(Q[:, 0] - f[0], Q[:, 1] - f[1]) - f[2]) < tol
    ang = np.arctan2(Q[inl, 1] - f[1], Q[inl, 0] - f[0])
    cov = len(np.unique(((ang + np.pi) / (2 * np.pi) * 12).astype(int) % 12)) / 12
    return dict(x=f[0], y=f[1], r=f[2], inliers=int(inl.sum()), n=n, frac=float(inl.mean()), cov=cov)

def _start(P, rng, hint=None):
    """Robust first stem fit between 0.8 and 3 m above the lowest points. The hint is the XY median of the low points (a segmented
    single tree's base); slabs widen until they hold enough points (sparse UAV clouds); circles must sit near the hint."""
    best = None
    zmin = np.percentile(P[:, 2], 0.5)
    low = P[(P[:, 2] > zmin + 0.3) & (P[:, 2] < zmin + 1.8), :2]
    if hint is None:
        hint = np.median(low, 0) if len(low) >= 10 else np.median(P[:, :2], 0)
    for z0 in np.arange(zmin + 0.8, zmin + 3.0, 0.2):
        for half in (0.1, 0.2, 0.3):
            m = np.abs(P[:, 2] - z0) < half
            Q = P[m, :2]
            Q = Q[np.hypot(Q[:, 0] - hint[0], Q[:, 1] - hint[1]) < 0.6]
            if len(Q) >= 40:
                break
        if len(Q) < 15:
            continue
        if len(Q) > 20000:
            Q = Q[rng.choice(len(Q), 20000, replace=False)]
        sparse = len(Q) < 400
        f = ransac_circle(Q, 0.025, 0.45, 0.025 if sparse else 0.012, rng, iters=500, center_hint=hint, max_shift=0.45)
        if f and (best is None or f['inliers'] * f['cov'] > best['inliers'] * best['cov']):
            best = dict(f, z=z0, sparse=sparse)
    return best

def candidate_hints(P, k=4):
    """Start hints: low-point XY median, treetop XY median, bbox center + near-center peak, and densest XY cells of 0.5-2.5 m."""
    zmin = np.percentile(P[:, 2], 0.5)
    H = np.percentile(P[:, 2], 99.95)
    bx = 0.5 * float(P[:, 0].min() + P[:, 0].max())
    by = 0.5 * float(P[:, 1].min() + P[:, 1].max())
    low = P[(P[:, 2] > zmin + 0.3) & (P[:, 2] < zmin + 1.8), :2]
    hints = []
    if len(low) >= 10:
        hints.append(np.median(low, 0))
    top = P[P[:, 2] > H - 1.0, :2]
    if len(top) >= 5:
        hints.append(np.median(top, 0))
    hints.append(np.array([bx, by], dtype=np.float64))
    sl = P[(P[:, 2] > zmin + 0.5) & (P[:, 2] < zmin + 2.5), :2]
    if len(sl) >= 50:
        lo = sl.min(0)
        idx = ((sl - lo) / 0.1).astype(int)
        nx, ny = idx.max(0) + 1
        Hh = np.zeros((nx, ny))
        np.add.at(Hh, (idx[:, 0], idx[:, 1]), 1)
        from scipy.ndimage import maximum_filter, uniform_filter
        Hs = uniform_filter(Hh, 3)
        pk = (Hs == maximum_filter(Hs, 7)) & (Hs > 0)
        cand = np.argwhere(pk)
        vals = Hs[pk]
        if len(cand):
            cxy = lo + (cand + 0.5) * 0.1
            near_ctr = np.hypot(cxy[:, 0] - bx, cxy[:, 1] - by) <= 1.2
            if near_ctr.any():
                ni = np.flatnonzero(near_ctr)
                j_ctr = int(ni[np.argmax(vals[near_ctr])])
                hints.append(cxy[j_ctr])
            for j in np.argsort(-vals)[:k]:
                hints.append(cxy[j])
    out = []
    for h in hints:
        if all((np.hypot(*h - o) > 0.25 for o in out)):
            out.append(h)
    return out

def fit_stem_multi(P, seed=0):
    """Run fit_stem from each candidate hint; prefer dense trunks well-centered and reaching the tree top."""
    zmin = float(np.percentile(P[:, 2], 0.5))
    H = float(np.percentile(P[:, 2], 99.95))
    bx = 0.5 * float(P[:, 0].min() + P[:, 0].max())
    by = 0.5 * float(P[:, 1].min() + P[:, 1].max())
    top_pts = P[P[:, 2] > H - 1.5, :2]
    top_xy = np.median(top_pts, axis=0) if len(top_pts) >= 5 else np.array([bx, by], dtype=np.float64)
    best, best_s = (None, -1.0)
    for h in candidate_hints(P, k=4):
        st = fit_stem(P, seed=seed, hint=h)
        rel = st.get('reliable', np.zeros(0, dtype=bool))
        n_rel = int(rel.sum())
        if n_rel <= 0:
            sc = 0.0
        else:
            sz = st['z']
            m_lo = rel & (sz >= zmin + 0.5) & (sz <= zmin + 5.0)
            sx0 = float(np.median(st['x'][m_lo])) if m_lo.any() else float(np.median(st['x'][rel]))
            sy0 = float(np.median(st['y'][m_lo])) if m_lo.any() else float(np.median(st['y'][rel]))
            d_ctr = float(np.hypot(sx0 - bx, sy0 - by))
            d_top = float(np.hypot(sx0 - float(top_xy[0]), sy0 - float(top_xy[1])))
            col = P[np.hypot(P[:, 0] - sx0, P[:, 1] - sy0) < 1.0, 2]
            z_col_max = float(np.percentile(col, 99.5)) if len(col) >= 20 else float(sz[rel].max())
            top_reach = float(np.clip((z_col_max - (H - 3.0)) / 3.0, 0.2, 1.0))
            ctr_wt = 1.0 / (1.0 + (max(0.0, d_ctr - 1.0) / 1.0) ** 2)
            sc = float(n_rel) * top_reach * ctr_wt / (1.0 + 0.15 * d_top)
        if sc > best_s:
            best, best_s = (st, sc)
    return best if best is not None else fit_stem(P, seed=seed)

def fit_stem(P, seed=0, zmax=None, hint=None):
    rng = np.random.default_rng(seed)
    top = P[:, 2].max() if zmax is None else zmax
    zs = np.arange(max(P[:, 2].min(), 0.0) + 0.1, top, STEP)
    order = np.argsort(P[:, 2])
    Pz = P[order]
    zsort = Pz[:, 2]
    st = _start(P, rng, hint)
    out = {z: None for z in zs}
    if st is None:
        return _finish(zs, out, H=float(np.percentile(P[:, 2], 99.95)))

    def slab(zc, half):
        a, b = np.searchsorted(zsort, [zc - half, zc + half])
        return Pz[a:b, :2]

    def track(z_list, cx, cy, r):
        miss = 0
        for z in z_list:
            half = 0.05
            Q = slab(z, half)
            Q = Q[np.hypot(Q[:, 0] - cx, Q[:, 1] - cy) < r + 0.12] if len(Q) else Q
            while len(Q) < 25 and half < 0.3:
                half += 0.05
                Q = slab(z, half)
                Q = Q[np.hypot(Q[:, 0] - cx, Q[:, 1] - cy) < r + 0.12] if len(Q) else Q
            if len(Q) > 8000:
                Q = Q[rng.choice(len(Q), 8000, replace=False)]
            tol = max(0.006, 0.08 * r) if len(Q) >= 400 else max(0.02, 0.12 * r)
            f = ransac_circle(Q, max(0.012, 0.6 * r), 1.1 * r + 0.005, tol, rng, iters=250, center_hint=(cx, cy), max_shift=0.03 + 0.4 * r)
            if f is not None and f['frac'] > 0.15 and (f['inliers'] >= 8):
                out[z] = dict(f, half=half)
                cx, cy = (f['x'], f['y'])
                r = 0.7 * r + 0.3 * f['r']
                miss = 0
            else:
                miss += 1
                if miss > 60:
                    break
    up = [z for z in zs if z >= st['z']]
    down = [z for z in zs[::-1] if z < st['z']]
    track(up, st['x'], st['y'], st['r'])
    track(down, st['x'], st['y'], st['r'])
    return _finish(zs, out, H=float(np.percentile(P[:, 2], 99.95)))

def _robust_smooth(z, v, w, frac_m=0.6, it=3):
    """Tricube-weighted local linear fit with robustness iterations (LOWESS in metres)."""
    zs = z.copy()
    est = np.interp(zs, z, v)
    rw = np.ones_like(v)
    for _ in range(it):
        out = np.empty_like(z)
        for i, z0 in enumerate(z):
            d = np.abs(z - z0) / frac_m
            k = d < 1
            ww = w[k] * rw[k] * (1 - d[k] ** 3) ** 3
            if ww.sum() < 1e-09:
                out[i] = est[i]
                continue
            A = np.column_stack([np.ones(k.sum()), z[k] - z0])
            try:
                beta = np.linalg.lstsq(A * ww[:, None] ** 0.5, v[k] * ww ** 0.5, rcond=None)[0]
                out[i] = beta[0]
            except np.linalg.LinAlgError:
                out[i] = est[i]
        res = v - out
        s = np.median(np.abs(res)) + 1e-09
        u = res / (6 * s)
        rw = np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0.0)
        est = out
    return est

def _taper_fit(z, r, w, H):
    """Weighted fit r = a * (H - z)^p on reliable slabs (p clipped to [0.4, 1.4]); returns a callable."""
    k = H - z > 0.3
    if k.sum() < 5:
        return None
    lx, ly = (np.log(H - z[k]), np.log(r[k]))
    ww = w[k]
    A = np.column_stack([np.ones(k.sum()), lx])
    beta = np.linalg.lstsq(A * ww[:, None] ** 0.5, ly * ww ** 0.5, rcond=None)[0]
    pexp = float(np.clip(beta[1], 0.4, 1.4))
    la = float(np.average(ly - pexp * lx, weights=ww))
    return lambda zz: np.exp(la) * np.clip(H - np.asarray(zz), 0.0, None) ** pexp

def _finish(zs, out, H=None):
    ok = np.array([out[z] is not None for z in zs])
    res = dict(z=zs, ok=ok, x=np.full(len(zs), np.nan), y=np.full(len(zs), np.nan), r=np.full(len(zs), np.nan), cov=np.zeros(len(zs)), inl=np.zeros(len(zs)), r_raw=np.full(len(zs), np.nan), reliable=np.zeros(len(zs), bool))
    if ok.sum() < 3:
        return res
    H = float(zs.max()) if H is None else H
    zf = zs[ok]
    X = np.array([out[z]['x'] for z in zf])
    Y = np.array([out[z]['y'] for z in zf])
    R = np.array([out[z]['r'] for z in zf])
    C = np.array([out[z]['cov'] for z in zf])
    I = np.array([out[z]['inliers'] for z in zf])
    F = np.array([out[z]['frac'] for z in zf])
    w = np.clip(C, 0.1, 1) * np.sqrt(np.clip(I, 1, None))
    xs, ys = (_robust_smooth(zf, X, w, 0.8), _robust_smooth(zf, Y, w, 0.8))
    rs = _robust_smooth(zf, R, w * np.clip(C, 0.1, 1), 1.2)
    rel = (C >= 0.4) & (F >= 0.25) & (np.abs(R - rs) < 0.15 * rs + 0.004)
    ztop = zf.min()
    for zz in zf:
        win = (zf > zz - 1.0) & (zf <= zz)
        if win.sum() >= 5 and rel[win].mean() >= 0.5:
            ztop = zz
    sel = rel & (zf >= min(1.0, ztop - 1.0)) & (zf <= ztop)
    tap = _taper_fit(zf[sel], R[sel], w[sel], H) if sel.sum() >= 5 else None
    r_final = np.interp(zs, zf, rs)
    if tap is not None:
        model = tap(zs)
        below = zs <= ztop
        r_final = np.where(below, np.clip(r_final, 0.85 * model, 1.15 * model), model)
        r_final = np.where(zs < 1.3, np.interp(zs, zf, rs), r_final)
    up = zs >= 1.3
    if up.any():
        idx = np.where(up)[0]
        cur = r_final[idx[0]]
        for j in idx:
            cur = min(cur + 0.003, r_final[j]) if np.isfinite(r_final[j]) else cur
            r_final[j] = min(r_final[j], cur) if np.isfinite(r_final[j]) else cur
    res['r'] = np.maximum(r_final, 0.005)
    lo, hi = (zf.min(), zf.max())
    inside = (zs >= lo) & (zs <= hi)
    res['x'][inside] = np.interp(zs[inside], zf, xs)
    res['y'][inside] = np.interp(zs[inside], zf, ys)
    res['x'][zs > hi], res['y'][zs > hi] = (xs[-1], ys[-1])
    res['x'][zs < lo], res['y'][zs < lo] = (xs[0], ys[0])
    res['r_raw'][ok] = R
    res['cov'][ok] = C
    res['inl'][ok] = I
    res['reliable'][np.where(ok)[0][rel]] = True
    res['z_top_fit'] = hi
    res['z_bot_fit'] = lo
    res['z_crown'] = float(ztop)
    res['H'] = H
    res['taper_ok'] = tap is not None
    return res


# ==========================================================================
# Stage module: stem_diam.py (sd)
# ==========================================================================

"Stem profile (diameter vs height) for FOR-wood: geometric fit (stem.py, cached by prep.py) + a learned residual correction.\n\nusage: python src/stem_diam.py cv            grouped 5-fold CV of the correction, RMSE by source vs the raw fit\n       python src/stem_diam.py fit [--tag v1] train on all trees and write preds/stem_<tag>.csv for the test trees\nThe correction is a HistGradientBoostingRegressor on D_ref - D_fit with features from the fitted profile and the tree's source\n(the source is read from the TreeID pattern: numeric = FI, plotN_treeN = NO, center/edge/north/road/west_N = SE)."

def source_of(tid):
    if re.fullmatch('\\d+', tid):
        return 'FI'
    if re.fullmatch('plot\\d+_tree\\d+', tid):
        return 'NO'
    return 'SE'

def load(split):
    out = {}
    for f in sorted((ROOT / 'cache' / split).glob('*.npz')):
        d = np.load(f)
        out[f.stem] = {k: d[k] for k in ('sz', 'sr', 'srel', 'H', 'n_points', 'z_crown')}
    return out

def feats(t, tid, z):
    z = np.asarray(z, float)
    H = float(t['H'])
    sz, sr = (t['sz'], t['sr'])
    dfit = 2 * np.interp(z, sz, sr)
    dbh = 2 * np.interp(1.3, sz, sr)
    relw = np.array([t['srel'][(sz > zz - 0.5) & (sz < zz + 0.5)].mean() if ((sz > zz - 0.5) & (sz < zz + 0.5)).any() else 0 for zz in z])
    s = source_of(tid)
    zc = float(t['z_crown']) if np.isfinite(t['z_crown']) else H
    return (np.column_stack([dfit, z, z / H, np.full(len(z), H), np.full(len(z), dbh), relw, np.full(len(z), zc / H), (z > zc).astype(float), np.full(len(z), np.log10(float(t['n_points']))), np.full(len(z), s == 'FI'), np.full(len(z), s == 'NO'), np.full(len(z), s == 'SE')]), dfit)

def train_rows(trees, refs):
    X, y, d0, g, src = ([], [], [], [], [])
    for tid, r in refs.groupby('TreeID'):
        if tid not in trees:
            continue
        F, dfit = feats(trees[tid], tid, r.Z.values)
        X.append(F)
        y.append(r.D.values - dfit)
        d0.append(dfit)
        g += [tid] * len(r)
        src += [source_of(tid)] * len(r)
    return (np.vstack(X), np.concatenate(y), np.concatenate(d0), np.array(g), np.array(src))

def model():
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, random_state=0)

def main_sd():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'cv'
    tag = sys.argv[sys.argv.index('--tag') + 1] if '--tag' in sys.argv else 'v1'
    lab = sys.argv[sys.argv.index('--labels') + 1] if '--labels' in sys.argv else DATA / 'train/stem_references.csv'
    refs = pd.read_csv(lab).dropna(subset=['Z', 'D'])
    refs['TreeID'] = refs.TreeID.astype(str)
    trees = load('train')
    X, y, d0, g, src = train_rows(trees, refs)
    dref = y + d0
    if mode == 'cv':
        fold = np.array([zlib.crc32(t.encode()) % 5 for t in g])
        pred = np.zeros(len(y))
        for k in range(5):
            m = model().fit(X[fold != k], y[fold != k])
            pred[fold == k] = m.predict(X[fold == k])
        for name, est in (('raw fit', d0), ('fit + GBM', np.maximum(d0 + pred, 0.005))):
            e = est - dref
            per = {s: round(float(np.sqrt(np.mean(e[src == s] ** 2))), 4) for s in ('FI', 'SE', 'NO')}
            print(f'{name:10s} RMSE {np.sqrt(np.mean(e ** 2)):.4f} MAE {np.mean(np.abs(e)):.4f} bias {e.mean():+.4f} | {per}')
    else:
        m = model().fit(X, y)
        test = load('test')
        rows = []
        for tid, t in test.items():
            H = float(t['H'])
            zz = np.unique(np.round(np.concatenate([[0.6, 1.3, 2.0], np.arange(0.3, H + 0.5, 0.1)]), 3))
            F, dfit = feats(t, tid, zz)
            D = np.maximum(dfit + m.predict(F), 0.005)
            rows += [(tid, float(a), round(float(b), 5)) for a, b in zip(zz, D)]
        (ROOT / 'preds').mkdir(exist_ok=True)
        pd.DataFrame(rows, columns=['TreeID', 'Z', 'D']).to_csv(ROOT / 'preds' / f'stem_{tag}.csv', index=False)
        print('test trees', len(test), 'rows', len(rows))


# ==========================================================================
# Stage module: eval_stem.py (es)
# ==========================================================================

"Stem profile CV scored the way the 9 Nov scorer does it (Participation page, 'Stem profile'):\n  evaluation heights 0.6, 1.3, 2, 3, ... m (every metre) within the height range of each tree's reference profile; the submitted\n  profile is linearly interpolated there and NOT extended: an evaluation height outside [lowest, highest submitted Z] scores D = 0.\n  RMSE (Stem) = root mean square diameter error over all evaluation heights of all trees (pooled); Bias = mean(pred - ref).\nThe reference diameter at an evaluation height is linearly interpolated from the tree's reference rows (mode 'interp'); mode\n'rows' scores at the reference rows' own Z instead (robustness check).\n\nOut-of-fold profiles: the GBM correction (stem_diam.model) is trained on the reference rows of the other 4 folds (crc32 % 5, as in\nstem_diam.py cv) and predicts each held-out tree's profile on the same height grid the test submission uses.\nTest-mix estimate: per-source MSE weighted by the expected number of evaluation heights per source on the 64 test trees\n(reference top estimated as the training median ratio top/H per source times the test tree's H).\nCI: per-source (stratified) tree bootstrap, paired between methods.\nusage: python src/eval_stem.py\n"

V1 = DATA / 'train/stem_references.csv'

V2 = DATA / 'train/stem_references.csv'

SRC = ('FI', 'SE', 'NO')

def iso_dec(y, w):
    """weighted non-increasing isotonic regression (pool adjacent violators)"""
    v, ww, n = ([], [], [])
    for yi, wi in zip(y, w):
        v.append(yi)
        ww.append(wi)
        n.append(1)
        while len(v) > 1 and v[-2] < v[-1]:
            t = ww[-2] + ww[-1]
            v[-2] = (v[-2] * ww[-2] + v[-1] * ww[-1]) / t
            ww[-2] = t
            n[-2] += n[-1]
            v.pop()
            ww.pop()
            n.pop()
    return np.repeat(v, n)

def read_refs(path):
    r = pd.read_csv(path).dropna(subset=['Z', 'D'])
    r['TreeID'] = r.TreeID.astype(str)
    return ({k: (g.Z.values[np.argsort(g.Z.values)], g.D.values[np.argsort(g.Z.values)]) for k, g in r.groupby('TreeID')}, r)

def grid(t, top_pad):
    H = float(t['H'])
    return np.unique(np.round(np.concatenate([[0.6, 1.3, 2.0], np.arange(0.3, H + top_pad, 0.1)]), 3))

def oof_profiles(trees, label_path, top_pad, model=model, post=None):
    """{tid: (z, D)} out-of-fold over the trees that have labels in label_path"""
    _, r = read_refs(label_path)
    X, y, d0, g, src = train_rows(trees, r)
    tids = sorted(set(g))
    fold_t = {t: zlib.crc32(t.encode()) % 5 for t in tids}
    fold = np.array([fold_t[t] for t in g])
    out = {}
    for k in range(5):
        m = model().fit(X[fold != k], y[fold != k])
        for t in (t for t in tids if fold_t[t] == k):
            z = grid(trees[t], top_pad)
            F, dfit = feats(trees[t], t, z)
            D = np.maximum(dfit + m.predict(F), 0.005)
            out[t] = (z, post(z, D) if post else D)
    return out

def eval_points(ref, prof, mode='interp'):
    """errors (pred - ref) at the scorer's evaluation heights for one tree, and the count of uncovered heights"""
    zr, dr = ref
    zp, dp = prof
    if mode == 'interp':
        h = np.concatenate([[0.6, 1.3], np.arange(2.0, np.floor(zr.max()) + 1e-09, 1.0)])
        h = h[(h >= zr.min() - 1e-09) & (h <= zr.max() + 1e-09)]
        d_ref = np.interp(h, zr, dr)
    else:
        h, d_ref = (zr, dr)
    cov = (h >= zp.min() - 1e-09) & (h <= zp.max() + 1e-09)
    d_pred = np.where(cov, np.interp(h, zp, dp), 0.0)
    return (d_pred - d_ref, int((~cov).sum()))

def errors(refs, profs, mode='interp'):
    """{tid: error array}"""
    return {t: eval_points(refs[t], profs[t], mode)[0] for t in profs if t in refs}

def test_weights(trees_train, refs, trees_test):
    """expected number of evaluation heights per source on the test trees"""
    w = {}
    for s in SRC:
        ratio = np.median([refs[t][0].max() / float(trees_train[t]['H']) for t in refs if t in trees_train and source_of(t) == s])
        n = 0
        for t, tt in trees_test.items():
            if source_of(t) != s:
                continue
            top = ratio * float(tt['H'])
            n += 2 + max(0, int(np.floor(top)) - 1)
        w[s] = n
    return w

def summary(err, w_test=None, idx=None):
    """pooled RMSE / MAE / bias over the trees (optionally a bootstrap index per source), plus per source and test-mix RMSE"""
    per = {}
    for s in SRC:
        ks = sorted((t for t in err if source_of(t) == s))
        sel = [ks[i] for i in idx[s]] if idx is not None else ks
        per[s] = np.concatenate([err[t] for t in sel]) if sel else np.zeros(0)
    e = np.concatenate([per[s] for s in SRC])
    out = dict(rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(np.abs(e))), bias=float(np.mean(e)), **{f'rmse_{s}': float(np.sqrt(np.mean(per[s] ** 2))) for s in SRC})
    if w_test:
        mse = {s: np.mean(per[s] ** 2) for s in SRC}
        out['rmse_testmix'] = float(np.sqrt(sum((w_test[s] * mse[s] for s in SRC)) / sum(w_test.values())))
    return out

def boot_idx(err, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    cnt = {s: sum((1 for t in err if source_of(t) == s)) for s in SRC}
    return [{s: rng.integers(0, cnt[s], cnt[s]) for s in SRC} for _ in range(n)]

def fmt(d):
    return ' '.join((f'{k} {v:.4f}' if 'bias' not in k else f'{k} {v:+.4f}' for k, v in d.items()))

def main_es():
    trees = load('train')
    test = load('test')
    refs2, _ = read_refs(V2)
    w = test_weights(trees, refs2, test)
    print('test eval heights per source (est.)', w)
    runs = {'v7 (1014269): v1-label GBM, grid to H': oof_profiles(trees, V1, 0.0), 'v8a = v8b: v2-label GBM, grid to H+0.5': oof_profiles(trees, V2, 0.5)}
    errs = {k: errors(refs2, p) for k, p in runs.items()}
    for k, p in runs.items():
        unc = sum((eval_points(refs2[t], p[t])[1] for t in p if t in refs2))
        n = sum((len(e) for e in errs[k].values()))
        print(f'{k}: {fmt(summary(errs[k], w))} | uncovered {unc}/{n}')
        print(f"   rows mode: {fmt(summary(errors(refs2, p, 'rows'), w))}")
    base = list(errs)[0]
    cand = list(errs)[1]
    bi = boot_idx(errs[base])
    for key in ('rmse', 'rmse_testmix'):
        d = [summary(errs[cand], w, i)[key] - summary(errs[base], w, i)[key] for i in bi]
        print(f'd {key} (v8b - v7): {summary(errs[cand], w)[key] - summary(errs[base], w)[key]:+.4f} [95% boot {np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}]')
    e = errs[cand]
    sse = sorted(((float(np.sum(v ** 2)), t, len(v), float(np.sqrt(np.mean(v ** 2)))) for t, v in e.items()), reverse=True)
    tot = sum((x[0] for x in sse))
    print(f'top trees by squared error (share of total): ' + ', '.join((f'{t} {s / tot:.0%} (n {n}, rmse {r:.3f})' for s, t, n, r in sse[:10])))


# ==========================================================================
# Stage module: eval_stem_var.py (ev)
# ==========================================================================

'Nested CV of stem-profile variants vs v8b (scored like the 9 Nov scorer, see eval_stem.py).\n\nVariants (all out-of-fold, folds = crc32 % 5 by tree):\n  v8b       GBM correction of the fitted profile (stem_diam.model / feats), v2 labels, grid to H + 0.5 m\n  honly     GBM on D directly from height-only features (z, z/H, H, z_crown/H, source): an allometric taper\n  blend     D = (1 - lam_s) v8b + lam_s honly, lam_s per source chosen nested (on the other 4 folds)\n  iso       non-increasing isotonic fit of the v8b profile (point-count free, unweighted), per source on/off chosen nested\n  blend+iso both chosen jointly per source, nested (= v8c, src/stem_final.py)\nNested pick: for each outer fold the setting with the lowest MSE on the other folds (per source); held-out errors are kept.\nCI: paired, per-source stratified tree bootstrap of (variant - v8b) in pooled RMSE and in the test-mix RMSE.\nusage: python src/eval_stem_var.py\n'

LAMS = np.round(np.arange(0, 1.01, 0.1), 2)

def honly_feats(t, tid, z):
    z = np.asarray(z, float)
    H = float(t['H'])
    s = source_of(tid)
    zc = float(t['z_crown']) if np.isfinite(t['z_crown']) else H
    return np.column_stack([z, z / H, np.full(len(z), H), np.full(len(z), zc / H), np.full(len(z), s == 'FI'), np.full(len(z), s == 'NO'), np.full(len(z), s == 'SE')])

def oof_honly(trees, label_path, top_pad=0.5):
    _, r = read_refs(label_path)
    X, y, g = ([], [], [])
    for tid, gr in r.groupby('TreeID'):
        if tid not in trees:
            continue
        X.append(honly_feats(trees[tid], tid, gr.Z.values))
        y.append(gr.D.values)
        g += [tid] * len(gr)
    X, y, g = (np.vstack(X), np.concatenate(y), np.array(g))
    tids = sorted(set(g))
    ft = {t: zlib.crc32(t.encode()) % 5 for t in tids}
    fold = np.array([ft[t] for t in g])
    out = {}
    for k in range(5):
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, random_state=0).fit(X[fold != k], y[fold != k])
        for t in (t for t in tids if ft[t] == k):
            z = grid(trees[t], top_pad)
            out[t] = (z, np.maximum(m.predict(honly_feats(trees[t], t, z)), 0.005))
    return out

def nested(err_by_setting, per_source=True):
    """err_by_setting: {setting: {tid: err array}} -> held-out {tid: err array} and the picks per fold/source"""
    sets = list(err_by_setting)
    tids = sorted(err_by_setting[sets[0]])
    ft = {t: zlib.crc32(t.encode()) % 5 for t in tids}
    out, picks = ({}, [])
    for k in range(5):
        for s in SRC if per_source else (None,):
            tr = [t for t in tids if ft[t] != k and (s is None or source_of(t) == s)]
            te = [t for t in tids if ft[t] == k and (s is None or source_of(t) == s)]
            mse = {v: np.mean(np.concatenate([err_by_setting[v][t] for t in tr]) ** 2) for v in sets}
            b = min(mse, key=mse.get)
            picks.append((k, s, b))
            for t in te:
                out[t] = err_by_setting[b][t]
    return (out, picks)

def compare(name, err, base, w, bi):
    s = summary(err, w)
    line = f'{name:34s} {fmt(s)}'
    if err is not base:
        for key in ('rmse', 'rmse_testmix'):
            d = np.array([summary(err, w, i)[key] - summary(base, w, i)[key] for i in bi])
            line += f' | d {key} {s[key] - summary(base, w)[key]:+.4f} [{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}]'
    print(line, flush=True)

def main_ev():
    trees = load('train')
    test = load('test')
    refs2, _ = read_refs(V2)
    w = test_weights(trees, refs2, test)
    p8 = oof_profiles(trees, V2, 0.5)
    ph = oof_honly(trees, V2)
    e8 = errors(refs2, p8)
    bi = boot_idx(e8)
    compare('v8b', e8, e8, w, bi)
    compare('honly (no point-cloud diameter)', errors(refs2, ph), e8, w, bi)
    bl = {lam: errors(refs2, {t: (p8[t][0], (1 - lam) * p8[t][1] + lam * np.interp(p8[t][0], *ph[t])) for t in p8}) for lam in LAMS}
    eb, pk = nested(bl)
    compare('blend, lam_s nested', eb, e8, w, bi)
    print('   picks', sorted({(s, b) for _, s, b in pk}))
    iso = errors(refs2, {t: (p8[t][0], iso_dec(p8[t][1], np.ones(len(p8[t][1])))) for t in p8})
    compare('iso (all trees)', iso, e8, w, bi)
    ei, pk = nested({'off': e8, 'iso': iso})
    compare('iso on/off per source, nested', ei, e8, w, bi)
    print('   picks', sorted({(s, b) for _, s, b in pk}))
    post = lambda on, D: iso_dec(D, np.ones(len(D))) if on else D
    combo = {(float(lam), on): errors(refs2, {t: (p8[t][0], post(on, (1 - lam) * p8[t][1] + lam * np.interp(p8[t][0], *ph[t]))) for t in p8}) for lam in LAMS for on in (0, 1)}
    ec, pk = nested(combo)
    compare('blend + iso, nested jointly', ec, e8, w, bi)
    print('   picks', sorted({(s, b) for _, s, b in pk}))
    for s in SRC:
        ks = [t for t in e8 if source_of(t) == s]
        mse = {c: np.mean(np.concatenate([combo[c][t] for t in ks]) ** 2) for c in combo}
        b = min(mse, key=mse.get)
        print(f'   all-train pick {s}: lam {b[0]} iso {b[1]} (rmse {np.sqrt(mse[b]):.4f} vs v8b {np.sqrt(mse[0.0, 0]):.4f})')


# ==========================================================================
# Stage module: eval_stem_v7.py (ev7)
# ==========================================================================

"Dual-CV evaluator & diagnostics for Stem Profile Estimation (5-fold Tree-CV + Unseen-Group LOPO/LOSO).\n\nUnseen-group definition:\n  - FI: 6-plot LOPO by first digit of TreeID ('1','2','3','4','6','7')\n  - SE: 5-site LOSO by prefix ('center','edge','north','road','west')\n  - NO: 16-plot LOPO by plot prefix ('plotN')\n\nEnsures ZERO leakage even in Stage-1 base profiles (p8 from stem_diam, ph from honly) by fitting them inside\nthe respective split (5-fold or unseen-group).\n"

def group_of(tid: str) -> str:
    s = source_of(tid)
    if s == 'FI':
        return f'FI_{tid[0]}'
    return f"{s}_{tid.split('_')[0]}"

def split_base_profiles(trees, r, mode: str, top_pad: float=0.5):
    """Compute Stage-1 p8 & ph strictly out-of-fold or out-of-group ('5f' or 'grp')."""
    X8, y8, _, g8, _ = train_rows(trees, r)
    Xh, yh, gh = ([], [], [])
    for tid, gr in r.groupby('TreeID'):
        if tid in trees:
            Xh.append(honly_feats(trees[tid], tid, gr.Z.values))
            yh.append(gr.D.values)
            gh += [tid] * len(gr)
    Xh = np.vstack(Xh)
    yh = np.concatenate(yh)
    gh = np.array(gh)
    tids = sorted(set(g8))
    if mode == '5f':
        key_fn = lambda t: zlib.crc32(t.encode()) % 5
    elif mode == 'grp':
        key_fn = group_of
    else:
        raise ValueError(mode)
    split_t = {t: key_fn(t) for t in tids}
    sp8 = np.array([split_t[t] for t in g8])
    sph = np.array([split_t[t] for t in gh])
    p8, ph = ({}, {})
    for sv in sorted(set(split_t.values())):
        m8 = sp8 != sv
        mh = sph != sv
        mod8 = model().fit(X8[m8], y8[m8])
        modh = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, random_state=0).fit(Xh[mh], yh[mh])
        for tid in (t for t in tids if split_t[t] == sv):
            zz = grid(trees[tid], top_pad)
            F8, dfit = feats(trees[tid], tid, zz)
            p8[tid] = (zz, np.maximum(dfit + mod8.predict(F8), 0.005))
            ph[tid] = (zz, np.maximum(modh.predict(honly_feats(trees[tid], tid, zz)), 0.005))
    return (p8, ph)

def report_diagnostics(name: str, profs_5f, profs_grp, refs2, trees, w):
    e5 = errors(refs2, profs_5f)
    eg = errors(refs2, profs_grp)
    print(f'  {name:18s} 5-fold: {fmt(summary(e5, w))}', flush=True)
    print(f'  {name:18s} Group : {fmt(summary(eg, w))}', flush=True)
    bands = [(0.0, 0.25), (0.25, 0.55), (0.55, 0.8), (0.8, 1.2)]
    for tag, profs in (('5f', profs_5f), ('Grp', profs_grp)):
        b_errs = {b: [] for b in bands}
        fi_sq = []
        for tid in sorted(refs2):
            if source_of(tid) != 'FI' or tid not in profs:
                continue
            zr, dr = refs2[tid]
            H = float(trees[tid]['H'])
            h = np.concatenate([[0.6, 1.3], np.arange(2.0, np.floor(zr.max()) + 1e-09, 1.0)])
            h = h[(h >= zr.min() - 1e-09) & (h <= zr.max() + 1e-09)]
            d_ref = np.interp(h, zr, dr)
            d_pred = np.interp(h, *profs[tid])
            err = d_pred - d_ref
            fi_sq.append((float(np.mean(err ** 2)), float(np.sqrt(np.mean(err ** 2))), tid, len(h), H))
            rel = h / H
            for b in bands:
                m = (rel >= b[0]) & (rel < b[1])
                if m.any():
                    b_errs[b].append(err[m])
        b_str = ' | '.join((f'[{b[0]:.2f},{b[1]:.2f}) {np.sqrt(np.mean(np.concatenate(b_errs[b]) ** 2)):.4f}' for b in bands if b_errs[b]))
        print(f'    FI z/H ({tag}): {b_str}', flush=True)
        if tag == '5f':
            fi_sq.sort(reverse=True)
            print('    Top-10 worst FI trees (5f):', ', '.join((f'{t}({r:.4f},H={H:.1f})' for _, r, t, _, H in fi_sq[:10])), flush=True)
    sse = sorted(((float(np.sum(v ** 2)), t, source_of(t), len(v), float(np.sqrt(np.mean(v ** 2)))) for t, v in e5.items()), reverse=True)
    tot = sum((x[0] for x in sse))
    print('    Top-10 overall SE share (5f):', ', '.join((f'{t}[{s}]({sq / tot:.1%},rmse={rm:.4f})' for sq, t, s, _, rm in sse[:10])), flush=True)
    for src_check in ('SE', 'NO'):
        sub = [x for x in sse if x[2] == src_check]
        print(f'    Top-5 worst {src_check} (5f):', ', '.join((f'{t}(rmse={rm:.4f},n={n})' for _, t, _, n, rm in sub[:5])), flush=True)

def run_v6_diag():
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    trees = load('train')
    test = load('test')
    c2_tr = _S3().load_c2('train')
    refs2, r = read_refs(V2)
    w = test_weights(trees, refs2, test)
    fise_tr = sorted([t for t in trees if source_of(t) in ('FI', 'SE')])
    no_tr = sorted([t for t in trees if source_of(t) == 'NO'])
    qp_tr = _S3().extract_fise_qprof('train', fise_tr, c2_tr)
    c6_tr = _S4().load_c6_rings('train', fise_tr)
    sec_tr = dict(np.load(ROOT / 'preds' / 'fise_sec_train.npz'))
    oof_w = dict(np.load(ROOT / 'preds' / 'oof_v5.npz'))
    no_rich_tr = _S3().extract_no_rich('train', no_tr, c2_tr)
    out_split = {}
    for mode in ('5f', 'grp'):
        p8, ph = split_base_profiles(trees, r, mode)
        tids = sorted(set(r.TreeID) & set(trees))
        if mode == '5f':
            split_t = {t: zlib.crc32(t.encode()) % 5 for t in tids}
        else:
            split_t = {t: group_of(t) for t in tids}
        rows_X, rows_y, rows_g, rows_s = ([], [], [], [])
        for tid in fise_tr:
            if tid not in refs2:
                continue
            zr, dr = refs2[tid]
            F, d0 = _S6().fise_feats_v6(tid, trees[tid], c2_tr[tid], qp_tr[tid], zr, p8[tid], oof_w[tid], c6_tr[tid], sec_tr)
            rows_X.append(F)
            rows_y.append(dr - d0)
            rows_g += [tid] * len(zr)
            rows_s += [source_of(tid)] * len(zr)
        X_fs = np.vstack(rows_X)
        y_fs = np.concatenate(rows_y)
        g_fs = np.array(rows_g)
        src_fs = np.array(rows_s)
        sp_fs = np.array([split_t[t] for t in g_fs])
        X_no, y_no, g_no = ([], [], [])
        for tid in no_tr:
            zr, dr = refs2[tid]
            d8 = np.interp(zr, *p8[tid])
            dh = np.interp(zr, *ph[tid])
            X_no.append(_S3().no_feats(trees[tid], no_rich_tr[tid], zr, d8, dh))
            y_no.append(dr - (0.6 * d8 + 0.4 * dh))
            g_no += [tid] * len(zr)
        X_no = np.vstack(X_no)
        y_no = np.concatenate(y_no)
        g_no = np.array(g_no)
        sp_no = np.array([split_t[t] for t in g_no])
        profs = {}
        fise_splits = sorted({split_t[t] for t in fise_tr})
        for sv in fise_splits:
            j_m, f_m, se_m = _S6().fit_fise_models(X_fs, y_fs, src_fs, sp_fs != sv)
            for tid in [t for t in fise_tr if split_t[t] == sv]:
                zz = grid(trees[tid], 0.5)
                Ft, d0t = _S6().fise_feats_v6(tid, trees[tid], c2_tr[tid], qp_tr[tid], zz, p8[tid], oof_w[tid], c6_tr[tid], sec_tr)
                profs[tid] = (zz, _S6().predict_fi_se(source_of(tid), Ft, d0t, j_m, f_m, se_m))
        no_splits = sorted({split_t[t] for t in no_tr})
        for sv in no_splits:
            mn = sp_no != sv
            no_reg = make_pipeline(StandardScaler(), Ridge(alpha=2.0)).fit(X_no[mn], y_no[mn])
            for tid in [t for t in no_tr if split_t[t] == sv]:
                zz = p8[tid][0]
                d8 = p8[tid][1]
                dh = np.interp(zz, *ph[tid])
                Ft = _S3().no_feats(trees[tid], no_rich_tr[tid], zz, d8, dh)
                D = np.maximum(0.6 * d8 + 0.4 * dh + no_reg.predict(Ft), 0.005)
                profs[tid] = (zz, iso_dec(D, np.ones(len(zz))))
        out_split[mode] = profs
    print('=== stem_v6 Dual-CV Diagnostic (strict Stage-1 & Stage-2 split) ===', flush=True)
    report_diagnostics('stem_v6', out_split['5f'], out_split['grp'], refs2, trees, w)


# ==========================================================================
# Stage module: extract_fise_sec.py (sec1)
# ==========================================================================

'Build 16-azimuth-sector bark radii features for FI and SE trees (preds/fise_sec_{train,test}.npz).'

def extract_sec(mode, tids, trees_d, c2_d):
    out_p = ROOT / 'preds' / f'fise_sec_{mode}.npz'
    if out_p.exists():
        return dict(np.load(out_p))
    t0 = time.time()
    res = {}
    laz_dir = ROOT / 'data' / 'ST_WhorlDetection_StemEstimation' / mode / 'laz'
    for tid in tids:
        las = laspy.read(str(laz_dir / f'{tid}.laz'))
        t = trees_d[tid]
        d2 = c2_d[tid]
        x = np.asarray(las.x, np.float64)
        y = np.asarray(las.y, np.float64)
        z = np.asarray(las.z, np.float64)
        cx0 = np.interp(z, d2['sz'], d2['sx'])
        cy0 = np.interp(z, d2['sz'], d2['sy'])
        rad = np.hypot(x - cx0, y - cy0)
        ang = np.arctan2(y - cy0, x - cx0)
        keep = rad < 0.35
        z = z[keep]
        rad = rad[keep]
        ang = ang[keep]
        gz = np.arange(0.3, float(t['H']) + 0.51, 0.25)
        feats = np.zeros((len(gz), 6), dtype=np.float32)
        bins_all = ((ang + np.pi) / (2 * np.pi) * 16).astype(np.int32) % 16
        order = np.argsort(z)
        zs = z[order]
        rs = rad[order]
        bs = bins_all[order]
        lo = np.searchsorted(zs, gz - 0.25)
        hi = np.searchsorted(zs, gz + 0.25)
        for i, (a, b) in enumerate(zip(lo, hi)):
            d_fb = 2.0 * float(np.interp(gz[i], t['sz'], t['sr']))
            if b - a < 16:
                feats[i] = [d_fb, d_fb, d_fb, d_fb, 0.0, 0.1]
                continue
            r_m = rs[a:b]
            b_m = bs[a:b]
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
        res[f'{tid}_z'] = gz.astype(np.float32)
        res[f'{tid}_f'] = feats
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, **res)
    print(f'Saved {out_p} ({len(tids)} trees) in {time.time() - t0:.1f}s', flush=True)
    return res

def main_sec1():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if mode in ('train', 'all'):
        trees = load('train')
        c2_tr = _S3().load_c2('train')
        fise_tr = sorted([t for t in trees if source_of(t) in ('FI', 'SE')])
        extract_sec('train', fise_tr, trees, c2_tr)
    if mode in ('test', 'all'):
        test = load('test')
        c2_te = _S3().load_c2('test')
        fise_te = sorted([t for t in test if source_of(t) in ('FI', 'SE')])
        extract_sec('test', fise_te, test, c2_te)


# ==========================================================================
# Stage module: extract_fise_sec_v2.py (sec2)
# ==========================================================================

'Extract re-centered IRLS/Kasa circle-fitted stem diameters + 16-sector quantiles for FI and SE trees\n(preds/fise_sec_v2_{train,test}.npz).\n\nUsage: python src/extract_fise_sec_v2.py [train|test|all]\n'

def fit_reg_circle_irls(ux, uy, w, az_cov):
    """Fit (cx_off, cy_off, R, circ_resid) using regularized Kasa linear system + 2-step Huber IRLS.
    Points are relative to cache2 centerline (cx0, cy0); ridge penalty shrinks center shift when az_cov is low.
    """
    n = len(ux)
    if n < 5:
        return (0.0, 0.0, np.nan, 0.05)
    lam = 0.02 + 0.12 * max(0.0, 0.65 - az_cov)
    w_cur = np.asarray(w, dtype=np.float64).copy()
    rhs_b = ux * ux + uy * uy
    A = np.column_stack([2.0 * ux, 2.0 * uy, np.ones(n, dtype=np.float64)])
    reg = np.diag([lam, lam, 0.0])
    cx_off, cy_off, R = (0.0, 0.0, 0.0)
    for _ in range(3):
        Aw = A * w_cur[:, None]
        H_mat = A.T @ Aw + reg
        g_vec = Aw.T @ rhs_b
        try:
            sol = np.linalg.solve(H_mat, g_vec)
        except np.linalg.LinAlgError:
            return (0.0, 0.0, np.nan, 0.05)
        cx_off, cy_off, c_val = (float(sol[0]), float(sol[1]), float(sol[2]))
        shift = float(np.hypot(cx_off, cy_off))
        if shift > 0.08:
            scale = 0.08 / shift
            cx_off *= scale
            cy_off *= scale
        r2 = cx_off * cx_off + cy_off * cy_off + c_val
        R = float(np.sqrt(max(r2, 1e-06)))
        dist = np.hypot(ux - cx_off, uy - cy_off)
        res = np.abs(dist - R)
        delta = 0.015
        huber = np.where(res <= delta, 1.0, delta / np.maximum(res, 1e-06))
        w_cur = np.asarray(w, dtype=np.float64) * huber
    res_final = np.abs(np.hypot(ux - cx_off, uy - cy_off) - R)
    return (cx_off, cy_off, R, float(np.median(res_final)))

def extract_split_sec2(mode: str):
    out_p = ROOT / 'preds' / f'fise_sec_v2_{mode}.npz'
    t0 = time.time()
    trees = load(mode)
    c2_d = _S3().load_c2(mode)
    tids = sorted((t for t in trees if source_of(t) in ('FI', 'SE')))
    laz_dir = DATA / mode / 'laz'
    res = {}
    for tid in tids:
        t = trees[tid]
        H = float(t['H'])
        d2 = c2_d[tid]
        las = laspy.read(str(laz_dir / f'{tid}.laz'))
        x = np.asarray(las.x, np.float64)
        y = np.asarray(las.y, np.float64)
        z = np.asarray(las.z, np.float64)
        cx0 = np.interp(z, d2['sz'], d2['sx'])
        cy0 = np.interp(z, d2['sz'], d2['sy'])
        dx0 = x - cx0
        dy0 = y - cy0
        rad0 = np.hypot(dx0, dy0)
        keep = rad0 < 0.35
        zk = z[keep]
        dxk = dx0[keep]
        dyk = dy0[keep]
        rk = rad0[keep]
        cx0k = cx0[keep]
        cy0k = cy0[keep]
        angk = np.arctan2(dyk, dxk)
        bins0 = ((angk + np.pi) / (2.0 * np.pi) * 16).astype(np.int32) % 16
        ord_z = np.argsort(zk)
        zs = zk[ord_z]
        dxs = dxk[ord_z]
        dys = dyk[ord_z]
        rs = rk[ord_z]
        bs = bins0[ord_z]
        cx0s = cx0k[ord_z]
        cy0s = cy0k[ord_z]
        xs = cx0s + dxs
        ys = cy0s + dys
        gz = np.arange(0.3, H + 0.51, 0.25)
        feats = np.zeros((len(gz), 9), dtype=np.float32)
        lo = np.searchsorted(zs, gz - 0.25)
        hi = np.searchsorted(zs, gz + 0.25)
        for i, (a, b) in enumerate(zip(lo, hi)):
            d_fb = 2.0 * float(np.interp(gz[i], t['sz'], t['sr']))
            if b - a < 16:
                feats[i] = [d_fb, d_fb, d_fb, 0.0, d_fb, 0.05, 0.0, 0.0, d_fb]
                continue
            dx_m, dy_m = (dxs[a:b], dys[a:b])
            r_m, b_m = (rs[a:b], bs[a:b])
            x_m, y_m = (xs[a:b], ys[a:b])
            cx_ref = float(np.mean(cx0s[a:b]))
            cy_ref = float(np.mean(cy0s[a:b]))
            ux_all, uy_all, w_all, clean_idx = ([], [], [], [])
            for s in range(16):
                ms = b_m == s
                if ms.sum() >= 3:
                    rs_sec = r_m[ms]
                    p10, p15, p30, p75 = np.percentile(rs_sec, [10, 15, 30, 75])
                    iq = p75 - p15
                    in_band = (rs_sec >= p10 - 1e-06) & (rs_sec <= p30 + 1e-06)
                    if in_band.any():
                        px = float(np.median(dx_m[ms][in_band]))
                        py = float(np.median(dy_m[ms][in_band]))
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
            if len(clean_idx) >= 5:
                use_idx = clean_idx
            elif n_pop >= 5:
                use_idx = list(range(n_pop))
            else:
                use_idx = []
            if use_idx:
                ux_u = np.array([ux_all[j] for j in use_idx], dtype=np.float64)
                uy_u = np.array([uy_all[j] for j in use_idx], dtype=np.float64)
                w_u = np.array([w_all[j] for j in use_idx], dtype=np.float64)
                cx_off, cy_off, R_fit, c_resid = fit_reg_circle_irls(ux_u, uy_u, w_u, float(len(use_idx)) / 16.0)
                if np.isfinite(R_fit):
                    d_circ = float(np.clip(2.0 * R_fit, 0.01, 0.7))
                    c_shift = float(np.hypot(cx_off, cy_off))
                else:
                    cx_off, cy_off, d_circ, c_resid, c_shift = (0.0, 0.0, d_fb, 0.05, 0.0)
            else:
                cx_off, cy_off, d_circ, c_resid, c_shift = (0.0, 0.0, d_fb, 0.05, 0.0)
            cx_new = cx_ref + cx_off
            cy_new = cy_ref + cy_off
            dx_rc = x_m - cx_new
            dy_rc = y_m - cy_new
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
            cut_ring = max(0.5 * d_circ + 0.08, 0.16)
            m_ring = r_rc < cut_ring
            inner_d = 2.0 * float(np.percentile(r_rc[m_ring], 15)) if m_ring.sum() >= 10 else q10_rc
            feats[i] = [q10_rc, q25_rc, cmed_rc, cfrac_rc, d_circ, c_resid, c_shift, az_cov, inner_d]
        res[f'{tid}_z'] = gz.astype(np.float32)
        res[f'{tid}_f'] = feats
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, **res)
    print(f'Saved {out_p} ({len(tids)} trees) in {time.time() - t0:.1f}s', flush=True)

def main_sec2():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if mode in ('train', 'all'):
        extract_split_sec2('train')
    if mode in ('test', 'all'):
        extract_split_sec2('test')


# ==========================================================================
# Stage module: extract_no_stem.py (noc4)
# ==========================================================================

'Extract clean LAS class 4 stem-axis diameters, adaptive class 4 taper priors, and class 5/6 Pipe-Model\ncrown features for NO trees (preds/no_stem_c4_{train,test}.npz).\n\nUsage: python src/extract_no_stem.py [train|test|all]\n'

def _fit_taper_ls(sz, diam, w, H, power):
    rem = np.clip((H - sz) / max(0.75 * H, 0.5), 0.02, 2.0)
    b = rem ** power
    denom = float(np.sum(w * b * b))
    if denom < 1e-08:
        return None
    return float(np.sum(w * b * diam) / denom)

def extract_split_noc4(mode: str):
    out_p = ROOT / 'preds' / f'no_stem_c4_{mode}.npz'
    t0 = time.time()
    trees = load(mode)
    no_tids = sorted((t for t in trees if source_of(t) == 'NO'))
    laz_dir = DATA / mode / 'laz'
    res = {}
    cov_list = []
    for tid in no_tids:
        t = trees[tid]
        H = float(t['H'])
        cno = np.load(ROOT / 'cache_no' / mode / f'{tid}.npz')
        sz4 = cno['sz4'].astype(np.float64)
        sx4 = cno['sx4'].astype(np.float64)
        sy4 = cno['sy4'].astype(np.float64)
        sr4 = cno['sr4'].astype(np.float64)
        las = laspy.read(str(laz_dir / f'{tid}.laz'))
        x = np.asarray(las.x, np.float64)
        y = np.asarray(las.y, np.float64)
        z = np.asarray(las.z, np.float64)
        cls = np.asarray(las.classification, np.uint8)
        rn = np.asarray(las.return_number, np.uint8)
        cx4 = np.interp(z, sz4, sx4)
        cy4 = np.interp(z, sz4, sy4)
        rad4 = np.hypot(x - cx4, y - cy4)
        m4 = (cls == 4) & (rad4 < 0.3)
        z4, x4, y4, r4 = (z[m4], x[m4], y[m4], rad4[m4])
        ord4 = np.argsort(z4)
        z4, x4, y4, r4 = (z4[ord4], x4[ord4], y4[ord4], r4[ord4])
        mp = ((cls == 4) | (cls == 6) | (rn >= 2)) & (rad4 < 0.28)
        zp, rp = (z[mp], rad4[mp])
        ordp = np.argsort(zp)
        zp, rp = (zp[ordp], rp[ordp])
        gz = np.arange(0.3, H + 0.51, 0.25)
        n_gz = len(gz)
        q15 = np.full(n_gz, np.nan)
        q25 = np.full(n_gz, np.nan)
        q35 = np.full(n_gz, np.nan)
        q50 = np.full(n_gz, np.nan)
        dsec = np.full(n_gz, np.nan)
        az_c4 = np.zeros(n_gz, np.float64)
        n_c4 = np.zeros(n_gz, np.float64)
        q20_w = np.full(n_gz, np.nan)
        q35_w = np.full(n_gz, np.nan)
        n_c4_w = np.zeros(n_gz, np.float64)
        q20_pen = np.full(n_gz, np.nan)
        n_pen = np.zeros(n_gz, np.float64)
        ok = np.zeros(n_gz, dtype=bool)
        lo4 = np.searchsorted(z4, gz - 0.45)
        hi4 = np.searchsorted(z4, gz + 0.45)
        lo4w = np.searchsorted(z4, gz - 0.85)
        hi4w = np.searchsorted(z4, gz + 0.85)
        lop = np.searchsorted(zp, gz - 0.7)
        hip = np.searchsorted(zp, gz + 0.7)
        for i in range(n_gz):
            a, b = (lo4[i], hi4[i])
            if b - a >= 6:
                xm, ym = (x4[a:b], y4[a:b])
                mx, my = (float(np.median(xm)), float(np.median(ym)))
                for cut in (0.25, 0.2):
                    near = np.hypot(xm - mx, ym - my) < cut
                    if near.sum() >= 5:
                        mx, my = (float(np.median(xm[near])), float(np.median(ym[near])))
                rs = np.hypot(xm - mx, ym - my)
                keep = rs < 0.24
                if keep.sum() >= 6:
                    rs_k = rs[keep]
                    p15, p25, p35, p50 = np.percentile(rs_k, [15, 25, 35, 50])
                    q15[i], q25[i], q35[i], q50[i] = (2 * p15, 2 * p25, 2 * p35, 2 * p50)
                    n_c4[i] = float(keep.sum())
                    ang = ((np.arctan2(ym[keep] - my, xm[keep] - mx) + np.pi) / (2 * np.pi) * 16).astype(np.int32) % 16
                    sd_list = []
                    for s in range(16):
                        ms = ang == s
                        if ms.sum() >= 2:
                            sd_list.append(2 * float(np.percentile(rs_k[ms], 25)))
                    az_c4[i] = float(len(sd_list)) / 16.0
                    dsec[i] = float(np.median(sd_list)) if len(sd_list) >= 5 else q25[i]
                    ok[i] = True
            aw, bw = (lo4w[i], hi4w[i])
            if bw - aw >= 8:
                rw = r4[aw:bw]
                rw = rw[rw < 0.24]
                if len(rw) >= 8:
                    n_c4_w[i] = float(len(rw))
                    p20w, p35w = np.percentile(rw, [20, 35])
                    q20_w[i], q35_w[i] = (2 * p20w, 2 * p35w)
            ap, bp = (lop[i], hip[i])
            if bp - ap >= 8:
                n_pen[i] = float(bp - ap)
                q20_pen[i] = 2 * float(np.percentile(rp[ap:bp], 20))
        m_sr = (sz4 >= 0.1 * H) & (sz4 <= 0.58 * H)
        d_sr4 = 2.0 * sr4
        d20_sr4 = 2.0 * float(np.interp(0.2 * H, sz4, sr4))
        w_sr = np.ones(m_sr.sum()) if m_sr.any() else None
        a60_fb = _fit_taper_ls(sz4[m_sr], d_sr4[m_sr], w_sr, H, 0.6) if m_sr.any() else None
        a72_fb = _fit_taper_ls(sz4[m_sr], d_sr4[m_sr], w_sr, H, 0.72) if m_sr.any() else None
        a90_fb = _fit_taper_ls(sz4[m_sr], d_sr4[m_sr], w_sr, H, 0.9) if m_sr.any() else None
        if a60_fb is None:
            a60_fb = d20_sr4 * (0.75 / 0.8) ** 0.6
        if a72_fb is None:
            a72_fb = d20_sr4 * (0.75 / 0.8) ** 0.72
        if a90_fb is None:
            a90_fb = d20_sr4 * (0.75 / 0.8) ** 0.9
        rel_gz = gz / max(H, 1.0)
        m_low = ok & (rel_gz >= 0.08) & (rel_gz <= 0.6)
        if m_low.sum() >= 3:
            w_l = np.sqrt(np.maximum(n_c4[m_low], 1.0)) * (0.4 + az_c4[m_low])
            y_l = 0.5 * (dsec[m_low] + q35[m_low])
            a60 = _fit_taper_ls(gz[m_low], y_l, w_l, H, 0.6) or a60_fb
            a72 = _fit_taper_ls(gz[m_low], y_l, w_l, H, 0.72) or a72_fb
            a90 = _fit_taper_ls(gz[m_low], y_l, w_l, H, 0.9) or a90_fb
        else:
            a60, a72, a90 = (a60_fb, a72_fb, a90_fb)
        rem = np.clip((H - gz) / max(0.75 * H, 0.5), 0.0, 2.0)
        tap60 = a60 * rem ** 0.6
        tap72 = a72 * rem ** 0.72
        tap90 = a90 * rem ** 0.9

        def _fill(arr, fallback_curve):
            out = arr.copy()
            valid = np.isfinite(out)
            if not valid.any():
                return fallback_curve.copy()
            if valid.sum() == 1:
                ratio = out[valid][0] / max(fallback_curve[valid][0], 0.01)
                return np.clip(fallback_curve * ratio, 0.005, 0.7)
            ratios = out[valid] / np.maximum(fallback_curve[valid], 0.01)
            ratios = np.clip(ratios, 0.5, 1.8)
            r_interp = np.interp(gz, gz[valid], ratios)
            z_top_obs = float(gz[valid].max())
            above = gz > z_top_obs
            if above.any():
                decay = np.exp(-np.maximum(gz[above] - z_top_obs, 0.0) / 3.0)
                r_interp[above] = 1.0 + (r_interp[above] - 1.0) * decay
            return np.where(valid, out, np.clip(fallback_curve * r_interp, 0.005, 0.7))
        q15_f = _fill(q15, tap72)
        q25_f = _fill(q25, tap72)
        q35_f = _fill(q35, tap72)
        q50_f = _fill(q50, tap72)
        dsec_f = _fill(dsec, tap72)
        q20w_f = _fill(q20_w, tap72)
        q35w_f = _fill(q35_w, tap72)
        q20p_f = _fill(q20_pen, tap72)
        sr4_i = 2.0 * np.interp(gz, sz4, sr4)
        m5_all = (cls == 5) & (rad4 < 4.5)
        z5, r5 = (z[m5_all], rad4[m5_all])
        ord5 = np.argsort(z5)
        z5, r5 = (z5[ord5], r5[ord5])
        lo5 = np.searchsorted(z5, gz - 0.75)
        hi5 = np.searchsorted(z5, gz + 0.75)
        cr50_z = np.zeros(n_gz, dtype=np.float64)
        cr75_z = np.zeros(n_gz, dtype=np.float64)
        cr90_z = np.zeros(n_gz, dtype=np.float64)
        n_c5_z = np.zeros(n_gz, dtype=np.float64)
        for i, (a5, b5) in enumerate(zip(lo5, hi5)):
            if b5 - a5 >= 5:
                p50_5, p75_5, p90_5 = np.percentile(r5[a5:b5], [50, 75, 90])
                cr50_z[i], cr75_z[i], cr90_z[i] = (p50_5, p75_5, p90_5)
                n_c5_z[i] = float(b5 - a5)
        dz_grid = 0.25
        cum_vol = np.cumsum((cr75_z ** 2)[::-1])[::-1] * dz_grid
        cum_area = np.cumsum(cr90_z[::-1])[::-1] * dz_grid
        tot_c5 = max(float(n_c5_z.sum()), 1.0)
        fol_above = np.cumsum(n_c5_z[::-1])[::-1] / tot_c5
        sqrt_cvol = np.sqrt(np.maximum(cum_vol, 0.0))
        sqrt_carea = np.sqrt(np.maximum(cum_area, 0.0))
        sqrt_fol = np.sqrt(np.maximum(fol_above, 0.0))
        feats = np.column_stack([q15_f, q25_f, q35_f, q50_f, dsec_f, q20w_f, q35w_f, q20p_f, tap60, tap72, tap90, sr4_i, ok.astype(np.float32), np.log1p(n_c4) / 5.0, np.log1p(n_c4_w) / 5.0, np.log1p(n_pen) / 5.0, az_c4, cr50_z, cr75_z, cr90_z, cum_vol, sqrt_cvol, cum_area, sqrt_carea, fol_above, sqrt_fol]).astype(np.float32)
        m5 = (cls == 5) & (z >= 0.3 * H) & (z <= 0.92 * H) & (rad4 < 3.5)
        if m5.sum() >= 20:
            cr50, cr75, cr90 = np.percentile(rad4[m5], [50, 75, 90])
            z5_10 = float(np.percentile(z[cls == 5], 10))
            crown_len = max(H - z5_10, 0.5) / H
        else:
            cr50, cr75, cr90, crown_len = (0.8, 1.2, 1.7, 0.65)
        m4_all = cls == 4
        zmax_c4 = float(np.percentile(z[m4_all], 98)) / H if m4_all.any() else 0.5
        c4_frac = float(m4_all.mean())
        c6_frac = float((cls == 6).mean())
        dbh_c4 = 2.0 * float(np.interp(1.3, sz4, sr4))
        glob = np.array([a60, a72, a90, a72_fb, d20_sr4, dbh_c4, cr50, cr75, cr90, crown_len, cr75 ** 2 * H * crown_len, np.sqrt(cr75 ** 2 * crown_len), zmax_c4, c4_frac, c6_frac, float(ok.mean())], dtype=np.float32)
        res[f'{tid}_z'] = gz.astype(np.float32)
        res[f'{tid}_f'] = feats
        res[f'{tid}_g'] = glob
        cov_list.append(float(ok[gz <= H].mean()))
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, **res)
    print(f'Saved {out_p} ({len(no_tids)} trees, valid c4 slice cov min/med/max={min(cov_list):.2f}/{np.median(cov_list):.2f}/{max(cov_list):.2f}) in {time.time() - t0:.1f}s', flush=True)

def main_noc4():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if mode in ('train', 'all'):
        extract_split_noc4('train')
    if mode in ('test', 'all'):
        extract_split_noc4('test')


# ==========================================================================
# Stage module: extract_no_stem_v3.py (nov3)
# ==========================================================================

'Extract density-invariant 3D occupied voxel Pipe-Model, 2D Crown Projection Area (CPA),\nmulti-return / class-4 lower-stem diameters, and crown intensity geometry for NO (Norway spruce UAV-LS)\n(preds/no_stem_v3_{train,test}.npz).\n\nUsage: python src/extract_no_stem_v3.py [train|test|all]\n'

def _vox_cpa_profiles(dx, dy, z, gz, res: float, min_z: float):
    """Strictly point-density-invariant occupied 2D CPA & 3D voxel volume profiles above each height gz."""
    m = z >= min_z
    if not m.any():
        ng = len(gz)
        return (np.zeros(ng, np.float64), np.zeros(ng, np.float64), 0.0, 0.0)
    vx = np.floor(dx[m] / res).astype(np.int64) + 512
    vy = np.floor(dy[m] / res).astype(np.int64) + 512
    vz = np.floor(z[m] / res).astype(np.int64) + 16
    vx = np.clip(vx, 0, 1023)
    vy = np.clip(vy, 0, 1023)
    vz = np.clip(vz, 0, 4095)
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
    return (vox_ab, cpa_ab, float(cpa_ab[0]), float(vox_ab[0]))

def extract_no_v3_tree(mode: str, tid: str, t_meta):
    H = float(t_meta['H'])
    cno = np.load(ROOT / 'cache_no' / mode / f'{tid}.npz')
    sz4 = cno['sz4'].astype(np.float64)
    sx4 = cno['sx4'].astype(np.float64)
    sy4 = cno['sy4'].astype(np.float64)
    sr4 = cno['sr4'].astype(np.float64)
    las = laspy.read(str(DATA / mode / 'laz' / f'{tid}.laz'))
    x = np.asarray(las.x, np.float64)
    y = np.asarray(las.y, np.float64)
    z = np.asarray(las.z, np.float64)
    cls = np.asarray(las.classification, np.uint8)
    rn = np.asarray(las.return_number, np.uint8)
    nr = np.asarray(las.number_of_returns, np.uint8)
    inten = np.asarray(las.intensity, np.float64)
    cx = np.interp(z, sz4, sx4)
    cy = np.interp(z, sz4, sy4)
    dx = x - cx
    dy = y - cy
    rad = np.hypot(dx, dy)
    gz = np.arange(0.3, H + 0.55, 0.25)
    ng = len(gz)
    m5 = (cls == 5) & (rad < 4.5)
    m56 = ((cls == 5) | (cls == 6)) & (rad < 4.5)
    vox25_5, cpa25_5, cpa25_all, vox25_all = _vox_cpa_profiles(dx[m5], dy[m5], z[m5], gz, 0.25, 0.25 * H)
    vox40_5, cpa40_5, cpa40_all, vox40_all = _vox_cpa_profiles(dx[m5], dy[m5], z[m5], gz, 0.4, 0.25 * H)
    vox40_56, cpa40_56, cpa40_56_all, vox40_56_all = _vox_cpa_profiles(dx[m56], dy[m56], z[m56], gz, 0.4, 0.2 * H)
    _, cpa25_lo, cpa25_full, _ = _vox_cpa_profiles(dx[m5], dy[m5], z[m5], gz, 0.25, 1.5)
    z5, r5 = (z[m5], rad[m5])
    dx5, dy5 = (dx[m5], dy[m5])
    m5_hi = (z5 >= 0.5 * H) & (z5 <= 0.9 * H)
    r_hi50 = float(np.percentile(r5[m5_hi], 75)) if m5_hi.sum() >= 10 else 0.8
    if m5.sum() >= 24:
        ang5 = ((np.arctan2(dy5, dx5) + np.pi) / (2.0 * np.pi) * 24).astype(np.int32) % 24
        sec_r = [float(np.percentile(r5[ang5 == s], 85)) for s in range(24) if (ang5 == s).sum() >= 3]
        c_r85_sec = float(np.mean(sec_r)) if sec_r else 1.2
    else:
        c_r85_sec = 1.2
    d4_meds, d4_q35s, d_lr_meds = ([], [], [])
    for z0 in np.arange(0.8, min(10.0, 0.45 * H), 0.5):
        ms = (cls == 4) & (np.abs(z - z0) < 0.4) & (rad < 0.35)
        if ms.sum() >= 6:
            mx, my = (float(np.median(x[ms])), float(np.median(y[ms])))
            for cut in (0.28, 0.22):
                near = np.hypot(x[ms] - mx, y[ms] - my) < cut
                if near.sum() >= 5:
                    mx, my = (float(np.median(x[ms][near])), float(np.median(y[ms][near])))
            rr = np.hypot(x[ms] - mx, y[ms] - my)
            tfac = ((H - 1.3) / max(H - z0, 1.0)) ** 0.72
            d4_meds.append(2.0 * float(np.median(rr)) * tfac)
            d4_q35s.append(2.0 * float(np.percentile(rr, 35)) * tfac)
        mlr = (rn == nr) & (np.abs(z - z0) < 0.4) & (rad < 0.3)
        if mlr.sum() >= 8:
            mx, my = (float(np.median(x[mlr])), float(np.median(y[mlr])))
            rr = np.hypot(x[mlr] - mx, y[mlr] - my)
            tfac = ((H - 1.3) / max(H - z0, 1.0)) ** 0.72
            d_lr_meds.append(2.0 * float(np.percentile(rr, 30)) * tfac)
    fb_d13 = 2.0 * float(np.interp(1.3, sz4, sr4))
    d4_med = float(np.clip(np.median(d4_meds), 0.08, 0.65)) if d4_meds else fb_d13
    d4_q35 = float(np.clip(np.median(d4_q35s), 0.08, 0.65)) if d4_q35s else fb_d13
    d_lr = float(np.clip(np.median(d_lr_meds), 0.08, 0.65)) if d_lr_meds else d4_med
    f15 = float((r5 > 1.5).mean()) if len(r5) else 0.2
    f18 = float((r5 > 1.8).mean()) if len(r5) else 0.1
    z5_10 = float(np.percentile(z5, 10)) / H if len(z5) else 0.3
    z5_50 = float(np.percentile(z5, 50)) / H if len(z5) else 0.65
    z6 = z[cls == 6]
    z6_50 = float(np.percentile(z6, 50)) / H if len(z6) >= 10 else 0.35
    clen = float(np.clip(1.0 - z5_10, 0.15, 0.9))
    m_in = rad < 0.5
    i_med = float(np.median(inten)) if len(inten) else 27000.0
    i_iqr = float(np.percentile(inten, 90) - np.percentile(inten, 10)) + 1.0
    oz_i = np.argsort(z[m_in])
    zi_s = z[m_in][oz_i]
    ii_s = (inten[m_in][oz_i] - i_med) / i_iqr
    lo_i = np.searchsorted(zi_s, gz - 0.65)
    hi_i = np.searchsorted(zi_s, gz + 0.65)
    int_in = np.array([float(np.median(ii_s[a:b])) if b - a >= 5 else 0.0 for a, b in zip(lo_i, hi_i)], np.float64)
    int_in = gaussian_filter1d(int_in, 1.5, mode='nearest')
    prof = np.column_stack([np.sqrt(vox25_5), np.sqrt(cpa25_5), np.sqrt(vox40_5), np.sqrt(cpa40_5), np.sqrt(vox40_56), np.sqrt(cpa40_56), np.sqrt(cpa25_lo), int_in]).astype(np.float32)
    glob = np.array([H, float(np.sqrt(cpa25_all)), float(np.sqrt(cpa40_all)), float(np.sqrt(vox25_all)), float(np.sqrt(vox40_all)), float(np.sqrt(cpa40_56_all)), float(np.sqrt(vox40_56_all)), float(np.sqrt(cpa25_full)), r_hi50, c_r85_sec, d4_med, d4_q35, d_lr, f15, f18, z5_10, z5_50, z6_50, clen, float(np.sqrt(cpa25_all) * clen), float(np.sqrt(cpa25_all) * np.sqrt(H / 25.0))], dtype=np.float32)
    return dict(gz=gz.astype(np.float32), prof=prof, glob=glob)

def extract_split_nov3(mode: str):
    out_p = ROOT / 'preds' / f'no_stem_v3_{mode}.npz'
    t0 = time.time()
    trees = load(mode)
    tids = sorted((t for t in trees if source_of(t) == 'NO'))
    res = {}
    globs = {}
    for tid in tids:
        r = extract_no_v3_tree(mode, tid, trees[tid])
        globs[tid] = r['glob']
        for k, v in r.items():
            res[f'{tid}_{k}'] = v
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, **res)
    print(f'Saved {out_p} ({len(tids)} trees, glob={len(next(iter(globs.values())))}) in {time.time() - t0:.1f}s', flush=True)
    return globs

def check_shift(g_tr, g_te):
    M_tr = np.vstack(list(g_tr.values()))
    mu = M_tr.mean(0)
    sd = np.maximum(M_tr.std(0), 1e-06)
    names = ['H', 'sqrtCPA25', 'sqrtCPA40', 'sqrtV25', 'sqrtV40', 'sqrtCPA56', 'sqrtV56', 'sqrtCPAfull', 'rhi50', 'cr85sec', 'd4med', 'd4q35', 'dlr', 'f15', 'f18', 'z5_10', 'z5_50', 'z6_50', 'clen', 'cpa_cl', 'cpa_H']
    print('=== NO v3 test feature z-scores ===')
    for tid in sorted(g_te):
        z = (g_te[tid] - mu) / sd
        hi = [(names[j], round(float(z[j]), 2)) for j in range(len(names)) if abs(z[j]) > 1.8]
        print(f'  {tid:15s}: H={g_te[tid][0]:.1f} sqrtCPA25={g_te[tid][1]:.2f} d4q35={g_te[tid][11]:.3f} f15={g_te[tid][13]:.2f} | |z|>1.8: {hi}')

def main_nov3():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    g_tr = extract_split_nov3('train') if mode in ('train', 'all') else None
    g_te = extract_split_nov3('test') if mode in ('test', 'all') else None
    if g_tr and g_te:
        check_shift(g_tr, g_te)


# ==========================================================================
# Stage module: extract_sway_v1.py (sway)
# ==========================================================================

'Extract wind-sway / multi-scan elliptical cross-section debiasing features for FI & SE\n(preds/stem_sway_{train,test}.npz).\n\nReuses C^2 smooth centerlines (zg, cx, cy) and c50 on gz from preds/stem_cyl_v2_{train,test}.npz.\nUsage: python src/extract_sway_v1.py [train|test|all]\n'

def _one_tree(args):
    split, tid, zg, cx_s, cy_s, gz, c50 = args
    las = laspy.read(str(DATA / split / 'laz' / f'{tid}.laz'))
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)
    dx_all = x - np.interp(z, zg, cx_s)
    dy_all = y - np.interp(z, zg, cy_s)
    rad_all = np.hypot(dx_all, dy_all)
    ng = len(gz)
    out = np.zeros((ng, 11), dtype=np.float32)
    order = np.argsort(z)
    zs = z[order]
    dxs = dx_all[order]
    dys = dy_all[order]
    rs = rad_all[order]
    w_iso = np.ones(ng, dtype=np.float64)
    for i, zh in enumerate(gz):
        c50_i = float(c50[i])
        lo = int(np.searchsorted(zs, zh - 0.2, side='left'))
        hi = int(np.searchsorted(zs, zh + 0.2, side='right'))
        r_sl = rs[lo:hi]
        ms = r_sl < max(0.22, 0.75 * c50_i)
        if int(ms.sum()) < 16:
            out[i] = (c50_i, c50_i, 1.0, c50_i, c50_i, c50_i, 0.015, c50_i, c50_i, c50_i, c50_i)
            w_iso[i] = 0.05
            continue
        pts = np.column_stack([dxs[lo:hi][ms], dys[lo:hi][ms]])
        rr = r_sl[ms]
        pts0 = pts - pts.mean(axis=0)
        cov = np.cov(pts0.T)
        ev, evec = np.linalg.eigh(cov)
        d_min = float(2.0 * np.sqrt(2.0 * max(float(ev[0]), 1e-08)))
        d_maj = float(2.0 * np.sqrt(2.0 * max(float(ev[1]), 1e-08)))
        ecc = min(d_maj / max(d_min, 0.0001), 5.0)
        proj = pts0 @ evec
        sp_min = float(np.percentile(proj[:, 0], 95) - np.percentile(proj[:, 0], 5))
        sp_min90 = float(np.percentile(proj[:, 0], 90) - np.percentile(proj[:, 0], 10))
        sp_maj = float(np.percentile(proj[:, 1], 95) - np.percentile(proj[:, 1], 5))
        r_iqr = float(np.percentile(rr, 75) - np.percentile(rr, 25))
        r_2p20 = float(2.0 * np.percentile(rr, 20))
        r_2p30 = float(2.0 * np.percentile(rr, 30))
        d_desway = min(c50_i, sp_min) if ecc > 1.25 and sp_min > 0.03 else c50_i
        out[i] = (d_min, d_maj, ecc, sp_min, sp_min90, sp_maj, r_iqr, r_2p20, r_2p30, d_desway, d_desway)
        w_iso[i] = min(float(len(rr)) / 50.0, 2.0)
    out[:, 10] = iso_dec(out[:, 9].astype(np.float64), w_iso).astype(np.float32)
    return (tid, gz.astype(np.float32), out)

def build_split(mode: str):
    t0 = time.time()
    cyl = np.load(ROOT / 'preds' / f'stem_cyl_v2_{mode}.npz')
    tids = sorted((p.stem for p in (DATA / mode / 'laz').glob('*.laz') if source_of(p.stem) in ('FI', 'SE')))
    tasks = [(mode, tid, cyl[f'{tid}_zg'], cyl[f'{tid}_cx'], cyl[f'{tid}_cy'], cyl[f'{tid}_gz'], cyl[f'{tid}_feats'][:, 0]) for tid in tids]
    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    save_d = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for tid, gz, arr in ex.map(_one_tree, tasks, chunksize=4):
            save_d[f'{tid}_gz'] = gz
            save_d[f'{tid}_sway'] = arr
    out_p = ROOT / 'preds' / f'stem_sway_{mode}.npz'
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, **save_d)
    print(f'Saved {out_p} ({len(tids)} trees) in {time.time() - t0:.1f}s', flush=True)
    if mode == 'train':
        refs, _ = read_refs(V2)
        hi_c50, hi_des, hi_env = ([], [], [])
        p2_c50, p2_des = ([], [])
        for tid in tids:
            if source_of(tid) != 'FI' or tid not in refs:
                continue
            zr, dr = refs[tid]
            H = float(load('train')[tid]['H'])
            gz = save_d[f'{tid}_gz']
            sw = save_d[f'{tid}_sway']
            c50 = np.interp(zr, gz, cyl[f'{tid}_feats'][:, 0])
            des = np.interp(zr, gz, sw[:, 9])
            env = np.interp(zr, gz, sw[:, 10])
            mh = zr >= 0.55 * H
            if mh.any():
                hi_c50.append(c50[mh] - dr[mh])
                hi_des.append(des[mh] - dr[mh])
                hi_env.append(env[mh] - dr[mh])
            if tid in ('214', '201', '218'):
                p2_c50.append(float(np.sqrt(np.mean((c50 - dr) ** 2))))
                p2_des.append(float(np.sqrt(np.mean((env - dr) ** 2))))
        r_c = float(np.sqrt(np.mean(np.concatenate(hi_c50) ** 2)))
        r_d = float(np.sqrt(np.mean(np.concatenate(hi_des) ** 2)))
        r_e = float(np.sqrt(np.mean(np.concatenate(hi_env) ** 2)))
        print(f'  Train FI >=0.55H raw RMSE: c50={r_c:.4f} -> d_desway={r_d:.4f} -> env_sway={r_e:.4f}', flush=True)
        print(f'  Plot 2 outliers (214,201,218) raw c50 vs env_sway RMSE: {[round(x, 4) for x in p2_c50]} -> {[round(x, 4) for x in p2_des]}', flush=True)

def main_sway():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if mode in ('train', 'all'):
        build_split('train')
    if mode in ('test', 'all'):
        build_split('test')

SD = SimpleNamespace(feats=feats, load=load, main=main_sd, model=model, source_of=source_of, train_rows=train_rows)
ES = SimpleNamespace(SRC=SRC, V1=V1, V2=V2, boot_idx=boot_idx, errors=errors, eval_points=eval_points, fmt=fmt, grid=grid, iso_dec=iso_dec, main=main_es, oof_profiles=oof_profiles, read_refs=read_refs, summary=summary, test_weights=test_weights)
EV = SimpleNamespace(LAMS=LAMS, compare=compare, honly_feats=honly_feats, main=main_ev, nested=nested, oof_honly=oof_honly)
ES7 = SimpleNamespace(group_of=group_of, report_diagnostics=report_diagnostics, run_v6_diag=run_v6_diag, split_base_profiles=split_base_profiles)
SEC1 = SimpleNamespace(extract_sec=extract_sec, main=main_sec1)
SEC2 = SimpleNamespace(extract_split=extract_split_sec2, fit_reg_circle_irls=fit_reg_circle_irls, main=main_sec2)
NO_C4 = SimpleNamespace(_fit_taper_ls=_fit_taper_ls, extract_split=extract_split_noc4, main=main_noc4)
NO_V3 = SimpleNamespace(_vox_cpa_profiles=_vox_cpa_profiles, check_shift=check_shift, extract_no_v3_tree=extract_no_v3_tree, extract_split=extract_split_nov3, main=main_nov3)
ESW = SimpleNamespace(_one_tree=_one_tree, build_split=build_split, main=main_sway)

if __name__ == "__main__":
    if "--stage" not in sys.argv and ("-h" in sys.argv or "--help" in sys.argv):
        print("usage:", Path(sys.argv[0]).name, "--stage {sec1,sec2,c4,no3,sway} [stage args...]")
        raise SystemExit(0)
    _ap = argparse.ArgumentParser(add_help=False)
    _ap.add_argument("--stage", choices=["sec1", "sec2", "c4", "no3", "sway"], required=True)
    _a, _rest = _ap.parse_known_args()
    sys.argv = [sys.argv[0], *_rest]
    if _a.stage == "sec1":
        main_sec1()
    elif _a.stage == "sec2":
        main_sec2()
    elif _a.stage == "c4":
        main_noc4()
    elif _a.stage == "no3":
        main_nov3()
    elif _a.stage == "sway":
        main_sway()
