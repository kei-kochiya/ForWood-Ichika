"""Phase 1 (v13): Pure-Geometry Multi-View 2D Side-Projection Cache for FI & SE (V=8 angles, Zero Intensity).

Projects each FI/SE tree around its smooth C^2 3D centerline onto V=8 vertical planes
(0, 22.5, ..., 157.5 deg) on exact 1-cm height zb x 48 symmetric horizontal offset bins u.

Channels (4 pure-geometry ch/view):
  log1p(C_thin), log1p(C_wide), C_thin/loc41, log1p(C_br)

Generates cache_mv2d_geo/{train,test}/<TreeID>.npz (compressed float16).
Usage: python src/prep_mv2d_v2_geo.py [train|test|all]
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import laspy
import numpy as np
from scipy.ndimage import uniform_filter1d

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
import stem_diam as SD

ANGLES = np.linspace(0.0, np.pi, 8, endpoint=False, dtype=np.float64)
POS_EDGES = np.array([
    0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24,
    0.28, 0.32, 0.38, 0.45, 0.54, 0.65, 0.78, 0.92, 1.08, 1.25, 1.45, 1.75,
], dtype=np.float64)
U_EDGES = np.concatenate([-POS_EDGES[:0:-1], POS_EDGES])
W_BINS = len(U_EDGES) - 1  # 48


def _hist2d_w(hb, ub, nb):
    idx = hb * W_BINS + ub
    return np.bincount(idx, minlength=nb * W_BINS).astype(np.float32).reshape(nb, W_BINS)


def build_one_tree(args):
    split, tid, cyl_vals = args
    d2 = np.load(ROOT / "cache2" / split / f"{tid}.npz")
    zb = d2["zb"].astype(np.float32)
    nb = len(zb)
    binw = float(zb[1] - zb[0])
    z0 = float(zb[0])
    H = float(d2["H"])

    las = laspy.read(str(DATA / split / "laz" / f"{tid}.laz"))
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)

    zg, cx_s, cy_s, gz, d_c50 = cyl_vals
    dx = x - np.interp(z, zg, cx_s)
    dy = y - np.interp(z, zg, cy_s)
    rad = np.hypot(dx, dy)
    r_stem = np.interp(z, gz.astype(np.float64), 0.5 * d_c50.astype(np.float64))

    in_r = rad < 2.15
    dx, dy, z, rad, r_stem = dx[in_r], dy[in_r], z[in_r], rad[in_r], r_stem[in_r]

    hb_all = np.clip(np.floor((z - z0) / binw).astype(np.int32), 0, nb - 1)
    mv = np.zeros((8, 4, nb, W_BINS), dtype=np.float16)

    for vi, th in enumerate(ANGLES):
        ct, st = float(np.cos(th)), float(np.sin(th))
        u = dx * ct + dy * st
        v = np.abs(-dx * st + dy * ct)
        ub_all = np.digitize(u, U_EDGES) - 1
        valid_u = (ub_all >= 0) & (ub_all < W_BINS)

        m_wide = valid_u & (v < 1.00)
        m_thin = valid_u & (v < 0.25)
        m_br = valid_u & (v < 0.45) & (rad > r_stem + 0.015)

        C_thin = _hist2d_w(hb_all[m_thin], ub_all[m_thin], nb)
        C_wide = _hist2d_w(hb_all[m_wide], ub_all[m_wide], nb)
        C_br = _hist2d_w(hb_all[m_br], ub_all[m_br], nb)

        loc_t = uniform_filter1d(C_thin, size=41, axis=0, mode="nearest") + 0.5
        mv[vi, 0] = np.log1p(C_thin).astype(np.float16)
        mv[vi, 1] = np.log1p(C_wide).astype(np.float16)
        mv[vi, 2] = np.clip(C_thin / loc_t, 0.0, 20.0).astype(np.float16)
        mv[vi, 3] = np.log1p(C_br).astype(np.float16)

    out_p = ROOT / "cache_mv2d_geo" / split / f"{tid}.npz"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, mv=mv, zb=zb, H=np.float32(H))
    return tid, int(out_p.stat().st_size)


def build_split(mode: str):
    t0 = time.time()
    cyl = np.load(ROOT / "preds" / f"stem_cyl_v2_{mode}.npz")
    tids = sorted(p.stem for p in (DATA / mode / "laz").glob("*.laz") if SD.source_of(p.stem) in ("FI", "SE"))
    tasks = [
        (mode, tid, (cyl[f"{tid}_zg"], cyl[f"{tid}_cx"], cyl[f"{tid}_cy"], cyl[f"{tid}_gz"], cyl[f"{tid}_feats"][:, 0]))
        for tid in tids
    ]
    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    tot_b = 0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for _, sz in ex.map(build_one_tree, tasks, chunksize=4):
            tot_b += sz
    print(f"Built cache_mv2d_geo/{mode}: {len(tids)} trees, {tot_b / (1024*1024):.1f} MB in {time.time()-t0:.1f}s", flush=True)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("train", "all"):
        build_split("train")
    if mode in ("test", "all"):
        build_split("test")


if __name__ == "__main__":
    main()
