"""Phase 2.1: Multi-View 2D v2 Side-Projection Cache (V=8 angles + Intensity & Multi-Return Channels).

Projects each tree around its smooth C^2 3D centerline onto V=8 vertical planes
(0, 22.5, ..., 157.5 deg) on exact 1-cm height zb x 48 symmetric horizontal offset bins u.

Channels:
  - FI / SE (6 ch/view): log1p(C_thin), log1p(C_wide), C_thin/loc41, log1p(C_br),
                         mean_I_norm(|v|<0.35), log1p(I-weighted branch count)
  - NO (8 ch/view):      cls 4/6/5 thin+wide height-normalized (6 ch) + mean_I_norm(|v|<0.50) +
                         height-normalized multi-return (rn>=2) branch penetration count.

Generates cache_mv2d_v2/{train,test}/<TreeID>.npz (compressed float16).
Usage: python src/prep_mv2d_v2.py [train|test|all]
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

ANGLES = np.linspace(0.0, np.pi, 8, endpoint=False, dtype=np.float64)  # 0, 22.5, ..., 157.5 deg
POS_EDGES = np.array([
    0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24,
    0.28, 0.32, 0.38, 0.45, 0.54, 0.65, 0.78, 0.92, 1.08, 1.25, 1.45, 1.75,
], dtype=np.float64)
U_EDGES = np.concatenate([-POS_EDGES[:0:-1], POS_EDGES])
W_BINS = len(U_EDGES) - 1  # 48


def _hist2d_w(hb, ub, nb, weights=None):
    idx = hb * W_BINS + ub
    return np.bincount(idx, weights=weights, minlength=nb * W_BINS).astype(np.float32).reshape(nb, W_BINS)


def build_one_tree(args):
    split, tid, cyl_vals = args
    d2 = np.load(ROOT / "cache2" / split / f"{tid}.npz")
    zb = d2["zb"].astype(np.float32)
    nb = len(zb)
    binw = float(zb[1] - zb[0])
    z0 = float(zb[0])
    H = float(d2["H"])
    src = SD.source_of(tid)

    las = laspy.read(str(DATA / split / "laz" / f"{tid}.laz"))
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)
    inten = np.asarray(las.intensity, dtype=np.float64)

    # Winsorized per-tree z-scored intensity
    p10, p50, p90 = np.percentile(inten, [10, 50, 90])
    i_norm = np.clip((inten - p50) / max(p90 - p10, 1.0), -4.0, 4.0).astype(np.float32)

    if src == "NO":
        cno = np.load(ROOT / "cache_no" / split / f"{tid}.npz")
        zg, cx_s, cy_s = cno["sz4"].astype(np.float64), cno["sx4"].astype(np.float64), cno["sy4"].astype(np.float64)
        rz, rr_s = zg, cno["sr4"].astype(np.float64)
        cls = np.asarray(las.classification, dtype=np.uint8)
        rn = np.asarray(las.return_number, dtype=np.uint8)
    else:
        zg, cx_s, cy_s, gz, d_c50 = cyl_vals
        rz, rr_s = gz.astype(np.float64), 0.5 * d_c50.astype(np.float64)
        cls = None
        rn = None

    dx = x - np.interp(z, zg, cx_s)
    dy = y - np.interp(z, zg, cy_s)
    rad = np.hypot(dx, dy)
    r_stem = np.interp(z, rz, rr_s)

    in_r = rad < 2.15
    dx, dy, z, rad, r_stem, i_norm = dx[in_r], dy[in_r], z[in_r], rad[in_r], r_stem[in_r], i_norm[in_r]
    if cls is not None:
        cls = cls[in_r]
        rn = rn[in_r]

    hb_all = np.clip(np.floor((z - z0) / binw).astype(np.int32), 0, nb - 1)
    n_ch = 8 if src == "NO" else 6
    mv = np.zeros((8, n_ch, nb, W_BINS), dtype=np.float16)

    for vi, th in enumerate(ANGLES):
        ct, st = float(np.cos(th)), float(np.sin(th))
        u = dx * ct + dy * st
        v = np.abs(-dx * st + dy * ct)
        ub_all = np.digitize(u, U_EDGES) - 1
        valid_u = (ub_all >= 0) & (ub_all < W_BINS)

        if src != "NO":
            m_wide = valid_u & (v < 1.00)
            m_thin = valid_u & (v < 0.25)
            m_i = valid_u & (v < 0.35)
            m_br = valid_u & (v < 0.45) & (rad > r_stem + 0.015)

            C_thin = _hist2d_w(hb_all[m_thin], ub_all[m_thin], nb)
            C_wide = _hist2d_w(hb_all[m_wide], ub_all[m_wide], nb)
            C_br = _hist2d_w(hb_all[m_br], ub_all[m_br], nb)
            C_i35 = _hist2d_w(hb_all[m_i], ub_all[m_i], nb)
            S_i35 = _hist2d_w(hb_all[m_i], ub_all[m_i], nb, weights=i_norm[m_i])
            w_wood = np.clip(1.0 + 0.5 * i_norm[m_br], 0.1, 3.0)
            C_wood = _hist2d_w(hb_all[m_br], ub_all[m_br], nb, weights=w_wood)

            loc_t = uniform_filter1d(C_thin, size=41, axis=0, mode="nearest") + 0.5
            mv[vi, 0] = np.log1p(C_thin).astype(np.float16)
            mv[vi, 1] = np.log1p(C_wide).astype(np.float16)
            mv[vi, 2] = np.clip(C_thin / loc_t, 0.0, 20.0).astype(np.float16)
            mv[vi, 3] = np.log1p(C_br).astype(np.float16)
            mv[vi, 4] = np.clip(S_i35 / (C_i35 + 1.0), -4.0, 4.0).astype(np.float16)
            mv[vi, 5] = np.log1p(C_wood).astype(np.float16)
        else:
            for ci, cval in enumerate((4, 6, 5)):
                mc = valid_u & (cls == cval)
                mc_thin = mc & (v < 0.40)
                mc_wide = mc & (v < 1.30)
                Ct = _hist2d_w(hb_all[mc_thin], ub_all[mc_thin], nb)
                Cw = _hist2d_w(hb_all[mc_wide], ub_all[mc_wide], nb)
                lt = uniform_filter1d(Ct, size=41, axis=0, mode="nearest") + 0.25
                lw = uniform_filter1d(Cw, size=41, axis=0, mode="nearest") + 0.25
                mv[vi, 2 * ci] = np.clip(Ct / lt, 0.0, 20.0).astype(np.float16)
                mv[vi, 2 * ci + 1] = np.clip(Cw / lw, 0.0, 20.0).astype(np.float16)

            m_i = valid_u & (v < 0.50)
            C_i50 = _hist2d_w(hb_all[m_i], ub_all[m_i], nb)
            S_i50 = _hist2d_w(hb_all[m_i], ub_all[m_i], nb, weights=i_norm[m_i])
            mv[vi, 6] = np.clip(S_i50 / (C_i50 + 1.0), -4.0, 4.0).astype(np.float16)

            m_mr = valid_u & (v < 0.65) & (rn >= 2) & (rad > r_stem + 0.02)
            C_mr = _hist2d_w(hb_all[m_mr], ub_all[m_mr], nb)
            l_mr = uniform_filter1d(C_mr, size=41, axis=0, mode="nearest") + 0.25
            mv[vi, 7] = np.clip(C_mr / l_mr, 0.0, 20.0).astype(np.float16)

    out_p = ROOT / "cache_mv2d_v2" / split / f"{tid}.npz"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, mv=mv, zb=zb, H=np.float32(H))
    return tid, int(out_p.stat().st_size)


def build_split(mode: str):
    t0 = time.time()
    cyl = np.load(ROOT / "preds" / f"stem_cyl_v2_{mode}.npz")
    tids = sorted(p.stem for p in (DATA / mode / "laz").glob("*.laz"))
    tasks = []
    for tid in tids:
        if SD.source_of(tid) == "NO":
            tasks.append((mode, tid, None))
        else:
            tasks.append((mode, tid, (cyl[f"{tid}_zg"], cyl[f"{tid}_cx"], cyl[f"{tid}_cy"], cyl[f"{tid}_gz"], cyl[f"{tid}_feats"][:, 0])))
    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    tot_b = 0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for _, sz in ex.map(build_one_tree, tasks, chunksize=4):
            tot_b += sz
    print(f"Built cache_mv2d_v2/{mode}: {len(tids)} trees, {tot_b / (1024*1024):.1f} MB in {time.time()-t0:.1f}s", flush=True)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("train", "all"):
        build_split("train")
    if mode in ("test", "all"):
        build_split("test")


if __name__ == "__main__":
    main()
