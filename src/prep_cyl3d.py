import os

os.environ["PYTHONWARNINGS"] = "ignore"

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import laspy
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stem_diam as SD

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"

DR_EDGES = np.array([-0.10, 0.03, 0.08, 0.16, 0.28, 0.45, 0.68, 0.95, 1.25], dtype=np.float64)
NR = len(DR_EDGES) - 1  # 8 radial rings
NAZ = 24                # 24 azimuth bins (15 deg each)
VOX_SIZE = 0.025
KNN = 16


def _extract_tree_cyl3d(args):
    split, tid, zg, cx_s, cy_s, gz, c50_g = args
    c2 = np.load(ROOT / "cache2" / split / f"{tid}.npz")
    zb = c2["zb"].astype(np.float32)
    H = float(c2["H"])
    L = len(zb)
    binw = float(zb[1] - zb[0])
    z0 = float(zb[0])

    las = laspy.read(str(DATA / split / "laz" / f"{tid}.laz"))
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

    # Centered 1-cm height binning: zero phase bias relative to ground-truth Z
    iz = np.floor((z - (z0 - 0.5 * binw)) / binw).astype(np.int32)
    valid_h = (iz >= 0) & (iz < L)

    # Channel 0: height-normalized log raw point counts on (L, NR, NAZ)
    m_pt = valid_h & (dr >= DR_EDGES[0]) & (dr < DR_EDGES[-1])
    pt_cnt = np.zeros((L, NR, NAZ), dtype=np.float32)
    if m_pt.any():
        ir = np.searchsorted(DR_EDGES, dr[m_pt], side="right") - 1
        ir = np.clip(ir, 0, NR - 1)
        ang = np.arctan2(dy[m_pt], dx[m_pt])
        ia = np.floor((ang + np.pi) / (2.0 * np.pi) * NAZ).astype(np.int32) % NAZ
        flat = (iz[m_pt] * NR + ir) * NAZ + ia
        pt_cnt = np.bincount(flat, minlength=L * NR * NAZ).astype(np.float32).reshape(L, NR, NAZ)

    lp = np.log1p(pt_cnt)
    bg_pt = uniform_filter1d(lp.mean(axis=(1, 2), keepdims=True), size=41, axis=0, mode="nearest")
    norm_log_pt = lp - bg_pt

    # Channels 1..6: 2.5 cm voxel centroids (r < 1.35m for accurate edge kNN, binned within DR_EDGES)
    m_pca = valid_h & (r < 1.35)
    vox_cnt = np.zeros((L, NR, NAZ), dtype=np.float32)
    sum_lin = np.zeros((L, NR, NAZ), dtype=np.float32)
    sum_rad = np.zeros((L, NR, NAZ), dtype=np.float32)
    sum_sph = np.zeros((L, NR, NAZ), dtype=np.float32)
    sum_wood = np.zeros((L, NR, NAZ), dtype=np.float32)
    sum_pitch = np.zeros((L, NR, NAZ), dtype=np.float32)

    if m_pca.sum() >= 16:
        P = np.column_stack([x[m_pca], y[m_pca], z[m_pca]])
        q = np.floor(P / VOX_SIZE).astype(np.int64)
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
            cov = np.einsum("nki,nkj->nij", dP, dP)
            evals, evecs = np.linalg.eigh(cov)
            evals = np.maximum(evals, 0.0)
            e0, e1, e2 = evals[:, 0], evals[:, 1], evals[:, 2]
            v2 = evecs[:, :, 2]

            zv = Pv[:, 2]
            cx_v = np.interp(zv, zg, cx_s)
            cy_v = np.interp(zv, zg, cy_s)
            dx_v = Pv[:, 0] - cx_v
            dy_v = Pv[:, 1] - cy_v
            rv = np.hypot(dx_v, dy_v)
            drv = rv - np.interp(zv, gz, r_stem_g)

            lin = (e2 - e1) / (e2 + 1e-9)
            sph = e0 / (e2 + 1e-9)
            rad_align = np.abs(dx_v * v2[:, 0] + dy_v * v2[:, 1]) / (rv + 1e-6)
            pitch_h = 1.0 - np.abs(v2[:, 2])
            wood_score = lin * rad_align * (1.0 - sph)

            iz_v = np.floor((zv - (z0 - 0.5 * binw)) / binw).astype(np.int32)
            mv = (iz_v >= 0) & (iz_v < L) & (drv >= DR_EDGES[0]) & (drv < DR_EDGES[-1])
            if mv.any():
                ir_v = np.clip(np.searchsorted(DR_EDGES, drv[mv], side="right") - 1, 0, NR - 1)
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

    cyl = np.stack(
        [norm_log_pt, log_vox, mean_lin, mean_rad, mean_sph, mean_wood, mean_pitch],
        axis=0,
    ).astype(np.float16)

    # Compact (L, 12) float32 3D-wood summary profile for Stage-2 candidate reranking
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

    # Angular sector statistics in branch zone R in [1..4] (0.03..0.45 m from bark)
    bz_sum_w = sum_wood[:, 1:5, :].sum(axis=1)
    bz_cnt = vox_cnt[:, 1:5, :].sum(axis=1)
    bz_mean_w = bz_sum_w / np.maximum(bz_cnt, 1.0)
    has_vox = bz_cnt > 0
    w_az_cov = ((has_vox & (bz_mean_w > 0.25)).sum(axis=1) / float(NAZ)).astype(np.float32)
    w_wood_std = bz_mean_w.std(axis=1).astype(np.float32)

    w_in_mid = w_in_wood + w_mid_wood
    w_wood_rel = (w_in_mid - uniform_filter1d(w_in_mid, size=41, axis=0, mode="nearest")).astype(np.float32)
    bz_lv = np.log1p(bz_cnt.sum(axis=1)).astype(np.float32)
    w_vox_rel = (bz_lv - uniform_filter1d(bz_lv, size=41, axis=0, mode="nearest")).astype(np.float32)

    W = np.column_stack([
        w_in_wood, w_mid_wood, w_out_wood,
        w_in_lin, w_mid_lin, w_in_sph, w_in_rad, w_in_pitch,
        w_az_cov, w_wood_std, w_wood_rel, w_vox_rel,
    ]).astype(np.float32)

    out_dir = ROOT / "cache_cyl3d" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{tid}.npz", cyl=cyl, zb=zb, H=np.float32(H))
    return tid, zb, W


def extract_split(split: str):
    t0 = time.time()
    cyl4 = np.load(ROOT / "preds" / f"stem_cyl_v4_{split}.npz")
    tids = sorted(p.stem for p in (ROOT / "cache2" / split).glob("*.npz") if SD.source_of(p.stem) in ("FI", "SE"))
    tasks = [
        (split, tid, cyl4[f"{tid}_zg"], cyl4[f"{tid}_cx"], cyl4[f"{tid}_cy"], cyl4[f"{tid}_gz"], cyl4[f"{tid}_feats"][:, 0])
        for tid in tids
    ]
    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    prof = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for tid, zb, W in ex.map(_extract_tree_cyl3d, tasks, chunksize=2):
            prof[f"{tid}_zb"] = zb
            prof[f"{tid}_W"] = W
    out_p = ROOT / "preds" / f"wood3d_prof_{split}.npz"
    np.savez_compressed(out_p, **prof)
    cache_sz = sum(f.stat().st_size for f in (ROOT / "cache_cyl3d" / split).glob("*.npz")) / 1e6
    print(f"Saved {split}: {len(tids)} cyl3d ({cache_sz:.1f} MB) + {out_p} in {time.time()-t0:.1f}s", flush=True)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("train", "all"):
        extract_split("train")
    if mode in ("test", "all"):
        extract_split("test")
    tot_gb = sum(f.stat().st_size for f in ROOT.rglob("*") if f.is_file()) / (1024 ** 3)
    print(f"Total workspace disk usage: {tot_gb:.3f} GB", flush=True)
    assert tot_gb < 11.5, f"Disk budget exceeded: {tot_gb:.3f} GB"


if __name__ == "__main__":
    main()
