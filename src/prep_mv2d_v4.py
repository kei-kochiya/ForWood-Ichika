"""Phase 1B (v17): FI-Specialist Bark-Attachment Multi-View 2D Extractor (`prep_mv2d_v4.py`).

Extracts 100% geometric (0% intensity), 7-channel 6-view 2D cylindrical projections on
centered 1-cm height slices `zb` using refreshed `stem_cyl_v4` centerlines + bark radius:
  Ch 0: norm_log_pt (raw point counts / 41-cm mean)
  Ch 1: depth_std (out-of-plane v spread)
  Ch 2: mean_wood (2.2 cm voxel PCA wood score)
  Ch 3: mean_sph (2.2 cm voxel PCA sphericity)
  Ch 4: mean_pitch (2.2 cm voxel horizontal pitch)
  Ch 5: attach_vote_mv (woody branch voxels back-projected along ray onto z_attach)
  Ch 6: signed_slope_mv (radially outward signed slope [-1.25, +1.25])

Saves temporary `cache_mv2d_v4/{train,test}/{tid}.npz` (`mv` (6, 7, L, 48) float16, `zb`, `H`).

Usage:
  e:\\coda\\.venv\\Scripts\\python.exe src/prep_mv2d_v4.py
"""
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
import prep_mv2d as PM
import stem_diam as SD

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"

ANGLES_DEG = (0.0, 30.0, 60.0, 90.0, 120.0, 150.0)
ANGLES = np.radians(ANGLES_DEG)
U_EDGES = PM.U_EDGES  # 49 edges -> 48 non-uniform bins [-1.75, 1.75]
NU = len(U_EDGES) - 1  # 48
VOX_SIZE = 0.022
KNN = 16


def _extract_tree_mv2d_v4(args):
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

    dx = x - np.interp(z, zg, cx_s)
    dy = y - np.interp(z, zg, cy_s)
    r = np.hypot(dx, dy)

    # Centered 1-cm height binning (zero Z-phase bias)
    iz = np.floor((z - (z0 - 0.5 * binw)) / binw).astype(np.int32)
    m_pt = (iz >= 0) & (iz < L) & (r <= 1.75)

    # Voxelized 2.2 cm PCA structure tensor + branch-ray attachment (ZERO intensity!)
    Pv = None
    dx_v = dy_v = iz_v = mv_v = None
    wood_v = sph_v = pitch_v = slope_v = None
    m_att = iz_att = w_att = None

    if m_pt.sum() >= 16:
        P = np.column_stack([x[m_pt], y[m_pt], z[m_pt]])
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
            dx_v = Pv[:, 0] - np.interp(zv, zg, cx_s)
            dy_v = Pv[:, 1] - np.interp(zv, zg, cy_s)
            rv = np.hypot(dx_v, dy_v)
            drv = rv - np.interp(zv, gz, r_stem_g)

            lin_v = (e2 - e1) / (e2 + 1e-9)
            sph_v = e0 / (e2 + 1e-9)
            dot = dx_v * v2[:, 0] + dy_v * v2[:, 1]
            sgn = np.where(dot >= 0.0, 1.0, -1.0)
            vz_out = v2[:, 2] * sgn
            rad_v = np.abs(dot) / (rv + 1e-6)
            pitch_v = 1.0 - np.abs(v2[:, 2])
            wood_v = lin_v * rad_v * (1.0 - sph_v)
            slope_v = np.clip(vz_out / np.maximum(rad_v, 0.35), -1.25, 1.25)

            iz_v = np.floor((zv - (z0 - 0.5 * binw)) / binw).astype(np.int32)
            mv_v = (iz_v >= 0) & (iz_v < L)

            z_att = zv - slope_v * drv
            iz_att = np.floor((z_att - (z0 - 0.5 * binw)) / binw).astype(np.int32)
            m_att = (
                (iz_att >= 0) & (iz_att < L)
                & (drv >= 0.025) & (drv < 1.15)
                & (lin_v > 0.35) & (rad_v > 0.35) & (sph_v < 0.28)
            )
            w_att = (lin_v * rad_v * (1.0 - sph_v) * np.exp(-np.maximum(drv, 0.0) / 0.55)).astype(np.float64)
        else:
            Pv = None

    V = len(ANGLES)
    mv = np.zeros((V, 7, L, NU), dtype=np.float16)
    n_cells = L * NU
    iz_p = iz[m_pt]
    dx_p, dy_p = dx[m_pt], dy[m_pt]

    for vi, ang in enumerate(ANGLES):
        ca, sa = float(np.cos(ang)), float(np.sin(ang))
        # Channels 0 & 1: norm_log_pt and depth_std from raw points
        u_p = dx_p * ca + dy_p * sa
        v_p = -dx_p * sa + dy_p * ca
        mp = (u_p >= U_EDGES[0]) & (u_p < U_EDGES[-1])
        pt_cnt = np.zeros((L, NU), dtype=np.float32)
        depth_std = np.zeros((L, NU), dtype=np.float32)
        if mp.any():
            iu = np.clip(np.searchsorted(U_EDGES, u_p[mp], side="right") - 1, 0, NU - 1)
            fl = iz_p[mp] * NU + iu
            cnt_f = np.bincount(fl, minlength=n_cells).astype(np.float64)
            s1 = np.bincount(fl, weights=v_p[mp], minlength=n_cells)
            s2 = np.bincount(fl, weights=v_p[mp] * v_p[mp], minlength=n_cells)
            den = np.maximum(cnt_f, 1.0)
            var = np.where(cnt_f >= 2.0, np.maximum(s2 / den - (s1 / den) ** 2, 0.0), 0.0)
            pt_cnt = cnt_f.astype(np.float32).reshape(L, NU)
            depth_std = np.sqrt(var).astype(np.float32).reshape(L, NU)

        lp = np.log1p(pt_cnt)
        bg = uniform_filter1d(lp.mean(axis=1, keepdims=True), size=41, axis=0, mode="nearest")
        norm_log_pt = np.where(pt_cnt > 0, lp / np.maximum(bg, 0.1), 0.0).astype(np.float32)

        # Channels 2, 3, 4, 6: voxel 3D wood, sphericity, pitch, signed_slope projected at iz_v
        mean_w = np.zeros((L, NU), dtype=np.float32)
        mean_s = np.zeros((L, NU), dtype=np.float32)
        mean_p = np.zeros((L, NU), dtype=np.float32)
        mean_sl = np.zeros((L, NU), dtype=np.float32)
        if Pv is not None and mv_v.any():
            uv = dx_v[mv_v] * ca + dy_v[mv_v] * sa
            muv = (uv >= U_EDGES[0]) & (uv < U_EDGES[-1])
            if muv.any():
                idx_m = np.flatnonzero(mv_v)[muv]
                iuv = np.clip(np.searchsorted(U_EDGES, uv[muv], side="right") - 1, 0, NU - 1)
                fv = iz_v[idx_m] * NU + iuv
                vc = np.maximum(np.bincount(fv, minlength=n_cells).astype(np.float32), 1.0)
                mean_w = (np.bincount(fv, weights=wood_v[idx_m], minlength=n_cells) / vc).astype(np.float32).reshape(L, NU)
                mean_s = (np.bincount(fv, weights=sph_v[idx_m], minlength=n_cells) / vc).astype(np.float32).reshape(L, NU)
                mean_p = (np.bincount(fv, weights=pitch_v[idx_m], minlength=n_cells) / vc).astype(np.float32).reshape(L, NU)
                mean_sl = np.clip(
                    (np.bincount(fv, weights=slope_v[idx_m], minlength=n_cells) / vc).astype(np.float32).reshape(L, NU),
                    -1.25,
                    1.25,
                )

        # Channel 5: attach_vote_mv projected at back-projected bark attachment iz_att
        att_mv = np.zeros((L, NU), dtype=np.float32)
        if Pv is not None and m_att.any():
            ua = dx_v[m_att] * ca + dy_v[m_att] * sa
            mua = (ua >= U_EDGES[0]) & (ua < U_EDGES[-1])
            if mua.any():
                idx_a = np.flatnonzero(m_att)[mua]
                iua = np.clip(np.searchsorted(U_EDGES, ua[mua], side="right") - 1, 0, NU - 1)
                fa = iz_att[idx_a] * NU + iua
                att_raw = np.bincount(fa, weights=w_att[idx_a], minlength=n_cells).astype(np.float32).reshape(L, NU)
                lp_a = np.log1p(att_raw)
                bg_a = uniform_filter1d(lp_a.mean(axis=1, keepdims=True), size=41, axis=0, mode="nearest")
                att_mv = (lp_a - bg_a).astype(np.float32)

        mv[vi, 0] = norm_log_pt.astype(np.float16)
        mv[vi, 1] = depth_std.astype(np.float16)
        mv[vi, 2] = mean_w.astype(np.float16)
        mv[vi, 3] = mean_s.astype(np.float16)
        mv[vi, 4] = mean_p.astype(np.float16)
        mv[vi, 5] = att_mv.astype(np.float16)
        mv[vi, 6] = mean_sl.astype(np.float16)

    out_dir = ROOT / "cache_mv2d_v4" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{tid}.npz", mv=mv, zb=zb, H=np.float32(H))
    return tid


def extract_split(split: str):
    t0 = time.time()
    cyl4 = np.load(ROOT / "preds" / f"stem_cyl_v4_{split}.npz")
    tids = sorted(p.stem for p in (ROOT / "cache2" / split).glob("*.npz") if SD.source_of(p.stem) in ("FI", "SE"))
    tasks = [
        (split, tid, cyl4[f"{tid}_zg"], cyl4[f"{tid}_cx"], cyl4[f"{tid}_cy"], cyl4[f"{tid}_gz"], cyl4[f"{tid}_feats"][:, 0])
        for tid in tids
    ]
    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        list(ex.map(_extract_tree_mv2d_v4, tasks, chunksize=2))
    cache_sz = sum(f.stat().st_size for f in (ROOT / "cache_mv2d_v4" / split).glob("*.npz")) / 1e6
    print(f"Saved {split}: {len(tids)} mv2d_v4 ({cache_sz:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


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
