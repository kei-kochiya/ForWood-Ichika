"""Phase 1 (v17): 3D Branch-Ray Bark-Attachment Tensor & Compact Profile Extractor.

Extracts 100% geometric (0% intensity) 3D cylindrical tensors on 1-cm height slices
centered on refreshed `stem_cyl_v4` centerlines + bark radii:
  Channels 0..6: pure-geo cylindrical structure-tensor channels (matching `prep_cyl3d.py`,
                 upgraded to VOX_SIZE=0.022 m for sharper branch isolation)
  Channel 7 (`attach_vote_2d`): woody branch voxels back-projected along their radially
                 outward principal eigenvector `v2_out` onto bark height `z_attach = z - slope * dr`
  Channel 8 (`signed_slope`): radially outward branch slope `clip(vz_out / max(vr_out, 0.35), -1.25, 1.25)`
  Channel 9 (`bark_bump_dr`): near-bark collar point radial protrusion (`dr in [-0.04, 0.10]`)
                 relative to 41-cm vertical moving baseline (detects dead stubs on bare trunks)

Outputs:
  - Temporary `cache_attach3d/{train,test}/{tid}.npz` (`cyl` (10, L, 8, 24) float16, `zb`, `H`)
  - Compact permanent `preds/attach_prof_{train,test}.npz` (`{tid}_zb`, `{tid}_A` (L, 18) float32)

Usage:
  e:\\coda\\.venv\\Scripts\\python.exe src/prep_attach3d.py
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
import stem_diam as SD

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"

DR_EDGES = np.array([-0.10, 0.03, 0.08, 0.16, 0.28, 0.45, 0.68, 0.95, 1.25], dtype=np.float64)
NR = len(DR_EDGES) - 1  # 8 radial rings
NAZ = 24                # 24 azimuth bins (15 deg each)
VOX_SIZE = 0.022
KNN = 16
ATT_BANDS = np.array([0.03, 0.10, 0.28, 0.68, 1.15], dtype=np.float64)


def _extract_tree_attach3d(args):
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
    dr = r - np.interp(z, gz, r_stem_g)

    # Centered 1-cm height binning: zero phase bias vs ground-truth Z
    iz = np.floor((z - (z0 - 0.5 * binw)) / binw).astype(np.int32)
    valid_h = (iz >= 0) & (iz < L)
    nn_tot = L * NR * NAZ

    # Channel 0: height-normalized log raw point counts on (L, NR, NAZ)
    m_pt = valid_h & (dr >= DR_EDGES[0]) & (dr < DR_EDGES[-1])
    pt_cnt = np.zeros((L, NR, NAZ), dtype=np.float32)
    if m_pt.any():
        ir = np.clip(np.searchsorted(DR_EDGES, dr[m_pt], side="right") - 1, 0, NR - 1)
        ang = np.arctan2(dy[m_pt], dx[m_pt])
        ia = np.floor((ang + np.pi) / (2.0 * np.pi) * NAZ).astype(np.int32) % NAZ
        flat = (iz[m_pt] * NR + ir) * NAZ + ia
        pt_cnt = np.bincount(flat, minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)

    lp = np.log1p(pt_cnt)
    bg_pt = uniform_filter1d(lp.mean(axis=(1, 2), keepdims=True), size=41, axis=0, mode="nearest")
    norm_log_pt = lp - bg_pt

    # Channel 9 & inner-bark stub profiles: near-bark collar dr in [-0.04, 0.10]
    bark_ch = np.zeros((L, NR, NAZ), dtype=np.float32)
    stub_prof = np.zeros((L, 3), dtype=np.float32)
    m_bark = valid_h & (dr >= -0.04) & (dr < 0.10)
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

        # Count-weighted 41-cm baseline so occluded sectors do not pull mean toward 0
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

    # Channels 1..8 & attach_prof: 2.2 cm voxel centroids (r < 1.40 m for clean boundary kNN)
    m_pca = valid_h & (r < 1.40)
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

            lin = (e2 - e1) / (e2 + 1e-9)
            sph = e0 / (e2 + 1e-9)
            dot = dx_v * v2[:, 0] + dy_v * v2[:, 1]
            sgn = np.where(dot >= 0.0, 1.0, -1.0)
            vz_out = v2[:, 2] * sgn
            vr_out = np.abs(dot) / (rv + 1e-6)
            pitch_h = 1.0 - np.abs(v2[:, 2])
            wood_score = lin * vr_out * (1.0 - sph)
            slope_v = np.clip(vz_out / np.maximum(vr_out, 0.35), -1.25, 1.25)

            iz_v = np.floor((zv - (z0 - 0.5 * binw)) / binw).astype(np.int32)
            ia_all = np.floor((np.arctan2(dy_v, dx_v) + np.pi) / (2.0 * np.pi) * NAZ).astype(np.int32) % NAZ

            mv = (iz_v >= 0) & (iz_v < L) & (drv >= DR_EDGES[0]) & (drv < DR_EDGES[-1])
            if mv.any():
                ir_v = np.clip(np.searchsorted(DR_EDGES, drv[mv], side="right") - 1, 0, NR - 1)
                fv = (iz_v[mv] * NR + ir_v) * NAZ + ia_all[mv]
                vox_cnt = np.bincount(fv, minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)
                sum_lin = np.bincount(fv, weights=lin[mv], minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)
                sum_rad = np.bincount(fv, weights=vr_out[mv], minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)
                sum_sph = np.bincount(fv, weights=sph[mv], minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)
                sum_wood = np.bincount(fv, weights=wood_score[mv], minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)
                sum_pitch = np.bincount(fv, weights=pitch_h[mv], minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)
                sum_slope = np.bincount(fv, weights=slope_v[mv], minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)

            # Back-projected 3D branch-ray bark attachment at z_att = zv - slope * drv
            z_att = zv - slope_v * drv
            iz_att = np.floor((z_att - (z0 - 0.5 * binw)) / binw).astype(np.int32)
            m_att = (
                (iz_att >= 0) & (iz_att < L)
                & (drv >= 0.025) & (drv < 1.15)
                & (lin > 0.35) & (vr_out > 0.35) & (sph < 0.28)
            )
            if m_att.any():
                w_att = (lin[m_att] * vr_out[m_att] * (1.0 - sph[m_att]) * np.exp(-drv[m_att] / 0.55)).astype(np.float64)
                ir_a = np.clip(np.searchsorted(DR_EDGES, drv[m_att], side="right") - 1, 0, NR - 1)
                ia_a = ia_all[m_att]
                iza = iz_att[m_att]
                fa = (iza * NR + ir_a) * NAZ + ia_a
                att_cnt = np.bincount(fa, weights=w_att, minlength=nn_tot).astype(np.float32).reshape(L, NR, NAZ)

                # Compact bands & azimuthal consensus at z_attach
                ib4 = np.clip(np.searchsorted(ATT_BANDS, drv[m_att], side="right") - 1, 0, 3)
                att_band_raw = np.log1p(
                    np.bincount(iza * 4 + ib4, weights=w_att, minlength=L * 4).astype(np.float32).reshape(L, 4)
                )
                att_az_mat = np.log1p(
                    np.bincount(iza * NAZ + ia_a, weights=w_att, minlength=L * NAZ).astype(np.float32).reshape(L, NAZ)
                )

                sl_a = slope_v[m_att]
                sw_z = np.bincount(iza, weights=w_att, minlength=L)
                ss1 = np.bincount(iza, weights=w_att * sl_a, minlength=L)
                ss2 = np.bincount(iza, weights=w_att * sl_a * sl_a, minlength=L)
                has_w = sw_z > 1e-4
                mu_sl = np.where(has_w, ss1 / np.maximum(sw_z, 1e-4), 0.0)
                sd_sl = np.where(has_w, np.sqrt(np.maximum(ss2 / np.maximum(sw_z, 1e-4) - mu_sl * mu_sl, 0.0)), 0.0)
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
    bg_att = uniform_filter1d(lp_att.mean(axis=(1, 2), keepdims=True), size=41, axis=0, mode="nearest")
    attach_vote_2d = lp_att - bg_att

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
        ],
        axis=0,
    ).astype(np.float16)

    # 18-column compact attach_prof (L, 18)
    att_band_rel = (att_band_raw - uniform_filter1d(att_band_raw, size=41, axis=0, mode="nearest")).astype(np.float32)
    az_frac = (att_az_mat > 0.15).mean(axis=1).astype(np.float32)
    opp_conv = np.minimum(att_az_mat, np.roll(att_az_mat, NAZ // 2, axis=1)).max(axis=1).astype(np.float32)
    max_az = att_az_mat.max(axis=1).astype(np.float32)
    top3_az = np.sort(att_az_mat, axis=1)[:, -3:].sum(axis=1).astype(np.float32)
    az_std = att_az_mat.std(axis=1).astype(np.float32)

    A = np.column_stack([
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
    ]).astype(np.float32)
    assert A.shape == (L, 18), f"Unexpected attach_prof shape {A.shape} on {tid}"

    out_dir = ROOT / "cache_attach3d" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{tid}.npz", cyl=cyl, zb=zb, H=np.float32(H))
    return tid, zb, A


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
        for tid, zb, A in ex.map(_extract_tree_attach3d, tasks, chunksize=2):
            assert np.all(np.isfinite(A)), f"Non-finite attach_prof on {tid}"
            prof[f"{tid}_zb"] = zb
            prof[f"{tid}_A"] = A
    out_p = ROOT / "preds" / f"attach_prof_{split}.npz"
    np.savez_compressed(out_p, **prof)
    cache_sz = sum(f.stat().st_size for f in (ROOT / "cache_attach3d" / split).glob("*.npz")) / 1e6
    print(f"Saved {split}: {len(tids)} attach3d ({cache_sz:.1f} MB) + {out_p} in {time.time()-t0:.1f}s", flush=True)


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
