"""Phase 4.1: 3D-Wood Structure-Tensor & Sway-Invariant Minimum-Width Caliper Tracker (stem_cyl_v5).

Targets upper-crown FI branch inflation (Z = 14-22 m) and multi-scan wind-sway peanut distortion:
1. Reuses exact stem_cyl_v4 hybrid centerline & tangent (`zg, cx, cy`).
2. 3D structure-tensor voxel filter (`VOX=0.025 m, KNN=16`): keeps woody bark (`sph < 0.28`, `|n_z| < 0.45`)
   while quantifying foliage clutter fraction `fol_clutter`.
3. Computes 14 clean geometry features per 0.20 m slice (`v5_f`), including calibrated 18-angle
   minimum/median trimmed calipers (`d_caliper_min`, `d_caliper_p15`, `d_caliper_med`), PCA minor-axis
   diameter (`d_minor_pca`), elongation (`ecc_w3d`), woody Huber-IRLS circle (`c50_w3d`), inner
   16-sector quantiles (`q35_w3d`, `q20_w3d`), and monotone upper envelopes (`env_w3d`, `env_cal_min`).

Usage:
  e:\\coda\\.venv\\Scripts\\python.exe src/stem_tracker_v5.py all
"""
import os

os.environ["PYTHONWARNINGS"] = "ignore"

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import laspy
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_stem as ES
import stem_diam as SD
import stem_tracker_v2 as ST2

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"

VOX = 0.025
KNN = 16
CALIPER_NORM = 0.9510565  # p10..p90 span of unit-diameter circle = sin(72 deg)
THETAS = np.linspace(0.0, np.pi, 18, endpoint=False)
COS_T = np.cos(THETAS)[None, :]
SIN_T = np.sin(THETAS)[None, :]


def extract_tree_v5(split: str, tid: str, t_meta, c4_data: dict):
    src = SD.source_of(tid)
    is_se = src == "SE"
    H = float(t_meta["H"])

    zg = c4_data[f"{tid}_zg"].astype(np.float64)
    cx_s = c4_data[f"{tid}_cx"].astype(np.float64)
    cy_s = c4_data[f"{tid}_cy"].astype(np.float64)
    gz = c4_data[f"{tid}_gz"].astype(np.float64)
    c4_f = c4_data[f"{tid}_feats"].astype(np.float64)
    c4_c50 = c4_f[:, 0]
    c4_env = c4_f[:, 9]
    ng = len(gz)

    las = laspy.read(str(DATA / split / "laz" / f"{tid}.laz"))
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)

    cx_pts = np.interp(z, zg, cx_s)
    cy_pts = np.interp(z, zg, cy_s)
    rad_pts = np.hypot(x - cx_pts, y - cy_pts)

    # Intensity-free 2.5 cm voxelization on rad < 0.50 m
    m_near = rad_pts < 0.50
    if m_near.sum() >= 20:
        Pn = np.column_stack([x[m_near], y[m_near], z[m_near]])
        q = np.floor(Pn / VOX).astype(np.int64)
        q -= q.min(axis=0, keepdims=True)
        keys = (q[:, 0] << 40) + (q[:, 1] << 20) + q[:, 2]
        ok_ord = np.argsort(keys)
        ks = keys[ok_ord]
        Ps = Pn[ok_ord]
        _, idx, cnt = np.unique(ks, return_index=True, return_counts=True)
        Pv = np.add.reduceat(Ps, idx, axis=0) / cnt[:, None]
    else:
        Pv = np.column_stack([x[m_near], y[m_near], z[m_near]])

    if len(Pv) >= KNN + 2:
        tree = cKDTree(Pv)
        _, nn = tree.query(Pv, k=KNN, workers=1)
        nbrs = Pv[nn]
        dP = nbrs - nbrs.mean(axis=1, keepdims=True)
        cov = np.einsum("nki,nkj->nij", dP, dP)
        evals, evecs = np.linalg.eigh(cov)
        evals = np.maximum(evals, 0.0)
        sph = evals[:, 0] / (evals[:, 2] + 1e-9)
        nz = np.abs(evecs[:, 2, 0])
        is_wood = (sph < 0.28) & (nz < 0.45)
    else:
        is_wood = np.ones(len(Pv), dtype=bool)

    ov = np.argsort(Pv[:, 2])
    Pv = Pv[ov]
    is_wood = is_wood[ov]
    zv = Pv[:, 2]

    dxdz = np.clip(np.gradient(cx_s, zg), -0.22, 0.22)
    dydz = np.clip(np.gradient(cy_s, zg), -0.22, 0.22)

    def slice_perp_xy(P_sl, zi):
        tx = float(np.interp(zi, zg, dxdz))
        ty = float(np.interp(zi, zg, dydz))
        cx_i = float(np.interp(zi, zg, cx_s))
        cy_i = float(np.interp(zi, zg, cy_s))
        t_v = np.array([tx, ty, 1.0], dtype=np.float64)
        t_v /= np.linalg.norm(t_v)
        e1 = np.array([1.0, 0.0, -t_v[0] / t_v[2]], dtype=np.float64)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(t_v, e1)
        dp = P_sl - np.array([cx_i, cy_i, zi], dtype=np.float64)
        return dp @ e1, dp @ e2

    c50_w3d = np.full(ng, np.nan)
    q35_w3d = np.full(ng, np.nan)
    q20_w3d = np.full(ng, np.nan)
    d_cal_min = np.full(ng, np.nan)
    d_cal_p15 = np.full(ng, np.nan)
    d_cal_med = np.full(ng, np.nan)
    ecc_w3d = np.ones(ng, dtype=np.float64)
    d_min_pca = np.full(ng, np.nan)
    wood_frac = np.zeros(ng, dtype=np.float64)
    fol_clutter = np.zeros(ng, dtype=np.float64)
    az_cov_w = np.zeros(ng, dtype=np.float64)
    res_w3d = np.full(ng, 0.03, dtype=np.float64)

    lo_v = np.searchsorted(zv, gz - 0.25)
    hi_v = np.searchsorted(zv, gz + 0.25)
    rec_lim = 0.025 if is_se else 0.035

    for i, zi in enumerate(gz):
        a, b = lo_v[i], hi_v[i]
        prior_r = max(0.5 * float(c4_c50[i]), 0.008)
        if b - a < 10:
            continue

        ux, uy = slice_perp_xy(Pv[a:b], zi)
        wk = is_wood[a:b]
        rp0 = np.hypot(ux, uy)

        m_fol = (rp0 >= max(0.5 * prior_r, 0.01)) & (rp0 <= prior_r + 0.30)
        if m_fol.any():
            fol_clutter[i] = float((~wk[m_fol]).sum()) / float(m_fol.sum())

        use_w = wk if wk.sum() >= 10 else np.ones(len(ux), dtype=bool)
        r_lo = max(0.008, 0.55 * prior_r - 0.015)
        r_hi = max(0.065, 1.45 * prior_r + 0.035)
        corr0 = use_w & (rp0 >= r_lo) & (rp0 <= r_hi)

        cx_l, cy_l = 0.0, 0.0
        if corr0.sum() >= 10:
            pre = ST2._sector_stats_and_fit(ux[corr0], uy[corr0], init_r=prior_r, q_pct=42.0)
            if pre is not None and pre[4] >= 0.30 and pre[3] < 0.032:
                cx_l = float(np.clip(pre[0], -rec_lim, rec_lim))
                cy_l = float(np.clip(pre[1], -rec_lim, rec_lim))

        rp = np.hypot(ux - cx_l, uy - cy_l)
        all_corr = (rp >= r_lo) & (rp <= r_hi)
        if all_corr.any():
            wood_frac[i] = float((wk & all_corr).sum()) / float(all_corr.sum())

        cw = use_w & all_corr
        if cw.sum() < 8:
            continue

        uxw = ux[cw] - cx_l
        uyw = uy[cw] - cy_l
        rpw = rp[cw]

        # 16-sector angular quantiles on woody bark
        ang = ((np.arctan2(uyw, uxw) + np.pi) / (2.0 * np.pi) * 16).astype(np.int32) % 16
        s20, s35 = [], []
        occ_sec = 0
        for s_idx in range(16):
            ms = ang == s_idx
            if ms.sum() >= 2:
                occ_sec += 1
                p20_v, p35_v = np.percentile(rpw[ms], [20, 35])
                s20.append(2.0 * p20_v)
                s35.append(2.0 * p35_v)
            elif ms.sum() == 1:
                s20.append(2.0 * float(rpw[ms][0]))
                s35.append(2.0 * float(rpw[ms][0]))
        az_cov_w[i] = float(occ_sec) / 16.0
        if s20:
            q20_w3d[i] = float(np.clip(np.median(s20), 0.005, 0.70))
            q35_w3d[i] = float(np.clip(np.median(s35), 0.005, 0.70))

        # Huber-IRLS circle fit on woody bark
        q_main = 42.0 if is_se else 48.0
        iqr_c = 0.025 if is_se else 0.030
        fit = ST2._sector_stats_and_fit(ux[cw], uy[cw], init_r=prior_r, q_pct=q_main, iqr_cut=iqr_c)
        if fit is not None and fit[4] >= 0.30 and fit[3] < 0.035:
            d_c = 2.0 * fit[2]
            if (0.95 * prior_r) <= d_c <= (2.80 * prior_r + 0.04):
                c50_w3d[i] = float(np.clip(d_c, 0.005, 0.70))
                res_w3d[i] = float(fit[3])

        # Tighter trimmed corridor for sway-invariant 18-angle caliper & PCA minor width
        r_hi_t = max(0.060, 1.35 * prior_r + 0.025)
        ct = cw & (rp <= r_hi_t)
        if ct.sum() >= 10:
            xt = ux[ct] - cx_l
            yt = uy[ct] - cy_l
            proj = xt[:, None] * COS_T + yt[:, None] * SIN_T  # (M, 18)
            spans = (np.percentile(proj, 90, axis=0) - np.percentile(proj, 10, axis=0)) / CALIPER_NORM
            d_cal_min[i] = float(np.clip(spans.min(), 0.005, 0.70))
            d_cal_p15[i] = float(np.clip(np.percentile(spans, 15), 0.005, 0.70))
            d_cal_med[i] = float(np.clip(np.median(spans), 0.005, 0.70))
            ecc_w3d[i] = float(np.clip(spans.max() / max(spans.min(), 1e-4), 1.0, 4.0))

            ev = np.linalg.eigvalsh(np.cov(xt, yt))
            d_min_pca[i] = float(np.clip(2.0 * np.sqrt(2.0 * max(float(ev[0]), 1e-8)), 0.005, 0.70))

    c50_w3d = ST2._taper_fill(gz, c50_w3d, c4_c50)
    q35_w3d = ST2._taper_fill(gz, q35_w3d, c50_w3d)
    q20_w3d = ST2._taper_fill(gz, q20_w3d, q35_w3d)
    d_cal_min = ST2._taper_fill(gz, d_cal_min, c50_w3d)
    d_cal_p15 = ST2._taper_fill(gz, d_cal_p15, c50_w3d)
    d_cal_med = ST2._taper_fill(gz, d_cal_med, c50_w3d)
    d_min_pca = ST2._taper_fill(gz, d_min_pca, c50_w3d)

    # Monotone upper envelopes starting above 0.15 * H
    env_w3d = c50_w3d.copy()
    env_cal_min = d_cal_p15.copy()
    idx15 = int(np.searchsorted(gz, 0.15 * H))
    if idx15 < ng:
        for arr in (env_w3d, env_cal_min):
            sm = np.convolve(np.pad(arr, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
            arr[idx15:] = np.minimum.accumulate(sm[idx15:])

    v5_f = np.column_stack([
        c50_w3d, q35_w3d, q20_w3d,
        d_cal_min, d_cal_p15, d_cal_med, ecc_w3d, d_min_pca,
        wood_frac, fol_clutter, az_cov_w, res_w3d,
        env_w3d, env_cal_min,
    ]).astype(np.float32)

    assert np.all(np.isfinite(v5_f)), f"Non-finite v5_f in {tid}"
    return dict(gz=gz.astype(np.float32), v5_f=v5_f)


def _worker(args):
    split, tid, t_meta, c4_sub = args
    return tid, extract_tree_v5(split, tid, t_meta, c4_sub)


def extract_split(split: str):
    t0 = time.time()
    trees = SD.load(split)
    c4_npz = dict(np.load(ROOT / "preds" / f"stem_cyl_v4_{split}.npz"))
    tids = sorted(t for t in trees if SD.source_of(t) in ("FI", "SE"))

    tasks = []
    for tid in tids:
        c4_sub = {
            f"{tid}_zg": c4_npz[f"{tid}_zg"],
            f"{tid}_cx": c4_npz[f"{tid}_cx"],
            f"{tid}_cy": c4_npz[f"{tid}_cy"],
            f"{tid}_gz": c4_npz[f"{tid}_gz"],
            f"{tid}_feats": c4_npz[f"{tid}_feats"],
        }
        tasks.append((split, tid, trees[tid], c4_sub))

    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    out_d = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for tid, r in ex.map(_worker, tasks, chunksize=2):
            for k, v in r.items():
                out_d[f"{tid}_{k}"] = v

    out_p = ROOT / "preds" / f"stem_cyl_v5_{split}.npz"
    np.savez_compressed(out_p, **out_d)
    print(f"Saved {out_p} ({len(tids)} trees, {out_p.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)


def diag_train():
    trees = SD.load("train")
    refs, _ = ES.read_refs(ES.V2)
    c2 = dict(np.load(ROOT / "preds" / "stem_cyl_v2_train.npz"))
    c4 = dict(np.load(ROOT / "preds" / "stem_cyl_v4_train.npz"))
    c5 = dict(np.load(ROOT / "preds" / "stem_cyl_v5_train.npz"))

    for src in ("FI", "SE"):
        print(f"\n=== stem_cyl_v5 vs v2/v4 Diagnostics ({src}) ===", flush=True)
        tids = sorted(t for t in refs if SD.source_of(t) == src and t in trees)
        z_bins = [(0, 5), (5, 10), (10, 15), (15, 20), (20, 26), (0, 35)]
        for lo, hi in z_bins:
            label = f"Z[{lo:2d},{hi:2d})" if hi < 35 else "ALL      "
            e_dict = {nm: [] for nm in ("c2_env", "c4_c50", "c4_env", "c50_w3d", "env_w3d", "cal_min", "cal_p15", "env_cal")}
            for t in tids:
                zr, dr = refs[t]
                m = (zr >= lo) & (zr < hi)
                if not m.any():
                    continue
                zm, dm = zr[m], dr[m]
                gz4 = c4[f"{t}_gz"]; f4 = c4[f"{t}_feats"]
                gz5 = c5[f"{t}_gz"]; f5 = c5[f"{t}_v5_f"]
                e_dict["c2_env"].append(np.interp(zm, c2[f"{t}_gz"], c2[f"{t}_feats"][:, 9]) - dm)
                e_dict["c4_c50"].append(np.interp(zm, gz4, f4[:, 0]) - dm)
                e_dict["c4_env"].append(np.interp(zm, gz4, f4[:, 9]) - dm)
                e_dict["c50_w3d"].append(np.interp(zm, gz5, f5[:, 0]) - dm)
                e_dict["env_w3d"].append(np.interp(zm, gz5, f5[:, 12]) - dm)
                e_dict["cal_min"].append(np.interp(zm, gz5, f5[:, 3]) - dm)
                e_dict["cal_p15"].append(np.interp(zm, gz5, f5[:, 4]) - dm)
                e_dict["env_cal"].append(np.interp(zm, gz5, f5[:, 13]) - dm)
            if not e_dict["c4_env"]:
                continue
            fmt_p = []
            for nm, el in e_dict.items():
                ea = np.concatenate(el)
                fmt_p.append(f"{nm}={np.sqrt(np.mean(ea**2)):.4f}({np.mean(ea):+.4f})")
            print(f"  {label}: " + " | ".join(fmt_p), flush=True)

        # z/H >= 0.55 check
        e_up = {nm: [] for nm in ("c2_env", "c4_env", "c50_w3d", "env_w3d", "cal_min", "cal_p15", "env_cal")}
        for t in tids:
            zr, dr = refs[t]; H = float(trees[t]["H"]); m = (zr / H) >= 0.55
            if not m.any(): continue
            zm, dm = zr[m], dr[m]
            gz4 = c4[f"{t}_gz"]; f4 = c4[f"{t}_feats"]
            gz5 = c5[f"{t}_gz"]; f5 = c5[f"{t}_v5_f"]
            e_up["c2_env"].append(np.interp(zm, c2[f"{t}_gz"], c2[f"{t}_feats"][:, 9]) - dm)
            e_up["c4_env"].append(np.interp(zm, gz4, f4[:, 9]) - dm)
            e_up["c50_w3d"].append(np.interp(zm, gz5, f5[:, 0]) - dm)
            e_up["env_w3d"].append(np.interp(zm, gz5, f5[:, 12]) - dm)
            e_up["cal_min"].append(np.interp(zm, gz5, f5[:, 3]) - dm)
            e_up["cal_p15"].append(np.interp(zm, gz5, f5[:, 4]) - dm)
            e_up["env_cal"].append(np.interp(zm, gz5, f5[:, 13]) - dm)
        print("  z/H>=0.55: " + " | ".join(
            f"{nm}={np.sqrt(np.mean(np.concatenate(el)**2)):.4f}({np.mean(np.concatenate(el)):+.4f})"
            for nm, el in e_up.items()
        ), flush=True)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("train", "all"):
        extract_split("train")
        diag_train()
    if mode in ("test", "all"):
        extract_split("test")


if __name__ == "__main__":
    main()
