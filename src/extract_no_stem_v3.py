"""Extract density-invariant 3D occupied voxel Pipe-Model, 2D Crown Projection Area (CPA),
multi-return / class-4 lower-stem diameters, and crown intensity geometry for NO (Norway spruce UAV-LS)
(preds/no_stem_v3_{train,test}.npz).

Usage: python src/extract_no_stem_v3.py [train|test|all]
"""
import sys
import time
from pathlib import Path

import laspy
import numpy as np
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
import stem_diam as SD


def _vox_cpa_profiles(dx, dy, z, gz, res: float, min_z: float):
    """Strictly point-density-invariant occupied 2D CPA & 3D voxel volume profiles above each height gz."""
    m = z >= min_z
    if not m.any():
        ng = len(gz)
        return np.zeros(ng, np.float64), np.zeros(ng, np.float64), 0.0, 0.0
    vx = np.floor(dx[m] / res).astype(np.int64) + 512
    vy = np.floor(dy[m] / res).astype(np.int64) + 512
    vz = np.floor(z[m] / res).astype(np.int64) + 16
    vx = np.clip(vx, 0, 1023)
    vy = np.clip(vy, 0, 1023)
    vz = np.clip(vz, 0, 4095)

    keys3d = (vz << 20) | (vx << 10) | vy
    uv = np.unique(keys3d)
    uz = ((uv >> 20) - 16 + 0.5) * res
    uxy = uv & ((1 << 20) - 1)

    ord_xy = np.argsort(uxy)
    s_xy = uxy[ord_xy]
    s_z = uz[ord_xy]
    _, first_i = np.unique(s_xy, return_index=True)
    max_z_xy = np.maximum.reduceat(s_z, first_i)

    # Sorted uz & max_z_xy for O(N log N) searchsorted cumulative counts above gz
    uz_s = np.sort(uz)
    mz_s = np.sort(max_z_xy)
    vox_ab = (len(uz_s) - np.searchsorted(uz_s, gz, side="left")) * (res ** 3)
    cpa_ab = (len(mz_s) - np.searchsorted(mz_s, gz, side="left")) * (res ** 2)
    return vox_ab, cpa_ab, float(cpa_ab[0]), float(vox_ab[0])


def extract_no_v3_tree(mode: str, tid: str, t_meta):
    H = float(t_meta["H"])
    cno = np.load(ROOT / "cache_no" / mode / f"{tid}.npz")
    sz4 = cno["sz4"].astype(np.float64)
    sx4 = cno["sx4"].astype(np.float64)
    sy4 = cno["sy4"].astype(np.float64)
    sr4 = cno["sr4"].astype(np.float64)

    las = laspy.read(str(DATA / mode / "laz" / f"{tid}.laz"))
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

    # 1. Density-invariant 2D CPA & 3D occupied voxel volume above gz (25cm & 40cm grids)
    m5 = (cls == 5) & (rad < 4.5)
    m56 = ((cls == 5) | (cls == 6)) & (rad < 4.5)

    vox25_5, cpa25_5, cpa25_all, vox25_all = _vox_cpa_profiles(dx[m5], dy[m5], z[m5], gz, 0.25, 0.25 * H)
    vox40_5, cpa40_5, cpa40_all, vox40_all = _vox_cpa_profiles(dx[m5], dy[m5], z[m5], gz, 0.40, 0.25 * H)
    vox40_56, cpa40_56, cpa40_56_all, vox40_56_all = _vox_cpa_profiles(dx[m56], dy[m56], z[m56], gz, 0.40, 0.20 * H)

    # Full-tree CPA (above 1.5m)
    _, cpa25_lo, cpa25_full, _ = _vox_cpa_profiles(dx[m5], dy[m5], z[m5], gz, 0.25, 1.5)

    # 2. Height-resolved azimuthal crown radius p85 & live crown envelope
    z5, r5 = z[m5], rad[m5]
    dx5, dy5 = dx[m5], dy[m5]
    m5_hi = (z5 >= 0.50 * H) & (z5 <= 0.90 * H)
    r_hi50 = float(np.percentile(r5[m5_hi], 75)) if m5_hi.sum() >= 10 else 0.8
    if m5.sum() >= 24:
        ang5 = ((np.arctan2(dy5, dx5) + np.pi) / (2.0 * np.pi) * 24).astype(np.int32) % 24
        sec_r = [float(np.percentile(r5[ang5 == s], 85)) for s in range(24) if (ang5 == s).sum() >= 3]
        c_r85_sec = float(np.mean(sec_r)) if sec_r else 1.2
    else:
        c_r85_sec = 1.2

    # 3. Re-centered class-4 + penetrating last-return lower-trunk diameter proxies (normalized to z=1.3)
    d4_meds, d4_q35s, d_lr_meds = [], [], []
    for z0 in np.arange(0.8, min(10.0, 0.45 * H), 0.5):
        ms = (cls == 4) & (np.abs(z - z0) < 0.40) & (rad < 0.35)
        if ms.sum() >= 6:
            mx, my = float(np.median(x[ms])), float(np.median(y[ms]))
            for cut in (0.28, 0.22):
                near = np.hypot(x[ms] - mx, y[ms] - my) < cut
                if near.sum() >= 5:
                    mx, my = float(np.median(x[ms][near])), float(np.median(y[ms][near]))
            rr = np.hypot(x[ms] - mx, y[ms] - my)
            tfac = ((H - 1.3) / max(H - z0, 1.0)) ** 0.72
            d4_meds.append(2.0 * float(np.median(rr)) * tfac)
            d4_q35s.append(2.0 * float(np.percentile(rr, 35)) * tfac)
        mlr = (rn == nr) & (np.abs(z - z0) < 0.40) & (rad < 0.30)
        if mlr.sum() >= 8:
            mx, my = float(np.median(x[mlr])), float(np.median(y[mlr]))
            rr = np.hypot(x[mlr] - mx, y[mlr] - my)
            tfac = ((H - 1.3) / max(H - z0, 1.0)) ** 0.72
            d_lr_meds.append(2.0 * float(np.percentile(rr, 30)) * tfac)

    fb_d13 = 2.0 * float(np.interp(1.3, sz4, sr4))
    d4_med = float(np.clip(np.median(d4_meds), 0.08, 0.65)) if d4_meds else fb_d13
    d4_q35 = float(np.clip(np.median(d4_q35s), 0.08, 0.65)) if d4_q35s else fb_d13
    d_lr = float(np.clip(np.median(d_lr_meds), 0.08, 0.65)) if d_lr_meds else d4_med

    # 4. Foliage radial tail fractions & crown quantiles
    f15 = float((r5 > 1.5).mean()) if len(r5) else 0.2
    f18 = float((r5 > 1.8).mean()) if len(r5) else 0.1
    z5_10 = float(np.percentile(z5, 10)) / H if len(z5) else 0.30
    z5_50 = float(np.percentile(z5, 50)) / H if len(z5) else 0.65
    z6 = z[cls == 6]
    z6_50 = float(np.percentile(z6, 50)) / H if len(z6) >= 10 else 0.35
    clen = float(np.clip(1.0 - z5_10, 0.15, 0.90))

    # Height-dependent intensity norm profile (foliage vs inner wood)
    m_in = rad < 0.50
    i_med = float(np.median(inten)) if len(inten) else 27000.0
    i_iqr = float(np.percentile(inten, 90) - np.percentile(inten, 10)) + 1.0
    oz_i = np.argsort(z[m_in])
    zi_s = z[m_in][oz_i]
    ii_s = (inten[m_in][oz_i] - i_med) / i_iqr
    lo_i = np.searchsorted(zi_s, gz - 0.65)
    hi_i = np.searchsorted(zi_s, gz + 0.65)
    int_in = np.array([float(np.median(ii_s[a:b])) if b - a >= 5 else 0.0 for a, b in zip(lo_i, hi_i)], np.float64)
    int_in = gaussian_filter1d(int_in, 1.5, mode="nearest")

    prof = np.column_stack([
        np.sqrt(vox25_5),
        np.sqrt(cpa25_5),
        np.sqrt(vox40_5),
        np.sqrt(cpa40_5),
        np.sqrt(vox40_56),
        np.sqrt(cpa40_56),
        np.sqrt(cpa25_lo),
        int_in,
    ]).astype(np.float32)

    glob = np.array([
        H,
        float(np.sqrt(cpa25_all)),
        float(np.sqrt(cpa40_all)),
        float(np.sqrt(vox25_all)),
        float(np.sqrt(vox40_all)),
        float(np.sqrt(cpa40_56_all)),
        float(np.sqrt(vox40_56_all)),
        float(np.sqrt(cpa25_full)),
        r_hi50,
        c_r85_sec,
        d4_med,
        d4_q35,
        d_lr,
        f15,
        f18,
        z5_10,
        z5_50,
        z6_50,
        clen,
        float(np.sqrt(cpa25_all) * clen),
        float(np.sqrt(cpa25_all) * np.sqrt(H / 25.0)),
    ], dtype=np.float32)

    return dict(gz=gz.astype(np.float32), prof=prof, glob=glob)


def extract_split(mode: str):
    out_p = ROOT / "preds" / f"no_stem_v3_{mode}.npz"
    t0 = time.time()
    trees = SD.load(mode)
    tids = sorted(t for t in trees if SD.source_of(t) == "NO")
    res = {}
    globs = {}
    for tid in tids:
        r = extract_no_v3_tree(mode, tid, trees[tid])
        globs[tid] = r["glob"]
        for k, v in r.items():
            res[f"{tid}_{k}"] = v
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, **res)
    print(f"Saved {out_p} ({len(tids)} trees, glob={len(next(iter(globs.values())))}) in {time.time()-t0:.1f}s", flush=True)
    return globs


def check_shift(g_tr, g_te):
    M_tr = np.vstack(list(g_tr.values()))
    mu = M_tr.mean(0)
    sd = np.maximum(M_tr.std(0), 1e-6)
    names = [
        "H", "sqrtCPA25", "sqrtCPA40", "sqrtV25", "sqrtV40", "sqrtCPA56", "sqrtV56", "sqrtCPAfull",
        "rhi50", "cr85sec", "d4med", "d4q35", "dlr", "f15", "f18", "z5_10", "z5_50", "z6_50", "clen",
        "cpa_cl", "cpa_H",
    ]
    print("=== NO v3 test feature z-scores ===")
    for tid in sorted(g_te):
        z = (g_te[tid] - mu) / sd
        hi = [(names[j], round(float(z[j]), 2)) for j in range(len(names)) if abs(z[j]) > 1.8]
        print(f"  {tid:15s}: H={g_te[tid][0]:.1f} sqrtCPA25={g_te[tid][1]:.2f} d4q35={g_te[tid][11]:.3f} f15={g_te[tid][13]:.2f} | |z|>1.8: {hi}")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    g_tr = extract_split("train") if mode in ("train", "all") else None
    g_te = extract_split("test") if mode in ("test", "all") else None
    if g_tr and g_te:
        check_shift(g_tr, g_te)


if __name__ == "__main__":
    main()
