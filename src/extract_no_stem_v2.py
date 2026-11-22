"""Extract strictly density-invariant NO (Norway spruce UAV-LS) Pipe-Model crown & Kozak
stem-profile features for Phase 1.2 (preds/no_stem_v2_{train,test}.npz).

Usage: python src/extract_no_stem_v2.py [train|test|all]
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


def extract_no_tree(mode: str, tid: str, t_meta):
    H = float(t_meta["H"])
    cno = np.load(ROOT / "cache_no" / mode / f"{tid}.npz")
    sz4 = cno["sz4"].astype(np.float64)
    sx4 = cno["sx4"].astype(np.float64)
    sy4 = cno["sy4"].astype(np.float64)

    las = laspy.read(str(DATA / mode / "laz" / f"{tid}.laz"))
    x = np.asarray(las.x, np.float64)
    y = np.asarray(las.y, np.float64)
    z = np.asarray(las.z, np.float64)
    cls = np.asarray(las.classification, np.uint8)

    cx = np.interp(z, sz4, sx4)
    cy = np.interp(z, sz4, sy4)
    dx = x - cx
    dy = y - cy
    rad = np.hypot(dx, dy)

    gz = np.arange(0.3, H + 0.55, 0.25)
    ng = len(gz)

    # Height-resolved class 5 (live foliage) & class 5+6 crown geometry (density-invariant percentiles!)
    m5 = (cls == 5) & (rad < 4.5)
    z5, r5 = z[m5], rad[m5]
    o5 = np.argsort(z5)
    z5, r5 = z5[o5], r5[o5]
    lo5 = np.searchsorted(z5, gz - 0.65)
    hi5 = np.searchsorted(z5, gz + 0.65)

    m56 = ((cls == 5) | (cls == 6)) & (rad < 4.5)
    z56, r56 = z[m56], rad[m56]
    o56 = np.argsort(z56)
    z56, r56 = z56[o56], r56[o56]
    lo56 = np.searchsorted(z56, gz - 0.65)
    hi56 = np.searchsorted(z56, gz + 0.65)

    # All points per slab for normalized class fractions
    oz = np.argsort(z)
    zs, cs = z[oz], cls[oz]
    lo_a = np.searchsorted(zs, gz - 0.65)
    hi_a = np.searchsorted(zs, gz + 0.65)

    cr50 = np.zeros(ng, dtype=np.float64)
    cr75 = np.zeros(ng, dtype=np.float64)
    cr90 = np.zeros(ng, dtype=np.float64)
    cr75_56 = np.zeros(ng, dtype=np.float64)
    c4_frac_z = np.zeros(ng, dtype=np.float64)
    c5_frac_z = np.zeros(ng, dtype=np.float64)
    n5_z = np.zeros(ng, dtype=np.float64)

    for i in range(ng):
        a5, b5 = lo5[i], hi5[i]
        if b5 - a5 >= 5:
            cr50[i], cr75[i], cr90[i] = np.percentile(r5[a5:b5], [50, 75, 90])
            n5_z[i] = float(b5 - a5)
        a56, b56 = lo56[i], hi56[i]
        if b56 - a56 >= 5:
            cr75_56[i] = float(np.percentile(r56[a56:b56], 75))
        aa, ba = lo_a[i], hi_a[i]
        if ba - aa >= 5:
            cl_sl = cs[aa:ba]
            c4_frac_z[i] = float((cl_sl == 4).mean())
            c5_frac_z[i] = float((cl_sl == 5).mean())

    # Smooth profiles slightly to eliminate sparse-slice jitter (helps sparse plot11_tree21!)
    cr50 = gaussian_filter1d(cr50, sigma=1.2, mode="nearest")
    cr75 = gaussian_filter1d(cr75, sigma=1.2, mode="nearest")
    cr90 = gaussian_filter1d(cr90, sigma=1.2, mode="nearest")
    cr75_56 = gaussian_filter1d(cr75_56, sigma=1.2, mode="nearest")
    c4_frac_z = gaussian_filter1d(c4_frac_z, sigma=1.5, mode="nearest")
    c5_frac_z = gaussian_filter1d(c5_frac_z, sigma=1.5, mode="nearest")

    # Density-invariant geometric crown volume & foliage fraction above z
    dz_g = 0.25
    vol_s = np.pi * (cr75 ** 2) * dz_g
    cum_vol = np.cumsum(vol_s[::-1])[::-1]
    sqrt_cum_vol = np.sqrt(np.maximum(cum_vol, 0.0))

    tot_5 = max(float(n5_z.sum()), 1.0)
    fol_above = np.cumsum(n5_z[::-1])[::-1] / tot_5
    sqrt_fol_above = np.sqrt(np.maximum(fol_above, 0.0))

    # Tree-global density-invariant crown metrics
    c4_frac = float((cls == 4).mean())
    c5_frac = float((cls == 5).mean())
    c6_frac = float((cls == 6).mean())

    m5_mid = (cls == 5) & (z >= 0.25 * H) & (z <= 0.92 * H) & (rad < 4.0)
    if m5_mid.sum() >= 20:
        g_cr50, g_cr75, g_cr90 = np.percentile(rad[m5_mid], [50, 75, 90])
        z5_10 = float(np.percentile(z[cls == 5], 10))
        # Quadrant asymmetry in live crown
        ang = ((np.arctan2(dy[m5_mid], dx[m5_mid]) + np.pi) / (np.pi * 0.5)).astype(np.int32) % 4
        qr = [float(np.percentile(rad[m5_mid][ang == q], 75)) for q in range(4) if (ang == q).sum() >= 5]
        cr_asym = float(max(qr) / max(np.mean(qr), 0.1)) if len(qr) >= 2 else 1.1
    else:
        g_cr50, g_cr75, g_cr90, z5_10, cr_asym = 0.8, 1.2, 1.7, 0.35 * H, 1.15

    # Also geometric crown base from cr75 > 0.45 m
    m_cb = (gz >= 1.5) & (cr75 > 0.45)
    z_cb = float(gz[m_cb][0]) if m_cb.any() else z5_10
    z_cb = 0.5 * (z_cb + z5_10)
    crown_len_r = float(np.clip((H - z_cb) / max(H, 1.0), 0.15, 0.95))

    # Multi-height crown widths [0.25H, 0.40H, 0.55H, 0.70H, 0.85H]
    cr75_hs = [float(np.interp(f * H, gz, cr75)) for f in (0.25, 0.40, 0.55, 0.70, 0.85)]
    cr90_hs = [float(np.interp(f * H, gz, cr90)) for f in (0.25, 0.40, 0.55, 0.70, 0.85)]
    cr75_max = float(np.max(cr75))
    cr90_max = float(np.max(cr90))
    vol_tot = float(cum_vol[0])

    glob = np.array([
        H, float(g_cr50), float(g_cr75), float(g_cr90),
        cr75_max, cr90_max, float(np.sqrt(max(vol_tot, 0.0))), vol_tot,
        crown_len_r, z_cb / max(H, 1.0),
        c4_frac, c5_frac, c6_frac, cr_asym,
        float(g_cr75) * np.sqrt(crown_len_r),
        float(g_cr90) * np.sqrt(max(H, 1.0)) / 5.0,
    ] + cr75_hs + cr90_hs, dtype=np.float32)

    prof = np.column_stack([
        cr50, cr75, cr90, cr75_56,
        sqrt_cum_vol, cum_vol,
        fol_above, sqrt_fol_above,
        c4_frac_z, c5_frac_z,
    ]).astype(np.float32)

    return dict(gz=gz.astype(np.float32), prof=prof, glob=glob)


def extract_split(mode: str):
    out_p = ROOT / "preds" / f"no_stem_v2_{mode}.npz"
    t0 = time.time()
    trees = SD.load(mode)
    tids = sorted(t for t in trees if SD.source_of(t) == "NO")
    res = {}
    globs = {}
    for tid in tids:
        r = extract_no_tree(mode, tid, trees[tid])
        globs[tid] = r["glob"]
        for k, v in r.items():
            res[f"{tid}_{k}"] = v
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, **res)
    print(f"Saved {out_p} ({len(tids)} trees, glob dim={len(next(iter(globs.values())))}) in {time.time()-t0:.1f}s", flush=True)
    return globs


def check_shift(g_tr, g_te):
    M_tr = np.vstack(list(g_tr.values()))
    mu = M_tr.mean(0)
    sd = np.maximum(M_tr.std(0), 1e-6)
    names = ["H", "cr50", "cr75", "cr90", "cr75max", "cr90max", "sqrtV", "V", "CL_r", "zcb_r", "c4f", "c5f", "c6f", "asym", "cr75CL", "cr90H"]
    print("=== NO test feature z-scores (checking plot11_tree21 & distribution shift) ===")
    for tid in sorted(g_te):
        z = (g_te[tid][:16] - mu[:16]) / sd[:16]
        hi = [(names[j], round(float(z[j]), 2)) for j in range(16) if abs(z[j]) > 1.8]
        print(f"  {tid:15s}: H={g_te[tid][0]:.1f} cr75={g_te[tid][2]:.2f} cr90={g_te[tid][3]:.2f} c4f={g_te[tid][10]:.3f} | |z|>1.8: {hi}")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    g_tr = extract_split("train") if mode in ("train", "all") else None
    g_te = extract_split("test") if mode in ("test", "all") else None
    if g_tr and g_te:
        check_shift(g_tr, g_te)


if __name__ == "__main__":
    main()
