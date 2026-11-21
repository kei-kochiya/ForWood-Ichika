"""Extract clean LAS class 4 stem-axis diameters, adaptive class 4 taper priors, and class 5/6 Pipe-Model
crown features for NO trees (preds/no_stem_c4_{train,test}.npz).

Usage: python src/extract_no_stem.py [train|test|all]
"""
import sys
import time
from pathlib import Path

import laspy
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
import stem_diam as SD


def _fit_taper_ls(sz, diam, w, H, power):
    rem = np.clip((H - sz) / max(0.75 * H, 0.5), 0.02, 2.0)
    b = rem ** power
    denom = float(np.sum(w * b * b))
    if denom < 1e-8:
        return None
    return float(np.sum(w * b * diam) / denom)


def extract_split(mode: str):
    out_p = ROOT / "preds" / f"no_stem_c4_{mode}.npz"
    t0 = time.time()
    trees = SD.load(mode)
    no_tids = sorted(t for t in trees if SD.source_of(t) == "NO")
    laz_dir = DATA / mode / "laz"

    res = {}
    cov_list = []
    for tid in no_tids:
        t = trees[tid]
        H = float(t["H"])
        cno = np.load(ROOT / "cache_no" / mode / f"{tid}.npz")
        sz4 = cno["sz4"].astype(np.float64)
        sx4 = cno["sx4"].astype(np.float64)
        sy4 = cno["sy4"].astype(np.float64)
        sr4 = cno["sr4"].astype(np.float64)

        las = laspy.read(str(laz_dir / f"{tid}.laz"))
        x = np.asarray(las.x, np.float64)
        y = np.asarray(las.y, np.float64)
        z = np.asarray(las.z, np.float64)
        cls = np.asarray(las.classification, np.uint8)
        rn = np.asarray(las.return_number, np.uint8)

        cx4 = np.interp(z, sz4, sx4)
        cy4 = np.interp(z, sz4, sy4)
        rad4 = np.hypot(x - cx4, y - cy4)

        # Class 4 points around clean axis & penetrating inner points
        m4 = (cls == 4) & (rad4 < 0.30)
        z4, x4, y4, r4 = z[m4], x[m4], y[m4], rad4[m4]
        ord4 = np.argsort(z4)
        z4, x4, y4, r4 = z4[ord4], x4[ord4], y4[ord4], r4[ord4]

        mp = ((cls == 4) | (cls == 6) | (rn >= 2)) & (rad4 < 0.28)
        zp, rp = z[mp], rad4[mp]
        ordp = np.argsort(zp)
        zp, rp = zp[ordp], rp[ordp]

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
        lop = np.searchsorted(zp, gz - 0.70)
        hip = np.searchsorted(zp, gz + 0.70)

        for i in range(n_gz):
            a, b = lo4[i], hi4[i]
            if b - a >= 6:
                xm, ym = x4[a:b], y4[a:b]
                mx, my = float(np.median(xm)), float(np.median(ym))
                for cut in (0.25, 0.20):
                    near = np.hypot(xm - mx, ym - my) < cut
                    if near.sum() >= 5:
                        mx, my = float(np.median(xm[near])), float(np.median(ym[near]))
                rs = np.hypot(xm - mx, ym - my)
                keep = rs < 0.24
                if keep.sum() >= 6:
                    rs_k = rs[keep]
                    p15, p25, p35, p50 = np.percentile(rs_k, [15, 25, 35, 50])
                    q15[i], q25[i], q35[i], q50[i] = 2 * p15, 2 * p25, 2 * p35, 2 * p50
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

            aw, bw = lo4w[i], hi4w[i]
            if bw - aw >= 8:
                rw = r4[aw:bw]
                rw = rw[rw < 0.24]
                if len(rw) >= 8:
                    n_c4_w[i] = float(len(rw))
                    p20w, p35w = np.percentile(rw, [20, 35])
                    q20_w[i], q35_w[i] = 2 * p20w, 2 * p35w

            ap, bp = lop[i], hip[i]
            if bp - ap >= 8:
                n_pen[i] = float(bp - ap)
                q20_pen[i] = 2 * float(np.percentile(rp[ap:bp], 20))

        # Sr4 taper baseline across lower-mid tree
        m_sr = (sz4 >= 0.10 * H) & (sz4 <= 0.58 * H)
        d_sr4 = 2.0 * sr4
        d20_sr4 = 2.0 * float(np.interp(0.20 * H, sz4, sr4))
        w_sr = np.ones(m_sr.sum()) if m_sr.any() else None
        a60_fb = _fit_taper_ls(sz4[m_sr], d_sr4[m_sr], w_sr, H, 0.60) if m_sr.any() else None
        a72_fb = _fit_taper_ls(sz4[m_sr], d_sr4[m_sr], w_sr, H, 0.72) if m_sr.any() else None
        a90_fb = _fit_taper_ls(sz4[m_sr], d_sr4[m_sr], w_sr, H, 0.90) if m_sr.any() else None
        if a60_fb is None:
            a60_fb = d20_sr4 * ((0.75 / 0.80) ** 0.60)
        if a72_fb is None:
            a72_fb = d20_sr4 * ((0.75 / 0.80) ** 0.72)
        if a90_fb is None:
            a90_fb = d20_sr4 * ((0.75 / 0.80) ** 0.90)

        rel_gz = gz / max(H, 1.0)
        m_low = ok & (rel_gz >= 0.08) & (rel_gz <= 0.60)
        if m_low.sum() >= 3:
            w_l = np.sqrt(np.maximum(n_c4[m_low], 1.0)) * (0.4 + az_c4[m_low])
            y_l = 0.5 * (dsec[m_low] + q35[m_low])
            a60 = _fit_taper_ls(gz[m_low], y_l, w_l, H, 0.60) or a60_fb
            a72 = _fit_taper_ls(gz[m_low], y_l, w_l, H, 0.72) or a72_fb
            a90 = _fit_taper_ls(gz[m_low], y_l, w_l, H, 0.90) or a90_fb
        else:
            a60, a72, a90 = a60_fb, a72_fb, a90_fb

        rem = np.clip((H - gz) / max(0.75 * H, 0.5), 0.0, 2.0)
        tap60 = a60 * (rem ** 0.60)
        tap72 = a72 * (rem ** 0.72)
        tap90 = a90 * (rem ** 0.90)

        # Fill missing upper slices gently via anchored taper shape (instead of noisy linear clamping)
        def _fill(arr, fallback_curve):
            out = arr.copy()
            valid = np.isfinite(out)
            if not valid.any():
                return fallback_curve.copy()
            if valid.sum() == 1:
                ratio = out[valid][0] / max(fallback_curve[valid][0], 0.01)
                return np.clip(fallback_curve * ratio, 0.005, 0.70)
            ratios = out[valid] / np.maximum(fallback_curve[valid], 0.01)
            ratios = np.clip(ratios, 0.5, 1.8)
            r_interp = np.interp(gz, gz[valid], ratios)
            # decay ratio smoothly back toward 1.0 above highest observed slice
            z_top_obs = float(gz[valid].max())
            above = gz > z_top_obs
            if above.any():
                decay = np.exp(-np.maximum(gz[above] - z_top_obs, 0.0) / 3.0)
                r_interp[above] = 1.0 + (r_interp[above] - 1.0) * decay
            return np.where(valid, out, np.clip(fallback_curve * r_interp, 0.005, 0.70))

        q15_f = _fill(q15, tap72)
        q25_f = _fill(q25, tap72)
        q35_f = _fill(q35, tap72)
        q50_f = _fill(q50, tap72)
        dsec_f = _fill(dsec, tap72)
        q20w_f = _fill(q20_w, tap72)
        q35w_f = _fill(q35_w, tap72)
        q20p_f = _fill(q20_pen, tap72)

        sr4_i = 2.0 * np.interp(gz, sz4, sr4)

        # Height-resolved class 5 (live foliage) outer crown profiles + cumulative Pipe-Model integrals above z
        m5_all = (cls == 5) & (rad4 < 4.5)
        z5, r5 = z[m5_all], rad4[m5_all]
        ord5 = np.argsort(z5)
        z5, r5 = z5[ord5], r5[ord5]
        lo5 = np.searchsorted(z5, gz - 0.75)
        hi5 = np.searchsorted(z5, gz + 0.75)
        cr50_z = np.zeros(n_gz, dtype=np.float64)
        cr75_z = np.zeros(n_gz, dtype=np.float64)
        cr90_z = np.zeros(n_gz, dtype=np.float64)
        n_c5_z = np.zeros(n_gz, dtype=np.float64)
        for i, (a5, b5) in enumerate(zip(lo5, hi5)):
            if b5 - a5 >= 5:
                p50_5, p75_5, p90_5 = np.percentile(r5[a5:b5], [50, 75, 90])
                cr50_z[i], cr75_z[i], cr90_z[i] = p50_5, p75_5, p90_5
                n_c5_z[i] = float(b5 - a5)

        # Cumulative Pipe-Model crown volume & area ABOVE each height gz[i]
        dz_grid = 0.25
        cum_vol = np.cumsum((cr75_z ** 2)[::-1])[::-1] * dz_grid
        cum_area = np.cumsum(cr90_z[::-1])[::-1] * dz_grid
        tot_c5 = max(float(n_c5_z.sum()), 1.0)
        fol_above = np.cumsum(n_c5_z[::-1])[::-1] / tot_c5
        sqrt_cvol = np.sqrt(np.maximum(cum_vol, 0.0))
        sqrt_carea = np.sqrt(np.maximum(cum_area, 0.0))
        sqrt_fol = np.sqrt(np.maximum(fol_above, 0.0))

        feats = np.column_stack([
            q15_f, q25_f, q35_f, q50_f, dsec_f,
            q20w_f, q35w_f, q20p_f,
            tap60, tap72, tap90, sr4_i,
            ok.astype(np.float32),
            np.log1p(n_c4) / 5.0,
            np.log1p(n_c4_w) / 5.0,
            np.log1p(n_pen) / 5.0,
            az_c4,
            cr50_z, cr75_z, cr90_z,
            cum_vol, sqrt_cvol, cum_area, sqrt_carea, fol_above, sqrt_fol,
        ]).astype(np.float32)

        # Per-tree Pipe-Model crown & class 4/5/6 globals
        m5 = (cls == 5) & (z >= 0.30 * H) & (z <= 0.92 * H) & (rad4 < 3.5)
        if m5.sum() >= 20:
            cr50, cr75, cr90 = np.percentile(rad4[m5], [50, 75, 90])
            z5_10 = float(np.percentile(z[cls == 5], 10))
            crown_len = max(H - z5_10, 0.5) / H
        else:
            cr50, cr75, cr90, crown_len = 0.8, 1.2, 1.7, 0.65
        m4_all = (cls == 4)
        zmax_c4 = float(np.percentile(z[m4_all], 98)) / H if m4_all.any() else 0.5
        c4_frac = float(m4_all.mean())
        c6_frac = float((cls == 6).mean())
        dbh_c4 = 2.0 * float(np.interp(1.3, sz4, sr4))
        glob = np.array([
            a60, a72, a90, a72_fb, d20_sr4, dbh_c4,
            cr50, cr75, cr90, crown_len,
            (cr75 ** 2) * H * crown_len,
            np.sqrt((cr75 ** 2) * crown_len),
            zmax_c4, c4_frac, c6_frac, float(ok.mean()),
        ], dtype=np.float32)

        res[f"{tid}_z"] = gz.astype(np.float32)
        res[f"{tid}_f"] = feats
        res[f"{tid}_g"] = glob
        cov_list.append(float(ok[gz <= H].mean()))

    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, **res)
    print(f"Saved {out_p} ({len(no_tids)} trees, valid c4 slice cov min/med/max={min(cov_list):.2f}/{np.median(cov_list):.2f}/{max(cov_list):.2f}) in {time.time() - t0:.1f}s", flush=True)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("train", "all"):
        extract_split("train")
    if mode in ("test", "all"):
        extract_split("test")


if __name__ == "__main__":
    main()
