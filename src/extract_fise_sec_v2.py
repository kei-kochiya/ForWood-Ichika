"""Extract re-centered IRLS/Kasa circle-fitted stem diameters + 16-sector quantiles for FI and SE trees
(preds/fise_sec_v2_{train,test}.npz).

Usage: python src/extract_fise_sec_v2.py [train|test|all]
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
import stem_v3 as S3


def fit_reg_circle_irls(ux, uy, w, az_cov):
    """Fit (cx_off, cy_off, R, circ_resid) using regularized Kasa linear system + 2-step Huber IRLS.
    Points are relative to cache2 centerline (cx0, cy0); ridge penalty shrinks center shift when az_cov is low.
    """
    n = len(ux)
    if n < 5:
        return 0.0, 0.0, np.nan, 0.05
    lam = 0.02 + 0.12 * max(0.0, 0.65 - az_cov)
    w_cur = np.asarray(w, dtype=np.float64).copy()
    rhs_b = ux * ux + uy * uy
    A = np.column_stack([2.0 * ux, 2.0 * uy, np.ones(n, dtype=np.float64)])
    reg = np.diag([lam, lam, 0.0])

    cx_off, cy_off, R = 0.0, 0.0, 0.0
    for _ in range(3):
        Aw = A * w_cur[:, None]
        H_mat = A.T @ Aw + reg
        g_vec = Aw.T @ rhs_b
        try:
            sol = np.linalg.solve(H_mat, g_vec)
        except np.linalg.LinAlgError:
            return 0.0, 0.0, np.nan, 0.05
        cx_off, cy_off, c_val = float(sol[0]), float(sol[1]), float(sol[2])
        shift = float(np.hypot(cx_off, cy_off))
        if shift > 0.08:
            scale = 0.08 / shift
            cx_off *= scale
            cy_off *= scale
        r2 = cx_off * cx_off + cy_off * cy_off + c_val
        R = float(np.sqrt(max(r2, 1e-6)))
        dist = np.hypot(ux - cx_off, uy - cy_off)
        res = np.abs(dist - R)
        delta = 0.015
        huber = np.where(res <= delta, 1.0, delta / np.maximum(res, 1e-6))
        w_cur = np.asarray(w, dtype=np.float64) * huber

    res_final = np.abs(np.hypot(ux - cx_off, uy - cy_off) - R)
    return cx_off, cy_off, R, float(np.median(res_final))


def extract_split(mode: str):
    out_p = ROOT / "preds" / f"fise_sec_v2_{mode}.npz"
    t0 = time.time()
    trees = SD.load(mode)
    c2_d = S3.load_c2(mode)
    tids = sorted(t for t in trees if SD.source_of(t) in ("FI", "SE"))
    laz_dir = DATA / mode / "laz"

    res = {}
    for tid in tids:
        t = trees[tid]
        H = float(t["H"])
        d2 = c2_d[tid]
        las = laspy.read(str(laz_dir / f"{tid}.laz"))
        x = np.asarray(las.x, np.float64)
        y = np.asarray(las.y, np.float64)
        z = np.asarray(las.z, np.float64)

        cx0 = np.interp(z, d2["sz"], d2["sx"])
        cy0 = np.interp(z, d2["sz"], d2["sy"])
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
            d_fb = 2.0 * float(np.interp(gz[i], t["sz"], t["sr"]))
            if b - a < 16:
                feats[i] = [d_fb, d_fb, d_fb, 0.0, d_fb, 0.05, 0.0, 0.0, d_fb]
                continue

            dx_m, dy_m = dxs[a:b], dys[a:b]
            r_m, b_m = rs[a:b], bs[a:b]
            x_m, y_m = xs[a:b], ys[a:b]
            cx_ref = float(np.mean(cx0s[a:b]))
            cy_ref = float(np.mean(cy0s[a:b]))

            ux_all, uy_all, w_all, clean_idx = [], [], [], []
            for s in range(16):
                ms = b_m == s
                if ms.sum() >= 3:
                    rs_sec = r_m[ms]
                    p10, p15, p30, p75 = np.percentile(rs_sec, [10, 15, 30, 75])
                    iq = p75 - p15
                    in_band = (rs_sec >= p10 - 1e-6) & (rs_sec <= p30 + 1e-6)
                    if in_band.any():
                        px = float(np.median(dx_m[ms][in_band]))
                        py = float(np.median(dy_m[ms][in_band]))
                    else:
                        idx_med = int(np.argmin(np.abs(rs_sec - np.percentile(rs_sec, 20))))
                        px, py = float(dx_m[ms][idx_med]), float(dy_m[ms][idx_med])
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
                    d_circ = float(np.clip(2.0 * R_fit, 0.01, 0.70))
                    c_shift = float(np.hypot(cx_off, cy_off))
                else:
                    cx_off, cy_off, d_circ, c_resid, c_shift = 0.0, 0.0, d_fb, 0.05, 0.0
            else:
                cx_off, cy_off, d_circ, c_resid, c_shift = 0.0, 0.0, d_fb, 0.05, 0.0

            cx_new = cx_ref + cx_off
            cy_new = cy_ref + cy_off
            dx_rc = x_m - cx_new
            dy_rc = y_m - cy_new
            r_rc = np.hypot(dx_rc, dy_rc)
            b_rc = ((np.arctan2(dy_rc, dx_rc) + np.pi) / (2.0 * np.pi) * 16).astype(np.int32) % 16

            s10, s25, cln = [], [], []
            for s in range(16):
                ms = b_rc == s
                if ms.sum() >= 3:
                    p10, p25, p75 = np.percentile(r_rc[ms], [10, 25, 75])
                    s10.append(2.0 * p10)
                    s25.append(2.0 * p25)
                    if (p75 - p10) < 0.05:
                        cln.append(2.0 * p25)

            q10_rc = float(np.median(s10)) if s10 else d_fb
            q25_rc = float(np.median(s25)) if s25 else d_fb
            cmed_rc = float(np.median(cln)) if len(cln) >= 3 else q25_rc
            cfrac_rc = float(len(cln)) / 16.0

            cut_ring = max(0.5 * d_circ + 0.08, 0.16)
            m_ring = r_rc < cut_ring
            inner_d = 2.0 * float(np.percentile(r_rc[m_ring], 15)) if m_ring.sum() >= 10 else q10_rc

            feats[i] = [q10_rc, q25_rc, cmed_rc, cfrac_rc, d_circ, c_resid, c_shift, az_cov, inner_d]

        res[f"{tid}_z"] = gz.astype(np.float32)
        res[f"{tid}_f"] = feats

    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, **res)
    print(f"Saved {out_p} ({len(tids)} trees) in {time.time() - t0:.1f}s", flush=True)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("train", "all"):
        extract_split("train")
    if mode in ("test", "all"):
        extract_split("test")


if __name__ == "__main__":
    main()
