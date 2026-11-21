"""Dedicated NO (Norway spruce UAV-LS) 1-cm feature cache using LAS semantic classes 4/5/6 and cone-focused branches.

All 33 NO train trees and 7 NO test trees contain clean semantic classification labels:
  - class 4: stem & woody collars
  - class 5: live crown / foliage / live branches
  - class 6: dead / lower woody branches

Builds cache_no/{train,test}/<TreeID>.npz on the exact same 1-cm zb grid as cache2/.
usage: python src/prep_no.py [train|test|all]
"""
import re
import sys
import time
from pathlib import Path

import laspy
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter, uniform_filter1d

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/ST_WhorlDetection_StemEstimation"
NS = 36


def is_no(tid: str) -> bool:
    return bool(re.fullmatch(r"plot\d+_tree\d+", tid))


def fit_class4_axis(x, y, z, cls, d2):
    """Robust stem centerline (sx4, sy4) and radius sr4 anchored on LAS class 4 (stem) points."""
    H = float(d2["H"])
    m4 = cls == 4
    z4, x4, y4 = z[m4], x[m4], y[m4]
    zg = np.arange(0.25, H + 0.51, 0.25)
    sx4 = np.full(len(zg), np.nan)
    sy4 = np.full(len(zg), np.nan)
    sr4 = np.full(len(zg), np.nan)
    for i, zi in enumerate(zg):
        ms = np.abs(z4 - zi) < 0.45
        if ms.sum() >= 8:
            xm, ym = x4[ms], y4[ms]
            mx, my = float(np.median(xm)), float(np.median(ym))
            for rad_cut in (0.30, 0.20):
                near = np.hypot(xm - mx, ym - my) < rad_cut
                if near.sum() >= 5:
                    mx, my = float(np.median(xm[near])), float(np.median(ym[near]))
            d_near = np.hypot(xm - mx, ym - my)
            near = d_near < 0.22
            if near.sum() >= 5:
                sx4[i] = mx
                sy4[i] = my
                sr4[i] = float(np.percentile(d_near[near], 35))
    ok = np.isfinite(sx4)
    if ok.sum() >= 3:
        cx_g = np.interp(zg, zg[ok], sx4[ok])
        cy_g = np.interp(zg, zg[ok], sy4[ok])
        r_g = np.interp(zg, zg[ok], sr4[ok])
        cx_g = gaussian_filter1d(cx_g, sigma=1.5, mode="nearest")
        cy_g = gaussian_filter1d(cy_g, sigma=1.5, mode="nearest")
        r_g = gaussian_filter1d(r_g, sigma=2.0, mode="nearest")
        return zg.astype(np.float32), cx_g.astype(np.float32), cy_g.astype(np.float32), r_g.astype(np.float32)
    return d2["sz"], d2["sx"], d2["sy"], d2["sr"]


def build_tree(split: str, tid: str):
    d2 = dict(np.load(ROOT / "cache2" / split / f"{tid}.npz"))
    las = laspy.read(str(DATA / split / "laz" / f"{tid}.laz"))
    x = np.asarray(las.x, np.float64)
    y = np.asarray(las.y, np.float64)
    z = np.asarray(las.z, np.float64)
    cls = np.asarray(las.classification, np.int32)
    inten = np.asarray(las.intensity, np.float64)
    ret_n = np.asarray(las.return_number, np.float64)
    num_r = np.asarray(las.number_of_returns, np.float64)

    zb = d2["zb"].astype(np.float32)
    nb = len(zb)
    binw = round(float(zb[1] - zb[0]), 4)
    H = float(d2["H"])

    zg, sx4, sy4, sr4 = fit_class4_axis(x, y, z, cls, d2)
    cx = np.interp(z, zg, sx4)
    cy = np.interp(z, zg, sy4)
    rr = np.interp(z, zg, sr4)
    dx = x - cx
    dy = y - cy
    rad = np.hypot(dx, dy)
    rho = np.maximum(0.0, rad - rr)
    ang = ((np.arctan2(dy, dx) + np.pi) / (2.0 * np.pi) * NS).astype(np.int32) % NS

    feats = []

    def add_class_shells(cval, edges, slopes):
        mc = cls == cval
        zc, rc, rhc = z[mc], rad[mc], rho[mc]
        for sl in slopes:
            zproj = zc - sl * rhc
            hb = np.clip(np.floor(zproj / binw).astype(np.int32), 0, nb - 1)
            rb = np.digitize(rc, edges) - 1
            ok = (rb >= 0) & (rb < len(edges) - 1)
            C = np.zeros((nb, len(edges) - 1), dtype=np.float32)
            np.add.at(C, (hb[ok], rb[ok]), 1.0)
            # Local height-normalized density (removes 30x UAV-LS vertical density gradient!)
            loc = uniform_filter1d(C, size=41, axis=0, mode="nearest") + 0.25
            rel = C / loc
            # Tree-global log normalized count + local-relative excess + multi-scale contrast
            tot_m = C.mean(0, keepdims=True) + 1e-3
            c_log = np.log1p(C / tot_m)
            c_sm3 = gaussian_filter1d(rel, sigma=2.5, axis=0, mode="nearest")
            c_bg = gaussian_filter1d(rel, sigma=18.0, axis=0, mode="nearest")
            feats.append(c_log)
            feats.append(c_sm3)
            feats.append(c_sm3 - c_bg)

    # Separate class-specific radial shells with raw (0.0) and cone-focused (0.28) projection
    add_class_shells(4, np.array([0.0, 0.10, 0.20, 0.35, 0.65]), (0.0, 0.28))
    add_class_shells(6, np.array([0.0, 0.15, 0.35, 0.65, 1.15]), (0.0, 0.28))
    add_class_shells(5, np.array([0.0, 0.18, 0.38, 0.70, 1.25, 2.10]), (0.0, 0.28))

    # 6-band circular (height x 36 azimuth sectors) relief map R_no
    bands_spec = [
        (4, 0.00, 0.18, 0.00),  # stem bark / swell
        (4, 0.10, 0.55, 0.28),  # woody branch collars
        (6, 0.05, 0.45, 0.28),  # inner dead branches (cone-focused)
        (6, 0.40, 1.15, 0.28),  # outer dead branches (cone-focused)
        (5, 0.05, 0.45, 0.28),  # inner live branches (cone-focused)
        (5, 0.40, 1.15, 0.28),  # outer live branches (cone-focused)
    ]
    R_list = []
    for cval, r0, r1, sl in bands_spec:
        m = (cls == cval) & (rad >= r0) & (rad < r1)
        zproj = z[m] - sl * rho[m]
        hb = np.clip(np.floor(zproj / binw).astype(np.int32), 0, nb - 1)
        sec = ang[m]
        G = np.zeros((nb, NS), dtype=np.float32)
        np.add.at(G, (hb, sec), 1.0)
        dens = uniform_filter1d(G, size=31, axis=0, mode="nearest") + 0.5
        Gn = uniform_filter(G / dens, size=(3, 3), mode=("nearest", "wrap"))
        R_list.append(Gn)
        # Rotation-invariant azimuth summary channels per band
        gs = -np.sort(-Gn, axis=1)
        act = (Gn > 0.35).mean(1)
        lm = ((Gn >= np.roll(Gn, 1, 1)) & (Gn > np.roll(Gn, -1, 1)) & (Gn > 0.45)).sum(1) / 10.0
        feats.append(np.column_stack([gs[:, 0], gs[:, :3].mean(1), gs[:, :6].mean(1), Gn.mean(1), act, lm]))
    R = np.stack(R_list, axis=-1).astype(np.float16)  # nb x 36 x 6

    # Upper-crown radial quantiles (c5_r_q10..q90 captures inner hollow gaps & outer whorl tiers) + first/multi returns
    m5_all = cls == 5
    z5p = z[m5_all] - 0.28 * rho[m5_all]
    r5p = rad[m5_all]
    ord5 = np.argsort(z5p)
    z5s, r5s = z5p[ord5], r5p[ord5]
    gz_q = np.arange(0.0, float(zb[-1]) + 0.05, 0.04)
    lo5 = np.searchsorted(z5s, gz_q - 0.05)
    hi5 = np.searchsorted(z5s, gz_q + 0.05)
    rq = np.zeros((len(gz_q), 5), dtype=np.float32)
    for i, (a, b_) in enumerate(zip(lo5, hi5)):
        if b_ - a >= 4:
            rq[i] = np.percentile(r5s[a:b_], [10, 25, 50, 75, 90])
    rq_z = np.column_stack([np.interp(zb, gz_q, rq[:, j]) for j in range(5)]).astype(np.float32)
    rq_det = rq_z - gaussian_filter1d(rq_z, sigma=18.0, axis=0, mode="nearest")

    # Separate first-return & multi-return cone-focused counts (c5 and c6)
    ret_feats = []
    for mask_r in [
        (cls == 5) & (ret_n == 1) & (rad < 1.5),
        (cls == 6) & (ret_n == 1) & (rad < 1.2),
        (num_r > 1) & (rad < 1.2),
        (cls == 5) & (rad < 0.45),
        (cls == 4) & (rad < 0.35),
    ]:
        zp_r = z[mask_r] - 0.28 * rho[mask_r]
        hb_r = np.clip(np.floor(zp_r / binw).astype(np.int32), 0, nb - 1)
        cr = np.zeros(nb, dtype=np.float32)
        np.add.at(cr, hb_r, 1.0)
        lc = np.log1p(cr)
        lc_s = gaussian_filter1d(lc, 3.0, mode="nearest")
        lc_bg = gaussian_filter1d(lc, 18.0, mode="nearest")
        ret_feats.append(np.column_stack([lc_s, lc_s - lc_bg]))
    feats.append(np.hstack([rq_z, rq_det] + ret_feats).astype(np.float32))

    # LiDAR intensity & return-number profiles within r < 0.75 m (cone-focused at 0.28)
    m_in = rad < 0.75
    hb_in = np.clip(np.floor((z[m_in] - 0.28 * rho[m_in]) / binw).astype(np.int32), 0, nb - 1)
    cnt = np.zeros(nb, dtype=np.float32)
    s_int = np.zeros(nb, dtype=np.float32)
    s_r1 = np.zeros(nb, dtype=np.float32)
    s_rm = np.zeros(nb, dtype=np.float32)
    s_c4 = np.zeros(nb, dtype=np.float32)
    s_c6 = np.zeros(nb, dtype=np.float32)
    np.add.at(cnt, hb_in, 1.0)
    np.add.at(s_int, hb_in, inten[m_in].astype(np.float32))
    np.add.at(s_r1, hb_in, (ret_n[m_in] == 1).astype(np.float32))
    np.add.at(s_rm, hb_in, (num_r[m_in] > 1).astype(np.float32))
    np.add.at(s_c4, hb_in, (cls[m_in] == 4).astype(np.float32))
    np.add.at(s_c6, hb_in, (cls[m_in] == 6).astype(np.float32))
    c_safe = np.maximum(cnt, 1.0)
    m_int = s_int / c_safe
    ref_int = float(np.median(m_int[cnt > 0])) if (cnt > 0).any() else 1.0
    int_rel = np.where(cnt > 0, m_int / max(ref_int, 1.0) - 1.0, 0.0)
    int_loc = gaussian_filter1d(int_rel, 3.0) - gaussian_filter1d(int_rel, 20.0)
    sr4_z = np.interp(zb, zg, sr4)
    meta = np.column_stack([
        np.log1p(cnt),
        int_rel,
        int_loc,
        s_r1 / c_safe,
        s_rm / c_safe,
        s_c4 / c_safe,
        s_c6 / c_safe,
        zb / max(H, 1.0),
        np.clip(H - zb, 0.0, 40.0) / 10.0,
        sr4_z * 10.0,
        np.full(nb, np.log10(max(len(x), 1)) / 6.0),
    ]).astype(np.float32)
    feats.append(meta)

    X_no = np.hstack(feats).astype(np.float32)
    out_p = ROOT / "cache_no" / split / f"{tid}.npz"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_p,
        zb=zb,
        X=X_no,
        R=R,
        sz4=zg,
        sx4=sx4,
        sy4=sy4,
        sr4=sr4,
        H=np.float32(H),
        n_points=np.int32(len(x)),
    )
    return X_no.shape, R.shape


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    splits = ["train", "test"] if mode == "all" else [mode]
    t0 = time.time()
    n = 0
    for sp in splits:
        tids = sorted(p.stem for p in (DATA / sp / "laz").glob("*.laz") if is_no(p.stem))
        for tid in tids:
            xs, rs = build_tree(sp, tid)
            n += 1
        print(f"Built cache_no/{sp}: {len(tids)} trees (X={xs}, R={rs}) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
