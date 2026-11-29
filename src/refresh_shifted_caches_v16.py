"""Phase 1.2 (v16): Refresh ALL downstream per-tree caches & `.npz` keys strictly for shifted trees.

Reads `preds/v16_shifted_ids.json` from `audit_centerline_v16.py`. For every shifted `(split, tid)` only
(leaving all unshifted trees untouched):
  1. `cache/<split>/<tid>.npz` (`prep.one`)
  2. `cache2/<split>/<tid>.npz` (`prep2.one`)
  3. `cache6/<split>/<tid>.npz` (`prep6.one`)
  4. `preds/stem_cyl_v2_<split>.npz` + `cache6_rc/<split>/<tid>.npz` (`prep_rc6.build_one`)
  5. `preds/fise_sec_<split>.npz` & `preds/fise_sec_v2_<split>.npz`
  6. `preds/stem_cyl_v3_<split>.npz` & `preds/stem_sway_<split>.npz`
  7. `preds/stem_cyl_v4_<split>.npz`
  8. `preds/stem_cyl_v5_<split>.npz`
  9. `preds/wood3d_prof_<split>.npz` (`prep_cyl3d._extract_tree_cyl3d`)

Then verifies multi-trunk centerline alignment on `stem_cyl_v4_test.npz` (0/45 FI wrong-trunk locks).
"""
import json
import os
import sys
import time
from pathlib import Path

import laspy
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))

import extract_fise_sec_v2 as EFS2
import extract_sway_v1 as ESW
import prep as P1
import prep2 as P2
import prep6 as P6
import prep_cyl3d as PC3
import prep_rc6 as PR6
import stem_diam as SD
import stem_tracker_v2 as ST2
import stem_tracker_v3 as ST3
import stem_tracker_v4 as ST4
import stem_tracker_v5 as ST5


def _atomic_update_npz(npz_path: Path, updates: dict):
    d = dict(np.load(npz_path))
    d.update(updates)
    tmp = npz_path.with_name(npz_path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **d)
    os.replace(tmp, npz_path)


def _compute_fise_sec_one(split: str, tid: str, t_meta: dict, d2: dict):
    las = laspy.read(str(DATA / split / "laz" / f"{tid}.laz"))
    x = np.asarray(las.x, np.float64)
    y = np.asarray(las.y, np.float64)
    z = np.asarray(las.z, np.float64)
    cx0 = np.interp(z, d2["sz"], d2["sx"])
    cy0 = np.interp(z, d2["sz"], d2["sy"])
    rad = np.hypot(x - cx0, y - cy0)
    ang = np.arctan2(y - cy0, x - cx0)
    keep = rad < 0.35
    z, rad, ang = z[keep], rad[keep], ang[keep]
    gz = np.arange(0.3, float(t_meta["H"]) + 0.51, 0.25)
    feats = np.zeros((len(gz), 6), dtype=np.float32)
    bins_all = ((ang + np.pi) / (2 * np.pi) * 16).astype(np.int32) % 16
    order = np.argsort(z)
    zs, rs, bs = z[order], rad[order], bins_all[order]
    lo = np.searchsorted(zs, gz - 0.25)
    hi = np.searchsorted(zs, gz + 0.25)
    for i, (a, b) in enumerate(zip(lo, hi)):
        d_fb = 2.0 * float(np.interp(gz[i], t_meta["sz"], t_meta["sr"]))
        if b - a < 16:
            feats[i] = [d_fb, d_fb, d_fb, d_fb, 0.0, 0.1]
            continue
        r_m, b_m = rs[a:b], bs[a:b]
        s15, s25, s50, cln, iqrs = [], [], [], [], []
        for s in range(16):
            ms = b_m == s
            if ms.sum() >= 3:
                p15, p25, p50, p75 = np.percentile(r_m[ms], [15, 25, 50, 75])
                s15.append(2 * p15); s25.append(2 * p25); s50.append(2 * p50)
                iq = p75 - p15; iqrs.append(iq)
                if iq < 0.05:
                    cln.append(2 * p25)
        q15 = float(np.median(s15)) if s15 else d_fb
        q25 = float(np.median(s25)) if s25 else d_fb
        q50 = float(np.median(s50)) if s50 else d_fb
        dc = float(np.median(cln)) if len(cln) >= 3 else q25
        feats[i] = [q15, q25, q50, dc, float(len(cln)) / 16.0, float(np.median(iqrs)) if iqrs else 0.1]
    return {f"{tid}_z": gz.astype(np.float32), f"{tid}_f": feats}


def _compute_fise_sec_v2_one(split: str, tid: str, t_meta: dict, d2: dict):
    H = float(t_meta["H"])
    las = laspy.read(str(DATA / split / "laz" / f"{tid}.laz"))
    x = np.asarray(las.x, np.float64)
    y = np.asarray(las.y, np.float64)
    z = np.asarray(las.z, np.float64)
    cx0 = np.interp(z, d2["sz"], d2["sx"])
    cy0 = np.interp(z, d2["sz"], d2["sy"])
    dx0 = x - cx0; dy0 = y - cy0
    rad0 = np.hypot(dx0, dy0)
    keep = rad0 < 0.35
    zk, dxk, dyk, rk, cx0k, cy0k = z[keep], dx0[keep], dy0[keep], rad0[keep], cx0[keep], cy0[keep]
    angk = np.arctan2(dyk, dxk)
    bins0 = ((angk + np.pi) / (2.0 * np.pi) * 16).astype(np.int32) % 16
    ord_z = np.argsort(zk)
    zs, dxs, dys, rs, bs, cx0s, cy0s = zk[ord_z], dxk[ord_z], dyk[ord_z], rk[ord_z], bins0[ord_z], cx0k[ord_z], cy0k[ord_z]
    xs, ys = cx0s + dxs, cy0s + dys
    gz = np.arange(0.3, H + 0.51, 0.25)
    feats = np.zeros((len(gz), 9), dtype=np.float32)
    lo = np.searchsorted(zs, gz - 0.25)
    hi = np.searchsorted(zs, gz + 0.25)
    for i, (a, b) in enumerate(zip(lo, hi)):
        d_fb = 2.0 * float(np.interp(gz[i], t_meta["sz"], t_meta["sr"]))
        if b - a < 16:
            feats[i] = [d_fb, d_fb, d_fb, 0.0, d_fb, 0.05, 0.0, 0.0, d_fb]
            continue
        dx_m, dy_m, r_m, b_m, x_m, y_m = dxs[a:b], dys[a:b], rs[a:b], bs[a:b], xs[a:b], ys[a:b]
        cx_ref, cy_ref = float(np.mean(cx0s[a:b])), float(np.mean(cy0s[a:b]))
        ux_all, uy_all, w_all, clean_idx = [], [], [], []
        for s in range(16):
            ms = b_m == s
            if ms.sum() >= 3:
                rs_sec = r_m[ms]
                p10, p15, p30, p75 = np.percentile(rs_sec, [10, 15, 30, 75])
                iq = p75 - p15
                in_band = (rs_sec >= p10 - 1e-6) & (rs_sec <= p30 + 1e-6)
                if in_band.any():
                    px, py = float(np.median(dx_m[ms][in_band])), float(np.median(dy_m[ms][in_band]))
                else:
                    idx_med = int(np.argmin(np.abs(rs_sec - np.percentile(rs_sec, 20))))
                    px, py = float(dx_m[ms][idx_med]), float(dy_m[ms][idx_med])
                ux_all.append(px); uy_all.append(py); w_all.append(1.0 / (iq + 0.02))
                if iq < 0.05:
                    clean_idx.append(len(ux_all) - 1)
        n_pop = len(ux_all); az_cov = float(n_pop) / 16.0
        use_idx = clean_idx if len(clean_idx) >= 5 else (list(range(n_pop)) if n_pop >= 5 else [])
        if use_idx:
            ux_u = np.array([ux_all[j] for j in use_idx], dtype=np.float64)
            uy_u = np.array([uy_all[j] for j in use_idx], dtype=np.float64)
            w_u = np.array([w_all[j] for j in use_idx], dtype=np.float64)
            cx_off, cy_off, R_fit, c_resid = EFS2.fit_reg_circle_irls(ux_u, uy_u, w_u, float(len(use_idx)) / 16.0)
            if np.isfinite(R_fit):
                d_circ = float(np.clip(2.0 * R_fit, 0.01, 0.70)); c_shift = float(np.hypot(cx_off, cy_off))
            else:
                cx_off, cy_off, d_circ, c_resid, c_shift = 0.0, 0.0, d_fb, 0.05, 0.0
        else:
            cx_off, cy_off, d_circ, c_resid, c_shift = 0.0, 0.0, d_fb, 0.05, 0.0
        dx_rc, dy_rc = x_m - (cx_ref + cx_off), y_m - (cy_ref + cy_off)
        r_rc = np.hypot(dx_rc, dy_rc)
        b_rc = ((np.arctan2(dy_rc, dx_rc) + np.pi) / (2.0 * np.pi) * 16).astype(np.int32) % 16
        s10, s25, cln = [], [], []
        for s in range(16):
            ms = b_rc == s
            if ms.sum() >= 3:
                p10, p25, p75 = np.percentile(r_rc[ms], [10, 25, 75])
                s10.append(2.0 * p10); s25.append(2.0 * p25)
                if (p75 - p10) < 0.05:
                    cln.append(2.0 * p25)
        q10_rc = float(np.median(s10)) if s10 else d_fb
        q25_rc = float(np.median(s25)) if s25 else d_fb
        cmed_rc = float(np.median(cln)) if len(cln) >= 3 else q25_rc
        cfrac_rc = float(len(cln)) / 16.0
        m_ring = r_rc < max(0.5 * d_circ + 0.08, 0.16)
        inner_d = 2.0 * float(np.percentile(r_rc[m_ring], 15)) if m_ring.sum() >= 10 else q10_rc
        feats[i] = [q10_rc, q25_rc, cmed_rc, cfrac_rc, d_circ, c_resid, c_shift, az_cov, inner_d]
    return {f"{tid}_z": gz.astype(np.float32), f"{tid}_f": feats}


def main():
    t0 = time.time()
    info = json.loads((ROOT / "preds" / "v16_shifted_ids.json").read_text(encoding="utf-8"))
    shifted = info["shifted"]
    if not shifted:
        print("No shifted trees to refresh.")
        return

    for item in shifted:
        sp, tid = item["split"], item["tid"]
        print(f"\nRefreshing all caches for shifted ({sp}, {tid})...", flush=True)
        for cache_dir in ("cache", "cache2", "cache6", "cache6_rc"):
            p = ROOT / cache_dir / sp / f"{tid}.npz"
            if p.exists():
                p.unlink()

        print("  prep1:", P1.one((sp, tid)), flush=True)
        print("  prep2:", P2.one((sp, tid)), flush=True)
        print("  prep6:", P6.one((sp, tid, "cache2", "cache6")), flush=True)

        trees = SD.load(sp)
        t_meta = trees[tid]
        d2 = np.load(ROOT / "cache2" / sp / f"{tid}.npz")

        r2 = ST2.extract_tree(sp, tid, t_meta, d2)
        _atomic_update_npz(ROOT / "preds" / f"stem_cyl_v2_{sp}.npz", {f"{tid}_{k}": v for k, v in r2.items()})
        print(f"  stem_cyl_v2 + prep_rc6:", PR6.build_one((sp, tid, r2["zg"], r2["cx"], r2["cy"], r2["gz"], r2["feats"][:, 9])), flush=True)

        _atomic_update_npz(ROOT / "preds" / f"fise_sec_{sp}.npz", _compute_fise_sec_one(sp, tid, t_meta, d2))
        _atomic_update_npz(ROOT / "preds" / f"fise_sec_v2_{sp}.npz", _compute_fise_sec_v2_one(sp, tid, t_meta, d2))

        _, f3, g3 = ST3.extract_tree_v3((sp, tid, float(t_meta["H"]), r2["zg"], r2["cx"], r2["cy"], r2["gz"], r2["feats"], r2["taper_ab"]))
        _atomic_update_npz(ROOT / "preds" / f"stem_cyl_v3_{sp}.npz", {f"{tid}_f3": f3, f"{tid}_g3": g3})

        _, gz_sw, arr_sw = ESW._one_tree((sp, tid, r2["zg"], r2["cx"], r2["cy"], r2["gz"], r2["feats"][:, 0]))
        _atomic_update_npz(ROOT / "preds" / f"stem_sway_{sp}.npz", {f"{tid}_gz": gz_sw, f"{tid}_sway": arr_sw})

        r4 = ST4.extract_tree_v4(sp, tid, t_meta, d2)
        c4_upd = {f"{tid}_{k}": v for k, v in r4.items()}
        _atomic_update_npz(ROOT / "preds" / f"stem_cyl_v4_{sp}.npz", c4_upd)

        r5 = ST5.extract_tree_v5(sp, tid, t_meta, c4_upd)
        _atomic_update_npz(ROOT / "preds" / f"stem_cyl_v5_{sp}.npz", {f"{tid}_{k}": v for k, v in r5.items()})

        _, zb_w, W_w = PC3._extract_tree_cyl3d((sp, tid, r4["zg"], r4["cx"], r4["cy"], r4["gz"], r4["feats"][:, 0]))
        _atomic_update_npz(ROOT / "preds" / f"wood3d_prof_{sp}.npz", {f"{tid}_zb": zb_w, f"{tid}_W": W_w})
        print(f"  Completed refresh for ({sp}, {tid}) in {time.time()-t0:.1f}s", flush=True)

    # Final verification across ALL 45 FI test trees in stem_cyl_v4_test.npz
    c4_te = np.load(ROOT / "preds" / "stem_cyl_v4_test.npz")
    bad = []
    for p in sorted((DATA / "test" / "laz").glob("*.laz")):
        tid = p.stem
        if not tid.isdigit():
            continue
        zg, cx, cy, gz, f4 = c4_te[f"{tid}_zg"], c4_te[f"{tid}_cx"], c4_te[f"{tid}_cy"], c4_te[f"{tid}_gz"], c4_te[f"{tid}_feats"]
        ci = int(np.argmin(np.abs(zg - 1.3)))
        gi = int(np.argmin(np.abs(gz - 1.3)))
        h = laspy.open(str(p)).header
        bx, by = 0.5 * (h.mins[0] + h.maxs[0]), 0.5 * (h.mins[1] + h.maxs[1])
        dist = float(np.hypot(cx[ci] - bx, cy[ci] - by))
        if tid == "226":
            print(f"\nVERIFY Tree 226 stem_cyl_v4_test: cx,cy@1.3=({cx[ci]:.3f},{cy[ci]:.3f}) dist_ctr={dist:.3f}m env_c@1.3={f4[gi,9]:.4f}m c50@1.3={f4[gi,0]:.4f}m")
        if dist > 1.5:
            las = laspy.read(str(p))
            x, y, z = np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)
            m = (z - z.min() > 1.0) & (z - z.min() < 5.0)
            if (np.hypot(x[m] - bx, y[m] - by) < 0.8).sum() > 5000:
                bad.append((tid, round(dist, 2)))
    print(f"VERIFY FI test potential wrong-trunk locks: {len(bad)} -> {bad}")
    assert len(bad) == 0, f"Unexpected wrong-trunk lock remains: {bad}"


if __name__ == "__main__":
    main()
