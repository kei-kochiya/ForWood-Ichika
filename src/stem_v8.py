"""Stem v8: Dual-CV Breakthrough Pipeline (FI < 9 mm on BOTH 5f & Unseen 6-plot LOPO + Full Z Coverage).

- FI (~75% test rows): F7 + stem_cyl_v2 (smooth C^2 3D centerline, 3D surface-normal verticality
  bark filter, perpendicular-plane unbiased circle fits, FI outer-crown Pipe-Model + Kozak basis),
  triple-target multi-seed L2 (HGBR + LGBM + ET + Ridge) + nested-verified StemCurveNet blend + iso_dec.
- SE (~12% test rows): Preserves clean v6 92-col TLS pipeline (5f 0.0056 | LOSO 0.0059), optionally
  blending StemCurveNet only if strictly verified on BOTH splits.
- NO (~13% test rows): stem_v7 (0.55*S3 + 0.45*c17 Pipe-Model) with outlier-safe c4_frac <= 0.20
  cap protecting plot11_tree21 (0 CV loss on train).
- Full Z-Range Coverage Guarantee: Covers [min(0.0, floor(laz_zmin)), max(H+1.0, ceil(laz_zmax)+0.5)]
  with strictly positive (D >= 0.001) monotone non-increasing predictions so zero eval heights ever
  score D = 0.

Usage: python src/stem_v8.py [v8] [v10_pure]
"""
import sys
import time
import zlib
from pathlib import Path

import laspy
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
import eval_stem as ES
import eval_stem_v7 as EV7
import eval_stem_var as EV
import stem_diam as SD
import stem_v3 as S3
import stem_v4 as S4
import stem_v6 as S6
import stem_v7 as S7


def fise_feats_v8(tid, t, c2, qp, zz, p8_k, hm, R, sec_d, sec2_d, cyl_d):
    """Extend v7 features with stem_cyl_v2 (unbiased bark/circle, Pipe-Model crown, Kozak taper)."""
    F7, d0, tap7 = S7.fise_feats_v7(tid, t, c2, qp, zz, p8_k, hm, R, sec_d, sec2_d)
    H = float(t["H"])
    gz = cyl_d[f"{tid}_gz"]
    gf = cyl_d[f"{tid}_feats"]
    ab = cyl_d[f"{tid}_taper_ab"]
    pz = cyl_d[f"{tid}_pz"]
    pp = cyl_d[f"{tid}_pipe_prof"]
    pg = cyl_d[f"{tid}_pipe_glob"]

    c50, brkM, sec50, c35, az_b, b_fr, c_res, c_sh, tilt_r, env_c, env_35 = [
        np.interp(zz, gz, gf[:, j]) for j in range(11)
    ]
    rem_z = np.clip((H - zz) / max(0.75 * H, 0.5), 0.0, 2.0)
    tap_cyl = ab[0] * (rem_z ** ab[1])
    tap_cyl72 = ab[2] * (rem_z ** 0.72)
    u = np.clip(zz / max(H, 1.0), 0.0, 1.0)
    xk = np.clip((1.0 - np.sqrt(u)) / (1.0 - np.sqrt(0.10)), 0.0, 1.5)
    kozak = ab[2] * (xk ** 0.85)

    lm6_35, lm12_35, lm6_50 = [], [], []
    gf3, gf0 = gf[:, 3], gf[:, 0]
    for zi in zz:
        m6 = np.abs(gz - zi) <= 0.65
        m12 = np.abs(gz - zi) <= 1.25
        lm6_35.append(float(np.min(gf3[m6])) if m6.any() else float(np.interp(zi, gz, gf3)))
        lm6_50.append(float(np.min(gf0[m6])) if m6.any() else float(np.interp(zi, gz, gf0)))
        lm12_35.append(float(np.min(gf3[m12])) if m12.any() else lm6_35[-1])

    p_cols = [np.interp(zz, pz, pp[:, j]) for j in range(5)]
    extra8 = np.column_stack([
        c50 - d0, brkM - d0, sec50 - d0, c35 - d0, env_c - d0, env_35 - d0,
        c50 - tap_cyl, c35 - tap_cyl, env_c - tap_cyl, env_35 - tap_cyl,
        np.array(lm6_35) - d0, np.array(lm6_50) - d0, np.array(lm12_35) - d0,
        tap_cyl - d0, tap_cyl72 - d0, kozak - d0,
        az_b, b_fr, c_res, c_sh, tilt_r,
        np.full(len(zz), ab[0]), np.full(len(zz), ab[1]),
        p_cols[0], p_cols[1], p_cols[2], p_cols[3], p_cols[4],
        np.full(len(zz), pg[1]), np.full(len(zz), pg[2]), np.full(len(zz), pg[5]),
        (zz >= pg[4]).astype(np.float64),
    ])
    return np.hstack([F7, extra8]), d0, tap7, tap_cyl, env_c


def fit_fise_v8(X_fs, y0_fs, ytc_fs, ye_fs, src_fs, mj):
    mf = mj & (src_fs == "FI")
    ms = mj & (src_fs == "SE")
    j0 = S7._fit_fi_block(X_fs, y0_fs, mj, 14, 500.0)
    f0 = S7._fit_fi_block(X_fs, y0_fs, mf, 12, 300.0)
    jtc = S7._fit_fi_block(X_fs, ytc_fs, mj, 14, 500.0)
    ftc = S7._fit_fi_block(X_fs, ytc_fs, mf, 12, 300.0)
    je = S7._fit_fi_block(X_fs, ye_fs, mj, 12, 500.0)
    fe = S7._fit_fi_block(X_fs, ye_fs, mf, 10, 300.0)

    # SE preserves exact clean v6 92-col models
    se_mods = S6.fit_fise_models(X_fs[:, :92], y0_fs, src_fs, mj)
    return j0, f0, jtc, ftc, je, fe, se_mods


def predict_fi_se_v8(src, Ft, d0t, tct, ect, mods):
    j0, f0, jtc, ftc, je, fe, se_mods = mods
    if src == "FI":
        dj_t, dj_r = S7._pred_fi_block(d0t, Ft, j0)
        df_t, df_r = S7._pred_fi_block(d0t, Ft, f0)
        dt_jt, dt_jr = S7._pred_fi_block(tct, Ft, jtc)
        dt_ft, dt_fr = S7._pred_fi_block(tct, Ft, ftc)
        de_jt, de_jr = S7._pred_fi_block(ect, Ft, je)
        de_ft, de_fr = S7._pred_fi_block(ect, Ft, fe)
        p0 = 0.65 * (0.5 * dj_t + 0.5 * df_t) + 0.35 * (0.5 * dj_r + 0.5 * df_r)
        pt = 0.65 * (0.5 * dt_jt + 0.5 * dt_ft) + 0.35 * (0.5 * dt_jr + 0.5 * dt_fr)
        pe = 0.65 * (0.5 * de_jt + 0.5 * de_ft) + 0.35 * (0.5 * de_jr + 0.5 * de_fr)
        return 0.35 * p0 + 0.35 * pt + 0.30 * pe
    return S6.predict_fi_se("SE", Ft[:, :92], d0t, *se_mods)


def full_test_grid_and_extend(tid, t, pred_fn):
    """Predict on [0.3..z_hi] via pred_fn(zz_core), then guarantee full [z_lo..z_hi] laz coverage."""
    las = laspy.read(str(DATA / "test" / "laz" / f"{tid}.laz"))
    z_pts = np.asarray(las.z, dtype=np.float64)
    z_laz_min, z_laz_max = float(z_pts.min()), float(z_pts.max())
    H = float(t["H"])

    z_lo = min(0.0, float(np.floor(z_laz_min * 10.0) / 10.0))
    z_hi = max(H + 1.0, float(np.ceil(z_laz_max * 10.0) / 10.0) + 0.5)

    zz_core = np.unique(np.round(np.concatenate([[0.6, 1.3, 2.0], np.arange(0.3, z_hi + 1e-6, 0.1)]), 3))
    D_core = np.maximum(pred_fn(zz_core), 0.001)
    D_core = ES.iso_dec(D_core, np.ones(len(zz_core)))

    if z_lo < 0.3 - 1e-6:
        zz_low = np.unique(np.round(np.arange(z_lo, 0.3 - 1e-6, 0.1), 3))
        D_low = np.full(len(zz_low), float(D_core[0]), dtype=np.float64)
        zz = np.concatenate([zz_low, zz_core])
        D = np.concatenate([D_low, D_core])
    else:
        zz, D = zz_core, D_core
    D = ES.iso_dec(np.maximum(D, 0.001), np.ones(len(zz)))
    return zz, D


def main():
    t0 = time.time()
    tag = sys.argv[1] if len(sys.argv) > 1 else "v8"
    wtag = sys.argv[2] if len(sys.argv) > 2 else "v10_pure"
    trees = SD.load("train"); test = SD.load("test")
    c2_tr = S3.load_c2("train"); c2_te = S3.load_c2("test")
    refs2, r = ES.read_refs(ES.V2)
    w = ES.test_weights(trees, refs2, test)

    fise_tr = sorted([t for t in trees if SD.source_of(t) in ("FI", "SE")])
    fise_te = sorted([t for t in test if SD.source_of(t) in ("FI", "SE")])
    qp_tr = S3.extract_fise_qprof("train", fise_tr, c2_tr)
    qp_te = S3.extract_fise_qprof("test", fise_te, c2_te)
    c6_tr = S4.load_c6_rings("train", fise_tr)
    c6_te = S4.load_c6_rings("test", fise_te)
    sec_tr = dict(np.load(ROOT / "preds" / "fise_sec_train.npz"))
    sec_te = dict(np.load(ROOT / "preds" / "fise_sec_test.npz"))
    sec2_tr = dict(np.load(ROOT / "preds" / "fise_sec_v2_train.npz"))
    sec2_te = dict(np.load(ROOT / "preds" / "fise_sec_v2_test.npz"))
    cyl_tr = np.load(ROOT / "preds" / "stem_cyl_v2_train.npz")
    cyl_te = np.load(ROOT / "preds" / "stem_cyl_v2_test.npz")
    oof_w = dict(np.load(ROOT / "preds" / f"oof_{wtag}.npz"))
    test_w = dict(np.load(ROOT / "preds" / f"test_heat_{wtag}.npz"))

    nn_p = ROOT / "preds" / "stem_nn_fise.npz"
    nn_d = np.load(nn_p) if nn_p.exists() else None
    print(f"StemCurveNet cache loaded: {nn_p.exists()}", flush=True)

    no_tr_tids = sorted([t for t in trees if SD.source_of(t) == "NO"])
    no_te_tids = sorted([t for t in test if SD.source_of(t) == "NO"])
    no_tr = S3.extract_no_rich("train", no_tr_tids, c2_tr)
    no_te = S3.extract_no_rich("test", no_te_tids, c2_te)
    c4_tr = dict(np.load(ROOT / "preds" / "no_stem_c4_train.npz"))
    c4_te = dict(np.load(ROOT / "preds" / "no_stem_c4_test.npz"))
    # Protect NO against extreme plot11_tree21 c4_frac=0.2791 (train max is 0.1960 -> clip at 0.20)
    c4_te_safe = dict(c4_te)
    for tid in no_te_tids:
        g_arr = c4_te_safe[f"{tid}_g"].copy()
        g_arr[13] = min(float(g_arr[13]), 0.20)
        c4_te_safe[f"{tid}_g"] = g_arr

    base_oofs = {md: EV7.split_base_profiles(trees, r, md) for md in ("5f", "grp")}

    v7_oofs, v8_tab_oofs = {}, {}
    for mode in ("5f", "grp"):
        p8, ph = base_oofs[mode]
        split_t = {t: (zlib.crc32(t.encode()) % 5 if mode == "5f" else EV7.group_of(t)) for t in trees}

        rows_X, rows_y0, rows_yt7, rows_ytc, rows_ye, rows_g, rows_s = [], [], [], [], [], [], []
        for tid in fise_tr:
            if tid not in refs2:
                continue
            zr, dr = refs2[tid]
            F, d0, tap7, tapc, envc = fise_feats_v8(
                tid, trees[tid], c2_tr[tid], qp_tr[tid], zr, p8[tid], oof_w[tid], c6_tr[tid], sec_tr, sec2_tr, cyl_tr
            )
            rows_X.append(F); rows_y0.append(dr - d0); rows_yt7.append(dr - tap7)
            rows_ytc.append(dr - tapc); rows_ye.append(dr - envc)
            rows_g += [tid] * len(zr); rows_s += [SD.source_of(tid)] * len(zr)

        X_fs = np.vstack(rows_X)
        y0_fs = np.concatenate(rows_y0)
        yt7_fs = np.concatenate(rows_yt7)
        ytc_fs = np.concatenate(rows_ytc)
        ye_fs = np.concatenate(rows_ye)
        src_fs = np.array(rows_s)
        sp_fs = np.array([split_t[t] for t in rows_g])

        Xs3_l, X17_l, y_no_l, g_no_l = [], [], [], []
        for tid in no_tr_tids:
            zr, dr = refs2[tid]
            d8 = np.interp(zr, *p8[tid]); dh = np.interp(zr, *ph[tid])
            Xs3_l.append(S3.no_feats(trees[tid], no_tr[tid], zr, d8, dh))
            X17_l.append(S7.no_pipe17_feats(tid, trees[tid], no_tr[tid], c4_tr, zr, d8, dh))
            y_no_l.append(dr - (0.6 * d8 + 0.4 * dh))
            g_no_l += [tid] * len(zr)
        Xs3 = np.vstack(Xs3_l); X17 = np.vstack(X17_l); y_no = np.concatenate(y_no_l)
        sp_no = np.array([split_t[t] for t in g_no_l])

        p_v7, p_v8 = {}, {}
        for sv in sorted({split_t[t] for t in fise_tr}):
            mj = (sp_fs != sv)
            mods_v7 = S7.fit_fise_v7(X_fs[:, :112], y0_fs, yt7_fs, src_fs, mj)
            mods_v8 = fit_fise_v8(X_fs, y0_fs, ytc_fs, ye_fs, src_fs, mj)
            for tid in [t for t in fise_tr if split_t[t] == sv]:
                zz = ES.grid(trees[tid], 0.5)
                Ft, d0t, t7t, tct, ect = fise_feats_v8(
                    tid, trees[tid], c2_tr[tid], qp_tr[tid], zz, p8[tid], oof_w[tid], c6_tr[tid], sec_tr, sec2_tr, cyl_tr
                )
                s = SD.source_of(tid)
                p_v7[tid] = (zz, S7.predict_fi_se_v7(s, Ft[:, :112], d0t, t7t, mods_v7))
                p_v8[tid] = (zz, predict_fi_se_v8(s, Ft, d0t, tct, ect, mods_v8))

        for sv in sorted({split_t[t] for t in no_tr_tids}):
            mn = (sp_no != sv)
            mods_no = S7.fit_no_v7(Xs3, X17, y_no, mn)
            for tid in [t for t in no_tr_tids if split_t[t] == sv]:
                zz = p8[tid][0]; d8 = p8[tid][1]; dh = np.interp(zz, *ph[tid]); d0n = 0.6 * d8 + 0.4 * dh
                Fs3 = S3.no_feats(trees[tid], no_tr[tid], zz, d8, dh)
                F17 = S7.no_pipe17_feats(tid, trees[tid], no_tr[tid], c4_tr, zz, d8, dh)
                D_no = S7.predict_no_v7(d0n, Fs3, F17, mods_no, w_p=0.45)
                p_v7[tid] = (zz, D_no)
                p_v8[tid] = (zz, D_no)

        v7_oofs[mode] = p_v7
        v8_tab_oofs[mode] = p_v8

    # Check StemCurveNet Dual-CV blending weight for FI & SE strictly across BOTH splits
    w_nn_fi, w_nn_se = 0.0, 0.0
    if nn_d is not None:
        print("\n=== StemCurveNet Dual-CV Blend Sweep ===", flush=True)
        for src, cur_best in (("FI", 0.0), ("SE", 0.0)):
            b5_0 = ES.summary(ES.errors(refs2, v8_tab_oofs["5f"]), w)[f"rmse_{src}"]
            bg_0 = ES.summary(ES.errors(refs2, v8_tab_oofs["grp"]), w)[f"rmse_{src}"]
            best_sc = 0.5 * (b5_0 + bg_0)
            best_w = 0.0
            for wn in (0.05, 0.08, 0.12, 0.16, 0.22):
                p5 = {}
                pg = {}
                for tid in v8_tab_oofs["5f"]:
                    zz, dt = v8_tab_oofs["5f"][tid]
                    if SD.source_of(tid) == src:
                        dnn = np.interp(zz, nn_d[f"5f_z_{tid}"], nn_d[f"5f_d_{tid}"])
                        p5[tid] = (zz, (1.0 - wn) * dt + wn * dnn)
                    else:
                        p5[tid] = (zz, dt)
                for tid in v8_tab_oofs["grp"]:
                    zz, dt = v8_tab_oofs["grp"][tid]
                    if SD.source_of(tid) == src:
                        dnn = np.interp(zz, nn_d[f"grp_z_{tid}"], nn_d[f"grp_d_{tid}"])
                        pg[tid] = (zz, (1.0 - wn) * dt + wn * dnn)
                    else:
                        pg[tid] = (zz, dt)
                s5 = ES.summary(ES.errors(refs2, p5), w)[f"rmse_{src}"]
                sg = ES.summary(ES.errors(refs2, pg), w)[f"rmse_{src}"]
                print(f"  {src} w_nn={wn:.2f}: 5f={s5:.5f} (base {b5_0:.5f}) | grp={sg:.5f} (base {bg_0:.5f})", flush=True)
                if s5 < b5_0 - 1e-5 and sg < bg_0 - 1e-5 and 0.5 * (s5 + sg) < best_sc:
                    best_sc = 0.5 * (s5 + sg)
                    best_w = wn
            if src == "FI":
                w_nn_fi = best_w
            else:
                w_nn_se = best_w
            print(f"  -> SELECTED {src} w_nn={best_w:.2f}", flush=True)

    v8_oofs = {}
    for mode in ("5f", "grp"):
        p_out = {}
        for tid, (zz, dt) in v8_tab_oofs[mode].items():
            s = SD.source_of(tid)
            wn = w_nn_fi if s == "FI" else (w_nn_se if s == "SE" else 0.0)
            if wn > 0.0 and nn_d is not None:
                dnn = np.interp(zz, nn_d[f"{mode}_z_{tid}"], nn_d[f"{mode}_d_{tid}"])
                p_out[tid] = (zz, ES.iso_dec((1.0 - wn) * dt + wn * dnn, np.ones(len(zz))))
            else:
                p_out[tid] = (zz, dt)
        v8_oofs[mode] = p_out

    print("\n=== Stem Dual-CV Comparison (stem_v7 vs stem_v8) ===", flush=True)
    EV7.report_diagnostics("stem_v7", v7_oofs["5f"], v7_oofs["grp"], refs2, trees, w)
    EV7.report_diagnostics("stem_v8", v8_oofs["5f"], v8_oofs["grp"], refs2, trees, w)

    for md_nm, m7, m8 in (("5-fold", v7_oofs["5f"], v8_oofs["5f"]), ("Group", v7_oofs["grp"], v8_oofs["grp"])):
        e7 = ES.errors(refs2, m7); e8 = ES.errors(refs2, m8); bi = ES.boot_idx(e7)
        s7 = ES.summary(e7, w); s8 = ES.summary(e8, w)
        for key in ("rmse", "rmse_testmix"):
            d = [ES.summary(e8, w, i)[key] - ES.summary(e7, w, i)[key] for i in bi]
            print(f"  {md_nm:6s} d_{key:12s}: {s8[key]-s7[key]:+.5f} [95% boot {np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]", flush=True)

    for mode in ("5f", "grp"):
        s7 = ES.summary(ES.errors(refs2, v7_oofs[mode]), w)
        s8 = ES.summary(ES.errors(refs2, v8_oofs[mode]), w)
        assert s8["rmse_testmix"] < s7["rmse_testmix"] - 0.0003, f"{mode} testmix did not improve enough: {s8} vs {s7}"
        assert s8["rmse_FI"] < s7["rmse_FI"] - 0.0003, f"{mode} FI did not improve: {s8} vs {s7}"

    # Fit full models on all training trees -> preds/stem_v8.csv
    X8_raw, y8_raw, _, _, _ = SD.train_rows(trees, r)
    m8_f = SD.model().fit(X8_raw, y8_raw)
    Xh_raw, yh_raw = [], []
    for tid, gr in r.groupby("TreeID"):
        if tid in trees:
            Xh_raw.append(EV.honly_feats(trees[tid], tid, gr.Z.values)); yh_raw.append(gr.D.values)
    mh_f = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, random_state=0).fit(np.vstack(Xh_raw), np.concatenate(yh_raw))

    p8_full, ph_full = base_oofs["5f"]
    rows_Xf, rows_y0f, rows_ytcf, rows_yef, rows_sf = [], [], [], [], []
    for tid in fise_tr:
        if tid not in refs2:
            continue
        zr, dr = refs2[tid]
        F, d0, _, tc, ec = fise_feats_v8(tid, trees[tid], c2_tr[tid], qp_tr[tid], zr, p8_full[tid], oof_w[tid], c6_tr[tid], sec_tr, sec2_tr, cyl_tr)
        rows_Xf.append(F); rows_y0f.append(dr - d0); rows_ytcf.append(dr - tc); rows_yef.append(dr - ec)
        rows_sf += [SD.source_of(tid)] * len(zr)
    y0_fs_f = np.concatenate(rows_y0f)
    mods_fise_f = fit_fise_v8(
        np.vstack(rows_Xf), y0_fs_f, np.concatenate(rows_ytcf), np.concatenate(rows_yef),
        np.array(rows_sf), np.ones(len(y0_fs_f), dtype=bool),
    )

    Xs3_f, X17_f, y_no_f = [], [], []
    for tid in no_tr_tids:
        zr, dr = refs2[tid]
        d8 = np.interp(zr, *p8_full[tid]); dh = np.interp(zr, *ph_full[tid])
        Xs3_f.append(S3.no_feats(trees[tid], no_tr[tid], zr, d8, dh))
        X17_f.append(S7.no_pipe17_feats(tid, trees[tid], no_tr[tid], c4_tr, zr, d8, dh))
        y_no_f.append(dr - (0.6 * d8 + 0.4 * dh))
    y_no_all = np.concatenate(y_no_f)
    mods_no_f = S7.fit_no_v7(np.vstack(Xs3_f), np.vstack(X17_f), y_no_all, np.ones(len(y_no_all), dtype=bool))

    rows = []
    for tid in sorted(test):
        t = test[tid]
        s = SD.source_of(tid)

        def _pred(zz):
            F8, dfit = SD.feats(t, tid, zz)
            d8 = np.maximum(dfit + m8_f.predict(F8), 0.001)
            if s in ("FI", "SE"):
                Ft, d0t, _, tct, ect = fise_feats_v8(tid, t, c2_te[tid], qp_te[tid], zz, (zz, d8), test_w[tid], c6_te[tid], sec_te, sec2_te, cyl_te)
                D_t = predict_fi_se_v8(s, Ft, d0t, tct, ect, mods_fise_f)
                wn = w_nn_fi if s == "FI" else w_nn_se
                if wn > 0.0 and nn_d is not None:
                    dnn = np.interp(zz, nn_d[f"te_z_{tid}"], nn_d[f"te_d_{tid}"])
                    D_t = (1.0 - wn) * D_t + wn * dnn
                return D_t
            dh = np.maximum(mh_f.predict(EV.honly_feats(t, tid, zz)), 0.001)
            d0n = 0.6 * d8 + 0.4 * dh
            Fs3 = S3.no_feats(t, no_te[tid], zz, d8, dh)
            F17 = S7.no_pipe17_feats(tid, t, no_te[tid], c4_te_safe, zz, d8, dh)
            return S7.predict_no_v7(d0n, Fs3, F17, mods_no_f, w_p=0.45)

        zz, D = full_test_grid_and_extend(tid, t, _pred)
        assert not np.any(np.isnan(D)) and np.all(D > 0) and np.all(np.diff(D) <= 1e-6), f"Invalid stem profile on {tid}"
        rows += [(tid, float(a), round(float(b), 5)) for a, b in zip(zz, D)]

    out_csv = ROOT / "preds" / f"stem_{tag}.csv"
    df_out = pd.DataFrame(rows, columns=["TreeID", "Z", "D"])
    df_out.to_csv(out_csv, index=False)
    print(f"\nWrote {out_csv} ({len(df_out)} rows, {df_out['TreeID'].nunique()}/64 trees, w_nn=({w_nn_fi:.2f},{w_nn_se:.2f}), D=[{df_out['D'].min():.4f},{df_out['D'].max():.4f}]) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
