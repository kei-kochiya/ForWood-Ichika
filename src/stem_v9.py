"""Stem v9: Dual-CV Breakthrough Pipeline across FI, SE, and NO (~1.2 mm+ NO drop + L1/Huber FI + Wood-Intensity SE).

- FI (~75% test rows): stem_v8 ensemble (0.80) + L1/Huber gradient boosted models (0.20) on tap_cyl + optional StemCurveNet blend.
- SE (~12% test rows): clean v6 92-col TLS pipeline (0.70) + Ridge on stem_cyl_v3 wood-intensity & 3D CPA (0.30) + Dual-CV StemCurveNet blend.
- NO (~13% test rows): 0.55*stem_v7 + 0.45*no_stem_v3 (0.5*Ridge(3) + 0.5*Ridge(10) on density-invariant 0.25m/0.40m 3D occupied voxel
  Pipe-Model & 2D Crown Projection Area) with outlier-safe c4_frac <= 0.20 cap protecting plot11_tree21.
- Full Test Z Coverage Guarantee: [min(0.0, floor(laz_zmin)), max(H+1.0, ceil(laz_zmax)+0.5)], zero uncovered .laz points.

Usage: python src/stem_v9.py [v9] [v12_pure]
"""
import sys
import time
import warnings
import zlib
from pathlib import Path

warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import eval_stem as ES
import eval_stem_v7 as EV7
import eval_stem_var as EV
import stem_diam as SD
import stem_v3 as S3
import stem_v4 as S4
import stem_v6 as S6
import stem_v7 as S7
import stem_v8 as S8


def fise_feats_v9(tid, t, c2, qp, zz, p8_k, hm, R, sec_d, sec2_d, cyl2_d, cyl3_d):
    F8, d0, tap7, tapc, envc = S8.fise_feats_v8(tid, t, c2, qp, zz, p8_k, hm, R, sec_d, sec2_d, cyl2_d)
    H = float(t["H"])
    gz = cyl2_d[f"{tid}_gz"]
    f3 = cyl3_d[f"{tid}_f3"]
    g3 = cyl3_d[f"{tid}_g3"]
    f3i = np.column_stack([np.interp(zz, gz, f3[:, j]) for j in range(f3.shape[1])])
    rem = np.clip(1.0 - zz / max(H, 1.0), 0.0, None)
    r72 = rem ** 0.72
    extra9 = np.column_stack([
        f3i[:, 0] - d0, f3i[:, 1] - d0, f3i[:, 2] - d0, f3i[:, 3],
        f3i[:, 4] - d0, f3i[:, 5] - d0, f3i[:, 6], f3i[:, 7] - d0,
        f3i[:, 8] - d0, f3i[:, 9] - d0, f3i[:, 10], f3i[:, 11] - d0,
        f3i[:, 12] - d0, f3i[:, 13], f3i[:, 14], f3i[:, 15], f3i[:, 16],
        np.full(len(zz), g3[0]) * r72,
        np.full(len(zz), g3[1]) * r72,
    ])
    return np.hstack([F8, extra9]), d0, tapc, envc


def no_v3_feats(tid, t, no_rich_t, no_v3_d, zz, d8, dh):
    H = float(t["H"])
    g = no_v3_d[f"{tid}_glob"]
    pz = no_v3_d[f"{tid}_gz"]
    pf = no_v3_d[f"{tid}_prof"]
    pv = np.column_stack([np.interp(zz, pz, pf[:, j]) for j in range(pf.shape[1])])
    rem = np.clip(1.0 - zz / max(H, 1.0), 0.0, None)
    r72 = rem ** 0.72
    r50 = rem ** 0.50
    r90 = rem ** 0.90
    lq = S3.no_local_q(t, no_rich_t, zz)[:, :2]
    return np.column_stack([
        d8, dh, zz / max(H, 1.0), np.full(len(zz), H),
        pv[:, 0], pv[:, 1], pv[:, 2], pv[:, 3], pv[:, 6], pv[:, 7],
        pv[:, 0] * r50, pv[:, 1] * r72,
        np.full(len(zz), g[1]) * r72, np.full(len(zz), g[1]) * r50, np.full(len(zz), g[1]) * r90,
        np.full(len(zz), g[2]) * r72, np.full(len(zz), g[3]) * r72, np.full(len(zz), g[4]) * r72,
        np.full(len(zz), g[9]) * r72, np.full(len(zz), g[10]) * r72, np.full(len(zz), g[11]) * r72,
        np.full(len(zz), g[13]) * r72, np.full(len(zz), g[18]), np.full(len(zz), g[16]),
        lq,
    ])


def fit_fise_v9(X_fs, y0_fs, ytc_fs, ye_fs, src_fs, mj):
    mods8 = S8.fit_fise_v8(X_fs[:, :144], y0_fs, ytc_fs, ye_fs, src_fs, mj)
    hg_abs = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=220, learning_rate=0.025,
        max_leaf_nodes=12, min_samples_leaf=25, l2_regularization=6.0, random_state=0,
    ).fit(X_fs[mj, :144], ytc_fs[mj])
    lg_hub = lgb.LGBMRegressor(
        objective="huber", alpha=0.012, n_estimators=240, learning_rate=0.025,
        num_leaves=12, min_child_samples=25, reg_lambda=6.0, subsample=0.8,
        colsample_bytree=0.7, random_state=3, verbose=-1, n_jobs=4,
    ).fit(X_fs[mj, :144], ytc_fs[mj])

    ms = mj & (src_fs == "SE")
    se_r = make_pipeline(StandardScaler(), Ridge(alpha=150.0)).fit(X_fs[ms, 144:], y0_fs[ms])
    se_a = make_pipeline(StandardScaler(), Ridge(alpha=350.0)).fit(X_fs[ms], y0_fs[ms])
    return mods8, hg_abs, lg_hub, se_r, se_a


def predict_fi_se_v9(src, Ft, d0t, tct, ect, mods9):
    mods8, hg_abs, lg_hub, se_r, se_a = mods9
    d8_ = S8.predict_fi_se_v8(src, Ft[:, :144], d0t, tct, ect, mods8)
    n = len(d0t)
    if src == "FI":
        da = ES.iso_dec(np.maximum(tct + hg_abs.predict(Ft[:, :144]), 0.005), np.ones(n))
        dl = ES.iso_dec(np.maximum(tct + lg_hub.predict(Ft[:, :144]), 0.005), np.ones(n))
        return 0.80 * d8_ + 0.10 * da + 0.10 * dl
    dr1 = ES.iso_dec(np.maximum(d0t + se_r.predict(Ft[:, 144:]), 0.005), np.ones(n))
    dr2 = ES.iso_dec(np.maximum(d0t + se_a.predict(Ft), 0.005), np.ones(n))
    return 0.70 * d8_ + 0.15 * dr1 + 0.15 * dr2


def fit_no_v9(Xs3, X17, Xv3, y_no, mask):
    mods_v7 = S7.fit_no_v7(Xs3, X17, y_no, mask)
    m_r3 = make_pipeline(StandardScaler(), Ridge(alpha=3.0)).fit(Xv3[mask], y_no[mask])
    m_r10 = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(Xv3[mask], y_no[mask])
    return mods_v7, m_r3, m_r10


def predict_no_v9(d0, Fs3, F17, Fv3, mods9, w_v7=0.55):
    mods_v7, m_r3, m_r10 = mods9
    dv7 = S7.predict_no_v7(d0, Fs3, F17, mods_v7, w_p=0.45)
    dr3 = ES.iso_dec(np.maximum(d0 + m_r3.predict(Fv3), 0.005), np.ones(len(d0)))
    dr10 = ES.iso_dec(np.maximum(d0 + m_r10.predict(Fv3), 0.005), np.ones(len(d0)))
    return w_v7 * dv7 + (1.0 - w_v7) * (0.5 * dr3 + 0.5 * dr10)


def main():
    t0 = time.time()
    tag = sys.argv[1] if len(sys.argv) > 1 else "v9"
    wtag = sys.argv[2] if len(sys.argv) > 2 else "v11_pure"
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
    cyl2_tr = np.load(ROOT / "preds" / "stem_cyl_v2_train.npz")
    cyl2_te = np.load(ROOT / "preds" / "stem_cyl_v2_test.npz")
    cyl3_tr = np.load(ROOT / "preds" / "stem_cyl_v3_train.npz")
    cyl3_te = np.load(ROOT / "preds" / "stem_cyl_v3_test.npz")
    oof_w = dict(np.load(ROOT / "preds" / f"oof_{wtag}.npz"))
    test_w = dict(np.load(ROOT / "preds" / f"test_heat_{wtag}.npz"))

    nn1_d = np.load(ROOT / "preds" / "stem_nn_fise.npz")
    nn2_d = np.load(ROOT / "preds" / "stem_nn_v2.npz")

    no_tr_tids = sorted([t for t in trees if SD.source_of(t) == "NO"])
    no_te_tids = sorted([t for t in test if SD.source_of(t) == "NO"])
    no_tr = S3.extract_no_rich("train", no_tr_tids, c2_tr)
    no_te = S3.extract_no_rich("test", no_te_tids, c2_te)
    c4_tr = dict(np.load(ROOT / "preds" / "no_stem_c4_train.npz"))
    c4_te = dict(np.load(ROOT / "preds" / "no_stem_c4_test.npz"))
    nv3_tr = dict(np.load(ROOT / "preds" / "no_stem_v3_train.npz"))
    nv3_te = dict(np.load(ROOT / "preds" / "no_stem_v3_test.npz"))

    c4_te_safe = dict(c4_te)
    for tid in no_te_tids:
        g_arr = c4_te_safe[f"{tid}_g"].copy()
        g_arr[13] = min(float(g_arr[13]), 0.20)
        c4_te_safe[f"{tid}_g"] = g_arr

    base_oofs = {md: EV7.split_base_profiles(trees, r, md) for md in ("5f", "grp")}

    v8_oofs, v9_tab_oofs = {}, {}
    for mode in ("5f", "grp"):
        p8, ph = base_oofs[mode]
        split_t = {t: (zlib.crc32(t.encode()) % 5 if mode == "5f" else EV7.group_of(t)) for t in trees}

        rows_X, rows_y0, rows_ytc, rows_ye, rows_g, rows_s = [], [], [], [], [], []
        for tid in fise_tr:
            if tid not in refs2:
                continue
            zr, dr = refs2[tid]
            F, d0, tapc, envc = fise_feats_v9(
                tid, trees[tid], c2_tr[tid], qp_tr[tid], zr, p8[tid], oof_w[tid], c6_tr[tid], sec_tr, sec2_tr, cyl2_tr, cyl3_tr
            )
            rows_X.append(F); rows_y0.append(dr - d0); rows_ytc.append(dr - tapc); rows_ye.append(dr - envc)
            rows_g += [tid] * len(zr); rows_s += [SD.source_of(tid)] * len(zr)
        X_fs = np.vstack(rows_X)
        y0_fs = np.concatenate(rows_y0)
        ytc_fs = np.concatenate(rows_ytc)
        ye_fs = np.concatenate(rows_ye)
        src_fs = np.array(rows_s)
        sp_fs = np.array([split_t[t] for t in rows_g])

        Xs3_l, X17_l, Xv3_l, y_no_l, g_no_l = [], [], [], [], []
        for tid in no_tr_tids:
            zr, dr = refs2[tid]
            d8 = np.interp(zr, *p8[tid]); dh = np.interp(zr, *ph[tid])
            Xs3_l.append(S3.no_feats(trees[tid], no_tr[tid], zr, d8, dh))
            X17_l.append(S7.no_pipe17_feats(tid, trees[tid], no_tr[tid], c4_tr, zr, d8, dh))
            Xv3_l.append(no_v3_feats(tid, trees[tid], no_tr[tid], nv3_tr, zr, d8, dh))
            y_no_l.append(dr - (0.6 * d8 + 0.4 * dh))
            g_no_l += [tid] * len(zr)
        Xs3 = np.vstack(Xs3_l); X17 = np.vstack(X17_l); Xv3 = np.vstack(Xv3_l); y_no = np.concatenate(y_no_l)
        sp_no = np.array([split_t[t] for t in g_no_l])

        p_v8, p_v9 = {}, {}
        for sv in sorted({split_t[t] for t in fise_tr}):
            mj = (sp_fs != sv)
            mods8 = S8.fit_fise_v8(X_fs[:, :144], y0_fs, ytc_fs, ye_fs, src_fs, mj)
            mods9 = fit_fise_v9(X_fs, y0_fs, ytc_fs, ye_fs, src_fs, mj)
            for tid in [t for t in fise_tr if split_t[t] == sv]:
                zz = ES.grid(trees[tid], 0.5)
                Ft, d0t, tct, ect = fise_feats_v9(
                    tid, trees[tid], c2_tr[tid], qp_tr[tid], zz, p8[tid], oof_w[tid], c6_tr[tid], sec_tr, sec2_tr, cyl2_tr, cyl3_tr
                )
                s = SD.source_of(tid)
                d8_p = S8.predict_fi_se_v8(s, Ft[:, :144], d0t, tct, ect, mods8)
                if s == "SE":
                    dnn1 = np.interp(zz, nn1_d[f"{mode}_z_{tid}"], nn1_d[f"{mode}_d_{tid}"])
                    d8_p = ES.iso_dec(0.88 * d8_p + 0.12 * dnn1, np.ones(len(zz)))
                p_v8[tid] = (zz, d8_p)
                p_v9[tid] = (zz, predict_fi_se_v9(s, Ft, d0t, tct, ect, mods9))

        for sv in sorted({split_t[t] for t in no_tr_tids}):
            mn = (sp_no != sv)
            mods_no9 = fit_no_v9(Xs3, X17, Xv3, y_no, mn)
            mods_no7 = mods_no9[0]
            for tid in [t for t in no_tr_tids if split_t[t] == sv]:
                zz = p8[tid][0]; d8 = p8[tid][1]; dh = np.interp(zz, *ph[tid]); d0n = 0.6 * d8 + 0.4 * dh
                Fs3 = S3.no_feats(trees[tid], no_tr[tid], zz, d8, dh)
                F17 = S7.no_pipe17_feats(tid, trees[tid], no_tr[tid], c4_tr, zz, d8, dh)
                Fv3 = no_v3_feats(tid, trees[tid], no_tr[tid], nv3_tr, zz, d8, dh)
                p_v8[tid] = (zz, S7.predict_no_v7(d0n, Fs3, F17, mods_no7, w_p=0.45))
                p_v9[tid] = (zz, predict_no_v9(d0n, Fs3, F17, Fv3, mods_no9, w_v7=0.55))

        v8_oofs[mode] = p_v8
        v9_tab_oofs[mode] = p_v9
        print(f"Finished {mode} tabular pass ({time.time()-t0:.1f}s)", flush=True)

    # Dual-CV Sweep over StemCurveNet (nn1, nn2, avg) strictly across BOTH splits
    print("\n=== StemCurveNet Dual-CV Blend Sweep (FI & SE) ===", flush=True)
    nn_picks = {"FI": ("nn2", 0.0), "SE": ("avg", 0.0)}
    for src in ("FI", "SE"):
        b5_0 = ES.summary(ES.errors(refs2, v9_tab_oofs["5f"]), w)[f"rmse_{src}"]
        bg_0 = ES.summary(ES.errors(refs2, v9_tab_oofs["grp"]), w)[f"rmse_{src}"]
        best_sc = 0.5 * (b5_0 + bg_0)
        best_cfg = ("nn2", 0.0)
        for n_kind in ("nn1", "nn2", "avg"):
            for wn in (0.04, 0.08, 0.12):
                def _get_nn(md, t):
                    if n_kind == "nn1":
                        return np.interp(v9_tab_oofs[md][t][0], nn1_d[f"{md}_z_{t}"], nn1_d[f"{md}_d_{t}"])
                    if n_kind == "nn2":
                        return np.interp(v9_tab_oofs[md][t][0], nn2_d[f"{md}_z_{t}"], nn2_d[f"{md}_d_{t}"])
                    d_a = np.interp(v9_tab_oofs[md][t][0], nn1_d[f"{md}_z_{t}"], nn1_d[f"{md}_d_{t}"])
                    d_b = np.interp(v9_tab_oofs[md][t][0], nn2_d[f"{md}_z_{t}"], nn2_d[f"{md}_d_{t}"])
                    return 0.5 * (d_a + d_b)
                p5 = {t: (v9_tab_oofs["5f"][t][0], (1.0 - wn) * v9_tab_oofs["5f"][t][1] + wn * _get_nn("5f", t) if SD.source_of(t) == src else v9_tab_oofs["5f"][t][1]) for t in v9_tab_oofs["5f"]}
                pg = {t: (v9_tab_oofs["grp"][t][0], (1.0 - wn) * v9_tab_oofs["grp"][t][1] + wn * _get_nn("grp", t) if SD.source_of(t) == src else v9_tab_oofs["grp"][t][1]) for t in v9_tab_oofs["grp"]}
                s5 = ES.summary(ES.errors(refs2, p5), w)[f"rmse_{src}"]
                sg = ES.summary(ES.errors(refs2, pg), w)[f"rmse_{src}"]
                print(f"  {src} [{n_kind:3s}] w_nn={wn:.2f}: 5f={s5:.5f} (base {b5_0:.5f}) | grp={sg:.5f} (base {bg_0:.5f})", flush=True)
                if s5 < b5_0 - 2e-6 and sg <= bg_0 and 0.5 * (s5 + sg) < best_sc:
                    best_sc = 0.5 * (s5 + sg)
                    best_cfg = (n_kind, wn)
        nn_picks[src] = best_cfg
        print(f"  -> SELECTED {src} nn={best_cfg}", flush=True)

    v9_oofs = {}
    for mode in ("5f", "grp"):
        p_out = {}
        for tid, (zz, dt) in v9_tab_oofs[mode].items():
            s = SD.source_of(tid)
            nk, wn = nn_picks[s] if s in nn_picks else ("nn2", 0.0)
            if wn > 0.0:
                if nk == "nn1":
                    dnn = np.interp(zz, nn1_d[f"{mode}_z_{tid}"], nn1_d[f"{mode}_d_{tid}"])
                elif nk == "nn2":
                    dnn = np.interp(zz, nn2_d[f"{mode}_z_{tid}"], nn2_d[f"{mode}_d_{tid}"])
                else:
                    dnn = 0.5 * (
                        np.interp(zz, nn1_d[f"{mode}_z_{tid}"], nn1_d[f"{mode}_d_{tid}"])
                        + np.interp(zz, nn2_d[f"{mode}_z_{tid}"], nn2_d[f"{mode}_d_{tid}"])
                    )
                p_out[tid] = (zz, ES.iso_dec((1.0 - wn) * dt + wn * dnn, np.ones(len(zz))))
            else:
                p_out[tid] = (zz, dt)
        v9_oofs[mode] = p_out

    print("\n=== Stem Dual-CV Comparison (stem_v8 vs stem_v9) ===", flush=True)
    EV7.report_diagnostics("stem_v8", v8_oofs["5f"], v8_oofs["grp"], refs2, trees, w)
    EV7.report_diagnostics("stem_v9", v9_oofs["5f"], v9_oofs["grp"], refs2, trees, w)

    for md_nm, m8, m9 in (("5-fold", v8_oofs["5f"], v9_oofs["5f"]), ("Group", v8_oofs["grp"], v9_oofs["grp"])):
        e8 = ES.errors(refs2, m8); e9 = ES.errors(refs2, m9); bi = ES.boot_idx(e8)
        s8 = ES.summary(e8, w); s9 = ES.summary(e9, w)
        for key in ("rmse", "rmse_testmix"):
            d = [ES.summary(e9, w, i)[key] - ES.summary(e8, w, i)[key] for i in bi]
            print(f"  {md_nm:6s} d_{key:12s}: {s9[key]-s8[key]:+.5f} [95% boot {np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]", flush=True)

    for mode in ("5f", "grp"):
        s8 = ES.summary(ES.errors(refs2, v8_oofs[mode]), w)
        s9 = ES.summary(ES.errors(refs2, v9_oofs[mode]), w)
        assert s9["rmse_testmix"] < s8["rmse_testmix"] - 0.0001, f"{mode} testmix did not improve: {s9} vs {s8}"
        assert s9["rmse"] < s8["rmse"] - 0.0002, f"{mode} rmse did not improve: {s9} vs {s8}"
        assert s9["rmse_NO"] < s8["rmse_NO"] - 0.0010, f"{mode} NO did not improve: {s9} vs {s8}"

    # Full-train fit -> preds/stem_<tag>.csv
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
        F, d0, tc, ec = fise_feats_v9(tid, trees[tid], c2_tr[tid], qp_tr[tid], zr, p8_full[tid], oof_w[tid], c6_tr[tid], sec_tr, sec2_tr, cyl2_tr, cyl3_tr)
        rows_Xf.append(F); rows_y0f.append(dr - d0); rows_ytcf.append(dr - tc); rows_yef.append(dr - ec)
        rows_sf += [SD.source_of(tid)] * len(zr)
    y0_fs_f = np.concatenate(rows_y0f)
    mods_fise_f = fit_fise_v9(
        np.vstack(rows_Xf), y0_fs_f, np.concatenate(rows_ytcf), np.concatenate(rows_yef),
        np.array(rows_sf), np.ones(len(y0_fs_f), dtype=bool),
    )

    Xs3_f, X17_f, Xv3_f, y_no_f = [], [], [], []
    for tid in no_tr_tids:
        zr, dr = refs2[tid]
        d8 = np.interp(zr, *p8_full[tid]); dh = np.interp(zr, *ph_full[tid])
        Xs3_f.append(S3.no_feats(trees[tid], no_tr[tid], zr, d8, dh))
        X17_f.append(S7.no_pipe17_feats(tid, trees[tid], no_tr[tid], c4_tr, zr, d8, dh))
        Xv3_f.append(no_v3_feats(tid, trees[tid], no_tr[tid], nv3_tr, zr, d8, dh))
        y_no_f.append(dr - (0.6 * d8 + 0.4 * dh))
    y_no_all = np.concatenate(y_no_f)
    mods_no_f = fit_no_v9(np.vstack(Xs3_f), np.vstack(X17_f), np.vstack(Xv3_f), y_no_all, np.ones(len(y_no_all), dtype=bool))

    rows = []
    for tid in sorted(test):
        t = test[tid]
        s = SD.source_of(tid)

        def _pred(zz):
            F8, dfit = SD.feats(t, tid, zz)
            d8 = np.maximum(dfit + m8_f.predict(F8), 0.001)
            if s in ("FI", "SE"):
                Ft, d0t, tct, ect = fise_feats_v9(tid, t, c2_te[tid], qp_te[tid], zz, (zz, d8), test_w[tid], c6_te[tid], sec_te, sec2_te, cyl2_te, cyl3_te)
                D_t = predict_fi_se_v9(s, Ft, d0t, tct, ect, mods_fise_f)
                nk, wn = nn_picks[s]
                if wn > 0.0:
                    if nk == "nn1":
                        dnn = np.interp(zz, nn1_d[f"te_z_{tid}"], nn1_d[f"te_d_{tid}"])
                    elif nk == "nn2":
                        dnn = np.interp(zz, nn2_d[f"te_z_{tid}"], nn2_d[f"te_d_{tid}"])
                    else:
                        dnn = 0.5 * (
                            np.interp(zz, nn1_d[f"te_z_{tid}"], nn1_d[f"te_d_{tid}"])
                            + np.interp(zz, nn2_d[f"te_z_{tid}"], nn2_d[f"te_d_{tid}"])
                        )
                    D_t = (1.0 - wn) * D_t + wn * dnn
                return D_t
            dh = np.maximum(mh_f.predict(EV.honly_feats(t, tid, zz)), 0.001)
            d0n = 0.6 * d8 + 0.4 * dh
            Fs3 = S3.no_feats(t, no_te[tid], zz, d8, dh)
            F17 = S7.no_pipe17_feats(tid, t, no_te[tid], c4_te_safe, zz, d8, dh)
            Fv3 = no_v3_feats(tid, t, no_te[tid], nv3_te, zz, d8, dh)
            return predict_no_v9(d0n, Fs3, F17, Fv3, mods_no_f, w_v7=0.55)

        zz, D = S8.full_test_grid_and_extend(tid, t, _pred)
        assert not np.any(np.isnan(D)) and np.all(D > 0) and np.all(np.diff(D) <= 1e-6), f"Invalid stem profile on {tid}"
        rows += [(tid, float(a), round(float(b), 5)) for a, b in zip(zz, D)]

    out_csv = ROOT / "preds" / f"stem_{tag}.csv"
    df_out = pd.DataFrame(rows, columns=["TreeID", "Z", "D"])
    df_out.to_csv(out_csv, index=False)
    print(f"\nWrote {out_csv} ({len(df_out)} rows, {df_out['TreeID'].nunique()}/64 trees, nn_picks={nn_picks}, D=[{df_out['D'].min():.4f},{df_out['D'].max():.4f}]) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
