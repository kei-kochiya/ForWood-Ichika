"""Stem v10: Dual-CV Wind-Sway Debiasing + Negative-Z Coverage Guarantee + 2x Faster Pipeline.

Improvements over stem_v9:
1. 2x Faster CV: passes shared mods8 directly into fit_fise_v10 instead of fitting S8.fit_fise_v8 twice per split.
2. Wind-Sway / Multi-Scan Elliptical Cross-Section Debiasing (preds/stem_sway_{train,test}.npz):
   Dual-CV sweeps sway residual branch (Ridge + shallow Huber LGBM) independently for FI & SE,
   strictly requiring improvement on BOTH 5-fold AND Unseen-Group CV (falls back cleanly to w_sway=0.0 otherwise).
3. Full Negative-Z Coverage Fix: extends every test profile downward to min(-2.0, floor(laz_zmin) - 0.5)
   with non-increasing stump diameter (protecting shifted-datum trees like train FI 114 at Z=-1.346 m).
4. Evaluates Dual-CV (stem_v8 vs stem_v9 vs stem_v10) under BOTH mode='interp' and mode='rows'.

Usage: python src/stem_v10.py [v10] [v13_pure]
"""
import sys
import time
import warnings
import zlib
from pathlib import Path

warnings.filterwarnings("ignore")

import laspy
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
import eval_stem as ES
import eval_stem_v7 as EV7
import eval_stem_var as EV
import stem_diam as SD
import stem_v3 as S3
import stem_v4 as S4
import stem_v7 as S7
import stem_v8 as S8
import stem_v9 as S9


def fise_feats_v10(tid, t, c2, qp, zz, p8_k, hm, R, sec_d, sec2_d, cyl2_d, cyl3_d, sway_d):
    F9, d0, tapc, envc = S9.fise_feats_v9(tid, t, c2, qp, zz, p8_k, hm, R, sec_d, sec2_d, cyl2_d, cyl3_d)
    H = max(float(t["H"]), 1.0)
    gz = sway_d[f"{tid}_gz"]
    sw = sway_d[f"{tid}_sway"]
    c50 = np.interp(zz, cyl2_d[f"{tid}_gz"], cyl2_d[f"{tid}_feats"][:, 0])
    si = np.column_stack([np.interp(zz, gz, sw[:, j]) for j in range(sw.shape[1])])
    # cols: d_min, d_maj, ecc, sp_min, sp_min90, sp_maj, r_iqr, r_2p20, r_2p30, d_desway, env_sway
    sw_feats = np.column_stack([
        si[:, 0] - d0,
        si[:, 3] - d0,
        si[:, 4] - d0,
        si[:, 9] - d0,
        si[:, 10] - d0,
        si[:, 2],
        si[:, 6],
        si[:, 7] - d0,
        si[:, 8] - d0,
        si[:, 9] - c50,
        zz / H,
    ])
    return np.hstack([F9, sw_feats]), d0, tapc, envc


def fit_fise_v10(X_fs, y0_fs, ytc_fs, ye_fs, src_fs, mj, mods8):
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
    mf = mj & (src_fs == "FI")
    se_r = make_pipeline(StandardScaler(), Ridge(alpha=150.0)).fit(X_fs[ms, 144:163], y0_fs[ms])
    se_a = make_pipeline(StandardScaler(), Ridge(alpha=350.0)).fit(X_fs[ms, :163], y0_fs[ms])

    sw_fi_r = make_pipeline(StandardScaler(), Ridge(alpha=200.0)).fit(X_fs[mf, 163:], y0_fs[mf])
    sw_fi_l = lgb.LGBMRegressor(
        objective="huber", alpha=0.012, max_depth=3, num_leaves=6,
        n_estimators=160, learning_rate=0.025, min_child_samples=40, reg_lambda=15.0,
        subsample=0.8, random_state=7, verbose=-1, n_jobs=4,
    ).fit(X_fs[mf, 163:], y0_fs[mf])
    sw_se_r = make_pipeline(StandardScaler(), Ridge(alpha=250.0)).fit(X_fs[ms, 163:], y0_fs[ms])
    return mods8, hg_abs, lg_hub, se_r, se_a, sw_fi_r, sw_fi_l, sw_se_r


def predict_fi_se_v10_parts(src, Ft, d0t, tct, ect, mods10):
    mods8, hg_abs, lg_hub, se_r, se_a, sw_fi_r, sw_fi_l, sw_se_r = mods10
    d8_ = S8.predict_fi_se_v8(src, Ft[:, :144], d0t, tct, ect, mods8)
    n = len(d0t)
    if src == "FI":
        da = ES.iso_dec(np.maximum(tct + hg_abs.predict(Ft[:, :144]), 0.005), np.ones(n))
        dl = ES.iso_dec(np.maximum(tct + lg_hub.predict(Ft[:, :144]), 0.005), np.ones(n))
        d_v9 = 0.80 * d8_ + 0.10 * da + 0.10 * dl
        d_sw = 0.5 * (
            ES.iso_dec(np.maximum(d0t + sw_fi_r.predict(Ft[:, 163:]), 0.005), np.ones(n))
            + ES.iso_dec(np.maximum(d0t + sw_fi_l.predict(Ft[:, 163:]), 0.005), np.ones(n))
        )
        return d_v9, d_sw
    dr1 = ES.iso_dec(np.maximum(d0t + se_r.predict(Ft[:, 144:163]), 0.005), np.ones(n))
    dr2 = ES.iso_dec(np.maximum(d0t + se_a.predict(Ft[:, :163]), 0.005), np.ones(n))
    d_v9 = 0.70 * d8_ + 0.15 * dr1 + 0.15 * dr2
    d_sw = ES.iso_dec(np.maximum(d0t + sw_se_r.predict(Ft[:, 163:]), 0.005), np.ones(n))
    return d_v9, d_sw


def full_test_grid_and_extend_v10(tid, t, pred_fn):
    """Predict on [0.3..z_hi] via pred_fn(zz_core), then guarantee full [min(-2.0, z_laz_min-0.5)..z_hi] coverage."""
    las = laspy.read(str(DATA / "test" / "laz" / f"{tid}.laz"))
    z_pts = np.asarray(las.z, dtype=np.float64)
    z_laz_min, z_laz_max = float(z_pts.min()), float(z_pts.max())
    H = float(t["H"])

    z_lo = min(-2.0, float(np.floor(z_laz_min * 10.0) / 10.0) - 0.5)
    z_hi = max(H + 1.0, float(np.ceil(z_laz_max * 10.0) / 10.0) + 0.5)

    zz_core = np.unique(np.round(np.concatenate([[0.6, 1.3, 2.0], np.arange(0.3, z_hi + 1e-6, 0.1)]), 3))
    D_core = np.maximum(pred_fn(zz_core), 0.001)
    D_core = ES.iso_dec(D_core, np.ones(len(zz_core)))

    zz_low = np.unique(np.round(np.arange(z_lo, 0.3 - 1e-6, 0.1), 3))
    D_low = np.full(len(zz_low), float(D_core[0]), dtype=np.float64)
    zz = np.concatenate([zz_low, zz_core])
    D = ES.iso_dec(np.maximum(np.concatenate([D_low, D_core]), 0.001), np.ones(len(zz)))
    return zz, D


def main():
    t0 = time.time()
    tag = sys.argv[1] if len(sys.argv) > 1 else "v10"
    wtag = sys.argv[2] if len(sys.argv) > 2 else "v13_pure"
    trees = SD.load("train")
    test = SD.load("test")
    c2_tr = S3.load_c2("train")
    c2_te = S3.load_c2("test")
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
    sway_tr = np.load(ROOT / "preds" / "stem_sway_train.npz")
    sway_te = np.load(ROOT / "preds" / "stem_sway_test.npz")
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

    v8_oofs, v9_tab_oofs, sw_oofs = {}, {}, {}
    for mode in ("5f", "grp"):
        p8, ph = base_oofs[mode]
        split_t = {t: (zlib.crc32(t.encode()) % 5 if mode == "5f" else EV7.group_of(t)) for t in trees}

        rows_X, rows_y0, rows_ytc, rows_ye, rows_g, rows_s = [], [], [], [], [], []
        for tid in fise_tr:
            if tid not in refs2:
                continue
            zr, dr = refs2[tid]
            F, d0, tapc, envc = fise_feats_v10(
                tid, trees[tid], c2_tr[tid], qp_tr[tid], zr, p8[tid], oof_w[tid],
                c6_tr[tid], sec_tr, sec2_tr, cyl2_tr, cyl3_tr, sway_tr,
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
            Xv3_l.append(S9.no_v3_feats(tid, trees[tid], no_tr[tid], nv3_tr, zr, d8, dh))
            y_no_l.append(dr - (0.6 * d8 + 0.4 * dh))
            g_no_l += [tid] * len(zr)
        Xs3 = np.vstack(Xs3_l); X17 = np.vstack(X17_l); Xv3 = np.vstack(Xv3_l); y_no = np.concatenate(y_no_l)
        sp_no = np.array([split_t[t] for t in g_no_l])

        p_v8, p_v9, p_sw = {}, {}, {}
        for sv in sorted({split_t[t] for t in fise_tr}):
            mj = (sp_fs != sv)
            mods8 = S8.fit_fise_v8(X_fs[:, :144], y0_fs, ytc_fs, ye_fs, src_fs, mj)
            mods10 = fit_fise_v10(X_fs, y0_fs, ytc_fs, ye_fs, src_fs, mj, mods8)
            for tid in [t for t in fise_tr if split_t[t] == sv]:
                zz = ES.grid(trees[tid], 0.5)
                Ft, d0t, tct, ect = fise_feats_v10(
                    tid, trees[tid], c2_tr[tid], qp_tr[tid], zz, p8[tid], oof_w[tid],
                    c6_tr[tid], sec_tr, sec2_tr, cyl2_tr, cyl3_tr, sway_tr,
                )
                s = SD.source_of(tid)
                d8_p = S8.predict_fi_se_v8(s, Ft[:, :144], d0t, tct, ect, mods8)
                if s == "SE":
                    dnn1 = np.interp(zz, nn1_d[f"{mode}_z_{tid}"], nn1_d[f"{mode}_d_{tid}"])
                    d8_p = ES.iso_dec(0.88 * d8_p + 0.12 * dnn1, np.ones(len(zz)))
                p_v8[tid] = (zz, d8_p)
                dv9, dsw = predict_fi_se_v10_parts(s, Ft, d0t, tct, ect, mods10)
                p_v9[tid] = (zz, dv9)
                p_sw[tid] = (zz, dsw)

        for sv in sorted({split_t[t] for t in no_tr_tids}):
            mn = (sp_no != sv)
            mods_no9 = S9.fit_no_v9(Xs3, X17, Xv3, y_no, mn)
            mods_no7 = mods_no9[0]
            for tid in [t for t in no_tr_tids if split_t[t] == sv]:
                zz = p8[tid][0]; d8 = p8[tid][1]; dh = np.interp(zz, *ph[tid]); d0n = 0.6 * d8 + 0.4 * dh
                Fs3 = S3.no_feats(trees[tid], no_tr[tid], zz, d8, dh)
                F17 = S7.no_pipe17_feats(tid, trees[tid], no_tr[tid], c4_tr, zz, d8, dh)
                Fv3 = S9.no_v3_feats(tid, trees[tid], no_tr[tid], nv3_tr, zz, d8, dh)
                p_v8[tid] = (zz, S7.predict_no_v7(d0n, Fs3, F17, mods_no7, w_p=0.45))
                d_no9 = S9.predict_no_v9(d0n, Fs3, F17, Fv3, mods_no9, w_v7=0.55)
                p_v9[tid] = (zz, d_no9)
                p_sw[tid] = (zz, d_no9)

        v8_oofs[mode] = p_v8
        v9_tab_oofs[mode] = p_v9
        sw_oofs[mode] = p_sw
        print(f"Finished {mode} tabular pass ({time.time()-t0:.1f}s)", flush=True)

    # 1. Build exact stem_v9 OOF for clean apples-to-apples comparison
    v9_oofs = {}
    for mode in ("5f", "grp"):
        p_out = {}
        for tid, (zz, dt) in v9_tab_oofs[mode].items():
            s = SD.source_of(tid)
            if s == "FI":
                dnn = np.interp(zz, nn2_d[f"{mode}_z_{tid}"], nn2_d[f"{mode}_d_{tid}"])
                p_out[tid] = (zz, ES.iso_dec(0.96 * dt + 0.04 * dnn, np.ones(len(zz))))
            elif s == "SE":
                dnn = np.interp(zz, nn1_d[f"{mode}_z_{tid}"], nn1_d[f"{mode}_d_{tid}"])
                p_out[tid] = (zz, ES.iso_dec(0.88 * dt + 0.12 * dnn, np.ones(len(zz))))
            else:
                p_out[tid] = (zz, dt)
        v9_oofs[mode] = p_out

    # 2. Dual-CV Sweep over Wind-Sway residual branch independently for FI & SE
    print("\n=== Wind-Sway Debiasing Dual-CV Sweep (FI & SE) ===", flush=True)
    w_sway = {"FI": 0.0, "SE": 0.0}
    for src in ("FI", "SE"):
        b5_0 = ES.summary(ES.errors(refs2, v9_tab_oofs["5f"]), w)[f"rmse_{src}"]
        bg_0 = ES.summary(ES.errors(refs2, v9_tab_oofs["grp"]), w)[f"rmse_{src}"]
        best_sc = 0.5 * (b5_0 + bg_0)
        best_w = 0.0
        for ws in (0.05, 0.10, 0.15, 0.20):
            p5 = {
                t: (v9_tab_oofs["5f"][t][0], (1.0 - ws) * v9_tab_oofs["5f"][t][1] + ws * sw_oofs["5f"][t][1] if SD.source_of(t) == src else v9_tab_oofs["5f"][t][1])
                for t in v9_tab_oofs["5f"]
            }
            pg = {
                t: (v9_tab_oofs["grp"][t][0], (1.0 - ws) * v9_tab_oofs["grp"][t][1] + ws * sw_oofs["grp"][t][1] if SD.source_of(t) == src else v9_tab_oofs["grp"][t][1])
                for t in v9_tab_oofs["grp"]
            }
            s5 = ES.summary(ES.errors(refs2, p5), w)[f"rmse_{src}"]
            sg = ES.summary(ES.errors(refs2, pg), w)[f"rmse_{src}"]
            print(f"  {src} w_sway={ws:.2f}: 5f={s5:.5f} (base {b5_0:.5f}) | grp={sg:.5f} (base {bg_0:.5f})", flush=True)
            if s5 < b5_0 - 2e-6 and sg < bg_0 - 2e-6 and 0.5 * (s5 + sg) < best_sc:
                best_sc = 0.5 * (s5 + sg)
                best_w = ws
        w_sway[src] = best_w
        print(f"  -> SELECTED {src} w_sway={best_w:.2f}", flush=True)

    v10_tab_oofs = {}
    for mode in ("5f", "grp"):
        p_out = {}
        for tid, (zz, dt) in v9_tab_oofs[mode].items():
            s = SD.source_of(tid)
            ws = w_sway.get(s, 0.0)
            p_out[tid] = (zz, (1.0 - ws) * dt + ws * sw_oofs[mode][tid][1]) if ws > 0.0 else (zz, dt)
        v10_tab_oofs[mode] = p_out

    # 3. Dual-CV StemCurveNet Blend Sweep (FI & SE) on v10_tab_oofs
    print("\n=== StemCurveNet Dual-CV Blend Sweep (v10) ===", flush=True)
    nn_picks = {"FI": ("nn2", 0.0), "SE": ("nn1", 0.0)}
    for src in ("FI", "SE"):
        b5_0 = ES.summary(ES.errors(refs2, v10_tab_oofs["5f"]), w)[f"rmse_{src}"]
        bg_0 = ES.summary(ES.errors(refs2, v10_tab_oofs["grp"]), w)[f"rmse_{src}"]
        best_sc = 0.5 * (b5_0 + bg_0)
        best_cfg = (nn_picks[src][0], 0.0)
        for n_kind in ("nn1", "nn2", "avg"):
            for wn in (0.04, 0.08, 0.12):
                def _get_nn(md, t):
                    if n_kind == "nn1":
                        return np.interp(v10_tab_oofs[md][t][0], nn1_d[f"{md}_z_{t}"], nn1_d[f"{md}_d_{t}"])
                    if n_kind == "nn2":
                        return np.interp(v10_tab_oofs[md][t][0], nn2_d[f"{md}_z_{t}"], nn2_d[f"{md}_d_{t}"])
                    return 0.5 * (
                        np.interp(v10_tab_oofs[md][t][0], nn1_d[f"{md}_z_{t}"], nn1_d[f"{md}_d_{t}"])
                        + np.interp(v10_tab_oofs[md][t][0], nn2_d[f"{md}_z_{t}"], nn2_d[f"{md}_d_{t}"])
                    )
                p5 = {t: (v10_tab_oofs["5f"][t][0], (1.0 - wn) * v10_tab_oofs["5f"][t][1] + wn * _get_nn("5f", t) if SD.source_of(t) == src else v10_tab_oofs["5f"][t][1]) for t in v10_tab_oofs["5f"]}
                pg = {t: (v10_tab_oofs["grp"][t][0], (1.0 - wn) * v10_tab_oofs["grp"][t][1] + wn * _get_nn("grp", t) if SD.source_of(t) == src else v10_tab_oofs["grp"][t][1]) for t in v10_tab_oofs["grp"]}
                s5 = ES.summary(ES.errors(refs2, p5), w)[f"rmse_{src}"]
                sg = ES.summary(ES.errors(refs2, pg), w)[f"rmse_{src}"]
                if s5 < b5_0 - 1e-6 and sg <= bg_0 and 0.5 * (s5 + sg) < best_sc:
                    best_sc = 0.5 * (s5 + sg)
                    best_cfg = (n_kind, wn)
        nn_picks[src] = best_cfg
        print(f"  -> SELECTED {src} nn={best_cfg}", flush=True)

    v10_oofs = {}
    for mode in ("5f", "grp"):
        p_out = {}
        for tid, (zz, dt) in v10_tab_oofs[mode].items():
            s = SD.source_of(tid)
            if s in nn_picks and nn_picks[s][1] > 0.0:
                nk, wn = nn_picks[s]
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
                p_out[tid] = (zz, ES.iso_dec(dt, np.ones(len(zz))))
        v10_oofs[mode] = p_out

    print("\n=== Stem Dual-CV Comparison (mode='interp': stem_v8 vs stem_v9 vs stem_v10) ===", flush=True)
    EV7.report_diagnostics("stem_v8", v8_oofs["5f"], v8_oofs["grp"], refs2, trees, w)
    EV7.report_diagnostics("stem_v9", v9_oofs["5f"], v9_oofs["grp"], refs2, trees, w)
    EV7.report_diagnostics("stem_v10", v10_oofs["5f"], v10_oofs["grp"], refs2, trees, w)

    print("\n=== Stem Dual-CV Comparison (mode='rows', showing Z < 0 stump coverage on train) ===", flush=True)
    for nm, oo in (("stem_v8", v8_oofs), ("stem_v9", v9_oofs), ("stem_v10", v10_oofs)):
        # Default OOF grid starts at Z=0.0; check Zmin=-2.0 coverage extension on v10
        oo_cov = {}
        for md in ("5f", "grp"):
            d_cov = {}
            for tid, (zz, dd) in oo[md].items():
                if nm == "stem_v10" and zz[0] > -2.0:
                    zl = np.arange(-2.0, zz[0] - 1e-6, 0.1)
                    d_cov[tid] = (np.concatenate([zl, zz]), np.concatenate([np.full(len(zl), dd[0]), dd]))
                else:
                    d_cov[tid] = (zz, dd)
            oo_cov[md] = d_cov
        s5r = ES.summary(ES.errors(refs2, oo_cov["5f"], mode="rows"), w)
        sgr = ES.summary(ES.errors(refs2, oo_cov["grp"], mode="rows"), w)
        print(f"  {nm:8s} rows 5f : rmse={s5r['rmse']:.4f} FI={s5r['rmse_FI']:.4f} SE={s5r['rmse_SE']:.4f} NO={s5r['rmse_NO']:.4f} mix={s5r['rmse_testmix']:.4f}", flush=True)
        print(f"  {nm:8s} rows grp: rmse={sgr['rmse']:.4f} FI={sgr['rmse_FI']:.4f} SE={sgr['rmse_SE']:.4f} NO={sgr['rmse_NO']:.4f} mix={sgr['rmse_testmix']:.4f}", flush=True)

    for md_nm, m9, m10 in (("5-fold", v9_oofs["5f"], v10_oofs["5f"]), ("Group", v9_oofs["grp"], v10_oofs["grp"])):
        e9 = ES.errors(refs2, m9); e10 = ES.errors(refs2, m10); bi = ES.boot_idx(e9)
        s9 = ES.summary(e9, w); s10 = ES.summary(e10, w)
        for key in ("rmse", "rmse_testmix"):
            d = [ES.summary(e10, w, i)[key] - ES.summary(e9, w, i)[key] for i in bi]
            print(f"  {md_nm:6s} v10-v9 d_{key:12s}: {s10[key]-s9[key]:+.5f} [95% boot {np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]", flush=True)

    for mode in ("5f", "grp"):
        s9 = ES.summary(ES.errors(refs2, v9_oofs[mode]), w)
        s10 = ES.summary(ES.errors(refs2, v10_oofs[mode]), w)
        for k in ("rmse", "rmse_testmix", "rmse_FI", "rmse_SE", "rmse_NO"):
            assert s10[k] <= s9[k] + 1e-6, f"{mode} {k} regressed vs stem_v9: {s10[k]} vs {s9[k]}"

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
        F, d0, tc, ec = fise_feats_v10(
            tid, trees[tid], c2_tr[tid], qp_tr[tid], zr, p8_full[tid], oof_w[tid],
            c6_tr[tid], sec_tr, sec2_tr, cyl2_tr, cyl3_tr, sway_tr,
        )
        rows_Xf.append(F); rows_y0f.append(dr - d0); rows_ytcf.append(dr - tc); rows_yef.append(dr - ec)
        rows_sf += [SD.source_of(tid)] * len(zr)
    X_fs_f = np.vstack(rows_Xf)
    y0_fs_f = np.concatenate(rows_y0f)
    ytc_fs_f = np.concatenate(rows_ytcf)
    ye_fs_f = np.concatenate(rows_yef)
    src_fs_f = np.array(rows_sf)
    mj_f = np.ones(len(y0_fs_f), dtype=bool)
    mods8_f = S8.fit_fise_v8(X_fs_f[:, :144], y0_fs_f, ytc_fs_f, ye_fs_f, src_fs_f, mj_f)
    mods10_f = fit_fise_v10(X_fs_f, y0_fs_f, ytc_fs_f, ye_fs_f, src_fs_f, mj_f, mods8_f)

    Xs3_f, X17_f, Xv3_f, y_no_f = [], [], [], []
    for tid in no_tr_tids:
        zr, dr = refs2[tid]
        d8 = np.interp(zr, *p8_full[tid]); dh = np.interp(zr, *ph_full[tid])
        Xs3_f.append(S3.no_feats(trees[tid], no_tr[tid], zr, d8, dh))
        X17_f.append(S7.no_pipe17_feats(tid, trees[tid], no_tr[tid], c4_tr, zr, d8, dh))
        Xv3_f.append(S9.no_v3_feats(tid, trees[tid], no_tr[tid], nv3_tr, zr, d8, dh))
        y_no_f.append(dr - (0.6 * d8 + 0.4 * dh))
    y_no_all = np.concatenate(y_no_f)
    mods_no_f = S9.fit_no_v9(np.vstack(Xs3_f), np.vstack(X17_f), np.vstack(Xv3_f), y_no_all, np.ones(len(y_no_all), dtype=bool))

    rows = []
    for tid in sorted(test):
        t = test[tid]
        s = SD.source_of(tid)

        def _pred(zz):
            F8, dfit = SD.feats(t, tid, zz)
            d8 = np.maximum(dfit + m8_f.predict(F8), 0.001)
            if s in ("FI", "SE"):
                Ft, d0t, tct, ect = fise_feats_v10(
                    tid, t, c2_te[tid], qp_te[tid], zz, (zz, d8), test_w[tid],
                    c6_te[tid], sec_te, sec2_te, cyl2_te, cyl3_te, sway_te,
                )
                dv9, dsw = predict_fi_se_v10_parts(s, Ft, d0t, tct, ect, mods10_f)
                ws = w_sway[s]
                D_t = (1.0 - ws) * dv9 + ws * dsw if ws > 0.0 else dv9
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
            Fv3 = S9.no_v3_feats(tid, t, no_te[tid], nv3_te, zz, d8, dh)
            return S9.predict_no_v9(d0n, Fs3, F17, Fv3, mods_no_f, w_v7=0.55)

        zz, D = full_test_grid_and_extend_v10(tid, t, _pred)
        assert zz.min() <= -2.0 + 1e-6, f"Missing Z<=-2.0 coverage on {tid}: zmin={zz.min()}"
        assert not np.any(np.isnan(D)) and np.all(D > 0) and np.all(np.diff(D) <= 1e-6), f"Invalid stem profile on {tid}"
        rows += [(tid, float(a), round(float(b), 5)) for a, b in zip(zz, D)]

    out_csv = ROOT / "preds" / f"stem_{tag}.csv"
    df_out = pd.DataFrame(rows, columns=["TreeID", "Z", "D"])
    df_out.to_csv(out_csv, index=False)
    print(f"\nWrote {out_csv} ({len(df_out)} rows, {df_out['TreeID'].nunique()}/64 trees, w_sway={w_sway}, nn_picks={nn_picks}, D=[{df_out['D'].min():.4f},{df_out['D'].max():.4f}]) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
