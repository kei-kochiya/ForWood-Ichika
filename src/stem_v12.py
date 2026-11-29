"""Phase 4.3: Dual-CV Stem Profile Ensemble v12 (`stem_cyl_v5` + `wood3d` + `StemCurveNet-v4/NO` + Tip Taper).

Built cleanly on top of `stem_v11` while testing strictly under BOTH 5-fold Tree-CV and Unseen-Group CV:
  1. Adds `FI_c5` and shift-safe `SE_c5` residual predictors backed by `stem_cyl_v5` (`c50_w3d`,
     `env_w3d`, sway-invariant 18-angle calipers `d_cal_min`/`d_cal_p15`, `ecc_w3d`, `fol_clutter`,
     `wood_frac`) + `wood3d_prof` + split-matched `v15_pure` whorl heatmaps (`oof_v15_pure` / `_grp`).
  2. Sweeps `(w_c2, w_c4, w_c5)` simplex on FI, `(w_c4_se, w_c5_se)` on SE, `w_sway`, and `nn1..nn4`
     (including `StemCurveNet-v4`).
  3. Adds `NO Huber/L2` branch + `StemCurveNet-NO` sweep on `NO` (`interp` + `rows` checks).
  4. Applies smooth `0.5 m` tip taper `D(H) -> 0.005 m` above `H` with strict monotonicity and `.laz` bounds.
  5. Strict Dual-CV Gate vs reconstructed `stem_v11` baseline AND train-vs-test drift < 2.5 mm.

Usage:
  e:\\coda\\.venv\\Scripts\\python.exe src/stem_v12.py v12 v15_pure
"""
import os

os.environ["PYTHONWARNINGS"] = "ignore"

import json
import shutil
import sys
import time
import zlib
from pathlib import Path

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
import stem_diam as SD
import stem_v10 as S10
import stem_v11 as S11
import stem_v3 as S3
import stem_v4 as S4
import stem_v7 as S7
import stem_v8 as S8
import stem_v9 as S9

KEEP_FI_C5 = slice(0, None)


def _load_opt_npz(path: Path):
    return dict(np.load(path, allow_pickle=True)) if path.exists() else None


def _whorl_ctx(hm: np.ndarray, zb_h: np.ndarray, zz: np.ndarray) -> np.ndarray:
    wz = np.interp(zz, zb_h, np.asarray(hm, dtype=np.float64))
    n_h = len(hm)
    loc_max = np.empty(len(zz), dtype=np.float64)
    for idx_z, z in enumerate(zz):
        lo = min(max(0, int(np.searchsorted(zb_h, z - 0.15))), n_h)
        hi = min(max(lo, int(np.searchsorted(zb_h, z + 0.15)) + 1), n_h)
        loc_max[idx_z] = float(hm[lo:hi].max()) if hi > lo else float(wz[idx_z])
    return np.column_stack([wz, loc_max]).astype(np.float64)


def fise_c5_feats(tid, t, cyl4_d, cyl5_d, w3d_d, zz, tct, ect, hm, zb_h):
    H = max(float(t["H"]), 1.0)
    zr = zz / H
    rem = np.clip(1.0 - zr, 0.0, None)

    gz4 = cyl4_d[f"{tid}_gz"].astype(np.float64)
    f4 = cyl4_d[f"{tid}_feats"].astype(np.float64)
    c4_c50 = np.interp(zz, gz4, f4[:, 0])
    c4_env = np.interp(zz, gz4, f4[:, 9])

    gz5 = cyl5_d[f"{tid}_gz"].astype(np.float64)
    f5 = cyl5_d[f"{tid}_v5_f"].astype(np.float64)
    v5_g = np.column_stack([np.interp(zz, gz5, f5[:, j]) for j in range(f5.shape[1])])
    c50_w3, q35_w3, q20_w3, cal_min, cal_p15, cal_med, ecc_w3, pca_min, wfrac, fclut, azw, resw, env_w3, env_cal = [
        v5_g[:, j] for j in range(14)
    ]

    w_zb = w3d_d[f"{tid}_zb"].astype(np.float64)
    w_W = w3d_d[f"{tid}_W"].astype(np.float64)
    w_g = np.column_stack([np.interp(zz, w_zb, w_W[:, c]) for c in (0, 1, 2, 5, 8, 10, 11)])
    wh_g = _whorl_ctx(hm, zb_h, zz)

    dbh_w3 = float(np.interp(1.3, gz5, f5[:, 12]))
    dbh_cal = float(np.interp(1.3, gz5, f5[:, 4]))
    med_ecc = float(np.median(f5[:, 6]))
    m_up = (gz5 / H) >= 0.50
    up_clut = float(np.median(f5[m_up, 9])) if m_up.any() else float(np.median(f5[:, 9]))

    # Shift-safe geometry columns (indices 0..31, zero raw H or raw z)
    rel_safe = np.column_stack([
        c50_w3, q35_w3, q20_w3, cal_min, cal_p15, cal_med, ecc_w3, pca_min,
        wfrac, fclut, azw, resw, env_w3, env_cal,
        c50_w3 - cal_min, c50_w3 - cal_p15, env_w3 - env_cal,
        c50_w3 - c4_c50, env_w3 - c4_env, env_w3 - ect, c50_w3 - tct,
        cal_p15 / np.maximum(c50_w3, 0.01),
        fclut * ecc_w3, (c50_w3 - cal_p15) * zr,
        zr, rem, rem ** 0.72,
        np.full(len(zz), dbh_w3), np.full(len(zz), dbh_cal),
        np.full(len(zz), med_ecc), np.full(len(zz), up_clut),
        np.clip(c50_w3 / max(dbh_w3, 0.02), 0.0, 2.0),
    ])
    n_safe = rel_safe.shape[1]
    X_full = np.column_stack([
        rel_safe, w_g, wh_g,
        zz, np.full(len(zz), H), np.clip(H - zz, 0.0, None),
    ]).astype(np.float64)
    return X_full, n_safe, c50_w3, cal_p15, env_w3


def fit_fise_c5(X_full, n_safe, y_c50, y_env, y_cal, src_arr, mj):
    mf = mj & (src_arr == "FI")
    ms = mj & (src_arr == "SE")

    # FI: multi-loss ensemble on full c5+wood3d+whorl features
    Xf = X_full[mf]
    fi_c50_m = (
        make_pipeline(StandardScaler(), Ridge(alpha=60.0)).fit(Xf, y_c50[mf]),
        HistGradientBoostingRegressor(max_iter=200, learning_rate=0.03, max_leaf_nodes=12, min_samples_leaf=35, l2_regularization=20.0, random_state=11).fit(Xf, y_c50[mf]),
        lgb.LGBMRegressor(n_estimators=220, learning_rate=0.025, num_leaves=12, min_child_samples=35, subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=25.0, random_state=12, n_jobs=6, verbose=-1).fit(Xf, y_c50[mf]),
        lgb.LGBMRegressor(objective="huber", alpha=0.012, n_estimators=220, learning_rate=0.025, num_leaves=12, min_child_samples=35, subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=25.0, random_state=13, n_jobs=6, verbose=-1).fit(Xf, y_c50[mf]),
    )
    fi_env_m = (
        make_pipeline(StandardScaler(), Ridge(alpha=60.0)).fit(Xf, y_env[mf]),
        lgb.LGBMRegressor(objective="huber", alpha=0.012, n_estimators=220, learning_rate=0.025, num_leaves=12, min_child_samples=35, subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=25.0, random_state=14, n_jobs=6, verbose=-1).fit(Xf, y_env[mf]),
    )

    # SE: strictly shift-safe columns (:n_safe + wood3d/whorl without raw H or z) -> exclude final 3 H/z cols
    Xs = np.column_stack([X_full[ms, :n_safe], X_full[ms, n_safe : -3]])
    se_cal_m = (
        make_pipeline(StandardScaler(), Ridge(alpha=40.0)).fit(Xs, y_cal[ms]),
        make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(Xs, y_cal[ms]),
    )
    se_env_m = (
        make_pipeline(StandardScaler(), Ridge(alpha=40.0)).fit(Xs, y_env[ms]),
        make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(Xs, y_env[ms]),
    )
    return dict(n_safe=n_safe, fi_c50=fi_c50_m, fi_env=fi_env_m, se_cal=se_cal_m, se_env=se_env_m)


def predict_fise_c5(src, X_full, c50_w3, cal_p15, env_w3, mods_c5):
    ns = mods_c5["n_safe"]
    if src == "FI":
        r_c50 = np.mean([m.predict(X_full) for m in mods_c5["fi_c50"]], axis=0)
        r_env = np.mean([m.predict(X_full) for m in mods_c5["fi_env"]], axis=0)
        return np.maximum(0.55 * (c50_w3 + r_c50) + 0.45 * (env_w3 + r_env), 0.005)
    Xs = np.column_stack([X_full[:, :ns], X_full[:, ns : -3]])
    r_cal = np.mean([m.predict(Xs) for m in mods_c5["se_cal"]], axis=0)
    r_env = np.mean([m.predict(Xs) for m in mods_c5["se_env"]], axis=0)
    return np.maximum(0.55 * (cal_p15 + r_cal) + 0.45 * (env_w3 + r_env), 0.005)


def fit_no_huber(X_nh, y_nh, mask):
    Xt, yt = X_nh[mask], y_nh[mask]
    return (
        lgb.LGBMRegressor(
            objective="huber", alpha=0.02, n_estimators=220, learning_rate=0.025,
            num_leaves=10, min_child_samples=35, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.5, reg_lambda=25.0, random_state=7, n_jobs=6, verbose=-1,
        ).fit(Xt, yt),
        HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=200, learning_rate=0.03,
            max_leaf_nodes=12, min_samples_leaf=30, l2_regularization=20.0, random_state=7,
        ).fit(Xt, yt),
        make_pipeline(StandardScaler(), Ridge(alpha=40.0)).fit(Xt, yt),
    )


def predict_no_huber(dh, X_nh, mods_nh):
    res = 0.40 * mods_nh[0].predict(X_nh) + 0.35 * mods_nh[1].predict(X_nh) + 0.25 * mods_nh[2].predict(X_nh)
    return np.maximum(dh + res, 0.005)


def _interp_nn4(zz, key_prefix, tid, n_kind, nn1_d, nn2_d, nn3_d, nn4_d):
    if n_kind == "nn4":
        return np.interp(zz, nn4_d[f"{key_prefix}_z_{tid}"], nn4_d[f"{key_prefix}_d_{tid}"])
    if n_kind == "avg34":
        return 0.5 * (
            np.interp(zz, nn3_d[f"{key_prefix}_z_{tid}"], nn3_d[f"{key_prefix}_d_{tid}"])
            + np.interp(zz, nn4_d[f"{key_prefix}_z_{tid}"], nn4_d[f"{key_prefix}_d_{tid}"])
        )
    if n_kind == "mix34_70":
        return (
            0.30 * np.interp(zz, nn3_d[f"{key_prefix}_z_{tid}"], nn3_d[f"{key_prefix}_d_{tid}"])
            + 0.70 * np.interp(zz, nn4_d[f"{key_prefix}_z_{tid}"], nn4_d[f"{key_prefix}_d_{tid}"])
        )
    return S11._interp_nn(zz, key_prefix, tid, n_kind, nn1_d, nn2_d, nn3_d)


def full_test_grid_and_extend_v12(tid, t, pred_fn):
    """Predict on [0.3 .. H], smooth 0.5m linear tip taper D(H)->0.005m above H, cover [min(-2, zmin)..zmax]."""
    las = laspy.read(str(DATA / "test" / "laz" / f"{tid}.laz"))
    z_pts = np.asarray(las.z, dtype=np.float64)
    z_laz_min, z_laz_max = float(z_pts.min()), float(z_pts.max())
    H = float(t["H"])

    z_lo = min(-2.0, float(np.floor(z_laz_min * 10.0) / 10.0) - 0.5)
    z_hi = max(H + 1.0, float(np.ceil(z_laz_max * 10.0) / 10.0) + 0.5)

    zz_core = np.unique(np.round(np.concatenate([[0.6, 1.3, 2.0], np.arange(0.3, z_hi + 1e-6, 0.1)]), 3))
    zz_in = zz_core[zz_core <= H + 1e-6]
    if len(zz_in) == 0:
        zz_in = np.array([min(0.3, H)], dtype=np.float64)
    D_in = ES.iso_dec(np.maximum(pred_fn(zz_in), 0.005), np.ones(len(zz_in)))

    zz_low = np.unique(np.round(np.arange(z_lo, 0.3 - 1e-6, 0.1), 3))
    D_low = np.full(len(zz_low), float(D_in[0]), dtype=np.float64)

    zz_hi_part = zz_core[zz_core > zz_in[-1] + 1e-6]
    d_H = float(D_in[-1])
    t_frac = np.clip((zz_hi_part - H) / 0.5, 0.0, 1.0)
    D_hi = np.maximum(d_H * (1.0 - t_frac) + 0.005 * t_frac, 0.005)

    zz = np.concatenate([zz_low, zz_in, zz_hi_part])
    D = ES.iso_dec(np.maximum(np.concatenate([D_low, D_in, D_hi]), 0.005), np.ones(len(zz)))
    return zz, D, z_laz_min, z_laz_max


def main():
    t0 = time.time()
    tag = sys.argv[1] if len(sys.argv) > 1 else "v12"
    wtag = sys.argv[2] if len(sys.argv) > 2 else "v15_pure"

    trees = SD.load("train")
    test = SD.load("test")
    c2_tr = S3.load_c2("train")
    c2_te = S3.load_c2("test")
    refs2, r = ES.read_refs(ES.V2)
    w = ES.test_weights(trees, refs2, test)

    tids_tr = sorted(set(r.TreeID) & set(trees))
    fise_tr = sorted(t for t in tids_tr if SD.source_of(t) in ("FI", "SE") and t in refs2)
    fise_te = sorted(t for t in test if SD.source_of(t) in ("FI", "SE"))
    no_tr_tids = sorted(t for t in tids_tr if SD.source_of(t) == "NO" and t in refs2)
    no_te_tids = sorted(t for t in test if SD.source_of(t) == "NO")

    qp_tr = S3.extract_fise_qprof("train", fise_tr, c2_tr)
    qp_te = S3.extract_fise_qprof("test", fise_te, c2_te)
    c6_tr = S4.load_c6_rings("train", fise_tr)
    c6_te = S4.load_c6_rings("test", fise_te)

    load_d = lambda p: dict(np.load(p, allow_pickle=True))
    sec_tr = load_d(ROOT / "preds" / "fise_sec_train.npz")
    sec_te = load_d(ROOT / "preds" / "fise_sec_test.npz")
    sec2_tr = load_d(ROOT / "preds" / "fise_sec_v2_train.npz")
    sec2_te = load_d(ROOT / "preds" / "fise_sec_v2_test.npz")
    cyl2_tr = load_d(ROOT / "preds" / "stem_cyl_v2_train.npz")
    cyl2_te = load_d(ROOT / "preds" / "stem_cyl_v2_test.npz")
    cyl3_tr = load_d(ROOT / "preds" / "stem_cyl_v3_train.npz")
    cyl4_tr = load_d(ROOT / "preds" / "stem_cyl_v4_train.npz")
    cyl4_te = load_d(ROOT / "preds" / "stem_cyl_v4_test.npz")
    cyl5_tr = load_d(ROOT / "preds" / "stem_cyl_v5_train.npz")
    cyl5_te = load_d(ROOT / "preds" / "stem_cyl_v5_test.npz")
    w3_tr = load_d(ROOT / "preds" / "wood3d_prof_train.npz")
    w3_te = load_d(ROOT / "preds" / "wood3d_prof_test.npz")
    sway_tr = load_d(ROOT / "preds" / "stem_sway_train.npz")
    sway_te = load_d(ROOT / "preds" / "stem_sway_test.npz")

    oof_w5f = load_d(ROOT / "preds" / f"oof_{wtag}.npz")
    grp_w_path = ROOT / "preds" / f"oof_{wtag}_grp.npz"
    oof_wgrp = load_d(grp_w_path) if grp_w_path.exists() else oof_w5f
    test_w = load_d(ROOT / "preds" / f"test_heat_{wtag}.npz")

    nn1_d = load_d(ROOT / "preds" / "stem_nn_fise.npz")
    nn2_d = load_d(ROOT / "preds" / "stem_nn_v2.npz")
    nn3_d = load_d(ROOT / "preds" / "stem_nn_v3.npz")
    nn4_d = load_d(ROOT / "preds" / "stem_nn_v4.npz")
    nn_no_d = load_d(ROOT / "preds" / "stem_nn_no.npz")

    no_tr = S3.extract_no_rich("train", no_tr_tids, c2_tr)
    no_te = S3.extract_no_rich("test", no_te_tids, c2_te)
    c4_tr = load_d(ROOT / "preds" / "no_stem_c4_train.npz")
    c4_te = load_d(ROOT / "preds" / "no_stem_c4_test.npz")
    nv3_tr = load_d(ROOT / "preds" / "no_stem_v3_train.npz")
    nv3_te = load_d(ROOT / "preds" / "no_stem_v3_test.npz")
    c4_te_safe = dict(c4_te)
    for tid in no_te_tids:
        g_arr = c4_te_safe[f"{tid}_g"].copy()
        g_arr[13] = min(float(g_arr[13]), 0.20)
        c4_te_safe[f"{tid}_g"] = g_arr

    zb_no_tr = {t: np.load(ROOT / "cache_no" / "train" / f"{t}.npz")["zb"] for t in no_tr_tids}
    zb_no_te = {t: np.load(ROOT / "cache_no" / "test" / f"{t}.npz")["zb"] for t in no_te_tids}

    base_oofs = {md: EV7.split_base_profiles(trees, r, md) for md in ("5f", "grp")}

    # Exact v8/v10 baselines (with cyl2 FI fold models)
    _, _, v10_tab_oofs, mods10_c2_folds = S11._run_v8_v10_baselines(
        trees, fise_tr, no_tr_tids, c2_tr, qp_tr, c6_tr, sec_tr, sec2_tr,
        cyl2_tr, cyl3_tr, sway_tr, oof_w5f, no_tr, c4_tr, nv3_tr, base_oofs,
        refs2, w, nn1_d, nn2_d, t0,
    )

    v11_parts, c5_parts, no_parts = {}, {}, {}
    mods11_folds, mods_c5_folds, mods_no9_folds, mods_nodir_folds, mods_noh_folds = {}, {}, {}, {}, {}

    for mode in ("5f", "grp"):
        p8, ph = base_oofs[mode]
        oof_w = oof_w5f if mode == "5f" else oof_wgrp
        split_t = {t: (zlib.crc32(t.encode()) % 5 if mode == "5f" else EV7.group_of(t)) for t in trees}

        rows_X, rows_y0, rows_ytc, rows_ye, rows_g, rows_s = [], [], [], [], [], []
        c5_X_l, c5_y50_l, c5_yenv_l, c5_ycal_l = [], [], [], []
        n_safe_c5 = None
        for tid in fise_tr:
            zr, dr = refs2[tid]
            F, d0, tapc, envc = S10.fise_feats_v10(
                tid, trees[tid], c2_tr[tid], qp_tr[tid], zr, p8[tid], oof_w[tid],
                c6_tr[tid], sec_tr, sec2_tr, cyl4_tr, cyl4_tr, sway_tr,
            )
            rows_X.append(F); rows_y0.append(dr - d0); rows_ytc.append(dr - tapc); rows_ye.append(dr - envc)
            rows_g += [tid] * len(zr); rows_s += [SD.source_of(tid)] * len(zr)

            Xc5, n_safe_c5, c50_w3, cal_p15, env_w3 = fise_c5_feats(
                tid, trees[tid], cyl4_tr, cyl5_tr, w3_tr, zr, tapc, envc, oof_w[tid], c2_tr[tid]["zb"]
            )
            c5_X_l.append(Xc5); c5_y50_l.append(dr - c50_w3); c5_yenv_l.append(dr - env_w3); c5_ycal_l.append(dr - cal_p15)

        X_fs = np.vstack(rows_X)
        y0_fs, ytc_fs, ye_fs = map(np.concatenate, (rows_y0, rows_ytc, rows_ye))
        X_c5 = np.vstack(c5_X_l)
        yc50, ycenv, yccal = map(np.concatenate, (c5_y50_l, c5_yenv_l, c5_ycal_l))
        src_fs = np.array(rows_s)
        sp_fs = np.array([split_t[t] for t in rows_g])

        Xs3_l, X17_l, Xv3_l, Xnd_l, Xnh_l, y_no_l, y_nd_l, g_no_l = [], [], [], [], [], [], [], []
        for tid in no_tr_tids:
            zr, dr = refs2[tid]
            d8 = np.interp(zr, *p8[tid]); dh = np.interp(zr, *ph[tid])
            Fs3 = S3.no_feats(trees[tid], no_tr[tid], zr, d8, dh)
            F17 = S7.no_pipe17_feats(tid, trees[tid], no_tr[tid], c4_tr, zr, d8, dh)
            Fv3 = S9.no_v3_feats(tid, trees[tid], no_tr[tid], nv3_tr, zr, d8, dh)
            wh_n = _whorl_ctx(oof_w[tid], zb_no_tr[tid], zr)
            Xs3_l.append(Fs3); X17_l.append(F17); Xv3_l.append(Fv3)
            Xnd_l.append(S11.no_dir_feats(F17, Fv3))
            Xnh_l.append(np.column_stack([F17, Fv3, wh_n]))
            y_no_l.append(dr - (0.6 * d8 + 0.4 * dh))
            y_nd_l.append(dr - dh)
            g_no_l += [tid] * len(zr)
        Xs3, X17, Xv3, X_nodir, X_nohub = map(np.vstack, (Xs3_l, X17_l, Xv3_l, Xnd_l, Xnh_l))
        y_no, y_nodir = np.concatenate(y_no_l), np.concatenate(y_nd_l)
        sp_no = np.array([split_t[t] for t in g_no_l])

        p_fise, p_c5, p_no = {}, {}, {}
        for sv in sorted({split_t[t] for t in fise_tr}):
            mj = sp_fs != sv
            mods11 = S11.fit_fise_v11(X_fs, y0_fs, ytc_fs, ye_fs, src_fs, mj)
            mods_c5 = fit_fise_c5(X_c5, n_safe_c5, yc50, ycenv, yccal, src_fs, mj)
            if mode == "5f":
                mods11_folds[sv] = mods11
                mods_c5_folds[sv] = mods_c5
            for tid in [t for t in fise_tr if split_t[t] == sv]:
                zz = ES.grid(trees[tid], 0.5)
                Ft, d0t, tct, ect = S10.fise_feats_v10(
                    tid, trees[tid], c2_tr[tid], qp_tr[tid], zz, p8[tid], oof_w[tid],
                    c6_tr[tid], sec_tr, sec2_tr, cyl4_tr, cyl4_tr, sway_tr,
                )
                src_t = SD.source_of(tid)
                dm, dc4, dsw = S11.predict_fi_se_v11_parts(src_t, Ft, d0t, tct, ect, mods11)
                p_fise[tid] = (zz, dm, dc4, dsw)
                Xt_c5, _, c50_t, cal_t, env_t = fise_c5_feats(
                    tid, trees[tid], cyl4_tr, cyl5_tr, w3_tr, zz, tct, ect, oof_w[tid], c2_tr[tid]["zb"]
                )
                p_c5[tid] = predict_fise_c5(src_t, Xt_c5, c50_t, cal_t, env_t, mods_c5)

        for sv in sorted({split_t[t] for t in no_tr_tids}):
            mn = sp_no != sv
            mods_no9 = S9.fit_no_v9(Xs3, X17, Xv3, y_no, mn)
            mods_nodir = S11.fit_no_dir(X_nodir, y_nodir, mn)
            mods_noh = fit_no_huber(X_nohub, y_nodir, mn)
            if mode == "5f":
                mods_no9_folds[sv] = mods_no9
                mods_nodir_folds[sv] = mods_nodir
                mods_noh_folds[sv] = mods_noh
            for tid in [t for t in no_tr_tids if split_t[t] == sv]:
                zz = p8[tid][0]; d8 = p8[tid][1]; dh = np.interp(zz, *ph[tid]); d0n = 0.6 * d8 + 0.4 * dh
                Fs3 = S3.no_feats(trees[tid], no_tr[tid], zz, d8, dh)
                F17 = S7.no_pipe17_feats(tid, trees[tid], no_tr[tid], c4_tr, zz, d8, dh)
                Fv3 = S9.no_v3_feats(tid, trees[tid], no_tr[tid], nv3_tr, zz, d8, dh)
                Fnd = S11.no_dir_feats(F17, Fv3)
                Fnh = np.column_stack([F17, Fv3, _whorl_ctx(oof_w[tid], zb_no_tr[tid], zz)])
                p_no[tid] = (
                    zz,
                    S9.predict_no_v9(d0n, Fs3, F17, Fv3, mods_no9, w_v7=0.55),
                    S11.predict_no_dir(dh, Fnd, mods_nodir),
                    predict_no_huber(dh, Fnh, mods_noh),
                )

        v11_parts[mode] = p_fise
        c5_parts[mode] = p_c5
        no_parts[mode] = p_no
        print(f"Stem v12 {mode} pass done ({time.time()-t0:.1f}s)", flush=True)

    def _assemble_v12(mode, w_fi=(1.0, 0.0, 0.0), w_se=(0.0, 0.0), w_sway=None, nn_picks=None, no_w=(0.0, 0.0, 0.0), tip_taper=False):
        w_sway = w_sway or {"FI": 0.0, "SE": 0.0}
        nn_picks = nn_picks or {"FI": ("nn3", 0.0), "SE": ("nn3", 0.0)}
        wc2_f, wc4_f, wc5_f = w_fi
        wc4_s, wc5_s = w_se
        w_dir, w_hub, w_nn_n = no_w
        out = {}
        for tid, (zz, dm, dc4, dsw) in v11_parts[mode].items():
            s = SD.source_of(tid)
            dc5 = c5_parts[mode][tid]
            if s == "FI":
                dc2 = v10_tab_oofs[mode][tid][1]
                dt = wc2_f * dc2 + wc4_f * dm + wc5_f * dc5
            else:
                w_m = max(0.0, 1.0 - wc4_s - wc5_s)
                dt = w_m * dm + wc4_s * dc4 + wc5_s * dc5
            ws = w_sway.get(s, 0.0)
            if ws > 0.0:
                dt = (1.0 - ws) * dt + ws * dsw
            nk, wn = nn_picks[s]
            if wn > 0.0:
                dnn = _interp_nn4(zz, mode, tid, nk, nn1_d, nn2_d, nn3_d, nn4_d)
                dt = (1.0 - wn) * dt + wn * dnn
            if tip_taper:
                H = float(trees[tid]["H"])
                m_above = zz > H + 1e-6
                if m_above.any():
                    d_H = float(np.interp(H, zz, dt))
                    tf = np.clip((zz[m_above] - H) / 0.5, 0.0, 1.0)
                    dt[m_above] = np.maximum(d_H * (1.0 - tf) + 0.005 * tf, 0.005)
            out[tid] = (zz, ES.iso_dec(np.maximum(dt, 0.005), np.ones(len(zz))))
        for tid, (zz, d9, ddir, dhub) in no_parts[mode].items():
            w_base = max(0.0, 1.0 - w_dir - w_hub)
            dt = w_base * d9 + w_dir * ddir + w_hub * dhub
            if w_nn_n > 0.0:
                dnn = np.interp(zz, nn_no_d[f"{mode}_z_{tid}"], nn_no_d[f"{mode}_d_{tid}"])
                dt = (1.0 - w_nn_n) * dt + w_nn_n * dnn
            if tip_taper:
                H = float(trees[tid]["H"])
                m_above = zz > H + 1e-6
                if m_above.any():
                    d_H = float(np.interp(H, zz, dt))
                    tf = np.clip((zz[m_above] - H) / 0.5, 0.0, 1.0)
                    dt[m_above] = np.maximum(d_H * (1.0 - tf) + 0.005 * tf, 0.005)
            out[tid] = (zz, ES.iso_dec(np.maximum(dt, 0.005), np.ones(len(zz))))
        return out

    # Compute exact v11 reference baseline on same Dual-CV folds (S11 sweeps without c5/nn4/huber/nn_no)
    b_fi_wc4 = max((0.0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 1.0), key=lambda x: -0.5 * (
        ES.summary(ES.errors(refs2, _assemble_v12("5f", w_fi=(1 - x, x, 0.0))), w)["rmse_FI"]
        + ES.summary(ES.errors(refs2, _assemble_v12("grp", w_fi=(1 - x, x, 0.0))), w)["rmse_FI"]
    ))
    b_se_wc4 = max((0.0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75), key=lambda x: -0.5 * (
        ES.summary(ES.errors(refs2, _assemble_v12("5f", w_fi=(1 - b_fi_wc4, b_fi_wc4, 0.0), w_se=(x, 0.0))), w)["rmse_SE"]
        + ES.summary(ES.errors(refs2, _assemble_v12("grp", w_fi=(1 - b_fi_wc4, b_fi_wc4, 0.0), w_se=(x, 0.0))), w)["rmse_SE"]
    ))
    b_sw = {}
    for src in ("FI", "SE"):
        b5_0 = ES.summary(ES.errors(refs2, _assemble_v12("5f", (1 - b_fi_wc4, b_fi_wc4, 0.0), (b_se_wc4, 0.0))), w)[f"rmse_{src}"]
        bg_0 = ES.summary(ES.errors(refs2, _assemble_v12("grp", (1 - b_fi_wc4, b_fi_wc4, 0.0), (b_se_wc4, 0.0))), w)[f"rmse_{src}"]
        best_sc, bw = 0.5 * (b5_0 + bg_0), 0.0
        for ws in (0.05, 0.10, 0.15, 0.20):
            s5 = ES.summary(ES.errors(refs2, _assemble_v12("5f", (1 - b_fi_wc4, b_fi_wc4, 0.0), (b_se_wc4, 0.0), {src: ws})), w)[f"rmse_{src}"]
            sg = ES.summary(ES.errors(refs2, _assemble_v12("grp", (1 - b_fi_wc4, b_fi_wc4, 0.0), (b_se_wc4, 0.0), {src: ws})), w)[f"rmse_{src}"]
            if s5 < b5_0 - 2e-6 and sg < bg_0 - 2e-6 and 0.5 * (s5 + sg) < best_sc:
                best_sc, bw = 0.5 * (s5 + sg), ws
        b_sw[src] = bw
    b_nn = {"FI": ("nn3", 0.0), "SE": ("nn3", 0.0)}
    for src, kinds, wns in [("FI", ("nn1", "nn2", "nn3", "avg23", "avg13", "avg123"), (0.04, 0.08, 0.12, 0.16)), ("SE", ("nn3", "avg23", "avg13"), (0.04, 0.08, 0.12))]:
        b5_0 = ES.summary(ES.errors(refs2, _assemble_v12("5f", (1 - b_fi_wc4, b_fi_wc4, 0.0), (b_se_wc4, 0.0), b_sw)), w)[f"rmse_{src}"]
        bg_0 = ES.summary(ES.errors(refs2, _assemble_v12("grp", (1 - b_fi_wc4, b_fi_wc4, 0.0), (b_se_wc4, 0.0), b_sw)), w)[f"rmse_{src}"]
        best_sc, bcfg = 0.5 * (b5_0 + bg_0), ("nn3", 0.0)
        for nk in kinds:
            for wn in wns:
                cn = {"FI": ("nn3", 0.0), "SE": ("nn3", 0.0)}; cn[src] = (nk, wn)
                s5 = ES.summary(ES.errors(refs2, _assemble_v12("5f", (1 - b_fi_wc4, b_fi_wc4, 0.0), (b_se_wc4, 0.0), b_sw, cn)), w)[f"rmse_{src}"]
                sg = ES.summary(ES.errors(refs2, _assemble_v12("grp", (1 - b_fi_wc4, b_fi_wc4, 0.0), (b_se_wc4, 0.0), b_sw, cn)), w)[f"rmse_{src}"]
                if s5 < b5_0 - 1e-6 and sg <= bg_0 and 0.5 * (s5 + sg) < best_sc:
                    best_sc, bcfg = 0.5 * (s5 + sg), (nk, wn)
        b_nn[src] = bcfg
    b_no_wdir = 0.0
    b5_n0 = ES.summary(ES.errors(refs2, _assemble_v12("5f", (1 - b_fi_wc4, b_fi_wc4, 0.0), (b_se_wc4, 0.0), b_sw, b_nn)), w)["rmse_NO"]
    bg_n0 = ES.summary(ES.errors(refs2, _assemble_v12("grp", (1 - b_fi_wc4, b_fi_wc4, 0.0), (b_se_wc4, 0.0), b_sw, b_nn)), w)["rmse_NO"]
    best_sn = 0.5 * (b5_n0 + bg_n0)
    for wd in (0.15, 0.25, 0.35, 0.50, 0.75, 1.00):
        s5 = ES.summary(ES.errors(refs2, _assemble_v12("5f", (1 - b_fi_wc4, b_fi_wc4, 0.0), (b_se_wc4, 0.0), b_sw, b_nn, (wd, 0.0, 0.0))), w)["rmse_NO"]
        sg = ES.summary(ES.errors(refs2, _assemble_v12("grp", (1 - b_fi_wc4, b_fi_wc4, 0.0), (b_se_wc4, 0.0), b_sw, b_nn, (wd, 0.0, 0.0))), w)["rmse_NO"]
        if s5 < b5_n0 - 1e-6 and sg < bg_n0 - 1e-6 and 0.5 * (s5 + sg) < best_sn:
            best_sn, b_no_wdir = 0.5 * (s5 + sg), wd

    v11_oofs = {md: _assemble_v12(md, (1 - b_fi_wc4, b_fi_wc4, 0.0), (b_se_wc4, 0.0), b_sw, b_nn, (b_no_wdir, 0.0, 0.0)) for md in ("5f", "grp")}
    v11_s5 = ES.summary(ES.errors(refs2, v11_oofs["5f"]), w)
    v11_sg = ES.summary(ES.errors(refs2, v11_oofs["grp"]), w)
    print(f"\nExact stem_v11 baseline | 5f rmse={v11_s5['rmse']:.5f} (FI={v11_s5['rmse_FI']:.5f}, SE={v11_s5['rmse_SE']:.5f}, NO={v11_s5['rmse_NO']:.5f}, mix={v11_s5['rmse_testmix']:.5f})", flush=True)
    print(f"Exact stem_v11 baseline | grp rmse={v11_sg['rmse']:.5f} (FI={v11_sg['rmse_FI']:.5f}, SE={v11_sg['rmse_SE']:.5f}, NO={v11_sg['rmse_NO']:.5f}, mix={v11_sg['rmse_testmix']:.5f})", flush=True)

    # ------------------------------------------------------------------
    # v12 Dual-CV Sweeps: FI simplex + SE c5 + Sway + NN-v4 + NO Huber/NN + TipTaper
    # ------------------------------------------------------------------
    print("\n=== v12 Sweep 1: FI (w_c2, w_c4, w_c5) Simplex ===", flush=True)
    w_fi_win = (1.0 - b_fi_wc4, b_fi_wc4, 0.0)
    best_fi_sc = 0.5 * (v11_s5["rmse_FI"] + v11_sg["rmse_FI"])
    b5_fi0 = ES.summary(ES.errors(refs2, _assemble_v12("5f", w_fi=w_fi_win)), w)["rmse_FI"]
    bg_fi0 = ES.summary(ES.errors(refs2, _assemble_v12("grp", w_fi=w_fi_win)), w)["rmse_FI"]
    best_fi_sc = 0.5 * (b5_fi0 + bg_fi0)
    for wc4 in np.arange(0.0, 0.91, 0.10):
        for wc5 in np.arange(0.0, 0.81, 0.10):
            wc2 = round(1.0 - wc4 - wc5, 4)
            if wc2 < -1e-6:
                continue
            wc2 = max(0.0, wc2)
            tup = (wc2, round(float(wc4), 2), round(float(wc5), 2))
            s5 = ES.summary(ES.errors(refs2, _assemble_v12("5f", w_fi=tup)), w)["rmse_FI"]
            sg = ES.summary(ES.errors(refs2, _assemble_v12("grp", w_fi=tup)), w)["rmse_FI"]
            if s5 < b5_fi0 - 1e-6 and sg < bg_fi0 - 1e-6 and 0.5 * (s5 + sg) < best_fi_sc:
                best_fi_sc, w_fi_win = 0.5 * (s5 + sg), tup
    print(f"  -> FI simplex={w_fi_win} (sc={best_fi_sc:.5f})", flush=True)

    print("\n=== v12 Sweep 2: SE (w_c4_se, w_c5_se) ===", flush=True)
    w_se_win = (b_se_wc4, 0.0)
    b5_se0 = ES.summary(ES.errors(refs2, _assemble_v12("5f", w_fi_win, w_se_win)), w)["rmse_SE"]
    bg_se0 = ES.summary(ES.errors(refs2, _assemble_v12("grp", w_fi_win, w_se_win)), w)["rmse_SE"]
    best_se_sc = 0.5 * (b5_se0 + bg_se0)
    for wc4s in (0.0, 0.15, 0.25, 0.35, 0.45, 0.55):
        for wc5s in (0.0, 0.10, 0.20, 0.30, 0.40):
            if wc4s + wc5s > 0.85:
                continue
            s5 = ES.summary(ES.errors(refs2, _assemble_v12("5f", w_fi_win, (wc4s, wc5s))), w)["rmse_SE"]
            sg = ES.summary(ES.errors(refs2, _assemble_v12("grp", w_fi_win, (wc4s, wc5s))), w)["rmse_SE"]
            if s5 < b5_se0 - 1e-6 and sg < bg_se0 - 1e-6 and 0.5 * (s5 + sg) < best_se_sc:
                best_se_sc, w_se_win = 0.5 * (s5 + sg), (wc4s, wc5s)
    print(f"  -> SE blend={w_se_win} (sc={best_se_sc:.5f})", flush=True)

    w_sw_win = {"FI": 0.0, "SE": 0.0}
    for src in ("FI", "SE"):
        b5_s = ES.summary(ES.errors(refs2, _assemble_v12("5f", w_fi_win, w_se_win, w_sw_win)), w)[f"rmse_{src}"]
        bg_s = ES.summary(ES.errors(refs2, _assemble_v12("grp", w_fi_win, w_se_win, w_sw_win)), w)[f"rmse_{src}"]
        best_s = 0.5 * (b5_s + bg_s)
        for ws in (0.05, 0.10, 0.15, 0.20):
            cw = dict(w_sw_win); cw[src] = ws
            s5 = ES.summary(ES.errors(refs2, _assemble_v12("5f", w_fi_win, w_se_win, cw)), w)[f"rmse_{src}"]
            sg = ES.summary(ES.errors(refs2, _assemble_v12("grp", w_fi_win, w_se_win, cw)), w)[f"rmse_{src}"]
            if s5 < b5_s - 2e-6 and sg < bg_s - 2e-6 and 0.5 * (s5 + sg) < best_s:
                best_s = 0.5 * (s5 + sg); w_sw_win[src] = ws
    print(f"\n=== v12 Sweep 3: Sway={w_sw_win} ===", flush=True)

    nn_win = {"FI": ("nn3", 0.0), "SE": ("nn3", 0.0)}
    for src, kinds, wns in [
        ("FI", ("nn3", "nn4", "avg23", "avg34", "mix34_70", "avg123"), (0.04, 0.08, 0.12, 0.16, 0.20)),
        ("SE", ("nn3", "nn4", "avg23", "avg34", "mix34_70"), (0.04, 0.08, 0.12, 0.16)),
    ]:
        b5_n = ES.summary(ES.errors(refs2, _assemble_v12("5f", w_fi_win, w_se_win, w_sw_win, nn_win)), w)[f"rmse_{src}"]
        bg_n = ES.summary(ES.errors(refs2, _assemble_v12("grp", w_fi_win, w_se_win, w_sw_win, nn_win)), w)[f"rmse_{src}"]
        best_n, best_ncfg = 0.5 * (b5_n + bg_n), ("nn3", 0.0)
        for nk in kinds:
            for wn in wns:
                cn = dict(nn_win); cn[src] = (nk, wn)
                s5 = ES.summary(ES.errors(refs2, _assemble_v12("5f", w_fi_win, w_se_win, w_sw_win, cn)), w)[f"rmse_{src}"]
                sg = ES.summary(ES.errors(refs2, _assemble_v12("grp", w_fi_win, w_se_win, w_sw_win, cn)), w)[f"rmse_{src}"]
                if s5 < b5_n - 1e-6 and sg < bg_n - 1e-6 and 0.5 * (s5 + sg) < best_n:
                    best_n, best_ncfg = 0.5 * (s5 + sg), (nk, wn)
        nn_win[src] = best_ncfg
    print(f"\n=== v12 Sweep 4: NN={nn_win} ===", flush=True)

    print("\n=== v12 Sweep 5: NO (w_dir, w_hub, w_nn_no) ===", flush=True)
    no_w_win = (b_no_wdir, 0.0, 0.0)
    b5_no_v = ES.summary(ES.errors(refs2, _assemble_v12("5f", w_fi_win, w_se_win, w_sw_win, nn_win, no_w_win)), w)["rmse_NO"]
    bg_no_v = ES.summary(ES.errors(refs2, _assemble_v12("grp", w_fi_win, w_se_win, w_sw_win, nn_win, no_w_win)), w)["rmse_NO"]
    best_no_sc = 0.5 * (b5_no_v + bg_no_v)
    for wd in (0.0, 0.15, 0.25, 0.35, 0.50):
        for whu in (0.0, 0.15, 0.30, 0.45):
            if wd + whu > 1.0:
                continue
            for wnn in (0.0, 0.08, 0.16, 0.24):
                o5_t = _assemble_v12("5f", w_fi_win, w_se_win, w_sw_win, nn_win, (wd, whu, wnn))
                og_t = _assemble_v12("grp", w_fi_win, w_se_win, w_sw_win, nn_win, (wd, whu, wnn))
                s5 = ES.summary(ES.errors(refs2, o5_t), w)["rmse_NO"]
                sg = ES.summary(ES.errors(refs2, og_t), w)["rmse_NO"]
                if s5 < b5_no_v - 1e-6 and sg < bg_no_v - 1e-6 and 0.5 * (s5 + sg) < best_no_sc:
                    best_no_sc, no_w_win = 0.5 * (s5 + sg), (wd, whu, wnn)
    print(f"  -> NO weights (w_dir, w_hub, w_nn_no)={no_w_win} (sc={best_no_sc:.5f})", flush=True)

    # Check tip taper effect on OOF (keep True if non-harmful on OOF)
    o_nt = {md: _assemble_v12(md, w_fi_win, w_se_win, w_sw_win, nn_win, no_w_win, tip_taper=False) for md in ("5f", "grp")}
    o_tt = {md: _assemble_v12(md, w_fi_win, w_se_win, w_sw_win, nn_win, no_w_win, tip_taper=True) for md in ("5f", "grp")}
    s5_nt, sg_nt = ES.summary(ES.errors(refs2, o_nt["5f"]), w), ES.summary(ES.errors(refs2, o_nt["grp"]), w)
    s5_tt, sg_tt = ES.summary(ES.errors(refs2, o_tt["5f"]), w), ES.summary(ES.errors(refs2, o_tt["grp"]), w)
    use_tip = (s5_tt["rmse"] <= s5_nt["rmse"] + 1e-6) and (sg_tt["rmse"] <= sg_nt["rmse"] + 1e-6)
    v12_oofs = o_tt if use_tip else o_nt
    v12_s5 = s5_tt if use_tip else s5_nt
    v12_sg = sg_tt if use_tip else sg_nt
    print(f"\nStem v12 Final | use_tip={use_tip} | 5f rmse={v12_s5['rmse']:.5f} (FI={v12_s5['rmse_FI']:.5f}, SE={v12_s5['rmse_SE']:.5f}, NO={v12_s5['rmse_NO']:.5f}, mix={v12_s5['rmse_testmix']:.5f})", flush=True)
    print(f"Stem v12 Final | use_tip={use_tip} | grp rmse={v12_sg['rmse']:.5f} (FI={v12_sg['rmse_FI']:.5f}, SE={v12_sg['rmse_SE']:.5f}, NO={v12_sg['rmse_NO']:.5f}, mix={v12_sg['rmse_testmix']:.5f})", flush=True)

    # Strict Dual-CV Gate vs reconstructed stem_v11 baseline
    beats_v11 = (
        (v12_s5["rmse"] < v11_s5["rmse"]) and (v12_sg["rmse"] < v11_sg["rmse"])
        and (v12_s5["rmse_testmix"] < v11_s5["rmse_testmix"]) and (v12_sg["rmse_testmix"] < v11_sg["rmse_testmix"])
        and (v12_s5["rmse_FI"] <= v11_s5["rmse_FI"] + 1e-4) and (v12_sg["rmse_FI"] <= v11_sg["rmse_FI"] + 1e-4)
        and (v12_s5["rmse_SE"] <= v11_s5["rmse_SE"] + 1e-4) and (v12_sg["rmse_SE"] <= v11_sg["rmse_SE"] + 1e-4)
        and (v12_s5["rmse_NO"] <= v11_s5["rmse_NO"] + 1e-4) and (v12_sg["rmse_NO"] <= v11_sg["rmse_NO"] + 1e-4)
    )

    if beats_v11:
        # 5-fold Stage-1 priors + test inference + strict alignment drift < 2.5mm check
        fold_t = {t: zlib.crc32(t.encode()) % 5 for t in sorted(trees)}
        X8_raw, y8_raw, _, g8_raw, _ = SD.train_rows(trees, r)
        f8_raw = np.array([fold_t[t] for t in g8_raw])
        m8_folds = [SD.model().fit(X8_raw[f8_raw != k], y8_raw[f8_raw != k]) for k in range(5)]

        import eval_stem_var as EV
        hx_l, hy_l, hg_l = [], [], []
        for tid, gr in r.groupby("TreeID"):
            if tid in trees:
                hx_l.append(EV.honly_feats(trees[tid], tid, gr.Z.values))
                hy_l.append(gr.D.values)
                hg_l += [tid] * len(gr)
        Xh_raw, yh_raw = np.vstack(hx_l), np.concatenate(hy_l)
        fh_raw = np.array([fold_t[t] for t in hg_l])
        mh_folds = [
            HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, random_state=0).fit(Xh_raw[fh_raw != k], yh_raw[fh_raw != k])
            for k in range(5)
        ]

        rows = []
        te_profs = {}
        wc2_f, wc4_f, wc5_f = w_fi_win
        wc4_s, wc5_s = w_se_win
        w_dir_f, w_hub_f, w_nn_no_f = no_w_win
        for tid in sorted(test):
            t = test[tid]
            s = SD.source_of(tid)

            def _pred(zz):
                F8, dfit = SD.feats(t, tid, zz)
                d8 = np.mean([np.maximum(dfit + m.predict(F8), 0.001) for m in m8_folds], axis=0)
                if s in ("FI", "SE"):
                    Ft, d0t, tct, ect = S10.fise_feats_v10(
                        tid, t, c2_te[tid], qp_te[tid], zz, (zz, d8), test_w[tid],
                        c6_te[tid], sec_te, sec2_te, cyl4_te, cyl4_te, sway_te,
                    )
                    mains, c4s, sws, c5s = [], [], [], []
                    Xc5_t, _, c50_t, cal_t, env_t = fise_c5_feats(
                        tid, t, cyl4_te, cyl5_te, w3_te, zz, tct, ect, test_w[tid], c2_te[tid]["zb"]
                    )
                    for sv in range(5):
                        dm, dc4, dsw = S11.predict_fi_se_v11_parts(s, Ft, d0t, tct, ect, mods11_folds[sv])
                        mains.append(dm); c4s.append(dc4); sws.append(dsw)
                        c5s.append(predict_fise_c5(s, Xc5_t, c50_t, cal_t, env_t, mods_c5_folds[sv]))
                    d_main = np.mean(mains, axis=0)
                    d_c5 = np.mean(c5s, axis=0)
                    d_sw = np.mean(sws, axis=0)
                    if s == "FI":
                        if wc2_f > 1e-9:
                            Ft2, d02, _, tc2, ec2 = S8.fise_feats_v8(
                                tid, t, c2_te[tid], qp_te[tid], zz, (zz, d8), test_w[tid],
                                c6_te[tid], sec_te, sec2_te, cyl2_te,
                            )
                            d_c2 = np.mean([S11.predict_fi_c2(Ft2, d02, tc2, ec2, mods10_c2_folds[sv]) for sv in range(5)], axis=0)
                        else:
                            d_c2 = np.zeros_like(d_main)
                        dt = wc2_f * d_c2 + wc4_f * d_main + wc5_f * d_c5
                    else:
                        dt = max(0.0, 1.0 - wc4_s - wc5_s) * d_main + wc4_s * np.mean(c4s, axis=0) + wc5_s * d_c5
                    ws = w_sw_win[s]
                    if ws > 0.0:
                        dt = (1.0 - ws) * dt + ws * d_sw
                    nk, wn = nn_win[s]
                    if wn > 0.0:
                        dt = (1.0 - wn) * dt + wn * _interp_nn4(zz, "te", tid, nk, nn1_d, nn2_d, nn3_d, nn4_d)
                    return dt

                Fh = EV.honly_feats(t, tid, zz)
                dh = np.mean([np.maximum(m.predict(Fh), 0.001) for m in mh_folds], axis=0)
                d0n = 0.6 * d8 + 0.4 * dh
                Fs3 = S3.no_feats(t, no_te[tid], zz, d8, dh)
                F17 = S7.no_pipe17_feats(tid, t, no_te[tid], c4_te_safe, zz, d8, dh)
                Fv3 = S9.no_v3_feats(tid, t, no_te[tid], nv3_te, zz, d8, dh)
                Fnd = S11.no_dir_feats(F17, Fv3)
                Fnh = np.column_stack([F17, Fv3, _whorl_ctx(test_w[tid], zb_no_te[tid], zz)])
                d_no9 = np.mean([S9.predict_no_v9(d0n, Fs3, F17, Fv3, mods_no9_folds[sv], w_v7=0.55) for sv in range(5)], axis=0)
                d_dir = np.mean([S11.predict_no_dir(dh, Fnd, mods_nodir_folds[sv]) for sv in range(5)], axis=0)
                d_hub = np.mean([predict_no_huber(dh, Fnh, mods_noh_folds[sv]) for sv in range(5)], axis=0)
                dt = max(0.0, 1.0 - w_dir_f - w_hub_f) * d_no9 + w_dir_f * d_dir + w_hub_f * d_hub
                if w_nn_no_f > 0.0:
                    dt = (1.0 - w_nn_no_f) * dt + w_nn_no_f * np.interp(zz, nn_no_d[f"te_z_{tid}"], nn_no_d[f"te_d_{tid}"])
                return dt

            if use_tip:
                zz, D, z_laz_min, z_laz_max = full_test_grid_and_extend_v12(tid, t, _pred)
            else:
                zz, D, z_laz_min, z_laz_max = S11.full_test_grid_and_extend_v11(tid, t, _pred)
            assert zz.min() <= min(-2.0, z_laz_min) + 1e-6 and zz.max() >= z_laz_max - 1e-6, f"Bad Z bounds on {tid}"
            assert np.all(np.isfinite(D)) and np.all(D > 0) and np.all(np.diff(D) <= 1e-6), f"Invalid stem curve on {tid}"
            te_profs[tid] = (zz, D)
            rows += [(tid, float(a), round(float(b), 5)) for a, b in zip(zz, D)]

        # Train-vs-Test alignment drift check (< 2.5 mm)
        drift_ok = True
        drifts = {}
        print("\n=== Train-vs-Test Alignment vs cyl4 env_c (z <= H) ===", flush=True)
        for src in ("FI", "SE"):
            tr_diffs = [np.mean(v12_oofs["5f"][t][1][v12_oofs["5f"][t][0] <= float(trees[t]["H"])] - np.interp(
                v12_oofs["5f"][t][0][v12_oofs["5f"][t][0] <= float(trees[t]["H"])], cyl4_tr[f"{t}_gz"], cyl4_tr[f"{t}_feats"][:, 9]
            )) for t in fise_tr if SD.source_of(t) == src]
            te_diffs = []
            for t in fise_te:
                if SD.source_of(t) != src:
                    continue
                zz_t, dd_t = te_profs[t]
                m = (zz_t >= 0.3) & (zz_t <= float(test[t]["H"]))
                te_diffs.append(np.mean(dd_t[m] - np.interp(zz_t[m], cyl4_te[f"{t}_gz"], cyl4_te[f"{t}_feats"][:, 9])))
            drift = float(np.mean(te_diffs) - np.mean(tr_diffs))
            drifts[src] = drift
            print(f"  {src}: drift={drift:+.5f}", flush=True)
            if abs(drift) >= 0.0025:
                drift_ok = False
    else:
        drift_ok = False
        drifts = {}

    out_csv = ROOT / "preds" / f"stem_{tag}.csv"
    adopted = bool(beats_v11 and drift_ok)
    if adopted:
        pd.DataFrame(rows, columns=["TreeID", "Z", "D"]).to_csv(out_csv, index=False)
        print(f">>> ADOPTED stem_{tag}.csv ({len(rows)} rows, 64/64 trees) in {time.time()-t0:.1f}s", flush=True)
    else:
        print(f">>> STEM GATE FAILED (beats_v11={beats_v11}, drift_ok={drift_ok}, drifts={drifts}) -> cleanly preserving stem_v11.csv.", flush=True)
        shutil.copy2(ROOT / "preds" / "stem_v11.csv", out_csv)

    meta = dict(
        adopted=adopted, beats_v11=bool(beats_v11), drift_ok=bool(drift_ok), drifts=drifts,
        v11_5f=v11_s5, v11_grp=v11_sg, v12_5f=v12_s5, v12_grp=v12_sg,
        cfg=dict(w_fi=list(w_fi_win), w_se=list(w_se_win), w_sway=w_sw_win, nn=nn_win, no_w=list(no_w_win), use_tip=use_tip),
    )
    with open(ROOT / "preds" / "stem_v12_meta.json", "w") as f:
        json.dump(meta, f, indent=2, default=float)


if __name__ == "__main__":
    main()
