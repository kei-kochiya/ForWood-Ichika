"""Dual-CV stem models stem_v12 (c5 crown + Huber + NN-4) and stem_v13 (scale-invariant + NN-5)."""
import os
os.environ["PYTHONWARNINGS"] = "ignore"

import argparse
import json
import shutil
import sys
import time
import warnings
import zlib
from pathlib import Path
from types import SimpleNamespace

import laspy
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
from stem_extract import SD, ES, EV, ES7 as EV7
from stem_helpers import S3, S4, S7, S8, S9, S10, S11

warnings.filterwarnings("ignore")


# ==========================================================================
# Stage module: stem_v12.py (v12)
# ==========================================================================

'Phase 4.3: Dual-CV Stem Profile Ensemble v12 (`stem_cyl_v5` + `wood3d` + `StemCurveNet-v4/NO` + Tip Taper).\n\nBuilt cleanly on top of `stem_v11` while testing strictly under BOTH 5-fold Tree-CV and Unseen-Group CV:\n  1. Adds `FI_c5` and shift-safe `SE_c5` residual predictors backed by `stem_cyl_v5` (`c50_w3d`,\n     `env_w3d`, sway-invariant 18-angle calipers `d_cal_min`/`d_cal_p15`, `ecc_w3d`, `fol_clutter`,\n     `wood_frac`) + `wood3d_prof` + split-matched `v15_pure` whorl heatmaps (`oof_v15_pure` / `_grp`).\n  2. Sweeps `(w_c2, w_c4, w_c5)` simplex on FI, `(w_c4_se, w_c5_se)` on SE, `w_sway`, and `nn1..nn4`\n     (including `StemCurveNet-v4`).\n  3. Adds `NO Huber/L2` branch + `StemCurveNet-NO` sweep on `NO` (`interp` + `rows` checks).\n  4. Applies smooth `0.5 m` tip taper `D(H) -> 0.005 m` above `H` with strict monotonicity and `.laz` bounds.\n  5. Strict Dual-CV Gate vs reconstructed `stem_v11` baseline AND train-vs-test drift < 2.5 mm.\n\nUsage:\n  e:\\coda\\.venv\\Scripts\\python.exe src/stem_v12.py v12 v15_pure\n'

os.environ['PYTHONWARNINGS'] = 'ignore'

KEEP_FI_C5 = slice(0, None)

def _load_opt_npz_v12(path: Path):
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
    H = max(float(t['H']), 1.0)
    zr = zz / H
    rem = np.clip(1.0 - zr, 0.0, None)
    gz4 = cyl4_d[f'{tid}_gz'].astype(np.float64)
    f4 = cyl4_d[f'{tid}_feats'].astype(np.float64)
    c4_c50 = np.interp(zz, gz4, f4[:, 0])
    c4_env = np.interp(zz, gz4, f4[:, 9])
    gz5 = cyl5_d[f'{tid}_gz'].astype(np.float64)
    f5 = cyl5_d[f'{tid}_v5_f'].astype(np.float64)
    v5_g = np.column_stack([np.interp(zz, gz5, f5[:, j]) for j in range(f5.shape[1])])
    c50_w3, q35_w3, q20_w3, cal_min, cal_p15, cal_med, ecc_w3, pca_min, wfrac, fclut, azw, resw, env_w3, env_cal = [v5_g[:, j] for j in range(14)]
    w_zb = w3d_d[f'{tid}_zb'].astype(np.float64)
    w_W = w3d_d[f'{tid}_W'].astype(np.float64)
    w_g = np.column_stack([np.interp(zz, w_zb, w_W[:, c]) for c in (0, 1, 2, 5, 8, 10, 11)])
    wh_g = _whorl_ctx(hm, zb_h, zz)
    dbh_w3 = float(np.interp(1.3, gz5, f5[:, 12]))
    dbh_cal = float(np.interp(1.3, gz5, f5[:, 4]))
    med_ecc = float(np.median(f5[:, 6]))
    m_up = gz5 / H >= 0.5
    up_clut = float(np.median(f5[m_up, 9])) if m_up.any() else float(np.median(f5[:, 9]))
    rel_safe = np.column_stack([c50_w3, q35_w3, q20_w3, cal_min, cal_p15, cal_med, ecc_w3, pca_min, wfrac, fclut, azw, resw, env_w3, env_cal, c50_w3 - cal_min, c50_w3 - cal_p15, env_w3 - env_cal, c50_w3 - c4_c50, env_w3 - c4_env, env_w3 - ect, c50_w3 - tct, cal_p15 / np.maximum(c50_w3, 0.01), fclut * ecc_w3, (c50_w3 - cal_p15) * zr, zr, rem, rem ** 0.72, np.full(len(zz), dbh_w3), np.full(len(zz), dbh_cal), np.full(len(zz), med_ecc), np.full(len(zz), up_clut), np.clip(c50_w3 / max(dbh_w3, 0.02), 0.0, 2.0)])
    n_safe = rel_safe.shape[1]
    X_full = np.column_stack([rel_safe, w_g, wh_g, zz, np.full(len(zz), H), np.clip(H - zz, 0.0, None)]).astype(np.float64)
    return (X_full, n_safe, c50_w3, cal_p15, env_w3)

def fit_fise_c5(X_full, n_safe, y_c50, y_env, y_cal, src_arr, mj):
    mf = mj & (src_arr == 'FI')
    ms = mj & (src_arr == 'SE')
    Xf = X_full[mf]
    fi_c50_m = (make_pipeline(StandardScaler(), Ridge(alpha=60.0)).fit(Xf, y_c50[mf]), HistGradientBoostingRegressor(max_iter=200, learning_rate=0.03, max_leaf_nodes=12, min_samples_leaf=35, l2_regularization=20.0, random_state=11).fit(Xf, y_c50[mf]), lgb.LGBMRegressor(n_estimators=220, learning_rate=0.025, num_leaves=12, min_child_samples=35, subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=25.0, random_state=12, n_jobs=6, verbose=-1).fit(Xf, y_c50[mf]), lgb.LGBMRegressor(objective='huber', alpha=0.012, n_estimators=220, learning_rate=0.025, num_leaves=12, min_child_samples=35, subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=25.0, random_state=13, n_jobs=6, verbose=-1).fit(Xf, y_c50[mf]))
    fi_env_m = (make_pipeline(StandardScaler(), Ridge(alpha=60.0)).fit(Xf, y_env[mf]), lgb.LGBMRegressor(objective='huber', alpha=0.012, n_estimators=220, learning_rate=0.025, num_leaves=12, min_child_samples=35, subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=25.0, random_state=14, n_jobs=6, verbose=-1).fit(Xf, y_env[mf]))
    Xs = np.column_stack([X_full[ms, :n_safe], X_full[ms, n_safe:-3]])
    se_cal_m = (make_pipeline(StandardScaler(), Ridge(alpha=40.0)).fit(Xs, y_cal[ms]), make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(Xs, y_cal[ms]))
    se_env_m = (make_pipeline(StandardScaler(), Ridge(alpha=40.0)).fit(Xs, y_env[ms]), make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(Xs, y_env[ms]))
    return dict(n_safe=n_safe, fi_c50=fi_c50_m, fi_env=fi_env_m, se_cal=se_cal_m, se_env=se_env_m)

def predict_fise_c5(src, X_full, c50_w3, cal_p15, env_w3, mods_c5):
    ns = mods_c5['n_safe']
    if src == 'FI':
        r_c50 = np.mean([m.predict(X_full) for m in mods_c5['fi_c50']], axis=0)
        r_env = np.mean([m.predict(X_full) for m in mods_c5['fi_env']], axis=0)
        return np.maximum(0.55 * (c50_w3 + r_c50) + 0.45 * (env_w3 + r_env), 0.005)
    Xs = np.column_stack([X_full[:, :ns], X_full[:, ns:-3]])
    r_cal = np.mean([m.predict(Xs) for m in mods_c5['se_cal']], axis=0)
    r_env = np.mean([m.predict(Xs) for m in mods_c5['se_env']], axis=0)
    return np.maximum(0.55 * (cal_p15 + r_cal) + 0.45 * (env_w3 + r_env), 0.005)

def fit_no_huber(X_nh, y_nh, mask):
    Xt, yt = (X_nh[mask], y_nh[mask])
    return (lgb.LGBMRegressor(objective='huber', alpha=0.02, n_estimators=220, learning_rate=0.025, num_leaves=10, min_child_samples=35, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=25.0, random_state=7, n_jobs=6, verbose=-1).fit(Xt, yt), HistGradientBoostingRegressor(loss='absolute_error', max_iter=200, learning_rate=0.03, max_leaf_nodes=12, min_samples_leaf=30, l2_regularization=20.0, random_state=7).fit(Xt, yt), make_pipeline(StandardScaler(), Ridge(alpha=40.0)).fit(Xt, yt))

def predict_no_huber(dh, X_nh, mods_nh):
    res = 0.4 * mods_nh[0].predict(X_nh) + 0.35 * mods_nh[1].predict(X_nh) + 0.25 * mods_nh[2].predict(X_nh)
    return np.maximum(dh + res, 0.005)

def _interp_nn4(zz, key_prefix, tid, n_kind, nn1_d, nn2_d, nn3_d, nn4_d):
    if n_kind == 'nn4':
        return np.interp(zz, nn4_d[f'{key_prefix}_z_{tid}'], nn4_d[f'{key_prefix}_d_{tid}'])
    if n_kind == 'avg34':
        return 0.5 * (np.interp(zz, nn3_d[f'{key_prefix}_z_{tid}'], nn3_d[f'{key_prefix}_d_{tid}']) + np.interp(zz, nn4_d[f'{key_prefix}_z_{tid}'], nn4_d[f'{key_prefix}_d_{tid}']))
    if n_kind == 'mix34_70':
        return 0.3 * np.interp(zz, nn3_d[f'{key_prefix}_z_{tid}'], nn3_d[f'{key_prefix}_d_{tid}']) + 0.7 * np.interp(zz, nn4_d[f'{key_prefix}_z_{tid}'], nn4_d[f'{key_prefix}_d_{tid}'])
    return S11._interp_nn(zz, key_prefix, tid, n_kind, nn1_d, nn2_d, nn3_d)

def full_test_grid_and_extend_v12(tid, t, pred_fn):
    """Predict on [0.3 .. H], smooth 0.5m linear tip taper D(H)->0.005m above H, cover [min(-2, zmin)..zmax]."""
    las = laspy.read(str(DATA / 'test' / 'laz' / f'{tid}.laz'))
    z_pts = np.asarray(las.z, dtype=np.float64)
    z_laz_min, z_laz_max = (float(z_pts.min()), float(z_pts.max()))
    H = float(t['H'])
    z_lo = min(-2.0, float(np.floor(z_laz_min * 10.0) / 10.0) - 0.5)
    z_hi = max(H + 1.0, float(np.ceil(z_laz_max * 10.0) / 10.0) + 0.5)
    zz_core = np.unique(np.round(np.concatenate([[0.6, 1.3, 2.0], np.arange(0.3, z_hi + 1e-06, 0.1)]), 3))
    zz_in = zz_core[zz_core <= H + 1e-06]
    if len(zz_in) == 0:
        zz_in = np.array([min(0.3, H)], dtype=np.float64)
    D_in = ES.iso_dec(np.maximum(pred_fn(zz_in), 0.005), np.ones(len(zz_in)))
    zz_low = np.unique(np.round(np.arange(z_lo, 0.3 - 1e-06, 0.1), 3))
    D_low = np.full(len(zz_low), float(D_in[0]), dtype=np.float64)
    zz_hi_part = zz_core[zz_core > zz_in[-1] + 1e-06]
    d_H = float(D_in[-1])
    t_frac = np.clip((zz_hi_part - H) / 0.5, 0.0, 1.0)
    D_hi = np.maximum(d_H * (1.0 - t_frac) + 0.005 * t_frac, 0.005)
    zz = np.concatenate([zz_low, zz_in, zz_hi_part])
    D = ES.iso_dec(np.maximum(np.concatenate([D_low, D_in, D_hi]), 0.005), np.ones(len(zz)))
    return (zz, D, z_laz_min, z_laz_max)

def main_v12(tag_arg=None, wtag_arg=None):
    t0 = time.time()
    tag = tag_arg or (sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "v12")
    wtag = wtag_arg or (sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("-") else "v15_pure")
    trees = SD.load('train')
    test = SD.load('test')
    c2_tr = S3.load_c2('train')
    c2_te = S3.load_c2('test')
    refs2, r = ES.read_refs(ES.V2)
    w = ES.test_weights(trees, refs2, test)
    tids_tr = sorted(set(r.TreeID) & set(trees))
    fise_tr = sorted((t for t in tids_tr if SD.source_of(t) in ('FI', 'SE') and t in refs2))
    fise_te = sorted((t for t in test if SD.source_of(t) in ('FI', 'SE')))
    no_tr_tids = sorted((t for t in tids_tr if SD.source_of(t) == 'NO' and t in refs2))
    no_te_tids = sorted((t for t in test if SD.source_of(t) == 'NO'))
    qp_tr = S3.extract_fise_qprof('train', fise_tr, c2_tr)
    qp_te = S3.extract_fise_qprof('test', fise_te, c2_te)
    c6_tr = S4.load_c6_rings('train', fise_tr)
    c6_te = S4.load_c6_rings('test', fise_te)
    load_d = lambda p: dict(np.load(p, allow_pickle=True))
    sec_tr = load_d(ROOT / 'preds' / 'fise_sec_train.npz')
    sec_te = load_d(ROOT / 'preds' / 'fise_sec_test.npz')
    sec2_tr = load_d(ROOT / 'preds' / 'fise_sec_v2_train.npz')
    sec2_te = load_d(ROOT / 'preds' / 'fise_sec_v2_test.npz')
    cyl2_tr = load_d(ROOT / 'preds' / 'stem_cyl_v2_train.npz')
    cyl2_te = load_d(ROOT / 'preds' / 'stem_cyl_v2_test.npz')
    cyl3_tr = load_d(ROOT / 'preds' / 'stem_cyl_v3_train.npz')
    cyl4_tr = load_d(ROOT / 'preds' / 'stem_cyl_v4_train.npz')
    cyl4_te = load_d(ROOT / 'preds' / 'stem_cyl_v4_test.npz')
    cyl5_tr = load_d(ROOT / 'preds' / 'stem_cyl_v5_train.npz')
    cyl5_te = load_d(ROOT / 'preds' / 'stem_cyl_v5_test.npz')
    w3_tr = load_d(ROOT / 'preds' / 'wood3d_prof_train.npz')
    w3_te = load_d(ROOT / 'preds' / 'wood3d_prof_test.npz')
    sway_tr = load_d(ROOT / 'preds' / 'stem_sway_train.npz')
    sway_te = load_d(ROOT / 'preds' / 'stem_sway_test.npz')
    oof_w5f = load_d(ROOT / 'preds' / f'oof_{wtag}.npz')
    grp_w_path = ROOT / 'preds' / f'oof_{wtag}_grp.npz'
    oof_wgrp = load_d(grp_w_path) if grp_w_path.exists() else oof_w5f
    test_w = load_d(ROOT / 'preds' / f'test_heat_{wtag}.npz')
    nn1_d = load_d(ROOT / 'preds' / 'stem_nn_fise.npz')
    nn2_d = load_d(ROOT / 'preds' / 'stem_nn_v2.npz')
    nn3_d = load_d(ROOT / 'preds' / 'stem_nn_v3.npz')
    nn4_d = load_d(ROOT / 'preds' / 'stem_nn_v4.npz')
    nn_no_d = load_d(ROOT / 'preds' / 'stem_nn_no.npz')
    no_tr = S3.extract_no_rich('train', no_tr_tids, c2_tr)
    no_te = S3.extract_no_rich('test', no_te_tids, c2_te)
    c4_tr = load_d(ROOT / 'preds' / 'no_stem_c4_train.npz')
    c4_te = load_d(ROOT / 'preds' / 'no_stem_c4_test.npz')
    nv3_tr = load_d(ROOT / 'preds' / 'no_stem_v3_train.npz')
    nv3_te = load_d(ROOT / 'preds' / 'no_stem_v3_test.npz')
    c4_te_safe = dict(c4_te)
    for tid in no_te_tids:
        g_arr = c4_te_safe[f'{tid}_g'].copy()
        g_arr[13] = min(float(g_arr[13]), 0.2)
        c4_te_safe[f'{tid}_g'] = g_arr
    zb_no_tr = {t: np.load(ROOT / 'cache_no' / 'train' / f'{t}.npz')['zb'] for t in no_tr_tids}
    zb_no_te = {t: np.load(ROOT / 'cache_no' / 'test' / f'{t}.npz')['zb'] for t in no_te_tids}
    base_oofs = {md: EV7.split_base_profiles(trees, r, md) for md in ('5f', 'grp')}
    _, _, v10_tab_oofs, mods10_c2_folds = S11._run_v8_v10_baselines(trees, fise_tr, no_tr_tids, c2_tr, qp_tr, c6_tr, sec_tr, sec2_tr, cyl2_tr, cyl3_tr, sway_tr, oof_w5f, no_tr, c4_tr, nv3_tr, base_oofs, refs2, w, nn1_d, nn2_d, t0)
    v11_parts, c5_parts, no_parts = ({}, {}, {})
    mods11_folds, mods_c5_folds, mods_no9_folds, mods_nodir_folds, mods_noh_folds = ({}, {}, {}, {}, {})
    for mode in ('5f', 'grp'):
        p8, ph = base_oofs[mode]
        oof_w = oof_w5f if mode == '5f' else oof_wgrp
        split_t = {t: zlib.crc32(t.encode()) % 5 if mode == '5f' else EV7.group_of(t) for t in trees}
        rows_X, rows_y0, rows_ytc, rows_ye, rows_g, rows_s = ([], [], [], [], [], [])
        c5_X_l, c5_y50_l, c5_yenv_l, c5_ycal_l = ([], [], [], [])
        n_safe_c5 = None
        for tid in fise_tr:
            zr, dr = refs2[tid]
            F, d0, tapc, envc = S10.fise_feats_v10(tid, trees[tid], c2_tr[tid], qp_tr[tid], zr, p8[tid], oof_w[tid], c6_tr[tid], sec_tr, sec2_tr, cyl4_tr, cyl4_tr, sway_tr)
            rows_X.append(F)
            rows_y0.append(dr - d0)
            rows_ytc.append(dr - tapc)
            rows_ye.append(dr - envc)
            rows_g += [tid] * len(zr)
            rows_s += [SD.source_of(tid)] * len(zr)
            Xc5, n_safe_c5, c50_w3, cal_p15, env_w3 = fise_c5_feats(tid, trees[tid], cyl4_tr, cyl5_tr, w3_tr, zr, tapc, envc, oof_w[tid], c2_tr[tid]['zb'])
            c5_X_l.append(Xc5)
            c5_y50_l.append(dr - c50_w3)
            c5_yenv_l.append(dr - env_w3)
            c5_ycal_l.append(dr - cal_p15)
        X_fs = np.vstack(rows_X)
        y0_fs, ytc_fs, ye_fs = map(np.concatenate, (rows_y0, rows_ytc, rows_ye))
        X_c5 = np.vstack(c5_X_l)
        yc50, ycenv, yccal = map(np.concatenate, (c5_y50_l, c5_yenv_l, c5_ycal_l))
        src_fs = np.array(rows_s)
        sp_fs = np.array([split_t[t] for t in rows_g])
        Xs3_l, X17_l, Xv3_l, Xnd_l, Xnh_l, y_no_l, y_nd_l, g_no_l = ([], [], [], [], [], [], [], [])
        for tid in no_tr_tids:
            zr, dr = refs2[tid]
            d8 = np.interp(zr, *p8[tid])
            dh = np.interp(zr, *ph[tid])
            Fs3 = S3.no_feats(trees[tid], no_tr[tid], zr, d8, dh)
            F17 = S7.no_pipe17_feats(tid, trees[tid], no_tr[tid], c4_tr, zr, d8, dh)
            Fv3 = S9.no_v3_feats(tid, trees[tid], no_tr[tid], nv3_tr, zr, d8, dh)
            wh_n = _whorl_ctx(oof_w[tid], zb_no_tr[tid], zr)
            Xs3_l.append(Fs3)
            X17_l.append(F17)
            Xv3_l.append(Fv3)
            Xnd_l.append(S11.no_dir_feats(F17, Fv3))
            Xnh_l.append(np.column_stack([F17, Fv3, wh_n]))
            y_no_l.append(dr - (0.6 * d8 + 0.4 * dh))
            y_nd_l.append(dr - dh)
            g_no_l += [tid] * len(zr)
        Xs3, X17, Xv3, X_nodir, X_nohub = map(np.vstack, (Xs3_l, X17_l, Xv3_l, Xnd_l, Xnh_l))
        y_no, y_nodir = (np.concatenate(y_no_l), np.concatenate(y_nd_l))
        sp_no = np.array([split_t[t] for t in g_no_l])
        p_fise, p_c5, p_no = ({}, {}, {})
        for sv in sorted({split_t[t] for t in fise_tr}):
            mj = sp_fs != sv
            mods11 = S11.fit_fise_v11(X_fs, y0_fs, ytc_fs, ye_fs, src_fs, mj)
            mods_c5 = fit_fise_c5(X_c5, n_safe_c5, yc50, ycenv, yccal, src_fs, mj)
            if mode == '5f':
                mods11_folds[sv] = mods11
                mods_c5_folds[sv] = mods_c5
            for tid in [t for t in fise_tr if split_t[t] == sv]:
                zz = ES.grid(trees[tid], 0.5)
                Ft, d0t, tct, ect = S10.fise_feats_v10(tid, trees[tid], c2_tr[tid], qp_tr[tid], zz, p8[tid], oof_w[tid], c6_tr[tid], sec_tr, sec2_tr, cyl4_tr, cyl4_tr, sway_tr)
                src_t = SD.source_of(tid)
                dm, dc4, dsw = S11.predict_fi_se_v11_parts(src_t, Ft, d0t, tct, ect, mods11)
                p_fise[tid] = (zz, dm, dc4, dsw)
                Xt_c5, _, c50_t, cal_t, env_t = fise_c5_feats(tid, trees[tid], cyl4_tr, cyl5_tr, w3_tr, zz, tct, ect, oof_w[tid], c2_tr[tid]['zb'])
                p_c5[tid] = predict_fise_c5(src_t, Xt_c5, c50_t, cal_t, env_t, mods_c5)
        for sv in sorted({split_t[t] for t in no_tr_tids}):
            mn = sp_no != sv
            mods_no9 = S9.fit_no_v9(Xs3, X17, Xv3, y_no, mn)
            mods_nodir = S11.fit_no_dir(X_nodir, y_nodir, mn)
            mods_noh = fit_no_huber(X_nohub, y_nodir, mn)
            if mode == '5f':
                mods_no9_folds[sv] = mods_no9
                mods_nodir_folds[sv] = mods_nodir
                mods_noh_folds[sv] = mods_noh
            for tid in [t for t in no_tr_tids if split_t[t] == sv]:
                zz = p8[tid][0]
                d8 = p8[tid][1]
                dh = np.interp(zz, *ph[tid])
                d0n = 0.6 * d8 + 0.4 * dh
                Fs3 = S3.no_feats(trees[tid], no_tr[tid], zz, d8, dh)
                F17 = S7.no_pipe17_feats(tid, trees[tid], no_tr[tid], c4_tr, zz, d8, dh)
                Fv3 = S9.no_v3_feats(tid, trees[tid], no_tr[tid], nv3_tr, zz, d8, dh)
                Fnd = S11.no_dir_feats(F17, Fv3)
                Fnh = np.column_stack([F17, Fv3, _whorl_ctx(oof_w[tid], zb_no_tr[tid], zz)])
                p_no[tid] = (zz, S9.predict_no_v9(d0n, Fs3, F17, Fv3, mods_no9, w_v7=0.55), S11.predict_no_dir(dh, Fnd, mods_nodir), predict_no_huber(dh, Fnh, mods_noh))
        v11_parts[mode] = p_fise
        c5_parts[mode] = p_c5
        no_parts[mode] = p_no
        print(f'Stem v12 {mode} pass done ({time.time() - t0:.1f}s)', flush=True)

    def _assemble_v12(mode, w_fi=(1.0, 0.0, 0.0), w_se=(0.0, 0.0), w_sway=None, nn_picks=None, no_w=(0.0, 0.0, 0.0), tip_taper=False):
        w_sway = w_sway or {'FI': 0.0, 'SE': 0.0}
        nn_picks = nn_picks or {'FI': ('nn3', 0.0), 'SE': ('nn3', 0.0)}
        wc2_f, wc4_f, wc5_f = w_fi
        wc4_s, wc5_s = w_se
        w_dir, w_hub, w_nn_n = no_w
        out = {}
        for tid, (zz, dm, dc4, dsw) in v11_parts[mode].items():
            s = SD.source_of(tid)
            dc5 = c5_parts[mode][tid]
            if s == 'FI':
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
                H = float(trees[tid]['H'])
                m_above = zz > H + 1e-06
                if m_above.any():
                    d_H = float(np.interp(H, zz, dt))
                    tf = np.clip((zz[m_above] - H) / 0.5, 0.0, 1.0)
                    dt[m_above] = np.maximum(d_H * (1.0 - tf) + 0.005 * tf, 0.005)
            out[tid] = (zz, ES.iso_dec(np.maximum(dt, 0.005), np.ones(len(zz))))
        for tid, (zz, d9, ddir, dhub) in no_parts[mode].items():
            w_base = max(0.0, 1.0 - w_dir - w_hub)
            dt = w_base * d9 + w_dir * ddir + w_hub * dhub
            if w_nn_n > 0.0:
                dnn = np.interp(zz, nn_no_d[f'{mode}_z_{tid}'], nn_no_d[f'{mode}_d_{tid}'])
                dt = (1.0 - w_nn_n) * dt + w_nn_n * dnn
            if tip_taper:
                H = float(trees[tid]['H'])
                m_above = zz > H + 1e-06
                if m_above.any():
                    d_H = float(np.interp(H, zz, dt))
                    tf = np.clip((zz[m_above] - H) / 0.5, 0.0, 1.0)
                    dt[m_above] = np.maximum(d_H * (1.0 - tf) + 0.005 * tf, 0.005)
            out[tid] = (zz, ES.iso_dec(np.maximum(dt, 0.005), np.ones(len(zz))))
        return out
    b_fi_wc4 = max((0.0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 1.0), key=lambda x: -0.5 * (ES.summary(ES.errors(refs2, _assemble_v12('5f', w_fi=(1 - x, x, 0.0))), w)['rmse_FI'] + ES.summary(ES.errors(refs2, _assemble_v12('grp', w_fi=(1 - x, x, 0.0))), w)['rmse_FI']))
    b_se_wc4 = max((0.0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75), key=lambda x: -0.5 * (ES.summary(ES.errors(refs2, _assemble_v12('5f', w_fi=(1 - b_fi_wc4, b_fi_wc4, 0.0), w_se=(x, 0.0))), w)['rmse_SE'] + ES.summary(ES.errors(refs2, _assemble_v12('grp', w_fi=(1 - b_fi_wc4, b_fi_wc4, 0.0), w_se=(x, 0.0))), w)['rmse_SE']))
    b_sw = {}
    for src in ('FI', 'SE'):
        b5_0 = ES.summary(ES.errors(refs2, _assemble_v12('5f', (1 - b_fi_wc4, b_fi_wc4, 0.0), (b_se_wc4, 0.0))), w)[f'rmse_{src}']
        bg_0 = ES.summary(ES.errors(refs2, _assemble_v12('grp', (1 - b_fi_wc4, b_fi_wc4, 0.0), (b_se_wc4, 0.0))), w)[f'rmse_{src}']
        best_sc, bw = (0.5 * (b5_0 + bg_0), 0.0)
        for ws in (0.05, 0.1, 0.15, 0.2):
            s5 = ES.summary(ES.errors(refs2, _assemble_v12('5f', (1 - b_fi_wc4, b_fi_wc4, 0.0), (b_se_wc4, 0.0), {src: ws})), w)[f'rmse_{src}']
            sg = ES.summary(ES.errors(refs2, _assemble_v12('grp', (1 - b_fi_wc4, b_fi_wc4, 0.0), (b_se_wc4, 0.0), {src: ws})), w)[f'rmse_{src}']
            if s5 < b5_0 - 2e-06 and sg < bg_0 - 2e-06 and (0.5 * (s5 + sg) < best_sc):
                best_sc, bw = (0.5 * (s5 + sg), ws)
        b_sw[src] = bw
    b_nn = {'FI': ('nn3', 0.0), 'SE': ('nn3', 0.0)}
    for src, kinds, wns in [('FI', ('nn1', 'nn2', 'nn3', 'avg23', 'avg13', 'avg123'), (0.04, 0.08, 0.12, 0.16)), ('SE', ('nn3', 'avg23', 'avg13'), (0.04, 0.08, 0.12))]:
        b5_0 = ES.summary(ES.errors(refs2, _assemble_v12('5f', (1 - b_fi_wc4, b_fi_wc4, 0.0), (b_se_wc4, 0.0), b_sw)), w)[f'rmse_{src}']
        bg_0 = ES.summary(ES.errors(refs2, _assemble_v12('grp', (1 - b_fi_wc4, b_fi_wc4, 0.0), (b_se_wc4, 0.0), b_sw)), w)[f'rmse_{src}']
        best_sc, bcfg = (0.5 * (b5_0 + bg_0), ('nn3', 0.0))
        for nk in kinds:
            for wn in wns:
                cn = {'FI': ('nn3', 0.0), 'SE': ('nn3', 0.0)}
                cn[src] = (nk, wn)
                s5 = ES.summary(ES.errors(refs2, _assemble_v12('5f', (1 - b_fi_wc4, b_fi_wc4, 0.0), (b_se_wc4, 0.0), b_sw, cn)), w)[f'rmse_{src}']
                sg = ES.summary(ES.errors(refs2, _assemble_v12('grp', (1 - b_fi_wc4, b_fi_wc4, 0.0), (b_se_wc4, 0.0), b_sw, cn)), w)[f'rmse_{src}']
                if s5 < b5_0 - 1e-06 and sg <= bg_0 and (0.5 * (s5 + sg) < best_sc):
                    best_sc, bcfg = (0.5 * (s5 + sg), (nk, wn))
        b_nn[src] = bcfg
    b_no_wdir = 0.0
    b5_n0 = ES.summary(ES.errors(refs2, _assemble_v12('5f', (1 - b_fi_wc4, b_fi_wc4, 0.0), (b_se_wc4, 0.0), b_sw, b_nn)), w)['rmse_NO']
    bg_n0 = ES.summary(ES.errors(refs2, _assemble_v12('grp', (1 - b_fi_wc4, b_fi_wc4, 0.0), (b_se_wc4, 0.0), b_sw, b_nn)), w)['rmse_NO']
    best_sn = 0.5 * (b5_n0 + bg_n0)
    for wd in (0.15, 0.25, 0.35, 0.5, 0.75, 1.0):
        s5 = ES.summary(ES.errors(refs2, _assemble_v12('5f', (1 - b_fi_wc4, b_fi_wc4, 0.0), (b_se_wc4, 0.0), b_sw, b_nn, (wd, 0.0, 0.0))), w)['rmse_NO']
        sg = ES.summary(ES.errors(refs2, _assemble_v12('grp', (1 - b_fi_wc4, b_fi_wc4, 0.0), (b_se_wc4, 0.0), b_sw, b_nn, (wd, 0.0, 0.0))), w)['rmse_NO']
        if s5 < b5_n0 - 1e-06 and sg < bg_n0 - 1e-06 and (0.5 * (s5 + sg) < best_sn):
            best_sn, b_no_wdir = (0.5 * (s5 + sg), wd)
    v11_oofs = {md: _assemble_v12(md, (1 - b_fi_wc4, b_fi_wc4, 0.0), (b_se_wc4, 0.0), b_sw, b_nn, (b_no_wdir, 0.0, 0.0)) for md in ('5f', 'grp')}
    v11_s5 = ES.summary(ES.errors(refs2, v11_oofs['5f']), w)
    v11_sg = ES.summary(ES.errors(refs2, v11_oofs['grp']), w)
    print(f"\nExact stem_v11 baseline | 5f rmse={v11_s5['rmse']:.5f} (FI={v11_s5['rmse_FI']:.5f}, SE={v11_s5['rmse_SE']:.5f}, NO={v11_s5['rmse_NO']:.5f}, mix={v11_s5['rmse_testmix']:.5f})", flush=True)
    print(f"Exact stem_v11 baseline | grp rmse={v11_sg['rmse']:.5f} (FI={v11_sg['rmse_FI']:.5f}, SE={v11_sg['rmse_SE']:.5f}, NO={v11_sg['rmse_NO']:.5f}, mix={v11_sg['rmse_testmix']:.5f})", flush=True)
    print('\n=== v12 Sweep 1: FI (w_c2, w_c4, w_c5) Simplex ===', flush=True)
    w_fi_win = (1.0 - b_fi_wc4, b_fi_wc4, 0.0)
    best_fi_sc = 0.5 * (v11_s5['rmse_FI'] + v11_sg['rmse_FI'])
    b5_fi0 = ES.summary(ES.errors(refs2, _assemble_v12('5f', w_fi=w_fi_win)), w)['rmse_FI']
    bg_fi0 = ES.summary(ES.errors(refs2, _assemble_v12('grp', w_fi=w_fi_win)), w)['rmse_FI']
    best_fi_sc = 0.5 * (b5_fi0 + bg_fi0)
    for wc4 in np.arange(0.0, 0.91, 0.1):
        for wc5 in np.arange(0.0, 0.81, 0.1):
            wc2 = round(1.0 - wc4 - wc5, 4)
            if wc2 < -1e-06:
                continue
            wc2 = max(0.0, wc2)
            tup = (wc2, round(float(wc4), 2), round(float(wc5), 2))
            s5 = ES.summary(ES.errors(refs2, _assemble_v12('5f', w_fi=tup)), w)['rmse_FI']
            sg = ES.summary(ES.errors(refs2, _assemble_v12('grp', w_fi=tup)), w)['rmse_FI']
            if s5 < b5_fi0 - 1e-06 and sg < bg_fi0 - 1e-06 and (0.5 * (s5 + sg) < best_fi_sc):
                best_fi_sc, w_fi_win = (0.5 * (s5 + sg), tup)
    print(f'  -> FI simplex={w_fi_win} (sc={best_fi_sc:.5f})', flush=True)
    print('\n=== v12 Sweep 2: SE (w_c4_se, w_c5_se) ===', flush=True)
    w_se_win = (b_se_wc4, 0.0)
    b5_se0 = ES.summary(ES.errors(refs2, _assemble_v12('5f', w_fi_win, w_se_win)), w)['rmse_SE']
    bg_se0 = ES.summary(ES.errors(refs2, _assemble_v12('grp', w_fi_win, w_se_win)), w)['rmse_SE']
    best_se_sc = 0.5 * (b5_se0 + bg_se0)
    for wc4s in (0.0, 0.15, 0.25, 0.35, 0.45, 0.55):
        for wc5s in (0.0, 0.1, 0.2, 0.3, 0.4):
            if wc4s + wc5s > 0.85:
                continue
            s5 = ES.summary(ES.errors(refs2, _assemble_v12('5f', w_fi_win, (wc4s, wc5s))), w)['rmse_SE']
            sg = ES.summary(ES.errors(refs2, _assemble_v12('grp', w_fi_win, (wc4s, wc5s))), w)['rmse_SE']
            if s5 < b5_se0 - 1e-06 and sg < bg_se0 - 1e-06 and (0.5 * (s5 + sg) < best_se_sc):
                best_se_sc, w_se_win = (0.5 * (s5 + sg), (wc4s, wc5s))
    print(f'  -> SE blend={w_se_win} (sc={best_se_sc:.5f})', flush=True)
    w_sw_win = {'FI': 0.0, 'SE': 0.0}
    for src in ('FI', 'SE'):
        b5_s = ES.summary(ES.errors(refs2, _assemble_v12('5f', w_fi_win, w_se_win, w_sw_win)), w)[f'rmse_{src}']
        bg_s = ES.summary(ES.errors(refs2, _assemble_v12('grp', w_fi_win, w_se_win, w_sw_win)), w)[f'rmse_{src}']
        best_s = 0.5 * (b5_s + bg_s)
        for ws in (0.05, 0.1, 0.15, 0.2):
            cw = dict(w_sw_win)
            cw[src] = ws
            s5 = ES.summary(ES.errors(refs2, _assemble_v12('5f', w_fi_win, w_se_win, cw)), w)[f'rmse_{src}']
            sg = ES.summary(ES.errors(refs2, _assemble_v12('grp', w_fi_win, w_se_win, cw)), w)[f'rmse_{src}']
            if s5 < b5_s - 2e-06 and sg < bg_s - 2e-06 and (0.5 * (s5 + sg) < best_s):
                best_s = 0.5 * (s5 + sg)
                w_sw_win[src] = ws
    print(f'\n=== v12 Sweep 3: Sway={w_sw_win} ===', flush=True)
    nn_win = {'FI': ('nn3', 0.0), 'SE': ('nn3', 0.0)}
    for src, kinds, wns in [('FI', ('nn3', 'nn4', 'avg23', 'avg34', 'mix34_70', 'avg123'), (0.04, 0.08, 0.12, 0.16, 0.2)), ('SE', ('nn3', 'nn4', 'avg23', 'avg34', 'mix34_70'), (0.04, 0.08, 0.12, 0.16))]:
        b5_n = ES.summary(ES.errors(refs2, _assemble_v12('5f', w_fi_win, w_se_win, w_sw_win, nn_win)), w)[f'rmse_{src}']
        bg_n = ES.summary(ES.errors(refs2, _assemble_v12('grp', w_fi_win, w_se_win, w_sw_win, nn_win)), w)[f'rmse_{src}']
        best_n, best_ncfg = (0.5 * (b5_n + bg_n), ('nn3', 0.0))
        for nk in kinds:
            for wn in wns:
                cn = dict(nn_win)
                cn[src] = (nk, wn)
                s5 = ES.summary(ES.errors(refs2, _assemble_v12('5f', w_fi_win, w_se_win, w_sw_win, cn)), w)[f'rmse_{src}']
                sg = ES.summary(ES.errors(refs2, _assemble_v12('grp', w_fi_win, w_se_win, w_sw_win, cn)), w)[f'rmse_{src}']
                if s5 < b5_n - 1e-06 and sg < bg_n - 1e-06 and (0.5 * (s5 + sg) < best_n):
                    best_n, best_ncfg = (0.5 * (s5 + sg), (nk, wn))
        nn_win[src] = best_ncfg
    print(f'\n=== v12 Sweep 4: NN={nn_win} ===', flush=True)
    print('\n=== v12 Sweep 5: NO (w_dir, w_hub, w_nn_no) ===', flush=True)
    no_w_win = (b_no_wdir, 0.0, 0.0)
    b5_no_v = ES.summary(ES.errors(refs2, _assemble_v12('5f', w_fi_win, w_se_win, w_sw_win, nn_win, no_w_win)), w)['rmse_NO']
    bg_no_v = ES.summary(ES.errors(refs2, _assemble_v12('grp', w_fi_win, w_se_win, w_sw_win, nn_win, no_w_win)), w)['rmse_NO']
    best_no_sc = 0.5 * (b5_no_v + bg_no_v)
    for wd in (0.0, 0.15, 0.25, 0.35, 0.5):
        for whu in (0.0, 0.15, 0.3, 0.45):
            if wd + whu > 1.0:
                continue
            for wnn in (0.0, 0.08, 0.16, 0.24):
                o5_t = _assemble_v12('5f', w_fi_win, w_se_win, w_sw_win, nn_win, (wd, whu, wnn))
                og_t = _assemble_v12('grp', w_fi_win, w_se_win, w_sw_win, nn_win, (wd, whu, wnn))
                s5 = ES.summary(ES.errors(refs2, o5_t), w)['rmse_NO']
                sg = ES.summary(ES.errors(refs2, og_t), w)['rmse_NO']
                if s5 < b5_no_v - 1e-06 and sg < bg_no_v - 1e-06 and (0.5 * (s5 + sg) < best_no_sc):
                    best_no_sc, no_w_win = (0.5 * (s5 + sg), (wd, whu, wnn))
    print(f'  -> NO weights (w_dir, w_hub, w_nn_no)={no_w_win} (sc={best_no_sc:.5f})', flush=True)
    o_nt = {md: _assemble_v12(md, w_fi_win, w_se_win, w_sw_win, nn_win, no_w_win, tip_taper=False) for md in ('5f', 'grp')}
    o_tt = {md: _assemble_v12(md, w_fi_win, w_se_win, w_sw_win, nn_win, no_w_win, tip_taper=True) for md in ('5f', 'grp')}
    s5_nt, sg_nt = (ES.summary(ES.errors(refs2, o_nt['5f']), w), ES.summary(ES.errors(refs2, o_nt['grp']), w))
    s5_tt, sg_tt = (ES.summary(ES.errors(refs2, o_tt['5f']), w), ES.summary(ES.errors(refs2, o_tt['grp']), w))
    use_tip = s5_tt['rmse'] <= s5_nt['rmse'] + 1e-06 and sg_tt['rmse'] <= sg_nt['rmse'] + 1e-06
    v12_oofs = o_tt if use_tip else o_nt
    v12_s5 = s5_tt if use_tip else s5_nt
    v12_sg = sg_tt if use_tip else sg_nt
    print(f"\nStem v12 Final | use_tip={use_tip} | 5f rmse={v12_s5['rmse']:.5f} (FI={v12_s5['rmse_FI']:.5f}, SE={v12_s5['rmse_SE']:.5f}, NO={v12_s5['rmse_NO']:.5f}, mix={v12_s5['rmse_testmix']:.5f})", flush=True)
    print(f"Stem v12 Final | use_tip={use_tip} | grp rmse={v12_sg['rmse']:.5f} (FI={v12_sg['rmse_FI']:.5f}, SE={v12_sg['rmse_SE']:.5f}, NO={v12_sg['rmse_NO']:.5f}, mix={v12_sg['rmse_testmix']:.5f})", flush=True)
    beats_v11 = v12_s5['rmse'] < v11_s5['rmse'] and v12_sg['rmse'] < v11_sg['rmse'] and (v12_s5['rmse_testmix'] < v11_s5['rmse_testmix']) and (v12_sg['rmse_testmix'] < v11_sg['rmse_testmix']) and (v12_s5['rmse_FI'] <= v11_s5['rmse_FI'] + 0.0001) and (v12_sg['rmse_FI'] <= v11_sg['rmse_FI'] + 0.0001) and (v12_s5['rmse_SE'] <= v11_s5['rmse_SE'] + 0.0001) and (v12_sg['rmse_SE'] <= v11_sg['rmse_SE'] + 0.0001) and (v12_s5['rmse_NO'] <= v11_s5['rmse_NO'] + 0.0001) and (v12_sg['rmse_NO'] <= v11_sg['rmse_NO'] + 0.0001)
    if beats_v11:
        fold_t = {t: zlib.crc32(t.encode()) % 5 for t in sorted(trees)}
        X8_raw, y8_raw, _, g8_raw, _ = SD.train_rows(trees, r)
        f8_raw = np.array([fold_t[t] for t in g8_raw])
        m8_folds = [SD.model().fit(X8_raw[f8_raw != k], y8_raw[f8_raw != k]) for k in range(5)]
        pass
        hx_l, hy_l, hg_l = ([], [], [])
        for tid, gr in r.groupby('TreeID'):
            if tid in trees:
                hx_l.append(EV.honly_feats(trees[tid], tid, gr.Z.values))
                hy_l.append(gr.D.values)
                hg_l += [tid] * len(gr)
        Xh_raw, yh_raw = (np.vstack(hx_l), np.concatenate(hy_l))
        fh_raw = np.array([fold_t[t] for t in hg_l])
        mh_folds = [HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, random_state=0).fit(Xh_raw[fh_raw != k], yh_raw[fh_raw != k]) for k in range(5)]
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
                if s in ('FI', 'SE'):
                    Ft, d0t, tct, ect = S10.fise_feats_v10(tid, t, c2_te[tid], qp_te[tid], zz, (zz, d8), test_w[tid], c6_te[tid], sec_te, sec2_te, cyl4_te, cyl4_te, sway_te)
                    mains, c4s, sws, c5s = ([], [], [], [])
                    Xc5_t, _, c50_t, cal_t, env_t = fise_c5_feats(tid, t, cyl4_te, cyl5_te, w3_te, zz, tct, ect, test_w[tid], c2_te[tid]['zb'])
                    for sv in range(5):
                        dm, dc4, dsw = S11.predict_fi_se_v11_parts(s, Ft, d0t, tct, ect, mods11_folds[sv])
                        mains.append(dm)
                        c4s.append(dc4)
                        sws.append(dsw)
                        c5s.append(predict_fise_c5(s, Xc5_t, c50_t, cal_t, env_t, mods_c5_folds[sv]))
                    d_main = np.mean(mains, axis=0)
                    d_c5 = np.mean(c5s, axis=0)
                    d_sw = np.mean(sws, axis=0)
                    if s == 'FI':
                        if wc2_f > 1e-09:
                            Ft2, d02, _, tc2, ec2 = S8.fise_feats_v8(tid, t, c2_te[tid], qp_te[tid], zz, (zz, d8), test_w[tid], c6_te[tid], sec_te, sec2_te, cyl2_te)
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
                        dt = (1.0 - wn) * dt + wn * _interp_nn4(zz, 'te', tid, nk, nn1_d, nn2_d, nn3_d, nn4_d)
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
                    dt = (1.0 - w_nn_no_f) * dt + w_nn_no_f * np.interp(zz, nn_no_d[f'te_z_{tid}'], nn_no_d[f'te_d_{tid}'])
                return dt
            if use_tip:
                zz, D, z_laz_min, z_laz_max = full_test_grid_and_extend_v12(tid, t, _pred)
            else:
                zz, D, z_laz_min, z_laz_max = S11.full_test_grid_and_extend_v11(tid, t, _pred)
            assert zz.min() <= min(-2.0, z_laz_min) + 1e-06 and zz.max() >= z_laz_max - 1e-06, f'Bad Z bounds on {tid}'
            assert np.all(np.isfinite(D)) and np.all(D > 0) and np.all(np.diff(D) <= 1e-06), f'Invalid stem curve on {tid}'
            te_profs[tid] = (zz, D)
            rows += [(tid, float(a), round(float(b), 5)) for a, b in zip(zz, D)]
        drift_ok = True
        drifts = {}
        print('\n=== Train-vs-Test Alignment vs cyl4 env_c (z <= H) ===', flush=True)
        for src in ('FI', 'SE'):
            tr_diffs = [np.mean(v12_oofs['5f'][t][1][v12_oofs['5f'][t][0] <= float(trees[t]['H'])] - np.interp(v12_oofs['5f'][t][0][v12_oofs['5f'][t][0] <= float(trees[t]['H'])], cyl4_tr[f'{t}_gz'], cyl4_tr[f'{t}_feats'][:, 9])) for t in fise_tr if SD.source_of(t) == src]
            te_diffs = []
            for t in fise_te:
                if SD.source_of(t) != src:
                    continue
                zz_t, dd_t = te_profs[t]
                m = (zz_t >= 0.3) & (zz_t <= float(test[t]['H']))
                te_diffs.append(np.mean(dd_t[m] - np.interp(zz_t[m], cyl4_te[f'{t}_gz'], cyl4_te[f'{t}_feats'][:, 9])))
            drift = float(np.mean(te_diffs) - np.mean(tr_diffs))
            drifts[src] = drift
            print(f'  {src}: drift={drift:+.5f}', flush=True)
            if abs(drift) >= 0.0025:
                drift_ok = False
    else:
        drift_ok = False
        drifts = {}
    out_csv = ROOT / 'preds' / f'stem_{tag}.csv'
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    adopted = bool(beats_v11 and drift_ok)
    if adopted:
        pd.DataFrame(rows, columns=['TreeID', 'Z', 'D']).to_csv(out_csv, index=False)
        print(f'>>> ADOPTED stem_{tag}.csv ({len(rows)} rows, 64/64 trees) in {time.time() - t0:.1f}s', flush=True)
    else:
        print(f'>>> STEM GATE FAILED (beats_v11={beats_v11}, drift_ok={drift_ok}, drifts={drifts}) -> cleanly preserving stem_v11.csv.', flush=True)
        shutil.copy2(ROOT / 'preds' / 'stem_v11.csv', out_csv)
    meta = dict(adopted=adopted, beats_v11=bool(beats_v11), drift_ok=bool(drift_ok), drifts=drifts, v11_5f=v11_s5, v11_grp=v11_sg, v12_5f=v12_s5, v12_grp=v12_sg, cfg=dict(w_fi=list(w_fi_win), w_se=list(w_se_win), w_sway=w_sw_win, nn=nn_win, no_w=list(no_w_win), use_tip=use_tip))
    with open(ROOT / 'preds' / 'stem_v12_meta.json', 'w') as f:
        json.dump(meta, f, indent=2, default=float)


# ==========================================================================
# Stage module: stem_v13.py (v13)
# ==========================================================================

'Phase 4B (v16): Dual-CV Scale-Invariant Stem Pipeline `stem_v13`.\n\nUpgrades over `stem_v12` under strict 5-fold Tree-CV AND Unseen-Group CV (FI LOPO / SE LOSO / NO LOPO):\n  1. Uses Phase-1 centerline-refreshed caches (Tree 226 fixed from neighbor trunk to true trunk)\n     and Phase-3 `v16_pure` top-masked whorl heatmaps.\n  2. Upgrade 3A (FI & SE Scale-Invariant Diameter-Weighted Multiplicative Branch):\n     - Strictly dimensionless/ratio features (NO raw `z`, NO raw `H`, 0% intensity).\n     - Predicts `y_rel = (D_gt - anchor) / max(anchor, 0.03)` with `sample_weight = max(anchor, 0.03)**2`,\n       eliminating upper-crown and thin-stem additive extrapolation bias while preserving exact MSE optimality.\n  3. Upgrade 3B (NO Diameter-Weighted Multiplicative Branch + Upper-Crown Kozak Tip Taper):\n     - Dimensionless 0%-intensity NO features + diameter-weighted `Ridge`/`HuberRegressor` (`sw = d0**2`)\n       plus Dual-CV gated smooth Kozak tip taper above `z_cut_tip`.\n  4. Incorporates `StemCurveNet-v5` (FI/SE) & `StemCurveNet-NO-v2` (NO) — both 0% intensity + scale-jittered —\n     and strictly routes test `shifted_te` trees (`Tree 226`) to `nn5` so stale `nn1..nn4` never leak into `226`.\n  5. Strict Dual-CV Gate vs `stem_v12` + `< 2.5 mm` train-vs-test alignment drift gate + 64/64 `.laz` Z bounds.\n\nUsage:\n  e:\\coda\\.venv\\Scripts\\python.exe src/stem_v13.py v13 v16_pure\n'

os.environ['PYTHONWARNINGS'] = 'ignore'

_iso = S11._iso

_load_opt_npz_v13 = _load_opt_npz_v12

def _rat(col: np.ndarray, scale: np.ndarray, lo: float=-1.5, hi: float=1.5) -> np.ndarray:
    return np.clip(col / scale - 1.0, lo, hi)

def fise_mult_feats(tid, t, cyl4_d, cyl5_d, w3d_d, qp_t, zz, dsr_z, srel_z, hm, zb_h):
    """Build strictly 0%-intensity, dimensionless scale-invariant FI/SE matrix + 4 multiplicative anchors."""
    H = max(float(t['H']), 1.0)
    zr = zz / H
    rem = np.clip(1.0 - zr, 0.0, None)
    rem_t = np.clip((H - zz) / max(0.75 * H, 0.5), 0.0, 2.0)
    gz = cyl4_d[f'{tid}_gz'].astype(np.float64)
    gf = cyl4_d[f'{tid}_feats'].astype(np.float64)
    f3 = cyl4_d[f'{tid}_f3'].astype(np.float64)
    ab = cyl4_d[f'{tid}_taper_ab'].astype(np.float64)
    pz = cyl4_d[f'{tid}_pz'].astype(np.float64)
    pp = cyl4_d[f'{tid}_pipe_prof'].astype(np.float64)
    pg = cyl4_d[f'{tid}_pipe_glob'].astype(np.float64)
    g3 = cyl4_d[f'{tid}_g3'].astype(np.float64)
    gf_g = np.column_stack([np.interp(zz, gz, gf[:, j]) for j in range(gf.shape[1])])
    f3_g = np.column_stack([np.interp(zz, gz, f3[:, j]) for j in range(f3.shape[1])])
    pp_g = np.column_stack([np.interp(zz, pz, pp[:, j]) for j in range(pp.shape[1])])
    gz5 = cyl5_d[f'{tid}_gz'].astype(np.float64)
    f5 = cyl5_d[f'{tid}_v5_f'].astype(np.float64)
    f5_g = np.column_stack([np.interp(zz, gz5, f5[:, j]) for j in range(f5.shape[1])])
    qz, qq = qp_t
    qp_g = np.column_stack([np.interp(zz, qz, qq[:, j]) for j in range(3)])
    w_zb = w3d_d[f'{tid}_zb'].astype(np.float64)
    w_W = w3d_d[f'{tid}_W'].astype(np.float64)
    w_g = np.column_stack([np.interp(zz, w_zb, w_W[:, c]) for c in (0, 1, 2, 5, 8, 10, 11)])
    wh_g = _whorl_ctx(hm, zb_h, zz)
    tap_cyl = ab[0] * rem_t ** ab[1]
    tap_72 = ab[0] * rem_t ** 0.72
    u = np.clip(zr, 0.0, 1.0)
    xk = np.clip((1.0 - np.sqrt(u)) / (1.0 - np.sqrt(0.1)), 0.0, 1.6)
    kozak = ab[2] * xk ** 0.85
    env_c = gf_g[:, 9]
    cal_p15 = f5_g[:, 4]
    env_w3 = f5_g[:, 12]
    c50_w3 = f5_g[:, 0]
    anc = np.maximum(0.5 * env_c + 0.5 * tap_cyl, 0.025)
    dbh_w3 = max(float(np.interp(1.3, gz5, f5[:, 12])), 0.02)
    med_ecc = float(np.median(f5[:, 6]))
    m_up = gz5 / H >= 0.5
    up_clut = float(np.median(f5[m_up, 9])) if m_up.any() else float(np.median(f5[:, 9]))
    cols = [*[_rat(gf_g[:, j], anc) for j in (0, 1, 2, 3, 9, 10)], _rat(tap_cyl, anc), gf_g[:, 4], gf_g[:, 5], np.clip(gf_g[:, 6] / anc, 0.0, 2.0), np.clip(gf_g[:, 7] / anc, 0.0, 2.0), gf_g[:, 8], *[_rat(f3_g[:, j], anc) for j in (4, 5, 7, 8, 11, 2)], f3_g[:, 6], f3_g[:, 10], np.clip(f3_g[:, 15] / max(float(g3[0]), 0.1), 0.0, 2.0), np.clip(f3_g[:, 16] / max(float(g3[1]), 0.1), 0.0, 2.0), *[_rat(f5_g[:, j], anc) for j in (0, 1, 2, 3, 4, 5, 12, 13)], f5_g[:, 6], _rat(f5_g[:, 7], anc), f5_g[:, 8], f5_g[:, 9], f5_g[:, 10], np.clip(f5_g[:, 11] / anc, 0.0, 2.0), _rat(dsr_z, anc), *[_rat(qp_g[:, j], anc) for j in range(3)], np.clip((c50_w3 - cal_p15) / anc, -1.5, 1.5), np.clip((env_w3 - env_c) / anc, -1.5, 1.5), np.clip((env_c - tap_cyl) / anc, -1.5, 1.5), _rat(tap_72, anc), _rat(kozak, anc), srel_z, w_g, wh_g, pp_g[:, 0], pp_g[:, 1], pp_g[:, 2], pp_g[:, 4], zr, rem, rem ** 0.72, (zz >= pg[4]).astype(np.float64), np.clip(c50_w3 / dbh_w3, 0.0, 2.0), np.full(len(zz), med_ecc), np.full(len(zz), up_clut)]
    X = np.column_stack(cols).astype(np.float64)
    anchors = dict(env_c=np.maximum(env_c, 0.03), tap_cyl=np.maximum(tap_cyl, 0.03), env_w3=np.maximum(env_w3, 0.03), cal_p15=np.maximum(cal_p15, 0.03))
    return (X, anchors)

def _fit_anc_head_fi(X, a_vec, dr, mask, seed_off=0):
    anc = np.maximum(a_vec[mask], 0.03)
    sw = anc ** 2
    y_rel = (dr[mask] - anc) / anc
    Xm = X[mask]
    return (make_pipeline(StandardScaler(), Ridge(alpha=60.0)).fit(Xm, y_rel, ridge__sample_weight=sw), make_pipeline(StandardScaler(), Ridge(alpha=200.0)).fit(Xm, y_rel, ridge__sample_weight=sw), HistGradientBoostingRegressor(max_iter=200, learning_rate=0.03, max_leaf_nodes=10, min_samples_leaf=35, l2_regularization=25.0, random_state=21 + seed_off).fit(Xm, y_rel, sample_weight=sw), lgb.LGBMRegressor(n_estimators=220, learning_rate=0.025, num_leaves=10, min_child_samples=35, subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=25.0, random_state=31 + seed_off, n_jobs=6, verbose=-1).fit(Xm, y_rel, sample_weight=sw), lgb.LGBMRegressor(objective='huber', alpha=0.08, n_estimators=220, learning_rate=0.025, num_leaves=10, min_child_samples=35, subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=25.0, random_state=41 + seed_off, n_jobs=6, verbose=-1).fit(Xm, y_rel, sample_weight=sw))

def _fit_anc_head_se(X, a_vec, dr, mask, seed_off=0):
    anc = np.maximum(a_vec[mask], 0.03)
    sw = anc ** 2
    y_rel = (dr[mask] - anc) / anc
    Xm = X[mask]
    return (make_pipeline(StandardScaler(), Ridge(alpha=40.0)).fit(Xm, y_rel, ridge__sample_weight=sw), make_pipeline(StandardScaler(), Ridge(alpha=120.0)).fit(Xm, y_rel, ridge__sample_weight=sw), make_pipeline(StandardScaler(), Ridge(alpha=250.0)).fit(Xm, y_rel, ridge__sample_weight=sw), HistGradientBoostingRegressor(max_iter=120, learning_rate=0.03, max_leaf_nodes=6, min_samples_leaf=25, l2_regularization=25.0, random_state=51 + seed_off).fit(Xm, y_rel, sample_weight=sw))

def fit_fise_mult(X_m, anc_vecs, dr_arr, src_arr, mj):
    mf = mj & (src_arr == 'FI')
    ms = mj & (src_arr == 'SE')
    fi_heads = {ak: _fit_anc_head_fi(X_m, anc_vecs[ak], dr_arr, mf, seed_off=i) for i, ak in enumerate(('env_c', 'tap_cyl', 'env_w3'))}
    se_heads = {ak: _fit_anc_head_se(X_m, anc_vecs[ak], dr_arr, ms, seed_off=i) for i, ak in enumerate(('env_c', 'cal_p15', 'env_w3'))}
    return dict(fi=fi_heads, se=se_heads)

def predict_fise_mult(src, X_m, anc_dict, mods_mult):
    heads = mods_mult['fi'] if src == 'FI' else mods_mult['se']
    preds = []
    for ak, ms in heads.items():
        anc = np.maximum(anc_dict[ak], 0.03)
        rel_p = np.mean([m.predict(X_m) for m in ms], axis=0)
        preds.append(_iso(anc * (1.0 + np.clip(rel_p, -0.4, 0.4))))
    return np.mean(preds, axis=0)

def no_homog_feats(tid, t, no_rich_t, c4_no, nv3_no, zz, d8, dh):
    """Strictly 0%-intensity, homogeneous linear-in-diameter basis (vanishes as z->H, zero intercept)."""
    H = max(float(t['H']), 1.0)
    zr = zz / H
    rem = np.clip(1.0 - zr, 0.0, None)
    r50 = rem ** 0.5
    r72 = rem ** 0.72
    r90 = rem ** 0.9
    r120 = rem ** 1.2
    lq = S3.no_local_q(t, no_rich_t, zz)
    qf = no_rich_t['glob']
    ng = c4_no[f'{tid}_g']
    nz, nf = (c4_no[f'{tid}_z'], c4_no[f'{tid}_f'])
    pz, pf, gv3 = (nv3_no[f'{tid}_gz'], nv3_no[f'{tid}_prof'], nv3_no[f'{tid}_glob'])
    pv = np.column_stack([np.interp(zz, pz, pf[:, j]) for j in range(7)])
    nf21 = np.interp(zz, nz, nf[:, 21])
    nf25 = np.interp(zz, nz, nf[:, 25])
    return np.column_stack([d8, dh, d8 * r72, dh * r72, d8 * zr, dh * zr, lq[:, 0], lq[:, 1], qf[1] * r72, qf[8] * r72, qf[11] * r72, qf[15] * r72, qf[1] * r50, qf[8] * r50, ng[7] * r72, ng[8] * r72, ng[13] * r72, gv3[1] * r72, gv3[1] * r50, gv3[1] * r90, gv3[1] * r120, gv3[2] * r72, gv3[3] * r72, gv3[4] * r72, gv3[9] * r72, gv3[10] * r72, gv3[11] * r72, gv3[12] * r72, gv3[1] * r72 * gv3[18], gv3[1] * r72 * gv3[16], pv[:, 0], pv[:, 1], pv[:, 2], pv[:, 3], pv[:, 6], pv[:, 0] * r50, pv[:, 1] * r72, nf21, nf25]).astype(np.float64)

def fit_no_homog(X_nh, dr_arr, mask):
    """Fit RMS-scaled zero-intercept Ridge models so prediction scales homogeneously with diameter."""
    Xm = X_nh[mask]
    ym = dr_arr[mask]
    rms = np.maximum(np.sqrt(np.mean(Xm ** 2, axis=0)), 0.0001)
    Xn = Xm / rms
    mods = tuple((Ridge(alpha=a, fit_intercept=False).fit(Xn, ym) for a in (2.0, 5.0, 15.0)))
    return (rms, mods)

def predict_no_homog(X_nh, mods_hom):
    rms, mods = mods_hom
    Xn = X_nh / rms
    pred = np.mean([np.maximum(m.predict(Xn), 0.005) for m in mods], axis=0)
    return _iso(pred)

def apply_no_tip_taper(zz, dt, H: float, z_cut_tip: float, p: float, beta: float):
    if beta <= 0.0 or z_cut_tip >= 0.99:
        return dt
    zr = zz / max(H, 1.0)
    m = zr > z_cut_tip
    if not m.any():
        return dt
    out = dt.copy()
    z_c = z_cut_tip * H
    d_c = float(np.interp(z_c, zz, dt))
    rem_tip = np.clip((1.0 - zr[m]) / max(1.0 - z_cut_tip, 0.05), 0.0, 1.0)
    d_koz = np.maximum(d_c * rem_tip ** p, 0.005)
    ramp = np.clip((zr[m] - z_cut_tip) / 0.05, 0.0, 1.0)
    w_k = beta * ramp
    out[m] = (1.0 - w_k) * out[m] + w_k * d_koz
    return _iso(out)

def _interp_nn5(zz, key_prefix, tid, n_kind, nn_dict):
    n1, n2, n3, n4, n5 = (nn_dict['nn1'], nn_dict['nn2'], nn_dict['nn3'], nn_dict['nn4'], nn_dict['nn5'])
    if n_kind == 'nn5':
        return np.interp(zz, n5[f'{key_prefix}_z_{tid}'], n5[f'{key_prefix}_d_{tid}'])
    if n_kind == 'avg35':
        return 0.5 * (np.interp(zz, n3[f'{key_prefix}_z_{tid}'], n3[f'{key_prefix}_d_{tid}']) + np.interp(zz, n5[f'{key_prefix}_z_{tid}'], n5[f'{key_prefix}_d_{tid}']))
    if n_kind == 'avg45':
        return 0.5 * (np.interp(zz, n4[f'{key_prefix}_z_{tid}'], n4[f'{key_prefix}_d_{tid}']) + np.interp(zz, n5[f'{key_prefix}_z_{tid}'], n5[f'{key_prefix}_d_{tid}']))
    if n_kind == 'mix35_50':
        return 0.5 * (np.interp(zz, n3[f'{key_prefix}_z_{tid}'], n3[f'{key_prefix}_d_{tid}']) + np.interp(zz, n5[f'{key_prefix}_z_{tid}'], n5[f'{key_prefix}_d_{tid}']))
    if n_kind == 'mix45_30':
        return 0.7 * np.interp(zz, n4[f'{key_prefix}_z_{tid}'], n4[f'{key_prefix}_d_{tid}']) + 0.3 * np.interp(zz, n5[f'{key_prefix}_z_{tid}'], n5[f'{key_prefix}_d_{tid}'])
    if n_kind == 'mix45_50':
        return 0.5 * (np.interp(zz, n4[f'{key_prefix}_z_{tid}'], n4[f'{key_prefix}_d_{tid}']) + np.interp(zz, n5[f'{key_prefix}_z_{tid}'], n5[f'{key_prefix}_d_{tid}']))
    if n_kind == 'mix45_70':
        return 0.3 * np.interp(zz, n4[f'{key_prefix}_z_{tid}'], n4[f'{key_prefix}_d_{tid}']) + 0.7 * np.interp(zz, n5[f'{key_prefix}_z_{tid}'], n5[f'{key_prefix}_d_{tid}'])
    if n_kind == 'avg345':
        return (np.interp(zz, n3[f'{key_prefix}_z_{tid}'], n3[f'{key_prefix}_d_{tid}']) + np.interp(zz, n4[f'{key_prefix}_z_{tid}'], n4[f'{key_prefix}_d_{tid}']) + np.interp(zz, n5[f'{key_prefix}_z_{tid}'], n5[f'{key_prefix}_d_{tid}'])) / 3.0
    return _interp_nn4(zz, key_prefix, tid, n_kind, n1, n2, n3, n4)

def _print_band_bias_report(title, profs_a, profs_b, trees, refs2):
    """Print height-band & DBH-median split (THIN vs THICK) RMSE/Bias for two OOF dicts."""
    print(f'\n=== {title} (Height-Band & Thin-vs-Thick RMSE/Bias: A -> B) ===', flush=True)
    bands = [(0.0, 5.0), (5.0, 10.0), (10.0, 15.0), (15.0, 20.0), (20.0, 25.0), (25.0, 40.0)]
    for src in ('FI', 'SE', 'NO'):
        tids_s = sorted((t for t in refs2 if t in profs_a and SD.source_of(t) == src))
        dbh_s = {t: float(np.interp(1.3, refs2[t][0], refs2[t][1])) for t in tids_s}
        med_dbh = float(np.median(list(dbh_s.values())))
        print(f'  [{src}] median ref DBH={med_dbh:.3f}m ({len(tids_s)} trees):', flush=True)
        for lo, hi in bands:
            for sub_nm, filt in [('ALL', lambda t: True), ('THIN', lambda t: dbh_s[t] < med_dbh), ('THICK', lambda t: dbh_s[t] >= med_dbh)]:
                ea, eb = ([], [])
                for t in tids_s:
                    if not filt(t):
                        continue
                    zr, dr = refs2[t]
                    h = np.concatenate([[0.6, 1.3], np.arange(2.0, np.floor(zr.max()) + 1e-09, 1.0)])
                    h = h[(h >= zr.min() - 1e-09) & (h <= zr.max() + 1e-09)]
                    mh = (h >= lo - 1e-09) & (h < hi - 1e-09)
                    if not mh.any():
                        continue
                    hm = h[mh]
                    d_ref = np.interp(hm, zr, dr)
                    ea.append(np.interp(hm, *profs_a[t]) - d_ref)
                    eb.append(np.interp(hm, *profs_b[t]) - d_ref)
                if not ea or sum((len(x) for x in ea)) < 8:
                    continue
                aa, bb = (np.concatenate(ea), np.concatenate(eb))
                if sub_nm == 'ALL' or abs(aa.mean()) >= 0.0018 or abs(bb.mean()) >= 0.0018 or (lo >= 15.0):
                    print(f'    Z[{lo:4.1f},{hi:4.1f}) {sub_nm:5s} n={len(aa):3d}: rmse {np.sqrt(np.mean(aa ** 2)):.4f}->{np.sqrt(np.mean(bb ** 2)):.4f} | bias {aa.mean():+.4f}->{bb.mean():+.4f}', flush=True)

def main_v13(tag_arg=None, wtag_arg=None):
    t0 = time.time()
    tag = tag_arg or (sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "v13")
    wtag = wtag_arg or (sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("-") else "v16_pure")
    trees = SD.load('train')
    test = SD.load('test')
    c2_tr = S3.load_c2('train')
    c2_te = S3.load_c2('test')
    refs2, r = ES.read_refs(ES.V2)
    w = ES.test_weights(trees, refs2, test)
    tids_tr = sorted(set(r.TreeID) & set(trees))
    fise_tr = sorted((t for t in tids_tr if SD.source_of(t) in ('FI', 'SE') and t in refs2))
    fise_te = sorted((t for t in test if SD.source_of(t) in ('FI', 'SE')))
    no_tr_tids = sorted((t for t in tids_tr if SD.source_of(t) == 'NO' and t in refs2))
    no_te_tids = sorted((t for t in test if SD.source_of(t) == 'NO'))
    qp_tr = S3.extract_fise_qprof('train', fise_tr, c2_tr)
    qp_te = S3.extract_fise_qprof('test', fise_te, c2_te)
    c6_tr = S4.load_c6_rings('train', fise_tr)
    c6_te = S4.load_c6_rings('test', fise_te)
    load_d = lambda p: dict(np.load(p, allow_pickle=True))
    sec_tr = load_d(ROOT / 'preds' / 'fise_sec_train.npz')
    sec_te = load_d(ROOT / 'preds' / 'fise_sec_test.npz')
    sec2_tr = load_d(ROOT / 'preds' / 'fise_sec_v2_train.npz')
    sec2_te = load_d(ROOT / 'preds' / 'fise_sec_v2_test.npz')
    cyl2_tr = load_d(ROOT / 'preds' / 'stem_cyl_v2_train.npz')
    cyl2_te = load_d(ROOT / 'preds' / 'stem_cyl_v2_test.npz')
    cyl3_tr = load_d(ROOT / 'preds' / 'stem_cyl_v3_train.npz')
    cyl4_tr = load_d(ROOT / 'preds' / 'stem_cyl_v4_train.npz')
    cyl4_te = load_d(ROOT / 'preds' / 'stem_cyl_v4_test.npz')
    cyl5_tr = load_d(ROOT / 'preds' / 'stem_cyl_v5_train.npz')
    cyl5_te = load_d(ROOT / 'preds' / 'stem_cyl_v5_test.npz')
    w3_tr = load_d(ROOT / 'preds' / 'wood3d_prof_train.npz')
    w3_te = load_d(ROOT / 'preds' / 'wood3d_prof_test.npz')
    sway_tr = load_d(ROOT / 'preds' / 'stem_sway_train.npz')
    sway_te = load_d(ROOT / 'preds' / 'stem_sway_test.npz')
    oof_w5f = load_d(ROOT / 'preds' / f'oof_{wtag}.npz')
    grp_w_path = ROOT / 'preds' / f'oof_{wtag}_grp.npz'
    oof_wgrp = load_d(grp_w_path) if grp_w_path.exists() else oof_w5f
    test_w = load_d(ROOT / 'preds' / f'test_heat_{wtag}.npz')
    nn_all = {'nn1': load_d(ROOT / 'preds' / 'stem_nn_fise.npz'), 'nn2': load_d(ROOT / 'preds' / 'stem_nn_v2.npz'), 'nn3': load_d(ROOT / 'preds' / 'stem_nn_v3.npz'), 'nn4': load_d(ROOT / 'preds' / 'stem_nn_v4.npz'), 'nn5': load_d(ROOT / 'preds' / 'stem_nn_v5.npz')}
    shifted_info = json.loads((ROOT / 'preds' / 'v16_shifted_ids.json').read_text()) if (ROOT / 'preds' / 'v16_shifted_ids.json').exists() else {'shifted': []}
    shifted_te = {item['tid'] for item in shifted_info['shifted'] if item['split'] == 'test'}
    print(f'stem_v13 shifted_te NN protection (strictly nn5): {sorted(shifted_te)}', flush=True)
    no_tr = S3.extract_no_rich('train', no_tr_tids, c2_tr)
    no_te = S3.extract_no_rich('test', no_te_tids, c2_te)
    c4_tr = load_d(ROOT / 'preds' / 'no_stem_c4_train.npz')
    c4_te = load_d(ROOT / 'preds' / 'no_stem_c4_test.npz')
    nv3_tr = load_d(ROOT / 'preds' / 'no_stem_v3_train.npz')
    nv3_te = load_d(ROOT / 'preds' / 'no_stem_v3_test.npz')
    c4_te_safe = dict(c4_te)
    for tid in no_te_tids:
        g_arr = c4_te_safe[f'{tid}_g'].copy()
        g_arr[13] = min(float(g_arr[13]), 0.2)
        c4_te_safe[f'{tid}_g'] = g_arr
    zb_no_tr = {t: np.load(ROOT / 'cache_no' / 'train' / f'{t}.npz')['zb'] for t in no_tr_tids}
    zb_no_te = {t: np.load(ROOT / 'cache_no' / 'test' / f'{t}.npz')['zb'] for t in no_te_tids}
    base_oofs = {md: EV7.split_base_profiles(trees, r, md) for md in ('5f', 'grp')}
    _, _, v10_tab_oofs, mods10_c2_folds = S11._run_v8_v10_baselines(trees, fise_tr, no_tr_tids, c2_tr, qp_tr, c6_tr, sec_tr, sec2_tr, cyl2_tr, cyl3_tr, sway_tr, oof_w5f, no_tr, c4_tr, nv3_tr, base_oofs, refs2, w, nn_all['nn1'], nn_all['nn2'], t0)
    v11_parts, c5_parts, fise_mult_parts, no_parts, no_mult_parts = ({}, {}, {}, {}, {})
    mods11_folds, mods_c5_folds, mods_fm_folds = ({}, {}, {})
    mods_no9_folds, mods_nodir_folds, mods_noh_folds, mods_nm_folds = ({}, {}, {}, {})
    for mode in ('5f', 'grp'):
        p8, ph = base_oofs[mode]
        oof_w = oof_w5f if mode == '5f' else oof_wgrp
        split_t = {t: zlib.crc32(t.encode()) % 5 if mode == '5f' else EV7.group_of(t) for t in trees}
        rows_X, rows_y0, rows_ytc, rows_ye, rows_g, rows_s, rows_dr = ([], [], [], [], [], [], [])
        c5_X_l, c5_y50_l, c5_yenv_l, c5_ycal_l = ([], [], [], [])
        fm_X_l, fm_anc_l = ([], {ak: [] for ak in ('env_c', 'tap_cyl', 'env_w3', 'cal_p15')})
        n_safe_c5 = None
        for tid in fise_tr:
            zr, dr = refs2[tid]
            F, d0, tapc, envc = S10.fise_feats_v10(tid, trees[tid], c2_tr[tid], qp_tr[tid], zr, p8[tid], oof_w[tid], c6_tr[tid], sec_tr, sec2_tr, cyl4_tr, cyl4_tr, sway_tr)
            rows_X.append(F)
            rows_y0.append(dr - d0)
            rows_ytc.append(dr - tapc)
            rows_ye.append(dr - envc)
            rows_g += [tid] * len(zr)
            rows_s += [SD.source_of(tid)] * len(zr)
            rows_dr.append(dr)
            Xc5, n_safe_c5, c50_w3, cal_p15, env_w3 = fise_c5_feats(tid, trees[tid], cyl4_tr, cyl5_tr, w3_tr, zr, tapc, envc, oof_w[tid], c2_tr[tid]['zb'])
            c5_X_l.append(Xc5)
            c5_y50_l.append(dr - c50_w3)
            c5_yenv_l.append(dr - env_w3)
            c5_ycal_l.append(dr - cal_p15)
            dsr_r = 2.0 * np.interp(zr, trees[tid]['sz'], trees[tid]['sr'])
            srel_r = np.interp(zr, trees[tid]['sz'], trees[tid]['srel'])
            Xfm, anc_d = fise_mult_feats(tid, trees[tid], cyl4_tr, cyl5_tr, w3_tr, qp_tr[tid], zr, dsr_r, srel_r, oof_w[tid], c2_tr[tid]['zb'])
            fm_X_l.append(Xfm)
            for ak in fm_anc_l:
                fm_anc_l[ak].append(anc_d[ak])
        X_fs = np.vstack(rows_X)
        y0_fs, ytc_fs, ye_fs, dr_fs = map(np.concatenate, (rows_y0, rows_ytc, rows_ye, rows_dr))
        X_c5 = np.vstack(c5_X_l)
        yc50, ycenv, yccal = map(np.concatenate, (c5_y50_l, c5_yenv_l, c5_ycal_l))
        X_fm = np.vstack(fm_X_l)
        anc_fm = {ak: np.concatenate(fm_anc_l[ak]) for ak in fm_anc_l}
        src_fs = np.array(rows_s)
        sp_fs = np.array([split_t[t] for t in rows_g])
        Xs3_l, X17_l, Xv3_l, Xnd_l, Xnh_l, Xhom_l = ([], [], [], [], [], [])
        y_no_l, y_nd_l, dr_no_l, g_no_l = ([], [], [], [])
        for tid in no_tr_tids:
            zr, dr = refs2[tid]
            d8 = np.interp(zr, *p8[tid])
            dh = np.interp(zr, *ph[tid])
            Fs3 = S3.no_feats(trees[tid], no_tr[tid], zr, d8, dh)
            F17 = S7.no_pipe17_feats(tid, trees[tid], no_tr[tid], c4_tr, zr, d8, dh)
            Fv3 = S9.no_v3_feats(tid, trees[tid], no_tr[tid], nv3_tr, zr, d8, dh)
            wh_n = _whorl_ctx(oof_w[tid], zb_no_tr[tid], zr)
            Fhom = no_homog_feats(tid, trees[tid], no_tr[tid], c4_tr, nv3_tr, zr, d8, dh)
            Xs3_l.append(Fs3)
            X17_l.append(F17)
            Xv3_l.append(Fv3)
            Xnd_l.append(S11.no_dir_feats(F17, Fv3))
            Xnh_l.append(np.column_stack([F17, Fv3, wh_n]))
            Xhom_l.append(Fhom)
            y_no_l.append(dr - (0.6 * d8 + 0.4 * dh))
            y_nd_l.append(dr - dh)
            dr_no_l.append(dr)
            g_no_l += [tid] * len(zr)
        Xs3, X17, Xv3, X_nodir, X_nohub, X_nohom = map(np.vstack, (Xs3_l, X17_l, Xv3_l, Xnd_l, Xnh_l, Xhom_l))
        y_no, y_nodir, dr_no = map(np.concatenate, (y_no_l, y_nd_l, dr_no_l))
        sp_no = np.array([split_t[t] for t in g_no_l])
        p_fise, p_c5, p_fm, p_no, p_nm = ({}, {}, {}, {}, {})
        for sv in sorted({split_t[t] for t in fise_tr}):
            mj = sp_fs != sv
            mods11 = S11.fit_fise_v11(X_fs, y0_fs, ytc_fs, ye_fs, src_fs, mj)
            mods_c5 = fit_fise_c5(X_c5, n_safe_c5, yc50, ycenv, yccal, src_fs, mj)
            mods_fm = fit_fise_mult(X_fm, anc_fm, dr_fs, src_fs, mj)
            if mode == '5f':
                mods11_folds[sv] = mods11
                mods_c5_folds[sv] = mods_c5
                mods_fm_folds[sv] = mods_fm
            for tid in [t for t in fise_tr if split_t[t] == sv]:
                zz = ES.grid(trees[tid], 0.5)
                Ft, d0t, tct, ect = S10.fise_feats_v10(tid, trees[tid], c2_tr[tid], qp_tr[tid], zz, p8[tid], oof_w[tid], c6_tr[tid], sec_tr, sec2_tr, cyl4_tr, cyl4_tr, sway_tr)
                src_t = SD.source_of(tid)
                dm, dc4, dsw = S11.predict_fi_se_v11_parts(src_t, Ft, d0t, tct, ect, mods11)
                p_fise[tid] = (zz, dm, dc4, dsw)
                Xt_c5, _, c50_t, cal_t, env_t = fise_c5_feats(tid, trees[tid], cyl4_tr, cyl5_tr, w3_tr, zz, tct, ect, oof_w[tid], c2_tr[tid]['zb'])
                p_c5[tid] = predict_fise_c5(src_t, Xt_c5, c50_t, cal_t, env_t, mods_c5)
                dsr_z = 2.0 * np.interp(zz, trees[tid]['sz'], trees[tid]['sr'])
                srel_z = np.interp(zz, trees[tid]['sz'], trees[tid]['srel'])
                X_fm_t, anc_t = fise_mult_feats(tid, trees[tid], cyl4_tr, cyl5_tr, w3_tr, qp_tr[tid], zz, dsr_z, srel_z, oof_w[tid], c2_tr[tid]['zb'])
                p_fm[tid] = predict_fise_mult(src_t, X_fm_t, anc_t, mods_fm)
        for sv in sorted({split_t[t] for t in no_tr_tids}):
            mn = sp_no != sv
            mods_no9 = S9.fit_no_v9(Xs3, X17, Xv3, y_no, mn)
            mods_nodir = S11.fit_no_dir(X_nodir, y_nodir, mn)
            mods_noh = fit_no_huber(X_nohub, y_nodir, mn)
            mods_nm = fit_no_homog(X_nohom, dr_no, mn)
            if mode == '5f':
                mods_no9_folds[sv] = mods_no9
                mods_nodir_folds[sv] = mods_nodir
                mods_noh_folds[sv] = mods_noh
                mods_nm_folds[sv] = mods_nm
            for tid in [t for t in no_tr_tids if split_t[t] == sv]:
                zz = p8[tid][0]
                d8 = p8[tid][1]
                dh = np.interp(zz, *ph[tid])
                d0n = 0.6 * d8 + 0.4 * dh
                Fs3 = S3.no_feats(trees[tid], no_tr[tid], zz, d8, dh)
                F17 = S7.no_pipe17_feats(tid, trees[tid], no_tr[tid], c4_tr, zz, d8, dh)
                Fv3 = S9.no_v3_feats(tid, trees[tid], no_tr[tid], nv3_tr, zz, d8, dh)
                Fnd = S11.no_dir_feats(F17, Fv3)
                Fnh = np.column_stack([F17, Fv3, _whorl_ctx(oof_w[tid], zb_no_tr[tid], zz)])
                Fhom = no_homog_feats(tid, trees[tid], no_tr[tid], c4_tr, nv3_tr, zz, d8, dh)
                p_no[tid] = (zz, S9.predict_no_v9(d0n, Fs3, F17, Fv3, mods_no9, w_v7=0.55), S11.predict_no_dir(dh, Fnd, mods_nodir), predict_no_huber(dh, Fnh, mods_noh))
                p_nm[tid] = predict_no_homog(Fhom, mods_nm)
        v11_parts[mode] = p_fise
        c5_parts[mode] = p_c5
        fise_mult_parts[mode] = p_fm
        no_parts[mode] = p_no
        no_mult_parts[mode] = p_nm
        print(f'Stem v13 {mode} pass done ({time.time() - t0:.1f}s)', flush=True)
    v12_meta = json.loads((ROOT / 'preds' / 'stem_v12_meta.json').read_text())
    cfg12 = v12_meta['cfg']
    w_fi_12 = tuple(cfg12['w_fi'])
    w_se_12 = tuple(cfg12['w_se'])
    w_sw_12 = cfg12['w_sway']
    nn_12 = {s: tuple(v) for s, v in cfg12['nn'].items()}
    no_w_12 = tuple(cfg12['no_w'])
    tip_12 = bool(cfg12.get('use_tip', True))

    def _assemble_v13(mode, w_mult_fi=0.0, w_mult_se=0.0, nn_picks=None, no_cfg=(0.0, 0.0, 0.0, 0.0), no_tip=(1.0, 0.7, 0.0), tip_taper=True):
        nn_picks = nn_picks or nn_12
        w_dir, w_hub, w_nm, w_nn2 = no_cfg
        zc_t, p_t, b_t = no_tip
        out = {}
        for tid, (zz, dm, dc4, dsw) in v11_parts[mode].items():
            s = SD.source_of(tid)
            dc5 = c5_parts[mode][tid]
            dfm = fise_mult_parts[mode][tid]
            if s == 'FI':
                dc2 = v10_tab_oofs[mode][tid][1]
                dt = w_fi_12[0] * dc2 + w_fi_12[1] * dm + w_fi_12[2] * dc5
                wm = w_mult_fi
            else:
                w_m = max(0.0, 1.0 - w_se_12[0] - w_se_12[1])
                dt = w_m * dm + w_se_12[0] * dc4 + w_se_12[1] * dc5
                wm = w_mult_se
            ws = w_sw_12.get(s, 0.0)
            if ws > 0.0:
                dt = (1.0 - ws) * dt + ws * dsw
            if wm > 0.0:
                dt = (1.0 - wm) * dt + wm * dfm
            nk, wn = nn_picks[s]
            if wn > 0.0:
                dnn = _interp_nn5(zz, mode, tid, nk, nn_all)
                dt = (1.0 - wn) * dt + wn * dnn
            if tip_taper:
                H = float(trees[tid]['H'])
                m_ab = zz > H + 1e-06
                if m_ab.any():
                    d_H = float(np.interp(H, zz, dt))
                    tf = np.clip((zz[m_ab] - H) / 0.5, 0.0, 1.0)
                    dt[m_ab] = np.maximum(d_H * (1.0 - tf) + 0.005 * tf, 0.005)
            out[tid] = (zz, _iso(dt))
        for tid, (zz, d9, ddir, dhub) in no_parts[mode].items():
            dnm = no_mult_parts[mode][tid]
            w_b = max(0.0, 1.0 - w_dir - w_hub - w_nm)
            dt = w_b * d9 + w_dir * ddir + w_hub * dhub + w_nm * dnm
            H = float(trees[tid]['H'])
            dt = apply_no_tip_taper(zz, dt, H, zc_t, p_t, b_t)
            if tip_taper:
                m_ab = zz > H + 1e-06
                if m_ab.any():
                    d_H = float(np.interp(H, zz, dt))
                    tf = np.clip((zz[m_ab] - H) / 0.5, 0.0, 1.0)
                    dt[m_ab] = np.maximum(d_H * (1.0 - tf) + 0.005 * tf, 0.005)
            out[tid] = (zz, _iso(dt))
        return out
    v12_oofs = {md: _assemble_v13(md, 0.0, 0.0, nn_12, (no_w_12[0], no_w_12[1], 0.0, 0.0), (1.0, 0.7, 0.0), tip_12) for md in ('5f', 'grp')}
    v12_s5 = ES.summary(ES.errors(refs2, v12_oofs['5f']), w)
    v12_sg = ES.summary(ES.errors(refs2, v12_oofs['grp']), w)
    print(f"\nRecomputed stem_v12 baseline (v16 whorls) | 5f  rmse={v12_s5['rmse']:.5f} (FI={v12_s5['rmse_FI']:.5f}, SE={v12_s5['rmse_SE']:.5f}, NO={v12_s5['rmse_NO']:.5f}, mix={v12_s5['rmse_testmix']:.5f})", flush=True)
    print(f"Recomputed stem_v12 baseline (v16 whorls) | grp rmse={v12_sg['rmse']:.5f} (FI={v12_sg['rmse_FI']:.5f}, SE={v12_sg['rmse_SE']:.5f}, NO={v12_sg['rmse_NO']:.5f}, mix={v12_sg['rmse_testmix']:.5f})", flush=True)
    for lbl, kw in [('FI+SE mult=1.0', dict(w_mult_fi=1.0, w_mult_se=1.0, nn_picks={'FI': ('nn4', 0.0), 'SE': ('nn3', 0.0)})), ('FI+SE nn5=1.0', dict(nn_picks={'FI': ('nn5', 1.0), 'SE': ('nn5', 1.0)})), ('NO homog=1.0', dict(no_cfg=(0.0, 0.0, 1.0, 0.0)))]:
        s5_d = ES.summary(ES.errors(refs2, _assemble_v13('5f', **kw)), w)
        sg_d = ES.summary(ES.errors(refs2, _assemble_v13('grp', **kw)), w)
        print(f"  Diag {lbl:16s} | 5f FI={s5_d['rmse_FI']:.5f} SE={s5_d['rmse_SE']:.5f} NO={s5_d['rmse_NO']:.5f} | grp FI={sg_d['rmse_FI']:.5f} SE={sg_d['rmse_SE']:.5f} NO={sg_d['rmse_NO']:.5f}", flush=True)
    print('\n=== v13 Sweep 1: FI & SE Diameter-Weighted Multiplicative Branch ===', flush=True)
    w_mult_win = {'FI': 0.0, 'SE': 0.0}
    for src in ('FI', 'SE'):
        b5_0 = ES.summary(ES.errors(refs2, _assemble_v13('5f', 0.0, 0.0, nn_12)), w)[f'rmse_{src}']
        bg_0 = ES.summary(ES.errors(refs2, _assemble_v13('grp', 0.0, 0.0, nn_12)), w)[f'rmse_{src}']
        best_sc, bw = (0.5 * (b5_0 + bg_0), 0.0)
        for wm in np.round(np.arange(0.05, 0.61, 0.05), 2):
            wf_c = float(wm) if src == 'FI' else w_mult_win['FI']
            ws_c = float(wm) if src == 'SE' else w_mult_win['SE']
            s5 = ES.summary(ES.errors(refs2, _assemble_v13('5f', wf_c, ws_c, nn_12)), w)[f'rmse_{src}']
            sg = ES.summary(ES.errors(refs2, _assemble_v13('grp', wf_c, ws_c, nn_12)), w)[f'rmse_{src}']
            if s5 < b5_0 - 1e-06 and sg < bg_0 - 1e-06 and (0.5 * (s5 + sg) < best_sc):
                best_sc, bw = (0.5 * (s5 + sg), float(wm))
        w_mult_win[src] = bw
    print(f'  -> Selected w_mult={w_mult_win}', flush=True)
    print('\n=== v13 Sweep 2: FI & SE Scale-Invariant NN-v5 Blend ===', flush=True)
    nn_win = dict(nn_12)
    wns = (0.04, 0.08, 0.12, 0.16, 0.2, 0.24, 0.3, 0.36, 0.42)
    for src, kinds in [('FI', ('nn4', 'nn5', 'avg45', 'mix45_30', 'mix45_70', 'avg345')), ('SE', ('nn3', 'nn4', 'nn5', 'avg35', 'avg45', 'mix35_50', 'mix45_50'))]:
        b5_0 = ES.summary(ES.errors(refs2, _assemble_v13('5f', w_mult_win['FI'], w_mult_win['SE'], nn_win)), w)[f'rmse_{src}']
        bg_0 = ES.summary(ES.errors(refs2, _assemble_v13('grp', w_mult_win['FI'], w_mult_win['SE'], nn_win)), w)[f'rmse_{src}']
        best_sc, bcfg = (0.5 * (b5_0 + bg_0), nn_win[src])
        for nk in kinds:
            for wn in wns:
                cn = dict(nn_win)
                cn[src] = (nk, float(wn))
                s5 = ES.summary(ES.errors(refs2, _assemble_v13('5f', w_mult_win['FI'], w_mult_win['SE'], cn)), w)[f'rmse_{src}']
                sg = ES.summary(ES.errors(refs2, _assemble_v13('grp', w_mult_win['FI'], w_mult_win['SE'], cn)), w)[f'rmse_{src}']
                if s5 < b5_0 - 1e-06 and sg < bg_0 - 1e-06 and (0.5 * (s5 + sg) < best_sc):
                    best_sc, bcfg = (0.5 * (s5 + sg), (nk, float(wn)))
        nn_win[src] = bcfg
    print(f'  -> Initial NN={nn_win}', flush=True)
    for src in ('FI', 'SE'):
        b5_0 = ES.summary(ES.errors(refs2, _assemble_v13('5f', w_mult_win['FI'], w_mult_win['SE'], nn_win)), w)[f'rmse_{src}']
        bg_0 = ES.summary(ES.errors(refs2, _assemble_v13('grp', w_mult_win['FI'], w_mult_win['SE'], nn_win)), w)[f'rmse_{src}']
        best_sc = 0.5 * (b5_0 + bg_0)
        bw_m, b_wn = (w_mult_win[src], nn_win[src][1])
        nk_f = nn_win[src][0]
        wm_grid = np.round(np.arange(max(0.0, bw_m - 0.1), min(0.6, bw_m + 0.1) + 1e-06, 0.05), 2)
        for wm in wm_grid:
            for wn in wns:
                wf_c = float(wm) if src == 'FI' else w_mult_win['FI']
                ws_c = float(wm) if src == 'SE' else w_mult_win['SE']
                cn = dict(nn_win)
                cn[src] = (nk_f, float(wn))
                s5 = ES.summary(ES.errors(refs2, _assemble_v13('5f', wf_c, ws_c, cn)), w)[f'rmse_{src}']
                sg = ES.summary(ES.errors(refs2, _assemble_v13('grp', wf_c, ws_c, cn)), w)[f'rmse_{src}']
                if s5 < b5_0 - 1e-06 and sg < bg_0 - 1e-06 and (0.5 * (s5 + sg) < best_sc):
                    best_sc, bw_m, b_wn = (0.5 * (s5 + sg), float(wm), float(wn))
                    b5_0, bg_0 = (s5, sg)
        w_mult_win[src] = bw_m
        nn_win[src] = (nk_f, b_wn)
    print(f'  -> Polished w_mult={w_mult_win}, NN={nn_win}', flush=True)
    print('\n=== v13 Sweep 3: Homogeneous Pipe-Model NO + Tip Taper ===', flush=True)
    b5_n0 = ES.summary(ES.errors(refs2, _assemble_v13('5f', w_mult_win['FI'], w_mult_win['SE'], nn_win)), w)['rmse_NO']
    bg_n0 = ES.summary(ES.errors(refs2, _assemble_v13('grp', w_mult_win['FI'], w_mult_win['SE'], nn_win)), w)['rmse_NO']
    no_cfg_win = (no_w_12[0], no_w_12[1], 0.0, 0.0)
    best_n_sc = 0.5 * (b5_n0 + bg_n0)
    for wd in (0.0, 0.15):
        for w_hom in (0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5):
            if wd + w_hom > 1.0:
                continue
            cfg_c = (wd, 0.0, float(w_hom), 0.0)
            s5 = ES.summary(ES.errors(refs2, _assemble_v13('5f', w_mult_win['FI'], w_mult_win['SE'], nn_win, cfg_c)), w)['rmse_NO']
            sg = ES.summary(ES.errors(refs2, _assemble_v13('grp', w_mult_win['FI'], w_mult_win['SE'], nn_win, cfg_c)), w)['rmse_NO']
            if s5 < b5_n0 - 1e-06 and sg < bg_n0 - 1e-06 and (0.5 * (s5 + sg) < best_n_sc):
                best_n_sc, no_cfg_win = (0.5 * (s5 + sg), cfg_c)
    print(f'  -> Selected NO cfg (w_dir, w_hub, w_hom, w_nn_no2)={no_cfg_win} (sc={best_n_sc:.5f})', flush=True)
    b5_nt = ES.summary(ES.errors(refs2, _assemble_v13('5f', w_mult_win['FI'], w_mult_win['SE'], nn_win, no_cfg_win)), w)['rmse_NO']
    bg_nt = ES.summary(ES.errors(refs2, _assemble_v13('grp', w_mult_win['FI'], w_mult_win['SE'], nn_win, no_cfg_win)), w)['rmse_NO']
    no_tip_win = (1.0, 0.7, 0.0)
    best_tip_sc = 0.5 * (b5_nt + bg_nt)
    for zc in (0.78, 0.82, 0.86):
        for pw in (0.65, 0.8):
            for bt in (0.15, 0.25, 0.4):
                tc = (zc, pw, bt)
                s5 = ES.summary(ES.errors(refs2, _assemble_v13('5f', w_mult_win['FI'], w_mult_win['SE'], nn_win, no_cfg_win, tc)), w)['rmse_NO']
                sg = ES.summary(ES.errors(refs2, _assemble_v13('grp', w_mult_win['FI'], w_mult_win['SE'], nn_win, no_cfg_win, tc)), w)['rmse_NO']
                if s5 < b5_nt - 1e-06 and sg < bg_nt - 1e-06 and (0.5 * (s5 + sg) < best_tip_sc):
                    best_tip_sc, no_tip_win = (0.5 * (s5 + sg), tc)
    print(f'  -> Selected NO upper-crown tip taper={no_tip_win} (sc={best_tip_sc:.5f})', flush=True)
    v13_oofs = {md: _assemble_v13(md, w_mult_win['FI'], w_mult_win['SE'], nn_win, no_cfg_win, no_tip_win, True) for md in ('5f', 'grp')}
    v13_s5 = ES.summary(ES.errors(refs2, v13_oofs['5f']), w)
    v13_sg = ES.summary(ES.errors(refs2, v13_oofs['grp']), w)
    print(f"\nStem v13 Final | 5f  rmse={v13_s5['rmse']:.5f} (FI={v13_s5['rmse_FI']:.5f}, SE={v13_s5['rmse_SE']:.5f}, NO={v13_s5['rmse_NO']:.5f}, mix={v13_s5['rmse_testmix']:.5f})", flush=True)
    print(f"Stem v13 Final | grp rmse={v13_sg['rmse']:.5f} (FI={v13_sg['rmse_FI']:.5f}, SE={v13_sg['rmse_SE']:.5f}, NO={v13_sg['rmse_NO']:.5f}, mix={v13_sg['rmse_testmix']:.5f})", flush=True)
    _print_band_bias_report('5f OOF v12 -> v13', v12_oofs['5f'], v13_oofs['5f'], trees, refs2)
    _print_band_bias_report('Unseen-Group OOF v12 -> v13', v12_oofs['grp'], v13_oofs['grp'], trees, refs2)
    beats_v12 = v13_s5['rmse'] < v12_s5['rmse'] and v13_sg['rmse'] < v12_sg['rmse'] and (v13_s5['rmse_testmix'] < v12_s5['rmse_testmix']) and (v13_sg['rmse_testmix'] < v12_sg['rmse_testmix']) and (v13_s5['rmse_FI'] <= v12_s5['rmse_FI'] + 0.0001) and (v13_sg['rmse_FI'] <= v12_sg['rmse_FI'] + 0.0001) and (v13_s5['rmse_SE'] <= v12_s5['rmse_SE'] + 0.0001) and (v13_sg['rmse_SE'] <= v12_sg['rmse_SE'] + 0.0001) and (v13_s5['rmse_NO'] <= v12_s5['rmse_NO'] + 0.0001) and (v13_sg['rmse_NO'] <= v12_sg['rmse_NO'] + 0.0001)
    drifts = {}
    drift_ok = False
    rows = []
    if beats_v12:
        fold_t = {t: zlib.crc32(t.encode()) % 5 for t in sorted(trees)}
        X8_raw, y8_raw, _, g8_raw, _ = SD.train_rows(trees, r)
        f8_raw = np.array([fold_t[t] for t in g8_raw])
        m8_folds = [SD.model().fit(X8_raw[f8_raw != k], y8_raw[f8_raw != k]) for k in range(5)]
        hx_l, hy_l, hg_l = ([], [], [])
        for tid, gr in r.groupby('TreeID'):
            if tid in trees:
                hx_l.append(EV.honly_feats(trees[tid], tid, gr.Z.values))
                hy_l.append(gr.D.values)
                hg_l += [tid] * len(gr)
        Xh_raw, yh_raw = (np.vstack(hx_l), np.concatenate(hy_l))
        fh_raw = np.array([fold_t[t] for t in hg_l])
        mh_folds = [HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, random_state=0).fit(Xh_raw[fh_raw != k], yh_raw[fh_raw != k]) for k in range(5)]
        te_profs = {}
        te_profs_v12 = {}
        for tid in sorted(test):
            t = test[tid]
            s = SD.source_of(tid)

            def _pred_both(zz, with_v13=True):
                F8, dfit = SD.feats(t, tid, zz)
                d8 = np.mean([np.maximum(dfit + m.predict(F8), 0.001) for m in m8_folds], axis=0)
                if s in ('FI', 'SE'):
                    Ft, d0t, tct, ect = S10.fise_feats_v10(tid, t, c2_te[tid], qp_te[tid], zz, (zz, d8), test_w[tid], c6_te[tid], sec_te, sec2_te, cyl4_te, cyl4_te, sway_te)
                    mains, c4s, c5s, fms = ([], [], [], [])
                    Xc5_t, _, c50_t, cal_t, env_t = fise_c5_feats(tid, t, cyl4_te, cyl5_te, w3_te, zz, tct, ect, test_w[tid], c2_te[tid]['zb'])
                    dsr_z = 2.0 * np.interp(zz, t['sz'], t['sr'])
                    srel_z = np.interp(zz, t['sz'], t['srel'])
                    X_fm_t, anc_t = fise_mult_feats(tid, t, cyl4_te, cyl5_te, w3_te, qp_te[tid], zz, dsr_z, srel_z, test_w[tid], c2_te[tid]['zb'])
                    for sv in range(5):
                        dm, dc4, _ = S11.predict_fi_se_v11_parts(s, Ft, d0t, tct, ect, mods11_folds[sv])
                        mains.append(dm)
                        c4s.append(dc4)
                        c5s.append(predict_fise_c5(s, Xc5_t, c50_t, cal_t, env_t, mods_c5_folds[sv]))
                        if with_v13 and w_mult_win[s] > 0.0:
                            fms.append(predict_fise_mult(s, X_fm_t, anc_t, mods_fm_folds[sv]))
                    d_main = np.mean(mains, axis=0)
                    d_c5 = np.mean(c5s, axis=0)
                    if s == 'FI':
                        if w_fi_12[0] > 1e-09:
                            Ft2, d02, _, tc2, ec2 = S8.fise_feats_v8(tid, t, c2_te[tid], qp_te[tid], zz, (zz, d8), test_w[tid], c6_te[tid], sec_te, sec2_te, cyl2_te)
                            d_c2 = np.mean([S11.predict_fi_c2(Ft2, d02, tc2, ec2, mods10_c2_folds[sv]) for sv in range(5)], axis=0)
                        else:
                            d_c2 = np.zeros_like(d_main)
                        dt = w_fi_12[0] * d_c2 + w_fi_12[1] * d_main + w_fi_12[2] * d_c5
                    else:
                        dt = max(0.0, 1.0 - w_se_12[0] - w_se_12[1]) * d_main + w_se_12[0] * np.mean(c4s, axis=0) + w_se_12[1] * d_c5
                    if with_v13 and w_mult_win[s] > 0.0:
                        dt = (1.0 - w_mult_win[s]) * dt + w_mult_win[s] * np.mean(fms, axis=0)
                    nk, wn = nn_win[s] if with_v13 else nn_12[s]
                    if tid in shifted_te:
                        nk = 'nn5'
                    if wn > 0.0:
                        dt = (1.0 - wn) * dt + wn * _interp_nn5(zz, 'te', tid, nk, nn_all)
                    return dt
                Fh = EV.honly_feats(t, tid, zz)
                dh = np.mean([np.maximum(m.predict(Fh), 0.001) for m in mh_folds], axis=0)
                d0n = 0.6 * d8 + 0.4 * dh
                Fs3 = S3.no_feats(t, no_te[tid], zz, d8, dh)
                F17 = S7.no_pipe17_feats(tid, t, no_te[tid], c4_te_safe, zz, d8, dh)
                Fv3 = S9.no_v3_feats(tid, t, no_te[tid], nv3_te, zz, d8, dh)
                d_no9 = np.mean([S9.predict_no_v9(d0n, Fs3, F17, Fv3, mods_no9_folds[sv], w_v7=0.55) for sv in range(5)], axis=0)
                if not with_v13:
                    return d_no9
                Fnd = S11.no_dir_feats(F17, Fv3)
                d_dir = np.mean([S11.predict_no_dir(dh, Fnd, mods_nodir_folds[sv]) for sv in range(5)], axis=0)
                Fhom = no_homog_feats(tid, t, no_te[tid], c4_te_safe, nv3_te, zz, d8, dh)
                d_nm = np.mean([predict_no_homog(Fhom, mods_nm_folds[sv]) for sv in range(5)], axis=0)
                wd_f, _, wnm_f, _ = no_cfg_win
                wb_f = max(0.0, 1.0 - wd_f - wnm_f)
                dt = wb_f * d_no9 + wd_f * d_dir + wnm_f * d_nm
                dt = apply_no_tip_taper(zz, dt, float(t['H']), *no_tip_win)
                return dt
            zz, D, z_laz_min, z_laz_max = full_test_grid_and_extend_v12(tid, t, lambda zq: _pred_both(zq, True))
            assert zz.min() <= min(-2.0, z_laz_min) + 1e-06 and zz.max() >= z_laz_max - 1e-06, f'Bad Z bounds on {tid}'
            assert np.all(np.isfinite(D)) and np.all(D > 0) and np.all(np.diff(D) <= 1e-06), f'Invalid stem curve on {tid}'
            te_profs[tid] = (zz, D)
            rows += [(tid, float(a), round(float(b), 5)) for a, b in zip(zz, D)]
            zz12, D12, _, _ = full_test_grid_and_extend_v12(tid, t, lambda zq: _pred_both(zq, False))
            te_profs_v12[tid] = (zz12, D12)
        drift_ok = True
        print('\n=== Train-vs-Test Alignment vs cyl4 env_c (z <= H) ===', flush=True)
        for src in ('FI', 'SE'):
            tr_diffs = [np.mean(v13_oofs['5f'][t][1][v13_oofs['5f'][t][0] <= float(trees[t]['H'])] - np.interp(v13_oofs['5f'][t][0][v13_oofs['5f'][t][0] <= float(trees[t]['H'])], cyl4_tr[f'{t}_gz'], cyl4_tr[f'{t}_feats'][:, 9])) for t in fise_tr if SD.source_of(t) == src]
            te_diffs = []
            for t in fise_te:
                if SD.source_of(t) != src:
                    continue
                zz_t, dd_t = te_profs[t]
                m = (zz_t >= 0.3) & (zz_t <= float(test[t]['H']))
                te_diffs.append(np.mean(dd_t[m] - np.interp(zz_t[m], cyl4_te[f'{t}_gz'], cyl4_te[f'{t}_feats'][:, 9])))
            drift = float(np.mean(te_diffs) - np.mean(tr_diffs))
            drifts[src] = drift
            print(f'  {src}: drift={drift:+.5f}', flush=True)
            if abs(drift) >= 0.0025:
                drift_ok = False
        print('\n=== Test (pred - cyl4_env_c) by Height Band: v12_on_v16 -> v13 ===', flush=True)
        for src in ('FI', 'SE'):
            for lo, hi in [(1.0, 5.0), (5.0, 10.0), (10.0, 15.0), (15.0, 20.0), (20.0, 25.0)]:
                d12_l, d13_l = ([], [])
                for t in fise_te:
                    if SD.source_of(t) != src:
                        continue
                    H = float(test[t]['H'])
                    zz_t, dd_13 = te_profs[t]
                    _, dd_12 = te_profs_v12[t]
                    m = (zz_t >= lo) & (zz_t < hi) & (zz_t <= H)
                    if m.any():
                        e4 = np.interp(zz_t[m], cyl4_te[f'{t}_gz'], cyl4_te[f'{t}_feats'][:, 9])
                        d12_l.append(dd_12[m] - e4)
                        d13_l.append(dd_13[m] - e4)
                if d13_l:
                    print(f'  {src} Z[{lo:2.0f},{hi:2.0f}): v12-env4={np.mean(np.concatenate(d12_l)):+.4f} -> v13-env4={np.mean(np.concatenate(d13_l)):+.4f}', flush=True)
        if '226' in te_profs:
            z2, d2 = te_profs['226']
            s_v12_old = pd.read_csv(ROOT / 'preds' / 'stem_v12.csv')
            s_226_old = s_v12_old[s_v12_old['TreeID'].astype(str) == '226']
            d13_old = float(np.interp(1.3, s_226_old['Z'].values, s_226_old['D'].values))
            d13_new = float(np.interp(1.3, z2, d2))
            e4_13 = float(np.interp(1.3, cyl4_te['226_gz'], cyl4_te['226_feats'][:, 9]))
            print(f'\n[SANITY Tree 226] D(1.3): v12_stale={d13_old:.4f}m -> v13={d13_new:.4f}m (refreshed cyl4 env_c@1.3={e4_13:.4f}m)', flush=True)
        print('\n=== NO Test Profiles (v12 -> v13) ===', flush=True)
        for tid in [t for t in no_te_tids if t in ('plot11_tree16', 'plot21_tree2', 'plot23_tree10')]:
            zz_t, dd_13 = te_profs[tid]
            _, dd_12 = te_profs_v12[tid]
            H = float(test[tid]['H'])
            hs = [h for h in (0.6, 1.3, 5.0, 10.0, 15.0, 20.0, round(H, 1)) if h <= zz_t.max()]
            p12_h = [round(float(np.interp(h, *te_profs_v12[tid])), 3) for h in hs]
            p13_h = [round(float(np.interp(h, zz_t, dd_13)), 3) for h in hs]
            print(f'  {tid:15s} H={H:.2f}: Z={hs} | v12={p12_h} -> v13={p13_h}', flush=True)
    out_csv = ROOT / 'preds' / f'stem_{tag}.csv'
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    adopted = bool(beats_v12 and drift_ok)
    if adopted:
        pd.DataFrame(rows, columns=['TreeID', 'Z', 'D']).to_csv(out_csv, index=False)
        print(f'\n>>> ADOPTED stem_{tag}.csv ({len(rows)} rows, 64/64 trees) in {time.time() - t0:.1f}s', flush=True)
    else:
        print(f'\n>>> STEM GATE FAILED (beats_v12={beats_v12}, drift_ok={drift_ok}, drifts={drifts}) -> preserving stem_v12.csv', flush=True)
        shutil.copy2(ROOT / 'preds' / 'stem_v12.csv', out_csv)
    meta = dict(adopted=adopted, beats_v12=bool(beats_v12), drift_ok=bool(drift_ok), drifts=drifts, v12_5f=v12_s5, v12_grp=v12_sg, v13_5f=v13_s5, v13_grp=v13_sg, cfg=dict(w_mult=w_mult_win, nn={s: [nn_win[s][0], nn_win[s][1]] for s in ('FI', 'SE')}, no_cfg=list(no_cfg_win), no_tip=list(no_tip_win)))
    with open(ROOT / 'preds' / f'stem_{tag}_meta.json', 'w') as f:
        json.dump(meta, f, indent=2, default=float)

S12 = SimpleNamespace(KEEP_FI_C5=KEEP_FI_C5, _interp_nn4=_interp_nn4, _load_opt_npz=_load_opt_npz_v12, _whorl_ctx=_whorl_ctx, fise_c5_feats=fise_c5_feats, fit_fise_c5=fit_fise_c5, fit_no_huber=fit_no_huber, full_test_grid_and_extend_v12=full_test_grid_and_extend_v12, main=main_v12, predict_fise_c5=predict_fise_c5, predict_no_huber=predict_no_huber)
S13 = SimpleNamespace(_fit_anc_head_fi=_fit_anc_head_fi, _fit_anc_head_se=_fit_anc_head_se, _interp_nn5=_interp_nn5, _iso=_iso, _load_opt_npz=_load_opt_npz_v13, _print_band_bias_report=_print_band_bias_report, _rat=_rat, apply_no_tip_taper=apply_no_tip_taper, fise_mult_feats=fise_mult_feats, fit_fise_mult=fit_fise_mult, fit_no_homog=fit_no_homog, main=main_v13, no_homog_feats=no_homog_feats, predict_fise_mult=predict_fise_mult, predict_no_homog=predict_no_homog)

if __name__ == "__main__":
    if "--stage" not in sys.argv and ("-h" in sys.argv or "--help" in sys.argv):
        print("usage:", Path(sys.argv[0]).name, "--stage {v12,v13} [stage args...]")
        raise SystemExit(0)
    _ap = argparse.ArgumentParser(add_help=False)
    _ap.add_argument("--stage", choices=["v12", "v13"], required=True)
    _a, _rest = _ap.parse_known_args()
    sys.argv = [sys.argv[0], *_rest]
    if _a.stage == "v12":
        main_v12()
    elif _a.stage == "v13":
        main_v13()
