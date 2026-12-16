"""Dual-CV targeted stem polish models stem_v14 (NO tip + FI 3xx) and stem_v15 (gated on v18_pure)."""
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

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
from stem_extract import SD, ES, EV, ES7 as EV7
from stem_helpers import S3, S4, S7, S8, S9, S10, S11
from stem_v12_v13 import S12, S13

warnings.filterwarnings("ignore")


# ==========================================================================
# Stage module: stem_v14.py (v14)
# ==========================================================================

'Phase 5 (v17): Targeted Stem Polish (`stem_v14.py`, Strictly Dual-CV Gated vs `stem_v13`).\n\nUpgrades over `stem_v13`:\n  1. Consumes `v17_pure` whorl heatmaps (`oof_v17_pure*.npz`, `test_heat_v17_pure.npz`).\n  2. Sets `n_jobs = 1` on cached fold estimators before single-tree test inference (eliminating\n     per-tree ExtraTrees thread-pool spawn overhead).\n  3. Expands the NO Homogeneous Pipe-Model (`fit_intercept=False` Ridge + Huber) & upper-crown\n     Kozak tip taper (`zc 0.72..0.84`, `p 0.75..1.05`, `beta 0.30..0.75`) to address the +6..+13 mm\n     positive bias at `Z = 24..31 m` observed in `v16_visual_3.png`.\n  4. Strict Dual-CV Gate vs verified `stem_v13` (`5f 0.0093818 / grp 0.0091774`) + `< 2.5 mm` drift\n     + `Tree 226` protection + 64/64 `.laz` Z bounds. If gate fails, cleanly preserves `stem_v13.csv`.\n\nUsage:\n  e:\\coda\\.venv\\Scripts\\python.exe src/stem_v14.py v14 v17_pure\n'

os.environ['PYTHONWARNINGS'] = 'ignore'

_iso = S11._iso

def _set_n_jobs_one(obj, seen=None):
    if seen is None:
        seen = set()
    oid = id(obj)
    if oid in seen:
        return
    seen.add(oid)
    if isinstance(obj, (tuple, list)):
        for x in obj:
            _set_n_jobs_one(x, seen)
    elif isinstance(obj, dict):
        for x in obj.values():
            _set_n_jobs_one(x, seen)
    else:
        if hasattr(obj, 'n_jobs'):
            try:
                obj.n_jobs = 1
            except Exception:
                pass
        if hasattr(obj, 'estimators_'):
            _set_n_jobs_one(obj.estimators_, seen)
        if hasattr(obj, 'steps'):
            _set_n_jobs_one(obj.steps, seen)

def fit_no_homog_v14(X_nh, dr_arr, mask):
    """Fit RMS-scaled zero-intercept Ridge + Huber models so prediction scales homogeneously with D."""
    Xm = X_nh[mask]
    ym = dr_arr[mask]
    rms = np.maximum(np.sqrt(np.mean(Xm ** 2, axis=0)), 0.0001)
    Xn = Xm / rms
    ridges = tuple((Ridge(alpha=a, fit_intercept=False).fit(Xn, ym) for a in (2.0, 5.0, 15.0)))
    hub = HuberRegressor(fit_intercept=False, alpha=5.0, epsilon=1.35, max_iter=1000).fit(Xn, ym)
    return (rms, ridges, hub)

def predict_no_homog_v14(X_nh, mods_hom, w_hub=0.25):
    rms, ridges, hub = mods_hom
    Xn = X_nh / rms
    pr_r = np.mean([np.maximum(m.predict(Xn), 0.005) for m in ridges], axis=0)
    pr_h = np.maximum(hub.predict(Xn), 0.005)
    return _iso((1.0 - w_hub) * pr_r + w_hub * pr_h)

def _print_no_tall_bands(title, profs_a, profs_b, refs2):
    print(f'\n=== {title} (NO Upper-Stem Height-Band RMSE/Bias: v13 -> v14) ===', flush=True)
    no_ids = sorted((t for t in refs2 if t in profs_a and SD.source_of(t) == 'NO'))
    for lo, hi in [(0.0, 10.0), (10.0, 20.0), (20.0, 24.0), (24.0, 28.0), (28.0, 36.0)]:
        ea, eb = ([], [])
        for t in no_ids:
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
        if ea:
            aa, bb = (np.concatenate(ea), np.concatenate(eb))
            print(f'  NO Z[{lo:4.1f},{hi:4.1f}) n={len(aa):3d}: rmse {np.sqrt(np.mean(aa ** 2)):.4f}->{np.sqrt(np.mean(bb ** 2)):.4f} | bias {aa.mean():+.4f}->{bb.mean():+.4f}', flush=True)

def main_v14(tag_arg=None, wtag_arg=None):
    t0 = time.time()
    tag = tag_arg or (sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "v14")
    wtag = wtag_arg or (sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("-") else "v17_pure")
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
    v11_parts, c5_parts, fise_mult_parts, no_parts, no_hom0_parts, no_homh_parts = ({}, {}, {}, {}, {}, {})
    mods11_folds, mods_c5_folds, mods_fm_folds = ({}, {}, {})
    mods_no9_folds, mods_nodir_folds, mods_noh_folds, mods_nm14_folds = ({}, {}, {}, {})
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
            Xc5, n_safe_c5, c50_w3, cal_p15, env_w3 = S12.fise_c5_feats(tid, trees[tid], cyl4_tr, cyl5_tr, w3_tr, zr, tapc, envc, oof_w[tid], c2_tr[tid]['zb'])
            c5_X_l.append(Xc5)
            c5_y50_l.append(dr - c50_w3)
            c5_yenv_l.append(dr - env_w3)
            c5_ycal_l.append(dr - cal_p15)
            dsr_r = 2.0 * np.interp(zr, trees[tid]['sz'], trees[tid]['sr'])
            srel_r = np.interp(zr, trees[tid]['sz'], trees[tid]['srel'])
            Xfm, anc_d = S13.fise_mult_feats(tid, trees[tid], cyl4_tr, cyl5_tr, w3_tr, qp_tr[tid], zr, dsr_r, srel_r, oof_w[tid], c2_tr[tid]['zb'])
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
            wh_n = S12._whorl_ctx(oof_w[tid], zb_no_tr[tid], zr)
            Fhom = S13.no_homog_feats(tid, trees[tid], no_tr[tid], c4_tr, nv3_tr, zr, d8, dh)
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
        p_fise, p_c5, p_fm, p_no, p_nm0, p_nmh = ({}, {}, {}, {}, {}, {})
        for sv in sorted({split_t[t] for t in fise_tr}):
            mj = sp_fs != sv
            mods11 = S11.fit_fise_v11(X_fs, y0_fs, ytc_fs, ye_fs, src_fs, mj)
            mods_c5 = S12.fit_fise_c5(X_c5, n_safe_c5, yc50, ycenv, yccal, src_fs, mj)
            mods_fm = S13.fit_fise_mult(X_fm, anc_fm, dr_fs, src_fs, mj)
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
                Xt_c5, _, c50_t, cal_t, env_t = S12.fise_c5_feats(tid, trees[tid], cyl4_tr, cyl5_tr, w3_tr, zz, tct, ect, oof_w[tid], c2_tr[tid]['zb'])
                p_c5[tid] = S12.predict_fise_c5(src_t, Xt_c5, c50_t, cal_t, env_t, mods_c5)
                dsr_z = 2.0 * np.interp(zz, trees[tid]['sz'], trees[tid]['sr'])
                srel_z = np.interp(zz, trees[tid]['sz'], trees[tid]['srel'])
                X_fm_t, anc_t = S13.fise_mult_feats(tid, trees[tid], cyl4_tr, cyl5_tr, w3_tr, qp_tr[tid], zz, dsr_z, srel_z, oof_w[tid], c2_tr[tid]['zb'])
                p_fm[tid] = S13.predict_fise_mult(src_t, X_fm_t, anc_t, mods_fm)
        for sv in sorted({split_t[t] for t in no_tr_tids}):
            mn = sp_no != sv
            mods_no9 = S9.fit_no_v9(Xs3, X17, Xv3, y_no, mn)
            mods_nodir = S11.fit_no_dir(X_nodir, y_nodir, mn)
            mods_noh = S12.fit_no_huber(X_nohub, y_nodir, mn)
            mods_nm14 = fit_no_homog_v14(X_nohom, dr_no, mn)
            if mode == '5f':
                mods_no9_folds[sv] = mods_no9
                mods_nodir_folds[sv] = mods_nodir
                mods_noh_folds[sv] = mods_noh
                mods_nm14_folds[sv] = mods_nm14
            for tid in [t for t in no_tr_tids if split_t[t] == sv]:
                zz = p8[tid][0]
                d8 = p8[tid][1]
                dh = np.interp(zz, *ph[tid])
                d0n = 0.6 * d8 + 0.4 * dh
                Fs3 = S3.no_feats(trees[tid], no_tr[tid], zz, d8, dh)
                F17 = S7.no_pipe17_feats(tid, trees[tid], no_tr[tid], c4_tr, zz, d8, dh)
                Fv3 = S9.no_v3_feats(tid, trees[tid], no_tr[tid], nv3_tr, zz, d8, dh)
                Fnd = S11.no_dir_feats(F17, Fv3)
                Fnh = np.column_stack([F17, Fv3, S12._whorl_ctx(oof_w[tid], zb_no_tr[tid], zz)])
                Fhom = S13.no_homog_feats(tid, trees[tid], no_tr[tid], c4_tr, nv3_tr, zz, d8, dh)
                p_no[tid] = (zz, S9.predict_no_v9(d0n, Fs3, F17, Fv3, mods_no9, w_v7=0.55), S11.predict_no_dir(dh, Fnd, mods_nodir), S12.predict_no_huber(dh, Fnh, mods_noh))
                p_nm0[tid] = predict_no_homog_v14(Fhom, mods_nm14, w_hub=0.0)
                p_nmh[tid] = predict_no_homog_v14(Fhom, mods_nm14, w_hub=0.25)
        v11_parts[mode] = p_fise
        c5_parts[mode] = p_c5
        fise_mult_parts[mode] = p_fm
        no_parts[mode] = p_no
        no_hom0_parts[mode] = p_nm0
        no_homh_parts[mode] = p_nmh
        print(f'Stem v14 {mode} pass done ({time.time() - t0:.1f}s)', flush=True)
    v12_meta = json.loads((ROOT / 'preds' / 'stem_v12_meta.json').read_text())
    cfg12 = v12_meta['cfg']
    w_fi_12 = tuple(cfg12['w_fi'])
    w_se_12 = tuple(cfg12['w_se'])
    w_sw_12 = cfg12['w_sway']
    tip_12 = bool(cfg12.get('use_tip', True))
    v13_meta = json.loads((ROOT / 'preds' / 'stem_v13_meta.json').read_text())
    cfg13 = v13_meta['cfg']
    wm_13 = cfg13['w_mult']
    nn_13 = {s: tuple(v) for s, v in cfg13['nn'].items()}
    noc_13 = tuple(cfg13['no_cfg'])
    tip_13 = tuple(cfg13['no_tip'])

    def _assemble_v14(mode, w_mult_fi=0.0, w_mult_se=0.0, nn_picks=None, no_cfg=(0.0, 0.0, 0.25, 0.0), no_tip=(0.82, 0.8, 0.4), w_hub=0.0):
        nn_picks = nn_picks or nn_13
        w_dir, w_hub_12, w_nm, _ = no_cfg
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
                dt = (1.0 - wn) * dt + wn * S13._interp_nn5(zz, mode, tid, nk, nn_all)
            if tip_12:
                H = float(trees[tid]['H'])
                m_ab = zz > H + 1e-06
                if m_ab.any():
                    d_H = float(np.interp(H, zz, dt))
                    tf = np.clip((zz[m_ab] - H) / 0.5, 0.0, 1.0)
                    dt[m_ab] = np.maximum(d_H * (1.0 - tf) + 0.005 * tf, 0.005)
            out[tid] = (zz, _iso(dt))
        for tid, (zz, d9, ddir, dhub) in no_parts[mode].items():
            dnm = no_homh_parts[mode][tid] if w_hub > 0.0 else no_hom0_parts[mode][tid]
            w_b = max(0.0, 1.0 - w_dir - w_hub_12 - w_nm)
            dt = w_b * d9 + w_dir * ddir + w_hub_12 * dhub + w_nm * dnm
            H = float(trees[tid]['H'])
            dt = S13.apply_no_tip_taper(zz, dt, H, zc_t, p_t, b_t)
            if tip_12:
                m_ab = zz > H + 1e-06
                if m_ab.any():
                    d_H = float(np.interp(H, zz, dt))
                    tf = np.clip((zz[m_ab] - H) / 0.5, 0.0, 1.0)
                    dt[m_ab] = np.maximum(d_H * (1.0 - tf) + 0.005 * tf, 0.005)
            out[tid] = (zz, _iso(dt))
        return out
    v13_re_5f = _assemble_v14('5f', wm_13['FI'], wm_13['SE'], nn_13, noc_13, tip_13, 0.0)
    v13_re_grp = _assemble_v14('grp', wm_13['FI'], wm_13['SE'], nn_13, noc_13, tip_13, 0.0)
    v13_s5 = ES.summary(ES.errors(refs2, v13_re_5f), w)
    v13_sg = ES.summary(ES.errors(refs2, v13_re_grp), w)
    rec13_5f = v13_meta['v13_5f']
    rec13_grp = v13_meta['v13_grp']
    print(f"\nstem_v13 Recorded | 5f={rec13_5f['rmse']:.5f} (NO={rec13_5f['rmse_NO']:.5f}) | grp={rec13_grp['rmse']:.5f} (NO={rec13_grp['rmse_NO']:.5f})", flush=True)
    print(f"stem_v13 w/ v17  | 5f={v13_s5['rmse']:.5f} (FI={v13_s5['rmse_FI']:.5f} SE={v13_s5['rmse_SE']:.5f} NO={v13_s5['rmse_NO']:.5f}) | grp={v13_sg['rmse']:.5f} (FI={v13_sg['rmse_FI']:.5f} SE={v13_sg['rmse_SE']:.5f} NO={v13_sg['rmse_NO']:.5f})", flush=True)
    print('\n=== v14 Sweep: NO Homogeneous Pipe-Model & Expanded Kozak Tip Taper ===', flush=True)
    b5_n0 = min(v13_s5['rmse_NO'], rec13_5f['rmse_NO'])
    bg_n0 = min(v13_sg['rmse_NO'], rec13_grp['rmse_NO'])
    best_no_w = (noc_13[2], 0.0)
    best_sc_n = 0.5 * (v13_s5['rmse_NO'] + v13_sg['rmse_NO'])
    for wh_mix in (0.0, 0.25):
        for w_hom in (0.0, 0.15, 0.25, 0.35, 0.45, 0.55):
            cfg_c = (0.0, 0.0, float(w_hom), 0.0)
            s5 = ES.summary(ES.errors(refs2, _assemble_v14('5f', wm_13['FI'], wm_13['SE'], nn_13, cfg_c, tip_13, wh_mix)), w)['rmse_NO']
            sg = ES.summary(ES.errors(refs2, _assemble_v14('grp', wm_13['FI'], wm_13['SE'], nn_13, cfg_c, tip_13, wh_mix)), w)['rmse_NO']
            if s5 < b5_n0 + 1e-06 and sg < bg_n0 + 1e-06 and (0.5 * (s5 + sg) < best_sc_n):
                best_sc_n, best_no_w = (0.5 * (s5 + sg), (float(w_hom), wh_mix))
    noc_win = (0.0, 0.0, best_no_w[0], 0.0)
    whub_win = best_no_w[1]
    print(f'  -> Selected w_hom={noc_win[2]:.2f}, w_hub={whub_win:.2f} (NO mean={best_sc_n:.5f})', flush=True)
    b5_nt = ES.summary(ES.errors(refs2, _assemble_v14('5f', wm_13['FI'], wm_13['SE'], nn_13, noc_win, tip_13, whub_win)), w)['rmse_NO']
    bg_nt = ES.summary(ES.errors(refs2, _assemble_v14('grp', wm_13['FI'], wm_13['SE'], nn_13, noc_win, tip_13, whub_win)), w)['rmse_NO']
    tip_win = tip_13
    best_sc_t = 0.5 * (b5_nt + bg_nt)
    for zc in (0.72, 0.76, 0.8, 0.84):
        for pw in (0.75, 0.85, 0.95, 1.05):
            for bt in (0.3, 0.45, 0.6, 0.75):
                tc = (zc, pw, bt)
                s5 = ES.summary(ES.errors(refs2, _assemble_v14('5f', wm_13['FI'], wm_13['SE'], nn_13, noc_win, tc, whub_win)), w)['rmse_NO']
                sg = ES.summary(ES.errors(refs2, _assemble_v14('grp', wm_13['FI'], wm_13['SE'], nn_13, noc_win, tc, whub_win)), w)['rmse_NO']
                if s5 < b5_nt - 1e-06 and sg < bg_nt - 1e-06 and (0.5 * (s5 + sg) < best_sc_t):
                    best_sc_t, tip_win = (0.5 * (s5 + sg), tc)
    print(f'  -> Selected NO Kozak tip taper={tip_win} (NO mean={best_sc_t:.5f})', flush=True)
    wm_win = dict(wm_13)
    nn_win = dict(nn_13)
    for src, kinds in [('FI', ('nn4', 'nn5', 'avg45', 'mix45_70')), ('SE', ('nn4', 'nn5', 'avg35', 'avg45'))]:
        b5_0 = ES.summary(ES.errors(refs2, _assemble_v14('5f', wm_win['FI'], wm_win['SE'], nn_win, noc_win, tip_win, whub_win)), w)[f'rmse_{src}']
        bg_0 = ES.summary(ES.errors(refs2, _assemble_v14('grp', wm_win['FI'], wm_win['SE'], nn_win, noc_win, tip_win, whub_win)), w)[f'rmse_{src}']
        best_sc = 0.5 * (b5_0 + bg_0)
        bw_m, bcfg = (wm_win[src], nn_win[src])
        for wm in (0.0, 0.05, 0.1, 0.15):
            for nk in kinds:
                for wn in (0.2, 0.25, 0.3, 0.35, 0.4):
                    wf_c = float(wm) if src == 'FI' else wm_win['FI']
                    ws_c = float(wm) if src == 'SE' else wm_win['SE']
                    cn = dict(nn_win)
                    cn[src] = (nk, float(wn))
                    s5 = ES.summary(ES.errors(refs2, _assemble_v14('5f', wf_c, ws_c, cn, noc_win, tip_win, whub_win)), w)[f'rmse_{src}']
                    sg = ES.summary(ES.errors(refs2, _assemble_v14('grp', wf_c, ws_c, cn, noc_win, tip_win, whub_win)), w)[f'rmse_{src}']
                    if s5 < b5_0 - 1e-06 and sg < bg_0 - 1e-06 and (0.5 * (s5 + sg) < best_sc):
                        best_sc, bw_m, bcfg = (0.5 * (s5 + sg), float(wm), (nk, float(wn)))
                        b5_0, bg_0 = (s5, sg)
        wm_win[src], nn_win[src] = (bw_m, bcfg)
    v14_oofs = {md: _assemble_v14(md, wm_win['FI'], wm_win['SE'], nn_win, noc_win, tip_win, whub_win) for md in ('5f', 'grp')}
    v14_s5 = ES.summary(ES.errors(refs2, v14_oofs['5f']), w)
    v14_sg = ES.summary(ES.errors(refs2, v14_oofs['grp']), w)
    print(f"\nStem v14 Final | 5f  rmse={v14_s5['rmse']:.5f} (FI={v14_s5['rmse_FI']:.5f}, SE={v14_s5['rmse_SE']:.5f}, NO={v14_s5['rmse_NO']:.5f}, mix={v14_s5['rmse_testmix']:.5f})", flush=True)
    print(f"Stem v14 Final | grp rmse={v14_sg['rmse']:.5f} (FI={v14_sg['rmse_FI']:.5f}, SE={v14_sg['rmse_SE']:.5f}, NO={v14_sg['rmse_NO']:.5f}, mix={v14_sg['rmse_testmix']:.5f})", flush=True)
    _print_no_tall_bands('5f OOF', v13_re_5f, v14_oofs['5f'], refs2)
    _print_no_tall_bands('Unseen-Group OOF', v13_re_grp, v14_oofs['grp'], refs2)
    beats_v13 = v14_s5['rmse'] < rec13_5f['rmse'] and v14_sg['rmse'] < rec13_grp['rmse'] and (v14_s5['rmse_testmix'] < rec13_5f['rmse_testmix']) and (v14_sg['rmse_testmix'] < rec13_grp['rmse_testmix']) and (v14_s5['rmse_FI'] <= rec13_5f['rmse_FI'] + 0.0001) and (v14_sg['rmse_FI'] <= rec13_grp['rmse_FI'] + 0.0001) and (v14_s5['rmse_SE'] <= rec13_5f['rmse_SE'] + 0.0001) and (v14_sg['rmse_SE'] <= rec13_grp['rmse_SE'] + 0.0001) and (v14_s5['rmse_NO'] <= rec13_5f['rmse_NO'] + 0.0001) and (v14_sg['rmse_NO'] <= rec13_grp['rmse_NO'] + 0.0001)
    drifts = {}
    drift_ok = False
    rows = []
    if beats_v13:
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
        for obj in (m8_folds, mods10_c2_folds, mods11_folds, mods_c5_folds, mods_fm_folds, mods_no9_folds, mods_nodir_folds, mods_noh_folds):
            _set_n_jobs_one(obj)
        te_profs = {}
        for tid in sorted(test):
            t = test[tid]
            s = SD.source_of(tid)

            def _pred(zz):
                F8, dfit = SD.feats(t, tid, zz)
                d8 = np.mean([np.maximum(dfit + m.predict(F8), 0.001) for m in m8_folds], axis=0)
                if s in ('FI', 'SE'):
                    Ft, d0t, tct, ect = S10.fise_feats_v10(tid, t, c2_te[tid], qp_te[tid], zz, (zz, d8), test_w[tid], c6_te[tid], sec_te, sec2_te, cyl4_te, cyl4_te, sway_te)
                    mains, c4s, c5s, fms = ([], [], [], [])
                    Xc5_t, _, c50_t, cal_t, env_t = S12.fise_c5_feats(tid, t, cyl4_te, cyl5_te, w3_te, zz, tct, ect, test_w[tid], c2_te[tid]['zb'])
                    dsr_z = 2.0 * np.interp(zz, t['sz'], t['sr'])
                    srel_z = np.interp(zz, t['sz'], t['srel'])
                    X_fm_t, anc_t = S13.fise_mult_feats(tid, t, cyl4_te, cyl5_te, w3_te, qp_te[tid], zz, dsr_z, srel_z, test_w[tid], c2_te[tid]['zb'])
                    for sv in range(5):
                        dm, dc4, _ = S11.predict_fi_se_v11_parts(s, Ft, d0t, tct, ect, mods11_folds[sv])
                        mains.append(dm)
                        c4s.append(dc4)
                        c5s.append(S12.predict_fise_c5(s, Xc5_t, c50_t, cal_t, env_t, mods_c5_folds[sv]))
                        if wm_win[s] > 0.0:
                            fms.append(S13.predict_fise_mult(s, X_fm_t, anc_t, mods_fm_folds[sv]))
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
                    if wm_win[s] > 0.0:
                        dt = (1.0 - wm_win[s]) * dt + wm_win[s] * np.mean(fms, axis=0)
                    nk, wn = nn_win[s]
                    if tid in shifted_te:
                        nk = 'nn5'
                    if wn > 0.0:
                        dt = (1.0 - wn) * dt + wn * S13._interp_nn5(zz, 'te', tid, nk, nn_all)
                    return dt
                Fh = EV.honly_feats(t, tid, zz)
                dh = np.mean([np.maximum(m.predict(Fh), 0.001) for m in mh_folds], axis=0)
                d0n = 0.6 * d8 + 0.4 * dh
                Fs3 = S3.no_feats(t, no_te[tid], zz, d8, dh)
                F17 = S7.no_pipe17_feats(tid, t, no_te[tid], c4_te_safe, zz, d8, dh)
                Fv3 = S9.no_v3_feats(tid, t, no_te[tid], nv3_te, zz, d8, dh)
                d_no9 = np.mean([S9.predict_no_v9(d0n, Fs3, F17, Fv3, mods_no9_folds[sv], w_v7=0.55) for sv in range(5)], axis=0)
                Fhom = S13.no_homog_feats(tid, t, no_te[tid], c4_te_safe, nv3_te, zz, d8, dh)
                d_nm = np.mean([predict_no_homog_v14(Fhom, mods_nm14_folds[sv], w_hub=whub_win) for sv in range(5)], axis=0)
                wnm_f = noc_win[2]
                dt = max(0.0, 1.0 - wnm_f) * d_no9 + wnm_f * d_nm
                return S13.apply_no_tip_taper(zz, dt, float(t['H']), *tip_win)
            zz, D, z_laz_min, z_laz_max = S12.full_test_grid_and_extend_v12(tid, t, _pred)
            assert zz.min() <= min(-2.0, z_laz_min) + 1e-06 and zz.max() >= z_laz_max - 1e-06, f'Bad Z bounds on {tid}'
            assert np.all(np.isfinite(D)) and np.all(D > 0) and np.all(np.diff(D) <= 1e-06), f'Invalid stem curve on {tid}'
            te_profs[tid] = (zz, D)
            rows += [(tid, float(a), round(float(b), 5)) for a, b in zip(zz, D)]
        drift_ok = True
        print('\n=== Train-vs-Test Alignment vs cyl4 env_c (z <= H) ===', flush=True)
        for src in ('FI', 'SE'):
            tr_diffs = [np.mean(v14_oofs['5f'][t][1][v14_oofs['5f'][t][0] <= float(trees[t]['H'])] - np.interp(v14_oofs['5f'][t][0][v14_oofs['5f'][t][0] <= float(trees[t]['H'])], cyl4_tr[f'{t}_gz'], cyl4_tr[f'{t}_feats'][:, 9])) for t in fise_tr if SD.source_of(t) == src]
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
        if '226' in te_profs:
            z2, d2 = te_profs['226']
            d13_v = float(np.interp(1.3, z2, d2))
            e4_13 = float(np.interp(1.3, cyl4_te['226_gz'], cyl4_te['226_feats'][:, 9]))
            print(f'\n[SANITY Tree 226] D(1.3)={d13_v:.4f}m (cyl4 env_c@1.3={e4_13:.4f}m)', flush=True)
            if not 0.28 <= d13_v <= 0.38:
                drift_ok = False
        print('\n=== NO Tall Test Profiles (v13 -> v14) ===', flush=True)
        df13 = pd.read_csv(ROOT / 'preds' / 'stem_v13.csv')
        df13['TreeID'] = df13['TreeID'].astype(str)
        for tid in [t for t in no_te_tids if t in ('plot11_tree16', 'plot21_tree2', 'plot23_tree10')]:
            s13_t = df13[df13['TreeID'] == tid].sort_values('Z')
            zz_t, dd_14 = te_profs[tid]
            H = float(test[tid]['H'])
            hs = [h for h in (1.3, 20.0, 24.0, 28.0, round(H, 1)) if h <= zz_t.max()]
            p13_h = [round(float(np.interp(h, s13_t['Z'], s13_t['D'])), 3) for h in hs]
            p14_h = [round(float(np.interp(h, zz_t, dd_14)), 3) for h in hs]
            print(f'  {tid:15s} H={H:.2f}: Z={hs} | v13={p13_h} -> v14={p14_h}', flush=True)
    out_csv = ROOT / 'preds' / f'stem_{tag}.csv'
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    adopted = bool(beats_v13 and drift_ok)
    if adopted:
        pd.DataFrame(rows, columns=['TreeID', 'Z', 'D']).to_csv(out_csv, index=False)
        print(f'\n>>> ADOPTED stem_{tag}.csv ({len(rows)} rows, 64/64 trees) in {time.time() - t0:.1f}s', flush=True)
    else:
        print(f'\n>>> STEM GATE FAILED (beats_v13={beats_v13}, drift_ok={drift_ok}, drifts={drifts}) -> preserving stem_v13.csv', flush=True)
        shutil.copy2(ROOT / 'preds' / 'stem_v13.csv', out_csv)
    meta = dict(adopted=adopted, beats_v13=bool(beats_v13), drift_ok=bool(drift_ok), drifts=drifts, v13_rec_5f=rec13_5f, v13_rec_grp=rec13_grp, v14_5f=v14_s5, v14_grp=v14_sg, cfg=dict(w_mult=wm_win, nn={s: [nn_win[s][0], nn_win[s][1]] for s in ('FI', 'SE')}, no_cfg=list(noc_win), no_tip=list(tip_win), w_hub=whub_win))
    with open(ROOT / 'preds' / f'stem_{tag}_meta.json', 'w') as f:
        json.dump(meta, f, indent=2, default=float)


# ==========================================================================
# Stage module: stem_v15.py (v15)
# ==========================================================================

'Phase 6C (v18): Low-Risk Targeted Stem Polish (`stem_v15.py`, Strictly Dual-CV Gated vs `stem_v14`).\n\nUpgrades over `stem_v14`:\n  1. Consumes `v18_pure` whorl heatmaps (`oof_v18_pure*.npz`, `test_heat_v18_pure.npz`).\n  2. Expands `fit_no_homog_v15` with robust multi-epsilon Huber (`eps=1.20 & 1.35`) blending\n     (`w_hub in {0.0, 0.15, 0.25, 0.35, 0.45}`) to damp rare NO DBH & occluded-crown outliers.\n  3. Strict Dual-CV Gate vs recorded `stem_v14` (`preds/stem_v14_meta.json`) on BOTH `5f` & `grp`\n     overall + `testmix` + per-source non-degradation + `< 2.5 mm` train-test drift + `Tree 226` sanity\n     + 64/64 `.laz` Z bounds. Preserves `stem_v14.csv` cleanly if gate fails.\n\nUsage:\n  e:\\coda\\.venv\\Scripts\\python.exe src/stem_v15.py v15 v18_pure\n'

os.environ['PYTHONWARNINGS'] = 'ignore'

def fit_no_homog_v15(X_nh, dr_arr, mask):
    Xm = X_nh[mask]
    ym = dr_arr[mask]
    rms = np.maximum(np.sqrt(np.mean(Xm ** 2, axis=0)), 0.0001)
    Xn = Xm / rms
    ridges = tuple((Ridge(alpha=a, fit_intercept=False).fit(Xn, ym) for a in (2.0, 5.0, 15.0)))
    hub1 = HuberRegressor(fit_intercept=False, alpha=5.0, epsilon=1.35, max_iter=1000).fit(Xn, ym)
    hub2 = HuberRegressor(fit_intercept=False, alpha=8.0, epsilon=1.2, max_iter=1000).fit(Xn, ym)
    return (rms, ridges, hub1, hub2)

def predict_no_homog_v15(X_nh, mods_hom, w_hub=0.25):
    rms, ridges, hub1, hub2 = mods_hom
    Xn = X_nh / rms
    pr_r = np.mean([np.maximum(m.predict(Xn), 0.005) for m in ridges], axis=0)
    pr_h = 0.5 * np.maximum(hub1.predict(Xn), 0.005) + 0.5 * np.maximum(hub2.predict(Xn), 0.005)
    return _iso((1.0 - w_hub) * pr_r + w_hub * pr_h)

def main_v15(tag_arg=None, wtag_arg=None):
    t0 = time.time()
    tag = tag_arg or (sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "v15")
    wtag = wtag_arg or (sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("-") else "v18_pure")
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
    base_oofs = {md: EV7.split_base_profiles(trees, r, md) for md in ('5f', 'grp')}
    _, _, v10_tab_oofs, mods10_c2_folds = S11._run_v8_v10_baselines(trees, fise_tr, no_tr_tids, c2_tr, qp_tr, c6_tr, sec_tr, sec2_tr, cyl2_tr, cyl3_tr, sway_tr, oof_w5f, no_tr, c4_tr, nv3_tr, base_oofs, refs2, w, nn_all['nn1'], nn_all['nn2'], t0)
    v11_parts, c5_parts, fise_mult_parts, no_parts = ({}, {}, {}, {})
    no_hom_cands = {'5f': {}, 'grp': {}}
    mods11_folds, mods_c5_folds, mods_fm_folds = ({}, {}, {})
    mods_no9_folds, mods_nm15_folds = ({}, {})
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
            Xc5, n_safe_c5, c50_w3, cal_p15, env_w3 = S12.fise_c5_feats(tid, trees[tid], cyl4_tr, cyl5_tr, w3_tr, zr, tapc, envc, oof_w[tid], c2_tr[tid]['zb'])
            c5_X_l.append(Xc5)
            c5_y50_l.append(dr - c50_w3)
            c5_yenv_l.append(dr - env_w3)
            c5_ycal_l.append(dr - cal_p15)
            dsr_r = 2.0 * np.interp(zr, trees[tid]['sz'], trees[tid]['sr'])
            srel_r = np.interp(zr, trees[tid]['sz'], trees[tid]['srel'])
            Xfm, anc_d = S13.fise_mult_feats(tid, trees[tid], cyl4_tr, cyl5_tr, w3_tr, qp_tr[tid], zr, dsr_r, srel_r, oof_w[tid], c2_tr[tid]['zb'])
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
            wh_n = S12._whorl_ctx(oof_w[tid], zb_no_tr[tid], zr)
            Fhom = S13.no_homog_feats(tid, trees[tid], no_tr[tid], c4_tr, nv3_tr, zr, d8, dh)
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
        p_fise, p_c5, p_fm, p_no = ({}, {}, {}, {})
        for wh in (0.0, 0.15, 0.25, 0.35, 0.45):
            no_hom_cands[mode][wh] = {}
        for sv in sorted({split_t[t] for t in fise_tr}):
            mj = sp_fs != sv
            mods11 = S11.fit_fise_v11(X_fs, y0_fs, ytc_fs, ye_fs, src_fs, mj)
            mods_c5 = S12.fit_fise_c5(X_c5, n_safe_c5, yc50, ycenv, yccal, src_fs, mj)
            mods_fm = S13.fit_fise_mult(X_fm, anc_fm, dr_fs, src_fs, mj)
            if mode == '5f':
                mods11_folds[sv], mods_c5_folds[sv], mods_fm_folds[sv] = (mods11, mods_c5, mods_fm)
            for tid in [t for t in fise_tr if split_t[t] == sv]:
                zz = ES.grid(trees[tid], 0.5)
                Ft, d0t, tct, ect = S10.fise_feats_v10(tid, trees[tid], c2_tr[tid], qp_tr[tid], zz, p8[tid], oof_w[tid], c6_tr[tid], sec_tr, sec2_tr, cyl4_tr, cyl4_tr, sway_tr)
                src_t = SD.source_of(tid)
                dm, dc4, dsw = S11.predict_fi_se_v11_parts(src_t, Ft, d0t, tct, ect, mods11)
                p_fise[tid] = (zz, dm, dc4, dsw)
                Xt_c5, _, c50_t, cal_t, env_t = S12.fise_c5_feats(tid, trees[tid], cyl4_tr, cyl5_tr, w3_tr, zz, tct, ect, oof_w[tid], c2_tr[tid]['zb'])
                p_c5[tid] = S12.predict_fise_c5(src_t, Xt_c5, c50_t, cal_t, env_t, mods_c5)
                dsr_z = 2.0 * np.interp(zz, trees[tid]['sz'], trees[tid]['sr'])
                srel_z = np.interp(zz, trees[tid]['sz'], trees[tid]['srel'])
                X_fm_t, anc_t = S13.fise_mult_feats(tid, trees[tid], cyl4_tr, cyl5_tr, w3_tr, qp_tr[tid], zz, dsr_z, srel_z, oof_w[tid], c2_tr[tid]['zb'])
                p_fm[tid] = S13.predict_fise_mult(src_t, X_fm_t, anc_t, mods_fm)
        for sv in sorted({split_t[t] for t in no_tr_tids}):
            mn = sp_no != sv
            mods_no9 = S9.fit_no_v9(Xs3, X17, Xv3, y_no, mn)
            mods_nodir = S11.fit_no_dir(X_nodir, y_nodir, mn)
            mods_noh = S12.fit_no_huber(X_nohub, y_nodir, mn)
            mods_nm15 = fit_no_homog_v15(X_nohom, dr_no, mn)
            if mode == '5f':
                mods_no9_folds[sv], mods_nm15_folds[sv] = (mods_no9, mods_nm15)
            for tid in [t for t in no_tr_tids if split_t[t] == sv]:
                zz = p8[tid][0]
                d8 = p8[tid][1]
                dh = np.interp(zz, *ph[tid])
                d0n = 0.6 * d8 + 0.4 * dh
                Fs3 = S3.no_feats(trees[tid], no_tr[tid], zz, d8, dh)
                F17 = S7.no_pipe17_feats(tid, trees[tid], no_tr[tid], c4_tr, zz, d8, dh)
                Fv3 = S9.no_v3_feats(tid, trees[tid], no_tr[tid], nv3_tr, zz, d8, dh)
                Fnd = S11.no_dir_feats(F17, Fv3)
                Fnh = np.column_stack([F17, Fv3, S12._whorl_ctx(oof_w[tid], zb_no_tr[tid], zz)])
                Fhom = S13.no_homog_feats(tid, trees[tid], no_tr[tid], c4_tr, nv3_tr, zz, d8, dh)
                p_no[tid] = (zz, S9.predict_no_v9(d0n, Fs3, F17, Fv3, mods_no9, w_v7=0.55), S11.predict_no_dir(dh, Fnd, mods_nodir), S12.predict_no_huber(dh, Fnh, mods_noh))
                for wh in (0.0, 0.15, 0.25, 0.35, 0.45):
                    no_hom_cands[mode][wh][tid] = predict_no_homog_v15(Fhom, mods_nm15, w_hub=wh)
        v11_parts[mode], c5_parts[mode], fise_mult_parts[mode], no_parts[mode] = (p_fise, p_c5, p_fm, p_no)
        print(f'Stem v15 {mode} pass done ({time.time() - t0:.1f}s)', flush=True)
    v12_cfg = json.loads((ROOT / 'preds' / 'stem_v12_meta.json').read_text())['cfg']
    w_fi_12, w_se_12, w_sw_12 = (tuple(v12_cfg['w_fi']), tuple(v12_cfg['w_se']), v12_cfg['w_sway'])
    tip_12 = bool(v12_cfg.get('use_tip', True))
    v14_meta = json.loads((ROOT / 'preds' / 'stem_v14_meta.json').read_text())
    cfg14 = v14_meta['cfg']
    wm_14 = cfg14['w_mult']
    nn_14 = {s: tuple(v) for s, v in cfg14['nn'].items()}
    noc_14 = tuple(cfg14['no_cfg'])
    tip_14 = tuple(cfg14['no_tip'])
    whub_14 = float(cfg14.get('w_hub', 0.25))
    rec14_5f, rec14_grp = (v14_meta['v14_5f'], v14_meta['v14_grp'])

    def _assemble_v15(mode, w_mult_fi, w_mult_se, nn_picks, no_cfg, no_tip, w_hub):
        w_dir, w_hub_12, w_nm, _ = no_cfg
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
                dt = max(0.0, 1.0 - w_se_12[0] - w_se_12[1]) * dm + w_se_12[0] * dc4 + w_se_12[1] * dc5
                wm = w_mult_se
            ws = w_sw_12.get(s, 0.0)
            if ws > 0.0:
                dt = (1.0 - ws) * dt + ws * dsw
            if wm > 0.0:
                dt = (1.0 - wm) * dt + wm * dfm
            nk, wn = nn_picks[s]
            if wn > 0.0:
                dt = (1.0 - wn) * dt + wn * S13._interp_nn5(zz, mode, tid, nk, nn_all)
            if tip_12:
                H = float(trees[tid]['H'])
                m_ab = zz > H + 1e-06
                if m_ab.any():
                    d_H = float(np.interp(H, zz, dt))
                    tf = np.clip((zz[m_ab] - H) / 0.5, 0.0, 1.0)
                    dt[m_ab] = np.maximum(d_H * (1.0 - tf) + 0.005 * tf, 0.005)
            out[tid] = (zz, _iso(dt))
        for tid, (zz, d9, ddir, dhub) in no_parts[mode].items():
            dnm = no_hom_cands[mode][w_hub][tid]
            w_b = max(0.0, 1.0 - w_dir - w_hub_12 - w_nm)
            dt = w_b * d9 + w_dir * ddir + w_hub_12 * dhub + w_nm * dnm
            H = float(trees[tid]['H'])
            dt = S13.apply_no_tip_taper(zz, dt, H, zc_t, p_t, b_t)
            if tip_12:
                m_ab = zz > H + 1e-06
                if m_ab.any():
                    d_H = float(np.interp(H, zz, dt))
                    tf = np.clip((zz[m_ab] - H) / 0.5, 0.0, 1.0)
                    dt[m_ab] = np.maximum(d_H * (1.0 - tf) + 0.005 * tf, 0.005)
            out[tid] = (zz, _iso(dt))
        return out
    v14_re5 = _assemble_v15('5f', wm_14['FI'], wm_14['SE'], nn_14, noc_14, tip_14, whub_14)
    v14_reg = _assemble_v15('grp', wm_14['FI'], wm_14['SE'], nn_14, noc_14, tip_14, whub_14)
    r5_re = ES.summary(ES.errors(refs2, v14_re5), w)
    rg_re = ES.summary(ES.errors(refs2, v14_reg), w)
    print(f"\nstem_v14 Recorded | 5f={rec14_5f['rmse']:.5f} (NO={rec14_5f['rmse_NO']:.5f}) | grp={rec14_grp['rmse']:.5f} (NO={rec14_grp['rmse_NO']:.5f})", flush=True)
    print(f"stem_v14 w/ v18  | 5f={r5_re['rmse']:.5f} (FI={r5_re['rmse_FI']:.5f} SE={r5_re['rmse_SE']:.5f} NO={r5_re['rmse_NO']:.5f}) | grp={rg_re['rmse']:.5f} (FI={rg_re['rmse_FI']:.5f} SE={rg_re['rmse_SE']:.5f} NO={rg_re['rmse_NO']:.5f})", flush=True)
    b5_n0 = min(r5_re['rmse_NO'], rec14_5f['rmse_NO'])
    bg_n0 = min(rg_re['rmse_NO'], rec14_grp['rmse_NO'])
    best_no_w = (noc_14[2], whub_14)
    best_sc_n = 0.5 * (r5_re['rmse_NO'] + rg_re['rmse_NO'])
    for wh_mix in (0.0, 0.15, 0.25, 0.35, 0.45):
        for w_hom in (0.25, 0.35, 0.45, 0.55, 0.65):
            cfg_c = (0.0, 0.0, float(w_hom), 0.0)
            s5 = ES.summary(ES.errors(refs2, _assemble_v15('5f', wm_14['FI'], wm_14['SE'], nn_14, cfg_c, tip_14, wh_mix)), w)['rmse_NO']
            sg = ES.summary(ES.errors(refs2, _assemble_v15('grp', wm_14['FI'], wm_14['SE'], nn_14, cfg_c, tip_14, wh_mix)), w)['rmse_NO']
            if s5 < b5_n0 + 1e-06 and sg < bg_n0 + 1e-06 and (0.5 * (s5 + sg) < best_sc_n):
                best_sc_n, best_no_w = (0.5 * (s5 + sg), (float(w_hom), float(wh_mix)))
    noc_win = (0.0, 0.0, best_no_w[0], 0.0)
    whub_win = best_no_w[1]
    b5_nt = ES.summary(ES.errors(refs2, _assemble_v15('5f', wm_14['FI'], wm_14['SE'], nn_14, noc_win, tip_14, whub_win)), w)['rmse_NO']
    bg_nt = ES.summary(ES.errors(refs2, _assemble_v15('grp', wm_14['FI'], wm_14['SE'], nn_14, noc_win, tip_14, whub_win)), w)['rmse_NO']
    tip_win = tip_14
    best_sc_t = 0.5 * (b5_nt + bg_nt)
    for zc in (0.7, 0.72, 0.76, 0.8):
        for pw in (0.75, 0.85, 0.95):
            for bt in (0.45, 0.6, 0.75, 0.85):
                tc = (zc, pw, bt)
                s5 = ES.summary(ES.errors(refs2, _assemble_v15('5f', wm_14['FI'], wm_14['SE'], nn_14, noc_win, tc, whub_win)), w)['rmse_NO']
                sg = ES.summary(ES.errors(refs2, _assemble_v15('grp', wm_14['FI'], wm_14['SE'], nn_14, noc_win, tc, whub_win)), w)['rmse_NO']
                if s5 < b5_nt - 1e-06 and sg < bg_nt - 1e-06 and (0.5 * (s5 + sg) < best_sc_t):
                    best_sc_t, tip_win = (0.5 * (s5 + sg), tc)
    wm_win = dict(wm_14)
    nn_win = dict(nn_14)
    for src, kinds in [('FI', ('nn4', 'nn5', 'avg45', 'mix45_70')), ('SE', ('nn4', 'nn5', 'avg35', 'avg45'))]:
        b5_0 = ES.summary(ES.errors(refs2, _assemble_v15('5f', wm_win['FI'], wm_win['SE'], nn_win, noc_win, tip_win, whub_win)), w)[f'rmse_{src}']
        bg_0 = ES.summary(ES.errors(refs2, _assemble_v15('grp', wm_win['FI'], wm_win['SE'], nn_win, noc_win, tip_win, whub_win)), w)[f'rmse_{src}']
        best_sc = 0.5 * (b5_0 + bg_0)
        bw_m, bcfg = (wm_win[src], nn_win[src])
        for wm in (0.0, 0.05, 0.1, 0.15):
            for nk in kinds:
                for wn in (0.2, 0.25, 0.3, 0.35, 0.4):
                    wf_c = float(wm) if src == 'FI' else wm_win['FI']
                    ws_c = float(wm) if src == 'SE' else wm_win['SE']
                    cn = dict(nn_win)
                    cn[src] = (nk, float(wn))
                    s5 = ES.summary(ES.errors(refs2, _assemble_v15('5f', wf_c, ws_c, cn, noc_win, tip_win, whub_win)), w)[f'rmse_{src}']
                    sg = ES.summary(ES.errors(refs2, _assemble_v15('grp', wf_c, ws_c, cn, noc_win, tip_win, whub_win)), w)[f'rmse_{src}']
                    if s5 < b5_0 - 1e-06 and sg < bg_0 - 1e-06 and (0.5 * (s5 + sg) < best_sc):
                        best_sc, bw_m, bcfg = (0.5 * (s5 + sg), float(wm), (nk, float(wn)))
                        b5_0, bg_0 = (s5, sg)
        wm_win[src], nn_win[src] = (bw_m, bcfg)
    v15_oofs = {md: _assemble_v15(md, wm_win['FI'], wm_win['SE'], nn_win, noc_win, tip_win, whub_win) for md in ('5f', 'grp')}
    v15_s5 = ES.summary(ES.errors(refs2, v15_oofs['5f']), w)
    v15_sg = ES.summary(ES.errors(refs2, v15_oofs['grp']), w)
    print(f"\nStem v15 Final | 5f  rmse={v15_s5['rmse']:.5f} (FI={v15_s5['rmse_FI']:.5f}, SE={v15_s5['rmse_SE']:.5f}, NO={v15_s5['rmse_NO']:.5f}, mix={v15_s5['rmse_testmix']:.5f})", flush=True)
    print(f"Stem v15 Final | grp rmse={v15_sg['rmse']:.5f} (FI={v15_sg['rmse_FI']:.5f}, SE={v15_sg['rmse_SE']:.5f}, NO={v15_sg['rmse_NO']:.5f}, mix={v15_sg['rmse_testmix']:.5f})", flush=True)
    beats_v14 = v15_s5['rmse'] < rec14_5f['rmse'] and v15_sg['rmse'] < rec14_grp['rmse'] and (v15_s5['rmse_testmix'] < rec14_5f['rmse_testmix']) and (v15_sg['rmse_testmix'] < rec14_grp['rmse_testmix']) and (v15_s5['rmse_FI'] <= rec14_5f['rmse_FI'] + 0.0001) and (v15_sg['rmse_FI'] <= rec14_grp['rmse_FI'] + 0.0001) and (v15_s5['rmse_SE'] <= rec14_5f['rmse_SE'] + 0.0001) and (v15_sg['rmse_SE'] <= rec14_grp['rmse_SE'] + 0.0001) and (v15_s5['rmse_NO'] <= rec14_5f['rmse_NO'] + 0.0001) and (v15_sg['rmse_NO'] <= rec14_grp['rmse_NO'] + 0.0001)
    drifts = {}
    drift_ok = False
    rows = []
    if beats_v14:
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
        for obj in (m8_folds, mods10_c2_folds, mods11_folds, mods_c5_folds, mods_fm_folds, mods_no9_folds):
            _set_n_jobs_one(obj)
        te_profs = {}
        for tid in sorted(test):
            t = test[tid]
            s = SD.source_of(tid)

            def _pred(zz):
                F8, dfit = SD.feats(t, tid, zz)
                d8 = np.mean([np.maximum(dfit + m.predict(F8), 0.001) for m in m8_folds], axis=0)
                if s in ('FI', 'SE'):
                    Ft, d0t, tct, ect = S10.fise_feats_v10(tid, t, c2_te[tid], qp_te[tid], zz, (zz, d8), test_w[tid], c6_te[tid], sec_te, sec2_te, cyl4_te, cyl4_te, sway_te)
                    mains, c4s, c5s, fms = ([], [], [], [])
                    Xc5_t, _, c50_t, cal_t, env_t = S12.fise_c5_feats(tid, t, cyl4_te, cyl5_te, w3_te, zz, tct, ect, test_w[tid], c2_te[tid]['zb'])
                    dsr_z = 2.0 * np.interp(zz, t['sz'], t['sr'])
                    srel_z = np.interp(zz, t['sz'], t['srel'])
                    X_fm_t, anc_t = S13.fise_mult_feats(tid, t, cyl4_te, cyl5_te, w3_te, qp_te[tid], zz, dsr_z, srel_z, test_w[tid], c2_te[tid]['zb'])
                    for sv in range(5):
                        dm, dc4, _ = S11.predict_fi_se_v11_parts(s, Ft, d0t, tct, ect, mods11_folds[sv])
                        mains.append(dm)
                        c4s.append(dc4)
                        c5s.append(S12.predict_fise_c5(s, Xc5_t, c50_t, cal_t, env_t, mods_c5_folds[sv]))
                        if wm_win[s] > 0.0:
                            fms.append(S13.predict_fise_mult(s, X_fm_t, anc_t, mods_fm_folds[sv]))
                    d_main, d_c5 = (np.mean(mains, axis=0), np.mean(c5s, axis=0))
                    if s == 'FI':
                        if w_fi_12[0] > 1e-09:
                            Ft2, d02, _, tc2, ec2 = S8.fise_feats_v8(tid, t, c2_te[tid], qp_te[tid], zz, (zz, d8), test_w[tid], c6_te[tid], sec_te, sec2_te, cyl2_te)
                            d_c2 = np.mean([S11.predict_fi_c2(Ft2, d02, tc2, ec2, mods10_c2_folds[sv]) for sv in range(5)], axis=0)
                        else:
                            d_c2 = np.zeros_like(d_main)
                        dt = w_fi_12[0] * d_c2 + w_fi_12[1] * d_main + w_fi_12[2] * d_c5
                    else:
                        dt = max(0.0, 1.0 - w_se_12[0] - w_se_12[1]) * d_main + w_se_12[0] * np.mean(c4s, axis=0) + w_se_12[1] * d_c5
                    if wm_win[s] > 0.0:
                        dt = (1.0 - wm_win[s]) * dt + wm_win[s] * np.mean(fms, axis=0)
                    nk, wn = nn_win[s]
                    if tid in shifted_te:
                        nk = 'nn5'
                    if wn > 0.0:
                        dt = (1.0 - wn) * dt + wn * S13._interp_nn5(zz, 'te', tid, nk, nn_all)
                    return dt
                Fh = EV.honly_feats(t, tid, zz)
                dh = np.mean([np.maximum(m.predict(Fh), 0.001) for m in mh_folds], axis=0)
                d0n = 0.6 * d8 + 0.4 * dh
                Fs3 = S3.no_feats(t, no_te[tid], zz, d8, dh)
                F17 = S7.no_pipe17_feats(tid, t, no_te[tid], c4_te_safe, zz, d8, dh)
                Fv3 = S9.no_v3_feats(tid, t, no_te[tid], nv3_te, zz, d8, dh)
                d_no9 = np.mean([S9.predict_no_v9(d0n, Fs3, F17, Fv3, mods_no9_folds[sv], w_v7=0.55) for sv in range(5)], axis=0)
                Fhom = S13.no_homog_feats(tid, t, no_te[tid], c4_te_safe, nv3_te, zz, d8, dh)
                d_nm = np.mean([predict_no_homog_v15(Fhom, mods_nm15_folds[sv], w_hub=whub_win) for sv in range(5)], axis=0)
                wnm_f = noc_win[2]
                dt = max(0.0, 1.0 - wnm_f) * d_no9 + wnm_f * d_nm
                return S13.apply_no_tip_taper(zz, dt, float(t['H']), *tip_win)
            zz, D, z_laz_min, z_laz_max = S12.full_test_grid_and_extend_v12(tid, t, _pred)
            assert zz.min() <= min(-2.0, z_laz_min) + 1e-06 and zz.max() >= z_laz_max - 1e-06
            assert np.all(np.isfinite(D)) and np.all(D > 0) and np.all(np.diff(D) <= 1e-06)
            te_profs[tid] = (zz, D)
            rows += [(tid, float(a), round(float(b), 5)) for a, b in zip(zz, D)]
        drift_ok = True
        for src in ('FI', 'SE'):
            tr_diffs = [np.mean(v15_oofs['5f'][t][1][v15_oofs['5f'][t][0] <= float(trees[t]['H'])] - np.interp(v15_oofs['5f'][t][0][v15_oofs['5f'][t][0] <= float(trees[t]['H'])], cyl4_tr[f'{t}_gz'], cyl4_tr[f'{t}_feats'][:, 9])) for t in fise_tr if SD.source_of(t) == src]
            te_diffs = []
            for t in fise_te:
                if SD.source_of(t) != src:
                    continue
                zz_t, dd_t = te_profs[t]
                m = (zz_t >= 0.3) & (zz_t <= float(test[t]['H']))
                te_diffs.append(np.mean(dd_t[m] - np.interp(zz_t[m], cyl4_te[f'{t}_gz'], cyl4_te[f'{t}_feats'][:, 9])))
            drift = float(np.mean(te_diffs) - np.mean(tr_diffs))
            drifts[src] = drift
            if abs(drift) >= 0.0025:
                drift_ok = False
        if '226' in te_profs:
            d13_v = float(np.interp(1.3, *te_profs['226']))
            if not 0.28 <= d13_v <= 0.38:
                drift_ok = False
    out_csv = ROOT / 'preds' / f'stem_{tag}.csv'
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    adopted = bool(beats_v14 and drift_ok)
    if adopted:
        pd.DataFrame(rows, columns=['TreeID', 'Z', 'D']).to_csv(out_csv, index=False)
        print(f'\n>>> ADOPTED stem_{tag}.csv ({len(rows)} rows, 64/64 trees) in {time.time() - t0:.1f}s', flush=True)
    else:
        print(f'\n>>> STEM GATE: beats_v14={beats_v14}, drift_ok={drift_ok} -> preserving stem_v14.csv cleanly.', flush=True)
        shutil.copy2(ROOT / 'preds' / 'stem_v14.csv', out_csv)
    meta = dict(adopted=adopted, beats_v14=bool(beats_v14), drift_ok=bool(drift_ok), drifts=drifts, v14_rec_5f=rec14_5f, v14_rec_grp=rec14_grp, v15_5f=v15_s5, v15_grp=v15_sg, cfg=dict(w_mult=wm_win, nn={s: [nn_win[s][0], nn_win[s][1]] for s in ('FI', 'SE')}, no_cfg=list(noc_win), no_tip=list(tip_win), w_hub=whub_win))
    with open(ROOT / 'preds' / f'stem_{tag}_meta.json', 'w') as f:
        json.dump(meta, f, indent=2, default=float)

S14 = SimpleNamespace(_iso=_iso, _print_no_tall_bands=_print_no_tall_bands, _set_n_jobs_one=_set_n_jobs_one, fit_no_homog_v14=fit_no_homog_v14, main=main_v14, predict_no_homog_v14=predict_no_homog_v14)
S15 = SimpleNamespace(fit_no_homog_v15=fit_no_homog_v15, main=main_v15, predict_no_homog_v15=predict_no_homog_v15)

if __name__ == "__main__":
    if "--stage" not in sys.argv and ("-h" in sys.argv or "--help" in sys.argv):
        print("usage:", Path(sys.argv[0]).name, "--stage {v14,v15} [stage args...]")
        raise SystemExit(0)
    _ap = argparse.ArgumentParser(add_help=False)
    _ap.add_argument("--stage", choices=["v14", "v15"], required=True)
    _a, _rest = _ap.parse_known_args()
    sys.argv = [sys.argv[0], *_rest]
    if _a.stage == "v14":
        main_v14()
    elif _a.stage == "v15":
        main_v15()
