"""Phase 6C (v18): Low-Risk Targeted Stem Polish (`stem_v15.py`, Strictly Dual-CV Gated vs `stem_v14`).

Upgrades over `stem_v14`:
  1. Consumes `v18_pure` whorl heatmaps (`oof_v18_pure*.npz`, `test_heat_v18_pure.npz`).
  2. Expands `fit_no_homog_v15` with robust multi-epsilon Huber (`eps=1.20 & 1.35`) blending
     (`w_hub in {0.0, 0.15, 0.25, 0.35, 0.45}`) to damp rare NO DBH & occluded-crown outliers.
  3. Strict Dual-CV Gate vs recorded `stem_v14` (`preds/stem_v14_meta.json`) on BOTH `5f` & `grp`
     overall + `testmix` + per-source non-degradation + `< 2.5 mm` train-test drift + `Tree 226` sanity
     + 64/64 `.laz` Z bounds. Preserves `stem_v14.csv` cleanly if gate fails.

Usage:
  e:\\coda\\.venv\\Scripts\\python.exe src/stem_v15.py v15 v18_pure
"""
import os

os.environ["PYTHONWARNINGS"] = "ignore"

import json
import shutil
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Ridge

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
import eval_stem as ES
import eval_stem_v7 as EV7
import eval_stem_var as EV
import stem_diam as SD
import stem_v10 as S10
import stem_v11 as S11
import stem_v12 as S12
import stem_v13 as S13
import stem_v14 as S14
import stem_v3 as S3
import stem_v4 as S4
import stem_v7 as S7
import stem_v8 as S8
import stem_v9 as S9

_iso = S11._iso


def fit_no_homog_v15(X_nh, dr_arr, mask):
    Xm = X_nh[mask]
    ym = dr_arr[mask]
    rms = np.maximum(np.sqrt(np.mean(Xm ** 2, axis=0)), 1e-4)
    Xn = Xm / rms
    ridges = tuple(Ridge(alpha=a, fit_intercept=False).fit(Xn, ym) for a in (2.0, 5.0, 15.0))
    hub1 = HuberRegressor(fit_intercept=False, alpha=5.0, epsilon=1.35, max_iter=1000).fit(Xn, ym)
    hub2 = HuberRegressor(fit_intercept=False, alpha=8.0, epsilon=1.20, max_iter=1000).fit(Xn, ym)
    return rms, ridges, hub1, hub2


def predict_no_homog_v15(X_nh, mods_hom, w_hub=0.25):
    rms, ridges, hub1, hub2 = mods_hom
    Xn = X_nh / rms
    pr_r = np.mean([np.maximum(m.predict(Xn), 0.005) for m in ridges], axis=0)
    pr_h = 0.5 * np.maximum(hub1.predict(Xn), 0.005) + 0.5 * np.maximum(hub2.predict(Xn), 0.005)
    return _iso((1.0 - w_hub) * pr_r + w_hub * pr_h)


def main():
    t0 = time.time()
    tag = sys.argv[1] if len(sys.argv) > 1 else "v15"
    wtag = sys.argv[2] if len(sys.argv) > 2 else "v18_pure"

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

    nn_all = {
        "nn1": load_d(ROOT / "preds" / "stem_nn_fise.npz"),
        "nn2": load_d(ROOT / "preds" / "stem_nn_v2.npz"),
        "nn3": load_d(ROOT / "preds" / "stem_nn_v3.npz"),
        "nn4": load_d(ROOT / "preds" / "stem_nn_v4.npz"),
        "nn5": load_d(ROOT / "preds" / "stem_nn_v5.npz"),
    }

    shifted_info = json.loads((ROOT / "preds" / "v16_shifted_ids.json").read_text())
    shifted_te = {item["tid"] for item in shifted_info["shifted"] if item["split"] == "test"}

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

    base_oofs = {md: EV7.split_base_profiles(trees, r, md) for md in ("5f", "grp")}
    _, _, v10_tab_oofs, mods10_c2_folds = S11._run_v8_v10_baselines(
        trees, fise_tr, no_tr_tids, c2_tr, qp_tr, c6_tr, sec_tr, sec2_tr,
        cyl2_tr, cyl3_tr, sway_tr, oof_w5f, no_tr, c4_tr, nv3_tr, base_oofs,
        refs2, w, nn_all["nn1"], nn_all["nn2"], t0,
    )

    v11_parts, c5_parts, fise_mult_parts, no_parts = {}, {}, {}, {}
    no_hom_cands = {"5f": {}, "grp": {}}
    mods11_folds, mods_c5_folds, mods_fm_folds = {}, {}, {}
    mods_no9_folds, mods_nm15_folds = {}, {}

    for mode in ("5f", "grp"):
        p8, ph = base_oofs[mode]
        oof_w = oof_w5f if mode == "5f" else oof_wgrp
        split_t = {t: (zlib.crc32(t.encode()) % 5 if mode == "5f" else EV7.group_of(t)) for t in trees}

        rows_X, rows_y0, rows_ytc, rows_ye, rows_g, rows_s, rows_dr = [], [], [], [], [], [], []
        c5_X_l, c5_y50_l, c5_yenv_l, c5_ycal_l = [], [], [], []
        fm_X_l, fm_anc_l = [], {ak: [] for ak in ("env_c", "tap_cyl", "env_w3", "cal_p15")}
        n_safe_c5 = None

        for tid in fise_tr:
            zr, dr = refs2[tid]
            F, d0, tapc, envc = S10.fise_feats_v10(
                tid, trees[tid], c2_tr[tid], qp_tr[tid], zr, p8[tid], oof_w[tid],
                c6_tr[tid], sec_tr, sec2_tr, cyl4_tr, cyl4_tr, sway_tr,
            )
            rows_X.append(F); rows_y0.append(dr - d0); rows_ytc.append(dr - tapc); rows_ye.append(dr - envc)
            rows_g += [tid] * len(zr); rows_s += [SD.source_of(tid)] * len(zr); rows_dr.append(dr)

            Xc5, n_safe_c5, c50_w3, cal_p15, env_w3 = S12.fise_c5_feats(
                tid, trees[tid], cyl4_tr, cyl5_tr, w3_tr, zr, tapc, envc, oof_w[tid], c2_tr[tid]["zb"]
            )
            c5_X_l.append(Xc5); c5_y50_l.append(dr - c50_w3); c5_yenv_l.append(dr - env_w3); c5_ycal_l.append(dr - cal_p15)

            dsr_r = 2.0 * np.interp(zr, trees[tid]["sz"], trees[tid]["sr"])
            srel_r = np.interp(zr, trees[tid]["sz"], trees[tid]["srel"])
            Xfm, anc_d = S13.fise_mult_feats(
                tid, trees[tid], cyl4_tr, cyl5_tr, w3_tr, qp_tr[tid], zr, dsr_r, srel_r, oof_w[tid], c2_tr[tid]["zb"]
            )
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

        Xs3_l, X17_l, Xv3_l, Xnd_l, Xnh_l, Xhom_l = [], [], [], [], [], []
        y_no_l, y_nd_l, dr_no_l, g_no_l = [], [], [], []
        for tid in no_tr_tids:
            zr, dr = refs2[tid]
            d8 = np.interp(zr, *p8[tid]); dh = np.interp(zr, *ph[tid])
            Fs3 = S3.no_feats(trees[tid], no_tr[tid], zr, d8, dh)
            F17 = S7.no_pipe17_feats(tid, trees[tid], no_tr[tid], c4_tr, zr, d8, dh)
            Fv3 = S9.no_v3_feats(tid, trees[tid], no_tr[tid], nv3_tr, zr, d8, dh)
            wh_n = S12._whorl_ctx(oof_w[tid], zb_no_tr[tid], zr)
            Fhom = S13.no_homog_feats(tid, trees[tid], no_tr[tid], c4_tr, nv3_tr, zr, d8, dh)
            Xs3_l.append(Fs3); X17_l.append(F17); Xv3_l.append(Fv3)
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

        p_fise, p_c5, p_fm, p_no = {}, {}, {}, {}
        for wh in (0.0, 0.15, 0.25, 0.35, 0.45):
            no_hom_cands[mode][wh] = {}

        for sv in sorted({split_t[t] for t in fise_tr}):
            mj = sp_fs != sv
            mods11 = S11.fit_fise_v11(X_fs, y0_fs, ytc_fs, ye_fs, src_fs, mj)
            mods_c5 = S12.fit_fise_c5(X_c5, n_safe_c5, yc50, ycenv, yccal, src_fs, mj)
            mods_fm = S13.fit_fise_mult(X_fm, anc_fm, dr_fs, src_fs, mj)
            if mode == "5f":
                mods11_folds[sv], mods_c5_folds[sv], mods_fm_folds[sv] = mods11, mods_c5, mods_fm
            for tid in [t for t in fise_tr if split_t[t] == sv]:
                zz = ES.grid(trees[tid], 0.5)
                Ft, d0t, tct, ect = S10.fise_feats_v10(
                    tid, trees[tid], c2_tr[tid], qp_tr[tid], zz, p8[tid], oof_w[tid],
                    c6_tr[tid], sec_tr, sec2_tr, cyl4_tr, cyl4_tr, sway_tr,
                )
                src_t = SD.source_of(tid)
                dm, dc4, dsw = S11.predict_fi_se_v11_parts(src_t, Ft, d0t, tct, ect, mods11)
                p_fise[tid] = (zz, dm, dc4, dsw)
                Xt_c5, _, c50_t, cal_t, env_t = S12.fise_c5_feats(
                    tid, trees[tid], cyl4_tr, cyl5_tr, w3_tr, zz, tct, ect, oof_w[tid], c2_tr[tid]["zb"]
                )
                p_c5[tid] = S12.predict_fise_c5(src_t, Xt_c5, c50_t, cal_t, env_t, mods_c5)
                dsr_z = 2.0 * np.interp(zz, trees[tid]["sz"], trees[tid]["sr"])
                srel_z = np.interp(zz, trees[tid]["sz"], trees[tid]["srel"])
                X_fm_t, anc_t = S13.fise_mult_feats(
                    tid, trees[tid], cyl4_tr, cyl5_tr, w3_tr, qp_tr[tid], zz, dsr_z, srel_z, oof_w[tid], c2_tr[tid]["zb"]
                )
                p_fm[tid] = S13.predict_fise_mult(src_t, X_fm_t, anc_t, mods_fm)

        for sv in sorted({split_t[t] for t in no_tr_tids}):
            mn = sp_no != sv
            mods_no9 = S9.fit_no_v9(Xs3, X17, Xv3, y_no, mn)
            mods_nodir = S11.fit_no_dir(X_nodir, y_nodir, mn)
            mods_noh = S12.fit_no_huber(X_nohub, y_nodir, mn)
            mods_nm15 = fit_no_homog_v15(X_nohom, dr_no, mn)
            if mode == "5f":
                mods_no9_folds[sv], mods_nm15_folds[sv] = mods_no9, mods_nm15
            for tid in [t for t in no_tr_tids if split_t[t] == sv]:
                zz = p8[tid][0]; d8 = p8[tid][1]; dh = np.interp(zz, *ph[tid]); d0n = 0.6 * d8 + 0.4 * dh
                Fs3 = S3.no_feats(trees[tid], no_tr[tid], zz, d8, dh)
                F17 = S7.no_pipe17_feats(tid, trees[tid], no_tr[tid], c4_tr, zz, d8, dh)
                Fv3 = S9.no_v3_feats(tid, trees[tid], no_tr[tid], nv3_tr, zz, d8, dh)
                Fnd = S11.no_dir_feats(F17, Fv3)
                Fnh = np.column_stack([F17, Fv3, S12._whorl_ctx(oof_w[tid], zb_no_tr[tid], zz)])
                Fhom = S13.no_homog_feats(tid, trees[tid], no_tr[tid], c4_tr, nv3_tr, zz, d8, dh)
                p_no[tid] = (
                    zz,
                    S9.predict_no_v9(d0n, Fs3, F17, Fv3, mods_no9, w_v7=0.55),
                    S11.predict_no_dir(dh, Fnd, mods_nodir),
                    S12.predict_no_huber(dh, Fnh, mods_noh),
                )
                for wh in (0.0, 0.15, 0.25, 0.35, 0.45):
                    no_hom_cands[mode][wh][tid] = predict_no_homog_v15(Fhom, mods_nm15, w_hub=wh)

        v11_parts[mode], c5_parts[mode], fise_mult_parts[mode], no_parts[mode] = p_fise, p_c5, p_fm, p_no
        print(f"Stem v15 {mode} pass done ({time.time()-t0:.1f}s)", flush=True)

    v12_cfg = json.loads((ROOT / "preds" / "stem_v12_meta.json").read_text())["cfg"]
    w_fi_12, w_se_12, w_sw_12 = tuple(v12_cfg["w_fi"]), tuple(v12_cfg["w_se"]), v12_cfg["w_sway"]
    tip_12 = bool(v12_cfg.get("use_tip", True))

    v14_meta = json.loads((ROOT / "preds" / "stem_v14_meta.json").read_text())
    cfg14 = v14_meta["cfg"]
    wm_14 = cfg14["w_mult"]
    nn_14 = {s: tuple(v) for s, v in cfg14["nn"].items()}
    noc_14 = tuple(cfg14["no_cfg"])
    tip_14 = tuple(cfg14["no_tip"])
    whub_14 = float(cfg14.get("w_hub", 0.25))
    rec14_5f, rec14_grp = v14_meta["v14_5f"], v14_meta["v14_grp"]

    def _assemble_v15(mode, w_mult_fi, w_mult_se, nn_picks, no_cfg, no_tip, w_hub):
        w_dir, w_hub_12, w_nm, _ = no_cfg
        zc_t, p_t, b_t = no_tip
        out = {}
        for tid, (zz, dm, dc4, dsw) in v11_parts[mode].items():
            s = SD.source_of(tid)
            dc5 = c5_parts[mode][tid]
            dfm = fise_mult_parts[mode][tid]
            if s == "FI":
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
                H = float(trees[tid]["H"])
                m_ab = zz > H + 1e-6
                if m_ab.any():
                    d_H = float(np.interp(H, zz, dt))
                    tf = np.clip((zz[m_ab] - H) / 0.5, 0.0, 1.0)
                    dt[m_ab] = np.maximum(d_H * (1.0 - tf) + 0.005 * tf, 0.005)
            out[tid] = (zz, _iso(dt))

        for tid, (zz, d9, ddir, dhub) in no_parts[mode].items():
            dnm = no_hom_cands[mode][w_hub][tid]
            w_b = max(0.0, 1.0 - w_dir - w_hub_12 - w_nm)
            dt = w_b * d9 + w_dir * ddir + w_hub_12 * dhub + w_nm * dnm
            H = float(trees[tid]["H"])
            dt = S13.apply_no_tip_taper(zz, dt, H, zc_t, p_t, b_t)
            if tip_12:
                m_ab = zz > H + 1e-6
                if m_ab.any():
                    d_H = float(np.interp(H, zz, dt))
                    tf = np.clip((zz[m_ab] - H) / 0.5, 0.0, 1.0)
                    dt[m_ab] = np.maximum(d_H * (1.0 - tf) + 0.005 * tf, 0.005)
            out[tid] = (zz, _iso(dt))
        return out

    v14_re5 = _assemble_v15("5f", wm_14["FI"], wm_14["SE"], nn_14, noc_14, tip_14, whub_14)
    v14_reg = _assemble_v15("grp", wm_14["FI"], wm_14["SE"], nn_14, noc_14, tip_14, whub_14)
    r5_re = ES.summary(ES.errors(refs2, v14_re5), w)
    rg_re = ES.summary(ES.errors(refs2, v14_reg), w)
    print(f"\nstem_v14 Recorded | 5f={rec14_5f['rmse']:.5f} (NO={rec14_5f['rmse_NO']:.5f}) | grp={rec14_grp['rmse']:.5f} (NO={rec14_grp['rmse_NO']:.5f})", flush=True)
    print(f"stem_v14 w/ v18  | 5f={r5_re['rmse']:.5f} (FI={r5_re['rmse_FI']:.5f} SE={r5_re['rmse_SE']:.5f} NO={r5_re['rmse_NO']:.5f}) | grp={rg_re['rmse']:.5f} (FI={rg_re['rmse_FI']:.5f} SE={rg_re['rmse_SE']:.5f} NO={rg_re['rmse_NO']:.5f})", flush=True)

    # Low-DOF NO Huber + Homog + Tip sweep
    b5_n0 = min(r5_re["rmse_NO"], rec14_5f["rmse_NO"])
    bg_n0 = min(rg_re["rmse_NO"], rec14_grp["rmse_NO"])
    best_no_w = (noc_14[2], whub_14)
    best_sc_n = 0.5 * (r5_re["rmse_NO"] + rg_re["rmse_NO"])
    for wh_mix in (0.0, 0.15, 0.25, 0.35, 0.45):
        for w_hom in (0.25, 0.35, 0.45, 0.55, 0.65):
            cfg_c = (0.0, 0.0, float(w_hom), 0.0)
            s5 = ES.summary(ES.errors(refs2, _assemble_v15("5f", wm_14["FI"], wm_14["SE"], nn_14, cfg_c, tip_14, wh_mix)), w)["rmse_NO"]
            sg = ES.summary(ES.errors(refs2, _assemble_v15("grp", wm_14["FI"], wm_14["SE"], nn_14, cfg_c, tip_14, wh_mix)), w)["rmse_NO"]
            if s5 < b5_n0 + 1e-6 and sg < bg_n0 + 1e-6 and 0.5 * (s5 + sg) < best_sc_n:
                best_sc_n, best_no_w = 0.5 * (s5 + sg), (float(w_hom), float(wh_mix))
    noc_win = (0.0, 0.0, best_no_w[0], 0.0)
    whub_win = best_no_w[1]

    b5_nt = ES.summary(ES.errors(refs2, _assemble_v15("5f", wm_14["FI"], wm_14["SE"], nn_14, noc_win, tip_14, whub_win)), w)["rmse_NO"]
    bg_nt = ES.summary(ES.errors(refs2, _assemble_v15("grp", wm_14["FI"], wm_14["SE"], nn_14, noc_win, tip_14, whub_win)), w)["rmse_NO"]
    tip_win = tip_14
    best_sc_t = 0.5 * (b5_nt + bg_nt)
    for zc in (0.70, 0.72, 0.76, 0.80):
        for pw in (0.75, 0.85, 0.95):
            for bt in (0.45, 0.60, 0.75, 0.85):
                tc = (zc, pw, bt)
                s5 = ES.summary(ES.errors(refs2, _assemble_v15("5f", wm_14["FI"], wm_14["SE"], nn_14, noc_win, tc, whub_win)), w)["rmse_NO"]
                sg = ES.summary(ES.errors(refs2, _assemble_v15("grp", wm_14["FI"], wm_14["SE"], nn_14, noc_win, tc, whub_win)), w)["rmse_NO"]
                if s5 < b5_nt - 1e-6 and sg < bg_nt - 1e-6 and 0.5 * (s5 + sg) < best_sc_t:
                    best_sc_t, tip_win = 0.5 * (s5 + sg), tc

    wm_win = dict(wm_14)
    nn_win = dict(nn_14)
    for src, kinds in [("FI", ("nn4", "nn5", "avg45", "mix45_70")), ("SE", ("nn4", "nn5", "avg35", "avg45"))]:
        b5_0 = ES.summary(ES.errors(refs2, _assemble_v15("5f", wm_win["FI"], wm_win["SE"], nn_win, noc_win, tip_win, whub_win)), w)[f"rmse_{src}"]
        bg_0 = ES.summary(ES.errors(refs2, _assemble_v15("grp", wm_win["FI"], wm_win["SE"], nn_win, noc_win, tip_win, whub_win)), w)[f"rmse_{src}"]
        best_sc = 0.5 * (b5_0 + bg_0)
        bw_m, bcfg = wm_win[src], nn_win[src]
        for wm in (0.0, 0.05, 0.10, 0.15):
            for nk in kinds:
                for wn in (0.20, 0.25, 0.30, 0.35, 0.40):
                    wf_c = float(wm) if src == "FI" else wm_win["FI"]
                    ws_c = float(wm) if src == "SE" else wm_win["SE"]
                    cn = dict(nn_win); cn[src] = (nk, float(wn))
                    s5 = ES.summary(ES.errors(refs2, _assemble_v15("5f", wf_c, ws_c, cn, noc_win, tip_win, whub_win)), w)[f"rmse_{src}"]
                    sg = ES.summary(ES.errors(refs2, _assemble_v15("grp", wf_c, ws_c, cn, noc_win, tip_win, whub_win)), w)[f"rmse_{src}"]
                    if s5 < b5_0 - 1e-6 and sg < bg_0 - 1e-6 and 0.5 * (s5 + sg) < best_sc:
                        best_sc, bw_m, bcfg = 0.5 * (s5 + sg), float(wm), (nk, float(wn))
                        b5_0, bg_0 = s5, sg
        wm_win[src], nn_win[src] = bw_m, bcfg

    v15_oofs = {md: _assemble_v15(md, wm_win["FI"], wm_win["SE"], nn_win, noc_win, tip_win, whub_win) for md in ("5f", "grp")}
    v15_s5 = ES.summary(ES.errors(refs2, v15_oofs["5f"]), w)
    v15_sg = ES.summary(ES.errors(refs2, v15_oofs["grp"]), w)
    print(f"\nStem v15 Final | 5f  rmse={v15_s5['rmse']:.5f} (FI={v15_s5['rmse_FI']:.5f}, SE={v15_s5['rmse_SE']:.5f}, NO={v15_s5['rmse_NO']:.5f}, mix={v15_s5['rmse_testmix']:.5f})", flush=True)
    print(f"Stem v15 Final | grp rmse={v15_sg['rmse']:.5f} (FI={v15_sg['rmse_FI']:.5f}, SE={v15_sg['rmse_SE']:.5f}, NO={v15_sg['rmse_NO']:.5f}, mix={v15_sg['rmse_testmix']:.5f})", flush=True)

    beats_v14 = (
        (v15_s5["rmse"] < rec14_5f["rmse"]) and (v15_sg["rmse"] < rec14_grp["rmse"])
        and (v15_s5["rmse_testmix"] < rec14_5f["rmse_testmix"]) and (v15_sg["rmse_testmix"] < rec14_grp["rmse_testmix"])
        and (v15_s5["rmse_FI"] <= rec14_5f["rmse_FI"] + 1e-4) and (v15_sg["rmse_FI"] <= rec14_grp["rmse_FI"] + 1e-4)
        and (v15_s5["rmse_SE"] <= rec14_5f["rmse_SE"] + 1e-4) and (v15_sg["rmse_SE"] <= rec14_grp["rmse_SE"] + 1e-4)
        and (v15_s5["rmse_NO"] <= rec14_5f["rmse_NO"] + 1e-4) and (v15_sg["rmse_NO"] <= rec14_grp["rmse_NO"] + 1e-4)
    )

    drifts = {}
    drift_ok = False
    rows = []
    if beats_v14:
        fold_t = {t: zlib.crc32(t.encode()) % 5 for t in sorted(trees)}
        X8_raw, y8_raw, _, g8_raw, _ = SD.train_rows(trees, r)
        f8_raw = np.array([fold_t[t] for t in g8_raw])
        m8_folds = [SD.model().fit(X8_raw[f8_raw != k], y8_raw[f8_raw != k]) for k in range(5)]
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
        for obj in (m8_folds, mods10_c2_folds, mods11_folds, mods_c5_folds, mods_fm_folds, mods_no9_folds):
            S14._set_n_jobs_one(obj)

        te_profs = {}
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
                    mains, c4s, c5s, fms = [], [], [], []
                    Xc5_t, _, c50_t, cal_t, env_t = S12.fise_c5_feats(
                        tid, t, cyl4_te, cyl5_te, w3_te, zz, tct, ect, test_w[tid], c2_te[tid]["zb"]
                    )
                    dsr_z = 2.0 * np.interp(zz, t["sz"], t["sr"])
                    srel_z = np.interp(zz, t["sz"], t["srel"])
                    X_fm_t, anc_t = S13.fise_mult_feats(
                        tid, t, cyl4_te, cyl5_te, w3_te, qp_te[tid], zz, dsr_z, srel_z, test_w[tid], c2_te[tid]["zb"]
                    )
                    for sv in range(5):
                        dm, dc4, _ = S11.predict_fi_se_v11_parts(s, Ft, d0t, tct, ect, mods11_folds[sv])
                        mains.append(dm); c4s.append(dc4)
                        c5s.append(S12.predict_fise_c5(s, Xc5_t, c50_t, cal_t, env_t, mods_c5_folds[sv]))
                        if wm_win[s] > 0.0:
                            fms.append(S13.predict_fise_mult(s, X_fm_t, anc_t, mods_fm_folds[sv]))
                    d_main, d_c5 = np.mean(mains, axis=0), np.mean(c5s, axis=0)
                    if s == "FI":
                        if w_fi_12[0] > 1e-9:
                            Ft2, d02, _, tc2, ec2 = S8.fise_feats_v8(
                                tid, t, c2_te[tid], qp_te[tid], zz, (zz, d8), test_w[tid],
                                c6_te[tid], sec_te, sec2_te, cyl2_te,
                            )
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
                        nk = "nn5"
                    if wn > 0.0:
                        dt = (1.0 - wn) * dt + wn * S13._interp_nn5(zz, "te", tid, nk, nn_all)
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
                return S13.apply_no_tip_taper(zz, dt, float(t["H"]), *tip_win)

            zz, D, z_laz_min, z_laz_max = S12.full_test_grid_and_extend_v12(tid, t, _pred)
            assert zz.min() <= min(-2.0, z_laz_min) + 1e-6 and zz.max() >= z_laz_max - 1e-6
            assert np.all(np.isfinite(D)) and np.all(D > 0) and np.all(np.diff(D) <= 1e-6)
            te_profs[tid] = (zz, D)
            rows += [(tid, float(a), round(float(b), 5)) for a, b in zip(zz, D)]

        drift_ok = True
        for src in ("FI", "SE"):
            tr_diffs = [np.mean(v15_oofs["5f"][t][1][v15_oofs["5f"][t][0] <= float(trees[t]["H"])] - np.interp(
                v15_oofs["5f"][t][0][v15_oofs["5f"][t][0] <= float(trees[t]["H"])], cyl4_tr[f"{t}_gz"], cyl4_tr[f"{t}_feats"][:, 9]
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
            if abs(drift) >= 0.0025:
                drift_ok = False
        if "226" in te_profs:
            d13_v = float(np.interp(1.3, *te_profs["226"]))
            if not (0.28 <= d13_v <= 0.38):
                drift_ok = False

    out_csv = ROOT / "preds" / f"stem_{tag}.csv"
    adopted = bool(beats_v14 and drift_ok)
    if adopted:
        pd.DataFrame(rows, columns=["TreeID", "Z", "D"]).to_csv(out_csv, index=False)
        print(f"\n>>> ADOPTED stem_{tag}.csv ({len(rows)} rows, 64/64 trees) in {time.time()-t0:.1f}s", flush=True)
    else:
        print(f"\n>>> STEM GATE: beats_v14={beats_v14}, drift_ok={drift_ok} -> preserving stem_v14.csv cleanly.", flush=True)
        shutil.copy2(ROOT / "preds" / "stem_v14.csv", out_csv)

    meta = dict(
        adopted=adopted, beats_v14=bool(beats_v14), drift_ok=bool(drift_ok), drifts=drifts,
        v14_rec_5f=rec14_5f, v14_rec_grp=rec14_grp, v15_5f=v15_s5, v15_grp=v15_sg,
        cfg=dict(w_mult=wm_win, nn={s: [nn_win[s][0], nn_win[s][1]] for s in ("FI", "SE")}, no_cfg=list(noc_win), no_tip=list(tip_win), w_hub=whub_win),
    )
    with open(ROOT / "preds" / f"stem_{tag}_meta.json", "w") as f:
        json.dump(meta, f, indent=2, default=float)


if __name__ == "__main__":
    main()
