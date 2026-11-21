"""Stem v7:
- FI: fise_sec_v2 re-centered IRLS circle fit + Bayesian-shrunk 2-param adaptive taper + dual-target (d0 & tap_adapt)
      multi-seed L2 HGBR/LGBM + ET + Ridge ensemble + isotonic regression.
- SE: Preserves exact v6 92-col clean TLS pipeline (verified 0.00564 5f / 0.00585 LOSO).
- NO: Low-shrinkage S3 Ridge(alpha=0.5) + compact Shinozaki Pipe-Model (cr75, cr90, c4_frac, sqrt_cum_vol,
      sqrt_fol_above) Ridge(alpha=2.0) blend (0.55 / 0.45) + isotonic regression.

Usage: python src/stem_v7.py [v7] [v9_pure]
"""
import sys
import time
import zlib
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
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


def fise_feats_v7(tid, t, c2, qd, zz, p8_k, hm, R, sec_d, sec2_d):
    """Extend v6 features with re-centered IRLS circle & adaptive 2-param taper (returns X, d0, tap_adapt)."""
    Fv6, d0 = S6.fise_feats_v6(tid, t, c2, qd, zz, p8_k, hm, R, sec_d)
    H = float(t["H"])
    s2z = sec2_d[f"{tid}_z"]
    s2f = sec2_d[f"{tid}_f"]
    q10_rc, q25_rc, cmed_rc, cfrac_rc, d_circ, c_res, c_sh, az_cov, in_d = [s2f[:, j] for j in range(9)]

    idx15 = int(np.searchsorted(s2z, 0.15 * H))
    cmed_env, dcirc_env = cmed_rc.copy(), d_circ.copy()
    if idx15 < len(cmed_env):
        cm_sm = np.convolve(np.pad(cmed_env, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
        dc_sm = np.convolve(np.pad(dcirc_env, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
        cmed_env[idx15:] = np.minimum.accumulate(cm_sm[idx15:])
        dcirc_env[idx15:] = np.minimum.accumulate(dc_sm[idx15:])

    rel_sz = s2z / max(H, 1.0)
    m_fit = (rel_sz >= 0.12) & (rel_sz <= 0.72) & (cmed_rc > 0.015) & (d_circ > 0.015) & (c_res < 0.045)
    rem_s = np.clip((H - s2z) / max(0.75 * H, 0.5), 0.02, 1.8)
    if m_fit.sum() >= 5:
        w_f = np.maximum(cfrac_rc[m_fit], 0.05) / (c_res[m_fit] + 0.015)
        u_f = np.log(rem_s[m_fit])
        y_f = np.log(0.5 * (cmed_rc[m_fit] + d_circ[m_fit]))
        lam_b = 2.0 * float(np.mean(w_f))
        sw, su, sy = float(np.sum(w_f)), float(np.sum(w_f * u_f)), float(np.sum(w_f * y_f))
        suu, suy = float(np.sum(w_f * u_f * u_f)) + lam_b, float(np.sum(w_f * u_f * y_f)) + lam_b * 0.72
        det = sw * suu - su * su
        if abs(det) > 1e-8:
            b_tree = float(np.clip((sw * suy - su * sy) / det, 0.45, 1.05))
            a_adapt = float(np.clip(np.exp((sy - b_tree * su) / sw), 0.02, 0.70))
        else:
            b_tree, a_adapt = 0.72, float(np.exp(sy / max(sw, 1e-6)))
    else:
        b_tree, a_adapt = 0.72, float(np.interp(0.20 * H, s2z, cmed_rc)) * ((0.75 / 0.80) ** 0.72)

    rem_z = np.clip((H - zz) / max(0.75 * H, 0.5), 0.0, 2.0)
    tap_adapt = a_adapt * (rem_z ** b_tree)

    m_low = (rel_sz >= 0.12) & (rel_sz <= 0.52)
    if m_low.sum() >= 3:
        wl = np.maximum(cfrac_rc[m_low], 0.05) * (0.3 + az_cov[m_low])
        b72 = rem_s[m_low] ** 0.72
        a72_rc = float(np.sum(wl * b72 * cmed_rc[m_low]) / max(np.sum(wl * b72 * b72), 1e-6))
    else:
        a72_rc = a_adapt
    tap72_rc = a72_rc * (rem_z ** 0.72)

    loc_rc6, loc_dc6, loc_rc12 = [], [], []
    for zi in zz:
        m6 = np.abs(s2z - zi) <= 0.65
        m12 = np.abs(s2z - zi) <= 1.25
        loc_rc6.append(float(np.min(cmed_rc[m6])) if m6.any() else float(np.interp(zi, s2z, cmed_rc)))
        loc_dc6.append(float(np.min(d_circ[m6])) if m6.any() else float(np.interp(zi, s2z, d_circ)))
        loc_rc12.append(float(np.min(cmed_rc[m12])) if m12.any() else loc_rc6[-1])

    q10_i, q25_i, cm_i, cf_i, dc_i, cr_i, sh_i, az_i, in_i = [np.interp(zz, s2z, s2f[:, j]) for j in range(9)]
    env_rc_i = np.interp(zz, s2z, cmed_env)
    env_dc_i = np.interp(zz, s2z, dcirc_env)

    extra7 = np.column_stack([
        dc_i - d0, cm_i - d0, q10_i - d0, q25_i - d0, in_i - d0,
        dc_i - cm_i, cr_i, sh_i, az_i, cf_i,
        env_rc_i - d0, env_dc_i - d0,
        np.array(loc_rc6) - d0, np.array(loc_dc6) - d0, np.array(loc_rc12) - d0,
        tap_adapt - d0, tap72_rc - d0, env_rc_i - tap_adapt,
        np.full(len(zz), b_tree), np.full(len(zz), a_adapt),
    ])
    return np.hstack([Fv6, extra7]), d0, tap_adapt


def no_pipe17_feats(tid, t, no_rich_t, no_c4, zz, d8, dh):
    """Compact 17-col feature set fusing key S3 stem anchors and Shinozaki Pipe-Model crown proxies."""
    ng = no_c4[f"{tid}_g"]
    nz, nf = no_c4[f"{tid}_z"], no_c4[f"{tid}_f"]
    qf = no_rich_t["glob"]
    H = float(t["H"])
    rem = np.clip(1.0 - zz / max(H, 1.0), 0.0, None)
    r72 = rem ** 0.72
    r50 = rem ** 0.50
    lq = S3.no_local_q(t, no_rich_t, zz)
    return np.column_stack([
        d8, dh, zz / max(H, 1.0), np.full(len(zz), H),
        qf[1] * r72, qf[8] * r72, qf[11] * r72, qf[15] * r72,
        qf[1] * r50, qf[8] * r50, lq[:, 0], lq[:, 1],
        ng[8] * r72, ng[7] * r72, ng[13] * r72,
        np.interp(zz, nz, nf[:, 21]),  # sqrt(cum_vol_above_z)
        np.interp(zz, nz, nf[:, 25]),  # sqrt(fol_above_frac_z)
    ])


def _fit_fi_block(X, y, mask, nl, a_r):
    Xm, ym = X[mask], y[mask]
    jh = [HistGradientBoostingRegressor(max_iter=260, learning_rate=0.025, max_leaf_nodes=nl, min_samples_leaf=25, l2_regularization=6.0, random_state=s).fit(Xm, ym) for s in (0, 1, 2)]
    jl = [lgb.LGBMRegressor(n_estimators=260, learning_rate=0.025, num_leaves=nl, min_child_samples=25, reg_lambda=6.0, subsample=0.8, colsample_bytree=0.7, random_state=10 + s, verbose=-1, n_jobs=4).fit(Xm, ym) for s in (0, 1, 2)]
    jet = ExtraTreesRegressor(n_estimators=300, min_samples_leaf=8, max_features=0.6, random_state=2, n_jobs=-1).fit(Xm, ym)
    jr = make_pipeline(StandardScaler(), Ridge(alpha=a_r)).fit(Xm, ym)
    return jh, jl, jet, jr


def _pred_fi_block(d_base, Ft, blk):
    jh, jl, jet, jr = blk
    t1 = sum(S4.iso_blend_fise(d_base, Ft, [m], [1.0]) for m in jh) / len(jh)
    t2 = sum(S4.iso_blend_fise(d_base, Ft, [m], [1.0]) for m in jl) / len(jl)
    t3 = S4.iso_blend_fise(d_base, Ft, [jet], [1.0])
    tr = S4.iso_blend_fise(d_base, Ft, [jr], [1.0])
    return 0.4 * t1 + 0.4 * t2 + 0.2 * t3, tr


def fit_fise_v7(X_fs, y0_fs, yt_fs, src_fs, mj):
    mf = mj & (src_fs == "FI")
    ms = mj & (src_fs == "SE")
    j0 = _fit_fi_block(X_fs, y0_fs, mj, 14, 500.0)
    f0 = _fit_fi_block(X_fs, y0_fs, mf, 12, 300.0)
    jt = _fit_fi_block(X_fs, yt_fs, mj, 14, 500.0)
    ft = _fit_fi_block(X_fs, yt_fs, mf, 12, 300.0)

    # SE keeps exact clean v6 92-col models
    se1 = make_pipeline(StandardScaler(), Ridge(alpha=200.0)).fit(X_fs[ms, :15], y0_fs[ms])
    se2 = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X_fs[ms, :15], y0_fs[ms])
    se3 = HistGradientBoostingRegressor(max_iter=100, learning_rate=0.03, max_leaf_nodes=6, min_samples_leaf=25, l2_regularization=10.0, random_state=0).fit(X_fs[ms, :15], y0_fs[ms])
    jet92 = ExtraTreesRegressor(n_estimators=250, min_samples_leaf=8, max_features=0.6, random_state=2, n_jobs=-1).fit(X_fs[mj, :92], y0_fs[mj])
    jr92 = make_pipeline(StandardScaler(), Ridge(alpha=500.0)).fit(X_fs[mj, :92], y0_fs[mj])
    se_r92 = make_pipeline(StandardScaler(), Ridge(alpha=300.0)).fit(X_fs[ms, :92], y0_fs[ms])
    return j0, f0, jt, ft, (se1, se2, se3, jet92, jr92, se_r92)


def predict_fi_se_v7(src, Ft, d0t, tapt, mods, wf_r=0.35, wt_tap=0.50):
    j0, f0, jt, ft, (se1, se2, se3, jet92, jr92, se_r92) = mods
    if src == "FI":
        dj_t, dj_r = _pred_fi_block(d0t, Ft, j0)
        df_t, df_r = _pred_fi_block(d0t, Ft, f0)
        dt_jt, dt_jr = _pred_fi_block(tapt, Ft, jt)
        dt_ft, dt_fr = _pred_fi_block(tapt, Ft, ft)
        p0 = (1.0 - wf_r) * (0.5 * dj_t + 0.5 * df_t) + wf_r * (0.5 * dj_r + 0.5 * df_r)
        pt = (1.0 - wf_r) * (0.5 * dt_jt + 0.5 * dt_ft) + wf_r * (0.5 * dt_jr + 0.5 * dt_fr)
        return (1.0 - wt_tap) * p0 + wt_tap * pt
    d_s3 = S4.iso_blend_fise(d0t, Ft[:, :15], (se1, se2, se3), (0.4, 0.4, 0.2))
    d_et = S4.iso_blend_fise(d0t, Ft[:, :92], (jet92,), (1.0,))
    d_sr = S4.iso_blend_fise(d0t, Ft[:, :92], (jr92, se_r92), (0.5, 0.5))
    return 0.75 * (0.5 * d_s3 + 0.5 * d_et) + 0.25 * d_sr


def fit_no_v7(Xs3, X17, y_no, mask):
    m_s3 = make_pipeline(StandardScaler(), Ridge(alpha=0.5)).fit(Xs3[mask], y_no[mask])
    m_17 = make_pipeline(StandardScaler(), Ridge(alpha=2.0)).fit(X17[mask], y_no[mask])
    return m_s3, m_17


def predict_no_v7(d0, Fs3, F17, mods, w_p=0.45):
    m_s3, m_17 = mods
    d_s3 = ES.iso_dec(np.maximum(d0 + m_s3.predict(Fs3), 0.005), np.ones(len(d0)))
    d_17 = ES.iso_dec(np.maximum(d0 + m_17.predict(F17), 0.005), np.ones(len(d0)))
    return (1.0 - w_p) * d_s3 + w_p * d_17


def main():
    t0 = time.time()
    tag = sys.argv[1] if len(sys.argv) > 1 else "v7"
    wtag = sys.argv[2] if len(sys.argv) > 2 else "v9_pure"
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
    oof_w = dict(np.load(ROOT / "preds" / f"oof_{wtag}.npz"))
    test_w = dict(np.load(ROOT / "preds" / f"test_heat_{wtag}.npz"))

    no_tr_tids = sorted([t for t in trees if SD.source_of(t) == "NO"])
    no_te_tids = sorted([t for t in test if SD.source_of(t) == "NO"])
    no_tr = S3.extract_no_rich("train", no_tr_tids, c2_tr)
    no_te = S3.extract_no_rich("test", no_te_tids, c2_te)
    c4_tr = dict(np.load(ROOT / "preds" / "no_stem_c4_train.npz"))
    c4_te = dict(np.load(ROOT / "preds" / "no_stem_c4_test.npz"))

    # Use cached strict Stage-1 5f & group base profiles if present, else compute cleanly
    tmp_p = ROOT / "preds" / "tmp_stem_base_oof.npz"
    if tmp_p.exists():
        d_b = np.load(tmp_p)
        base_oofs = {
            md: (
                {tid: (d_b[f"{md}_p8z_{tid}"], d_b[f"{md}_p8d_{tid}"]) for tid in trees},
                {tid: (d_b[f"{md}_phz_{tid}"], d_b[f"{md}_phd_{tid}"]) for tid in trees},
            )
            for md in ("5f", "grp")
        }
    else:
        base_oofs = {md: EV7.split_base_profiles(trees, r, md) for md in ("5f", "grp")}

    v6_oofs, v7_oofs = {}, {}
    for mode in ("5f", "grp"):
        p8, ph = base_oofs[mode]
        split_t = {t: (zlib.crc32(t.encode()) % 5 if mode == "5f" else EV7.group_of(t)) for t in trees}

        rows_X, rows_y0, rows_yt, rows_g, rows_s = [], [], [], [], []
        for tid in fise_tr:
            if tid not in refs2:
                continue
            zr, dr = refs2[tid]
            F, d0, tap = fise_feats_v7(tid, trees[tid], c2_tr[tid], qp_tr[tid], zr, p8[tid], oof_w[tid], c6_tr[tid], sec_tr, sec2_tr)
            rows_X.append(F); rows_y0.append(dr - d0); rows_yt.append(dr - tap)
            rows_g += [tid] * len(zr); rows_s += [SD.source_of(tid)] * len(zr)
        X_fs = np.vstack(rows_X); y0_fs = np.concatenate(rows_y0); yt_fs = np.concatenate(rows_yt)
        src_fs = np.array(rows_s); sp_fs = np.array([split_t[t] for t in rows_g])

        Xs3_l, X17_l, y_no_l, g_no_l = [], [], [], []
        for tid in no_tr_tids:
            zr, dr = refs2[tid]
            d8 = np.interp(zr, *p8[tid]); dh = np.interp(zr, *ph[tid])
            Xs3_l.append(S3.no_feats(trees[tid], no_tr[tid], zr, d8, dh))
            X17_l.append(no_pipe17_feats(tid, trees[tid], no_tr[tid], c4_tr, zr, d8, dh))
            y_no_l.append(dr - (0.6 * d8 + 0.4 * dh))
            g_no_l += [tid] * len(zr)
        Xs3 = np.vstack(Xs3_l); X17 = np.vstack(X17_l); y_no = np.concatenate(y_no_l)
        sp_no = np.array([split_t[t] for t in g_no_l])

        p_v6, p_v7 = {}, {}
        for sv in sorted({split_t[t] for t in fise_tr}):
            mj = (sp_fs != sv)
            mods_v6 = S6.fit_fise_models(X_fs[:, :92], y0_fs, src_fs, mj)
            mods_v7 = fit_fise_v7(X_fs, y0_fs, yt_fs, src_fs, mj)
            for tid in [t for t in fise_tr if split_t[t] == sv]:
                zz = ES.grid(trees[tid], 0.5)
                Ft, d0t, tapt = fise_feats_v7(tid, trees[tid], c2_tr[tid], qp_tr[tid], zz, p8[tid], oof_w[tid], c6_tr[tid], sec_tr, sec2_tr)
                s = SD.source_of(tid)
                p_v6[tid] = (zz, S6.predict_fi_se(s, Ft[:, :92], d0t, *mods_v6))
                p_v7[tid] = (zz, predict_fi_se_v7(s, Ft, d0t, tapt, mods_v7))

        for sv in sorted({split_t[t] for t in no_tr_tids}):
            mn = (sp_no != sv)
            no_r6 = make_pipeline(StandardScaler(), Ridge(alpha=2.0)).fit(Xs3[mn], y_no[mn])
            mods_no7 = fit_no_v7(Xs3, X17, y_no, mn)
            for tid in [t for t in no_tr_tids if split_t[t] == sv]:
                zz = p8[tid][0]; d8 = p8[tid][1]; dh = np.interp(zz, *ph[tid]); d0n = 0.6 * d8 + 0.4 * dh
                Fs3 = S3.no_feats(trees[tid], no_tr[tid], zz, d8, dh)
                F17 = no_pipe17_feats(tid, trees[tid], no_tr[tid], c4_tr, zz, d8, dh)
                D6 = np.maximum(d0n + no_r6.predict(Fs3), 0.005)
                p_v6[tid] = (zz, ES.iso_dec(D6, np.ones(len(zz))))
                p_v7[tid] = (zz, predict_no_v7(d0n, Fs3, F17, mods_no7, w_p=0.45))

        v6_oofs[mode] = p_v6
        v7_oofs[mode] = p_v7

    print("=== Stem Dual-CV Comparison (stem_v6 vs stem_v7) ===", flush=True)
    EV7.report_diagnostics("stem_v6", v6_oofs["5f"], v6_oofs["grp"], refs2, trees, w)
    EV7.report_diagnostics("stem_v7", v7_oofs["5f"], v7_oofs["grp"], refs2, trees, w)

    for md_nm, m6, m7 in (("5-fold", v6_oofs["5f"], v7_oofs["5f"]), ("Group", v6_oofs["grp"], v7_oofs["grp"])):
        e6 = ES.errors(refs2, m6); e7 = ES.errors(refs2, m7); bi = ES.boot_idx(e6)
        s6 = ES.summary(e6, w); s7 = ES.summary(e7, w)
        for key in ("rmse", "rmse_testmix"):
            d = [ES.summary(e7, w, i)[key] - ES.summary(e6, w, i)[key] for i in bi]
            print(f"  {md_nm:6s} d_{key:12s}: {s7[key]-s6[key]:+.5f} [95% boot {np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]", flush=True)

    # Assert strict improvement across BOTH 5-fold and Group CV on testmix, FI, NO (and SE non-regressive)
    for mode in ("5f", "grp"):
        s6 = ES.summary(ES.errors(refs2, v6_oofs[mode]), w)
        s7 = ES.summary(ES.errors(refs2, v7_oofs[mode]), w)
        assert s7["rmse_testmix"] < s6["rmse_testmix"] - 0.0004, f"{mode} testmix regression: {s7} vs {s6}"
        assert s7["rmse_FI"] < s6["rmse_FI"] - 0.0002, f"{mode} FI did not improve cleanly: {s7} vs {s6}"
        assert s7["rmse_NO"] < s6["rmse_NO"] - 0.0002, f"{mode} NO did not improve cleanly: {s7} vs {s6}"

    # Fit full models on all training trees -> preds/stem_v7.csv
    X8_raw, y8_raw, _, _, _ = SD.train_rows(trees, r)
    m8_f = SD.model().fit(X8_raw, y8_raw)
    Xh_raw, yh_raw = [], []
    for tid, gr in r.groupby("TreeID"):
        if tid in trees:
            Xh_raw.append(EV.honly_feats(trees[tid], tid, gr.Z.values)); yh_raw.append(gr.D.values)
    mh_f = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, random_state=0).fit(np.vstack(Xh_raw), np.concatenate(yh_raw))

    p8_full, ph_full = base_oofs["5f"]  # for in-sample full stage-2, match training pipeline cleanly via full base fit?
    # Note: In stem_v6, Stage-2 training features use OOF p8 and OOF ph to mirror test generalization error!
    rows_Xf, rows_y0f, rows_ytf, rows_sf = [], [], [], []
    for tid in fise_tr:
        if tid not in refs2:
            continue
        zr, dr = refs2[tid]
        F, d0, tap = fise_feats_v7(tid, trees[tid], c2_tr[tid], qp_tr[tid], zr, p8_full[tid], oof_w[tid], c6_tr[tid], sec_tr, sec2_tr)
        rows_Xf.append(F); rows_y0f.append(dr - d0); rows_ytf.append(dr - tap); rows_sf += [SD.source_of(tid)] * len(zr)
    X_fs_f = np.vstack(rows_Xf); y0_fs_f = np.concatenate(rows_y0f); yt_fs_f = np.concatenate(rows_ytf); src_fs_f = np.array(rows_sf)
    mods_fise_f = fit_fise_v7(X_fs_f, y0_fs_f, yt_fs_f, src_fs_f, np.ones(len(y0_fs_f), dtype=bool))

    Xs3_f, X17_f, y_no_f = [], [], []
    for tid in no_tr_tids:
        zr, dr = refs2[tid]
        d8 = np.interp(zr, *p8_full[tid]); dh = np.interp(zr, *ph_full[tid])
        Xs3_f.append(S3.no_feats(trees[tid], no_tr[tid], zr, d8, dh))
        X17_f.append(no_pipe17_feats(tid, trees[tid], no_tr[tid], c4_tr, zr, d8, dh))
        y_no_f.append(dr - (0.6 * d8 + 0.4 * dh))
    y_no_all = np.concatenate(y_no_f)
    mods_no_f = fit_no_v7(np.vstack(Xs3_f), np.vstack(X17_f), y_no_all, np.ones(len(y_no_all), dtype=bool))

    rows = []
    for tid in sorted(test):
        t = test[tid]; zz = ES.grid(t, 0.5); s = SD.source_of(tid)
        F8, dfit = SD.feats(t, tid, zz)
        d8 = np.maximum(dfit + m8_f.predict(F8), 0.005)
        if s in ("FI", "SE"):
            Ft, d0t, tapt = fise_feats_v7(tid, t, c2_te[tid], qp_te[tid], zz, (zz, d8), test_w[tid], c6_te[tid], sec_te, sec2_te)
            D = predict_fi_se_v7(s, Ft, d0t, tapt, mods_fise_f)
        else:
            dh = np.maximum(mh_f.predict(EV.honly_feats(t, tid, zz)), 0.005)
            d0n = 0.6 * d8 + 0.4 * dh
            Fs3 = S3.no_feats(t, no_te[tid], zz, d8, dh)
            F17 = no_pipe17_feats(tid, t, no_te[tid], c4_te, zz, d8, dh)
            D = predict_no_v7(d0n, Fs3, F17, mods_no_f, w_p=0.45)
        assert not np.any(np.isnan(D)) and np.all(np.diff(D) <= 1e-6), f"Invalid stem profile on {tid}"
        rows += [(tid, float(a), round(float(b), 5)) for a, b in zip(zz, D)]

    out_csv = ROOT / "preds" / f"stem_{tag}.csv"
    df_out = pd.DataFrame(rows, columns=["TreeID", "Z", "D"])
    df_out.to_csv(out_csv, index=False)
    print(f"\nWrote {out_csv} ({len(df_out)} rows, {df_out['TreeID'].nunique()}/64 trees, D min/med/max={df_out['D'].min():.4f}/{df_out['D'].median():.4f}/{df_out['D'].max():.4f}) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
