"""Stem v6: Allometric lower-stem taper priors + monotone clean-sector envelope + Ridge smoothing."""
import sys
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
import eval_stem_var as EV
import stem_diam as SD
import stem_v3 as S3
import stem_v4 as S4
import stem_v5 as S5


def fise_feats_v6(tid, t, c2, qd, zz, p8_k, hm, R, sec_d):
    """Extend v5 features with anchored allometric taper curves, monotone clean-sector envelope, and clean-window stats."""
    Fv5, d0 = S5.fise_feats_v5(tid, t, c2, qd, zz, p8_k, hm, R, sec_d)
    H = float(t["H"])
    sz = sec_d[f"{tid}_z"]
    sf = sec_d[f"{tid}_f"]
    cmed, cfrac, q25_s = sf[:, 3], sf[:, 4], sf[:, 1]

    rel_sz = sz / max(H, 1.0)
    m_low = (rel_sz >= 0.12) & (rel_sz <= 0.52)
    zb8, dp8 = p8_k
    d20_p = float(np.interp(0.20 * H, zb8, dp8))
    if m_low.sum() >= 3:
        w_l = np.maximum(cfrac[m_low], 0.05)
        y_l = cmed[m_low]
        x_base = np.clip((H - sz[m_low]) / max(0.75 * H, 0.5), 0.02, 2.0)
        b60 = x_base ** 0.60
        a60 = float(np.sum(w_l * b60 * y_l) / max(np.sum(w_l * b60 * b60), 1e-6))
        b72 = x_base ** 0.72
        a72 = float(np.sum(w_l * b72 * y_l) / max(np.sum(w_l * b72 * b72), 1e-6))
        b90 = x_base ** 0.90
        a90 = float(np.sum(w_l * b90 * y_l) / max(np.sum(w_l * b90 * b90), 1e-6))
    else:
        a60 = d20_p * ((0.75 / 0.80) ** 0.60)
        a72 = d20_p * ((0.75 / 0.80) ** 0.72)
        a90 = d20_p * ((0.75 / 0.80) ** 0.90)

    rem = np.clip((H - zz) / max(0.75 * H, 0.5), 0.0, 2.0)
    taper60 = a60 * (rem ** 0.60)
    taper72 = a72 * (rem ** 0.72)
    taper90 = a90 * (rem ** 0.90)

    # Monotonic downward envelope on clean-sector median starting above butt swell (0.15H)
    cmed_env = cmed.copy()
    idx15 = int(np.searchsorted(sz, 0.15 * H))
    if idx15 < len(cmed_env):
        c_sm = np.convolve(np.pad(cmed_env, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
        cmed_env[idx15:] = np.minimum.accumulate(c_sm[idx15:])
    env_z = np.interp(zz, sz, cmed_env)

    loc_min6, loc_wmed6, loc_min12 = [], [], []
    for zi in zz:
        m6 = np.abs(sz - zi) <= 0.65
        m12 = np.abs(sz - zi) <= 1.25
        if m6.any():
            loc_min6.append(float(np.min(cmed[m6])))
            loc_wmed6.append(float(np.min(q25_s[m6])))
        else:
            loc_min6.append(float(np.interp(zi, sz, cmed)))
            loc_wmed6.append(float(np.interp(zi, sz, q25_s)))
        loc_min12.append(float(np.min(cmed[m12])) if m12.any() else loc_min6[-1])
    loc_min6 = np.array(loc_min6)
    loc_wmed6 = np.array(loc_wmed6)
    loc_min12 = np.array(loc_min12)

    cmed_up = np.interp(zz + 0.5, sz, cmed)
    cmed_dn = np.interp(np.maximum(zz - 0.5, 0.0), sz, cmed)
    cmed_cur = np.interp(zz, sz, cmed)

    extra6 = np.column_stack([
        taper72 - d0,
        taper90 - d0,
        loc_min6 - d0,
        loc_wmed6 - d0,
        loc_min12 - d0,
        cmed_cur - 0.5 * (cmed_up + cmed_dn),
        cmed_up - cmed_dn,
        np.full(len(zz), a72),
        taper60 - d0,
        env_z - d0,
        env_z - taper72,
    ])
    return np.hstack([Fv5, extra6]), d0


def fit_fise_models(X_fs, y_fs, src_fs, mask_j):
    mj = mask_j
    mf = mask_j & (src_fs == "FI")
    ms = mask_j & (src_fs == "SE")

    j1 = HistGradientBoostingRegressor(max_iter=260, learning_rate=0.025, max_leaf_nodes=14, min_samples_leaf=25, l2_regularization=6.0, random_state=0).fit(X_fs[mj], y_fs[mj])
    j2 = lgb.LGBMRegressor(n_estimators=260, learning_rate=0.025, num_leaves=14, min_child_samples=25, reg_lambda=6.0, subsample=0.8, colsample_bytree=0.7, random_state=1, verbose=-1, n_jobs=4).fit(X_fs[mj], y_fs[mj])
    j3 = ExtraTreesRegressor(n_estimators=250, min_samples_leaf=8, max_features=0.6, random_state=2, n_jobs=-1).fit(X_fs[mj], y_fs[mj])
    jr = make_pipeline(StandardScaler(), Ridge(alpha=500.0)).fit(X_fs[mj], y_fs[mj])

    f1 = HistGradientBoostingRegressor(max_iter=240, learning_rate=0.025, max_leaf_nodes=12, min_samples_leaf=25, l2_regularization=6.0, random_state=0).fit(X_fs[mf], y_fs[mf])
    f2 = lgb.LGBMRegressor(n_estimators=240, learning_rate=0.025, num_leaves=12, min_child_samples=25, reg_lambda=6.0, subsample=0.8, colsample_bytree=0.7, random_state=1, verbose=-1, n_jobs=4).fit(X_fs[mf], y_fs[mf])
    f3 = ExtraTreesRegressor(n_estimators=250, min_samples_leaf=8, max_features=0.6, random_state=2, n_jobs=-1).fit(X_fs[mf], y_fs[mf])
    fr = make_pipeline(StandardScaler(), Ridge(alpha=300.0)).fit(X_fs[mf], y_fs[mf])

    se1 = make_pipeline(StandardScaler(), Ridge(alpha=200.0)).fit(X_fs[ms, :15], y_fs[ms])
    se2 = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X_fs[ms, :15], y_fs[ms])
    se3 = HistGradientBoostingRegressor(max_iter=100, learning_rate=0.03, max_leaf_nodes=6, min_samples_leaf=25, l2_regularization=10.0, random_state=0).fit(X_fs[ms, :15], y_fs[ms])
    se_r = make_pipeline(StandardScaler(), Ridge(alpha=300.0)).fit(X_fs[ms], y_fs[ms])
    return (j1, j2, j3, jr), (f1, f2, f3, fr), (se1, se2, se3, se_r)


def predict_fi_se(src, Ft, d0t, j_m, f_m, se_m):
    j1, j2, j3, jr = j_m
    f1, f2, f3, fr = f_m
    se1, se2, se3, se_r = se_m
    if src == "FI":
        dj = S4.iso_blend_fise(d0t, Ft, (j1, j2, j3), (0.4, 0.4, 0.2))
        df = S4.iso_blend_fise(d0t, Ft, (f1, f2, f3), (0.4, 0.4, 0.2))
        dr = S4.iso_blend_fise(d0t, Ft, (jr, fr), (0.5, 0.5))
        return 0.60 * (0.5 * dj + 0.5 * df) + 0.40 * dr
    d_s3 = S4.iso_blend_fise(d0t, Ft[:, :15], (se1, se2, se3), (0.4, 0.4, 0.2))
    d_et = S4.iso_blend_fise(d0t, Ft, (j3,), (1.0,))
    d_sr = S4.iso_blend_fise(d0t, Ft, (jr, se_r), (0.5, 0.5))
    return 0.75 * (0.5 * d_s3 + 0.5 * d_et) + 0.25 * d_sr


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "v6"
    wtag = sys.argv[2] if len(sys.argv) > 2 else "v5"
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
    oof_w = dict(np.load(ROOT / "preds" / f"oof_{wtag}.npz"))
    test_w = dict(np.load(ROOT / "preds" / f"test_heat_{wtag}.npz"))

    no_tr_tids = sorted([t for t in trees if SD.source_of(t) == "NO"])
    no_tr = S3.extract_no_rich("train", no_tr_tids, c2_tr)
    no_te_tids = sorted([t for t in test if SD.source_of(t) == "NO"])
    no_te = S3.extract_no_rich("test", no_te_tids, c2_te)

    p8 = ES.oof_profiles(trees, ES.V2, 0.5)
    ph = EV.oof_honly(trees, ES.V2)
    tids = sorted(set(r.TreeID) & set(trees))
    fold_t = {t: zlib.crc32(t.encode()) % 5 for t in tids}

    rows_X, rows_y, rows_g, rows_s = [], [], [], []
    for tid in fise_tr:
        if tid not in refs2:
            continue
        zr, dr = refs2[tid]
        F, d0 = fise_feats_v6(tid, trees[tid], c2_tr[tid], qp_tr[tid], zr, p8[tid], oof_w[tid], c6_tr[tid], sec_tr)
        rows_X.append(F); rows_y.append(dr - d0)
        rows_g += [tid] * len(zr); rows_s += [SD.source_of(tid)] * len(zr)
    X_fs = np.vstack(rows_X); y_fs = np.concatenate(rows_y)
    g_fs = np.array(rows_g); src_fs = np.array(rows_s)
    fold_fs = np.array([fold_t[t] for t in g_fs])

    X_no, y_no, g_no = [], [], []
    for tid in no_tr_tids:
        zr, dr = refs2[tid]
        d8 = np.interp(zr, *p8[tid]); dh = np.interp(zr, *ph[tid])
        X_no.append(S3.no_feats(trees[tid], no_tr[tid], zr, d8, dh))
        y_no.append(dr - (0.6 * d8 + 0.4 * dh))
        g_no += [tid] * len(zr)
    X_no = np.vstack(X_no); y_no = np.concatenate(y_no); g_no = np.array(g_no)
    fold_no = np.array([fold_t[t] for t in g_no])

    p_v6 = {}
    for k in range(5):
        j_m, f_m, se_m = fit_fise_models(X_fs, y_fs, src_fs, fold_fs != k)
        for tid in [t for t in fise_tr if fold_t[t] == k]:
            zz = ES.grid(trees[tid], 0.5)
            Ft, d0t = fise_feats_v6(tid, trees[tid], c2_tr[tid], qp_tr[tid], zz, p8[tid], oof_w[tid], c6_tr[tid], sec_tr)
            p_v6[tid] = (zz, predict_fi_se(SD.source_of(tid), Ft, d0t, j_m, f_m, se_m))

        mn = (fold_no != k)
        no_reg = make_pipeline(StandardScaler(), Ridge(alpha=2.0)).fit(X_no[mn], y_no[mn])
        for tid in [t for t in no_tr_tids if fold_t[t] == k]:
            zz = p8[tid][0]; d8 = p8[tid][1]; dh = np.interp(zz, *ph[tid])
            Ft = S3.no_feats(trees[tid], no_tr[tid], zz, d8, dh)
            D = np.maximum(0.6 * d8 + 0.4 * dh + no_reg.predict(Ft), 0.005)
            p_v6[tid] = (zz, ES.iso_dec(D, np.ones(len(zz))))

    print("v6 OOF:", ES.fmt(ES.summary(ES.errors(refs2, p_v6), w)), flush=True)

    X8_raw, y8_raw, _, _, _ = SD.train_rows(trees, r)
    m8_f = SD.model().fit(X8_raw, y8_raw)
    Xh_raw, yh_raw = [], []
    for tid, gr in r.groupby("TreeID"):
        if tid in trees:
            Xh_raw.append(EV.honly_feats(trees[tid], tid, gr.Z.values)); yh_raw.append(gr.D.values)
    mh_f = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, random_state=0).fit(np.vstack(Xh_raw), np.concatenate(yh_raw))
    no_reg_f = make_pipeline(StandardScaler(), Ridge(alpha=2.0)).fit(X_no, y_no)
    j_mf, f_mf, se_mf = fit_fise_models(X_fs, y_fs, src_fs, np.ones(len(y_fs), dtype=bool))

    rows = []
    for tid in sorted(test):
        t = test[tid]; zz = ES.grid(t, 0.5); s = SD.source_of(tid)
        F8, dfit = SD.feats(t, tid, zz)
        d8 = np.maximum(dfit + m8_f.predict(F8), 0.005)
        if s in ("FI", "SE"):
            Ft, d0t = fise_feats_v6(tid, t, c2_te[tid], qp_te[tid], zz, (zz, d8), test_w[tid], c6_te[tid], sec_te)
            D = predict_fi_se(s, Ft, d0t, j_mf, f_mf, se_mf)
        else:
            dh = np.maximum(mh_f.predict(EV.honly_feats(t, tid, zz)), 0.005)
            Ft = S3.no_feats(t, no_te[tid], zz, d8, dh)
            D = np.maximum(0.6 * d8 + 0.4 * dh + no_reg_f.predict(Ft), 0.005)
            D = ES.iso_dec(D, np.ones(len(zz)))
        rows += [(tid, float(a), round(float(b), 5)) for a, b in zip(zz, D)]

    out_csv = ROOT / "preds" / f"stem_{tag}.csv"
    pd.DataFrame(rows, columns=["TreeID", "Z", "D"]).to_csv(out_csv, index=False)
    print(f"Wrote {out_csv} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
