"""Stem v4: Pipe-Model whorl-aware upper-stem features + multi-height p8/qprof taper anchors."""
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


def load_c6_rings(mode, tids):
    return {k: np.load(ROOT / "cache6" / mode / f"{k}.npz")["R"] for k in tids}


def fise_feats_v4(tid, t, c2, qd, zz, p8_k, hm, R):
    Fb, d0 = S3.fi_se_feats(tid, t, c2, qd, zz)
    H = float(t["H"])
    zb8, dp8 = p8_k
    anc = [float(np.interp(p * H, zb8, dp8)) for p in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7)]
    a20 = max(anc[3], 0.02)
    a10 = max(anc[1], 0.02)
    a50 = anc[7]
    qz, qq = qd[0], qd[1]
    q20 = float(np.interp(0.2 * H, qz, qq[:, 1]))
    q50 = float(np.interp(0.5 * H, qz, qq[:, 1]))
    anch = np.column_stack([
        *[np.full(len(zz), a) for a in anc],
        d0 / a20,
        d0 / a10,
        d0 / max(a50, 0.01),
        np.full(len(zz), (anc[6] - anc[1]) / max(0.3 * H, 1.0)),
        np.full(len(zz), (anc[8] - anc[3]) / max(0.4 * H, 1.0)),
        np.full(len(zz), anc[7] / a20),
        np.full(len(zz), H / a20),
        np.full(len(zz), q20 / a20),
        np.full(len(zz), q50 / max(a50, 0.01)),
    ])
    wzb = c2["zb"]
    wh = np.interp(wzb, np.linspace(wzb[0], wzb[-1], len(hm)), hm) if len(hm) != len(wzb) else hm
    peaks = wzb[wh > 0.25]
    zc_w = float(peaks[0]) if len(peaks) else float(c2["z_crown"])
    tot_w = float(wh.sum()) + 1e-4
    cw_abv = np.array([float(wh[wzb >= zi].sum()) / tot_w for zi in zz])
    h_loc = np.array([float(wh[np.abs(wzb - zi) <= 0.15].max()) if np.any(np.abs(wzb - zi) <= 0.15) else 0.0 for zi in zz])
    h_w50 = np.array([float(wh[np.abs(wzb - zi) <= 0.50].mean()) if np.any(np.abs(wzb - zi) <= 0.50) else 0.0 for zi in zz])
    abv_cr = np.clip((zz - zc_w) / max(H - zc_w, 1.0), -1.0, 1.5)

    sz = t["sz"]
    sd2 = 2.0 * t["sr"]
    sh = np.interp(sz, wzb, wh)
    wc = 1.0 / (1.0 + 4.0 * sh)
    sr_c, sr_q20, sr_med = [], [], []
    for zi in zz:
        m = np.abs(sz - zi) < 0.8
        if m.any():
            sr_c.append(float(np.sum(sd2[m] * wc[m]) / max(np.sum(wc[m]), 1e-4)))
            sr_q20.append(float(np.percentile(sd2[m], 20)))
            sr_med.append(float(np.median(sd2[m])))
        else:
            v = float(np.interp(zi, sz, sd2))
            sr_c.append(v); sr_q20.append(v); sr_med.append(v)
    sr_c = np.array(sr_c); sr_q20 = np.array(sr_q20); sr_med = np.array(sr_med)

    r_in = R[:, :, 0].sum(1)
    r_out = R[:, :, 1:].sum((1, 2))
    r_act = (R[:, :, 0] > 0).sum(1).astype(np.float32)
    z0_r, bw_r = float(wzb[0]), float(wzb[1] - wzb[0])
    rl = np.clip(np.round((zz - 0.3 - z0_r) / bw_r).astype(int), 0, len(wzb) - 1)
    rh = np.clip(np.round((zz + 0.3 - z0_r) / bw_r).astype(int) + 1, 1, len(wzb))
    clut = np.array([[r_act[a:b].mean(), r_out[a:b].mean() / (r_in[a:b].mean() + 1.0)] for a, b in zip(rl, rh)])
    pipe = np.column_stack([
        cw_abv, h_loc, h_w50, abv_cr, np.full(len(zz), zc_w / H),
        sr_c - d0, sr_q20 - d0, sr_med - d0, sr_c - sr_med, clut,
    ])
    return np.hstack([Fb, anch, pipe]), d0


def iso_blend_fise(d0t, Ft, models, weights):
    zz_dummy = np.ones(len(d0t))
    out = np.zeros(len(d0t), dtype=np.float64)
    for m, w_ in zip(models, weights):
        pred = np.maximum(d0t + m.predict(Ft), 0.005)
        out += w_ * ES.iso_dec(pred, zz_dummy)
    return out


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "v4"
    trees = SD.load("train"); test = SD.load("test")
    c2_tr = S3.load_c2("train"); c2_te = S3.load_c2("test")
    refs2, r = ES.read_refs(ES.V2)
    w = ES.test_weights(trees, refs2, test)

    fise_tr = sorted([t for t in trees if SD.source_of(t) in ("FI", "SE")])
    fise_te = sorted([t for t in test if SD.source_of(t) in ("FI", "SE")])
    qp_tr = S3.extract_fise_qprof("train", fise_tr, c2_tr)
    qp_te = S3.extract_fise_qprof("test", fise_te, c2_te)
    c6_tr = load_c6_rings("train", fise_tr)
    c6_te = load_c6_rings("test", fise_te)
    oof_w = dict(np.load(ROOT / "preds" / "oof_v4_clean.npz"))
    test_w = dict(np.load(ROOT / "preds" / "test_heat_v4_clean.npz"))

    no_tr_tids = sorted([t for t in trees if SD.source_of(t) == "NO"])
    no_te_tids = sorted([t for t in test if SD.source_of(t) == "NO"])
    no_tr = S3.extract_no_rich("train", no_tr_tids, c2_tr)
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
        F, d0 = fise_feats_v4(tid, trees[tid], c2_tr[tid], qp_tr[tid], zr, p8[tid], oof_w[tid], c6_tr[tid])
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

    # 5-fold OOF check
    p_v4 = {}
    for k in range(5):
        mj = (fold_fs != k); mf = (fold_fs != k) & (src_fs == "FI"); ms = (fold_fs != k) & (src_fs == "SE")
        j1 = HistGradientBoostingRegressor(max_iter=260, learning_rate=0.025, max_leaf_nodes=14, min_samples_leaf=25, l2_regularization=6.0, random_state=0).fit(X_fs[mj], y_fs[mj])
        j2 = lgb.LGBMRegressor(n_estimators=260, learning_rate=0.025, num_leaves=14, min_child_samples=25, reg_lambda=6.0, subsample=0.8, colsample_bytree=0.7, random_state=1, verbose=-1, n_jobs=4).fit(X_fs[mj], y_fs[mj])
        j3 = ExtraTreesRegressor(n_estimators=250, min_samples_leaf=8, max_features=0.6, random_state=2, n_jobs=-1).fit(X_fs[mj], y_fs[mj])

        f1 = HistGradientBoostingRegressor(max_iter=240, learning_rate=0.025, max_leaf_nodes=12, min_samples_leaf=25, l2_regularization=6.0, random_state=0).fit(X_fs[mf], y_fs[mf])
        f2 = lgb.LGBMRegressor(n_estimators=240, learning_rate=0.025, num_leaves=12, min_child_samples=25, reg_lambda=6.0, subsample=0.8, colsample_bytree=0.7, random_state=1, verbose=-1, n_jobs=4).fit(X_fs[mf], y_fs[mf])
        f3 = ExtraTreesRegressor(n_estimators=250, min_samples_leaf=8, max_features=0.6, random_state=2, n_jobs=-1).fit(X_fs[mf], y_fs[mf])

        for tid in [t for t in fise_tr if SD.source_of(t) == "FI" and fold_t[t] == k]:
            zz = ES.grid(trees[tid], 0.5)
            Ft, d0t = fise_feats_v4(tid, trees[tid], c2_tr[tid], qp_tr[tid], zz, p8[tid], oof_w[tid], c6_tr[tid])
            dj = iso_blend_fise(d0t, Ft, (j1, j2, j3), (0.4, 0.4, 0.2))
            df = iso_blend_fise(d0t, Ft, (f1, f2, f3), (0.4, 0.4, 0.2))
            p_v4[tid] = (zz, 0.5 * dj + 0.5 * df)

        se1 = make_pipeline(StandardScaler(), Ridge(alpha=200.0)).fit(X_fs[ms, :15], y_fs[ms])
        se2 = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X_fs[ms, :15], y_fs[ms])
        se3 = HistGradientBoostingRegressor(max_iter=100, learning_rate=0.03, max_leaf_nodes=6, min_samples_leaf=25, l2_regularization=10.0, random_state=0).fit(X_fs[ms, :15], y_fs[ms])
        for tid in [t for t in fise_tr if SD.source_of(t) == "SE" and fold_t[t] == k]:
            zz = ES.grid(trees[tid], 0.5)
            Ft, d0t = fise_feats_v4(tid, trees[tid], c2_tr[tid], qp_tr[tid], zz, p8[tid], oof_w[tid], c6_tr[tid])
            d_s3 = iso_blend_fise(d0t, Ft[:, :15], (se1, se2, se3), (0.4, 0.4, 0.2))
            d_et = iso_blend_fise(d0t, Ft, (j3,), (1.0,))
            p_v4[tid] = (zz, 0.5 * d_s3 + 0.5 * d_et)

        mn = (fold_no != k)
        no_reg = make_pipeline(StandardScaler(), Ridge(alpha=2.0)).fit(X_no[mn], y_no[mn])
        for tid in [t for t in no_tr_tids if fold_t[t] == k]:
            zz = p8[tid][0]; d8 = p8[tid][1]; dh = np.interp(zz, *ph[tid])
            Ft = S3.no_feats(trees[tid], no_tr[tid], zz, d8, dh)
            D = np.maximum(0.6 * d8 + 0.4 * dh + no_reg.predict(Ft), 0.005)
            p_v4[tid] = (zz, ES.iso_dec(D, np.ones(len(zz))))

    print("v4 OOF:", ES.fmt(ES.summary(ES.errors(refs2, p_v4), w)), flush=True)

    # Fit full models and generate test predictions
    X8_raw, y8_raw, _, _, _ = SD.train_rows(trees, r)
    m8_f = SD.model().fit(X8_raw, y8_raw)
    Xh_raw, yh_raw = [], []
    for tid, gr in r.groupby("TreeID"):
        if tid in trees:
            Xh_raw.append(EV.honly_feats(trees[tid], tid, gr.Z.values)); yh_raw.append(gr.D.values)
    mh_f = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, random_state=0).fit(np.vstack(Xh_raw), np.concatenate(yh_raw))
    no_reg_f = make_pipeline(StandardScaler(), Ridge(alpha=2.0)).fit(X_no, y_no)

    j1_f = HistGradientBoostingRegressor(max_iter=260, learning_rate=0.025, max_leaf_nodes=14, min_samples_leaf=25, l2_regularization=6.0, random_state=0).fit(X_fs, y_fs)
    j2_f = lgb.LGBMRegressor(n_estimators=260, learning_rate=0.025, num_leaves=14, min_child_samples=25, reg_lambda=6.0, subsample=0.8, colsample_bytree=0.7, random_state=1, verbose=-1, n_jobs=4).fit(X_fs, y_fs)
    j3_f = ExtraTreesRegressor(n_estimators=250, min_samples_leaf=8, max_features=0.6, random_state=2, n_jobs=-1).fit(X_fs, y_fs)

    m_fi = (src_fs == "FI")
    f1_f = HistGradientBoostingRegressor(max_iter=240, learning_rate=0.025, max_leaf_nodes=12, min_samples_leaf=25, l2_regularization=6.0, random_state=0).fit(X_fs[m_fi], y_fs[m_fi])
    f2_f = lgb.LGBMRegressor(n_estimators=240, learning_rate=0.025, num_leaves=12, min_child_samples=25, reg_lambda=6.0, subsample=0.8, colsample_bytree=0.7, random_state=1, verbose=-1, n_jobs=4).fit(X_fs[m_fi], y_fs[m_fi])
    f3_f = ExtraTreesRegressor(n_estimators=250, min_samples_leaf=8, max_features=0.6, random_state=2, n_jobs=-1).fit(X_fs[m_fi], y_fs[m_fi])

    m_se = (src_fs == "SE")
    se1_f = make_pipeline(StandardScaler(), Ridge(alpha=200.0)).fit(X_fs[m_se, :15], y_fs[m_se])
    se2_f = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X_fs[m_se, :15], y_fs[m_se])
    se3_f = HistGradientBoostingRegressor(max_iter=100, learning_rate=0.03, max_leaf_nodes=6, min_samples_leaf=25, l2_regularization=10.0, random_state=0).fit(X_fs[m_se, :15], y_fs[m_se])

    rows = []
    for tid in sorted(test):
        t = test[tid]; zz = ES.grid(t, 0.5); s = SD.source_of(tid)
        F8, dfit = SD.feats(t, tid, zz)
        d8 = np.maximum(dfit + m8_f.predict(F8), 0.005)
        if s == "FI":
            Ft, d0t = fise_feats_v4(tid, t, c2_te[tid], qp_te[tid], zz, (zz, d8), test_w[tid], c6_te[tid])
            dj = iso_blend_fise(d0t, Ft, (j1_f, j2_f, j3_f), (0.4, 0.4, 0.2))
            df = iso_blend_fise(d0t, Ft, (f1_f, f2_f, f3_f), (0.4, 0.4, 0.2))
            D = 0.5 * dj + 0.5 * df
        elif s == "SE":
            Ft, d0t = fise_feats_v4(tid, t, c2_te[tid], qp_te[tid], zz, (zz, d8), test_w[tid], c6_te[tid])
            d_s3 = iso_blend_fise(d0t, Ft[:, :15], (se1_f, se2_f, se3_f), (0.4, 0.4, 0.2))
            d_et = iso_blend_fise(d0t, Ft, (j3_f,), (1.0,))
            D = 0.5 * d_s3 + 0.5 * d_et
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
