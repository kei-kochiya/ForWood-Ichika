"""Stem Profile Estimation v3 for FOR-wood:
1. FI: Pre-fit monotonic stem radius + 1-cm radial histogram channels (cache2) + height-resolved direct radial quantiles
   (q10, q25, q50, q75, density) around the stem axis, predicted with a 3-model ensemble (HistGBR + LightGBM + ExtraTrees) + isotonic smoothing.
2. SE: Region-decoupled monotonic pre-fit radius + blended regularized Ridge(100, 200) + shallow HistGBR + isotonic smoothing.
3. NO: Uses previously ignored LAZ point attributes (classification == 4 under-canopy trunk points & return_number >= 2 penetrating returns)
   across lower (1-6m), mid (1-10m, 6-14m), and height-local (+-1m) windows with nested-CV Ridge regression + isotonic smoothing.
"""
import sys, zlib
from pathlib import Path
import laspy, numpy as np, pandas as pd
import lightgbm as lgb
from scipy.ndimage import uniform_filter1d
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stem_diam as SD, eval_stem as ES, eval_stem_var as EV

ROOT = SD.ROOT
DATA = SD.DATA


def load_c2(split):
    return {f.stem: dict(np.load(f)) for f in sorted((ROOT / "cache2" / split).glob("*.npz"))}


def extract_fise_qprof(split, tids, c2_dict):
    cache_path = ROOT / "preds" / f"fise_qprof_{split}.npz"
    if cache_path.exists():
        d = np.load(cache_path)
        if all(f"{t}_z" in d and f"{t}_q" in d for t in tids):
            return {t: (d[f"{t}_z"], d[f"{t}_q"]) for t in tids}
    out = {}
    save_dict = {}
    for tid in tids:
        d2 = c2_dict[tid]; H = float(d2["H"])
        f = laspy.read(str(DATA / split / "laz" / f"{tid}.laz"))
        P = np.vstack([f.x, f.y, f.z]).T; z = P[:, 2]
        ax = np.interp(z, d2["sz"], d2["sx"]); ay = np.interp(z, d2["sz"], d2["sy"])
        rad = np.hypot(P[:, 0] - ax, P[:, 1] - ay)
        m = rad < 0.35
        zm, rm = z[m], rad[m]
        grid_z = np.arange(0.3, H + 0.6, 0.2)
        qs = np.zeros((len(grid_z), 5), dtype=np.float32)
        for i, zi in enumerate(grid_z):
            w = np.abs(zm - zi) < 0.25
            if w.sum() >= 15:
                qs[i, :4] = 2 * np.percentile(rm[w], [10, 25, 50, 75])
                qs[i, 4] = float((rm[w] < 0.25).sum()) / 100.0
            else:
                qs[i, :4] = 2 * float(np.interp(zi, d2["sz"], d2["sr"]))
        out[tid] = (grid_z.astype(np.float32), qs)
        save_dict[f"{tid}_z"] = out[tid][0]
        save_dict[f"{tid}_q"] = out[tid][1]
    (ROOT / "preds").mkdir(exist_ok=True)
    np.savez_compressed(cache_path, **save_dict)
    return out


def extract_no_rich(split, tids, c2_dict):
    cache_path = ROOT / "preds" / f"no_rich_{split}.npz"
    if cache_path.exists():
        d = np.load(cache_path)
        if all(f"{t}_g" in d and f"{t}_z" in d for t in tids):
            return {
                t: dict(glob=d[f"{t}_g"], z=d[f"{t}_z"], rad=d[f"{t}_r"], cls=d[f"{t}_c"], rn=d[f"{t}_n"])
                for t in tids
            }
    out = {}
    save_dict = {}
    for tid in tids:
        d2 = c2_dict[tid]; sz, sx, sy, sr = d2["sz"], d2["sx"], d2["sy"], d2["sr"]
        f = laspy.read(str(DATA / split / "laz" / f"{tid}.laz"))
        P = np.vstack([f.x, f.y, f.z]).T; z = P[:, 2]
        cls = np.asarray(f.classification, dtype=np.uint8)
        rn = np.asarray(f.return_number, dtype=np.uint8)
        ax = np.interp(z, sz, sx); ay = np.interp(z, sz, sy)
        rad = np.hypot(P[:, 0] - ax, P[:, 1] - ay)
        m_low = (z >= 1.0) & (z <= 6.0) & (rad < 0.30)
        q_low = 2 * np.percentile(rad[m_low], [5, 10, 20, 35]) if m_low.sum() >= 20 else np.full(4, 2 * float(np.interp(1.3, sz, sr)))
        f_in = [float((rad[m_low] < rr).mean()) for rr in (0.12, 0.16, 0.20)] if m_low.sum() >= 20 else [0.3, 0.5, 0.7]
        m_c4 = (z >= 1.0) & (z <= 10.0) & (rad < 0.30) & (cls == 4)
        q_c4 = 2 * np.percentile(rad[m_c4], [10, 25, 50]) if m_c4.sum() >= 15 else q_low[:3]
        m_r2 = (z >= 1.0) & (z <= 10.0) & (rad < 0.30) & (rn >= 2)
        q_r2 = 2 * np.percentile(rad[m_r2], [10, 25, 50]) if m_r2.sum() >= 15 else q_low[:3]
        m_mid = (z >= 6.0) & (z <= 14.0) & (rad < 0.26) & ((cls == 4) | (rn >= 2))
        q_mid = 2 * np.percentile(rad[m_mid], [15, 30, 50]) if m_mid.sum() >= 15 else q_c4 * 0.8
        glob = np.concatenate([q_low, f_in, q_c4, q_r2, q_mid]).astype(np.float32)
        keep = rad < 0.32
        out[tid] = dict(glob=glob, z=z[keep].astype(np.float32), rad=rad[keep].astype(np.float32), cls=cls[keep], rn=rn[keep])
        save_dict[f"{tid}_g"] = glob
        save_dict[f"{tid}_z"] = out[tid]["z"]
        save_dict[f"{tid}_r"] = out[tid]["rad"]
        save_dict[f"{tid}_c"] = out[tid]["cls"]
        save_dict[f"{tid}_n"] = out[tid]["rn"]
    (ROOT / "preds").mkdir(exist_ok=True)
    np.savez_compressed(cache_path, **save_dict)
    return out


def fi_se_feats(tid, t, d2, qp, z):
    F0, dfit = SD.feats(t, tid, z)
    sz, sr = t["sz"], t["sr"].copy()
    up = sz >= 1.0
    if up.any():
        sr[up] = ES.iso_dec(sr[up], np.ones(up.sum()))
    dfit_iso = 2 * np.interp(z, sz, sr)
    dbh_iso = 2 * float(np.interp(1.3, sz, sr))
    Xs = uniform_filter1d(d2["X"][:, :20], 61, axis=0, mode="nearest")
    idx = np.clip(np.searchsorted(d2["zb"], z), 0, len(d2["zb"]) - 1)
    gz, qs = qp
    qloc = np.column_stack([np.interp(z, gz, qs[:, j]) for j in range(5)])
    return np.column_stack([F0, dfit_iso, dfit - dfit_iso, np.full(len(z), dbh_iso), Xs[idx], qloc, qloc[:, :3] - dfit_iso[:, None]]), dfit_iso


def no_local_q(t, d_no, zz):
    z, rad, cls, rn = d_no["z"], d_no["rad"], d_no["cls"], d_no["rn"]
    out = np.zeros((len(zz), 4), dtype=np.float64)
    mask_stem = (rad < 0.28) & ((cls == 4) | (rn >= 2))
    zs, rs = z[mask_stem], rad[mask_stem]
    mask_all = rad < 0.28
    za, ra = z[mask_all], rad[mask_all]
    H = float(t["H"])
    for i, zi in enumerate(zz):
        ms = np.abs(zs - zi) < 1.0
        ma = np.abs(za - zi) < 1.0
        if ms.sum() >= 8:
            out[i, :2] = 2 * np.percentile(rs[ms], [15, 35])
        elif ma.sum() >= 8:
            out[i, :2] = 2 * np.percentile(ra[ma], [10, 25])
        else:
            out[i, :2] = d_no["glob"][:2] * np.clip(1.0 - zi / H, 0.05, 1.0) ** 0.8
        out[i, 2] = float(ms.sum()) / 100.0
        out[i, 3] = float((ra[ma] < 0.15).mean()) if ma.sum() >= 5 else 0.3
    return out


def no_feats(t, d_no, zz, d8, dh):
    H = float(t["H"])
    dbh_fit = 2 * float(np.interp(1.3, t["sz"], t["sr"]))
    qf = d_no["glob"]
    taper = np.clip(1.0 - zz / H, 0, None) ** 0.8
    taper2 = np.clip(1.0 - zz / H, 0, None) ** 0.5
    lq = no_local_q(t, d_no, zz)
    return np.column_stack([
        d8, dh, zz / H, np.full(len(zz), H), np.full(len(zz), dbh_fit) * taper,
        qf * taper[:, None], qf[:4] * taper2[:, None], np.full((len(zz), len(qf)), qf), lq
    ])


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "v3"
    trees = SD.load("train"); test = SD.load("test")
    c2_tr = load_c2("train"); c2_te = load_c2("test")
    refs2, r = ES.read_refs(ES.V2)
    w = ES.test_weights(trees, refs2, test)

    fise_tr_tids = sorted([t for t in trees if SD.source_of(t) in ("FI", "SE")])
    fise_te_tids = sorted([t for t in test if SD.source_of(t) in ("FI", "SE")])
    qp_tr = extract_fise_qprof("train", fise_tr_tids, c2_tr)
    qp_te = extract_fise_qprof("test", fise_te_tids, c2_te)

    no_tr_tids = sorted([t for t in trees if SD.source_of(t) == "NO"])
    no_te_tids = sorted([t for t in test if SD.source_of(t) == "NO"])
    no_tr = extract_no_rich("train", no_tr_tids, c2_tr)
    no_te = extract_no_rich("test", no_te_tids, c2_te)

    p8 = ES.oof_profiles(trees, ES.V2, 0.5)
    ph = EV.oof_honly(trees, ES.V2)
    tids = sorted(set(r.TreeID) & set(trees))
    fold_t = {t: zlib.crc32(t.encode()) % 5 for t in tids}

    # Build FI/SE training table
    rows_X, rows_y, rows_g, rows_s = [], [], [], []
    for tid in fise_tr_tids:
        if tid not in refs2: continue
        zr, dr = refs2[tid]
        F, d0 = fi_se_feats(tid, trees[tid], c2_tr[tid], qp_tr[tid], zr)
        rows_X.append(F); rows_y.append(dr - d0)
        rows_g += [tid] * len(zr); rows_s += [SD.source_of(tid)] * len(zr)
    X_fs = np.vstack(rows_X); y_fs = np.concatenate(rows_y)
    g_fs = np.array(rows_g); src_fs = np.array(rows_s)
    fold_fs = np.array([fold_t[t] for t in g_fs])

    # Build NO training table
    X_no, y_no, g_no = [], [], []
    for tid in no_tr_tids:
        zr, dr = refs2[tid]
        d8 = np.interp(zr, *p8[tid]); dh = np.interp(zr, *ph[tid])
        X_no.append(no_feats(trees[tid], no_tr[tid], zr, d8, dh))
        y_no.append(dr - (0.6 * d8 + 0.4 * dh))
        g_no += [tid] * len(zr)
    X_no = np.vstack(X_no); y_no = np.concatenate(y_no); g_no = np.array(g_no)
    fold_no = np.array([fold_t[t] for t in g_no])

    # Out-of-fold evaluation
    p_v3 = {}
    for k in range(5):
        # FI: HistGBR + LightGBM + ExtraTrees
        m_fi = (fold_fs != k) & (src_fs == "FI")
        fi1 = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.03, max_leaf_nodes=12, min_samples_leaf=25, l2_regularization=5.0, random_state=0).fit(X_fs[m_fi], y_fs[m_fi])
        fi2 = lgb.LGBMRegressor(n_estimators=220, learning_rate=0.03, num_leaves=11, min_child_samples=25, reg_lambda=5.0, subsample=0.8, colsample_bytree=0.8, random_state=1, verbose=-1).fit(X_fs[m_fi], y_fs[m_fi])
        fi3 = ExtraTreesRegressor(n_estimators=200, min_samples_leaf=10, max_features=0.6, random_state=2, n_jobs=-1).fit(X_fs[m_fi], y_fs[m_fi])
        for tid in [t for t in fise_tr_tids if SD.source_of(t) == "FI" and fold_t[t] == k]:
            zz = ES.grid(trees[tid], 0.5)
            Ft, d0t = fi_se_feats(tid, trees[tid], c2_tr[tid], qp_tr[tid], zz)
            d1 = ES.iso_dec(np.maximum(d0t + fi1.predict(Ft), 0.005), np.ones(len(zz)))
            d2 = ES.iso_dec(np.maximum(d0t + fi2.predict(Ft), 0.005), np.ones(len(zz)))
            d3 = ES.iso_dec(np.maximum(d0t + fi3.predict(Ft), 0.005), np.ones(len(zz)))
            p_v3[tid] = (zz, 0.4 * d1 + 0.4 * d2 + 0.2 * d3)

        # SE: Ridge(100) + Ridge(200) + shallow HistGBR
        m_se = (fold_fs != k) & (src_fs == "SE")
        se1 = make_pipeline(StandardScaler(), Ridge(alpha=200.0)).fit(X_fs[m_se, :15], y_fs[m_se])
        se2 = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X_fs[m_se, :15], y_fs[m_se])
        se3 = HistGradientBoostingRegressor(max_iter=100, learning_rate=0.03, max_leaf_nodes=6, min_samples_leaf=25, l2_regularization=10.0, random_state=0).fit(X_fs[m_se, :15], y_fs[m_se])
        for tid in [t for t in fise_tr_tids if SD.source_of(t) == "SE" and fold_t[t] == k]:
            zz = ES.grid(trees[tid], 0.5)
            Ft, d0t = fi_se_feats(tid, trees[tid], c2_tr[tid], qp_tr[tid], zz)
            d1 = ES.iso_dec(np.maximum(d0t + se1.predict(Ft[:, :15]), 0.005), np.ones(len(zz)))
            d2 = ES.iso_dec(np.maximum(d0t + se2.predict(Ft[:, :15]), 0.005), np.ones(len(zz)))
            d3 = ES.iso_dec(np.maximum(d0t + se3.predict(Ft[:, :15]), 0.005), np.ones(len(zz)))
            p_v3[tid] = (zz, 0.4 * d1 + 0.4 * d2 + 0.2 * d3)

        # NO: Ridge(2.0) (midpoint of nested CV picks [1.0, 3.0])
        m_no = (fold_no != k)
        no_reg = make_pipeline(StandardScaler(), Ridge(alpha=2.0)).fit(X_no[m_no], y_no[m_no])
        for tid in [t for t in no_tr_tids if fold_t[t] == k]:
            zz = p8[tid][0]; d8 = p8[tid][1]; dh = np.interp(zz, *ph[tid])
            Ft = no_feats(trees[tid], no_tr[tid], zz, d8, dh)
            D = np.maximum(0.6 * d8 + 0.4 * dh + no_reg.predict(Ft), 0.005)
            p_v3[tid] = (zz, ES.iso_dec(D, np.ones(len(zz))))

    e_v8b = ES.errors(refs2, p8)
    e_v3 = ES.errors(refs2, p_v3)
    print("v8b OOF:", ES.fmt(ES.summary(e_v8b, w)))
    print("v3  OOF:", ES.fmt(ES.summary(e_v3, w)))

    # Fit final models on all training trees
    m_fi = (src_fs == "FI")
    fi1_f = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.03, max_leaf_nodes=12, min_samples_leaf=25, l2_regularization=5.0, random_state=0).fit(X_fs[m_fi], y_fs[m_fi])
    fi2_f = lgb.LGBMRegressor(n_estimators=220, learning_rate=0.03, num_leaves=11, min_child_samples=25, reg_lambda=5.0, subsample=0.8, colsample_bytree=0.8, random_state=1, verbose=-1).fit(X_fs[m_fi], y_fs[m_fi])
    fi3_f = ExtraTreesRegressor(n_estimators=200, min_samples_leaf=10, max_features=0.6, random_state=2, n_jobs=-1).fit(X_fs[m_fi], y_fs[m_fi])

    m_se = (src_fs == "SE")
    se1_f = make_pipeline(StandardScaler(), Ridge(alpha=200.0)).fit(X_fs[m_se, :15], y_fs[m_se])
    se2_f = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X_fs[m_se, :15], y_fs[m_se])
    se3_f = HistGradientBoostingRegressor(max_iter=100, learning_rate=0.03, max_leaf_nodes=6, min_samples_leaf=25, l2_regularization=10.0, random_state=0).fit(X_fs[m_se, :15], y_fs[m_se])

    X8_raw, y8_raw, _, _, _ = SD.train_rows(trees, r)
    m8_f = SD.model().fit(X8_raw, y8_raw)
    Xh_raw, yh_raw = [], []
    for tid, gr in r.groupby("TreeID"):
        if tid in trees:
            Xh_raw.append(EV.honly_feats(trees[tid], tid, gr.Z.values)); yh_raw.append(gr.D.values)
    mh_f = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, random_state=0).fit(np.vstack(Xh_raw), np.concatenate(yh_raw))
    no_reg_f = make_pipeline(StandardScaler(), Ridge(alpha=2.0)).fit(X_no, y_no)

    rows = []
    for tid in sorted(test):
        t = test[tid]; zz = ES.grid(t, 0.5); s = SD.source_of(tid)
        if s == "FI":
            Ft, d0t = fi_se_feats(tid, t, c2_te[tid], qp_te[tid], zz)
            d1 = ES.iso_dec(np.maximum(d0t + fi1_f.predict(Ft), 0.005), np.ones(len(zz)))
            d2 = ES.iso_dec(np.maximum(d0t + fi2_f.predict(Ft), 0.005), np.ones(len(zz)))
            d3 = ES.iso_dec(np.maximum(d0t + fi3_f.predict(Ft), 0.005), np.ones(len(zz)))
            D = 0.4 * d1 + 0.4 * d2 + 0.2 * d3
        elif s == "SE":
            Ft, d0t = fi_se_feats(tid, t, c2_te[tid], qp_te[tid], zz)
            d1 = ES.iso_dec(np.maximum(d0t + se1_f.predict(Ft[:, :15]), 0.005), np.ones(len(zz)))
            d2 = ES.iso_dec(np.maximum(d0t + se2_f.predict(Ft[:, :15]), 0.005), np.ones(len(zz)))
            d3 = ES.iso_dec(np.maximum(d0t + se3_f.predict(Ft[:, :15]), 0.005), np.ones(len(zz)))
            D = 0.4 * d1 + 0.4 * d2 + 0.2 * d3
        else:
            F8, dfit = SD.feats(t, tid, zz)
            d8 = np.maximum(dfit + m8_f.predict(F8), 0.005)
            dh = np.maximum(mh_f.predict(EV.honly_feats(t, tid, zz)), 0.005)
            Ft = no_feats(t, no_te[tid], zz, d8, dh)
            D = np.maximum(0.6 * d8 + 0.4 * dh + no_reg_f.predict(Ft), 0.005)
            D = ES.iso_dec(D, np.ones(len(zz)))
        rows += [(tid, float(a), round(float(b), 5)) for a, b in zip(zz, D)]

    out_csv = ROOT / "preds" / f"stem_{tag}.csv"
    pd.DataFrame(rows, columns=["TreeID", "Z", "D"]).to_csv(out_csv, index=False)
    print(f"Wrote {out_csv} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
