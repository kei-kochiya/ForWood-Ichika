"""Dedicated NO tabular ensemble on cache_no (LAS classes 4/5/6, cone-focused shells, azimuthal branch-ray continuity).

Uses the exact same 5-fold tree split as evalcv/compare_board/eval_no, plus prints unseen-plot CV sanity check.
Saves OOF and test heatmaps to preds/{oof,test_heat}_no_{lgb5,lgb4,hgb5,et5,lr5,tab1}.npz.
usage: python src/no_tabular.py
"""
import itertools
import re
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
import eval_no as N
import eval_v2 as V
import final_v2 as F
import score_v2 as S
from ensemble import src_of


def extract_ray_feats(R):
    """Compute azimuthal branch-ray continuity & stem-attachment maps from R (nb, 36, 6)."""
    R = R.astype(np.float32)
    pairs = [
        (0, 1),  # c4 inner * c4 outer (woody collar ray)
        (2, 3),  # c6 inner * c6 outer (dead branch ray)
        (4, 5),  # c5 inner * c5 outer (live branch ray)
        (0, 2),  # c4 stem * c6 dead branch attachment
        (0, 4),  # c4 stem * c5 live branch attachment
    ]
    out = []
    for a, b in pairs:
        rb = np.maximum.reduce([R[:, :, b], np.roll(R[:, :, b], 1, 1), np.roll(R[:, :, b], -1, 1)])
        prod = np.sqrt(np.maximum(R[:, :, a], 0.0) * np.maximum(rb, 0.0))
        ps = -np.sort(-prod, axis=1)
        out.append(np.column_stack([
            ps[:, 0],
            ps[:, :3].mean(1),
            ps[:, :6].mean(1),
            prod.mean(1),
            (prod > 0.25).mean(1),
        ]))
    M = np.hstack(out).astype(np.float32)  # (nb, 25)
    M_s4 = gaussian_filter1d(M, 4.0, axis=0, mode="nearest")
    M_bg = gaussian_filter1d(M, 20.0, axis=0, mode="nearest")
    return np.hstack([M, M_s4, M_s4 - M_bg]).astype(np.float32)


def make_feats(split: str, tid: str):
    d = np.load(ROOT / "cache_no" / split / f"{tid}.npz")
    zb = d["zb"].astype(np.float32)
    X = d["X"].astype(np.float32)  # (nb, 145)
    Ray = extract_ray_feats(d["R"])  # (nb, 75)
    X_s4 = gaussian_filter1d(X, 4.0, axis=0, mode="nearest")
    X_s12 = gaussian_filter1d(X, 12.0, axis=0, mode="nearest")
    K = np.hstack([X[:, -67:], Ray[:, :25]])
    K_s4 = gaussian_filter1d(K, 4.0, axis=0, mode="nearest")
    lags = []
    for sh in (-45, -20, -10, 10, 20, 45):
        r = np.roll(K_s4, sh, axis=0)
        if sh > 0:
            r[:sh] = K_s4[0]
        else:
            r[sh:] = K_s4[-1]
        lags.append(r)
    echo45 = 0.5 * (lags[0] + lags[5])
    inhib20 = 0.5 * (lags[1] + lags[4])
    F_all = np.hstack([X, X_s4, X_s4 - X_s12, Ray, lags[2], lags[3], K_s4 - inhib20, echo45]).astype(np.float32)
    return zb, F_all


def main():
    t0 = time.time()
    sfx = sys.argv[1] if len(sys.argv) > 1 else "v2"
    labels = str(DATA / "train/branch_references.csv")
    refs, g2, fold, heat_v5, top = V.setup(labels, "v5")
    ks = sorted(k for k in heat_v5 if src_of(k) == "NO" and k in refs)
    fk = np.array([fold[k] for k in ks])
    te_ids = sorted(p.stem for p in (ROOT / "cache_no/test").glob("*.npz"))

    tr_f = {k: make_feats("train", k) for k in ks}
    te_f = {k: make_feats("test", k) for k in te_ids}
    print(f"Prepared NO tabular features ({sfx}): {len(ks)} train, {len(te_ids)} test, C={tr_f[ks[0]][1].shape[1]} ({time.time()-t0:.1f}s)", flush=True)

    specs = [
        (f"no_lgb5_{sfx}", 0.05, lambda s: lgb.LGBMClassifier(
            n_estimators=280, learning_rate=0.025, num_leaves=15, min_child_samples=80,
            subsample=0.75, subsample_freq=1, colsample_bytree=0.30, reg_lambda=30.0, reg_alpha=2.0,
            random_state=100 + s, n_jobs=6, verbose=-1)),
        (f"no_lgb4_{sfx}", 0.04, lambda s: lgb.LGBMClassifier(
            n_estimators=280, learning_rate=0.025, num_leaves=15, min_child_samples=80,
            subsample=0.75, subsample_freq=1, colsample_bytree=0.30, reg_lambda=30.0, reg_alpha=2.0,
            random_state=150 + s, n_jobs=6, verbose=-1)),
        (f"no_hgb5_{sfx}", 0.05, lambda s: HistGradientBoostingClassifier(
            max_iter=240, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=80,
            l2_regularization=25.0, random_state=200 + s)),
        (f"no_lr5_{sfx}", 0.05, lambda s: make_pipeline(StandardScaler(), LogisticRegression(C=0.02, max_iter=300))),
    ]

    oofs, tests = {}, {}
    for name, tol_y, fn in specs:
        ts = time.time()
        oof = {}
        for kf in range(5):
            tr = [k for k in ks if fold[k] != kf]
            te = [k for k in ks if fold[k] == kf]
            Xtr, ytr = [], []
            for k in tr:
                zb, X = tr_f[k]; zr = refs[k]; sl = slice(None, None, 2); zbs = zb[sl]
                dmin = np.min(np.abs(zbs[:, None] - zr[None, :]), axis=1)
                y = (dmin <= tol_y).astype(np.float32)
                m = zbs <= (zr[-1] + 0.05)
                Xtr.append(X[sl][m]); ytr.append(y[m])
            clf = fn(kf).fit(np.vstack(Xtr), np.concatenate(ytr))
            for k in te:
                oof[k] = clf.predict_proba(tr_f[k][1])[:, 1].astype(np.float32)
        Xall, yall = [], []
        for k in ks:
            zb, X = tr_f[k]; zr = refs[k]; sl = slice(None, None, 2); zbs = zb[sl]
            dmin = np.min(np.abs(zbs[:, None] - zr[None, :]), axis=1)
            y = (dmin <= tol_y).astype(np.float32)
            m = zbs <= (zr[-1] + 0.05)
            Xall.append(X[sl][m]); yall.append(y[m])
        clf_f = fn(99).fit(np.vstack(Xall), np.concatenate(yall))
        te_p = {k: clf_f.predict_proba(te_f[k][1])[:, 1].astype(np.float32) for k in te_ids}
        np.savez_compressed(ROOT / "preds" / f"oof_{name}.npz", **oof)
        np.savez_compressed(ROOT / "preds" / f"test_heat_{name}.npz", **te_p)
        oofs[name] = oof; tests[name] = te_p
        print(f"  done {name} ({time.time()-ts:.1f}s)", flush=True)

    ws = {f"no_lgb5_{sfx}": 0.35, f"no_lgb4_{sfx}": 0.15, f"no_hgb5_{sfx}": 0.30, f"no_lr5_{sfx}": 0.20}
    oof_tab = {k: sum(w * oofs[m][k] for m, w in ws.items()).astype(np.float32) for k in ks}
    te_tab = {k: sum(w * tests[m][k] for m, w in ws.items()).astype(np.float32) for k in te_ids}
    np.savez_compressed(ROOT / "preds" / f"oof_no_tab_{sfx}.npz", **oof_tab)
    np.savez_compressed(ROOT / "preds" / f"test_heat_no_tab_{sfx}.npz", **te_tab)

    # Strict nested 5-fold evaluation
    hm5 = {k: maximum_filter1d(heat_v5[k], 11) for k in ks}
    cset = list(itertools.product(N.Z0S, N.SS, N.TAUS))
    ctab5 = np.array([[S.tree_prf(N.fcomb(hm5[k], g2[k]["zb"], c[0], c[1], top[k], c[2]), refs[k])[2] for k in ks] for c in cset])
    plain = np.array([c[2] == 0 for c in cset])
    comb_f, _ = V.nested_pick(np.where(plain[:, None], ctab5, -1), fk)
    fc5, _ = V.nested_pick(ctab5, fk)
    sk5 = S.skill(fc5.mean(), comb_f.mean())

    def score_h(hd, label):
        hm = {k: maximum_filter1d(hd[k], 11) for k in ks}
        ctab = np.array([[S.tree_prf(N.fcomb(hm[k], g2[k]["zb"], c[0], c[1], top[k], c[2]), refs[k])[2] for k in ks] for c in cset])
        psets = list(itertools.product(V.THR, V.DIST))
        ptab = np.array([[S.tree_prf(F.predict(hd[k], g2[k]["zb"], top[k], g[0], g[1], 0), refs[k])[2] for k in ks] for g in psets])
        fc, _ = V.nested_pick(ctab, fk)
        pk, _ = V.nested_pick(ptab, fk)
        auto, _ = V.nested_pick(np.vstack([ctab, ptab]), fk)
        sk_a = S.skill(auto.mean(), comb_f.mean())
        rng = np.random.default_rng(0)
        b_d = [S.skill(auto[idx].mean(), comb_f[idx].mean()) - S.skill(fc5[idx].mean(), comb_f[idx].mean())
               for idx in [rng.integers(0, len(ks), len(ks)) for _ in range(2000)]]
        print(f"{label:28s} | pk={S.skill(pk.mean(),comb_f.mean()):+.4f} | fc={S.skill(fc.mean(),comb_f.mean()):+.4f} | auto={sk_a:+.4f} (d_v5={sk_a-sk5:+.4f} [{np.percentile(b_d,2.5):+.4f},{np.percentile(b_d,97.5):+.4f}])", flush=True)

    print(f"\n=== Strict Nested 5-Fold NO Eval | comb={comb_f.mean():.4f} | v5 Sk={sk5:+.4f} ===", flush=True)
    for m in list(oofs.keys()):
        score_h(oofs[m], m)
    score_h(oof_tab, "no_tab1")
    for wv in (0.20, 0.30, 0.40, 0.50):
        score_h({k: wv * heat_v5[k] + (1 - wv) * oof_tab[k] for k in ks}, f"{wv:.2f}*v5+{1-wv:.2f}*no_tab1")


if __name__ == "__main__":
    main()
