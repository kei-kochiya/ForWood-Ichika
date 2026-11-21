"""Phase 3.1: Multi-angle cone-focused NO tabular v3 + gentle meta-LGB blend + 1-DOF tau(z) check.

Evaluates strictly on BOTH 5-fold Tree-CV and 16-plot LOPO CV with inclusive 5-cm rules.
"""
import itertools
import sys
import time
from pathlib import Path

import laspy
import lightgbm as lgb
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter, uniform_filter1d
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
import eval_no as N
import eval_v2 as V
import evalcv as E
import no_meta as NM
import score_v2 as S
from ensemble import src_of

LABELS = str(DATA / "train" / "branch_references.csv")
SLOPES = (0.15, 0.28, 0.45)
NS = 36
Z0S = np.round(np.arange(0.8, 2.21, 0.2), 2)
SS = (0.10, 0.11, 0.12)
TAUS = np.round(np.arange(0.12, 0.35, 0.01), 2)
FILTERS = {
    "gauss3.5": lambda x: gaussian_filter1d(x, 3.5),
    "gauss4": lambda x: gaussian_filter1d(x, 4.0),
    "gauss4.5": lambda x: gaussian_filter1d(x, 4.5),
    "mean11": lambda x: uniform_filter1d(x, 11),
}


def _w6_stats(M):
    L = M.shape[0]
    w3 = np.zeros(L, np.float32)
    opp = np.zeros(L, np.float32)
    for sh in (0, 2, 4):
        Ms = np.roll(M, sh, axis=1) if sh else M
        w = Ms.reshape(L, 6, 6).max(axis=2)
        ws = np.sort(w, axis=1)
        w3 += ws[:, -3]
        opp += np.minimum(w[:, :3], w[:, 3:]).mean(axis=1)
    return w3 / 3.0, opp / 3.0


def build_tree_v3_feats(split: str, tid: str):
    cno = np.load(ROOT / "cache_no" / split / f"{tid}.npz")
    zb = cno["zb"].astype(np.float32)
    X_old = cno["X"].astype(np.float32)
    nb = len(zb)
    binw = round(float(zb[1] - zb[0]), 4)
    H = max(float(cno["H"]), 1.0)
    sz4, sx4, sy4, sr4 = cno["sz4"], cno["sx4"], cno["sy4"], cno["sr4"]

    las = laspy.read(str(DATA / split / "laz" / f"{tid}.laz"))
    x = np.asarray(las.x, np.float64)
    y = np.asarray(las.y, np.float64)
    z = np.asarray(las.z, np.float64)
    cls = np.asarray(las.classification, np.int32)

    cx = np.interp(z, sz4, sx4)
    cy = np.interp(z, sz4, sy4)
    rr = np.interp(z, sz4, sr4)
    dx, dy = x - cx, y - cy
    rad = np.hypot(dx, dy)
    rho = np.maximum(0.0, rad - rr)
    ang = ((np.arctan2(dy, dx) + np.pi) / (2.0 * np.pi) * NS).astype(np.int32) % NS

    feats = []
    # Multi-angle cone focusing for c4/c6/c5 + 11cm tooth-aligned window + 6-wedge azimuth symmetry
    for sl in SLOPES:
        for cval, r0, r1 in ((4, 0.08, 0.65), (6, 0.05, 1.15), (5, 0.10, 1.55)):
            m = (cls == cval) & (rad >= r0) & (rad < r1)
            zproj = z[m] - sl * rho[m]
            hb = np.clip(np.floor(zproj / binw).astype(np.int32), 0, nb - 1)
            C = np.zeros(nb, dtype=np.float32)
            np.add.at(C, hb, 1.0)
            loc = uniform_filter1d(C, size=41, mode="nearest") + 0.25
            rel = C / loc
            g4 = gaussian_filter1d(rel, sigma=2.5, mode="nearest")
            g20 = gaussian_filter1d(rel, sigma=18.0, mode="nearest")
            m11 = uniform_filter1d(rel, size=11, mode="nearest")
            feats.append(np.column_stack([g4, g4 - g20, m11, m11 - g20]))

            # Azimuth sector symmetry per (slope, class)
            G = np.zeros((nb, NS), dtype=np.float32)
            np.add.at(G, (hb, ang[m]), 1.0)
            dens = uniform_filter1d(G, size=31, axis=0, mode="nearest") + 0.5
            Gn = uniform_filter(G / dens, size=(3, 3), mode=("nearest", "wrap"))
            gs = -np.sort(-Gn, axis=1)
            w3, opp = _w6_stats(Gn)
            az_f = np.column_stack([gs[:, :3].mean(1), (Gn > 0.35).mean(1), w3, opp])
            feats.append(uniform_filter1d(az_f, size=5, axis=0, mode="nearest"))

    # Add top compact channels from cache_no (last 45 cols: crown quantiles, returns, meta)
    u = X_old[:, -45:]
    u_m11 = uniform_filter1d(u, size=11, axis=0, mode="nearest")
    u_g4 = gaussian_filter1d(u, sigma=4.0, axis=0, mode="nearest")
    feats.extend([u, u_m11, u_g4 - gaussian_filter1d(u, sigma=18.0, axis=0, mode="nearest")])
    return zb, np.hstack(feats).astype(np.float32)


def fit_v3_split(split_dict, tr_ids, tr_feats, refs, eval_ids=None, eval_feats=None):
    if eval_ids is not None:
        splits = [(tr_ids, eval_ids)]
        ev_f = eval_feats
    else:
        uniq = sorted(set(split_dict.values()))
        splits = [([k for k in tr_ids if split_dict[k] != u], [k for k in tr_ids if split_dict[k] == u]) for u in uniq]
        ev_f = tr_feats

    out_lgb = {k: np.zeros(len(ev_f[k][0]), np.float32) for k in (eval_ids or tr_ids)}
    out_hgb = {k: np.zeros(len(ev_f[k][0]), np.float32) for k in (eval_ids or tr_ids)}

    for tr_k, ev_k in splits:
        Xtr, ytr = [], []
        for k in tr_k:
            zb, X = tr_feats[k]; zr = refs[k]
            sl = slice(None, None, 2)
            zbs = zb[sl]
            dmin = np.min(np.abs(zbs[:, None] - zr[None, :]), axis=1)
            m = zbs <= (zr[-1] + S.TOL + S.EPS)
            Xtr.append(X[sl][m]); ytr.append((dmin[m] <= S.TOL + S.EPS).astype(int))
        Xtr = np.vstack(Xtr); ytr = np.concatenate(ytr)

        for k_s, clf_fn, dest in (
            ("lgb", lambda s: lgb.LGBMClassifier(
                n_estimators=260, learning_rate=0.025, num_leaves=15, min_child_samples=90,
                subsample=0.75, subsample_freq=1, colsample_bytree=0.30, reg_lambda=35.0, reg_alpha=3.0,
                random_state=400 + s, n_jobs=6, verbose=-1), out_lgb),
            ("hgb", lambda s: HistGradientBoostingClassifier(
                max_iter=220, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=90,
                l2_regularization=30.0, random_state=500 + s), out_hgb),
        ):
            acc = {k: np.zeros(len(ev_f[k][0]), np.float64) for k in ev_k}
            for s in range(2):
                clf = clf_fn(s).fit(Xtr, ytr)
                for k in ev_k:
                    zb, Xk = ev_f[k]
                    pr = np.zeros(len(zb), np.float64)
                    for off in (0, 1):
                        sl = slice(off, None, 2)
                        pr[sl] = clf.predict_proba(Xk[sl])[:, 1]
                    acc[k] += np.where(zb < 0.70, 0.0, pr) / 2.0
            for k in ev_k:
                dest[k] = acc[k].astype(np.float32)
    return out_lgb, out_hgb


def fit_meta_lgb_cpu(split_dict, tr_ids, tr_tabs, tr_zb, refs, eval_ids=None, eval_tabs=None, eval_zb=None):
    """Fit ONLY the 3-seed CPU LGBMClassifier meta strictly inside split_dict (zero GPU usage)."""
    ys, ms = {}, {}
    for k in tr_ids:
        zb = tr_zb[k]; zr = refs[k]
        dmin = np.min(np.abs(zb[:, None] - zr[None, :]), axis=1)
        ys[k] = (dmin <= S.TOL + S.EPS).astype(int)
        ms[k] = (zb >= 0.70) & (zb <= zr[-1] + S.TOL + S.EPS)

    out_keys = eval_ids if eval_ids is not None else tr_ids
    zb_eval = eval_zb if eval_ids is not None else tr_zb
    tabs_eval = eval_tabs if eval_ids is not None else tr_tabs
    out = {k: np.zeros(len(zb_eval[k]), np.float32) for k in out_keys}

    if eval_ids is not None:
        splits = [(tr_ids, eval_ids)]
    else:
        uniq = sorted(set(split_dict.values()))
        splits = [([k for k in tr_ids if split_dict[k] != u], [k for k in tr_ids if split_dict[k] == u]) for u in uniq]

    for tr_k, ev_k in splits:
        Xtr, ytr = [], []
        for k in tr_k:
            sl = slice(None, None, 2)
            m = ms[k][sl]
            Xtr.append(tr_tabs[k][sl][m]); ytr.append(ys[k][sl][m])
        Xtr = np.vstack(Xtr); ytr = np.concatenate(ytr)

        acc = {k: np.zeros(len(zb_eval[k]), np.float64) for k in ev_k}
        for s in range(3):
            clf = lgb.LGBMClassifier(
                n_estimators=150, learning_rate=0.03, max_depth=3, num_leaves=7,
                min_child_samples=200, subsample=0.75, subsample_freq=1, colsample_bytree=0.5,
                reg_lambda=50.0, reg_alpha=5.0, random_state=300 + s, n_jobs=4, verbose=-1,
            ).fit(Xtr, ytr)
            for k in ev_k:
                pr = clf.predict_proba(tabs_eval[k])[:, 1]
                acc[k] += np.where(zb_eval[k] < 0.70, 0.0, pr) / 3.0
        for k in ev_k:
            out[k] = acc[k].astype(np.float32)
    return out


def main():
    t0 = time.time()
    G = E.grids()
    g2, fold = G["g2"], G["fold"]
    refs, _, _, _, top = V.setup(LABELS, "v5")
    no_tr = sorted(k for k in g2 if src_of(k) == "NO")
    no_te = sorted(p.stem for p in (ROOT / "cache_no" / "test").glob("*.npz"))
    fk = np.array([fold[k] for k in no_tr])
    tr_plots = sorted({k.split("_")[0] for k in no_tr})
    pid = np.array([tr_plots.index(k.split("_")[0]) for k in no_tr])
    n_plots = len(tr_plots)
    ys_eval = np.concatenate([(np.min(np.abs(g2[k]["zb"][:, None] - refs[k][None, :]), axis=1) <= S.TOL + S.EPS).astype(int) for k in no_tr])

    cset0 = list(itertools.product(N.Z0S, N.SS))
    ct0 = np.array([[S.tree_prf(S.comb(z0, s, top[k]), refs[k])[2] for k in no_tr] for z0, s in cset0])
    cb5_mean = float(V.nested_pick(ct0, fk)[0].mean())
    cbl = np.zeros(len(no_tr))
    for p in range(n_plots):
        tr, te = (pid != p), (pid == p)
        cbl[te] = ct0[int(np.argmax(ct0[:, tr].mean(axis=1))), te]
    cbl_mean = float(cbl.mean())

    tr_f3 = {k: build_tree_v3_feats("train", k) for k in no_tr}
    te_f3 = {k: build_tree_v3_feats("test", k) for k in no_te}
    print(f"Built NO v3 multi-angle cone feats: C={tr_f3[no_tr[0]][1].shape[1]} ({time.time()-t0:.1f}s)", flush=True)

    sp_5f = {k: fold[k] for k in no_tr}
    sp_lp = {k: tr_plots.index(k.split("_")[0]) for k in no_tr}
    v3_5l, v3_5h = fit_v3_split(sp_5f, no_tr, tr_f3, refs)
    v3_ll, v3_lh = fit_v3_split(sp_lp, no_tr, tr_f3, refs)
    v3_5 = {k: (0.5 * v3_5l[k] + 0.5 * v3_5h[k]).astype(np.float32) for k in no_tr}
    v3_l = {k: (0.5 * v3_ll[k] + 0.5 * v3_lh[k]).astype(np.float32) for k in no_tr}

    # Build meta-LGB from no_meta cleanly for both splits
    tr_mods = {m: dict(np.load(ROOT / "preds" / f"oof_{m}.npz")) for m in NM.BASE_MODELS}
    te_mods = {m: dict(np.load(ROOT / "preds" / f"test_heat_{m}.npz")) for m in NM.BASE_MODELS}
    tr_zb, tr_tabs = {}, {}
    for k in no_tr:
        tr_zb[k], tr_tabs[k], _ = NM.build_tree_meta("train", k, tr_mods)
    te_zb, te_tabs = {}, {}
    for k in no_te:
        te_zb[k], te_tabs[k], _ = NM.build_tree_meta("test", k, te_mods)

    meta_5f = fit_meta_lgb_cpu(sp_5f, no_tr, tr_tabs, tr_zb, refs)
    meta_lp = fit_meta_lgb_cpu(sp_lp, no_tr, tr_tabs, tr_zb, refs)

    v9_oof = dict(np.load(ROOT / "preds" / "oof_v9_pure.npz"))
    v9_te = dict(np.load(ROOT / "preds" / "test_heat_v9_pure.npz"))

    # Evaluate solo v3 first
    _, _, r_v9 = NM.eval_hd({k: v9_oof[k] for k in no_tr}, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, ("gauss4",))
    a_v3_5, _, rv3_5 = NM.eval_hd(v3_5, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, ("gauss4", "mean11"))
    a_v3_l, _, rv3_l = NM.eval_hd(v3_l, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, ("gauss4", "mean11"))
    print(f"Baseline v9_pure [gauss4]  | 5f={r_v9['gauss4']['sk5']:+.4f} LOPO={r_v9['gauss4']['skl']:+.4f}", flush=True)
    print(f"Solo v3 multi-angle cone   | AUC 5f={a_v3_5:.4f} LOPO={a_v3_l:.4f} | g4 5f={rv3_5['gauss4']['sk5']:+.4f} LOPO={rv3_l['gauss4']['skl']:+.4f}", flush=True)

    # Gentle blend sweep over (w_v3, w_meta) x FILTERS
    rows = []
    filt_list = ("gauss3.5", "gauss4", "gauss4.5", "mean11")
    for w_v3 in (0.0, 0.15, 0.25, 0.35):
        for w_m in (0.0, 0.10, 0.15, 0.20, 0.25):
            if w_v3 == 0.0 and w_m == 0.0:
                continue
            w_b = 1.0 - w_v3 - w_m
            hd_5 = {k: (w_b * v9_oof[k] + w_v3 * v3_5[k] + w_m * meta_5f[k]).astype(np.float32) for k in no_tr}
            hd_l = {k: (w_b * v9_oof[k] + w_v3 * v3_l[k] + w_m * meta_lp[k]).astype(np.float32) for k in no_tr}
            a5, _, r5 = NM.eval_hd(hd_5, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, filt_list)
            al, _, rl = NM.eval_hd(hd_l, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, filt_list)
            for fnm in filt_list:
                s5 = r5[fnm]["sk5"]; sl = rl[fnm]["skl"]; df = abs(s5 - sl)
                rows.append((min(s5, sl) - (0.01 if df > 0.005 else 0.0), s5, sl, df, w_v3, w_m, fnm, a5, al, r5[fnm]["best"]))

    rows.sort(reverse=True)
    print("\n=== Top-10 Gentle Blends (v9_pure + NO v3 + meta-LGB) ===", flush=True)
    for _, s5, sl, df, wv, wm, fnm, a5, al, bc in rows[:10]:
        mark = "BEAT" if (s5 > 0.1476 and sl > 0.1483 and df <= 0.005) else "    "
        print(f"  {mark} wv3={wv:.2f} w_m={wm:.2f} [{fnm:8s}] | AUC {a5:.4f}/{al:.4f} | 5f {s5:+.4f} LOPO {sl:+.4f} diff={df:.4f} best={bc}", flush=True)

    # Also test 1-DOF linear height slope tau(z) on v9_pure:gauss4 and top candidate
    def check_tau_slope(hd_map, fnm, tag_nm):
        hf = {k: FILTERS[fnm](hd_map[k]) for k in no_tr}
        cset_s = list(itertools.product(Z0S, SS, TAUS, (-0.04, -0.02, 0.0, 0.02, 0.04)))
        def _pred_s(k, c):
            z0, s, tau0, slz = c
            t = S.comb(z0, s, top[k])
            if len(t) == 0:
                return t
            zb = g2[k]["zb"]; H = max(float(g2[k]["H"]), 1.0)
            i = np.clip(np.round((t - zb[0]) / (zb[1] - zb[0])).astype(int), 0, len(zb) - 1)
            th = tau0 + slz * (t / H - 0.5)
            return t[hf[k][i] >= th]
        ctab = np.array([[S.tree_prf(_pred_s(k, c), refs[k])[2] for k in no_tr] for c in cset_s])
        n5, _ = V.nested_pick(ctab, fk)
        nl = np.zeros(len(no_tr))
        for p in range(n_plots):
            tr, te = (pid != p), (pid == p)
            nl[te] = ctab[int(np.argmax(ctab[:, tr].mean(axis=1))), te]
        print(f"  1-DOF tau(z) [{tag_nm} | {fnm}]: 5f={S.skill(n5.mean(), cb5_mean):+.4f} LOPO={S.skill(nl.mean(), cbl_mean):+.4f}", flush=True)

    check_tau_slope({k: v9_oof[k] for k in no_tr}, "gauss4", "v9_pure")

    _, best_s5, best_sl, best_df, best_wv, best_wm, best_fnm, _, _, _ = rows[0]
    w_b = 1.0 - best_wv - best_wm
    best_hd5 = {k: (w_b * v9_oof[k] + best_wv * v3_5[k] + best_wm * meta_5f[k]).astype(np.float32) for k in no_tr}
    check_tau_slope(best_hd5, best_fnm, "top_cand")

    if best_s5 > r_v9["gauss4"]["sk5"] + 1e-4 and best_sl > r_v9["gauss4"]["skl"] + 1e-4 and best_df <= 0.005:
        te_v3_l, te_v3_h = fit_v3_split(None, no_tr, tr_f3, refs, no_te, te_f3)
        te_v3 = {k: (0.5 * te_v3_l[k] + 0.5 * te_v3_h[k]).astype(np.float32) for k in no_te}
        te_meta = fit_meta_lgb_cpu(None, no_tr, tr_tabs, tr_zb, refs, no_te, te_tabs, te_zb)
        te_out = {k: (w_b * v9_te[k] + best_wv * te_v3[k] + best_wm * te_meta[k]).astype(np.float32) for k in no_te}
        np.savez_compressed(ROOT / "preds" / "oof_no_v10_pure.npz", **best_hd5)
        np.savez_compressed(ROOT / "preds" / "test_heat_no_v10_pure.npz", **te_out)
        print(f"\n>>> SAVED preds/{{oof,test_heat}}_no_v10_pure.npz (wv3={best_wv:.2f}, wm={best_wm:.2f}, filt={best_fnm})", flush=True)
    else:
        print(f"\n>>> Keeping v9_pure:gauss4 for NO (top candidate 5f={best_s5:+.4f}, LOPO={best_sl:+.4f} did not beat both).", flush=True)


if __name__ == "__main__":
    main()
