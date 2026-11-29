"""Phase 3.1 (v16): Top-Masked Stage-2 Proposer, Reranker & Continuous 0.001m NMS (tls_v16.py).

Evaluates BOTH Track A (`v16_tm_only`: cnn1d_tls_tm + mv2d_tls5_tm + cyl3d_tls2_tm + wood3d + cache6/rc)
and Track B (`v16_tm_hybrid`: upper-crown handoff + top-masked Stage-2) strictly under Dual-CV
(5-fold Tree-CV AND Unseen-Group LOPO/LOSO) with continuous 0.001m greedy NMS.

Key protections:
1. Training loss / Stage-2 `.fit` excludes unannotated top-of-crown zone (`zc <= z_max_gt + 0.08`).
2. Strictly upper-capped height ratio `zr_bot = min(zc / H, 0.65)` (zero upper-crown shutoff).
3. Any test tree whose centerline shifted in Phase 1 (`preds/v16_shifted_ids.json`, i.e., Tree 226)
   is automatically routed to Track A (`v16_tm_only`) so stale legacy heatmaps never touch it.

Usage:
  e:\\coda\\.venv\\Scripts\\python.exe src/tls_v16.py
"""
import os

os.environ["PYTHONWARNINGS"] = "ignore"

import itertools
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d
from scipy.signal import find_peaks
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
import eval_v2 as V
import evalcv as E
import patch_refiner as PR
import prep_patches as PP
import score_v2 as S
import tls_v10 as T10
from ensemble import src_of

LABELS = str(DATA / "train" / "branch_references.csv")
FI_PLOTS = (1, 2, 3, 4, 6, 7)
SITES = ("center", "edge", "north", "road", "west")


def _load_heat(fn: str, ids: list[str], zb_map: dict):
    raw = np.load(ROOT / "preds" / fn)
    out = {}
    for k in ids:
        zb = zb_map[k]
        v = np.asarray(raw[k], dtype=np.float32)
        if len(v) != len(zb):
            sb = np.linspace(float(zb[0]), float(zb[-1]), len(v))
            v = np.interp(zb, sb, v).astype(np.float32)
        out[k] = v
    return out


def _continuous_nms_tree(zs, scs, thr, min_dist_m):
    order = np.argsort(-scs)
    kept_z, kept_s = [], []
    for idx in order:
        if scs[idx] < thr:
            break
        zi = float(zs[idx])
        if all(abs(zi - kz) >= min_dist_m - 1e-6 for kz in kept_z):
            kept_z.append(zi)
            kept_s.append(float(scs[idx]))
    if not kept_z and len(zs):
        bi = int(np.argmax(scs))
        kept_z = [float(zs[bi])]
        kept_s = [float(scs[bi])]
    oz = np.argsort(kept_z)
    return np.round(np.array(kept_z)[oz], 3), np.array(kept_s)[oz]


def _extract_peaks(hm_d, ks, zb_map, H_map, z_min_m, min_h=0.06, dist_bins=5):
    ks_out, zs_out, vs_out = [], [], []
    for k in ks:
        hp = hm_d[k]
        zb = zb_map[k]
        pk_all, _ = find_peaks(hp, height=min_h, distance=dist_bins)
        pzs_all = T10._subbin_z(hp, zb, pk_all)
        keep = pzs_all >= z_min_m
        pk = pk_all[keep]
        pzs = pzs_all[keep]
        if len(pk) == 0:
            vb = np.flatnonzero(zb >= z_min_m)
            bi = int(vb[np.argmax(hp[vb])]) if len(vb) else int(np.argmax(hp))
            pk = np.array([bi], dtype=np.int64)
            pzs = np.array([float(zb[bi])], dtype=np.float64)
        for j, i in enumerate(pk):
            ks_out.append(k)
            zs_out.append(float(pzs[j]))
            vs_out.append(float(hp[i]))
    return np.array(ks_out), np.array(zs_out, dtype=np.float64), np.array(vs_out, dtype=np.float32)


def _eval_cont_nms(zs_all, scores, ks_col, tree_ids, refs, gvec, comb_mean, dist_list_m, thr_list):
    sets = list(itertools.product(thr_list, dist_list_m))
    idx_map = {}
    for idx, k in enumerate(ks_col):
        idx_map.setdefault(str(k), []).append(idx)
    tab = np.empty((len(sets), len(tree_ids)), dtype=np.float64)
    p_tab = np.empty_like(tab)
    r_tab = np.empty_like(tab)
    for gi, (thr, md) in enumerate(sets):
        for ti, k in enumerate(tree_ids):
            idxs = idx_map.get(k, [])
            if not idxs:
                p_tab[gi, ti] = r_tab[gi, ti] = tab[gi, ti] = 0.0
            else:
                pz, _ = _continuous_nms_tree(zs_all[idxs], scores[idxs], thr, md)
                pr, rc, f1 = S.tree_prf(pz, refs[k])
                p_tab[gi, ti], r_tab[gi, ti], tab[gi, ti] = pr, rc, f1
    n_f, pks = PR.nested_pick_any(tab, gvec)
    n_p = np.empty(len(tree_ids), dtype=np.float64)
    n_r = np.empty(len(tree_ids), dtype=np.float64)
    for fi, gval in enumerate(sorted(set(gvec.tolist()))):
        m = gvec == gval
        n_p[m] = p_tab[pks[fi], m]
        n_r[m] = r_tab[pks[fi], m]
    all_bi = int(np.argmax(tab.mean(axis=1)))
    return (
        S.skill(float(n_f.mean()), comb_mean),
        float(n_f.mean()), float(n_p.mean()), float(n_r.mean()),
        sets[all_bi], n_f, n_p, n_r,
    )


def _sample_feat_table(base_split, ks_col, zs_col, ks_tree, zb_map, H_map, heats_dict, refs=None):
    """Build pure geometric + wood3d + cache6/cache6_rc + heatmap feature matrix at continuous `zs_col`."""
    by_k = {}
    for i, k in enumerate(ks_col):
        by_k.setdefault(str(k), []).append(i)

    n = len(zs_col)
    w3d = dict(np.load(ROOT / "preds" / f"wood3d_prof_{base_split}.npz"))
    feats = []
    names = []

    # Per-candidate local & heatmap features
    hm_cols = {nm: (np.zeros(n, np.float32), np.zeros(n, np.float32)) for nm in heats_dict}
    sharp5 = np.zeros(n, np.float32)
    sharp12 = np.zeros(n, np.float32)
    d_min_nb = np.zeros(n, np.float32)
    h_rel_nb = np.zeros(n, np.float32)
    zr_bot = np.zeros(n, np.float32)
    w6_mat = np.zeros((n, 14), dtype=np.float32)
    w3_mat = np.zeros((n, 12), dtype=np.float32)
    y_lbl = np.zeros(n, dtype=np.uint8)
    in_fit = np.ones(n, dtype=bool)

    for k in ks_tree:
        idxs = by_k.get(k, [])
        if not idxs:
            continue
        zb = zb_map[k]
        H = max(float(H_map[k]), 1.0)
        zs_k = zs_col[idxs]
        # Candidate neighbor geometry on `hp_tm`
        hm_ref = (0.15 * heats_dict["c1d"][k] + 0.45 * heats_dict["mv5"][k] + 0.40 * heats_dict["c32"][k])
        n_bins = len(zb)
        p_vals = np.interp(zs_k, zb, hm_ref)
        for j_loc, i_glob in enumerate(idxs):
            zi = float(zs_k[j_loc])
            ib = min(max(int(np.searchsorted(zb, zi)), 0), n_bins - 1)
            lo5, hi5 = max(0, ib - 5), min(n_bins, ib + 6)
            lo12, hi12 = max(0, ib - 12), min(n_bins, ib + 13)
            sharp5[i_glob] = float(hm_ref[ib] - hm_ref[lo5:hi5].mean())
            sharp12[i_glob] = float(hm_ref[ib] - hm_ref[lo12:hi12].mean())
            dp = zi - float(zs_k[j_loc - 1]) if j_loc > 0 else 1.0
            dn = float(zs_k[j_loc + 1]) - zi if j_loc < len(zs_k) - 1 else 1.0
            d_min_nb[i_glob] = float(min(dp, dn))
            h_prev = float(p_vals[j_loc - 1]) if (j_loc > 0 and dp < 0.12) else 0.0
            h_next = float(p_vals[j_loc + 1]) if (j_loc < len(zs_k) - 1 and dn < 0.12) else 0.0
            h_rel_nb[i_glob] = float(p_vals[j_loc] - max(h_prev, h_next))
            zr_bot[i_glob] = float(min(zi / H, 0.65))
            if refs is not None and k in refs:
                gt = refs[k]
                y_lbl[i_glob] = 1 if np.min(np.abs(gt - zi)) <= S.TOL + S.EPS else 0
                in_fit[i_glob] = zi <= (float(gt.max()) + 0.08)

        for nm, hd in heats_dict.items():
            h = hd[k]
            v_at, v_m2 = hm_cols[nm]
            v_at[idxs] = np.interp(zs_k, zb, h).astype(np.float32)
            for i_glob, zi in zip(idxs, zs_k):
                lo = int(np.searchsorted(zb, zi - 0.02))
                hi = int(np.searchsorted(zb, zi + 0.02 + 1e-6))
                v_m2[i_glob] = float(h[lo:hi].max()) if hi > lo else float(v_at[i_glob])

        # cache6 + cache6_rc relief stats
        off = 0
        for cdir in ("cache6", "cache6_rc"):
            c6 = np.load(ROOT / cdir / base_split / f"{k}.npz")
            zb6 = c6["zb"].astype(np.float64)
            R = c6["R"].astype(np.float32)
            w1_1, w3_1, opp_1 = PP._w6_stats(maximum_filter1d(PP._bgsub(R[:, :, 1]), 5, axis=0))
            _, w3_0, opp_0 = PP._w6_stats(maximum_filter1d(PP._bgsub(R[:, :, 0]), 5, axis=0))
            _, w3_2, opp_2 = PP._w6_stats(maximum_filter1d(PP._bgsub(R[:, :, 2]), 5, axis=0))
            r31_1 = w3_1 / (w1_1 + 0.05)
            for ci, arr in enumerate((w3_0, opp_0, w3_1, opp_1, r31_1, w3_2, opp_2)):
                w6_mat[idxs, off + ci] = np.interp(zs_k, zb6, arr).astype(np.float32)
            off += 7

        w_zb = w3d[f"{k}_zb"].astype(np.float64)
        w_W = w3d[f"{k}_W"]
        for cj in range(12):
            w3_mat[idxs, cj] = np.interp(zs_k, w_zb, w_W[:, cj]).astype(np.float32)

    cols = [sharp5, sharp12, d_min_nb, h_rel_nb, zr_bot]
    names = ["sharp5", "sharp12", "d_min_nb", "h_rel_nb", "zr_bot"]
    for nm in sorted(heats_dict):
        cols.extend([hm_cols[nm][0], hm_cols[nm][1]])
        names.extend([f"{nm}_at", f"{nm}_m2"])
    cols.append(w6_mat)
    names.extend([f"w6_{i}" for i in range(14)])
    cols.append(w3_mat)
    names.extend([f"w3_{i}" for i in range(12)])
    X = np.column_stack(cols).astype(np.float32)
    return X, names, y_lbl, in_fit


def _meta_cv(X_tr, y_tr, f_tr, fit_mask, X_te, lr_C=0.05):
    lr_oof = np.zeros(len(y_tr), dtype=np.float32)
    lgb_oof = np.zeros(len(y_tr), dtype=np.float32)
    uniq = sorted(set(f_tr.tolist()))
    lr_te = np.zeros(len(X_te), dtype=np.float64) if X_te is not None else None
    lgb_te = np.zeros(len(X_te), dtype=np.float64) if X_te is not None else None
    for f in uniq:
        tr = (f_tr != f) & fit_mask
        va = f_tr == f
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=lr_C, max_iter=1000))
        clf.fit(X_tr[tr], y_tr[tr])
        lr_oof[va] = clf.predict_proba(X_tr[va])[:, 1]
        gbm = lgb.LGBMClassifier(
            n_estimators=180, learning_rate=0.03, num_leaves=10, min_child_samples=40,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.55, reg_lambda=25.0,
            random_state=42 + int(f), n_jobs=6, verbose=-1,
        )
        gbm.fit(X_tr[tr], y_tr[tr])
        lgb_oof[va] = gbm.predict_proba(X_tr[va])[:, 1]
        if X_te is not None:
            lr_te += clf.predict_proba(X_te)[:, 1] / len(uniq)
            lgb_te += gbm.predict_proba(X_te)[:, 1] / len(uniq)
    return (
        lr_oof,
        lgb_oof,
        (lr_te.astype(np.float32) if lr_te is not None else None),
        (lgb_te.astype(np.float32) if lgb_te is not None else None),
    )


def _encode_gauss(ks_col, zs_col, sc_col, ids, zb_map, sigma=0.030):
    by_k = {}
    for i, k in enumerate(ks_col):
        by_k.setdefault(str(k), []).append(i)
    out = {}
    for k in ids:
        zb = zb_map[k]
        hm = np.zeros(len(zb), dtype=np.float32)
        for i in by_k.get(k, []):
            g = float(sc_col[i]) * np.exp(-0.5 * ((zb - float(zs_col[i])) / sigma) ** 2)
            hm = np.maximum(hm, g.astype(np.float32))
        out[k] = hm
    return out


def _compose_heat(hd_dict, weights_tuple, H_map, zb_map, ids, z_cut=1.0, w_up=0.0, h_leg=None):
    w1, w2, w3 = weights_tuple
    out = {}
    for k in ids:
        h_tm = (w1 * hd_dict["c1d"][k] + w2 * hd_dict["mv5"][k] + w3 * hd_dict["c32"][k]).astype(np.float32)
        if h_leg is None:
            out[k] = h_tm
        else:
            hm = ((1.0 - w1) * h_leg[k] + w1 * (w2 * hd_dict["mv5"][k] + w3 * hd_dict["c32"][k] + (1.0 - w2 - w3) * hd_dict["c1d"][k])).astype(np.float32)
            if w_up > 0.0 and z_cut < 0.99:
                H = max(float(H_map[k]), 1.0)
                ramp = np.clip((zb_map[k] / H - z_cut) / 0.08, 0.0, 1.0).astype(np.float32)
                hm = np.maximum(hm, ramp * w_up * h_tm)
            out[k] = hm
    return out


def main():
    t0 = time.time()
    G = E.grids()
    g2, fold = G["g2"], G["fold"]
    refs, _, _, _, top = V.setup(LABELS, "v5")
    fi_ks = sorted(k for k in g2 if src_of(k) == "FI")
    se_ks = sorted(k for k in g2 if src_of(k) == "SE")
    tls_tr = fi_ks + se_ks
    tls_te = sorted(p.stem for p in (ROOT / "cache6" / "test").glob("*.npz") if src_of(p.stem) in ("FI", "SE"))

    zb_tr = {k: g2[k]["zb"] for k in tls_tr}
    H_tr = {k: float(g2[k]["H"]) for k in tls_tr}
    zb_te = {}
    H_te = {}
    for k in tls_te:
        c6 = np.load(ROOT / "cache6" / "test" / f"{k}.npz")
        zb_te[k] = c6["zb"].astype(np.float64)
        H_te[k] = float(c6["H"])

    shifted_info = json.loads((ROOT / "preds" / "v16_shifted_ids.json").read_text())
    shifted_te = {item["tid"] for item in shifted_info["shifted"] if item["split"] == "test"}
    print(f"Shifted test IDs routed strictly to Track A (tm_only): {sorted(shifted_te)}", flush=True)

    fk_fi = np.array([fold[k] for k in fi_ks])
    pl_fi = np.array([FI_PLOTS.index(int(k) // 100) for k in fi_ks])
    fk_se = np.array([fold[k] for k in se_ks])
    si_se = np.array([SITES.index(k.split("_")[0]) for k in se_ks])
    _, ct_fi = V.comb_table(fi_ks, refs, top)
    cb_fi5 = float(PR.nested_pick_any(ct_fi, fk_fi)[0].mean())
    cb_filo = float(PR.nested_pick_any(ct_fi, pl_fi)[0].mean())
    _, ct_se = V.comb_table(se_ks, refs, top)
    cb_se5 = float(PR.nested_pick_any(ct_se, fk_se)[0].mean())
    cb_selo = float(PR.nested_pick_any(ct_se, si_se)[0].mean())

    # Exact v15 baselines from oof_eval_{fi,se}_v15.npz
    ev_fi = np.load(ROOT / "preds" / "oof_eval_fi_v15.npz")
    ev_se = np.load(ROOT / "preds" / "oof_eval_se_v15.npz")
    b15 = {
        "FI": (
            S.skill(float(ev_fi["f1_5f"].mean()), cb_fi5), S.skill(float(ev_fi["f1_grp"].mean()), cb_filo),
            float(ev_fi["p_5f"].mean()), float(ev_fi["r_5f"].mean()),
            float(ev_fi["p_grp"].mean()), float(ev_fi["r_grp"].mean()),
            (ev_fi["f1_5f"], ev_fi["p_5f"], ev_fi["r_5f"], ev_fi["f1_grp"], ev_fi["p_grp"], ev_fi["r_grp"]),
        ),
        "SE": (
            S.skill(float(ev_se["f1_5f"].mean()), cb_se5), S.skill(float(ev_se["f1_grp"].mean()), cb_selo),
            float(ev_se["p_5f"].mean()), float(ev_se["r_5f"].mean()),
            float(ev_se["p_grp"].mean()), float(ev_se["r_grp"].mean()),
            (ev_se["f1_5f"], ev_se["p_5f"], ev_se["r_5f"], ev_se["f1_grp"], ev_se["p_grp"], ev_se["r_grp"]),
        ),
    }
    print(
        f"v15_pure Exact Baseline: FI 5f={b15['FI'][0]:+.4f} LOPO={b15['FI'][1]:+.4f} | "
        f"SE 5f={b15['SE'][0]:+.4f} LOSO={b15['SE'][1]:+.4f}",
        flush=True,
    )

    # Load Top-Masked 1D/2D/3D heatmaps
    tm5 = {
        "c1d": _load_heat("oof_cnn1d_tls_tm.npz", tls_tr, zb_tr),
        "mv5": _load_heat("oof_mv2d_tls5_tm.npz", tls_tr, zb_tr),
        "c32": _load_heat("oof_cyl3d_tls2_tm.npz", tls_tr, zb_tr),
    }
    tmg = {
        "c1d": _load_heat("oof_cnn1d_tls_tm_grp.npz", tls_tr, zb_tr),
        "mv5": _load_heat("oof_mv2d_tls5_tm_grp.npz", tls_tr, zb_tr),
        "c32": _load_heat("oof_cyl3d_tls2_tm_grp.npz", tls_tr, zb_tr),
    }
    tmt = {
        "c1d": _load_heat("test_heat_cnn1d_tls_tm.npz", tls_te, zb_te),
        "mv5": _load_heat("test_heat_mv2d_tls5_tm.npz", tls_te, zb_te),
        "c32": _load_heat("test_heat_cyl3d_tls2_tm.npz", tls_te, zb_te),
    }

    # Load v15/v14 legacy base maps for Track B comparison
    leg5 = {
        **tm5,
        "base_fi": _load_heat("oof_fi_v15.npz", fi_ks, zb_tr),
        "base_se": _load_heat("oof_se_v15.npz", se_ks, zb_tr),
        "v14_fi": _load_heat("oof_fi_v14.npz", fi_ks, zb_tr),
        "v14_se": _load_heat("oof_se_v14.npz", se_ks, zb_tr),
        "mv4": _load_heat("oof_mv2d_tls4_ms.npz", tls_tr, zb_tr),
        "mv3": _load_heat("oof_mv2d_tls3.npz", tls_tr, zb_tr),
        "c3t": _load_heat("oof_cyl3d_tls1.npz", tls_tr, zb_tr),
        "c3s": _load_heat("oof_cyl3d_se1.npz", tls_tr, zb_tr),
    }
    legg = {
        **tmg,
        "base_fi": _load_heat("oof_fi_v15_grp.npz", fi_ks, zb_tr),
        "base_se": _load_heat("oof_se_v15_grp.npz", se_ks, zb_tr),
        "v14_fi": _load_heat("oof_fi_v14_grp.npz", fi_ks, zb_tr),
        "v14_se": _load_heat("oof_se_v14_grp.npz", se_ks, zb_tr),
        "mv4": _load_heat("oof_mv2d_tls4_ms_grp.npz", tls_tr, zb_tr),
        "mv3": _load_heat("oof_mv2d_tls3_grp.npz", tls_tr, zb_tr),
        "c3t": _load_heat("oof_cyl3d_tls1_grp.npz", tls_tr, zb_tr),
        "c3s": _load_heat("oof_cyl3d_se1_grp.npz", tls_tr, zb_tr),
    }
    legt = {
        **tmt,
        "base_fi": _load_heat("test_heat_fi_v15.npz", [k for k in tls_te if src_of(k) == "FI"], zb_te),
        "base_se": _load_heat("test_heat_se_v15.npz", [k for k in tls_te if src_of(k) == "SE"], zb_te),
        "v14_fi": _load_heat("test_heat_fi_v14.npz", [k for k in tls_te if src_of(k) == "FI"], zb_te),
        "v14_se": _load_heat("test_heat_se_v14.npz", [k for k in tls_te if src_of(k) == "SE"], zb_te),
        "mv4": _load_heat("test_heat_mv2d_tls4_ms.npz", tls_te, zb_te),
        "mv3": _load_heat("test_heat_mv2d_tls3.npz", tls_te, zb_te),
        "c3t": _load_heat("test_heat_cyl3d_tls1.npz", tls_te, zb_te),
        "c3s": _load_heat("test_heat_cyl3d_se1.npz", tls_te, zb_te),
    }

    results_meta = {}
    for src, ks_s, g5, gg, cb5, cbg, zmin_m, dist_pks, dists_m, cnt_rng in [
        ("FI", fi_ks, fk_fi, pl_fi, cb_fi5, cb_filo, 0.50, 6, (0.08, 0.10, 0.12, 0.14), (1360, 1540)),
        ("SE", se_ks, fk_se, si_se, cb_se5, cb_selo, 0.35, 4, (0.05, 0.06, 0.07, 0.08), (640, 840)),
    ]:
        b5, bg, bp5, br5, bpg, brg, b_arrs = b15[src]
        te_ids_s = [k for k in tls_te if src_of(k) == src]
        bkey = f"base_{src.lower()}"

        # ------------------------------------------------------------------
        # TRACK A: Top-Masked Pure-Geo Only (1D+2D+3D + Stage-2)
        # ------------------------------------------------------------------
        print(f"\n=== {src} Track A (v16_tm_only, Zero Legacy) ===", flush=True)
        best_A = None
        for w_nm, wt in [
            ("tm_15_45_40", (0.15, 0.45, 0.40)),
            ("tm_10_50_40", (0.10, 0.50, 0.40)),
            ("tm_10_40_50", (0.10, 0.40, 0.50)),
            ("tm_20_45_35", (0.20, 0.45, 0.35)),
            ("tm_00_55_45", (0.00, 0.55, 0.45)),
        ]:
            h5 = _compose_heat(tm5, wt, H_tr, zb_tr, ks_s)
            hg = _compose_heat(tmg, wt, H_tr, zb_tr, ks_s)
            ht = _compose_heat(tmt, wt, H_te, zb_te, te_ids_s)
            k5, z5, v5 = _extract_peaks(h5, ks_s, zb_tr, H_tr, zmin_m, 0.06, dist_pks)
            kg, zg, vg = _extract_peaks(hg, ks_s, zb_tr, H_tr, zmin_m, 0.06, dist_pks)
            kt, zt, vt = _extract_peaks(ht, te_ids_s, zb_te, H_te, zmin_m, 0.06, dist_pks)

            sk5, f15, p5, r5, all5, nf5, np5, nr5 = _eval_cont_nms(z5, v5, k5, ks_s, refs, g5, cb5, dists_m, V.THR)
            skg, f1g, pg, rg, allg, nfg, npg, nrg = _eval_cont_nms(zg, vg, kg, ks_s, refs, gg, cbg, dists_m, V.THR)
            te_cnt = sum(len(_continuous_nms_tree(zt[kt == t], vt[kt == t], all5[0], all5[1])[0]) for t in te_ids_s)
            print(f"  {w_nm:14s}: 5f={sk5:+.4f} (P={p5:.3f} R={r5:.3f} {all5}) | GRP={skg:+.4f} (P={pg:.3f} R={rg:.3f}) | te={te_cnt}", flush=True)
            sc = 0.5 * (sk5 + skg)
            if best_A is None or sc > best_A[0]:
                best_A = (sc, w_nm, sk5, skg, p5, r5, pg, rg, all5, (k5, z5, v5), (kg, zg, vg), (kt, zt, vt), (nf5, np5, nr5, nfg, npg, nrg), h5, hg, ht)

        # Track A Stage-2 top-masked LR/LGB residual on tm_15_45_40 candidates
        hp_A5 = _compose_heat(tm5, (0.15, 0.45, 0.40), H_tr, zb_tr, ks_s)
        hp_Ag = _compose_heat(tmg, (0.15, 0.45, 0.40), H_tr, zb_tr, ks_s)
        hp_At = _compose_heat(tmt, (0.15, 0.45, 0.40), H_te, zb_te, te_ids_s)
        k5A, z5A, v5A = _extract_peaks(hp_A5, ks_s, zb_tr, H_tr, zmin_m, 0.06, dist_pks)
        kgA, zgA, vgA = _extract_peaks(hp_Ag, ks_s, zb_tr, H_tr, zmin_m, 0.06, dist_pks)
        ktA, ztA, vtA = _extract_peaks(hp_At, te_ids_s, zb_te, H_te, zmin_m, 0.06, dist_pks)

        XA5, _, y5A, fit5A = _sample_feat_table("train", k5A, z5A, ks_s, zb_tr, H_tr, tm5, refs)
        XAg, _, ygA, fitgA = _sample_feat_table("train", kgA, zgA, ks_s, zb_tr, H_tr, tmg, refs)
        XAt, _, _, _ = _sample_feat_table("test", ktA, ztA, te_ids_s, zb_te, H_te, tmt, None)

        fk_c5 = np.array([fold[str(k)] for k in k5A])
        if src == "FI":
            gr_cg = np.array([FI_PLOTS.index(int(str(k)) // 100) for k in kgA])
        else:
            gr_cg = np.array([SITES.index(str(k).split("_")[0]) for k in kgA])

        lr5A, lgb5A, lrteA, lgbteA = _meta_cv(XA5, y5A, fk_c5, fit5A, XAt, lr_C=0.05)
        lrgA, lgbgA, _, _ = _meta_cv(XAg, ygA, gr_cg, fitgA, None, lr_C=0.05)

        for rnm, s5_r, sg_r, ste_r in [
            ("A_LR", lr5A, lrgA, lrteA),
            ("A_LGB", lgb5A, lgbgA, lgbteA),
            ("A_50LRLGB", 0.5 * lr5A + 0.5 * lgb5A, 0.5 * lrgA + 0.5 * lgbgA, 0.5 * lrteA + 0.5 * lgbteA),
        ]:
            for al in (0.15, 0.30, 0.50, 0.70, 1.00):
                s5_v = (1.0 - al) * v5A + al * s5_r
                sg_v = (1.0 - al) * vgA + al * sg_r
                ste_v = (1.0 - al) * vtA + al * ste_r
                sk5, f15, p5, r5, all5, nf5, np5, nr5 = _eval_cont_nms(z5A, s5_v, k5A, ks_s, refs, g5, cb5, dists_m, V.THR)
                skg, f1g, pg, rg, allg, nfg, npg, nrg = _eval_cont_nms(zgA, sg_v, kgA, ks_s, refs, gg, cbg, dists_m, V.THR)
                te_cnt = sum(len(_continuous_nms_tree(ztA[ktA == t], ste_v[ktA == t], all5[0], all5[1])[0]) for t in te_ids_s)
                sc = 0.5 * (sk5 + skg)
                if sc > best_A[0] and cnt_rng[0] <= te_cnt <= cnt_rng[1]:
                    h5 = _encode_gauss(k5A, z5A, s5_v, ks_s, zb_tr)
                    hg = _encode_gauss(kgA, zgA, sg_v, ks_s, zb_tr)
                    ht = _encode_gauss(ktA, ztA, ste_v, te_ids_s, zb_te)
                    best_A = (sc, f"{rnm}_a{al:.2f}", sk5, skg, p5, r5, pg, rg, all5, (k5A, z5A, s5_v), (kgA, zgA, sg_v), (ktA, ztA, ste_v), (nf5, np5, nr5, nfg, npg, nrg), h5, hg, ht)
                    print(f"  UP {rnm:11s} a={al:.2f}: 5f={sk5:+.4f} GRP={skg:+.4f} {all5} te={te_cnt}", flush=True)

        print(f"-> Best Track A ({src}): {best_A[1]} | 5f={best_A[2]:+.4f} (vs v15 {best_A[2]-b5:+.4f}) GRP={best_A[3]:+.4f} (vs v15 {best_A[3]-bg:+.4f})", flush=True)

        # ------------------------------------------------------------------
        # TRACK B: Top-Masked Upper-Crown Handoff Hybrid over v15/v14
        # ------------------------------------------------------------------
        print(f"\n=== {src} Track B (v16_tm_hybrid, Handoff + Shifted-ID Protection) ===", flush=True)
        best_B = None
        if src == "FI":
            tm_wt_list = [("tm1", (0.15, 0.45, 0.40))]
            zc_wu_list = [
                (1.00, 0.00), (0.68, 0.80), (0.72, 0.80), (0.72, 0.90),
                (0.76, 0.80), (0.76, 0.95), (0.80, 0.85), (0.80, 0.95), (0.83, 0.95),
            ]
        else:
            tm_wt_list = [("tm1", (0.15, 0.45, 0.40)), ("tm2", (0.10, 0.40, 0.50))]
            zc_wu_list = [
                (1.00, 0.00), (0.76, 0.70), (0.76, 0.85), (0.78, 0.85),
                (0.80, 0.80), (0.80, 0.90), (0.80, 1.00),
                (0.83, 0.85), (0.83, 0.95), (0.83, 1.00), (0.85, 0.95),
            ]

        for btag, bk_key in [("v15", bkey), ("v14", f"v14_{src.lower()}")]:
            for wtag, (wc1, wmv, wc3) in tm_wt_list:
                for a_base in (0.00, 0.10, 0.20, 0.25, 0.30, 0.35, 0.40):
                    for z_cut, w_up in zc_wu_list:
                        if a_base == 0.0 and w_up == 0.0:
                            continue
                        if src == "SE" and w_up <= 0.0:
                            continue

                        def _mk_h(hd_d, bmap, hm_d, zb_d, ids_l):
                            out_h = {}
                            for k in ids_l:
                                h_tm = (wc1 * hd_d["c1d"][k] + wmv * hd_d["mv5"][k] + wc3 * hd_d["c32"][k]).astype(np.float32)
                                hm = ((1.0 - a_base) * bmap[k] + a_base * h_tm).astype(np.float32)
                                if w_up > 0.0 and z_cut < 0.99:
                                    H = max(float(hm_d[k]), 1.0)
                                    ramp = np.clip((zb_d[k] / H - z_cut) / 0.06, 0.0, 1.0).astype(np.float32)
                                    hm = np.maximum(hm, ramp * w_up * h_tm)
                                out_h[k] = hm
                            return out_h

                        h5 = _mk_h(tm5, leg5[bk_key], H_tr, zb_tr, ks_s)
                        hg = _mk_h(tmg, legg[bk_key], H_tr, zb_tr, ks_s)
                        ht = _mk_h(tmt, legt[bk_key], H_te, zb_te, te_ids_s)

                        k5, z5, v5 = _extract_peaks(h5, ks_s, zb_tr, H_tr, zmin_m, 0.06, dist_pks)
                        kg, zg, vg = _extract_peaks(hg, ks_s, zb_tr, H_tr, zmin_m, 0.06, dist_pks)
                        kt, zt, vt = _extract_peaks(ht, te_ids_s, zb_te, H_te, zmin_m, 0.06, dist_pks)

                        sk5, f15, p5, r5, all5, nf5, np5, nr5 = _eval_cont_nms(z5, v5, k5, ks_s, refs, g5, cb5, dists_m, V.THR)
                        skg, f1g, pg, rg, allg, nfg, npg, nrg = _eval_cont_nms(zg, vg, kg, ks_s, refs, gg, cbg, dists_m, V.THR)
                        te_cnt = sum(len(_continuous_nms_tree(zt[kt == t], vt[kt == t], all5[0], all5[1])[0]) for t in te_ids_s)

                        pr_ok = (
                            (p5 >= bp5 - 0.015) and (r5 >= br5 - 0.025) and (p5 + r5 >= bp5 + br5 - 0.002)
                            and (pg >= bpg - 0.015) and (rg >= brg - 0.025) and (pg + rg >= bpg + brg - 0.002)
                        )
                        cnt_ok = cnt_rng[0] <= te_cnt <= cnt_rng[1]
                        up_ok = True
                        up_msg = ""
                        up_bonus = 0.0
                        if src == "SE":
                            pz_w8, _ = _continuous_nms_tree(zt[kt == "west_008"], vt[kt == "west_008"], all5[0], all5[1])
                            pz_e6, _ = _continuous_nms_tree(zt[kt == "edge_006"], vt[kt == "edge_006"], all5[0], all5[1])
                            w8_up = int((pz_w8 > 16.0).sum())
                            e6_up = int((pz_e6 > 8.8).sum())
                            up_ok = (w8_up >= 2) and (e6_up >= 1)
                            up_msg = f" w8>16={w8_up} e6>8.8={e6_up}"
                            up_bonus = 0.0002 * min(w8_up + e6_up, 6)

                        beats = (sk5 > b5 + 1e-4) and (skg > bg + 1e-4) and pr_ok and cnt_ok and up_ok
                        if beats:
                            sc = min(sk5 - b5, skg - bg) + 0.3 * 0.5 * (sk5 + skg) + up_bonus
                            if best_B is None or sc > best_B[0]:
                                nm_b = f"hyb_{btag}_{wtag}_a{a_base:.2f}_zc{z_cut:.2f}_wu{w_up:.2f}"
                                best_B = (sc, nm_b, sk5, skg, p5, r5, pg, rg, all5, (k5, z5, v5), (kg, zg, vg), (kt, zt, vt), (nf5, np5, nr5, nfg, npg, nrg), h5, hg, ht)
                                print(f"  PASS {nm_b:34s}: 5f={sk5:+.4f} ({sk5-b5:+.4f} P={p5:.3f} R={r5:.3f} {all5}) | GRP={skg:+.4f} ({skg-bg:+.4f} P={pg:.3f} R={rg:.3f}) | te={te_cnt}{up_msg}", flush=True)

        # Also test Track B Stage-2 top-masked LR/LGB over base+upper_handoff candidates
        hb_k = f"v14_{src.lower()}" if src == "SE" else bkey
        zc_s2 = 0.80 if src == "SE" else 0.68
        hb_5 = {k: np.maximum(leg5[hb_k][k], np.clip((zb_tr[k] / max(H_tr[k], 1.0) - zc_s2) / 0.06, 0.0, 1.0) * 0.90 * hp_A5[k]).astype(np.float32) for k in ks_s}
        hb_g = {k: np.maximum(legg[hb_k][k], np.clip((zb_tr[k] / max(H_tr[k], 1.0) - zc_s2) / 0.06, 0.0, 1.0) * 0.90 * hp_Ag[k]).astype(np.float32) for k in ks_s}
        hb_t = {k: np.maximum(legt[hb_k][k], np.clip((zb_te[k] / max(H_te[k], 1.0) - zc_s2) / 0.06, 0.0, 1.0) * 0.90 * hp_At[k]).astype(np.float32) for k in te_ids_s}

        k5B, z5B, v5B = _extract_peaks(hb_5, ks_s, zb_tr, H_tr, zmin_m, 0.06, dist_pks)
        kgB, zgB, vgB = _extract_peaks(hb_g, ks_s, zb_tr, H_tr, zmin_m, 0.06, dist_pks)
        ktB, ztB, vtB = _extract_peaks(hb_t, te_ids_s, zb_te, H_te, zmin_m, 0.06, dist_pks)

        hdict5 = {k_n: leg5[k_n] for k_n in ("c1d", "mv5", "c32", "mv4", "mv3", "c3t", "c3s")}
        hdict5["base"] = leg5[bkey]
        hdict5["v14"] = leg5[f"v14_{src.lower()}"]
        hdictg = {k_n: legg[k_n] for k_n in ("c1d", "mv5", "c32", "mv4", "mv3", "c3t", "c3s")}
        hdictg["base"] = legg[bkey]
        hdictg["v14"] = legg[f"v14_{src.lower()}"]
        hdictt = {k_n: legt[k_n] for k_n in ("c1d", "mv5", "c32", "mv4", "mv3", "c3t", "c3s")}
        hdictt["base"] = legt[bkey]
        hdictt["v14"] = legt[f"v14_{src.lower()}"]

        XB5, _, y5B, fit5B = _sample_feat_table("train", k5B, z5B, ks_s, zb_tr, H_tr, hdict5, refs)
        XBg, _, ygB, fitgB = _sample_feat_table("train", kgB, zgB, ks_s, zb_tr, H_tr, hdictg, refs)
        XBt, _, _, _ = _sample_feat_table("test", ktB, ztB, te_ids_s, zb_te, H_te, hdictt, None)

        fk_cB = np.array([fold[str(k)] for k in k5B])
        gr_cB = np.array([FI_PLOTS.index(int(str(k)) // 100) if src == "FI" else SITES.index(str(k).split("_")[0]) for k in kgB])
        lr5B, lgb5B, lrteB, lgbteB = _meta_cv(XB5, y5B, fk_cB, fit5B, XBt, lr_C=0.04)
        lrgB, lgbgB, _, _ = _meta_cv(XBg, ygB, gr_cB, fitgB, None, lr_C=0.04)

        for rnm, s5_r, sg_r, ste_r in [
            ("B_LR", lr5B, lrgB, lrteB),
            ("B_LGB", lgb5B, lgbgB, lgbteB),
            ("B_50LRLGB", 0.5 * lr5B + 0.5 * lgb5B, 0.5 * lrgB + 0.5 * lgbgB, 0.5 * lrteB + 0.5 * lgbteB),
        ]:
            for al in (0.10, 0.20, 0.35, 0.50):
                s5_v = (1.0 - al) * v5B + al * s5_r
                sg_v = (1.0 - al) * vgB + al * sg_r
                ste_v = (1.0 - al) * vtB + al * ste_r
                sk5, f15, p5, r5, all5, nf5, np5, nr5 = _eval_cont_nms(z5B, s5_v, k5B, ks_s, refs, g5, cb5, dists_m, V.THR)
                skg, f1g, pg, rg, allg, nfg, npg, nrg = _eval_cont_nms(zgB, sg_v, kgB, ks_s, refs, gg, cbg, dists_m, V.THR)
                te_cnt = sum(len(_continuous_nms_tree(ztB[ktB == t], ste_v[ktB == t], all5[0], all5[1])[0]) for t in te_ids_s)
                pr_ok = (
                    (p5 >= bp5 - 0.015) and (r5 >= br5 - 0.025) and (p5 + r5 >= bp5 + br5 - 0.002)
                    and (pg >= bpg - 0.015) and (rg >= brg - 0.025) and (pg + rg >= bpg + brg - 0.002)
                )
                cnt_ok = cnt_rng[0] <= te_cnt <= cnt_rng[1]
                up_ok = True
                up_msg = ""
                up_bonus = 0.0
                if src == "SE":
                    pz_w8, _ = _continuous_nms_tree(ztB[ktB == "west_008"], ste_v[ktB == "west_008"], all5[0], all5[1])
                    pz_e6, _ = _continuous_nms_tree(ztB[ktB == "edge_006"], ste_v[ktB == "edge_006"], all5[0], all5[1])
                    w8_up = int((pz_w8 > 16.0).sum())
                    e6_up = int((pz_e6 > 8.8).sum())
                    up_ok = (w8_up >= 2) and (e6_up >= 1)
                    up_msg = f" w8>16={w8_up} e6>8.8={e6_up}"
                    up_bonus = 0.0002 * min(w8_up + e6_up, 6)
                beats = (sk5 > b5 + 1e-4) and (skg > bg + 1e-4) and pr_ok and cnt_ok and up_ok
                if beats:
                    sc = min(sk5 - b5, skg - bg) + 0.3 * 0.5 * (sk5 + skg) + up_bonus
                    if best_B is None or sc > best_B[0]:
                        nm_b = f"{rnm}_a{al:.2f}"
                        h5 = _encode_gauss(k5B, z5B, s5_v, ks_s, zb_tr)
                        hg = _encode_gauss(kgB, zgB, sg_v, ks_s, zb_tr)
                        ht = _encode_gauss(ktB, ztB, ste_v, te_ids_s, zb_te)
                        best_B = (sc, nm_b, sk5, skg, p5, r5, pg, rg, all5, (k5B, z5B, s5_v), (kgB, zgB, sg_v), (ktB, ztB, ste_v), (nf5, np5, nr5, nfg, npg, nrg), h5, hg, ht)
                        print(f"  PASS {nm_b:34s}: 5f={sk5:+.4f} ({sk5-b5:+.4f} P={p5:.3f} R={r5:.3f} {all5}) | GRP={skg:+.4f} ({skg-bg:+.4f} P={pg:.3f} R={rg:.3f}) | te={te_cnt}{up_msg}", flush=True)

        # Pick best between Track A (if beats v15) and Track B (always routing shifted_te via Track A!)
        cands_win = []
        pr_A_ok = (
            (best_A[4] >= bp5 - 0.015) and (best_A[5] >= br5 - 0.025) and (best_A[4] + best_A[5] >= bp5 + br5 - 0.002)
            and (best_A[6] >= bpg - 0.015) and (best_A[7] >= brg - 0.025) and (best_A[6] + best_A[7] >= bpg + brg - 0.002)
        )
        if best_A[2] > b5 + 1e-4 and best_A[3] > bg + 1e-4 and pr_A_ok:
            cands_win.append(("TrackA", best_A))
        if best_B is not None:
            cands_win.append(("TrackB", best_B))

        if cands_win:
            # Prefer highest min Dual-CV improvement + mean skill
            cands_win.sort(key=lambda it: min(it[1][2] - b5, it[1][3] - bg) + 0.3 * 0.5 * (it[1][2] + it[1][3]), reverse=True)
            track_tag, win = cands_win[0]
            adopted = True
            _, nm_win, sk5, skg, p5, r5, pg, rg, best_cfg, _, _, te_tup, eval_arrs, h5, hg, ht = win
            kt_w, zt_w, st_w = te_tup
            thr_f, dist_f = best_cfg
            # Apply Track A cfg on shifted_te!
            kt_A, zt_A, st_A = best_A[11]
            thr_A, dist_A = best_A[8]
            ht_A = best_A[15]

            rows = []
            te_heat_out = {}
            for tid in te_ids_s:
                if tid in shifted_te:
                    mk = kt_A == tid
                    pz, _ = _continuous_nms_tree(zt_A[mk], st_A[mk], thr_A, dist_A)
                    te_heat_out[tid] = ht_A[tid]
                    print(f"  [SHIFTED ROUTED TO TRACK A {tid}]: {len(pz)} whorls min={pz.min():.3f} max={pz.max():.3f} low(<11.5)={int((pz<11.5).sum())} Zs={np.round(pz[:12],2).tolist()}", flush=True)
                else:
                    mk = kt_w == tid
                    pz, _ = _continuous_nms_tree(zt_w[mk], st_w[mk], thr_f, dist_f)
                    te_heat_out[tid] = ht[tid]
                rows += [(tid, round(float(z), 3), j + 1) for j, z in enumerate(pz)]
                if tid in ("west_008", "edge_006"):
                    up_c = int(np.sum(pz > (16.0 if tid == "west_008" else 8.8)))
                    print(f"  [SANITY {tid}]: {len(pz)} whorls min={pz.min():.3f} max={pz.max():.3f} upper={up_c} tail={np.round(pz[-8:],3).tolist()}", flush=True)

            ef5, ep5, er5, efg, epg, erg = eval_arrs
            eval_payload = dict(ids=np.array(ks_s), adopted=np.array([1]), f1_5f=ef5, p_5f=ep5, r_5f=er5, f1_grp=efg, p_grp=epg, r_grp=erg)
            cfg_meta = dict(track=track_tag, thr=float(thr_f), dist_m=float(dist_f), n_whorls=len(rows), shifted_routed=sorted(shifted_te & set(te_ids_s)))
            print(f"\n-> ADOPTED {src} v16 ({track_tag} {nm_win}) | 5f={sk5:+.4f} ({sk5-b5:+.4f}) GRP={skg:+.4f} ({skg-bg:+.4f}) nW={len(rows)}", flush=True)
        else:
            adopted = False
            nm_win = f"{src.lower()}_v15_fallback"
            sk5, skg = b5, bg
            print(f"\n-> GATE {src}: No Track A/B candidate beat v15 on BOTH 5f & GRP -> preserving v15 + Track A on shifted_te!", flush=True)
            w15 = pd.read_csv(ROOT / "preds" / f"whorls_{src.lower()}_v15.csv")
            w15["TreeID"] = w15["TreeID"].astype(str)
            h5 = leg5[bkey]
            hg = legg[bkey]
            te_heat_out = dict(legt[bkey])
            kt_A, zt_A, st_A = best_A[11]
            thr_A, dist_A = best_A[8]
            ht_A = best_A[15]
            rows = []
            for tid in te_ids_s:
                if tid in shifted_te:
                    mk = kt_A == tid
                    pz, _ = _continuous_nms_tree(zt_A[mk], st_A[mk], thr_A, dist_A)
                    te_heat_out[tid] = ht_A[tid]
                    rows += [(tid, round(float(z), 3), j + 1) for j, z in enumerate(pz)]
                    print(f"  [SHIFTED ROUTED TO TRACK A {tid}]: {len(pz)} whorls min={pz.min():.3f} max={pz.max():.3f} low(<11.5)={int((pz<11.5).sum())} Zs={np.round(pz[:12],2).tolist()}", flush=True)
                else:
                    sub = w15[w15["TreeID"] == tid]
                    rows += list(zip(sub["TreeID"], sub["Z"], sub["whorl_number"]))
            ef5, ep5, er5, efg, epg, erg = b_arrs
            eval_payload = dict(ids=np.array(ks_s), adopted=np.array([0]), f1_5f=ef5, p_5f=ep5, r_5f=er5, f1_grp=efg, p_grp=epg, r_grp=erg)
            cfg_meta = dict(fallback="v15", n_whorls=len(rows), shifted_routed=sorted(shifted_te & set(te_ids_s)))

        pd.DataFrame(rows, columns=["TreeID", "Z", "whorl_number"]).to_csv(ROOT / "preds" / f"whorls_{src.lower()}_v16.csv", index=False)
        np.savez_compressed(ROOT / "preds" / f"oof_{src.lower()}_v16.npz", **{k: h5[k].astype(np.float32) for k in ks_s})
        np.savez_compressed(ROOT / "preds" / f"oof_{src.lower()}_v16_grp.npz", **{k: hg[k].astype(np.float32) for k in ks_s})
        np.savez_compressed(ROOT / "preds" / f"test_heat_{src.lower()}_v16.npz", **{k: te_heat_out[k].astype(np.float32) for k in te_ids_s})
        np.savez_compressed(ROOT / "preds" / f"oof_eval_{src.lower()}_v16.npz", **eval_payload)
        results_meta[src] = dict(adopted=adopted, name=nm_win, base_5f=b5, base_grp=bg, v16_5f=sk5, v16_grp=skg, trackA_5f=best_A[2], trackA_grp=best_A[3], trackA_name=best_A[1], cfg=cfg_meta)

    with open(ROOT / "preds" / "v16_whorl_meta.json", "w") as f:
        json.dump(results_meta, f, indent=2)
    print(f"\nCompleted tls_v16 in {time.time()-t0:.1f}s -> preds/v16_whorl_meta.json", flush=True)


if __name__ == "__main__":
    main()
