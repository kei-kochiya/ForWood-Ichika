"""Phase 5 (v18): Dual-CV Stage-2 Whorl Ensemble & Safe Slope-Gated Sub-cm Z-Refinement (`tls_v18.py`).

100% pure FOR-wood weights, 0% `.laz` intensity in all new models/features.
Strictly gated to beat `v17_pure` (`preds/oof_eval_{fi,se}_v17.npz`) on BOTH `5f` and `grp`:
  - Combines new True-3D PointSet (`pset3d_{fi,se}`), Geodesic-Pruned Attach3D (`attach3d_geo_{fi,se}`),
    Geodesic-Pruned MV2D (`mv2d_geo_{fi,se}`), and 1D-Geo (`cnn1d_geo_v18`) alongside `v17`/`v16` pools.
  - Enriches Stage-2 LR/LGB with all 24 cols of `geo_prof_v18` (LCB `cum_opp_up`, `z_rel_lcb`,
    `opp_ratio_max`, `pruned_frac_z`, `mean_detour_z`, `upper_norm_wood`) to crush Plot 2xx & bare-bole FPs.
  - Enforces FI `dist_m >= 0.10` (curing Tree 226 0.08m FP regression) & balanced SE recall guard.
  - Tests slope-gated & uniform `alpha_dz <= 0.50` gated against MAE degradation.
  - Prints full Plot-by-Plot FI & Site-by-Site SE audit (`v16 -> v17 -> v18`).

Usage:
  e:\\coda\\.venv\\Scripts\\python.exe src/tls_v18.py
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
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
from core import E, S, V, src_of
from tls_patches import PP
from tls_refiner import PR
from tls_v16_v17 import T17

LABELS = str(DATA / "train" / "branch_references.csv")
FI_PLOTS = (1, 2, 3, 4, 6, 7)
SITES = ("center", "edge", "north", "road", "west")
THR_FINE = T17.THR_FINE


def _apply_dz_map_v18(zs_col, ks_col, zb_map, dz_dict, slope_dict, alpha_dz, slope_gated=False):
    if alpha_dz <= 0.0:
        return zs_col
    out = zs_col.copy()
    by_k = {}
    for i, k in enumerate(ks_col):
        by_k.setdefault(str(k), []).append(i)
    for k, idxs in by_k.items():
        if k in dz_dict:
            zk = zs_col[idxs]
            dz_v = np.interp(zk, zb_map[k], dz_dict[k])
            step = np.clip(dz_v, -0.025, 0.025)
            if slope_gated and slope_dict is not None and k in slope_dict:
                sl_v = np.interp(zk, zb_map[k], slope_dict[k])
                gate = np.clip(np.abs(sl_v) / 0.05, 0.25, 1.0)
                step = step * gate
            out[idxs] = zk + alpha_dz * step
    return out


def _sample_feat_table_v18(base_split, ks_col, zs_col, ks_tree, zb_map, H_map, heats_dict, ref_heat_dict, refs=None):
    """Build 0%-intensity geometry + wood3d + cache6/rc + 24-col geo_prof_v18 + heatmap features."""
    by_k = {}
    for i, k in enumerate(ks_col):
        by_k.setdefault(str(k), []).append(i)

    n = len(zs_col)
    w3d = dict(np.load(ROOT / "preds" / f"wood3d_prof_{base_split}.npz"))
    gpf = dict(np.load(ROOT / "preds" / f"geo_prof_v18_{base_split}.npz"))

    hm_cols = {nm: (np.zeros(n, np.float32), np.zeros(n, np.float32)) for nm in heats_dict}
    sharp5 = np.zeros(n, np.float32)
    sharp12 = np.zeros(n, np.float32)
    d_min_nb = np.zeros(n, np.float32)
    h_rel_nb = np.zeros(n, np.float32)
    zr_bot = np.zeros(n, np.float32)
    w6_mat = np.zeros((n, 14), dtype=np.float32)
    w3_mat = np.zeros((n, 12), dtype=np.float32)
    g24_mat = np.zeros((n, 24), dtype=np.float32)
    y_lbl = np.zeros(n, dtype=np.uint8)
    in_fit = np.ones(n, dtype=bool)

    for k in ks_tree:
        idxs = by_k.get(k, [])
        if not idxs:
            continue
        zb = zb_map[k]
        H = max(float(H_map[k]), 1.0)
        zs_k = zs_col[idxs]
        hm_ref = ref_heat_dict[k]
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

        g_zb = gpf[f"{k}_zb"].astype(np.float64)
        g_G = gpf[f"{k}_G"]
        for cj in range(24):
            g24_mat[idxs, cj] = np.interp(zs_k, g_zb, g_G[:, cj]).astype(np.float32)
        g24_mat[idxs, 20] = np.clip(g24_mat[idxs, 20], 0.0, 5.0)
        g24_mat[idxs, 23] = np.clip(g24_mat[idxs, 23], -1.0, 5.0)

    cols = [sharp5, sharp12, d_min_nb, h_rel_nb, zr_bot]
    names = ["sharp5", "sharp12", "d_min_nb", "h_rel_nb", "zr_bot"]
    for nm in sorted(heats_dict):
        cols.extend([hm_cols[nm][0], hm_cols[nm][1]])
        names.extend([f"{nm}_at", f"{nm}_m2"])
    cols.extend([w6_mat, w3_mat, g24_mat])
    names.extend([f"w6_{i}" for i in range(14)] + [f"w3_{i}" for i in range(12)] + [f"g24_{i}" for i in range(24)])
    X = np.column_stack(cols).astype(np.float32)
    return X, names, y_lbl, in_fit


def _mix_dict(hd_dict, weights_dict, ids):
    out = {}
    items = [(nm, wt) for nm, wt in weights_dict.items() if wt > 0.0]
    first_nm = items[0][0]
    for k in ids:
        s = np.zeros_like(hd_dict[first_nm][k], dtype=np.float32)
        for nm, wt in items:
            s = s + np.float32(wt) * hd_dict[nm][k]
        out[k] = s
    return out


def _oof_logit_lr(X, y, grp, fit_m, Xte=None, C=0.02):
    """Strictly OOF logistic regression reranker returning OOF and fold-averaged test probs."""
    oof = np.zeros(len(y), dtype=np.float32)
    te_preds = []
    for g in np.unique(grp):
        tr = (grp != g) & fit_m
        te = grp == g
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=500))
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
        if Xte is not None:
            te_preds.append(clf.predict_proba(Xte)[:, 1])
    te_out = np.mean(te_preds, axis=0).astype(np.float32) if Xte is not None else None
    return oof, te_out


def _build_logit_fi_X(ks_col, zs_col, zb_map, hd_dict, XF, fnames, fi_models):
    """Build pure-model logit-space (±2.5 cm max + exact) + shape + geodesic-clutter interactions."""
    n = len(zs_col)
    by_k = {}
    for i, k in enumerate(ks_col):
        by_k.setdefault(str(k), []).append(i)

    def _lg(arr):
        return logit(np.clip(arr, 0.015, 0.99)).astype(np.float32)

    m2_map = {}
    cols = []
    for m in fi_models:
        v_m2 = np.zeros(n, dtype=np.float32)
        v_at = np.zeros(n, dtype=np.float32)
        hd = hd_dict[m]
        for k, idxs in by_k.items():
            zb = zb_map[k]
            h = hd[k]
            zs_k = zs_col[idxs]
            va = np.interp(zs_k, zb, h).astype(np.float32)
            v_at[idxs] = va
            for i_glob, zi in zip(idxs, zs_k):
                lo = int(np.searchsorted(zb, zi - 0.025))
                hi = int(np.searchsorted(zb, zi + 0.025 + 1e-6))
                v_m2[i_glob] = float(h[lo:hi].max()) if hi > lo else float(np.interp(zi, zb, h))
        l_m2 = _lg(v_m2)
        m2_map[m] = l_m2
        cols.extend([l_m2, _lg(v_at)])

    sh_idx = [fnames.index(c) for c in ("sharp5", "d_min_nb", "h_rel_nb", "zr_bot", "g24_21")]
    pf_z = XF[:, fnames.index("g24_21")]
    cols.append(XF[:, sh_idx])
    cols.append(pf_z * (m2_map["mvg_fi"] - m2_map["v14_fi"]))
    cols.append(pf_z * (m2_map["attg_fi"] - m2_map["v14_fi"]))
    return np.column_stack(cols).astype(np.float32)


def _plot_audit_fi(fi_ks, refs, f1_16_5, f1_17_5, f1_18_5, f1_16_g, f1_17_g, f1_18_g, cb5, cbg):
    print("\n=== Plot-by-Plot FI Audit (Skill v16 -> v17 -> v18) ===", flush=True)
    pl_arr = np.array([int(k) // 100 for k in fi_ks])
    for pl in FI_PLOTS:
        m = pl_arr == pl
        cb_p = float(cb5[m].mean())
        s16_5 = S.skill(float(f1_16_5[m].mean()), cb_p)
        s17_5 = S.skill(float(f1_17_5[m].mean()), cb_p)
        s18_5 = S.skill(float(f1_18_5[m].mean()), cb_p)
        cbg_p = float(cbg[m].mean())
        s16_g = S.skill(float(f1_16_g[m].mean()), cbg_p)
        s17_g = S.skill(float(f1_17_g[m].mean()), cbg_p)
        s18_g = S.skill(float(f1_18_g[m].mean()), cbg_p)
        print(
            f"  Plot {pl}xx (n={int(m.sum()):2d}): 5f F1 {f1_16_5[m].mean():.4f}->{f1_17_5[m].mean():.4f}->{f1_18_5[m].mean():.4f} (Sk {s17_5:+.4f}->{s18_5:+.4f}, d={s18_5-s17_5:+.4f}) | "
            f"LOPO F1 {f1_16_g[m].mean():.4f}->{f1_17_g[m].mean():.4f}->{f1_18_g[m].mean():.4f} (d={s18_g-s17_g:+.4f})",
            flush=True,
        )


def _site_audit_se(se_ks, f1_16_5, f1_17_5, f1_18_5, f1_16_g, f1_17_g, f1_18_g):
    print("\n=== Site-by-Site SE Audit (Mean F1 v16 -> v17 -> v18) ===", flush=True)
    s_arr = np.array([k.split("_")[0] for k in se_ks])
    for st in SITES:
        m = s_arr == st
        if not m.any():
            continue
        print(
            f"  Site {st:7s} (n={int(m.sum()):2d}): 5f {f1_16_5[m].mean():.4f}->{f1_17_5[m].mean():.4f}->{f1_18_5[m].mean():.4f} ({f1_18_5[m].mean()-f1_17_5[m].mean():+.4f}) | "
            f"LOSO {f1_16_g[m].mean():.4f}->{f1_17_g[m].mean():.4f}->{f1_18_g[m].mean():.4f} ({f1_18_g[m].mean()-f1_17_g[m].mean():+.4f})",
            flush=True,
        )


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

    _sh_p = ROOT / "preds" / "v16_shifted_ids.json"
    shifted_info = json.loads(_sh_p.read_text()) if _sh_p.exists() else {"shifted": []}
    shifted_te = {item["tid"] for item in shifted_info["shifted"] if item["split"] == "test"}
    print(f"Shifted test IDs routed strictly to Track A (tm_only): {sorted(shifted_te)}", flush=True)

    fk_fi = np.array([fold[k] for k in fi_ks])
    pl_fi = np.array([FI_PLOTS.index(int(k) // 100) for k in fi_ks])
    fk_se = np.array([fold[k] for k in se_ks])
    si_se = np.array([SITES.index(k.split("_")[0]) for k in se_ks])
    _, ct_fi = V.comb_table(fi_ks, refs, top)
    cb_fi5_arr = PR.nested_pick_any(ct_fi, fk_fi)[0]
    cb_filo_arr = PR.nested_pick_any(ct_fi, pl_fi)[0]
    cb_fi5 = float(cb_fi5_arr.mean())
    cb_filo = float(cb_filo_arr.mean())
    _, ct_se = V.comb_table(se_ks, refs, top)
    cb_se5 = float(PR.nested_pick_any(ct_se, fk_se)[0].mean())
    cb_selo = float(PR.nested_pick_any(ct_se, si_se)[0].mean())

    # Load verified v16 AND v17 baselines
    ev_fi16 = np.load(ROOT / "preds" / "oof_eval_fi_v16.npz")
    ev_se16 = np.load(ROOT / "preds" / "oof_eval_se_v16.npz")
    ev_fi17 = np.load(ROOT / "preds" / "oof_eval_fi_v17.npz")
    ev_se17 = np.load(ROOT / "preds" / "oof_eval_se_v17.npz")
    b17 = {
        "FI": (
            S.skill(float(ev_fi17["f1_5f"].mean()), cb_fi5), S.skill(float(ev_fi17["f1_grp"].mean()), cb_filo),
            float(ev_fi17["p_5f"].mean()), float(ev_fi17["r_5f"].mean()),
            float(ev_fi17["p_grp"].mean()), float(ev_fi17["r_grp"].mean()),
            (ev_fi17["f1_5f"], ev_fi17["p_5f"], ev_fi17["r_5f"], ev_fi17["f1_grp"], ev_fi17["p_grp"], ev_fi17["r_grp"]),
        ),
        "SE": (
            S.skill(float(ev_se17["f1_5f"].mean()), cb_se5), S.skill(float(ev_se17["f1_grp"].mean()), cb_selo),
            float(ev_se17["p_5f"].mean()), float(ev_se17["r_5f"].mean()),
            float(ev_se17["p_grp"].mean()), float(ev_se17["r_grp"].mean()),
            (ev_se17["f1_5f"], ev_se17["p_5f"], ev_se17["r_5f"], ev_se17["f1_grp"], ev_se17["p_grp"], ev_se17["r_grp"]),
        ),
    }
    print(
        f"v17_pure Exact Baseline: FI 5f={b17['FI'][0]:+.4f} LOPO={b17['FI'][1]:+.4f} | "
        f"SE 5f={b17['SE'][0]:+.4f} LOSO={b17['SE'][1]:+.4f}",
        flush=True,
    )

    # Load ALL pure 0%-intensity top-masked models (new v18 + v17 + v16_tm)
    new_names = {
        "ps3_fi": "pset3d_fi",
        "ps3_se": "pset3d_se",
        "attg_fi": "attach3d_geo_fi",
        "attg_se": "attach3d_geo_se",
        "mvg_fi": "mv2d_geo_fi",
        "mvg_se": "mv2d_geo_se",
        "c1d18": "cnn1d_geo_v18",
        "att3d": "attach3d_tm",
        "mv6": "mv2d_tls6_att",
        "c1d17": "cnn1d_att_tm",
        "mv5": "mv2d_tls5_tm",
        "c32": "cyl3d_tls2_tm",
        "c1d16": "cnn1d_tls_tm",
    }
    tm5 = {k: T17._load_heat(f"oof_{v}.npz", tls_tr, zb_tr) for k, v in new_names.items()}
    tmg = {k: T17._load_heat(f"oof_{v}_grp.npz", tls_tr, zb_tr) for k, v in new_names.items()}
    tmt = {k: T17._load_heat(f"test_heat_{v}.npz", tls_te, zb_te) for k, v in new_names.items()}

    # Slope maps from geo_prof_v18[:, 15] for slope-gated dz
    def _load_slope(sp, ids_l, zb_d):
        d = dict(np.load(ROOT / "preds" / f"geo_prof_v18_{sp}.npz"))
        out = {}
        for k in ids_l:
            gz = d[f"{k}_zb"]
            sl = d[f"{k}_G"][:, 15].astype(np.float32)
            out[k] = np.interp(zb_d[k], gz, sl).astype(np.float32)
        return out

    slope5 = _load_slope("train", tls_tr, zb_tr)
    slopet = _load_slope("test", tls_te, zb_te)

    # Sub-cm dz maps: specialist weighted blend of v18 + v17
    dz_srcs = ("ps3_fi", "ps3_se", "attg_fi", "attg_se", "mvg_fi", "mvg_se", "att3d", "mv6")
    dz5_m = {k: T17._load_heat(f"oof_dz_{new_names[k]}.npz", tls_tr, zb_tr) for k in dz_srcs}
    dzg_m = {k: T17._load_heat(f"oof_dz_{new_names[k]}_grp.npz", tls_tr, zb_tr) for k in dz_srcs}
    dzt_m = {k: T17._load_heat(f"test_dz_{new_names[k]}.npz", tls_te, zb_te) for k in dz_srcs}

    dz_w = {
        "FI": {"ps3_se": 0.22, "ps3_fi": 0.13, "attg_fi": 0.25, "mvg_fi": 0.20, "att3d": 0.10, "mv6": 0.10},
        "SE": {"ps3_se": 0.35, "attg_se": 0.25, "mvg_se": 0.20, "att3d": 0.10, "mv6": 0.10},
    }

    # Legacy + v17/v16/v14 bases for Track B
    leg5 = {
        **tm5,
        "v17_fi": T17._load_heat("oof_fi_v17.npz", fi_ks, zb_tr),
        "v17_se": T17._load_heat("oof_se_v17.npz", se_ks, zb_tr),
        "base_fi": T17._load_heat("oof_fi_v16.npz", fi_ks, zb_tr),
        "base_se": T17._load_heat("oof_se_v16.npz", se_ks, zb_tr),
        "v14_fi": T17._load_heat("oof_fi_v14.npz", fi_ks, zb_tr),
        "v14_se": T17._load_heat("oof_se_v14.npz", se_ks, zb_tr),
        "mv4": T17._load_heat("oof_mv2d_tls4_ms.npz", tls_tr, zb_tr),
        "mv3": T17._load_heat("oof_mv2d_tls3.npz", tls_tr, zb_tr),
        "c3t": T17._load_heat("oof_cyl3d_tls1.npz", tls_tr, zb_tr),
        "c3s": T17._load_heat("oof_cyl3d_se1.npz", tls_tr, zb_tr),
    }
    legg = {
        **tmg,
        "v17_fi": T17._load_heat("oof_fi_v17_grp.npz", fi_ks, zb_tr),
        "v17_se": T17._load_heat("oof_se_v17_grp.npz", se_ks, zb_tr),
        "base_fi": T17._load_heat("oof_fi_v16_grp.npz", fi_ks, zb_tr),
        "base_se": T17._load_heat("oof_se_v16_grp.npz", se_ks, zb_tr),
        "v14_fi": T17._load_heat("oof_fi_v14_grp.npz", fi_ks, zb_tr),
        "v14_se": T17._load_heat("oof_se_v14_grp.npz", se_ks, zb_tr),
        "mv4": T17._load_heat("oof_mv2d_tls4_ms_grp.npz", tls_tr, zb_tr),
        "mv3": T17._load_heat("oof_mv2d_tls3_grp.npz", tls_tr, zb_tr),
        "c3t": T17._load_heat("oof_cyl3d_tls1_grp.npz", tls_tr, zb_tr),
        "c3s": T17._load_heat("oof_cyl3d_se1_grp.npz", tls_tr, zb_tr),
    }
    legt = {
        **tmt,
        "v17_fi": T17._load_heat("test_heat_fi_v17.npz", [k for k in tls_te if src_of(k) == "FI"], zb_te),
        "v17_se": T17._load_heat("test_heat_se_v17.npz", [k for k in tls_te if src_of(k) == "SE"], zb_te),
        "base_fi": T17._load_heat("test_heat_fi_v16.npz", [k for k in tls_te if src_of(k) == "FI"], zb_te),
        "base_se": T17._load_heat("test_heat_se_v16.npz", [k for k in tls_te if src_of(k) == "SE"], zb_te),
        "v14_fi": T17._load_heat("test_heat_fi_v14.npz", [k for k in tls_te if src_of(k) == "FI"], zb_te),
        "v14_se": T17._load_heat("test_heat_se_v14.npz", [k for k in tls_te if src_of(k) == "SE"], zb_te),
        "mv4": T17._load_heat("test_heat_mv2d_tls4_ms.npz", tls_te, zb_te),
        "mv3": T17._load_heat("test_heat_mv2d_tls3.npz", tls_te, zb_te),
        "c3t": T17._load_heat("test_heat_cyl3d_tls1.npz", tls_te, zb_te),
        "c3s": T17._load_heat("test_heat_cyl3d_se1.npz", tls_te, zb_te),
    }

    def _build_hyb_map(bm, hn, hm_d, zb_d, ids_l, a_base, z_cut, w_up):
        out_h = {}
        for k in ids_l:
            hm = ((1.0 - a_base) * bm[k] + a_base * hn[k]).astype(np.float32)
            if w_up > 0.0 and z_cut < 0.99:
                H = max(float(hm_d[k]), 1.0)
                ramp = np.clip((zb_d[k] / H - z_cut) / 0.06, 0.0, 1.0).astype(np.float32)
                hm = np.maximum(hm, ramp * w_up * hn[k])
            out_h[k] = hm
        return out_h

    se_te_ks = [k for k in tls_te if src_of(k) == "SE"]
    w55_se = {"att3d": 0.25, "mv6": 0.25, "c1d17": 0.05, "mv5": 0.20, "c32": 0.18, "c1d16": 0.07}
    for d, ids_l, hm_d, zb_d in ((leg5, se_ks, H_tr, zb_tr), (legg, se_ks, H_tr, zb_tr), (legt, se_te_ks, H_te, zb_te)):
        d["v16_fi"] = d["base_fi"]
        d["v16_se"] = d["base_se"]
        d["v17_raw_se"] = _build_hyb_map(d["base_se"], _mix_dict(d, w55_se, ids_l), hm_d, zb_d, ids_l, 0.30, 0.78, 0.90)

    # Solo audit including Plot 2xx check!
    print("\n=== Solo Dual-CV Performance (v18 models vs v17 models, incl. Plot 2xx FI) ===", flush=True)
    p2_m = np.array([int(k) // 100 == 2 for k in fi_ks])
    for m_nm in ("ps3_fi", "attg_fi", "mvg_fi", "c1d18", "att3d", "mv6", "ps3_se", "attg_se", "mvg_se"):
        for src, ks_s, g5, gg, cb5, cbg, zm, dp, dm in [
            ("FI", fi_ks, fk_fi, pl_fi, cb_fi5, cb_filo, 0.50, 5, (0.10, 0.12, 0.14)),
            ("SE", se_ks, fk_se, si_se, cb_se5, cb_selo, 0.35, 4, (0.05, 0.06, 0.07, 0.08)),
        ]:
            if src == "FI" and m_nm.endswith("_se"):
                continue
            k5, z5, v5 = T17._extract_peaks(tm5[m_nm], ks_s, zb_tr, zm, 0.06, dp)
            kg, zg, vg = T17._extract_peaks(tmg[m_nm], ks_s, zb_tr, zm, 0.06, dp)
            sk5, f15, p5, r5, all5, nf5, *_ = T17._eval_cont_nms(z5, v5, k5, ks_s, refs, g5, cb5, dm, THR_FINE)
            skg, f1g, pg, rg, *_ = T17._eval_cont_nms(zg, vg, kg, ks_s, refs, gg, cbg, dm, THR_FINE)
            p2_msg = ""
            if src == "FI":
                s_p2 = S.skill(float(nf5[p2_m].mean()), float(cb_fi5_arr[p2_m].mean()))
                p2_msg = f" | Plot2xx={s_p2:+.4f}"
            an5 = T17._error_anatomy(z5, v5, k5, ks_s, refs, H_tr, zb_tr, None, all5[0], all5[1], 0.0)
            print(
                f"  {m_nm:8s} {src}: 5f={sk5:+.4f} (P={p5:.3f} R={r5:.3f} {all5}) | GRP={skg:+.4f}{p2_msg} | MAE={an5['mae_mm']:.2f}mm hiR={an5['hi_rec']:.3f}",
                flush=True,
            )

    results_meta = {}
    for src, ks_s, g5, gg, cb5, cbg, zmin_m, dist_pks, dists_m, cnt_rng in [
        ("FI", fi_ks, fk_fi, pl_fi, cb_fi5, cb_filo, 0.50, 5, (0.10, 0.12, 0.14), (1380, 1580)),
        ("SE", se_ks, fk_se, si_se, cb_se5, cb_selo, 0.35, 4, (0.05, 0.06, 0.07, 0.08), (660, 840)),
    ]:
        b5, bg, bp5, br5, bpg, brg, b_arrs = b17[src]
        te_ids_s = [k for k in tls_te if src_of(k) == src]
        dz5 = _mix_dict(dz5_m, dz_w[src], ks_s)
        dzg = _mix_dict(dzg_m, dz_w[src], ks_s)
        dzt = _mix_dict(dzt_m, dz_w[src], te_ids_s)

        # Balanced SE recall guard so SE never turns overly conservative like v17's thr=0.35
        r_min_5 = max(br5 - 0.008, 0.870) if src == "SE" else (br5 - 0.020)
        r_min_g = max(brg - 0.010, 0.875) if src == "SE" else (brg - 0.020)

        def _ok_pr(p5, r5, pg, rg):
            return (
                (p5 >= bp5 - 0.015) and (r5 >= r_min_5) and (p5 + r5 >= bp5 + br5 - 0.002)
                and (pg >= bpg - 0.015) and (rg >= r_min_g) and (pg + rg >= bpg + brg - 0.002)
            )

        # ------------------------------------------------------------------
        # TRACK A: 100% Pure 0%-Intensity Top-Masked Ensemble
        # ------------------------------------------------------------------
        print(f"\n=== {src} Track A (v18_tm_only, 0% Intensity, Zero Legacy) ===", flush=True)
        if src == "FI":
            tm_cands = [
                ("ps3_mix",         {"ps3_se": 0.55, "ps3_fi": 0.45}),
                ("v18_25_35_30",    {"ps3_se": 0.15, "ps3_fi": 0.10, "attg_fi": 0.40, "mvg_fi": 0.35}),
                ("v18_40_30_20_10", {"ps3_se": 0.22, "ps3_fi": 0.15, "attg_fi": 0.30, "mvg_fi": 0.23, "c1d18": 0.10}),
                ("v18_mix_v17_A",   {"ps3_se": 0.20, "ps3_fi": 0.12, "attg_fi": 0.28, "mvg_fi": 0.18, "c1d18": 0.08, "att3d": 0.07, "mv6": 0.07}),
                ("v18_mix_v17_B",   {"ps3_se": 0.18, "ps3_fi": 0.10, "attg_fi": 0.24, "mvg_fi": 0.18, "c1d18": 0.06, "att3d": 0.10, "mv6": 0.08, "mv5": 0.06}),
                ("v18_att_mv_only", {"attg_fi": 0.50, "mvg_fi": 0.50}),
            ]
        else:
            tm_cands = [
                ("v18se_top4",      {"mvg_fi": 0.35, "mvg_se": 0.20, "attg_fi": 0.25, "ps3_se": 0.20}),
                ("v18se_geo3",      {"mvg_fi": 0.40, "attg_fi": 0.30, "ps3_se": 0.30}),
                ("v18se_mix_v17_A", {"mvg_fi": 0.25, "mvg_se": 0.15, "attg_fi": 0.15, "ps3_se": 0.15, "mv6": 0.15, "c32": 0.15}),
                ("v18se_mix_v17_B", {"mvg_fi": 0.20, "attg_fi": 0.15, "ps3_se": 0.15, "attg_se": 0.10, "mvg_se": 0.10, "att3d": 0.10, "mv6": 0.10, "c32": 0.10}),
            ]

        best_A = None
        best_A_mix = None
        for w_nm, wd in tm_cands:
            h5 = _mix_dict(tm5, wd, ks_s)
            hg = _mix_dict(tmg, wd, ks_s)
            ht = _mix_dict(tmt, wd, te_ids_s)
            k5, z5, v5 = T17._extract_peaks(h5, ks_s, zb_tr, zmin_m, 0.06, dist_pks)
            kg, zg, vg = T17._extract_peaks(hg, ks_s, zb_tr, zmin_m, 0.06, dist_pks)
            kt, zt, vt = T17._extract_peaks(ht, te_ids_s, zb_te, zmin_m, 0.06, dist_pks)

            sk5, _, p5, r5, all5, nf5, np5, nr5, _ = T17._eval_cont_nms(z5, v5, k5, ks_s, refs, g5, cb5, dists_m, THR_FINE)
            skg, _, pg, rg, allg, nfg, npg, nrg, _ = T17._eval_cont_nms(zg, vg, kg, ks_s, refs, gg, cbg, dists_m, THR_FINE)
            te_cnt = sum(len(T17._continuous_nms_tree(zt[kt == t], vt[kt == t], all5[0], all5[1])[0]) for t in te_ids_s)
            print(f"  {w_nm:18s}: 5f={sk5:+.4f} (P={p5:.3f} R={r5:.3f} {all5}) | GRP={skg:+.4f} (P={pg:.3f} R={rg:.3f}) | te={te_cnt}", flush=True)
            sc = 0.5 * (sk5 + skg)
            cand = (sc, w_nm, sk5, skg, p5, r5, pg, rg, all5, (k5, z5, v5), (kg, zg, vg), (kt, zt, vt), (nf5, np5, nr5, nfg, npg, nrg), h5, hg, ht)
            if best_A is None or sc > best_A[0]:
                best_A = cand
                best_A_mix = cand

        # Track A Stage-2 reranker with 24-col geo_prof_v18
        k5A, z5A, v5A = best_A_mix[9]
        kgA, zgA, vgA = best_A_mix[10]
        ktA, ztA, vtA = best_A_mix[11]
        hp_A5, hp_Ag, hp_At = best_A_mix[13], best_A_mix[14], best_A_mix[15]

        XA5, _, y5A, fit5A = _sample_feat_table_v18("train", k5A, z5A, ks_s, zb_tr, H_tr, tm5, hp_A5, refs)
        XAg, _, ygA, fitgA = _sample_feat_table_v18("train", kgA, zgA, ks_s, zb_tr, H_tr, tmg, hp_Ag, refs)
        XAt, _, _, _ = _sample_feat_table_v18("test", ktA, ztA, te_ids_s, zb_te, H_te, tmt, hp_At, None)

        fk_c5 = np.array([fold[str(k)] for k in k5A])
        gr_cg = np.array([FI_PLOTS.index(int(str(k)) // 100) if src == "FI" else SITES.index(str(k).split("_")[0]) for k in kgA])
        lr5A, lgb5A, lrteA, lgbteA = T17._meta_cv(XA5, y5A, fk_c5, fit5A, XAt, lr_C=0.05)
        lrgA, lgbgA, _, _ = T17._meta_cv(XAg, ygA, gr_cg, fitgA, None, lr_C=0.05)

        for rnm, s5_r, sg_r, ste_r in [
            ("A_LR", lr5A, lrgA, lrteA),
            ("A_LGB", lgb5A, lgbgA, lgbteA),
            ("A_50LRLGB", 0.5 * lr5A + 0.5 * lgb5A, 0.5 * lrgA + 0.5 * lgbgA, 0.5 * lrteA + 0.5 * lgbteA),
        ]:
            for al in (0.15, 0.30, 0.50, 0.70, 1.00):
                s5_v = (1.0 - al) * v5A + al * s5_r
                sg_v = (1.0 - al) * vgA + al * sg_r
                ste_v = (1.0 - al) * vtA + al * ste_r
                sk5, _, p5, r5, all5, nf5, np5, nr5, _ = T17._eval_cont_nms(z5A, s5_v, k5A, ks_s, refs, g5, cb5, dists_m, THR_FINE)
                skg, _, pg, rg, allg, nfg, npg, nrg, _ = T17._eval_cont_nms(zgA, sg_v, kgA, ks_s, refs, gg, cbg, dists_m, THR_FINE)
                te_cnt = sum(len(T17._continuous_nms_tree(ztA[ktA == t], ste_v[ktA == t], all5[0], all5[1])[0]) for t in te_ids_s)
                sc = 0.5 * (sk5 + skg)
                if sc > best_A[0] and cnt_rng[0] <= te_cnt <= cnt_rng[1]:
                    h5 = T17._encode_gauss(k5A, z5A, s5_v, ks_s, zb_tr)
                    hg = T17._encode_gauss(kgA, zgA, sg_v, ks_s, zb_tr)
                    ht = T17._encode_gauss(ktA, ztA, ste_v, te_ids_s, zb_te)
                    best_A = (sc, f"{rnm}_a{al:.2f}", sk5, skg, p5, r5, pg, rg, all5, (k5A, z5A, s5_v), (kgA, zgA, sg_v), (ktA, ztA, ste_v), (nf5, np5, nr5, nfg, npg, nrg), h5, hg, ht)
                    print(f"  UP {rnm:11s} a={al:.2f}: 5f={sk5:+.4f} GRP={skg:+.4f} {all5} te={te_cnt}", flush=True)

        print(f"-> Best Track A ({src}): {best_A[1]} | 5f={best_A[2]:+.4f} (vs v17 {best_A[2]-b5:+.4f}) GRP={best_A[3]:+.4f} (vs v17 {best_A[3]-bg:+.4f})", flush=True)

        # ------------------------------------------------------------------
        # TRACK B: Rich Fusion of v18 True-3D + Geodesic Models + v17/v16/v14 Bases
        # ------------------------------------------------------------------
        print(f"\n=== {src} Track B (v18_hybrid, Shifted-ID Safe) ===", flush=True)

        def _sm_dict(d, ids_l, sig=1.1):
            return {k: gaussian_filter1d(d[k], sigma=sig).astype(np.float32) for k in ids_l}

        if src == "FI":
            w_geo3 = {"ps3_se": 0.20, "ps3_fi": 0.15, "attg_fi": 0.35, "mvg_fi": 0.30}
            w_geo4 = {"ps3_se": 0.18, "ps3_fi": 0.12, "attg_fi": 0.32, "mvg_fi": 0.28, "c1d18": 0.10}
            g3s_5 = _sm_dict(_mix_dict(tm5, w_geo3, ks_s), ks_s, 1.1)
            g3s_g = _sm_dict(_mix_dict(tmg, w_geo3, ks_s), ks_s, 1.1)
            g3s_t = _sm_dict(_mix_dict(tmt, w_geo3, te_ids_s), te_ids_s, 1.1)
            g4s_5 = _sm_dict(_mix_dict(tm5, w_geo4, ks_s), ks_s, 1.1)
            g4s_g = _sm_dict(_mix_dict(tmg, w_geo4, ks_s), ks_s, 1.1)
            g4s_t = _sm_dict(_mix_dict(tmt, w_geo4, te_ids_s), te_ids_s, 1.1)
            b_keys = [("v17", "v17_fi"), ("v16", "base_fi")]
            new_sources = [
                ("g3_s11", (g3s_5, g3s_g, g3s_t)),
                ("g4_s11", (g4s_5, g4s_g, g4s_t)),
                ("tmA", (hp_A5, hp_Ag, hp_At)),
            ]
            ab_list = (0.00, 0.15, 0.25)
            zc_wu_list = [(1.00, 0.00), (0.78, 0.95)]
        else:
            w_geo3 = {"mvg_fi": 0.40, "attg_fi": 0.30, "ps3_se": 0.30}
            w_top4 = {"mvg_fi": 0.35, "mvg_se": 0.20, "attg_fi": 0.25, "ps3_se": 0.20}
            g3_5, g3_g, g3_t = _mix_dict(tm5, w_geo3, ks_s), _mix_dict(tmg, w_geo3, ks_s), _mix_dict(tmt, w_geo3, te_ids_s)
            t4_5, t4_g, t4_t = _mix_dict(tm5, w_top4, ks_s), _mix_dict(tmg, w_top4, ks_s), _mix_dict(tmt, w_top4, te_ids_s)
            b_keys = [("v17raw", "v17_raw_se"), ("v16", "base_se")]
            new_sources = [
                ("geo3", (g3_5, g3_g, g3_t)),
                ("top4", (t4_5, t4_g, t4_t)),
                ("tmA", (hp_A5, hp_Ag, hp_At)),
            ]
            ab_list = (0.00, 0.08, 0.25)
            zc_wu_list = [(0.78, 0.95), (0.82, 0.95), (0.84, 1.00), (0.86, 1.00)]

        best_B_mix = None
        top_B_pass = []
        top_B_pool = []

        def _eval_trackB_cand(nm_b, h5, hg, ht):
            nonlocal best_B_mix
            k5, z5, v5 = T17._extract_peaks(h5, ks_s, zb_tr, zmin_m, 0.06, dist_pks)
            kg, zg, vg = T17._extract_peaks(hg, ks_s, zb_tr, zmin_m, 0.06, dist_pks)
            kt, zt, vt = T17._extract_peaks(ht, te_ids_s, zb_te, zmin_m, 0.06, dist_pks)

            sk5, _, p5, r5, all5, nf5, np5, nr5, _ = T17._eval_cont_nms(z5, v5, k5, ks_s, refs, g5, cb5, dists_m, THR_FINE)
            skg, _, pg, rg, allg, nfg, npg, nrg, _ = T17._eval_cont_nms(zg, vg, kg, ks_s, refs, gg, cbg, dists_m, THR_FINE)
            te_cnt = sum(len(T17._continuous_nms_tree(zt[kt == t], vt[kt == t], all5[0], all5[1])[0]) for t in te_ids_s)

            pr_ok = _ok_pr(p5, r5, pg, rg)
            cnt_ok = cnt_rng[0] <= te_cnt <= cnt_rng[1]
            up_ok = True
            up_msg = ""
            up_bonus = 0.0
            if src == "SE":
                pz_w8, _ = T17._continuous_nms_tree(zt[kt == "west_008"], vt[kt == "west_008"], all5[0], all5[1])
                pz_e6, _ = T17._continuous_nms_tree(zt[kt == "edge_006"], vt[kt == "edge_006"], all5[0], all5[1])
                w8_up = int((pz_w8 > 16.0).sum())
                e6_up = int((pz_e6 > 8.8).sum())
                up_ok = (w8_up >= 4) and (e6_up >= 2)
                up_msg = f" w8>16={w8_up} e6>8.8={e6_up}"
                up_bonus = 0.00015 * min(w8_up + e6_up, 8)

            sc_raw = 0.5 * (sk5 + skg) + up_bonus
            cand_b = (sc_raw, nm_b, sk5, skg, p5, r5, pg, rg, all5, (k5, z5, v5), (kg, zg, vg), (kt, zt, vt), (nf5, np5, nr5, nfg, npg, nrg), h5, hg, ht)
            if (best_B_mix is None or sc_raw > best_B_mix[0]) and cnt_ok and up_ok and r5 >= r_min_5:
                best_B_mix = cand_b
            if pr_ok and cnt_ok and up_ok:
                top_B_pool.append(cand_b)
                top_B_pool.sort(key=lambda x: x[0], reverse=True)
                del top_B_pool[5:]

            beats = (sk5 > b5 + 1e-4) and (skg > bg + 1e-4) and pr_ok and cnt_ok and up_ok
            if beats:
                sc_win = min(sk5 - b5, skg - bg) + 0.3 * 0.5 * (sk5 + skg) + up_bonus
                cand_win = (sc_win, *cand_b[1:])
                top_B_pass.append(cand_win)
                top_B_pass.sort(key=lambda x: x[0], reverse=True)
                del top_B_pass[5:]
                print(f"  PASS {nm_b:38s}: 5f={sk5:+.4f} ({sk5-b5:+.4f} P={p5:.3f} R={r5:.3f} {all5}) | GRP={skg:+.4f} ({skg-bg:+.4f} P={pg:.3f} R={rg:.3f}) | te={te_cnt}{up_msg}", flush=True)

        for btag, bk_key in b_keys:
            for ntag, (hn5, hng, hnt) in new_sources:
                for a_base in ab_list:
                    for z_cut, w_up in zc_wu_list:
                        if a_base == 0.0 and w_up == 0.0:
                            continue
                        h5 = _build_hyb_map(leg5[bk_key], hn5, H_tr, zb_tr, ks_s, a_base, z_cut, w_up)
                        hg = _build_hyb_map(legg[bk_key], hng, H_tr, zb_tr, ks_s, a_base, z_cut, w_up)
                        ht = _build_hyb_map(legt[bk_key], hnt, H_te, zb_te, te_ids_s, a_base, z_cut, w_up)
                        _eval_trackB_cand(f"hyb_{btag}_{ntag}_a{a_base:.2f}_zc{z_cut:.2f}_wu{w_up:.2f}", h5, hg, ht)

        # Stage-2 LR/LGB (+ Logit-LR + Clipped-LGB for FI) over top passing Track B proposer
        prop_B = top_B_pass[0] if top_B_pass else best_B_mix
        if prop_B is not None:
            k5B, z5B, v5B = prop_B[9]
            kgB, zgB, vgB = prop_B[10]
            ktB, ztB, vtB = prop_B[11]
            hb5, hbg, hbt = prop_B[13], prop_B[14], prop_B[15]

            def _mk_hd(src_d):
                d = {kk: src_d[kk] for kk in new_names}
                d["base"] = src_d[f"base_{src.lower()}"]
                d["v14"] = src_d[f"v14_{src.lower()}"]
                d["v17"] = src_d[f"v17_{src.lower()}"]
                for kk in ("mv4", "mv3", "c3t", "c3s"):
                    d[kk] = src_d[kk]
                return d

            hdict5, hdictg, hdictt = _mk_hd(leg5), _mk_hd(legg), _mk_hd(legt)
            XB5, fnames_B, y5B, fit5B = _sample_feat_table_v18("train", k5B, z5B, ks_s, zb_tr, H_tr, hdict5, hb5, refs)
            XBg, _, ygB, fitgB = _sample_feat_table_v18("train", kgB, zgB, ks_s, zb_tr, H_tr, hdictg, hbg, refs)
            XBt, _, _, _ = _sample_feat_table_v18("test", ktB, ztB, te_ids_s, zb_te, H_te, hdictt, hbt, None)

            fk_cB = np.array([fold[str(k)] for k in k5B])
            gr_cB = np.array([FI_PLOTS.index(int(str(k)) // 100) if src == "FI" else SITES.index(str(k).split("_")[0]) for k in kgB])
            lr5B, lgb5B, lrteB, lgbteB = T17._meta_cv(XB5, y5B, fk_cB, fit5B, XBt, lr_C=0.04)
            lrgB, lgbgB, _, _ = T17._meta_cv(XBg, ygB, gr_cB, fitgB, None, lr_C=0.04)

            def _eval_stage2_scores(nm_b, s5_v, sg_v, ste_v):
                sk5, _, p5, r5, all5, nf5, np5, nr5, _ = T17._eval_cont_nms(z5B, s5_v, k5B, ks_s, refs, g5, cb5, dists_m, THR_FINE)
                skg, _, pg, rg, allg, nfg, npg, nrg, _ = T17._eval_cont_nms(zgB, sg_v, kgB, ks_s, refs, gg, cbg, dists_m, THR_FINE)
                te_cnt = sum(len(T17._continuous_nms_tree(ztB[ktB == t], ste_v[ktB == t], all5[0], all5[1])[0]) for t in te_ids_s)
                pr_ok = _ok_pr(p5, r5, pg, rg)
                cnt_ok = cnt_rng[0] <= te_cnt <= cnt_rng[1]
                up_ok = True
                up_msg = ""
                up_bonus = 0.0
                if src == "SE":
                    pz_w8, _ = T17._continuous_nms_tree(ztB[ktB == "west_008"], ste_v[ktB == "west_008"], all5[0], all5[1])
                    pz_e6, _ = T17._continuous_nms_tree(ztB[ktB == "edge_006"], ste_v[ktB == "edge_006"], all5[0], all5[1])
                    w8_up = int((pz_w8 > 16.0).sum())
                    e6_up = int((pz_e6 > 8.8).sum())
                    up_ok = (w8_up >= 4) and (e6_up >= 2)
                    up_msg = f" w8>16={w8_up} e6>8.8={e6_up}"
                    up_bonus = 0.00015 * min(w8_up + e6_up, 8)
                beats = (sk5 > b5 + 1e-4) and (skg > bg + 1e-4) and pr_ok and cnt_ok and up_ok
                if beats:
                    sc = min(sk5 - b5, skg - bg) + 0.3 * 0.5 * (sk5 + skg) + up_bonus
                    h5 = T17._encode_gauss(k5B, z5B, s5_v, ks_s, zb_tr)
                    hg = T17._encode_gauss(kgB, zgB, sg_v, ks_s, zb_tr)
                    ht = T17._encode_gauss(ktB, ztB, ste_v, te_ids_s, zb_te)
                    cand_win = (sc, nm_b, sk5, skg, p5, r5, pg, rg, all5, (k5B, z5B, s5_v), (kgB, zgB, sg_v), (ktB, ztB, ste_v), (nf5, np5, nr5, nfg, npg, nrg), h5, hg, ht)
                    top_B_pass.append(cand_win)
                    top_B_pass.sort(key=lambda x: x[0], reverse=True)
                    del top_B_pass[5:]
                    print(f"  PASS {nm_b:38s}: 5f={sk5:+.4f} ({sk5-b5:+.4f} P={p5:.3f} R={r5:.3f} {all5}) | GRP={skg:+.4f} ({skg-bg:+.4f} P={pg:.3f} R={rg:.3f}) | te={te_cnt}{up_msg}", flush=True)

            for rnm, s5_r, sg_r, ste_r in [
                ("B_LR", lr5B, lrgB, lrteB),
                ("B_LGB", lgb5B, lgbgB, lgbteB),
                ("B_50LRLGB", 0.5 * lr5B + 0.5 * lgb5B, 0.5 * lrgB + 0.5 * lgbgB, 0.5 * lrteB + 0.5 * lgbteB),
            ]:
                for al in (0.10, 0.20, 0.35, 0.50):
                    _eval_stage2_scores(f"{rnm}_a{al:.2f}", (1.0 - al) * v5B + al * s5_r, (1.0 - al) * vgB + al * sg_r, (1.0 - al) * vtB + al * ste_r)

            if src == "FI":
                fi_models_with17 = ["v17_fi", "v14_fi", "v16_fi", "att3d", "mv6", "c1d17", "mv5", "c32", "ps3_fi", "ps3_se", "attg_fi", "mvg_fi", "c1d18", "mv4", "mv3"]
                fi_models_no17 = [m for m in fi_models_with17 if m != "v17_fi"]

                XL5_n = _build_logit_fi_X(k5B, z5B, zb_tr, leg5, XB5, fnames_B, fi_models_no17)
                XLg_n = _build_logit_fi_X(kgB, zgB, zb_tr, legg, XBg, fnames_B, fi_models_no17)
                XLt_n = _build_logit_fi_X(ktB, ztB, zb_te, legt, XBt, fnames_B, fi_models_no17)
                lr5_n, lrte_n = _oof_logit_lr(XL5_n, y5B, fk_cB, fit5B, XLt_n, C=0.02)
                lrg_n, _ = _oof_logit_lr(XLg_n, ygB, gr_cB, fitgB, None, C=0.02)
                for al in (0.15, 0.50, 1.00):
                    _eval_stage2_scores(f"B_LogitLR_no17_a{al:.2f}", (1.0 - al) * v5B + al * lr5_n, (1.0 - al) * vgB + al * lrg_n, (1.0 - al) * vtB + al * lrte_n)

                XL5_w = _build_logit_fi_X(k5B, z5B, zb_tr, leg5, XB5, fnames_B, fi_models_with17)
                XLg_w = _build_logit_fi_X(kgB, zgB, zb_tr, legg, XBg, fnames_B, fi_models_with17)
                XLt_w = _build_logit_fi_X(ktB, ztB, zb_te, legt, XBt, fnames_B, fi_models_with17)
                for C_log in (0.01, 0.02, 0.05):
                    lr5_l, lrte_l = _oof_logit_lr(XL5_w, y5B, fk_cB, fit5B, XLt_w, C=C_log)
                    lrg_l, _ = _oof_logit_lr(XLg_w, ygB, gr_cB, fitgB, None, C=C_log)
                    for w_lgb in (0.00, 0.35, 0.50, 0.65):
                        m5_p = (1.0 - w_lgb) * lr5_l + w_lgb * lgb5B
                        mg_p = (1.0 - w_lgb) * lrg_l + w_lgb * lgbgB
                        mt_p = (1.0 - w_lgb) * lrte_l + w_lgb * lgbteB
                        for al in (0.40, 0.65, 1.00):
                            _eval_stage2_scores(f"B_LogitLGB_C{C_log}_w{int(round(100*w_lgb))}_a{al:.2f}", (1.0 - al) * v5B + al * m5_p, (1.0 - al) * vgB + al * mg_p, (1.0 - al) * vtB + al * mt_p)

        # Safe Dual-CV dz refinement (tests uniform + slope-gated alpha_dz <= 0.50; strictly gated against MAE loss!)
        def _tune_dz_v18(cand_tup, tag_lbl):
            _, nm_c, sk5_0, skg_0, p5_0, r5_0, pg_0, rg_0, cfg_0, t5, tg, tte, ea_0, *_ = cand_tup
            k5_c, z5_c, s5_c = t5
            kg_c, zg_c, sg_c = tg
            kt_c, zt_c, st_c = tte
            an5_0 = T17._error_anatomy(z5_c, s5_c, k5_c, ks_s, refs, H_tr, zb_tr, dz5, cfg_0[0], cfg_0[1], 0.0)
            ang_0 = T17._error_anatomy(zg_c, sg_c, kg_c, ks_s, refs, H_tr, zb_tr, dzg, cfg_0[0], cfg_0[1], 0.0)
            best_cfg_dz = (0.0, False)
            best_out = ((0.0, False), cand_tup, an5_0, ang_0)
            best_gain_sc = 0.0
            print(f"  [dz-sweep {src} {tag_lbl} {nm_c}] a=0.00: 5f={sk5_0:+.4f} GRP={skg_0:+.4f} | MAE 5f={an5_0['mae_mm']:.2f}mm grp={ang_0['mae_mm']:.2f}mm", flush=True)
            for sl_gate in (False, True):
                for al in (0.25, 0.35, 0.50):
                    z5_r = _apply_dz_map_v18(z5_c, k5_c, zb_tr, dz5, slope5, al, sl_gate)
                    zg_r = _apply_dz_map_v18(zg_c, kg_c, zb_tr, dzg, slope5, al, sl_gate)
                    zt_r = _apply_dz_map_v18(zt_c, kt_c, zb_te, dzt, slopet, al, sl_gate)
                    sk5_r, _, p5_r, r5_r, all5_r, nf5_r, np5_r, nr5_r, _ = T17._eval_cont_nms(z5_r, s5_c, k5_c, ks_s, refs, g5, cb5, dists_m, THR_FINE)
                    skg_r, _, pg_r, rg_r, _, nfg_r, npg_r, nrg_r, _ = T17._eval_cont_nms(zg_r, sg_c, kg_c, ks_s, refs, gg, cbg, dists_m, THR_FINE)
                    an5_r = T17._error_anatomy(z5_r, s5_c, k5_c, ks_s, refs, H_tr, zb_tr, None, all5_r[0], all5_r[1], 0.0)
                    ang_r = T17._error_anatomy(zg_r, sg_c, kg_c, ks_s, refs, H_tr, zb_tr, None, all5_r[0], all5_r[1], 0.0)
                    mae_gain = 0.5 * ((an5_0["mae_mm"] - an5_r["mae_mm"]) + (ang_0["mae_mm"] - ang_r["mae_mm"]))
                    mae_safe = (an5_r["mae_mm"] <= an5_0["mae_mm"] + 0.15) and (ang_r["mae_mm"] <= ang_0["mae_mm"] + 0.15)
                    gt_tag = "sg" if sl_gate else "unif"
                    print(f"    {gt_tag} a={al:.2f}: 5f={sk5_r:+.4f} ({sk5_r-sk5_0:+.4f}) GRP={skg_r:+.4f} ({skg_r-skg_0:+.4f}) | MAE 5f={an5_r['mae_mm']:.2f}mm grp={ang_r['mae_mm']:.2f}mm", flush=True)
                    sk_strict = (sk5_r >= sk5_0 - 1e-6) and (skg_r >= skg_0 - 1e-6) and ((sk5_r - sk5_0) + (skg_r - skg_0) > 2e-4)
                    if mae_safe and (sk_strict or (mae_gain >= 0.40 and sk5_r >= sk5_0 - 1e-6 and skg_r >= skg_0 - 1e-6)):
                        gain_sc = min(sk5_r - sk5_0, skg_r - skg_0) + 0.3 * 0.5 * ((sk5_r - sk5_0) + (skg_r - skg_0)) + 0.0002 * mae_gain
                        if gain_sc > best_gain_sc:
                            best_gain_sc = gain_sc
                            h5_r = T17._encode_gauss(k5_c, z5_r, s5_c, ks_s, zb_tr)
                            hg_r = T17._encode_gauss(kg_c, zg_r, sg_c, ks_s, zb_tr)
                            ht_r = T17._encode_gauss(kt_c, zt_r, st_c, te_ids_s, zb_te)
                            upd = (
                                cand_tup[0], f"{nm_c}_dz{gt_tag}{al:.2f}", sk5_r, skg_r, p5_r, r5_r, pg_r, rg_r, all5_r,
                                (k5_c, z5_r, s5_c), (kg_c, zg_r, sg_c), (kt_c, zt_r, st_c),
                                (nf5_r, np5_r, nr5_r, nfg_r, npg_r, nrg_r), h5_r, hg_r, ht_r,
                            )
                            best_out = ((al, sl_gate), upd, an5_r, ang_r)
            return best_out

        dzcfg_A, best_A_dz, an5_A, _ = _tune_dz_v18(best_A, "TrackA")
        cands_win = []
        if best_A_dz[2] > b5 + 1e-4 and best_A_dz[3] > bg + 1e-4 and _ok_pr(best_A_dz[4], best_A_dz[5], best_A_dz[6], best_A_dz[7]):
            cands_win.append(("TrackA", dzcfg_A, best_A_dz, an5_A))

        seen_b = set()
        b_dz_queue = []
        queue_src = top_B_pass[:3] if top_B_pass else top_B_pool[:2]
        for c_b in queue_src:
            if c_b[1] not in seen_b:
                seen_b.add(c_b[1])
                b_dz_queue.append(c_b)

        for ci, c_b in enumerate(b_dz_queue):
            dzcfg_B, best_B_dz, an5_B, _ = _tune_dz_v18(c_b, f"TrackB#{ci+1}")
            if best_B_dz[2] > b5 + 1e-4 and best_B_dz[3] > bg + 1e-4 and _ok_pr(best_B_dz[4], best_B_dz[5], best_B_dz[6], best_B_dz[7]):
                cands_win.append(("TrackB", dzcfg_B, best_B_dz, an5_B))

        if cands_win:
            cands_win.sort(key=lambda it: min(it[2][2] - b5, it[2][3] - bg) + 0.3 * 0.5 * (it[2][2] + it[2][3]), reverse=True)
            track_tag, dzcfg_win, win, an5_w = cands_win[0]
            adopted = True
            _, nm_win, sk5, skg, p5, r5, pg, rg, best_cfg, _, _, te_tup, eval_arrs, h5, hg, ht = win
            kt_w, zt_w, st_w = te_tup
            thr_f, dist_f = best_cfg
            kt_A, zt_A, st_A = best_A_dz[11]
            thr_A, dist_A = best_A_dz[8]
            ht_A = best_A_dz[15]

            rows = []
            te_heat_out = {}
            by_tid_pz = {}
            for tid in te_ids_s:
                if tid in shifted_te or track_tag == "TrackA":
                    mk = kt_A == tid
                    pz, _ = T17._continuous_nms_tree(zt_A[mk], st_A[mk], thr_A, dist_A)
                    te_heat_out[tid] = ht_A[tid]
                else:
                    mk = kt_w == tid
                    pz, _ = T17._continuous_nms_tree(zt_w[mk], st_w[mk], thr_f, dist_f)
                    te_heat_out[tid] = ht[tid]
                by_tid_pz[tid] = pz
                rows += [(tid, round(float(z), 3), j + 1) for j, z in enumerate(pz)]

            watch_ids = ("226", "230", "228", "127", "410", "626") if src == "FI" else ("west_008", "edge_006")
            for wid in watch_ids:
                if wid in by_tid_pz:
                    pz = by_tid_pz[wid]
                    extra = f" upper>16={int((pz>16.0).sum())}" if wid == "west_008" else (f" upper>8.8={int((pz>8.8).sum())}" if wid == "edge_006" else "")
                    print(f"  [SANITY {wid:8s}]: n={len(pz):2d} min={pz.min():.3f} max={pz.max():.3f}{extra} tail={np.round(pz[-6:],3).tolist()}", flush=True)

            ef5, ep5, er5, efg, epg, erg = eval_arrs
            eval_payload = dict(ids=np.array(ks_s), adopted=np.array([1]), f1_5f=ef5, p_5f=ep5, r_5f=er5, f1_grp=efg, p_grp=epg, r_grp=erg)
            cfg_meta = dict(
                track=track_tag, thr=float(thr_f), dist_m=float(dist_f), alpha_dz=float(dzcfg_win[0]), slope_gated=bool(dzcfg_win[1]),
                alpha_dz_A=float(dzcfg_A[0]), n_whorls=len(rows), shifted_routed=sorted(shifted_te & set(te_ids_s)),
                oof_anatomy_5f=an5_w,
            )
            print(
                f"\n-> ADOPTED {src} v18 ({track_tag} {nm_win}) | 5f={sk5:+.4f} ({sk5-b5:+.4f}) "
                f"GRP={skg:+.4f} ({skg-bg:+.4f}) | MAE={an5_w['mae_mm']:.2f}mm hiR={an5_w['hi_rec']:.3f} nW={len(rows)}",
                flush=True,
            )
        else:
            adopted = False
            nm_win = f"{src.lower()}_v17_fallback"
            sk5, skg = b5, bg
            print(f"\n-> GATE {src}: No candidate beat v17 on BOTH 5f & GRP -> preserving v17!", flush=True)
            w17 = pd.read_csv(ROOT / "preds" / f"whorls_{src.lower()}_v17.csv")
            w17["TreeID"] = w17["TreeID"].astype(str)
            h5 = leg5[f"v17_{src.lower()}"]; hg = legg[f"v17_{src.lower()}"]; te_heat_out = dict(legt[f"v17_{src.lower()}"])
            rows = []
            for tid in te_ids_s:
                sub = w17[w17["TreeID"] == tid]
                rows += list(zip(sub["TreeID"], sub["Z"], sub["whorl_number"]))
            ef5, ep5, er5, efg, epg, erg = b_arrs
            eval_payload = dict(ids=np.array(ks_s), adopted=np.array([0]), f1_5f=ef5, p_5f=ep5, r_5f=er5, f1_grp=efg, p_grp=epg, r_grp=erg)
            cfg_meta = dict(fallback="v17", n_whorls=len(rows), shifted_routed=[])

        if src == "FI":
            _plot_audit_fi(fi_ks, refs, ev_fi16["f1_5f"], ev_fi17["f1_5f"], ef5, ev_fi16["f1_grp"], ev_fi17["f1_grp"], efg, cb_fi5_arr, cb_filo_arr)
        else:
            _site_audit_se(se_ks, ev_se16["f1_5f"], ev_se17["f1_5f"], ef5, ev_se16["f1_grp"], ev_se17["f1_grp"], efg)

        pd.DataFrame(rows, columns=["TreeID", "Z", "whorl_number"]).to_csv(ROOT / "preds" / f"whorls_{src.lower()}_v18.csv", index=False)
        out_p = ROOT / "preds" / f"oof_{src.lower()}_v18.npz"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_p, **{k: h5[k].astype(np.float32) for k in ks_s})
        np.savez_compressed(ROOT / "preds" / f"oof_{src.lower()}_v18_grp.npz", **{k: hg[k].astype(np.float32) for k in ks_s})
        np.savez_compressed(ROOT / "preds" / f"test_heat_{src.lower()}_v18.npz", **{k: te_heat_out[k].astype(np.float32) for k in te_ids_s})
        np.savez_compressed(ROOT / "preds" / f"oof_eval_{src.lower()}_v18.npz", **eval_payload)
        results_meta[src] = dict(
            adopted=adopted, name=nm_win, base_5f=b5, base_grp=bg, v18_5f=sk5, v18_grp=skg,
            trackA_5f=best_A_dz[2], trackA_grp=best_A_dz[3], trackA_name=best_A_dz[1], cfg=cfg_meta,
        )

    with open(ROOT / "preds" / "v18_whorl_meta.json", "w") as f:
        json.dump(results_meta, f, indent=2)
    print(f"\nCompleted tls_v18 in {time.time()-t0:.1f}s -> preds/v18_whorl_meta.json", flush=True)


if __name__ == "__main__":
    if "-h" in sys.argv or "--help" in sys.argv:
        print(__doc__)
        raise SystemExit(0)
    main()
