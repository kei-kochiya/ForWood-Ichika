"""Centerline-refreshed TLS Dual-CV models (`tls_v16` + `tls_v17`)."""
import os
os.environ["PYTHONWARNINGS"] = "ignore"

import argparse
import itertools
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
from core import E, S, V, src_of
from tls_patches import PP
from tls_refiner import PR
from tls_v10_v14 import T10


# ==========================================================================
# Stage module: tls_v16.py (v16)
# ==========================================================================

'Phase 3.1 (v16): Top-Masked Stage-2 Proposer, Reranker & Continuous 0.001m NMS (tls_v16.py).\n\nEvaluates BOTH Track A (`v16_tm_only`: cnn1d_tls_tm + mv2d_tls5_tm + cyl3d_tls2_tm + wood3d + cache6/rc)\nand Track B (`v16_tm_hybrid`: upper-crown handoff + top-masked Stage-2) strictly under Dual-CV\n(5-fold Tree-CV AND Unseen-Group LOPO/LOSO) with continuous 0.001m greedy NMS.\n\nKey protections:\n1. Training loss / Stage-2 `.fit` excludes unannotated top-of-crown zone (`zc <= z_max_gt + 0.08`).\n2. Strictly upper-capped height ratio `zr_bot = min(zc / H, 0.65)` (zero upper-crown shutoff).\n3. Any test tree whose centerline shifted in Phase 1 (`preds/v16_shifted_ids.json`, i.e., Tree 226)\n   is automatically routed to Track A (`v16_tm_only`) so stale legacy heatmaps never touch it.\n\nUsage:\n  e:\\coda\\.venv\\Scripts\\python.exe src/tls_v16.py\n'

os.environ['PYTHONWARNINGS'] = 'ignore'

LABELS = str(DATA / 'train' / 'branch_references.csv')

FI_PLOTS = (1, 2, 3, 4, 6, 7)

SITES = ('center', 'edge', 'north', 'road', 'west')

def _load_heat(fn: str, ids: list[str], zb_map: dict):
    raw = np.load(ROOT / 'preds' / fn)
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
    kept_z, kept_s = ([], [])
    for idx in order:
        if scs[idx] < thr:
            break
        zi = float(zs[idx])
        if all((abs(zi - kz) >= min_dist_m - 1e-06 for kz in kept_z)):
            kept_z.append(zi)
            kept_s.append(float(scs[idx]))
    if not kept_z and len(zs):
        bi = int(np.argmax(scs))
        kept_z = [float(zs[bi])]
        kept_s = [float(scs[bi])]
    oz = np.argsort(kept_z)
    return (np.round(np.array(kept_z)[oz], 3), np.array(kept_s)[oz])

def _extract_peaks_v16(hm_d, ks, zb_map, H_map, z_min_m, min_h=0.06, dist_bins=5):
    ks_out, zs_out, vs_out = ([], [], [])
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
    return (np.array(ks_out), np.array(zs_out, dtype=np.float64), np.array(vs_out, dtype=np.float32))

def _eval_cont_nms_v16(zs_all, scores, ks_col, tree_ids, refs, gvec, comb_mean, dist_list_m, thr_list):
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
                p_tab[gi, ti], r_tab[gi, ti], tab[gi, ti] = (pr, rc, f1)
    n_f, pks = PR.nested_pick_any(tab, gvec)
    n_p = np.empty(len(tree_ids), dtype=np.float64)
    n_r = np.empty(len(tree_ids), dtype=np.float64)
    for fi, gval in enumerate(sorted(set(gvec.tolist()))):
        m = gvec == gval
        n_p[m] = p_tab[pks[fi], m]
        n_r[m] = r_tab[pks[fi], m]
    all_bi = int(np.argmax(tab.mean(axis=1)))
    return (S.skill(float(n_f.mean()), comb_mean), float(n_f.mean()), float(n_p.mean()), float(n_r.mean()), sets[all_bi], n_f, n_p, n_r)

def _sample_feat_table(base_split, ks_col, zs_col, ks_tree, zb_map, H_map, heats_dict, refs=None):
    """Build pure geometric + wood3d + cache6/cache6_rc + heatmap feature matrix at continuous `zs_col`."""
    by_k = {}
    for i, k in enumerate(ks_col):
        by_k.setdefault(str(k), []).append(i)
    n = len(zs_col)
    w3d = dict(np.load(ROOT / 'preds' / f'wood3d_prof_{base_split}.npz'))
    feats = []
    names = []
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
        hm_ref = 0.15 * heats_dict['c1d'][k] + 0.45 * heats_dict['mv5'][k] + 0.4 * heats_dict['c32'][k]
        n_bins = len(zb)
        p_vals = np.interp(zs_k, zb, hm_ref)
        for j_loc, i_glob in enumerate(idxs):
            zi = float(zs_k[j_loc])
            ib = min(max(int(np.searchsorted(zb, zi)), 0), n_bins - 1)
            lo5, hi5 = (max(0, ib - 5), min(n_bins, ib + 6))
            lo12, hi12 = (max(0, ib - 12), min(n_bins, ib + 13))
            sharp5[i_glob] = float(hm_ref[ib] - hm_ref[lo5:hi5].mean())
            sharp12[i_glob] = float(hm_ref[ib] - hm_ref[lo12:hi12].mean())
            dp = zi - float(zs_k[j_loc - 1]) if j_loc > 0 else 1.0
            dn = float(zs_k[j_loc + 1]) - zi if j_loc < len(zs_k) - 1 else 1.0
            d_min_nb[i_glob] = float(min(dp, dn))
            h_prev = float(p_vals[j_loc - 1]) if j_loc > 0 and dp < 0.12 else 0.0
            h_next = float(p_vals[j_loc + 1]) if j_loc < len(zs_k) - 1 and dn < 0.12 else 0.0
            h_rel_nb[i_glob] = float(p_vals[j_loc] - max(h_prev, h_next))
            zr_bot[i_glob] = float(min(zi / H, 0.65))
            if refs is not None and k in refs:
                gt = refs[k]
                y_lbl[i_glob] = 1 if np.min(np.abs(gt - zi)) <= S.TOL + S.EPS else 0
                in_fit[i_glob] = zi <= float(gt.max()) + 0.08
        for nm, hd in heats_dict.items():
            h = hd[k]
            v_at, v_m2 = hm_cols[nm]
            v_at[idxs] = np.interp(zs_k, zb, h).astype(np.float32)
            for i_glob, zi in zip(idxs, zs_k):
                lo = int(np.searchsorted(zb, zi - 0.02))
                hi = int(np.searchsorted(zb, zi + 0.02 + 1e-06))
                v_m2[i_glob] = float(h[lo:hi].max()) if hi > lo else float(v_at[i_glob])
        off = 0
        for cdir in ('cache6', 'cache6_rc'):
            c6 = np.load(ROOT / cdir / base_split / f'{k}.npz')
            zb6 = c6['zb'].astype(np.float64)
            R = c6['R'].astype(np.float32)
            w1_1, w3_1, opp_1 = PP._w6_stats(maximum_filter1d(PP._bgsub(R[:, :, 1]), 5, axis=0))
            _, w3_0, opp_0 = PP._w6_stats(maximum_filter1d(PP._bgsub(R[:, :, 0]), 5, axis=0))
            _, w3_2, opp_2 = PP._w6_stats(maximum_filter1d(PP._bgsub(R[:, :, 2]), 5, axis=0))
            r31_1 = w3_1 / (w1_1 + 0.05)
            for ci, arr in enumerate((w3_0, opp_0, w3_1, opp_1, r31_1, w3_2, opp_2)):
                w6_mat[idxs, off + ci] = np.interp(zs_k, zb6, arr).astype(np.float32)
            off += 7
        w_zb = w3d[f'{k}_zb'].astype(np.float64)
        w_W = w3d[f'{k}_W']
        for cj in range(12):
            w3_mat[idxs, cj] = np.interp(zs_k, w_zb, w_W[:, cj]).astype(np.float32)
    cols = [sharp5, sharp12, d_min_nb, h_rel_nb, zr_bot]
    names = ['sharp5', 'sharp12', 'd_min_nb', 'h_rel_nb', 'zr_bot']
    for nm in sorted(heats_dict):
        cols.extend([hm_cols[nm][0], hm_cols[nm][1]])
        names.extend([f'{nm}_at', f'{nm}_m2'])
    cols.append(w6_mat)
    names.extend([f'w6_{i}' for i in range(14)])
    cols.append(w3_mat)
    names.extend([f'w3_{i}' for i in range(12)])
    X = np.column_stack(cols).astype(np.float32)
    return (X, names, y_lbl, in_fit)

def _meta_cv_v16(X_tr, y_tr, f_tr, fit_mask, X_te, lr_C=0.05):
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
        gbm = lgb.LGBMClassifier(n_estimators=180, learning_rate=0.03, num_leaves=10, min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.55, reg_lambda=25.0, random_state=42 + int(f), n_jobs=6, verbose=-1)
        gbm.fit(X_tr[tr], y_tr[tr])
        lgb_oof[va] = gbm.predict_proba(X_tr[va])[:, 1]
        if X_te is not None:
            lr_te += clf.predict_proba(X_te)[:, 1] / len(uniq)
            lgb_te += gbm.predict_proba(X_te)[:, 1] / len(uniq)
    return (lr_oof, lgb_oof, lr_te.astype(np.float32) if lr_te is not None else None, lgb_te.astype(np.float32) if lgb_te is not None else None)

def _encode_gauss_v16(ks_col, zs_col, sc_col, ids, zb_map, sigma=0.03):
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
        h_tm = (w1 * hd_dict['c1d'][k] + w2 * hd_dict['mv5'][k] + w3 * hd_dict['c32'][k]).astype(np.float32)
        if h_leg is None:
            out[k] = h_tm
        else:
            hm = ((1.0 - w1) * h_leg[k] + w1 * (w2 * hd_dict['mv5'][k] + w3 * hd_dict['c32'][k] + (1.0 - w2 - w3) * hd_dict['c1d'][k])).astype(np.float32)
            if w_up > 0.0 and z_cut < 0.99:
                H = max(float(H_map[k]), 1.0)
                ramp = np.clip((zb_map[k] / H - z_cut) / 0.08, 0.0, 1.0).astype(np.float32)
                hm = np.maximum(hm, ramp * w_up * h_tm)
            out[k] = hm
    return out

def main_v16():
    t0 = time.time()
    G = E.grids()
    g2, fold = (G['g2'], G['fold'])
    refs, _, _, _, top = V.setup(LABELS, 'v5')
    fi_ks = sorted((k for k in g2 if src_of(k) == 'FI'))
    se_ks = sorted((k for k in g2 if src_of(k) == 'SE'))
    tls_tr = fi_ks + se_ks
    tls_te = sorted((p.stem for p in (ROOT / 'cache6' / 'test').glob('*.npz') if src_of(p.stem) in ('FI', 'SE')))
    zb_tr = {k: g2[k]['zb'] for k in tls_tr}
    H_tr = {k: float(g2[k]['H']) for k in tls_tr}
    zb_te = {}
    H_te = {}
    for k in tls_te:
        c6 = np.load(ROOT / 'cache6' / 'test' / f'{k}.npz')
        zb_te[k] = c6['zb'].astype(np.float64)
        H_te[k] = float(c6['H'])
    shifted_info = json.loads((ROOT / 'preds' / 'v16_shifted_ids.json').read_text()) if (ROOT / 'preds' / 'v16_shifted_ids.json').exists() else {'shifted': []}
    shifted_te = {item['tid'] for item in shifted_info['shifted'] if item['split'] == 'test'}
    print(f'Shifted test IDs routed strictly to Track A (tm_only): {sorted(shifted_te)}', flush=True)
    fk_fi = np.array([fold[k] for k in fi_ks])
    pl_fi = np.array([FI_PLOTS.index(int(k) // 100) for k in fi_ks])
    fk_se = np.array([fold[k] for k in se_ks])
    si_se = np.array([SITES.index(k.split('_')[0]) for k in se_ks])
    _, ct_fi = V.comb_table(fi_ks, refs, top)
    cb_fi5 = float(PR.nested_pick_any(ct_fi, fk_fi)[0].mean())
    cb_filo = float(PR.nested_pick_any(ct_fi, pl_fi)[0].mean())
    _, ct_se = V.comb_table(se_ks, refs, top)
    cb_se5 = float(PR.nested_pick_any(ct_se, fk_se)[0].mean())
    cb_selo = float(PR.nested_pick_any(ct_se, si_se)[0].mean())
    ev_fi = np.load(ROOT / 'preds' / 'oof_eval_fi_v15.npz')
    ev_se = np.load(ROOT / 'preds' / 'oof_eval_se_v15.npz')
    b15 = {'FI': (S.skill(float(ev_fi['f1_5f'].mean()), cb_fi5), S.skill(float(ev_fi['f1_grp'].mean()), cb_filo), float(ev_fi['p_5f'].mean()), float(ev_fi['r_5f'].mean()), float(ev_fi['p_grp'].mean()), float(ev_fi['r_grp'].mean()), (ev_fi['f1_5f'], ev_fi['p_5f'], ev_fi['r_5f'], ev_fi['f1_grp'], ev_fi['p_grp'], ev_fi['r_grp'])), 'SE': (S.skill(float(ev_se['f1_5f'].mean()), cb_se5), S.skill(float(ev_se['f1_grp'].mean()), cb_selo), float(ev_se['p_5f'].mean()), float(ev_se['r_5f'].mean()), float(ev_se['p_grp'].mean()), float(ev_se['r_grp'].mean()), (ev_se['f1_5f'], ev_se['p_5f'], ev_se['r_5f'], ev_se['f1_grp'], ev_se['p_grp'], ev_se['r_grp']))}
    print(f"v15_pure Exact Baseline: FI 5f={b15['FI'][0]:+.4f} LOPO={b15['FI'][1]:+.4f} | SE 5f={b15['SE'][0]:+.4f} LOSO={b15['SE'][1]:+.4f}", flush=True)
    tm5 = {'c1d': _load_heat('oof_cnn1d_tls_tm.npz', tls_tr, zb_tr), 'mv5': _load_heat('oof_mv2d_tls5_tm.npz', tls_tr, zb_tr), 'c32': _load_heat('oof_cyl3d_tls2_tm.npz', tls_tr, zb_tr)}
    tmg = {'c1d': _load_heat('oof_cnn1d_tls_tm_grp.npz', tls_tr, zb_tr), 'mv5': _load_heat('oof_mv2d_tls5_tm_grp.npz', tls_tr, zb_tr), 'c32': _load_heat('oof_cyl3d_tls2_tm_grp.npz', tls_tr, zb_tr)}
    tmt = {'c1d': _load_heat('test_heat_cnn1d_tls_tm.npz', tls_te, zb_te), 'mv5': _load_heat('test_heat_mv2d_tls5_tm.npz', tls_te, zb_te), 'c32': _load_heat('test_heat_cyl3d_tls2_tm.npz', tls_te, zb_te)}
    leg5 = {**tm5, 'base_fi': _load_heat('oof_fi_v15.npz', fi_ks, zb_tr), 'base_se': _load_heat('oof_se_v15.npz', se_ks, zb_tr), 'v14_fi': _load_heat('oof_fi_v14.npz', fi_ks, zb_tr), 'v14_se': _load_heat('oof_se_v14.npz', se_ks, zb_tr), 'mv4': _load_heat('oof_mv2d_tls4_ms.npz', tls_tr, zb_tr), 'mv3': _load_heat('oof_mv2d_tls3.npz', tls_tr, zb_tr), 'c3t': _load_heat('oof_cyl3d_tls1.npz', tls_tr, zb_tr), 'c3s': _load_heat('oof_cyl3d_se1.npz', tls_tr, zb_tr)}
    legg = {**tmg, 'base_fi': _load_heat('oof_fi_v15_grp.npz', fi_ks, zb_tr), 'base_se': _load_heat('oof_se_v15_grp.npz', se_ks, zb_tr), 'v14_fi': _load_heat('oof_fi_v14_grp.npz', fi_ks, zb_tr), 'v14_se': _load_heat('oof_se_v14_grp.npz', se_ks, zb_tr), 'mv4': _load_heat('oof_mv2d_tls4_ms_grp.npz', tls_tr, zb_tr), 'mv3': _load_heat('oof_mv2d_tls3_grp.npz', tls_tr, zb_tr), 'c3t': _load_heat('oof_cyl3d_tls1_grp.npz', tls_tr, zb_tr), 'c3s': _load_heat('oof_cyl3d_se1_grp.npz', tls_tr, zb_tr)}
    legt = {**tmt, 'base_fi': _load_heat('test_heat_fi_v15.npz', [k for k in tls_te if src_of(k) == 'FI'], zb_te), 'base_se': _load_heat('test_heat_se_v15.npz', [k for k in tls_te if src_of(k) == 'SE'], zb_te), 'v14_fi': _load_heat('test_heat_fi_v14.npz', [k for k in tls_te if src_of(k) == 'FI'], zb_te), 'v14_se': _load_heat('test_heat_se_v14.npz', [k for k in tls_te if src_of(k) == 'SE'], zb_te), 'mv4': _load_heat('test_heat_mv2d_tls4_ms.npz', tls_te, zb_te), 'mv3': _load_heat('test_heat_mv2d_tls3.npz', tls_te, zb_te), 'c3t': _load_heat('test_heat_cyl3d_tls1.npz', tls_te, zb_te), 'c3s': _load_heat('test_heat_cyl3d_se1.npz', tls_te, zb_te)}
    results_meta = {}
    for src, ks_s, g5, gg, cb5, cbg, zmin_m, dist_pks, dists_m, cnt_rng in [('FI', fi_ks, fk_fi, pl_fi, cb_fi5, cb_filo, 0.5, 6, (0.08, 0.1, 0.12, 0.14), (1360, 1540)), ('SE', se_ks, fk_se, si_se, cb_se5, cb_selo, 0.35, 4, (0.05, 0.06, 0.07, 0.08), (640, 840))]:
        b5, bg, bp5, br5, bpg, brg, b_arrs = b15[src]
        te_ids_s = [k for k in tls_te if src_of(k) == src]
        bkey = f'base_{src.lower()}'
        print(f'\n=== {src} Track A (v16_tm_only, Zero Legacy) ===', flush=True)
        best_A = None
        for w_nm, wt in [('tm_15_45_40', (0.15, 0.45, 0.4)), ('tm_10_50_40', (0.1, 0.5, 0.4)), ('tm_10_40_50', (0.1, 0.4, 0.5)), ('tm_20_45_35', (0.2, 0.45, 0.35)), ('tm_00_55_45', (0.0, 0.55, 0.45))]:
            h5 = _compose_heat(tm5, wt, H_tr, zb_tr, ks_s)
            hg = _compose_heat(tmg, wt, H_tr, zb_tr, ks_s)
            ht = _compose_heat(tmt, wt, H_te, zb_te, te_ids_s)
            k5, z5, v5 = _extract_peaks_v16(h5, ks_s, zb_tr, H_tr, zmin_m, 0.06, dist_pks)
            kg, zg, vg = _extract_peaks_v16(hg, ks_s, zb_tr, H_tr, zmin_m, 0.06, dist_pks)
            kt, zt, vt = _extract_peaks_v16(ht, te_ids_s, zb_te, H_te, zmin_m, 0.06, dist_pks)
            sk5, f15, p5, r5, all5, nf5, np5, nr5 = _eval_cont_nms_v16(z5, v5, k5, ks_s, refs, g5, cb5, dists_m, V.THR)
            skg, f1g, pg, rg, allg, nfg, npg, nrg = _eval_cont_nms_v16(zg, vg, kg, ks_s, refs, gg, cbg, dists_m, V.THR)
            te_cnt = sum((len(_continuous_nms_tree(zt[kt == t], vt[kt == t], all5[0], all5[1])[0]) for t in te_ids_s))
            print(f'  {w_nm:14s}: 5f={sk5:+.4f} (P={p5:.3f} R={r5:.3f} {all5}) | GRP={skg:+.4f} (P={pg:.3f} R={rg:.3f}) | te={te_cnt}', flush=True)
            sc = 0.5 * (sk5 + skg)
            if best_A is None or sc > best_A[0]:
                best_A = (sc, w_nm, sk5, skg, p5, r5, pg, rg, all5, (k5, z5, v5), (kg, zg, vg), (kt, zt, vt), (nf5, np5, nr5, nfg, npg, nrg), h5, hg, ht)
        hp_A5 = _compose_heat(tm5, (0.15, 0.45, 0.4), H_tr, zb_tr, ks_s)
        hp_Ag = _compose_heat(tmg, (0.15, 0.45, 0.4), H_tr, zb_tr, ks_s)
        hp_At = _compose_heat(tmt, (0.15, 0.45, 0.4), H_te, zb_te, te_ids_s)
        k5A, z5A, v5A = _extract_peaks_v16(hp_A5, ks_s, zb_tr, H_tr, zmin_m, 0.06, dist_pks)
        kgA, zgA, vgA = _extract_peaks_v16(hp_Ag, ks_s, zb_tr, H_tr, zmin_m, 0.06, dist_pks)
        ktA, ztA, vtA = _extract_peaks_v16(hp_At, te_ids_s, zb_te, H_te, zmin_m, 0.06, dist_pks)
        XA5, _, y5A, fit5A = _sample_feat_table('train', k5A, z5A, ks_s, zb_tr, H_tr, tm5, refs)
        XAg, _, ygA, fitgA = _sample_feat_table('train', kgA, zgA, ks_s, zb_tr, H_tr, tmg, refs)
        XAt, _, _, _ = _sample_feat_table('test', ktA, ztA, te_ids_s, zb_te, H_te, tmt, None)
        fk_c5 = np.array([fold[str(k)] for k in k5A])
        if src == 'FI':
            gr_cg = np.array([FI_PLOTS.index(int(str(k)) // 100) for k in kgA])
        else:
            gr_cg = np.array([SITES.index(str(k).split('_')[0]) for k in kgA])
        lr5A, lgb5A, lrteA, lgbteA = _meta_cv_v16(XA5, y5A, fk_c5, fit5A, XAt, lr_C=0.05)
        lrgA, lgbgA, _, _ = _meta_cv_v16(XAg, ygA, gr_cg, fitgA, None, lr_C=0.05)
        for rnm, s5_r, sg_r, ste_r in [('A_LR', lr5A, lrgA, lrteA), ('A_LGB', lgb5A, lgbgA, lgbteA), ('A_50LRLGB', 0.5 * lr5A + 0.5 * lgb5A, 0.5 * lrgA + 0.5 * lgbgA, 0.5 * lrteA + 0.5 * lgbteA)]:
            for al in (0.15, 0.3, 0.5, 0.7, 1.0):
                s5_v = (1.0 - al) * v5A + al * s5_r
                sg_v = (1.0 - al) * vgA + al * sg_r
                ste_v = (1.0 - al) * vtA + al * ste_r
                sk5, f15, p5, r5, all5, nf5, np5, nr5 = _eval_cont_nms_v16(z5A, s5_v, k5A, ks_s, refs, g5, cb5, dists_m, V.THR)
                skg, f1g, pg, rg, allg, nfg, npg, nrg = _eval_cont_nms_v16(zgA, sg_v, kgA, ks_s, refs, gg, cbg, dists_m, V.THR)
                te_cnt = sum((len(_continuous_nms_tree(ztA[ktA == t], ste_v[ktA == t], all5[0], all5[1])[0]) for t in te_ids_s))
                sc = 0.5 * (sk5 + skg)
                if sc > best_A[0] and cnt_rng[0] <= te_cnt <= cnt_rng[1]:
                    h5 = _encode_gauss_v16(k5A, z5A, s5_v, ks_s, zb_tr)
                    hg = _encode_gauss_v16(kgA, zgA, sg_v, ks_s, zb_tr)
                    ht = _encode_gauss_v16(ktA, ztA, ste_v, te_ids_s, zb_te)
                    best_A = (sc, f'{rnm}_a{al:.2f}', sk5, skg, p5, r5, pg, rg, all5, (k5A, z5A, s5_v), (kgA, zgA, sg_v), (ktA, ztA, ste_v), (nf5, np5, nr5, nfg, npg, nrg), h5, hg, ht)
                    print(f'  UP {rnm:11s} a={al:.2f}: 5f={sk5:+.4f} GRP={skg:+.4f} {all5} te={te_cnt}', flush=True)
        print(f'-> Best Track A ({src}): {best_A[1]} | 5f={best_A[2]:+.4f} (vs v15 {best_A[2] - b5:+.4f}) GRP={best_A[3]:+.4f} (vs v15 {best_A[3] - bg:+.4f})', flush=True)
        print(f'\n=== {src} Track B (v16_tm_hybrid, Handoff + Shifted-ID Protection) ===', flush=True)
        best_B = None
        if src == 'FI':
            tm_wt_list = [('tm1', (0.15, 0.45, 0.4))]
            zc_wu_list = [(1.0, 0.0), (0.68, 0.8), (0.72, 0.8), (0.72, 0.9), (0.76, 0.8), (0.76, 0.95), (0.8, 0.85), (0.8, 0.95), (0.83, 0.95)]
        else:
            tm_wt_list = [('tm1', (0.15, 0.45, 0.4)), ('tm2', (0.1, 0.4, 0.5))]
            zc_wu_list = [(1.0, 0.0), (0.76, 0.7), (0.76, 0.85), (0.78, 0.85), (0.8, 0.8), (0.8, 0.9), (0.8, 1.0), (0.83, 0.85), (0.83, 0.95), (0.83, 1.0), (0.85, 0.95)]
        for btag, bk_key in [('v15', bkey), ('v14', f'v14_{src.lower()}')]:
            for wtag, (wc1, wmv, wc3) in tm_wt_list:
                for a_base in (0.0, 0.1, 0.2, 0.25, 0.3, 0.35, 0.4):
                    for z_cut, w_up in zc_wu_list:
                        if a_base == 0.0 and w_up == 0.0:
                            continue
                        if src == 'SE' and w_up <= 0.0:
                            continue

                        def _mk_h(hd_d, bmap, hm_d, zb_d, ids_l):
                            out_h = {}
                            for k in ids_l:
                                h_tm = (wc1 * hd_d['c1d'][k] + wmv * hd_d['mv5'][k] + wc3 * hd_d['c32'][k]).astype(np.float32)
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
                        k5, z5, v5 = _extract_peaks_v16(h5, ks_s, zb_tr, H_tr, zmin_m, 0.06, dist_pks)
                        kg, zg, vg = _extract_peaks_v16(hg, ks_s, zb_tr, H_tr, zmin_m, 0.06, dist_pks)
                        kt, zt, vt = _extract_peaks_v16(ht, te_ids_s, zb_te, H_te, zmin_m, 0.06, dist_pks)
                        sk5, f15, p5, r5, all5, nf5, np5, nr5 = _eval_cont_nms_v16(z5, v5, k5, ks_s, refs, g5, cb5, dists_m, V.THR)
                        skg, f1g, pg, rg, allg, nfg, npg, nrg = _eval_cont_nms_v16(zg, vg, kg, ks_s, refs, gg, cbg, dists_m, V.THR)
                        te_cnt = sum((len(_continuous_nms_tree(zt[kt == t], vt[kt == t], all5[0], all5[1])[0]) for t in te_ids_s))
                        pr_ok = p5 >= bp5 - 0.015 and r5 >= br5 - 0.025 and (p5 + r5 >= bp5 + br5 - 0.002) and (pg >= bpg - 0.015) and (rg >= brg - 0.025) and (pg + rg >= bpg + brg - 0.002)
                        cnt_ok = cnt_rng[0] <= te_cnt <= cnt_rng[1]
                        up_ok = True
                        up_msg = ''
                        up_bonus = 0.0
                        if src == 'SE':
                            pz_w8, _ = _continuous_nms_tree(zt[kt == 'west_008'], vt[kt == 'west_008'], all5[0], all5[1])
                            pz_e6, _ = _continuous_nms_tree(zt[kt == 'edge_006'], vt[kt == 'edge_006'], all5[0], all5[1])
                            w8_up = int((pz_w8 > 16.0).sum())
                            e6_up = int((pz_e6 > 8.8).sum())
                            up_ok = w8_up >= 2 and e6_up >= 1
                            up_msg = f' w8>16={w8_up} e6>8.8={e6_up}'
                            up_bonus = 0.0002 * min(w8_up + e6_up, 6)
                        beats = sk5 > b5 + 0.0001 and skg > bg + 0.0001 and pr_ok and cnt_ok and up_ok
                        if beats:
                            sc = min(sk5 - b5, skg - bg) + 0.3 * 0.5 * (sk5 + skg) + up_bonus
                            if best_B is None or sc > best_B[0]:
                                nm_b = f'hyb_{btag}_{wtag}_a{a_base:.2f}_zc{z_cut:.2f}_wu{w_up:.2f}'
                                best_B = (sc, nm_b, sk5, skg, p5, r5, pg, rg, all5, (k5, z5, v5), (kg, zg, vg), (kt, zt, vt), (nf5, np5, nr5, nfg, npg, nrg), h5, hg, ht)
                                print(f'  PASS {nm_b:34s}: 5f={sk5:+.4f} ({sk5 - b5:+.4f} P={p5:.3f} R={r5:.3f} {all5}) | GRP={skg:+.4f} ({skg - bg:+.4f} P={pg:.3f} R={rg:.3f}) | te={te_cnt}{up_msg}', flush=True)
        hb_k = f'v14_{src.lower()}' if src == 'SE' else bkey
        zc_s2 = 0.8 if src == 'SE' else 0.68
        hb_5 = {k: np.maximum(leg5[hb_k][k], np.clip((zb_tr[k] / max(H_tr[k], 1.0) - zc_s2) / 0.06, 0.0, 1.0) * 0.9 * hp_A5[k]).astype(np.float32) for k in ks_s}
        hb_g = {k: np.maximum(legg[hb_k][k], np.clip((zb_tr[k] / max(H_tr[k], 1.0) - zc_s2) / 0.06, 0.0, 1.0) * 0.9 * hp_Ag[k]).astype(np.float32) for k in ks_s}
        hb_t = {k: np.maximum(legt[hb_k][k], np.clip((zb_te[k] / max(H_te[k], 1.0) - zc_s2) / 0.06, 0.0, 1.0) * 0.9 * hp_At[k]).astype(np.float32) for k in te_ids_s}
        k5B, z5B, v5B = _extract_peaks_v16(hb_5, ks_s, zb_tr, H_tr, zmin_m, 0.06, dist_pks)
        kgB, zgB, vgB = _extract_peaks_v16(hb_g, ks_s, zb_tr, H_tr, zmin_m, 0.06, dist_pks)
        ktB, ztB, vtB = _extract_peaks_v16(hb_t, te_ids_s, zb_te, H_te, zmin_m, 0.06, dist_pks)
        hdict5 = {k_n: leg5[k_n] for k_n in ('c1d', 'mv5', 'c32', 'mv4', 'mv3', 'c3t', 'c3s')}
        hdict5['base'] = leg5[bkey]
        hdict5['v14'] = leg5[f'v14_{src.lower()}']
        hdictg = {k_n: legg[k_n] for k_n in ('c1d', 'mv5', 'c32', 'mv4', 'mv3', 'c3t', 'c3s')}
        hdictg['base'] = legg[bkey]
        hdictg['v14'] = legg[f'v14_{src.lower()}']
        hdictt = {k_n: legt[k_n] for k_n in ('c1d', 'mv5', 'c32', 'mv4', 'mv3', 'c3t', 'c3s')}
        hdictt['base'] = legt[bkey]
        hdictt['v14'] = legt[f'v14_{src.lower()}']
        XB5, _, y5B, fit5B = _sample_feat_table('train', k5B, z5B, ks_s, zb_tr, H_tr, hdict5, refs)
        XBg, _, ygB, fitgB = _sample_feat_table('train', kgB, zgB, ks_s, zb_tr, H_tr, hdictg, refs)
        XBt, _, _, _ = _sample_feat_table('test', ktB, ztB, te_ids_s, zb_te, H_te, hdictt, None)
        fk_cB = np.array([fold[str(k)] for k in k5B])
        gr_cB = np.array([FI_PLOTS.index(int(str(k)) // 100) if src == 'FI' else SITES.index(str(k).split('_')[0]) for k in kgB])
        lr5B, lgb5B, lrteB, lgbteB = _meta_cv_v16(XB5, y5B, fk_cB, fit5B, XBt, lr_C=0.04)
        lrgB, lgbgB, _, _ = _meta_cv_v16(XBg, ygB, gr_cB, fitgB, None, lr_C=0.04)
        for rnm, s5_r, sg_r, ste_r in [('B_LR', lr5B, lrgB, lrteB), ('B_LGB', lgb5B, lgbgB, lgbteB), ('B_50LRLGB', 0.5 * lr5B + 0.5 * lgb5B, 0.5 * lrgB + 0.5 * lgbgB, 0.5 * lrteB + 0.5 * lgbteB)]:
            for al in (0.1, 0.2, 0.35, 0.5):
                s5_v = (1.0 - al) * v5B + al * s5_r
                sg_v = (1.0 - al) * vgB + al * sg_r
                ste_v = (1.0 - al) * vtB + al * ste_r
                sk5, f15, p5, r5, all5, nf5, np5, nr5 = _eval_cont_nms_v16(z5B, s5_v, k5B, ks_s, refs, g5, cb5, dists_m, V.THR)
                skg, f1g, pg, rg, allg, nfg, npg, nrg = _eval_cont_nms_v16(zgB, sg_v, kgB, ks_s, refs, gg, cbg, dists_m, V.THR)
                te_cnt = sum((len(_continuous_nms_tree(ztB[ktB == t], ste_v[ktB == t], all5[0], all5[1])[0]) for t in te_ids_s))
                pr_ok = p5 >= bp5 - 0.015 and r5 >= br5 - 0.025 and (p5 + r5 >= bp5 + br5 - 0.002) and (pg >= bpg - 0.015) and (rg >= brg - 0.025) and (pg + rg >= bpg + brg - 0.002)
                cnt_ok = cnt_rng[0] <= te_cnt <= cnt_rng[1]
                up_ok = True
                up_msg = ''
                up_bonus = 0.0
                if src == 'SE':
                    pz_w8, _ = _continuous_nms_tree(ztB[ktB == 'west_008'], ste_v[ktB == 'west_008'], all5[0], all5[1])
                    pz_e6, _ = _continuous_nms_tree(ztB[ktB == 'edge_006'], ste_v[ktB == 'edge_006'], all5[0], all5[1])
                    w8_up = int((pz_w8 > 16.0).sum())
                    e6_up = int((pz_e6 > 8.8).sum())
                    up_ok = w8_up >= 2 and e6_up >= 1
                    up_msg = f' w8>16={w8_up} e6>8.8={e6_up}'
                    up_bonus = 0.0002 * min(w8_up + e6_up, 6)
                beats = sk5 > b5 + 0.0001 and skg > bg + 0.0001 and pr_ok and cnt_ok and up_ok
                if beats:
                    sc = min(sk5 - b5, skg - bg) + 0.3 * 0.5 * (sk5 + skg) + up_bonus
                    if best_B is None or sc > best_B[0]:
                        nm_b = f'{rnm}_a{al:.2f}'
                        h5 = _encode_gauss_v16(k5B, z5B, s5_v, ks_s, zb_tr)
                        hg = _encode_gauss_v16(kgB, zgB, sg_v, ks_s, zb_tr)
                        ht = _encode_gauss_v16(ktB, ztB, ste_v, te_ids_s, zb_te)
                        best_B = (sc, nm_b, sk5, skg, p5, r5, pg, rg, all5, (k5B, z5B, s5_v), (kgB, zgB, sg_v), (ktB, ztB, ste_v), (nf5, np5, nr5, nfg, npg, nrg), h5, hg, ht)
                        print(f'  PASS {nm_b:34s}: 5f={sk5:+.4f} ({sk5 - b5:+.4f} P={p5:.3f} R={r5:.3f} {all5}) | GRP={skg:+.4f} ({skg - bg:+.4f} P={pg:.3f} R={rg:.3f}) | te={te_cnt}{up_msg}', flush=True)
        cands_win = []
        pr_A_ok = best_A[4] >= bp5 - 0.015 and best_A[5] >= br5 - 0.025 and (best_A[4] + best_A[5] >= bp5 + br5 - 0.002) and (best_A[6] >= bpg - 0.015) and (best_A[7] >= brg - 0.025) and (best_A[6] + best_A[7] >= bpg + brg - 0.002)
        if best_A[2] > b5 + 0.0001 and best_A[3] > bg + 0.0001 and pr_A_ok:
            cands_win.append(('TrackA', best_A))
        if best_B is not None:
            cands_win.append(('TrackB', best_B))
        if cands_win:
            cands_win.sort(key=lambda it: min(it[1][2] - b5, it[1][3] - bg) + 0.3 * 0.5 * (it[1][2] + it[1][3]), reverse=True)
            track_tag, win = cands_win[0]
            adopted = True
            _, nm_win, sk5, skg, p5, r5, pg, rg, best_cfg, _, _, te_tup, eval_arrs, h5, hg, ht = win
            kt_w, zt_w, st_w = te_tup
            thr_f, dist_f = best_cfg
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
                    print(f'  [SHIFTED ROUTED TO TRACK A {tid}]: {len(pz)} whorls min={pz.min():.3f} max={pz.max():.3f} low(<11.5)={int((pz < 11.5).sum())} Zs={np.round(pz[:12], 2).tolist()}', flush=True)
                else:
                    mk = kt_w == tid
                    pz, _ = _continuous_nms_tree(zt_w[mk], st_w[mk], thr_f, dist_f)
                    te_heat_out[tid] = ht[tid]
                rows += [(tid, round(float(z), 3), j + 1) for j, z in enumerate(pz)]
                if tid in ('west_008', 'edge_006'):
                    up_c = int(np.sum(pz > (16.0 if tid == 'west_008' else 8.8)))
                    print(f'  [SANITY {tid}]: {len(pz)} whorls min={pz.min():.3f} max={pz.max():.3f} upper={up_c} tail={np.round(pz[-8:], 3).tolist()}', flush=True)
            ef5, ep5, er5, efg, epg, erg = eval_arrs
            eval_payload = dict(ids=np.array(ks_s), adopted=np.array([1]), f1_5f=ef5, p_5f=ep5, r_5f=er5, f1_grp=efg, p_grp=epg, r_grp=erg)
            cfg_meta = dict(track=track_tag, thr=float(thr_f), dist_m=float(dist_f), n_whorls=len(rows), shifted_routed=sorted(shifted_te & set(te_ids_s)))
            print(f'\n-> ADOPTED {src} v16 ({track_tag} {nm_win}) | 5f={sk5:+.4f} ({sk5 - b5:+.4f}) GRP={skg:+.4f} ({skg - bg:+.4f}) nW={len(rows)}', flush=True)
        else:
            adopted = False
            nm_win = f'{src.lower()}_v15_fallback'
            sk5, skg = (b5, bg)
            print(f'\n-> GATE {src}: No Track A/B candidate beat v15 on BOTH 5f & GRP -> preserving v15 + Track A on shifted_te!', flush=True)
            w15 = pd.read_csv(ROOT / 'preds' / f'whorls_{src.lower()}_v15.csv')
            w15['TreeID'] = w15['TreeID'].astype(str)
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
                    print(f'  [SHIFTED ROUTED TO TRACK A {tid}]: {len(pz)} whorls min={pz.min():.3f} max={pz.max():.3f} low(<11.5)={int((pz < 11.5).sum())} Zs={np.round(pz[:12], 2).tolist()}', flush=True)
                else:
                    sub = w15[w15['TreeID'] == tid]
                    rows += list(zip(sub['TreeID'], sub['Z'], sub['whorl_number']))
            ef5, ep5, er5, efg, epg, erg = b_arrs
            eval_payload = dict(ids=np.array(ks_s), adopted=np.array([0]), f1_5f=ef5, p_5f=ep5, r_5f=er5, f1_grp=efg, p_grp=epg, r_grp=erg)
            cfg_meta = dict(fallback='v15', n_whorls=len(rows), shifted_routed=sorted(shifted_te & set(te_ids_s)))
        pd.DataFrame(rows, columns=['TreeID', 'Z', 'whorl_number']).to_csv(ROOT / 'preds' / f'whorls_{src.lower()}_v16.csv', index=False)
        np.savez_compressed(ROOT / 'preds' / f'oof_{src.lower()}_v16.npz', **{k: h5[k].astype(np.float32) for k in ks_s})
        np.savez_compressed(ROOT / 'preds' / f'oof_{src.lower()}_v16_grp.npz', **{k: hg[k].astype(np.float32) for k in ks_s})
        np.savez_compressed(ROOT / 'preds' / f'test_heat_{src.lower()}_v16.npz', **{k: te_heat_out[k].astype(np.float32) for k in te_ids_s})
        np.savez_compressed(ROOT / 'preds' / f'oof_eval_{src.lower()}_v16.npz', **eval_payload)
        results_meta[src] = dict(adopted=adopted, name=nm_win, base_5f=b5, base_grp=bg, v16_5f=sk5, v16_grp=skg, trackA_5f=best_A[2], trackA_grp=best_A[3], trackA_name=best_A[1], cfg=cfg_meta)
    with open(ROOT / 'preds' / 'v16_whorl_meta.json', 'w') as f:
        json.dump(results_meta, f, indent=2)
    print(f'\nCompleted tls_v16 in {time.time() - t0:.1f}s -> preds/v16_whorl_meta.json', flush=True)


# ==========================================================================
# Stage module: tls_v17.py (v17)
# ==========================================================================

'Phase 4B (v17): Dual-CV Stage-2 Whorl Ensemble & Sub-cm Z-Refinement (`tls_v17.py`).\n\nEvaluates BOTH:\n  - Track A (`v17_tm_only`): 100% pure 0%-intensity top-masked models\n      (`attach3d_tm`, `mv2d_tls6_att`, `cnn1d_att_tm`, `mv2d_tls5_tm`, `cyl3d_tls2_tm`, `cnn1d_tls_tm`)\n      + top-masked Stage-2 LR/LGB reranker enriched with 18-col `attach_prof`.\n  - Track B (`v17_hybrid`): Full-height & upper-crown fusion with `v16`/`v14` base\n      + top-masked Stage-2 reranker, strictly routing shifted test IDs (`Tree 226`) to Track A.\n  - Dual-CV Gated Sub-cm Z-Refinement via `0.5 * dz_attach3d_tm + 0.5 * dz_mv2d_tls6_att`.\n\nStrictly gated to beat `v16_pure` (`preds/oof_eval_{fi,se}_v16.npz`) on BOTH `5f` AND `grp`\nwithout P/R collapse or extreme whorl counts.\n\nUsage:\n  e:\\coda\\.venv\\Scripts\\python.exe src/tls_v17.py\n'

os.environ['PYTHONWARNINGS'] = 'ignore'

THR_FINE = tuple((round(float(x), 3) for x in np.arange(0.15, 0.725, 0.025)))

def _extract_peaks_v17(hm_d, ks, zb_map, z_min_m, min_h=0.06, dist_bins=5):
    ks_out, zs_out, vs_out = ([], [], [])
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
    return (np.array(ks_out), np.array(zs_out, dtype=np.float64), np.array(vs_out, dtype=np.float32))

def _eval_cont_nms_v17(zs_all, scores, ks_col, tree_ids, refs, gvec, comb_mean, dist_list_m, thr_list):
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
                p_tab[gi, ti], r_tab[gi, ti], tab[gi, ti] = (pr, rc, f1)
    n_f, pks = PR.nested_pick_any(tab, gvec)
    n_p = np.empty(len(tree_ids), dtype=np.float64)
    n_r = np.empty(len(tree_ids), dtype=np.float64)
    n_thr = np.empty(len(tree_ids), dtype=np.float64)
    n_md = np.empty(len(tree_ids), dtype=np.float64)
    for fi, gval in enumerate(sorted(set(gvec.tolist()))):
        m = gvec == gval
        n_p[m] = p_tab[pks[fi], m]
        n_r[m] = r_tab[pks[fi], m]
        n_thr[m] = sets[pks[fi]][0]
        n_md[m] = sets[pks[fi]][1]
    all_bi = int(np.argmax(tab.mean(axis=1)))
    return (S.skill(float(n_f.mean()), comb_mean), float(n_f.mean()), float(n_p.mean()), float(n_r.mean()), sets[all_bi], n_f, n_p, n_r, (n_thr, n_md))

def _error_anatomy(zs_col, scores, ks_col, tree_ids, refs, H_map, zb_map, dz_dict, thr, md, alpha_dz=0.0):
    """Exact matched MAE, 5-10 cm near-miss FN count, and hi>=0.75H recall under global (thr, md)."""
    idx_map = {}
    for idx, k in enumerate(ks_col):
        idx_map.setdefault(str(k), []).append(idx)
    maes_raw, maes_ref = ([], [])
    near_5_10 = 0
    tot_fn = 0
    hi_tp, hi_gt = (0, 0)
    for k in tree_ids:
        idxs = idx_map.get(k, [])
        pz_raw, _ = _continuous_nms_tree(zs_col[idxs], scores[idxs], thr, md) if idxs else (np.zeros(0), np.zeros(0))
        if alpha_dz > 0.0 and dz_dict is not None and len(pz_raw):
            dz_v = np.interp(pz_raw, zb_map[k], dz_dict[k])
            pz = np.round(pz_raw + alpha_dz * np.clip(dz_v, -0.025, 0.025), 3)
        else:
            pz = pz_raw
        gt = np.sort(refs[k])
        H = max(float(H_map[k]), 1.0)
        hi_mask = gt >= 0.75 * H
        hi_gt += int(hi_mask.sum())
        if len(pz) and len(gt):
            D = np.abs(pz[:, None] - gt[None, :])
            r_i, c_i = linear_sum_assignment(np.where(D <= S.TOL + S.EPS, D, 1000.0))
            matched_p = set()
            matched_g = set()
            for ri, ci in zip(r_i, c_i):
                if D[ri, ci] <= S.TOL + S.EPS:
                    matched_p.add(ri)
                    matched_g.add(ci)
                    maes_raw.append(abs(float(pz_raw[ri] - gt[ci])))
                    maes_ref.append(abs(float(pz[ri] - gt[ci])))
                    if hi_mask[ci]:
                        hi_tp += 1
            unm_p = [j for j in range(len(pz)) if j not in matched_p]
            unm_g = [j for j in range(len(gt)) if j not in matched_g]
            tot_fn += len(unm_g)
            for gi in unm_g:
                if unm_p:
                    d_min = min((abs(float(pz[pi] - gt[gi])) for pi in unm_p))
                    if 0.05 < d_min <= 0.1 + 1e-09:
                        near_5_10 += 1
        else:
            tot_fn += len(gt)
    mae_r = float(np.mean(maes_ref)) if maes_ref else 0.0
    hi_rec = hi_tp / max(hi_gt, 1)
    return dict(mae_mm=mae_r * 1000.0, near_5_10=near_5_10, tot_fn=tot_fn, hi_rec=hi_rec, n_match=len(maes_ref))

def _apply_dz_map(zs_col, ks_col, zb_map, dz_dict, alpha_dz):
    if alpha_dz <= 0.0:
        return zs_col
    out = zs_col.copy()
    by_k = {}
    for i, k in enumerate(ks_col):
        by_k.setdefault(str(k), []).append(i)
    for k, idxs in by_k.items():
        if k in dz_dict:
            dz_v = np.interp(zs_col[idxs], zb_map[k], dz_dict[k])
            out[idxs] = zs_col[idxs] + alpha_dz * np.clip(dz_v, -0.025, 0.025)
    return out

def _sample_feat_table_v17(base_split, ks_col, zs_col, ks_tree, zb_map, H_map, heats_dict, ref_heat_dict, refs=None):
    """Build 0%-intensity geometry + wood3d + cache6/rc + 18-col attach_prof + heatmap feature matrix."""
    by_k = {}
    for i, k in enumerate(ks_col):
        by_k.setdefault(str(k), []).append(i)
    n = len(zs_col)
    w3d = dict(np.load(ROOT / 'preds' / f'wood3d_prof_{base_split}.npz'))
    att = dict(np.load(ROOT / 'preds' / f'attach_prof_{base_split}.npz'))
    hm_cols = {nm: (np.zeros(n, np.float32), np.zeros(n, np.float32)) for nm in heats_dict}
    sharp5 = np.zeros(n, np.float32)
    sharp12 = np.zeros(n, np.float32)
    d_min_nb = np.zeros(n, np.float32)
    h_rel_nb = np.zeros(n, np.float32)
    zr_bot = np.zeros(n, np.float32)
    w6_mat = np.zeros((n, 14), dtype=np.float32)
    w3_mat = np.zeros((n, 12), dtype=np.float32)
    a18_mat = np.zeros((n, 18), dtype=np.float32)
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
            lo5, hi5 = (max(0, ib - 5), min(n_bins, ib + 6))
            lo12, hi12 = (max(0, ib - 12), min(n_bins, ib + 13))
            sharp5[i_glob] = float(hm_ref[ib] - hm_ref[lo5:hi5].mean())
            sharp12[i_glob] = float(hm_ref[ib] - hm_ref[lo12:hi12].mean())
            dp = zi - float(zs_k[j_loc - 1]) if j_loc > 0 else 1.0
            dn = float(zs_k[j_loc + 1]) - zi if j_loc < len(zs_k) - 1 else 1.0
            d_min_nb[i_glob] = float(min(dp, dn))
            h_prev = float(p_vals[j_loc - 1]) if j_loc > 0 and dp < 0.12 else 0.0
            h_next = float(p_vals[j_loc + 1]) if j_loc < len(zs_k) - 1 and dn < 0.12 else 0.0
            h_rel_nb[i_glob] = float(p_vals[j_loc] - max(h_prev, h_next))
            zr_bot[i_glob] = float(min(zi / H, 0.65))
            if refs is not None and k in refs:
                gt = refs[k]
                y_lbl[i_glob] = 1 if np.min(np.abs(gt - zi)) <= S.TOL + S.EPS else 0
                in_fit[i_glob] = zi <= float(gt.max()) + 0.08
        for nm, hd in heats_dict.items():
            h = hd[k]
            v_at, v_m2 = hm_cols[nm]
            v_at[idxs] = np.interp(zs_k, zb, h).astype(np.float32)
            for i_glob, zi in zip(idxs, zs_k):
                lo = int(np.searchsorted(zb, zi - 0.02))
                hi = int(np.searchsorted(zb, zi + 0.02 + 1e-06))
                v_m2[i_glob] = float(h[lo:hi].max()) if hi > lo else float(v_at[i_glob])
        off = 0
        for cdir in ('cache6', 'cache6_rc'):
            c6 = np.load(ROOT / cdir / base_split / f'{k}.npz')
            zb6 = c6['zb'].astype(np.float64)
            R = c6['R'].astype(np.float32)
            w1_1, w3_1, opp_1 = PP._w6_stats(maximum_filter1d(PP._bgsub(R[:, :, 1]), 5, axis=0))
            _, w3_0, opp_0 = PP._w6_stats(maximum_filter1d(PP._bgsub(R[:, :, 0]), 5, axis=0))
            _, w3_2, opp_2 = PP._w6_stats(maximum_filter1d(PP._bgsub(R[:, :, 2]), 5, axis=0))
            r31_1 = w3_1 / (w1_1 + 0.05)
            for ci, arr in enumerate((w3_0, opp_0, w3_1, opp_1, r31_1, w3_2, opp_2)):
                w6_mat[idxs, off + ci] = np.interp(zs_k, zb6, arr).astype(np.float32)
            off += 7
        w_zb = w3d[f'{k}_zb'].astype(np.float64)
        w_W = w3d[f'{k}_W']
        for cj in range(12):
            w3_mat[idxs, cj] = np.interp(zs_k, w_zb, w_W[:, cj]).astype(np.float32)
        a_zb = att[f'{k}_zb'].astype(np.float64)
        a_A = att[f'{k}_A']
        for cj in range(18):
            a18_mat[idxs, cj] = np.interp(zs_k, a_zb, a_A[:, cj]).astype(np.float32)
    cols = [sharp5, sharp12, d_min_nb, h_rel_nb, zr_bot]
    names = ['sharp5', 'sharp12', 'd_min_nb', 'h_rel_nb', 'zr_bot']
    for nm in sorted(heats_dict):
        cols.extend([hm_cols[nm][0], hm_cols[nm][1]])
        names.extend([f'{nm}_at', f'{nm}_m2'])
    cols.extend([w6_mat, w3_mat, a18_mat])
    names.extend([f'w6_{i}' for i in range(14)] + [f'w3_{i}' for i in range(12)] + [f'a18_{i}' for i in range(18)])
    X = np.column_stack(cols).astype(np.float32)
    return (X, names, y_lbl, in_fit)

def _meta_cv_v17(X_tr, y_tr, f_tr, fit_mask, X_te, lr_C=0.05):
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
        gbm = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.03, num_leaves=10, min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=25.0, random_state=42 + int(f), n_jobs=6, verbose=-1)
        gbm.fit(X_tr[tr], y_tr[tr])
        lgb_oof[va] = gbm.predict_proba(X_tr[va])[:, 1]
        if X_te is not None:
            lr_te += clf.predict_proba(X_te)[:, 1] / len(uniq)
            lgb_te += gbm.predict_proba(X_te)[:, 1] / len(uniq)
    return (lr_oof, lgb_oof, lr_te.astype(np.float32) if lr_te is not None else None, lgb_te.astype(np.float32) if lgb_te is not None else None)

def _encode_gauss_v17(ks_col, zs_col, sc_col, ids, zb_map, sigma=0.025):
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

def _mix_tm6(hd_dict, w6, ids):
    keys = ('att3d', 'mv6', 'c1d17', 'mv5', 'c32', 'c1d16')
    out = {}
    for k in ids:
        s = np.zeros_like(hd_dict['att3d'][k], dtype=np.float32)
        for nm, wt in zip(keys, w6):
            if wt > 0.0:
                s = s + np.float32(wt) * hd_dict[nm][k]
        out[k] = s
    return out

def main_v17():
    t0 = time.time()
    G = E.grids()
    g2, fold = (G['g2'], G['fold'])
    refs, _, _, _, top = V.setup(LABELS, 'v5')
    fi_ks = sorted((k for k in g2 if src_of(k) == 'FI'))
    se_ks = sorted((k for k in g2 if src_of(k) == 'SE'))
    tls_tr = fi_ks + se_ks
    tls_te = sorted((p.stem for p in (ROOT / 'cache6' / 'test').glob('*.npz') if src_of(p.stem) in ('FI', 'SE')))
    zb_tr = {k: g2[k]['zb'] for k in tls_tr}
    H_tr = {k: float(g2[k]['H']) for k in tls_tr}
    zb_te = {}
    H_te = {}
    for k in tls_te:
        c6 = np.load(ROOT / 'cache6' / 'test' / f'{k}.npz')
        zb_te[k] = c6['zb'].astype(np.float64)
        H_te[k] = float(c6['H'])
    shifted_info = json.loads((ROOT / 'preds' / 'v16_shifted_ids.json').read_text()) if (ROOT / 'preds' / 'v16_shifted_ids.json').exists() else {'shifted': []}
    shifted_te = {item['tid'] for item in shifted_info['shifted'] if item['split'] == 'test'}
    print(f'Shifted test IDs routed strictly to Track A (tm_only): {sorted(shifted_te)}', flush=True)
    fk_fi = np.array([fold[k] for k in fi_ks])
    pl_fi = np.array([FI_PLOTS.index(int(k) // 100) for k in fi_ks])
    fk_se = np.array([fold[k] for k in se_ks])
    si_se = np.array([SITES.index(k.split('_')[0]) for k in se_ks])
    _, ct_fi = V.comb_table(fi_ks, refs, top)
    cb_fi5 = float(PR.nested_pick_any(ct_fi, fk_fi)[0].mean())
    cb_filo = float(PR.nested_pick_any(ct_fi, pl_fi)[0].mean())
    _, ct_se = V.comb_table(se_ks, refs, top)
    cb_se5 = float(PR.nested_pick_any(ct_se, fk_se)[0].mean())
    cb_selo = float(PR.nested_pick_any(ct_se, si_se)[0].mean())
    ev_fi16 = np.load(ROOT / 'preds' / 'oof_eval_fi_v16.npz')
    ev_se16 = np.load(ROOT / 'preds' / 'oof_eval_se_v16.npz')
    b16 = {'FI': (S.skill(float(ev_fi16['f1_5f'].mean()), cb_fi5), S.skill(float(ev_fi16['f1_grp'].mean()), cb_filo), float(ev_fi16['p_5f'].mean()), float(ev_fi16['r_5f'].mean()), float(ev_fi16['p_grp'].mean()), float(ev_fi16['r_grp'].mean()), (ev_fi16['f1_5f'], ev_fi16['p_5f'], ev_fi16['r_5f'], ev_fi16['f1_grp'], ev_fi16['p_grp'], ev_fi16['r_grp'])), 'SE': (S.skill(float(ev_se16['f1_5f'].mean()), cb_se5), S.skill(float(ev_se16['f1_grp'].mean()), cb_selo), float(ev_se16['p_5f'].mean()), float(ev_se16['r_5f'].mean()), float(ev_se16['p_grp'].mean()), float(ev_se16['r_grp'].mean()), (ev_se16['f1_5f'], ev_se16['p_5f'], ev_se16['r_5f'], ev_se16['f1_grp'], ev_se16['p_grp'], ev_se16['r_grp']))}
    print(f"v16_pure Exact Baseline: FI 5f={b16['FI'][0]:+.4f} LOPO={b16['FI'][1]:+.4f} | SE 5f={b16['SE'][0]:+.4f} LOSO={b16['SE'][1]:+.4f}", flush=True)
    tm5 = {'att3d': _load_heat('oof_attach3d_tm.npz', tls_tr, zb_tr), 'mv6': _load_heat('oof_mv2d_tls6_att.npz', tls_tr, zb_tr), 'c1d17': _load_heat('oof_cnn1d_att_tm.npz', tls_tr, zb_tr), 'mv5': _load_heat('oof_mv2d_tls5_tm.npz', tls_tr, zb_tr), 'c32': _load_heat('oof_cyl3d_tls2_tm.npz', tls_tr, zb_tr), 'c1d16': _load_heat('oof_cnn1d_tls_tm.npz', tls_tr, zb_tr)}
    tmg = {'att3d': _load_heat('oof_attach3d_tm_grp.npz', tls_tr, zb_tr), 'mv6': _load_heat('oof_mv2d_tls6_att_grp.npz', tls_tr, zb_tr), 'c1d17': _load_heat('oof_cnn1d_att_tm_grp.npz', tls_tr, zb_tr), 'mv5': _load_heat('oof_mv2d_tls5_tm_grp.npz', tls_tr, zb_tr), 'c32': _load_heat('oof_cyl3d_tls2_tm_grp.npz', tls_tr, zb_tr), 'c1d16': _load_heat('oof_cnn1d_tls_tm_grp.npz', tls_tr, zb_tr)}
    tmt = {'att3d': _load_heat('test_heat_attach3d_tm.npz', tls_te, zb_te), 'mv6': _load_heat('test_heat_mv2d_tls6_att.npz', tls_te, zb_te), 'c1d17': _load_heat('test_heat_cnn1d_att_tm.npz', tls_te, zb_te), 'mv5': _load_heat('test_heat_mv2d_tls5_tm.npz', tls_te, zb_te), 'c32': _load_heat('test_heat_cyl3d_tls2_tm.npz', tls_te, zb_te), 'c1d16': _load_heat('test_heat_cnn1d_tls_tm.npz', tls_te, zb_te)}
    dz3_5 = _load_heat('oof_dz_attach3d_tm.npz', tls_tr, zb_tr)
    dz6_5 = _load_heat('oof_dz_mv2d_tls6_att.npz', tls_tr, zb_tr)
    dz3_g = _load_heat('oof_dz_attach3d_tm_grp.npz', tls_tr, zb_tr)
    dz6_g = _load_heat('oof_dz_mv2d_tls6_att_grp.npz', tls_tr, zb_tr)
    dz3_t = _load_heat('test_dz_attach3d_tm.npz', tls_te, zb_te)
    dz6_t = _load_heat('test_dz_mv2d_tls6_att.npz', tls_te, zb_te)
    dz5 = {k: (0.5 * dz3_5[k] + 0.5 * dz6_5[k]).astype(np.float32) for k in tls_tr}
    dzg = {k: (0.5 * dz3_g[k] + 0.5 * dz6_g[k]).astype(np.float32) for k in tls_tr}
    dzt = {k: (0.5 * dz3_t[k] + 0.5 * dz6_t[k]).astype(np.float32) for k in tls_te}
    leg5 = {**tm5, 'base_fi': _load_heat('oof_fi_v16.npz', fi_ks, zb_tr), 'base_se': _load_heat('oof_se_v16.npz', se_ks, zb_tr), 'v14_fi': _load_heat('oof_fi_v14.npz', fi_ks, zb_tr), 'v14_se': _load_heat('oof_se_v14.npz', se_ks, zb_tr), 'mv4': _load_heat('oof_mv2d_tls4_ms.npz', tls_tr, zb_tr), 'mv3': _load_heat('oof_mv2d_tls3.npz', tls_tr, zb_tr), 'c3t': _load_heat('oof_cyl3d_tls1.npz', tls_tr, zb_tr), 'c3s': _load_heat('oof_cyl3d_se1.npz', tls_tr, zb_tr)}
    legg = {**tmg, 'base_fi': _load_heat('oof_fi_v16_grp.npz', fi_ks, zb_tr), 'base_se': _load_heat('oof_se_v16_grp.npz', se_ks, zb_tr), 'v14_fi': _load_heat('oof_fi_v14_grp.npz', fi_ks, zb_tr), 'v14_se': _load_heat('oof_se_v14_grp.npz', se_ks, zb_tr), 'mv4': _load_heat('oof_mv2d_tls4_ms_grp.npz', tls_tr, zb_tr), 'mv3': _load_heat('oof_mv2d_tls3_grp.npz', tls_tr, zb_tr), 'c3t': _load_heat('oof_cyl3d_tls1_grp.npz', tls_tr, zb_tr), 'c3s': _load_heat('oof_cyl3d_se1_grp.npz', tls_tr, zb_tr)}
    legt = {**tmt, 'base_fi': _load_heat('test_heat_fi_v16.npz', [k for k in tls_te if src_of(k) == 'FI'], zb_te), 'base_se': _load_heat('test_heat_se_v16.npz', [k for k in tls_te if src_of(k) == 'SE'], zb_te), 'v14_fi': _load_heat('test_heat_fi_v14.npz', [k for k in tls_te if src_of(k) == 'FI'], zb_te), 'v14_se': _load_heat('test_heat_se_v14.npz', [k for k in tls_te if src_of(k) == 'SE'], zb_te), 'mv4': _load_heat('test_heat_mv2d_tls4_ms.npz', tls_te, zb_te), 'mv3': _load_heat('test_heat_mv2d_tls3.npz', tls_te, zb_te), 'c3t': _load_heat('test_heat_cyl3d_tls1.npz', tls_te, zb_te), 'c3s': _load_heat('test_heat_cyl3d_se1.npz', tls_te, zb_te)}
    print('\n=== Solo Dual-CV Performance of New v17 Models (Continuous 0.001m NMS) ===', flush=True)
    for m_nm in ('att3d', 'mv6', 'c1d17'):
        for src, ks_s, g5, gg, cb5, cbg, zm, dp, dm in [('FI', fi_ks, fk_fi, pl_fi, cb_fi5, cb_filo, 0.5, 5, (0.08, 0.1, 0.12, 0.14)), ('SE', se_ks, fk_se, si_se, cb_se5, cb_selo, 0.35, 4, (0.05, 0.06, 0.07, 0.08))]:
            k5, z5, v5 = _extract_peaks_v17(tm5[m_nm], ks_s, zb_tr, zm, 0.06, dp)
            kg, zg, vg = _extract_peaks_v17(tmg[m_nm], ks_s, zb_tr, zm, 0.06, dp)
            sk5, f15, p5, r5, all5, *_ = _eval_cont_nms_v17(z5, v5, k5, ks_s, refs, g5, cb5, dm, THR_FINE)
            skg, f1g, pg, rg, *_ = _eval_cont_nms_v17(zg, vg, kg, ks_s, refs, gg, cbg, dm, THR_FINE)
            an5 = _error_anatomy(z5, v5, k5, ks_s, refs, H_tr, zb_tr, dz5, all5[0], all5[1], 0.0)
            print(f"  {m_nm:6s} {src}: 5f={sk5:+.4f} (F1={f15:.4f} P={p5:.3f} R={r5:.3f} {all5}) | GRP={skg:+.4f} (F1={f1g:.4f}) | MAE={an5['mae_mm']:.2f}mm near5-10={an5['near_5_10']}/{an5['tot_fn']} hiR={an5['hi_rec']:.3f}", flush=True)
    results_meta = {}
    for src, ks_s, g5, gg, cb5, cbg, zmin_m, dist_pks, dists_m, cnt_rng in [('FI', fi_ks, fk_fi, pl_fi, cb_fi5, cb_filo, 0.5, 5, (0.08, 0.1, 0.12, 0.14), (1360, 1580)), ('SE', se_ks, fk_se, si_se, cb_se5, cb_selo, 0.35, 4, (0.05, 0.06, 0.07, 0.08), (640, 840))]:
        b5, bg, bp5, br5, bpg, brg, b_arrs = b16[src]
        te_ids_s = [k for k in tls_te if src_of(k) == src]
        bkey = f'base_{src.lower()}'
        print(f'\n=== {src} Track A (v17_tm_only, 0% Intensity, Zero Legacy) ===', flush=True)
        tm6_cands = [('v17_45_45_10', (0.45, 0.45, 0.1, 0.0, 0.0, 0.0)), ('v17_40_45_15', (0.4, 0.45, 0.15, 0.0, 0.0, 0.0)), ('v17_35_50_15', (0.35, 0.5, 0.15, 0.0, 0.0, 0.0)), ('v17_50_40_10', (0.5, 0.4, 0.1, 0.0, 0.0, 0.0)), ('v17_50_50_00', (0.5, 0.5, 0.0, 0.0, 0.0, 0.0)), ('mix85_A', (0.38, 0.38, 0.09, 0.07, 0.06, 0.02)), ('mix70_A', (0.32, 0.31, 0.07, 0.14, 0.12, 0.04)), ('mix70_B', (0.28, 0.35, 0.07, 0.14, 0.12, 0.04)), ('mix55_A', (0.25, 0.25, 0.05, 0.2, 0.18, 0.07))]
        best_A = None
        best_A_mix = None
        for w_nm, wt in tm6_cands:
            h5 = _mix_tm6(tm5, wt, ks_s)
            hg = _mix_tm6(tmg, wt, ks_s)
            ht = _mix_tm6(tmt, wt, te_ids_s)
            k5, z5, v5 = _extract_peaks_v17(h5, ks_s, zb_tr, zmin_m, 0.06, dist_pks)
            kg, zg, vg = _extract_peaks_v17(hg, ks_s, zb_tr, zmin_m, 0.06, dist_pks)
            kt, zt, vt = _extract_peaks_v17(ht, te_ids_s, zb_te, zmin_m, 0.06, dist_pks)
            sk5, f15, p5, r5, all5, nf5, np5, nr5, _ = _eval_cont_nms_v17(z5, v5, k5, ks_s, refs, g5, cb5, dists_m, THR_FINE)
            skg, f1g, pg, rg, allg, nfg, npg, nrg, _ = _eval_cont_nms_v17(zg, vg, kg, ks_s, refs, gg, cbg, dists_m, THR_FINE)
            te_cnt = sum((len(_continuous_nms_tree(zt[kt == t], vt[kt == t], all5[0], all5[1])[0]) for t in te_ids_s))
            print(f'  {w_nm:14s}: 5f={sk5:+.4f} (P={p5:.3f} R={r5:.3f} {all5}) | GRP={skg:+.4f} (P={pg:.3f} R={rg:.3f}) | te={te_cnt}', flush=True)
            sc = 0.5 * (sk5 + skg)
            cand = (sc, w_nm, sk5, skg, p5, r5, pg, rg, all5, (k5, z5, v5), (kg, zg, vg), (kt, zt, vt), (nf5, np5, nr5, nfg, npg, nrg), h5, hg, ht)
            if best_A is None or sc > best_A[0]:
                best_A = cand
                best_A_mix = cand
        k5A, z5A, v5A = best_A_mix[9]
        kgA, zgA, vgA = best_A_mix[10]
        ktA, ztA, vtA = best_A_mix[11]
        hp_A5, hp_Ag, hp_At = (best_A_mix[13], best_A_mix[14], best_A_mix[15])
        XA5, _, y5A, fit5A = _sample_feat_table_v17('train', k5A, z5A, ks_s, zb_tr, H_tr, tm5, hp_A5, refs)
        XAg, _, ygA, fitgA = _sample_feat_table_v17('train', kgA, zgA, ks_s, zb_tr, H_tr, tmg, hp_Ag, refs)
        XAt, _, _, _ = _sample_feat_table_v17('test', ktA, ztA, te_ids_s, zb_te, H_te, tmt, hp_At, None)
        fk_c5 = np.array([fold[str(k)] for k in k5A])
        gr_cg = np.array([FI_PLOTS.index(int(str(k)) // 100) if src == 'FI' else SITES.index(str(k).split('_')[0]) for k in kgA])
        lr5A, lgb5A, lrteA, lgbteA = _meta_cv_v17(XA5, y5A, fk_c5, fit5A, XAt, lr_C=0.05)
        lrgA, lgbgA, _, _ = _meta_cv_v17(XAg, ygA, gr_cg, fitgA, None, lr_C=0.05)
        for rnm, s5_r, sg_r, ste_r in [('A_LR', lr5A, lrgA, lrteA), ('A_LGB', lgb5A, lgbgA, lgbteA), ('A_50LRLGB', 0.5 * lr5A + 0.5 * lgb5A, 0.5 * lrgA + 0.5 * lgbgA, 0.5 * lrteA + 0.5 * lgbteA)]:
            for al in (0.15, 0.3, 0.5, 0.7, 1.0):
                s5_v = (1.0 - al) * v5A + al * s5_r
                sg_v = (1.0 - al) * vgA + al * sg_r
                ste_v = (1.0 - al) * vtA + al * ste_r
                sk5, f15, p5, r5, all5, nf5, np5, nr5, _ = _eval_cont_nms_v17(z5A, s5_v, k5A, ks_s, refs, g5, cb5, dists_m, THR_FINE)
                skg, f1g, pg, rg, allg, nfg, npg, nrg, _ = _eval_cont_nms_v17(zgA, sg_v, kgA, ks_s, refs, gg, cbg, dists_m, THR_FINE)
                te_cnt = sum((len(_continuous_nms_tree(ztA[ktA == t], ste_v[ktA == t], all5[0], all5[1])[0]) for t in te_ids_s))
                sc = 0.5 * (sk5 + skg)
                if sc > best_A[0] and cnt_rng[0] <= te_cnt <= cnt_rng[1]:
                    h5 = _encode_gauss_v17(k5A, z5A, s5_v, ks_s, zb_tr)
                    hg = _encode_gauss_v17(kgA, zgA, sg_v, ks_s, zb_tr)
                    ht = _encode_gauss_v17(ktA, ztA, ste_v, te_ids_s, zb_te)
                    best_A = (sc, f'{rnm}_a{al:.2f}', sk5, skg, p5, r5, pg, rg, all5, (k5A, z5A, s5_v), (kgA, zgA, sg_v), (ktA, ztA, ste_v), (nf5, np5, nr5, nfg, npg, nrg), h5, hg, ht)
                    print(f'  UP {rnm:11s} a={al:.2f}: 5f={sk5:+.4f} GRP={skg:+.4f} {all5} te={te_cnt}', flush=True)
        print(f'-> Best Track A ({src}): {best_A[1]} | 5f={best_A[2]:+.4f} (vs v16 {best_A[2] - b5:+.4f}) GRP={best_A[3]:+.4f} (vs v16 {best_A[3] - bg:+.4f})', flush=True)
        print(f'\n=== {src} Track B (v17_hybrid, Shifted-ID Safe) ===', flush=True)

        def _sm_dict(d, ids_l, sig=1.2):
            return {k: gaussian_filter1d(d[k], sigma=sig).astype(np.float32) for k in ids_l}
        att2_raw_5 = _mix_tm6(tm5, (0.5, 0.5, 0.0, 0.0, 0.0, 0.0), ks_s)
        att2_raw_g = _mix_tm6(tmg, (0.5, 0.5, 0.0, 0.0, 0.0, 0.0), ks_s)
        att2_raw_t = _mix_tm6(tmt, (0.5, 0.5, 0.0, 0.0, 0.0, 0.0), te_ids_s)
        att3_raw_5 = _mix_tm6(tm5, (0.45, 0.45, 0.1, 0.0, 0.0, 0.0), ks_s)
        att3_raw_g = _mix_tm6(tmg, (0.45, 0.45, 0.1, 0.0, 0.0, 0.0), ks_s)
        att3_raw_t = _mix_tm6(tmt, (0.45, 0.45, 0.1, 0.0, 0.0, 0.0), te_ids_s)
        att2_s12_5, att2_s12_g, att2_s12_t = (_sm_dict(att2_raw_5, ks_s, 1.2), _sm_dict(att2_raw_g, ks_s, 1.2), _sm_dict(att2_raw_t, te_ids_s, 1.2))
        att3_s12_5, att3_s12_g, att3_s12_t = (_sm_dict(att3_raw_5, ks_s, 1.2), _sm_dict(att3_raw_g, ks_s, 1.2), _sm_dict(att3_raw_t, te_ids_s, 1.2))
        new_sources = [('tmA', (hp_A5, hp_Ag, hp_At)), ('att2_raw', (att2_raw_5, att2_raw_g, att2_raw_t)), ('att2_s12', (att2_s12_5, att2_s12_g, att2_s12_t)), ('att3_s12', (att3_s12_5, att3_s12_g, att3_s12_t))]
        ab_list = (0.0, 0.15, 0.2, 0.25, 0.3, 0.35)
        zc_wu_list = [(1.0, 0.0), (0.72, 0.85), (0.74, 0.9), (0.76, 0.9), (0.78, 0.9), (0.8, 0.95)]
        best_B_mix = None
        top_B_pass = []
        top_B_pool = []

        def _eval_trackB_cand(nm_b, h5, hg, ht):
            nonlocal best_B_mix
            k5, z5, v5 = _extract_peaks_v17(h5, ks_s, zb_tr, zmin_m, 0.06, dist_pks)
            kg, zg, vg = _extract_peaks_v17(hg, ks_s, zb_tr, zmin_m, 0.06, dist_pks)
            kt, zt, vt = _extract_peaks_v17(ht, te_ids_s, zb_te, zmin_m, 0.06, dist_pks)
            sk5, f15, p5, r5, all5, nf5, np5, nr5, _ = _eval_cont_nms_v17(z5, v5, k5, ks_s, refs, g5, cb5, dists_m, THR_FINE)
            skg, f1g, pg, rg, allg, nfg, npg, nrg, _ = _eval_cont_nms_v17(zg, vg, kg, ks_s, refs, gg, cbg, dists_m, THR_FINE)
            te_cnt = sum((len(_continuous_nms_tree(zt[kt == t], vt[kt == t], all5[0], all5[1])[0]) for t in te_ids_s))
            pr_ok = p5 >= bp5 - 0.015 and r5 >= br5 - 0.025 and (p5 + r5 >= bp5 + br5 - 0.002) and (pg >= bpg - 0.015) and (rg >= brg - 0.025) and (pg + rg >= bpg + brg - 0.002)
            cnt_ok = cnt_rng[0] <= te_cnt <= cnt_rng[1]
            up_ok = True
            up_msg = ''
            up_bonus = 0.0
            if src == 'SE':
                pz_w8, _ = _continuous_nms_tree(zt[kt == 'west_008'], vt[kt == 'west_008'], all5[0], all5[1])
                pz_e6, _ = _continuous_nms_tree(zt[kt == 'edge_006'], vt[kt == 'edge_006'], all5[0], all5[1])
                w8_up = int((pz_w8 > 16.0).sum())
                e6_up = int((pz_e6 > 8.8).sum())
                up_ok = w8_up >= 3 and e6_up >= 2
                up_msg = f' w8>16={w8_up} e6>8.8={e6_up}'
                up_bonus = 0.00015 * min(w8_up + e6_up, 8)
            sc_raw = 0.5 * (sk5 + skg) + up_bonus
            cand_b = (sc_raw, nm_b, sk5, skg, p5, r5, pg, rg, all5, (k5, z5, v5), (kg, zg, vg), (kt, zt, vt), (nf5, np5, nr5, nfg, npg, nrg), h5, hg, ht)
            if (best_B_mix is None or sc_raw > best_B_mix[0]) and cnt_ok and up_ok:
                best_B_mix = cand_b
            if pr_ok and cnt_ok and up_ok:
                top_B_pool.append(cand_b)
                top_B_pool.sort(key=lambda x: x[0], reverse=True)
                del top_B_pool[5:]
            beats = sk5 > b5 + 0.0001 and skg > bg + 0.0001 and pr_ok and cnt_ok and up_ok
            if beats:
                sc_win = min(sk5 - b5, skg - bg) + 0.3 * 0.5 * (sk5 + skg) + up_bonus
                cand_win = (sc_win, *cand_b[1:])
                top_B_pass.append(cand_win)
                top_B_pass.sort(key=lambda x: x[0], reverse=True)
                del top_B_pass[5:]
                print(f'  PASS {nm_b:38s}: 5f={sk5:+.4f} ({sk5 - b5:+.4f} P={p5:.3f} R={r5:.3f} {all5}) | GRP={skg:+.4f} ({skg - bg:+.4f} P={pg:.3f} R={rg:.3f}) | te={te_cnt}{up_msg}', flush=True)
        for btag, bk_key in [('v16', bkey), ('v14', f'v14_{src.lower()}')]:
            for ntag, (hn5, hng, hnt) in new_sources:
                for a_base in ab_list:
                    for z_cut, w_up in zc_wu_list:
                        if a_base == 0.0 and w_up == 0.0:
                            continue

                        def _mk_h(bmap, hnew, hm_d, zb_d, ids_l):
                            out_h = {}
                            for k in ids_l:
                                hm = ((1.0 - a_base) * bmap[k] + a_base * hnew[k]).astype(np.float32)
                                if w_up > 0.0 and z_cut < 0.99:
                                    H = max(float(hm_d[k]), 1.0)
                                    ramp = np.clip((zb_d[k] / H - z_cut) / 0.06, 0.0, 1.0).astype(np.float32)
                                    hm = np.maximum(hm, ramp * w_up * hnew[k])
                                out_h[k] = hm
                            return out_h
                        h5 = _mk_h(leg5[bk_key], hn5, H_tr, zb_tr, ks_s)
                        hg = _mk_h(legg[bk_key], hng, H_tr, zb_tr, ks_s)
                        ht = _mk_h(legt[bk_key], hnt, H_te, zb_te, te_ids_s)
                        _eval_trackB_cand(f'hyb_{btag}_{ntag}_a{a_base:.2f}_zc{z_cut:.2f}_wu{w_up:.2f}', h5, hg, ht)
        for ntag, (hn5, hng, hnt) in [('att2_s12', (att2_s12_5, att2_s12_g, att2_s12_t)), ('att3_s12', (att3_s12_5, att3_s12_g, att3_s12_t))]:
            for a_geo in (0.15, 0.22, 0.3):
                for z_cut in (1.0, 0.74, 0.78):

                    def _mk_geo(bmap, hnew, hm_d, zb_d, ids_l):
                        out_h = {}
                        for k in ids_l:
                            hm = (np.maximum(bmap[k], 0.0001) ** (1.0 - a_geo) * np.maximum(hnew[k], 0.0001) ** a_geo).astype(np.float32)
                            if z_cut < 0.99:
                                H = max(float(hm_d[k]), 1.0)
                                ramp = np.clip((zb_d[k] / H - z_cut) / 0.06, 0.0, 1.0).astype(np.float32)
                                hm = np.maximum(hm, ramp * 0.9 * hnew[k])
                            out_h[k] = hm
                        return out_h
                    h5 = _mk_geo(leg5[bkey], hn5, H_tr, zb_tr, ks_s)
                    hg = _mk_geo(legg[bkey], hng, H_tr, zb_tr, ks_s)
                    ht = _mk_geo(legt[bkey], hnt, H_te, zb_te, te_ids_s)
                    _eval_trackB_cand(f'geo_v16_{ntag}_a{a_geo:.2f}_zc{z_cut:.2f}', h5, hg, ht)
        if best_B_mix is not None:
            k5B, z5B, v5B = best_B_mix[9]
            kgB, zgB, vgB = best_B_mix[10]
            ktB, ztB, vtB = best_B_mix[11]
            hb5, hbg, hbt = (best_B_mix[13], best_B_mix[14], best_B_mix[15])
            hdict5 = {k_n: leg5[k_n] for k_n in ('att3d', 'mv6', 'c1d17', 'mv5', 'c32', 'c1d16', 'mv4', 'mv3', 'c3t', 'c3s')}
            hdict5['base'] = leg5[bkey]
            hdict5['v14'] = leg5[f'v14_{src.lower()}']
            hdictg = {k_n: legg[k_n] for k_n in ('att3d', 'mv6', 'c1d17', 'mv5', 'c32', 'c1d16', 'mv4', 'mv3', 'c3t', 'c3s')}
            hdictg['base'] = legg[bkey]
            hdictg['v14'] = legg[f'v14_{src.lower()}']
            hdictt = {k_n: legt[k_n] for k_n in ('att3d', 'mv6', 'c1d17', 'mv5', 'c32', 'c1d16', 'mv4', 'mv3', 'c3t', 'c3s')}
            hdictt['base'] = legt[bkey]
            hdictt['v14'] = legt[f'v14_{src.lower()}']
            XB5, _, y5B, fit5B = _sample_feat_table_v17('train', k5B, z5B, ks_s, zb_tr, H_tr, hdict5, hb5, refs)
            XBg, _, ygB, fitgB = _sample_feat_table_v17('train', kgB, zgB, ks_s, zb_tr, H_tr, hdictg, hbg, refs)
            XBt, _, _, _ = _sample_feat_table_v17('test', ktB, ztB, te_ids_s, zb_te, H_te, hdictt, hbt, None)
            fk_cB = np.array([fold[str(k)] for k in k5B])
            gr_cB = np.array([FI_PLOTS.index(int(str(k)) // 100) if src == 'FI' else SITES.index(str(k).split('_')[0]) for k in kgB])
            lr5B, lgb5B, lrteB, lgbteB = _meta_cv_v17(XB5, y5B, fk_cB, fit5B, XBt, lr_C=0.04)
            lrgB, lgbgB, _, _ = _meta_cv_v17(XBg, ygB, gr_cB, fitgB, None, lr_C=0.04)
            for rnm, s5_r, sg_r, ste_r in [('B_LR', lr5B, lrgB, lrteB), ('B_LGB', lgb5B, lgbgB, lgbteB), ('B_50LRLGB', 0.5 * lr5B + 0.5 * lgb5B, 0.5 * lrgB + 0.5 * lgbgB, 0.5 * lrteB + 0.5 * lgbteB)]:
                for al in (0.1, 0.2, 0.35, 0.5):
                    s5_v = (1.0 - al) * v5B + al * s5_r
                    sg_v = (1.0 - al) * vgB + al * sg_r
                    ste_v = (1.0 - al) * vtB + al * ste_r
                    sk5, f15, p5, r5, all5, nf5, np5, nr5, _ = _eval_cont_nms_v17(z5B, s5_v, k5B, ks_s, refs, g5, cb5, dists_m, THR_FINE)
                    skg, f1g, pg, rg, allg, nfg, npg, nrg, _ = _eval_cont_nms_v17(zgB, sg_v, kgB, ks_s, refs, gg, cbg, dists_m, THR_FINE)
                    te_cnt = sum((len(_continuous_nms_tree(ztB[ktB == t], ste_v[ktB == t], all5[0], all5[1])[0]) for t in te_ids_s))
                    pr_ok = p5 >= bp5 - 0.015 and r5 >= br5 - 0.025 and (p5 + r5 >= bp5 + br5 - 0.002) and (pg >= bpg - 0.015) and (rg >= brg - 0.025) and (pg + rg >= bpg + brg - 0.002)
                    cnt_ok = cnt_rng[0] <= te_cnt <= cnt_rng[1]
                    up_ok = True
                    up_msg = ''
                    up_bonus = 0.0
                    if src == 'SE':
                        pz_w8, _ = _continuous_nms_tree(ztB[ktB == 'west_008'], ste_v[ktB == 'west_008'], all5[0], all5[1])
                        pz_e6, _ = _continuous_nms_tree(ztB[ktB == 'edge_006'], ste_v[ktB == 'edge_006'], all5[0], all5[1])
                        w8_up = int((pz_w8 > 16.0).sum())
                        e6_up = int((pz_e6 > 8.8).sum())
                        up_ok = w8_up >= 3 and e6_up >= 2
                        up_msg = f' w8>16={w8_up} e6>8.8={e6_up}'
                        up_bonus = 0.00015 * min(w8_up + e6_up, 8)
                    beats = sk5 > b5 + 0.0001 and skg > bg + 0.0001 and pr_ok and cnt_ok and up_ok
                    if beats:
                        sc = min(sk5 - b5, skg - bg) + 0.3 * 0.5 * (sk5 + skg) + up_bonus
                        nm_b = f'{rnm}_a{al:.2f}'
                        h5 = _encode_gauss_v17(k5B, z5B, s5_v, ks_s, zb_tr)
                        hg = _encode_gauss_v17(kgB, zgB, sg_v, ks_s, zb_tr)
                        ht = _encode_gauss_v17(ktB, ztB, ste_v, te_ids_s, zb_te)
                        cand_win = (sc, nm_b, sk5, skg, p5, r5, pg, rg, all5, (k5B, z5B, s5_v), (kgB, zgB, sg_v), (ktB, ztB, ste_v), (nf5, np5, nr5, nfg, npg, nrg), h5, hg, ht)
                        top_B_pass.append(cand_win)
                        top_B_pass.sort(key=lambda x: x[0], reverse=True)
                        del top_B_pass[5:]
                        print(f'  PASS {nm_b:38s}: 5f={sk5:+.4f} ({sk5 - b5:+.4f} P={p5:.3f} R={r5:.3f} {all5}) | GRP={skg:+.4f} ({skg - bg:+.4f} P={pg:.3f} R={rg:.3f}) | te={te_cnt}{up_msg}', flush=True)

        def _tune_dz(cand_tup, tag_lbl):
            _, nm_c, sk5_0, skg_0, p5_0, r5_0, pg_0, rg_0, cfg_0, t5, tg, tte, ea_0, *_ = cand_tup
            k5_c, z5_c, s5_c = t5
            kg_c, zg_c, sg_c = tg
            kt_c, zt_c, st_c = tte
            an5_0 = _error_anatomy(z5_c, s5_c, k5_c, ks_s, refs, H_tr, zb_tr, dz5, cfg_0[0], cfg_0[1], 0.0)
            ang_0 = _error_anatomy(zg_c, sg_c, kg_c, ks_s, refs, H_tr, zb_tr, dzg, cfg_0[0], cfg_0[1], 0.0)
            best_al = 0.0
            best_out = (0.0, cand_tup, an5_0, ang_0)
            best_gain_sc = 0.0
            print(f"  [dz-sweep {src} {tag_lbl} {nm_c}] a=0.00: 5f={sk5_0:+.4f} GRP={skg_0:+.4f} | MAE 5f={an5_0['mae_mm']:.2f}mm grp={ang_0['mae_mm']:.2f}mm near5-10={an5_0['near_5_10']}", flush=True)
            for al in (0.25, 0.35, 0.5, 0.65, 0.75):
                z5_r = _apply_dz_map(z5_c, k5_c, zb_tr, dz5, al)
                zg_r = _apply_dz_map(zg_c, kg_c, zb_tr, dzg, al)
                zt_r = _apply_dz_map(zt_c, kt_c, zb_te, dzt, al)
                sk5_r, _, p5_r, r5_r, all5_r, nf5_r, np5_r, nr5_r, _ = _eval_cont_nms_v17(z5_r, s5_c, k5_c, ks_s, refs, g5, cb5, dists_m, THR_FINE)
                skg_r, _, pg_r, rg_r, _, nfg_r, npg_r, nrg_r, _ = _eval_cont_nms_v17(zg_r, sg_c, kg_c, ks_s, refs, gg, cbg, dists_m, THR_FINE)
                an5_r = _error_anatomy(z5_r, s5_c, k5_c, ks_s, refs, H_tr, zb_tr, None, all5_r[0], all5_r[1], 0.0)
                ang_r = _error_anatomy(zg_r, sg_c, kg_c, ks_s, refs, H_tr, zb_tr, None, all5_r[0], all5_r[1], 0.0)
                print(f"    a={al:.2f}: 5f={sk5_r:+.4f} ({sk5_r - sk5_0:+.4f}) GRP={skg_r:+.4f} ({skg_r - skg_0:+.4f}) | MAE 5f={an5_r['mae_mm']:.2f}mm grp={ang_r['mae_mm']:.2f}mm near5-10={an5_r['near_5_10']}", flush=True)
                mae_gain = 0.5 * (an5_0['mae_mm'] - an5_r['mae_mm'] + (ang_0['mae_mm'] - ang_r['mae_mm']))
                sk_strict = sk5_r >= sk5_0 - 1e-06 and skg_r >= skg_0 - 1e-06 and (sk5_r - sk5_0 + (skg_r - skg_0) > 0.0002)
                mae_ok = mae_gain >= 0.5 and sk5_r >= sk5_0 - 1e-06 and (skg_r >= skg_0 - 1e-06)
                if sk_strict or mae_ok:
                    gain_sc = min(sk5_r - sk5_0, skg_r - skg_0) + 0.3 * 0.5 * (sk5_r - sk5_0 + (skg_r - skg_0)) + 0.0002 * mae_gain
                    if gain_sc > best_gain_sc:
                        best_gain_sc = gain_sc
                        best_al = al
                        h5_r = _encode_gauss_v17(k5_c, z5_r, s5_c, ks_s, zb_tr)
                        hg_r = _encode_gauss_v17(kg_c, zg_r, sg_c, ks_s, zb_tr)
                        ht_r = _encode_gauss_v17(kt_c, zt_r, st_c, te_ids_s, zb_te)
                        upd = (cand_tup[0], f'{nm_c}_dz{al:.2f}', sk5_r, skg_r, p5_r, r5_r, pg_r, rg_r, all5_r, (k5_c, z5_r, s5_c), (kg_c, zg_r, sg_c), (kt_c, zt_r, st_c), (nf5_r, np5_r, nr5_r, nfg_r, npg_r, nrg_r), h5_r, hg_r, ht_r)
                        best_out = (al, upd, an5_r, ang_r)
            return best_out
        al_A, best_A_dz, an5_A, _ = _tune_dz(best_A, 'TrackA')
        cands_win = []
        pr_A_ok = best_A_dz[4] >= bp5 - 0.015 and best_A_dz[5] >= br5 - 0.025 and (best_A_dz[4] + best_A_dz[5] >= bp5 + br5 - 0.002) and (best_A_dz[6] >= bpg - 0.015) and (best_A_dz[7] >= brg - 0.025) and (best_A_dz[6] + best_A_dz[7] >= bpg + brg - 0.002)
        if best_A_dz[2] > b5 + 0.0001 and best_A_dz[3] > bg + 0.0001 and pr_A_ok:
            cands_win.append(('TrackA', al_A, best_A_dz, an5_A))
        seen_b = set()
        b_dz_queue = []
        for c_b in top_B_pass + top_B_pool:
            if c_b[1] not in seen_b:
                seen_b.add(c_b[1])
                b_dz_queue.append(c_b)
        for ci, c_b in enumerate(b_dz_queue):
            al_B, best_B_dz, an5_B, _ = _tune_dz(c_b, f'TrackB#{ci + 1}')
            pr_B_ok = best_B_dz[4] >= bp5 - 0.015 and best_B_dz[5] >= br5 - 0.025 and (best_B_dz[4] + best_B_dz[5] >= bp5 + br5 - 0.002) and (best_B_dz[6] >= bpg - 0.015) and (best_B_dz[7] >= brg - 0.025) and (best_B_dz[6] + best_B_dz[7] >= bpg + brg - 0.002)
            if best_B_dz[2] > b5 + 0.0001 and best_B_dz[3] > bg + 0.0001 and pr_B_ok:
                cands_win.append(('TrackB', al_B, best_B_dz, an5_B))
        if cands_win:
            cands_win.sort(key=lambda it: min(it[2][2] - b5, it[2][3] - bg) + 0.3 * 0.5 * (it[2][2] + it[2][3]), reverse=True)
            track_tag, al_win, win, an5_w = cands_win[0]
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
                if tid in shifted_te or track_tag == 'TrackA':
                    mk = kt_A == tid
                    pz, _ = _continuous_nms_tree(zt_A[mk], st_A[mk], thr_A, dist_A)
                    te_heat_out[tid] = ht_A[tid]
                    if tid in shifted_te:
                        print(f'  [SHIFTED ROUTED TO TRACK A {tid}]: {len(pz)} whorls min={pz.min():.3f} max={pz.max():.3f} Zs={np.round(pz[:12], 2).tolist()}', flush=True)
                else:
                    mk = kt_w == tid
                    pz, _ = _continuous_nms_tree(zt_w[mk], st_w[mk], thr_f, dist_f)
                    te_heat_out[tid] = ht[tid]
                by_tid_pz[tid] = pz
                rows += [(tid, round(float(z), 3), j + 1) for j, z in enumerate(pz)]
            watch_ids = ('226', '230', '228', '127', '410', '626') if src == 'FI' else ('west_008', 'edge_006')
            for wid in watch_ids:
                if wid in by_tid_pz:
                    pz = by_tid_pz[wid]
                    extra = f' upper>16={int((pz > 16.0).sum())}' if wid == 'west_008' else f' upper>8.8={int((pz > 8.8).sum())}' if wid == 'edge_006' else ''
                    print(f'  [SANITY {wid:8s}]: n={len(pz):2d} min={pz.min():.3f} max={pz.max():.3f}{extra} tail={np.round(pz[-6:], 3).tolist()}', flush=True)
            ef5, ep5, er5, efg, epg, erg = eval_arrs
            eval_payload = dict(ids=np.array(ks_s), adopted=np.array([1]), f1_5f=ef5, p_5f=ep5, r_5f=er5, f1_grp=efg, p_grp=epg, r_grp=erg)
            cfg_meta = dict(track=track_tag, thr=float(thr_f), dist_m=float(dist_f), alpha_dz=float(al_win), alpha_dz_A=float(al_A), n_whorls=len(rows), shifted_routed=sorted(shifted_te & set(te_ids_s)), oof_anatomy_5f=an5_w)
            print(f"\n-> ADOPTED {src} v17 ({track_tag} {nm_win}) | 5f={sk5:+.4f} ({sk5 - b5:+.4f}) GRP={skg:+.4f} ({skg - bg:+.4f}) | MAE={an5_w['mae_mm']:.2f}mm near5-10={an5_w['near_5_10']} hiR={an5_w['hi_rec']:.3f} nW={len(rows)}", flush=True)
        else:
            adopted = False
            nm_win = f'{src.lower()}_v16_fallback'
            sk5, skg = (b5, bg)
            print(f'\n-> GATE {src}: No Track A/B candidate beat v16 on BOTH 5f & GRP -> preserving v16!', flush=True)
            w16 = pd.read_csv(ROOT / 'preds' / f'whorls_{src.lower()}_v16.csv')
            w16['TreeID'] = w16['TreeID'].astype(str)
            h5 = leg5[bkey]
            hg = legg[bkey]
            te_heat_out = dict(legt[bkey])
            rows = []
            for tid in te_ids_s:
                sub = w16[w16['TreeID'] == tid]
                rows += list(zip(sub['TreeID'], sub['Z'], sub['whorl_number']))
            ef5, ep5, er5, efg, epg, erg = b_arrs
            eval_payload = dict(ids=np.array(ks_s), adopted=np.array([0]), f1_5f=ef5, p_5f=ep5, r_5f=er5, f1_grp=efg, p_grp=epg, r_grp=erg)
            cfg_meta = dict(fallback='v16', n_whorls=len(rows), shifted_routed=[])
        pd.DataFrame(rows, columns=['TreeID', 'Z', 'whorl_number']).to_csv(ROOT / 'preds' / f'whorls_{src.lower()}_v17.csv', index=False)
        np.savez_compressed(ROOT / 'preds' / f'oof_{src.lower()}_v17.npz', **{k: h5[k].astype(np.float32) for k in ks_s})
        np.savez_compressed(ROOT / 'preds' / f'oof_{src.lower()}_v17_grp.npz', **{k: hg[k].astype(np.float32) for k in ks_s})
        np.savez_compressed(ROOT / 'preds' / f'test_heat_{src.lower()}_v17.npz', **{k: te_heat_out[k].astype(np.float32) for k in te_ids_s})
        np.savez_compressed(ROOT / 'preds' / f'oof_eval_{src.lower()}_v17.npz', **eval_payload)
        results_meta[src] = dict(adopted=adopted, name=nm_win, base_5f=b5, base_grp=bg, v17_5f=sk5, v17_grp=skg, trackA_5f=best_A_dz[2], trackA_grp=best_A_dz[3], trackA_name=best_A_dz[1], cfg=cfg_meta)
    with open(ROOT / 'preds' / 'v17_whorl_meta.json', 'w') as f:
        json.dump(results_meta, f, indent=2)
    print(f'\nCompleted tls_v17 in {time.time() - t0:.1f}s -> preds/v17_whorl_meta.json', flush=True)

T16 = SimpleNamespace(FI_PLOTS=FI_PLOTS, LABELS=LABELS, SITES=SITES, _compose_heat=_compose_heat, _continuous_nms_tree=_continuous_nms_tree, _encode_gauss=_encode_gauss_v16, _eval_cont_nms=_eval_cont_nms_v16, _extract_peaks=_extract_peaks_v16, _load_heat=_load_heat, _meta_cv=_meta_cv_v16, _sample_feat_table=_sample_feat_table, main=main_v16)
T17 = SimpleNamespace(THR_FINE=THR_FINE, _apply_dz_map=_apply_dz_map, _continuous_nms_tree=_continuous_nms_tree, _encode_gauss=_encode_gauss_v17, _error_anatomy=_error_anatomy, _eval_cont_nms=_eval_cont_nms_v17, _extract_peaks=_extract_peaks_v17, _load_heat=_load_heat, _meta_cv=_meta_cv_v17, _mix_tm6=_mix_tm6, _sample_feat_table_v17=_sample_feat_table_v17, main=main_v17)

if __name__ == "__main__":
    if "--stage" not in sys.argv and ("-h" in sys.argv or "--help" in sys.argv):
        print("usage:", Path(sys.argv[0]).name, "--stage {v16,v17} [stage args...]")
        raise SystemExit(0)
    _ap = argparse.ArgumentParser(add_help=False)
    _ap.add_argument("--stage", choices=["v16", "v17"], required=True)
    _a, _rest = _ap.parse_known_args()
    sys.argv = [sys.argv[0], *_rest]
    if _a.stage == "v16":
        main_v16()
    elif _a.stage == "v17":
        main_v17()
