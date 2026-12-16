"""Norway `no_v15` (pure Dual-CV) and `no_v18` (geodesic 3D+2D+tabular+decoder) pipelines."""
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
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d
from scipy.signal import find_peaks
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
from core import E, EN, S, V, src_of
from no_legacy_base import BN11, N10, NM, NT


# ==========================================================================
# Stage module: no_v15.py (v15)
# ==========================================================================

'Phase 3 (NO): 100% Pure FOR-wood UAV Whorl Upgrade & Dual-CV Gate vs v10_pure:gauss4.\n\nTests strictly nested on BOTH 5-fold Tree-CV AND 16-plot LOPO CV:\n1. Pure heatmap blends adding LOPO-clean `mv2d_no1`, `meta_LGB_v11`, and CPU-refitted `no_lgb5_v2`/`no_hgb5_v2`\n   (NO external/pretrained weights, NO non-LOPO models in LOPO evaluation).\n2. Low-DOF decoder upgrades over `fcomb`:\n   - Finer comb spacing grid (0.09..0.16 m) & smoothing (`gauss3..gauss6`)\n   - Peak-snapped `fcomb` (nudging kept teeth by +-snap_max toward local hm argmax within +-4 cm)\n   - Height-adaptive threshold `tau(z/H) = clip(tau0 + slope_tau * (z/H - 0.5), 0.02, 0.90)`\n   with strict Adoption Gate requiring >= +0.003 Skill gain on BOTH 5f & LOPO + positive bootstrap.\n\nUsage:\n  e:\\coda\\.venv\\Scripts\\python.exe src/no_v15.py\n'

os.environ['PYTHONWARNINGS'] = 'ignore'

LABELS = str(DATA / 'train' / 'branch_references.csv')

SMOOTHERS_v15 = {'gauss3': lambda x: gaussian_filter1d(x, 3.0), 'gauss4': lambda x: gaussian_filter1d(x, 4.0), 'gauss5': lambda x: gaussian_filter1d(x, 5.0), 'gauss6': lambda x: gaussian_filter1d(x, 6.0)}

def snap_adap_fcomb(hm_filt, hm_snap, zb, z0, s, top, tau0, slope_tau=0.0, snap_max=0.0):
    """Adaptive-threshold and optionally peak-snapped comb decoder."""
    t = S.comb(z0, s, top)
    if len(t) == 0:
        return t
    dz = float(zb[1] - zb[0])
    L = len(zb)
    H = max(float(top), 1.0)
    idx = np.clip(np.round((t - float(zb[0])) / dz).astype(int), 0, L - 1)
    if slope_tau != 0.0:
        tau_vec = np.clip(tau0 + slope_tau * (t / H - 0.5), 0.02, 0.9)
    else:
        tau_vec = tau0
    kept = t[hm_filt[idx] >= tau_vec]
    if snap_max <= 0.0 or len(kept) == 0:
        return kept
    half_bins = max(1, int(round(0.04 / dz)))
    out = np.empty_like(kept)
    for j, tz in enumerate(kept):
        ci = int(np.clip(round((tz - float(zb[0])) / dz), 0, L - 1))
        lo = max(0, ci - half_bins)
        hi = min(L, ci + half_bins + 1)
        bi = lo + int(np.argmax(hm_snap[lo:hi]))
        z_pk = float(zb[bi])
        out[j] = tz + float(np.clip(z_pk - tz, -snap_max, snap_max))
    return np.sort(out)

def _fit_v2_tab_split(split_map, no_tr, tr_f, refs, te_ids=None, te_f=None):
    """Exact leakage-free CPU fit for `no_lgb5_v2` + `no_hgb5_v2` across any CV map or full->test."""
    out_keys = te_ids if te_ids is not None else no_tr
    out = {k: np.zeros(len((te_f or tr_f)[k][0]), np.float32) for k in out_keys}
    if te_ids is not None:
        splits = [(no_tr, te_ids)]
        ev_d = te_f
    else:
        uniq = sorted(set(split_map.values()))
        splits = [([k for k in no_tr if split_map[k] != u], [k for k in no_tr if split_map[k] == u]) for u in uniq]
        ev_d = tr_f
    for tr_k, ev_k in splits:
        Xtr, ytr = ([], [])
        for k in tr_k:
            zb, X = tr_f[k]
            zr = refs[k]
            sl = slice(None, None, 2)
            zbs = zb[sl]
            dmin = np.min(np.abs(zbs[:, None] - zr[None, :]), axis=1)
            m = zbs <= zr[-1] + 0.05
            Xtr.append(X[sl][m])
            ytr.append((dmin[m] <= 0.05).astype(np.float32))
        Xtr = np.vstack(Xtr)
        ytr = np.concatenate(ytr)
        lgb_c = lgb.LGBMClassifier(n_estimators=260, learning_rate=0.025, num_leaves=15, min_child_samples=80, subsample=0.75, subsample_freq=1, colsample_bytree=0.3, reg_lambda=30.0, reg_alpha=2.0, random_state=101, n_jobs=6, verbose=-1).fit(Xtr, ytr)
        hgb_c = HistGradientBoostingClassifier(max_iter=220, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=80, l2_regularization=25.0, random_state=201).fit(Xtr, ytr)
        for k in ev_k:
            zb, Xk = ev_d[k]
            pr = 0.55 * lgb_c.predict_proba(Xk)[:, 1] + 0.45 * hgb_c.predict_proba(Xk)[:, 1]
            out[k] = np.where(zb < 0.7, 0.0, pr).astype(np.float32)
    return out

def _eval_decoder(hd5, hdl, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, filt_nm, z0s, ss, taus, slopes=(0.0,), snaps=(0.0,)):
    sfn = SMOOTHERS_v15[filt_nm]
    hf5 = {k: sfn(hd5[k]) for k in no_tr}
    hfl = {k: sfn(hdl[k]) for k in no_tr}
    combos = list(itertools.product(z0s, ss, taus, slopes, snaps))

    def _run_table(hm_d):
        tab = np.empty((len(combos), len(no_tr)), dtype=np.float64)
        for ci, (z0, s, tau0, sl, sn) in enumerate(combos):
            for ki, k in enumerate(no_tr):
                pr = snap_adap_fcomb(hm_d[k], hm_d[k], g2[k]['zb'], z0, s, top[k], tau0, slope_tau=sl, snap_max=sn)
                tab[ci, ki] = S.tree_prf(pr, refs[k])[2]
        return tab
    tab5 = _run_table(hf5)
    tabl = tab5 if hdl is hd5 else _run_table(hfl)
    n5 = np.zeros(len(no_tr), dtype=np.float64)
    p5_idx = []
    for f in range(5):
        tr, te = (fk != f, fk == f)
        bi = int(np.argmax(tab5[:, tr].mean(axis=1)))
        n5[te] = tab5[bi, te]
        p5_idx.append(bi)
    nl = np.zeros(len(no_tr), dtype=np.float64)
    pl_idx = []
    for p in range(n_plots):
        tr, te = (pid != p, pid == p)
        bi = int(np.argmax(tabl[:, tr].mean(axis=1)))
        nl[te] = tabl[bi, te]
        pl_idx.append(bi)
    sk5 = S.skill(float(n5.mean()), cb5_mean)
    skl = S.skill(float(nl.mean()), cbl_mean)
    best_all = combos[int(np.argmax(tab5.mean(axis=1)))]
    return (sk5, skl, n5, nl, best_all, [combos[i] for i in p5_idx], [combos[i] for i in pl_idx])

def main_v15():
    t0 = time.time()
    G = E.grids()
    g2, fold = (G['g2'], G['fold'])
    refs, _, _, _, top = V.setup(LABELS, 'v5')
    no_tr = sorted((k for k in g2 if src_of(k) == 'NO'))
    no_te = sorted((p.stem for p in (ROOT / 'cache_no' / 'test').glob('*.npz')))
    fk = np.array([fold[k] for k in no_tr])
    tr_plots = sorted({k.split('_')[0] for k in no_tr})
    pid = np.array([tr_plots.index(k.split('_')[0]) for k in no_tr])
    n_plots = len(tr_plots)
    ys_eval = np.concatenate([(np.min(np.abs(g2[k]['zb'][:, None] - refs[k][None, :]), axis=1) <= S.TOL + S.EPS).astype(int) for k in no_tr])
    cset0 = list(itertools.product(EN.Z0S, EN.SS))
    ct0 = np.array([[S.tree_prf(S.comb(z0, s, top[k]), refs[k])[2] for k in no_tr] for z0, s in cset0])
    cb5_mean = float(V.nested_pick(ct0, fk)[0].mean())
    cbl = np.zeros(len(no_tr))
    for p in range(n_plots):
        tr, te = (pid != p, pid == p)
        cbl[te] = ct0[int(np.argmax(ct0[:, tr].mean(axis=1))), te]
    cbl_mean = float(cbl.mean())
    print(f'NO comb baselines: 5f={cb5_mean:.4f}, 16-plot LOPO={cbl_mean:.4f}', flush=True)
    v9_oof = dict(np.load(ROOT / 'preds' / 'oof_v9_pure.npz'))
    v9_te = dict(np.load(ROOT / 'preds' / 'test_heat_v9_pure.npz'))
    urm_oof = dict(np.load(ROOT / 'preds' / 'oof_unet_rm1.npz'))
    urm_te = dict(np.load(ROOT / 'preds' / 'test_heat_unet_rm1.npz'))
    ugrm_oof = dict(np.load(ROOT / 'preds' / 'oof_unet_gru_rm1.npz'))
    ugrm_te = dict(np.load(ROOT / 'preds' / 'test_heat_unet_gru_rm1.npz'))
    tr_mods = {m: dict(np.load(ROOT / 'preds' / f'oof_{m}.npz')) for m in NM.BASE_MODELS}
    te_mods = {m: dict(np.load(ROOT / 'preds' / f'test_heat_{m}.npz')) for m in NM.BASE_MODELS}
    sp_5f = {k: fold[k] for k in no_tr}
    sp_lp = {k: tr_plots.index(k.split('_')[0]) for k in no_tr}
    tr_zb_10, tabs_10 = ({}, {})
    for k in no_tr:
        tr_zb_10[k], tabs_10[k], _ = NM.build_tree_meta('train', k, tr_mods)
    m10_5 = N10.fit_meta_lgb_cpu(sp_5f, no_tr, tabs_10, tr_zb_10, refs)
    m10_l = N10.fit_meta_lgb_cpu(sp_lp, no_tr, tabs_10, tr_zb_10, refs)
    v10_5f = {k: (0.8 * v9_oof[k] + 0.05 * np.where(tr_zb_10[k] < 0.7, 0.0, urm_oof[k]) + 0.15 * m10_5[k]).astype(np.float32) for k in no_tr}
    v10_lopo = {k: (0.8 * v9_oof[k] + 0.05 * np.where(tr_zb_10[k] < 0.7, 0.0, urm_oof[k]) + 0.15 * m10_l[k]).astype(np.float32) for k in no_tr}
    v10_te = dict(np.load(ROOT / 'preds' / 'test_heat_no_v10_pure.npz'))
    mv_5f = dict(np.load(ROOT / 'preds' / 'oof_mv2d_no1.npz'))
    mv_lp = dict(np.load(ROOT / 'preds' / 'oof_mv2d_no1_lopo.npz'))
    mv_te = dict(np.load(ROOT / 'preds' / 'test_heat_mv2d_no1.npz'))
    tr_zb, tabs_5f = BN11.build_tabs_v11(no_tr, 'train', tr_mods, mv_5f, urm_oof, ugrm_oof)
    _, tabs_lp = BN11.build_tabs_v11(no_tr, 'train', tr_mods, mv_lp, urm_oof, ugrm_oof)
    te_zb, tabs_te = BN11.build_tabs_v11(no_te, 'test', te_mods, mv_te, urm_te, ugrm_te)
    m11_5 = N10.fit_meta_lgb_cpu(sp_5f, no_tr, tabs_5f, tr_zb, refs)
    m11_l = N10.fit_meta_lgb_cpu(sp_lp, no_tr, tabs_lp, tr_zb, refs)
    m11_te = N10.fit_meta_lgb_cpu(None, no_tr, tabs_5f, tr_zb, refs, no_te, tabs_te, te_zb)
    mv_cal_5, mv_cal_l = ({}, {})
    for sp_map, mv_src, v_ref, dest in ((sp_5f, mv_5f, v10_5f, mv_cal_5), (sp_lp, mv_lp, v10_lopo, mv_cal_l)):
        for sv in sorted(set(sp_map.values())):
            tr_k = [k for k in no_tr if sp_map[k] != sv]
            ev_k = [k for k in no_tr if sp_map[k] == sv]
            x_v = np.concatenate([mv_src[k][tr_zb[k] >= 0.7] for k in tr_k])
            y_v = np.concatenate([v_ref[k][tr_zb[k] >= 0.7] for k in tr_k])
            sl_c, ic_c = np.polyfit(x_v, y_v, 1)
            for k in ev_k:
                dest[k] = np.where(tr_zb[k] < 0.7, 0.0, np.clip(sl_c * mv_src[k] + ic_c, 0.0, 1.0)).astype(np.float32)
    x_all = np.concatenate([mv_5f[k][tr_zb[k] >= 0.7] for k in no_tr])
    y_all = np.concatenate([v10_5f[k][tr_zb[k] >= 0.7] for k in no_tr])
    sl_f, ic_f = np.polyfit(x_all, y_all, 1)
    mv_cal_te = {k: np.where(te_zb[k] < 0.7, 0.0, np.clip(sl_f * mv_te[k] + ic_f, 0.0, 1.0)).astype(np.float32) for k in no_te}
    tr_f_v2 = {k: NT.make_feats('train', k) for k in no_tr}
    te_f_v2 = {k: NT.make_feats('test', k) for k in no_te}
    t2_5 = _fit_v2_tab_split(sp_5f, no_tr, tr_f_v2, refs)
    t2_l = _fit_v2_tab_split(sp_lp, no_tr, tr_f_v2, refs)
    t2_te = _fit_v2_tab_split(None, no_tr, tr_f_v2, refs, no_te, te_f_v2)
    print(f'Prepared leakage-free 5f & 16-plot LOPO NO tracks ({time.time() - t0:.1f}s)', flush=True)
    b_sk5, b_skl, b_n5, b_nl, b_all, _, _ = _eval_decoder(v10_5f, v10_lopo, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, 'gauss4', NM.Z0S, NM.SS, NM.TAUS, slopes=(0.0,), snaps=(0.0,))
    auc_base = float(roc_auc_score(ys_eval, np.concatenate([v10_5f[k] for k in no_tr])))
    print(f'BASE v10_pure [gauss4] | AUC={auc_base:.4f} | 5f={b_sk5:+.4f} LOPO={b_skl:+.4f} best={b_all}', flush=True)
    heat_cands = [('v10_pure', v10_5f, v10_lopo, v10_te), ('0.88v10+0.04mv+0.08m11', {k: (0.88 * v10_5f[k] + 0.04 * mv_cal_5[k] + 0.08 * m11_5[k]).astype(np.float32) for k in no_tr}, {k: (0.88 * v10_lopo[k] + 0.04 * mv_cal_l[k] + 0.08 * m11_l[k]).astype(np.float32) for k in no_tr}, {k: (0.88 * v10_te[k] + 0.04 * mv_cal_te[k] + 0.08 * m11_te[k]).astype(np.float32) for k in no_te}), ('0.85v10+0.15tab2', {k: (0.85 * v10_5f[k] + 0.15 * t2_5[k]).astype(np.float32) for k in no_tr}, {k: (0.85 * v10_lopo[k] + 0.15 * t2_l[k]).astype(np.float32) for k in no_tr}, {k: (0.85 * v10_te[k] + 0.15 * t2_te[k]).astype(np.float32) for k in no_te}), ('0.80v10+0.05mv+0.07m11+0.08tab2', {k: (0.8 * v10_5f[k] + 0.05 * mv_cal_5[k] + 0.07 * m11_5[k] + 0.08 * t2_5[k]).astype(np.float32) for k in no_tr}, {k: (0.8 * v10_lopo[k] + 0.05 * mv_cal_l[k] + 0.07 * m11_l[k] + 0.08 * t2_l[k]).astype(np.float32) for k in no_tr}, {k: (0.8 * v10_te[k] + 0.05 * mv_cal_te[k] + 0.07 * m11_te[k] + 0.08 * t2_te[k]).astype(np.float32) for k in no_te})]
    ss_ext = (0.09, 0.1, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16)
    decoder_modes = [('std_fcomb', NM.SS, (0.0,), (0.0,)), ('fine_ss', ss_ext, (0.0,), (0.0,)), ('snap_fcomb', NM.SS, (0.0,), (0.0, 0.02, 0.03, 0.04)), ('adap_fcomb', NM.SS, (-0.06, -0.03, 0.0, 0.03, 0.06), (0.0,))]
    winners = []
    rng = np.random.default_rng(0)
    b_idx = [rng.integers(0, len(no_tr), len(no_tr)) for _ in range(2000)]
    for hnm, h5, hl, hte in heat_cands:
        auc_h = float(roc_auc_score(ys_eval, np.concatenate([h5[k] for k in no_tr])))
        for fnm in ('gauss3', 'gauss4', 'gauss5', 'gauss6'):
            for dnm, ss_g, sl_g, sn_g in decoder_modes:
                sk5, skl, n5, nl, bcfg, _, _ = _eval_decoder(h5, hl, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, fnm, NM.Z0S, ss_g, NM.TAUS, slopes=sl_g, snaps=sn_g)
                d5_boot = [S.skill(float(n5[i].mean()), cb5_mean) - S.skill(float(b_n5[i].mean()), cb5_mean) for i in b_idx]
                dl_boot = [S.skill(float(nl[i].mean()), cbl_mean) - S.skill(float(b_nl[i].mean()), cbl_mean) for i in b_idx]
                m5 = float(np.mean(d5_boot))
                ml = float(np.mean(dl_boot))
                passes = sk5 >= b_sk5 + 0.003 and skl >= b_skl + 0.003 and (m5 > 0.0) and (ml > 0.0)
                tag_str = 'PASS' if passes else '    '
                print(f'  {tag_str} {hnm:30s} [{fnm:6s}|{dnm:10s}] AUC={auc_h:.4f} | 5f={sk5:+.4f} (d={sk5 - b_sk5:+.4f}) LOPO={skl:+.4f} (d={skl - b_skl:+.4f}) best={bcfg}', flush=True)
                if passes:
                    winners.append((min(sk5, skl) + 0.3 * 0.5 * (sk5 + skl), sk5, skl, hnm, h5, hte, fnm, dnm, bcfg))
    if winners:
        winners.sort(reverse=True, key=lambda x: x[0])
        _, sk5, skl, hnm, h5_win, hte_win, fnm, dnm, bcfg = winners[0]
        adopted = True
        print(f'\n>>> ADOPTED NO v15: {hnm} [{fnm}|{dnm}] 5f={sk5:+.4f} LOPO={skl:+.4f} cfg={bcfg}', flush=True)
        z0, s, tau0, sl, sn = bcfg
        sfn = SMOOTHERS_v15[fnm]
        rows = []
        for k in no_te:
            cno = np.load(ROOT / 'cache_no' / 'test' / f'{k}.npz')
            zb = cno['zb'].astype(np.float32)
            tp = float(zb[-1])
            hm_f = sfn(hte_win[k])
            z = snap_adap_fcomb(hm_f, hm_f, zb, z0, s, tp, tau0, slope_tau=sl, snap_max=sn)
            if len(z) == 0:
                z = np.array([float(zb[int(np.argmax(hm_f))])])
            rows += [(k, round(float(v), 4), j + 1) for j, v in enumerate(np.sort(z))]
        oof_save = h5_win
        te_save = hte_win
        meta = dict(adopted=True, base_5f=b_sk5, base_lopo=b_skl, v15_5f=sk5, v15_lopo=skl, heatmap=hnm, filter=fnm, decoder=dnm, cfg=dict(start=float(z0), spacing=float(s), tau=float(tau0), slope=float(sl), snap=float(sn)), te_count=len(rows))
    else:
        adopted = False
        print('\n>>> NO GATE: No candidate beat v10_pure:gauss4 by >= +0.003 on BOTH 5f & LOPO -> preserving exact v10_pure:gauss4 (701 whorls).', flush=True)
        w14 = pd.read_csv(ROOT / 'preds' / 'whorls_v14_pure.csv')
        w_no = w14[w14['TreeID'].map(src_of) == 'NO'].copy()
        rows = list(zip(w_no['TreeID'], w_no['Z'], w_no['whorl_number']))
        oof_no11 = dict(np.load(ROOT / 'preds' / 'oof_no_v11_pure.npz'))
        te_no11 = dict(np.load(ROOT / 'preds' / 'test_heat_no_v11_pure.npz'))
        oof_save = {k: oof_no11[k].astype(np.float32) for k in no_tr}
        te_save = {k: te_no11[k].astype(np.float32) for k in no_te}
        meta = dict(adopted=False, base_5f=b_sk5, base_lopo=b_skl, v15_5f=b_sk5, v15_lopo=b_skl, heatmap='v10_pure', filter='gauss4', decoder='std_fcomb', cfg=dict(start=1.4, spacing=0.11, tau=0.2, slope=0.0, snap=0.0), te_count=len(rows))
    pd.DataFrame(rows, columns=['TreeID', 'Z', 'whorl_number']).to_csv(ROOT / 'preds' / 'whorls_no_v15.csv', index=False)
    np.savez_compressed(ROOT / 'preds' / 'oof_no_v15.npz', **oof_save)
    np.savez_compressed(ROOT / 'preds' / 'test_heat_no_v15.npz', **te_save)
    with open(ROOT / 'preds' / 'v15_no_meta.json', 'w') as f:
        json.dump(meta, f, indent=2)
    print(f'Saved preds/whorls_no_v15.csv ({len(rows)} rows, adopted={adopted}) in {time.time() - t0:.1f}s', flush=True)


# ==========================================================================
# Stage module: no_v18.py (v18)
# ==========================================================================

'Phase 4B (v18): Upgraded NO 3D Fusion & Peak-Lock / Height-Adaptive Hybrid Decoder (`no_v18.py`).\n\n100% pure FOR-wood weights, 0% `.laz` intensity, strictly nested zero-leakage Dual-CV\n(5-fold Tree-CV AND 16-plot LOPO CV) against exact `v10_pure:gauss4` (`5f +0.1502, LOPO +0.1509`).\n\nCombines:\n  - Leakage-free `v10_pure` base (`oof_v9_pure`, `oof_unet_rm1`, CPU-refit `meta_LGB`)\n  - Dedicated 3D domain-adapted `pset3d_no` (`oof_pset3d_no{,_lopo}`)\n  - Dedicated 3D domain-adapted `attach3d_no` (`oof_attach3d_no{,_lopo}`)\n  - Dedicated `no_geoprof_v18` GBDT (`oof_no_geoprof_v18{,_lopo}`)\n  - Existing LOPO-clean `mv2d_no1`, `no_lgb5_v2+hgb5_v2`, plus compact `geo_prof_v18` LCB/contrast\nwith Stage-2 Ridge/LGB meta + 4 decoupled low-DOF decoders (`std_fcomb`, `q_fcomb`,\n`adap_fcomb`, and `peak_lock_fill`).\n\nUsage:\n  e:\\coda\\.venv\\Scripts\\python.exe src/no_v18.py\n'

os.environ['PYTHONWARNINGS'] = 'ignore'

SMOOTHERS_v18 = {'gauss3': lambda x: gaussian_filter1d(x, 3.0), 'gauss3.5': lambda x: gaussian_filter1d(x, 3.5), 'gauss4': lambda x: gaussian_filter1d(x, 4.0), 'gauss5': lambda x: gaussian_filter1d(x, 5.0)}

def _extra_cols(h):
    h = np.asarray(h, np.float32)
    g4 = gaussian_filter1d(h, 4.0, mode='nearest')
    m11 = uniform_filter1d(h, 11, mode='nearest')
    g20 = gaussian_filter1d(h, 20.0, mode='nearest')
    mx11 = maximum_filter1d(h, 11, mode='nearest')
    lp = np.roll(g4, 11)
    lp[:11] = g4[0]
    lm = np.roll(g4, -11)
    lm[-11:] = g4[-1]
    return np.column_stack([h, g4, m11, g4 - g20, mx11, 0.5 * (lp + lm), lp - lm]).astype(np.float32)

def _calibrate_folds(sp_map, ids, src_d, ref_d, zbs, te_ids=None, src_te=None, te_zbs=None):
    out = {}
    for sv in sorted(set(sp_map.values())):
        tr_k = [k for k in ids if sp_map[k] != sv]
        ev_k = [k for k in ids if sp_map[k] == sv]
        xv = np.concatenate([src_d[k][zbs[k] >= 0.7] for k in tr_k])
        yv = np.concatenate([ref_d[k][zbs[k] >= 0.7] for k in tr_k])
        sl, ic = np.polyfit(xv, yv, 1)
        for k in ev_k:
            out[k] = np.where(zbs[k] < 0.7, 0.0, np.clip(sl * src_d[k] + ic, 0.0, 1.0)).astype(np.float32)
    out_te = None
    if te_ids is not None:
        xa = np.concatenate([src_d[k][zbs[k] >= 0.7] for k in ids])
        ya = np.concatenate([ref_d[k][zbs[k] >= 0.7] for k in ids])
        sl_a, ic_a = np.polyfit(xa, ya, 1)
        out_te = {k: np.where(te_zbs[k] < 0.7, 0.0, np.clip(sl_a * src_te[k] + ic_a, 0.0, 1.0)).astype(np.float32) for k in te_ids}
    return (out, out_te)

def _fit_stage2_no(sp_map, ids, zbs, refs, tabs_d, te_ids=None, tabs_te=None, te_zbs=None):
    oof = {}
    te_acc = {k: np.zeros(len(te_zbs[k]), dtype=np.float64) for k in te_ids} if te_ids is not None else None
    n_sp = len(set(sp_map.values()))
    for sv in sorted(set(sp_map.values())):
        tr_k = [k for k in ids if sp_map[k] != sv]
        ev_k = [k for k in ids if sp_map[k] == sv]
        Xtr, ytr = ([], [])
        for k in tr_k:
            zb = zbs[k]
            zr = refs[k]
            sl = slice(None, None, 2)
            zbs_k = zb[sl]
            dmin = np.min(np.abs(zbs_k[:, None] - zr[None, :]), axis=1)
            m = zbs_k <= zr[-1] + 0.05
            Xtr.append(tabs_d[k][sl][m])
            ytr.append((dmin[m] <= 0.05).astype(np.float32))
        Xtr = np.vstack(Xtr)
        ytr = np.concatenate(ytr)
        clf_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.015, max_iter=400)).fit(Xtr, ytr)
        clf_lgb = lgb.LGBMClassifier(n_estimators=180, learning_rate=0.025, num_leaves=8, min_child_samples=90, subsample=0.75, subsample_freq=1, colsample_bytree=0.35, reg_lambda=40.0, reg_alpha=3.0, random_state=501 + int(sv), n_jobs=6, verbose=-1).fit(Xtr, ytr)
        for k in ev_k:
            pr = 0.45 * clf_lr.predict_proba(tabs_d[k])[:, 1] + 0.55 * clf_lgb.predict_proba(tabs_d[k])[:, 1]
            oof[k] = np.where(zbs[k] < 0.7, 0.0, pr).astype(np.float32)
        if te_ids is not None:
            for k in te_ids:
                pr = 0.45 * clf_lr.predict_proba(tabs_te[k])[:, 1] + 0.55 * clf_lgb.predict_proba(tabs_te[k])[:, 1]
                te_acc[k] += np.where(te_zbs[k] < 0.7, 0.0, pr) / n_sp
    if te_acc is not None:
        te_acc = {k: v.astype(np.float32) for k, v in te_acc.items()}
    return (oof, te_acc)

def decode_no_v18(hm_f, hm_raw, zb, top, mode, cfg):
    dz = float(zb[1] - zb[0])
    L = len(zb)
    H = max(float(top), 1.0)
    if mode == 'std_fcomb':
        z0, s, tau = cfg
        return snap_adap_fcomb(hm_f, hm_f, zb, z0, s, top, tau)
    if mode == 'q_fcomb':
        z0, s, tau_abs, alpha, q = cfg
        t = S.comb(z0, s, top)
        if len(t) == 0:
            return t
        m_hi = zb >= 1.0
        q_val = float(np.quantile(hm_f[m_hi], q)) if m_hi.any() else tau_abs
        tau_eff = alpha * tau_abs + (1.0 - alpha) * q_val
        idx = np.clip(np.round((t - float(zb[0])) / dz).astype(int), 0, L - 1)
        return t[hm_f[idx] >= tau_eff]
    if mode == 'adap_fcomb':
        z0, s, tau0, sl = cfg
        t = S.comb(z0, s, top)
        if len(t) == 0:
            return t
        idx = np.clip(np.round((t - float(zb[0])) / dz).astype(int), 0, L - 1)
        tau_vec = np.clip(tau0 + sl * (t / H - 0.5), 0.05, 0.8)
        return t[hm_f[idx] >= tau_vec]
    if mode == 'peak_lock_fill':
        z0, s, tau_fill, tau_pk, prom, d_lock_m, d_guard = cfg
        d_bins = max(3, int(round(d_lock_m / dz)))
        pk_i, _ = find_peaks(hm_raw, height=tau_pk, prominence=prom, distance=d_bins)
        z_pk = zb[pk_i]
        z_pk = z_pk[z_pk >= 0.8]
        t = S.comb(z0, s, top)
        if len(t):
            idx = np.clip(np.round((t - float(zb[0])) / dz).astype(int), 0, L - 1)
            t_keep = t[hm_f[idx] >= tau_fill]
            if len(z_pk):
                dist_pk = np.min(np.abs(t_keep[:, None] - z_pk[None, :]), axis=1)
                t_keep = t_keep[dist_pk >= d_guard]
            out = np.sort(np.concatenate([z_pk, t_keep]))
        else:
            out = np.sort(z_pk)
        return out
    raise ValueError(mode)

def _eval_decoder_grid(h5, hl, hr5, hrl, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, fnm, mode, cfgs):
    sfn = SMOOTHERS_v18[fnm]
    hf5 = {k: sfn(h5[k]) for k in no_tr}
    hfl = {k: sfn(hl[k]) for k in no_tr}

    def _run_tab(hm_d, r_d):
        tab = np.empty((len(cfgs), len(no_tr)), dtype=np.float64)
        p_t = np.empty_like(tab)
        r_t = np.empty_like(tab)
        for ci, cfg in enumerate(cfgs):
            for ki, k in enumerate(no_tr):
                pr = decode_no_v18(hm_d[k], r_d[k], g2[k]['zb'], top[k], mode, cfg)
                p_v, r_v, f1_v = S.tree_prf(pr, refs[k])
                p_t[ci, ki], r_t[ci, ki], tab[ci, ki] = (p_v, r_v, f1_v)
        return (tab, p_t, r_t)
    tab5, p5_t, r5_t = _run_tab(hf5, hr5)
    tabl, pl_t, rl_t = (tab5, p5_t, r5_t) if hl is h5 and hrl is hr5 else _run_tab(hfl, hrl)
    n5 = np.zeros(len(no_tr), dtype=np.float64)
    np5 = np.zeros_like(n5)
    nr5 = np.zeros_like(n5)
    for f in range(5):
        tr, te = (fk != f, fk == f)
        bi = int(np.argmax(tab5[:, tr].mean(axis=1)))
        n5[te], np5[te], nr5[te] = (tab5[bi, te], p5_t[bi, te], r5_t[bi, te])
    nl = np.zeros(len(no_tr), dtype=np.float64)
    npl = np.zeros_like(nl)
    nrl = np.zeros_like(nl)
    for p in range(n_plots):
        tr, te = (pid != p, pid == p)
        bi = int(np.argmax(tabl[:, tr].mean(axis=1)))
        nl[te], npl[te], nrl[te] = (tabl[bi, te], pl_t[bi, te], rl_t[bi, te])
    sk5 = S.skill(float(n5.mean()), cb5_mean)
    skl = S.skill(float(nl.mean()), cbl_mean)
    best_all = cfgs[int(np.argmax(0.5 * (tab5.mean(axis=1) + tabl.mean(axis=1))))]
    return (sk5, skl, n5, np5, nr5, nl, npl, nrl, best_all)

def main_v18():
    t0 = time.time()
    G = E.grids()
    g2, fold = (G['g2'], G['fold'])
    refs, _, _, _, top = V.setup(LABELS, 'v5')
    no_tr = sorted((k for k in g2 if src_of(k) == 'NO'))
    no_te = sorted((p.stem for p in (ROOT / 'cache_no' / 'test').glob('*.npz')))
    fk = np.array([fold[k] for k in no_tr])
    tr_plots = sorted({k.split('_')[0] for k in no_tr})
    pid = np.array([tr_plots.index(k.split('_')[0]) for k in no_tr])
    n_plots = len(tr_plots)
    sp_5f = {k: fold[k] for k in no_tr}
    sp_lp = {k: tr_plots.index(k.split('_')[0]) for k in no_tr}
    zbs_tr = {k: g2[k]['zb'].astype(np.float32) for k in no_tr}
    zbs_te = {k: np.load(ROOT / 'cache_no' / 'test' / f'{k}.npz')['zb'].astype(np.float32) for k in no_te}
    ys_eval = np.concatenate([(np.min(np.abs(zbs_tr[k][:, None] - refs[k][None, :]), axis=1) <= S.TOL + S.EPS).astype(int) for k in no_tr])
    cset0 = list(itertools.product(EN.Z0S, EN.SS))
    ct0 = np.array([[S.tree_prf(S.comb(z0, s, top[k]), refs[k])[2] for k in no_tr] for z0, s in cset0])
    cb5_mean = float(V.nested_pick(ct0, fk)[0].mean())
    cbl = np.zeros(len(no_tr))
    for p in range(n_plots):
        cbl[pid == p] = ct0[int(np.argmax(ct0[:, pid != p].mean(axis=1))), pid == p]
    cbl_mean = float(cbl.mean())
    print(f'NO comb baselines: 5f={cb5_mean:.4f}, 16-plot LOPO={cbl_mean:.4f}', flush=True)
    v9_oof = dict(np.load(ROOT / 'preds' / 'oof_v9_pure.npz'))
    v9_te = dict(np.load(ROOT / 'preds' / 'test_heat_v9_pure.npz'))
    urm_oof = dict(np.load(ROOT / 'preds' / 'oof_unet_rm1.npz'))
    tr_mods = {m: dict(np.load(ROOT / 'preds' / f'oof_{m}.npz')) for m in NM.BASE_MODELS}
    tr_zb_10, tabs_10 = ({}, {})
    for k in no_tr:
        tr_zb_10[k], tabs_10[k], _ = NM.build_tree_meta('train', k, tr_mods)
    m10_5 = N10.fit_meta_lgb_cpu(sp_5f, no_tr, tabs_10, tr_zb_10, refs)
    m10_l = N10.fit_meta_lgb_cpu(sp_lp, no_tr, tabs_10, tr_zb_10, refs)
    v10_5f = {k: (0.8 * v9_oof[k] + 0.05 * np.where(tr_zb_10[k] < 0.7, 0.0, urm_oof[k]) + 0.15 * m10_5[k]).astype(np.float32) for k in no_tr}
    v10_lopo = {k: (0.8 * v9_oof[k] + 0.05 * np.where(tr_zb_10[k] < 0.7, 0.0, urm_oof[k]) + 0.15 * m10_l[k]).astype(np.float32) for k in no_tr}
    v10_te = dict(np.load(ROOT / 'preds' / 'test_heat_no_v10_pure.npz'))
    std_ref_cfgs = list(itertools.product(NM.Z0S, NM.SS, NM.TAUS))
    b_sk5, b_skl, b_n5, b_np5, b_nr5, b_nl, b_npl, b_nrl, b_cfg = _eval_decoder_grid(v10_5f, v10_lopo, v10_5f, v10_lopo, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, 'gauss4', 'std_fcomb', std_ref_cfgs)
    print(f'BASE v10_pure [gauss4|std_fcomb] | 5f={b_sk5:+.4f} LOPO={b_skl:+.4f} best={b_cfg}', flush=True)
    ps_5 = dict(np.load(ROOT / 'preds' / 'oof_pset3d_no.npz'))
    ps_l = dict(np.load(ROOT / 'preds' / 'oof_pset3d_no_lopo.npz'))
    ps_t = dict(np.load(ROOT / 'preds' / 'test_heat_pset3d_no.npz'))
    at_5 = dict(np.load(ROOT / 'preds' / 'oof_attach3d_no.npz'))
    at_l = dict(np.load(ROOT / 'preds' / 'oof_attach3d_no_lopo.npz'))
    at_t = dict(np.load(ROOT / 'preds' / 'test_heat_attach3d_no.npz'))
    gp_5 = dict(np.load(ROOT / 'preds' / 'oof_no_geoprof_v18.npz'))
    gp_l = dict(np.load(ROOT / 'preds' / 'oof_no_geoprof_v18_lopo.npz'))
    gp_t = dict(np.load(ROOT / 'preds' / 'test_heat_no_geoprof_v18.npz'))
    mv_5 = dict(np.load(ROOT / 'preds' / 'oof_mv2d_no1.npz'))
    mv_l = dict(np.load(ROOT / 'preds' / 'oof_mv2d_no1_lopo.npz'))
    mv_t = dict(np.load(ROOT / 'preds' / 'test_heat_mv2d_no1.npz'))
    tr_f_v2 = {k: NT.make_feats('train', k) for k in no_tr}
    te_f_v2 = {k: NT.make_feats('test', k) for k in no_te}
    t2_5 = _fit_v2_tab_split(sp_5f, no_tr, tr_f_v2, refs)
    t2_l = _fit_v2_tab_split(sp_lp, no_tr, tr_f_v2, refs)
    t2_t = _fit_v2_tab_split(None, no_tr, tr_f_v2, refs, no_te, te_f_v2)
    ps_c5, ps_cte = _calibrate_folds(sp_5f, no_tr, ps_5, v10_5f, zbs_tr, no_te, ps_t, zbs_te)
    ps_cl, _ = _calibrate_folds(sp_lp, no_tr, ps_l, v10_lopo, zbs_tr)
    at_c5, at_cte = _calibrate_folds(sp_5f, no_tr, at_5, v10_5f, zbs_tr, no_te, at_t, zbs_te)
    at_cl, _ = _calibrate_folds(sp_lp, no_tr, at_l, v10_lopo, zbs_tr)
    gp_c5, gp_cte = _calibrate_folds(sp_5f, no_tr, gp_5, v10_5f, zbs_tr, no_te, gp_t, zbs_te)
    gp_cl, _ = _calibrate_folds(sp_lp, no_tr, gp_l, v10_lopo, zbs_tr)
    mv_c5, mv_cte = _calibrate_folds(sp_5f, no_tr, mv_5, v10_5f, zbs_tr, no_te, mv_t, zbs_te)
    mv_cl, _ = _calibrate_folds(sp_lp, no_tr, mv_l, v10_lopo, zbs_tr)
    gprof_tr = dict(np.load(ROOT / 'preds' / 'geo_prof_v18_train.npz'))
    gprof_te = dict(np.load(ROOT / 'preds' / 'geo_prof_v18_test.npz'))

    def _build_meta18_tabs(ids, base_d, ps_d, at_d, gp_d, mv_d, t2_d, zb_d, gp_raw_d, split_tag):
        out = {}
        for k in ids:
            zb = zb_d[k]
            gz = gp_raw_d[f'{k}_zb']
            G = gp_raw_d[f'{k}_G']
            if len(gz) != len(zb) or np.max(np.abs(gz - zb)) > 0.0001:
                G = np.column_stack([np.interp(zb, gz, G[:, j]) for j in range(G.shape[1])]).astype(np.float32)
            H = max(float(top[k] if split_tag == 'train' else zb[-1]), 1.0)
            ctx = np.column_stack([G[:, 11], G[:, 18], G[:, 19], G[:, 20], G[:, 23], np.clip(zb / H, 0.0, 1.0)]).astype(np.float32)
            out[k] = np.hstack([_extra_cols(base_d[k]), _extra_cols(ps_d[k]), _extra_cols(at_d[k]), _extra_cols(gp_d[k]), _extra_cols(mv_d[k]), _extra_cols(t2_d[k]), ctx]).astype(np.float32)
        return out
    m_tabs5 = _build_meta18_tabs(no_tr, v10_5f, ps_5, at_5, gp_5, mv_5, t2_5, zbs_tr, gprof_tr, 'train')
    m_tabsl = _build_meta18_tabs(no_tr, v10_lopo, ps_l, at_l, gp_l, mv_l, t2_l, zbs_tr, gprof_tr, 'train')
    m_tabst = _build_meta18_tabs(no_te, v10_te, ps_t, at_t, gp_t, mv_t, t2_t, zbs_te, gprof_te, 'test')
    meta5, meta_te = _fit_stage2_no(sp_5f, no_tr, zbs_tr, refs, m_tabs5, no_te, m_tabst, zbs_te)
    metal, _ = _fit_stage2_no(sp_lp, no_tr, zbs_tr, refs, m_tabsl)
    heat_cands = [('v10_pure', v10_5f, v10_lopo, v10_te), ('mix_75v10_15ps_10at', {k: (0.75 * v10_5f[k] + 0.15 * ps_c5[k] + 0.1 * at_c5[k]).astype(np.float32) for k in no_tr}, {k: (0.75 * v10_lopo[k] + 0.15 * ps_cl[k] + 0.1 * at_cl[k]).astype(np.float32) for k in no_tr}, {k: (0.75 * v10_te[k] + 0.15 * ps_cte[k] + 0.1 * at_cte[k]).astype(np.float32) for k in no_te}), ('mix_65v10_20ps_10at_5gp', {k: (0.65 * v10_5f[k] + 0.2 * ps_c5[k] + 0.1 * at_c5[k] + 0.05 * gp_c5[k]).astype(np.float32) for k in no_tr}, {k: (0.65 * v10_lopo[k] + 0.2 * ps_cl[k] + 0.1 * at_cl[k] + 0.05 * gp_cl[k]).astype(np.float32) for k in no_tr}, {k: (0.65 * v10_te[k] + 0.2 * ps_cte[k] + 0.1 * at_cte[k] + 0.05 * gp_cte[k]).astype(np.float32) for k in no_te}), ('mix_55v10_25ps_12at_8gp', {k: (0.55 * v10_5f[k] + 0.25 * ps_c5[k] + 0.12 * at_c5[k] + 0.08 * gp_c5[k]).astype(np.float32) for k in no_tr}, {k: (0.55 * v10_lopo[k] + 0.25 * ps_cl[k] + 0.12 * at_cl[k] + 0.08 * gp_cl[k]).astype(np.float32) for k in no_tr}, {k: (0.55 * v10_te[k] + 0.25 * ps_cte[k] + 0.12 * at_cte[k] + 0.08 * gp_cte[k]).astype(np.float32) for k in no_te}), ('mix_75v10_25meta18', {k: (0.75 * v10_5f[k] + 0.25 * meta5[k]).astype(np.float32) for k in no_tr}, {k: (0.75 * v10_lopo[k] + 0.25 * metal[k]).astype(np.float32) for k in no_tr}, {k: (0.75 * v10_te[k] + 0.25 * meta_te[k]).astype(np.float32) for k in no_te}), ('mix_55v10_45meta18', {k: (0.55 * v10_5f[k] + 0.45 * meta5[k]).astype(np.float32) for k in no_tr}, {k: (0.55 * v10_lopo[k] + 0.45 * metal[k]).astype(np.float32) for k in no_tr}, {k: (0.55 * v10_te[k] + 0.45 * meta_te[k]).astype(np.float32) for k in no_te}), ('mix_35v10_65meta18', {k: (0.35 * v10_5f[k] + 0.65 * meta5[k]).astype(np.float32) for k in no_tr}, {k: (0.35 * v10_lopo[k] + 0.65 * metal[k]).astype(np.float32) for k in no_tr}, {k: (0.35 * v10_te[k] + 0.65 * meta_te[k]).astype(np.float32) for k in no_te}), ('meta18_only', meta5, metal, meta_te)]
    z0_g = np.round(np.arange(0.8, 2.21, 0.2), 2)
    ss_g = (0.1, 0.11, 0.12, 0.13)
    tau_g = np.round(np.arange(0.12, 0.38, 0.02), 2)
    decoders = [('std_fcomb', list(itertools.product(z0_g, ss_g, tau_g))), ('q_fcomb', list(itertools.product((1.2, 1.4), (0.1, 0.11, 0.12), tau_g, (0.5, 0.7), (0.4, 0.55)))), ('adap_fcomb', list(itertools.product((1.2, 1.4, 1.6), (0.1, 0.11, 0.12), tau_g, (-0.06, -0.03, 0.03, 0.06, 0.1)))), ('peak_lock_fill', list(itertools.product((1.2, 1.4), (0.11, 0.12), (0.18, 0.22, 0.26), (0.32, 0.38, 0.44), (0.04, 0.08), (0.18, 0.24), (0.11,))))]
    rng = np.random.default_rng(12345)
    b_idx = [rng.integers(0, len(no_tr), len(no_tr)) for _ in range(2000)]
    winners = []
    for hnm, h5, hl, hte in heat_cands:
        auc5 = float(roc_auc_score(ys_eval, np.concatenate([h5[k] for k in no_tr])))
        aucl = float(roc_auc_score(ys_eval, np.concatenate([hl[k] for k in no_tr])))
        print(f'\n--- Candidate {hnm} (AUC 5f={auc5:.4f}, LOPO={aucl:.4f}) ---', flush=True)
        for fnm in ('gauss3.5', 'gauss4', 'gauss5'):
            for dnm, cfgs in decoders:
                sk5, skl, n5, np5, nr5, nl, npl, nrl, bcfg = _eval_decoder_grid(h5, hl, h5, hl, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, fnm, dnm, cfgs)
                d5_b = np.array([S.skill(float(n5[ii].mean()), cb5_mean) - S.skill(float(b_n5[ii].mean()), cb5_mean) for ii in b_idx])
                dl_b = np.array([S.skill(float(nl[ii].mean()), cbl_mean) - S.skill(float(b_nl[ii].mean()), cbl_mean) for ii in b_idx])
                p_gt0_5 = float((d5_b > 0).mean())
                p_gt0_l = float((dl_b > 0).mean())
                sfn = SMOOTHERS_v18[fnm]
                te_cnt = 0
                for k in no_te:
                    tp = float(zbs_te[k][-1])
                    pr = decode_no_v18(sfn(hte[k]), hte[k], zbs_te[k], tp, dnm, bcfg)
                    te_cnt += len(pr)
                cnt_ok = 320 <= te_cnt <= 720
                passes = sk5 >= b_sk5 + 0.002 and skl >= b_skl + 0.002 and (p_gt0_5 >= 0.7) and (p_gt0_l >= 0.7) and cnt_ok
                tag_s = 'PASS' if passes else '    '
                print(f'  {tag_s} [{fnm:8s}|{dnm:14s}] 5f={sk5:+.4f}({sk5 - b_sk5:+.4f},P0={p_gt0_5:.2f}) LOPO={skl:+.4f}({skl - b_skl:+.4f},P0={p_gt0_l:.2f}) te={te_cnt:3d} cfg={bcfg}', flush=True)
                if passes:
                    sc = min(sk5 - b_sk5, skl - b_skl) + 0.3 * 0.5 * (sk5 + skl)
                    winners.append((sc, sk5, skl, p_gt0_5, p_gt0_l, n5, np5, nr5, nl, npl, nrl, hnm, h5, hl, hte, fnm, dnm, bcfg, te_cnt))
    if winners:
        winners.sort(reverse=True, key=lambda x: x[0])
        _, sk5, skl, p5b, plb, ef5, ep5, er5, efl, epl, erl, hnm, h5_w, hl_w, hte_w, fnm, dnm, bcfg, te_cnt = winners[0]
        adopted = True
        print(f'\n>>> ADOPTED NO v18: {hnm} [{fnm}|{dnm}] 5f={sk5:+.4f} (P0={p5b:.3f}) LOPO={skl:+.4f} (P0={plb:.3f}) te={te_cnt} cfg={bcfg}', flush=True)
        sfn = SMOOTHERS_v18[fnm]
        rows = []
        for k in no_te:
            tp = float(zbs_te[k][-1])
            z = decode_no_v18(sfn(hte_w[k]), hte_w[k], zbs_te[k], tp, dnm, bcfg)
            if len(z) == 0:
                z = np.array([float(zbs_te[k][int(np.argmax(hte_w[k]))])])
            rows += [(k, round(float(v), 4), j + 1) for j, v in enumerate(np.sort(z))]
        oof5_save = {k: h5_w[k].astype(np.float32) for k in no_tr}
        oofl_save = {k: hl_w[k].astype(np.float32) for k in no_tr}
        te_save = {k: hte_w[k].astype(np.float32) for k in no_te}
        meta = dict(adopted=True, base_5f=b_sk5, base_lopo=b_skl, v18_5f=sk5, v18_lopo=skl, boot_P_gt0_5f=p5b, boot_P_gt0_lopo=plb, heatmap=hnm, filter=fnm, decoder=dnm, cfg=[float(x) for x in bcfg], te_count=te_cnt)
    else:
        adopted = False
        print('\n>>> NO GATE: Preserving v15/v10_pure:gauss4 NO baseline cleanly.', flush=True)
        w15 = pd.read_csv(ROOT / 'preds' / 'whorls_no_v15.csv')
        w15['TreeID'] = w15['TreeID'].astype(str)
        rows = list(zip(w15['TreeID'], w15['Z'], w15['whorl_number']))
        oof5_save = v10_5f
        oofl_save = v10_lopo
        te_save = {k: v10_te[k].astype(np.float32) for k in no_te}
        ef5, ep5, er5, efl, epl, erl = (b_n5, b_np5, b_nr5, b_nl, b_npl, b_nrl)
        meta = dict(adopted=False, base_5f=b_sk5, base_lopo=b_skl, v18_5f=b_sk5, v18_lopo=b_skl, heatmap='v10_pure', filter='gauss4', decoder='std_fcomb', cfg=list(map(float, b_cfg)), te_count=len(rows))
    pd.DataFrame(rows, columns=['TreeID', 'Z', 'whorl_number']).to_csv(ROOT / 'preds' / 'whorls_no_v18.csv', index=False)
    np.savez_compressed(ROOT / 'preds' / 'oof_no_v18.npz', **oof5_save)
    np.savez_compressed(ROOT / 'preds' / 'oof_no_v18_lopo.npz', **oofl_save)
    np.savez_compressed(ROOT / 'preds' / 'test_heat_no_v18.npz', **te_save)
    np.savez_compressed(ROOT / 'preds' / 'oof_eval_no_v18.npz', ids=np.array(no_tr), adopted=np.array([int(adopted)]), f1_5f=ef5, p_5f=ep5, r_5f=er5, f1_grp=efl, p_grp=epl, r_grp=erl)
    with open(ROOT / 'preds' / 'no_v18_meta.json', 'w') as f:
        json.dump(meta, f, indent=2)
    print(f'Saved NO v18 outputs ({len(rows)} whorls, adopted={adopted}) in {time.time() - t0:.1f}s', flush=True)

N15 = SimpleNamespace(LABELS=LABELS, SMOOTHERS=SMOOTHERS_v15, _eval_decoder=_eval_decoder, _fit_v2_tab_split=_fit_v2_tab_split, main=main_v15, snap_adap_fcomb=snap_adap_fcomb)
N18 = SimpleNamespace(SMOOTHERS=SMOOTHERS_v18, _calibrate_folds=_calibrate_folds, _eval_decoder_grid=_eval_decoder_grid, _extra_cols=_extra_cols, _fit_stage2_no=_fit_stage2_no, decode_no_v18=decode_no_v18, main=main_v18)

if __name__ == "__main__":
    if "--stage" not in sys.argv and ("-h" in sys.argv or "--help" in sys.argv):
        print("usage:", Path(sys.argv[0]).name, "--stage {v15,v18} [stage args...]")
        raise SystemExit(0)
    _ap = argparse.ArgumentParser(add_help=False)
    _ap.add_argument("--stage", choices=["v15", "v18"], required=True)
    _a, _rest = _ap.parse_known_args()
    sys.argv = [sys.argv[0], *_rest]
    if _a.stage == "v15":
        main_v15()
    elif _a.stage == "v18":
        main_v18()
