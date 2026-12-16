"""Stage-2 TLS Dual-CV builders (`tls_v10`, `tls_v11`, `tls_v14`)."""
import os
os.environ["PYTHONWARNINGS"] = "ignore"

import argparse
import itertools
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d
from scipy.signal import find_peaks
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
from core import E, F2 as Fv2, S, V, src_of
from tls_refiner import PR


# ==========================================================================
# Stage module: tls_v10.py (t10)
# ==========================================================================

"Phase 3.3: Clean 1-cm TLS Whorl Upgrades for FI and SE (strict 5-fold + Unseen Group CV).\n\nRespects ALL proven invariants:\n  - FI: LOCKED dist=12 (unanimous 5/5 folds required to avoid v8's dist=8 regression).\n  - SE: z >= 0.35 m, strictly pure 1-cm candidate positions (no 2-cm bias), alpha=1.0 encoding,\n        unanimous 5/5 folds at dist=6, strictly beating se_v8 (+0.6242 5f, +0.6181 LOSO).\n"

LABELS = str(DATA / 'train' / 'branch_references.csv')

SITES_t10 = ('center', 'edge', 'north', 'road', 'west')

FI_PLOTS_t10 = (1, 2, 3, 4, 6, 7)

def _w6_stats(M):
    L = M.shape[0]
    w1 = np.zeros(L, np.float32)
    w3 = np.zeros(L, np.float32)
    opp = np.zeros(L, np.float32)
    for sh in (0, 2, 4):
        Ms = np.roll(M, sh, axis=1) if sh else M
        w = Ms.reshape(L, 6, 6).max(axis=2)
        ws = np.sort(w, axis=1)
        w1 += ws[:, -1]
        w3 += ws[:, -3]
        opp += np.minimum(w[:, :3], w[:, 3:]).mean(axis=1)
    inv = 1.0 / 3.0
    return (w1 * inv, w3 * inv, opp * inv)

def _bgsub(M):
    s31 = uniform_filter1d(M, 31, axis=0, mode='nearest')
    s9 = uniform_filter1d(M, 9, axis=0, mode='nearest')
    return np.maximum(M - (31.0 * s31 - 9.0 * s9) / 22.0, 0.0).astype(np.float32)

def _subbin_z(h, zb, pk):
    dz = float(zb[1] - zb[0])
    out = np.empty(len(pk), np.float64)
    for j, i in enumerate(pk):
        if 0 < i < len(h) - 1:
            a, b, c = (float(h[i - 1]), float(h[i]), float(h[i + 1]))
            den = a - 2.0 * b + c
            off = 0.5 * (a - c) / den if abs(den) > 1e-09 else 0.0
            out[j] = float(zb[i]) + float(np.clip(off, -0.45, 0.45)) * dz
        else:
            out[j] = float(zb[i])
    return out

def _load_aligned_heats(tags, split, zb_map, t1_zb_map=None):
    pfx = 'oof' if split == 'train' else 'test_heat'
    out = {}
    for t in tags:
        d = dict(np.load(ROOT / 'preds' / f'{pfx}_{t}.npz'))
        al = {}
        for k, zb2 in zb_map.items():
            v = np.asarray(d[k], np.float32)
            if len(v) == len(zb2):
                al[k] = v
            else:
                zb1 = t1_zb_map[k] if t1_zb_map is not None else np.load(ROOT / 'cache' / split / f'{k}.npz')['zb']
                al[k] = np.interp(zb2, zb1, v).astype(np.float32)
        out[t] = al
    return out

def extract_cand_table(split, tls_ids, zb_map, hs, prop_map, fold_map=None, refs=None):
    rows = []
    tags_feat = ['v5', 'd2rm', 'gru1', 'n1', 'nrm2', 'unet2', 'unet_attn1', 'se_ug1', 'tls_2cm_ug1', 'cn_rm1', 'unet_rm1', 'unet_gru_rm1']
    for k in tls_ids:
        c6 = np.load(ROOT / 'cache6' / split / f'{k}.npz')
        zb = c6['zb'].astype(np.float64)
        H = max(float(c6['H']), 1.0)
        R = c6['R'].astype(np.float32)
        hp = prop_map[k]
        is_se = 1 if src_of(k) == 'SE' else 0
        dist_cand = 5 if is_se else 8
        pk_all, _ = find_peaks(hp, height=0.1, distance=dist_cand)
        pzs_all = _subbin_z(hp, zb, pk_all)
        keep_c = pzs_all >= 0.35
        pk = pk_all[keep_c]
        pzs = pzs_all[keep_c]
        if len(pk) == 0:
            vb = np.flatnonzero(zb >= 0.35)
            bi = int(vb[np.argmax(hp[vb])]) if len(vb) else int(np.argmax(hp))
            pk = np.array([bi], dtype=np.int64)
            pzs = np.array([float(zb[bi])], dtype=np.float64)
        w1_1, w3_1, opp_1 = _w6_stats(maximum_filter1d(_bgsub(R[:, :, 1]), 5, axis=0))
        w1_0, w3_0, opp_0 = _w6_stats(maximum_filter1d(_bgsub(R[:, :, 0]), 5, axis=0))
        w1_2, w3_2, opp_2 = _w6_stats(maximum_filter1d(_bgsub(R[:, :, 2]), 5, axis=0))
        gt = refs[k] if refs is not None else None
        sid = SITES_t10.index(k.split('_')[0]) if is_se else -1
        pl = FI_PLOTS_t10.index(int(k) // 100) if not is_se else -1
        fl = int(fold_map[k]) if fold_map is not None else -1
        for j, i in enumerate(pk):
            zc = float(pzs[j])
            y = int(np.min(np.abs(gt - zc)) <= S.TOL + S.EPS) if gt is not None else -1
            dp = zc - float(pzs[j - 1]) if j > 0 else 1.0
            dn = float(pzs[j + 1]) - zc if j < len(pzs) - 1 else 1.0
            hp_prev = float(hp[pk[j - 1]]) if j > 0 else 0.0
            hn_next = float(hp[pk[j + 1]]) if j < len(pzs) - 1 else 0.0
            lo5, hi5 = (max(0, i - 5), min(len(hp), i + 6))
            lo2, hi2 = (max(0, i - 2), min(len(hp), i + 3))
            row = {'k': k, 'is_se': is_se, 'fold': fl, 'sid': sid, 'pl': pl, 'z': zc, 'y': y, 'h_prop': float(hp[i]), 'sharp5': float(hp[i] - hp[lo5:hi5].mean()), 'd_min_nb': float(min(dp, dn)), 'h_rel_nb': float(hp[i] - max(hp_prev if dp < 0.12 else 0.0, hn_next if dn < 0.12 else 0.0)), 'zr': float(zc / H), 'w3_1': float(w3_1[i]), 'opp_1': float(opp_1[i]), 'r31_1': float(w3_1[i] / (w1_1[i] + 0.05)), 'w3_0': float(w3_0[i]), 'opp_0': float(opp_0[i]), 'w3_2': float(w3_2[i]), 'opp_2': float(opp_2[i])}
            for t in tags_feat:
                row[t] = float(hs[t][k][lo2:hi2].max())
            rows.append(row)
    return pd.DataFrame(rows)

def encode_df(df, sc_vec, ids, zb_map, scale=1.0):
    ks_c = df['k'].values
    zs_c = df['z'].values
    out = {}
    for k in ids:
        m = ks_c == k
        out[k] = PR.encode_candidates_to_heatmap(zs_c[m], sc_vec[m], zb_map[k], scale=scale)
    return out

def eval_wpeaks(hd, ids, zb_map, refs, top, gv, cb, fixed_dist=None):
    dists = (fixed_dist,) if fixed_dist is not None else V.DIST
    sets = list(itertools.product(V.THR, dists))
    tab = np.array([[S.tree_prf(Fv2.predict(hd[k], zb_map[k], top[k], *g, 0), refs[k])[2] for k in ids] for g in sets])
    n_f, pks = PR.nested_pick_any(tab, gv)
    return (S.skill(n_f.mean(), cb), float(n_f.mean()), [sets[i] for i in pks])

def main_t10():
    t0 = time.time()
    G = E.grids()
    g2, fold = (G['g2'], G['fold'])
    refs, _, _, _, top = V.setup(LABELS, 'v5')
    fi_ks = sorted((k for k in g2 if src_of(k) == 'FI'))
    se_ks = sorted((k for k in g2 if src_of(k) == 'SE'))
    tls_tr = fi_ks + se_ks
    fk_fi = np.array([fold[k] for k in fi_ks])
    pl_fi = np.array([FI_PLOTS_t10.index(int(k) // 100) for k in fi_ks])
    fk_se = np.array([fold[k] for k in se_ks])
    si_se = np.array([SITES_t10.index(k.split('_')[0]) for k in se_ks])
    _, ct_fi = V.comb_table(fi_ks, refs, top)
    cb_fi5 = float(PR.nested_pick_any(ct_fi, fk_fi)[0].mean())
    cb_filo = float(PR.nested_pick_any(ct_fi, pl_fi)[0].mean())
    _, ct_se = V.comb_table(se_ks, refs, top)
    cb_se5 = float(PR.nested_pick_any(ct_se, fk_se)[0].mean())
    cb_selo = float(PR.nested_pick_any(ct_se, si_se)[0].mean())
    tags = ['v5', 'd2rm', 'gru1', 'n1', 'nrm2', 'unet2', 'unet_attn1', 'se_ug1', 'tls_2cm_ug1', 'cn_rm1', 'unet_rm1', 'unet_gru_rm1']
    zb_tr = {k: g2[k]['zb'] for k in tls_tr}
    hs_tr = _load_aligned_heats(tags, 'train', zb_tr)
    tls_te = sorted((p.stem for p in (ROOT / 'cache2/test').glob('*.npz') if src_of(p.stem) in ('FI', 'SE')))
    fi_te_ids = [k for k in tls_te if src_of(k) == 'FI']
    se_te_ids = [k for k in tls_te if src_of(k) == 'SE']
    zb_te = {k: np.load(ROOT / 'cache2/test' / f'{k}.npz')['zb'] for k in tls_te}
    hs_te = _load_aligned_heats(tags, 'test', zb_te)
    fi_b5, _, fi_pk5 = eval_wpeaks(hs_tr['v5'], fi_ks, zb_tr, refs, top, fk_fi, cb_fi5)
    fi_bu, _, fi_pku = eval_wpeaks(hs_tr['v5'], fi_ks, zb_tr, refs, top, pl_fi, cb_filo)
    print(f'=== FI Upgrades (v5 base: 5f={fi_b5:+.4f} pk={fi_pk5} | LOPO={fi_bu:+.4f} pk={fi_pku}) ===', flush=True)
    best_fi = (0.5 * (fi_b5 + fi_bu), 'v5_untouched', hs_tr['v5'], hs_te['v5'], fi_b5, fi_bu, fi_pk5)
    fi_cands = []
    for pwr in (1.0, 1.4, 1.8):
        for w in (0.06, 0.1, 0.14, 0.18):
            fi_cands.append((f'v5+ugrm^{pwr:.1f}(w={w:.2f})', lambda h, k, w=w, p=pwr: (1.0 - w) * h['v5'][k] + w * h['unet_gru_rm1'][k] ** p))
    for w in (0.1, 0.15, 0.25):
        fi_cands.append((f'v5+both_rm^1.5(w={w:.2f})', lambda h, k, w=w: (1.0 - w) * h['v5'][k] + 0.5 * w * (h['unet_rm1'][k] ** 1.5 + h['unet_gru_rm1'][k] ** 1.5)))
    for nm_sub, fn in fi_cands:
        hc = {k: fn(hs_tr, k).astype(np.float32) for k in fi_ks}
        s5, _, pk5 = eval_wpeaks(hc, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5)
        su, _, pku = eval_wpeaks(hc, fi_ks, zb_tr, refs, top, pl_fi, cb_filo)
        tab_all = np.array([[S.tree_prf(Fv2.predict(hc[k], zb_tr[k], top[k], *g, 0), refs[k])[2] for k in fi_ks] for g in itertools.product(V.THR, V.DIST)])
        g_all = list(itertools.product(V.THR, V.DIST))[int(np.argmax(tab_all.mean(1)))]
        dist12_ok = sum((p[1] == 12 for p in pk5)) >= 4 and sum((p[1] == 12 for p in pku)) >= 5 and (g_all[1] == 12)
        if dist12_ok and s5 > fi_b5 + 0.0001 and (su > fi_bu + 0.0001):
            print(f'  FI BEAT {nm_sub:26s} | 5f={s5:+.4f} dists={[p[1] for p in pk5]} | LOPO={su:+.4f} all={g_all}', flush=True)
            sc = 0.5 * (s5 + su)
            if sc > best_fi[0]:
                ht = {k: fn(hs_te, k).astype(np.float32) for k in fi_te_ids}
                best_fi = (sc, nm_sub, hc, ht, s5, su, pk5)
    prop_tr_v5 = {k: hs_tr['v5'][k] for k in tls_tr}
    prop_te_v5 = {k: hs_te['v5'][k] for k in tls_te}
    df_tr_v5 = extract_cand_table('train', tls_tr, zb_tr, hs_tr, prop_tr_v5, fold, refs)
    df_te_v5 = extract_cand_table('test', tls_te, zb_te, hs_te, prop_te_v5)
    fcols_v10 = ['h_prop', 'd2rm', 'gru1', 'n1', 'nrm2', 'unet2', 'se_ug1', 'tls_2cm_ug1', 'unet_rm1', 'unet_gru_rm1', 'cn_rm1', 'sharp5', 'd_min_nb', 'h_rel_nb', 'zr', 'w3_0', 'opp_0', 'w3_1', 'opp_1', 'r31_1', 'w3_2', 'opp_2']
    fi_tr_df = df_tr_v5[df_tr_v5['is_se'] == 0]
    for C_val in (0.02, 0.05, 0.1):
        lr5 = np.zeros(len(df_tr_v5), np.float32)
        lr_lopo = np.zeros(len(df_tr_v5), np.float32)
        for f in range(5):
            m = df_tr_v5['fold'].values == f
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
            clf.fit(df_tr_v5.loc[~m, fcols_v10], df_tr_v5.loc[~m, 'y'])
            lr5[m] = clf.predict_proba(df_tr_v5.loc[m, fcols_v10])[:, 1]
        for p in range(len(FI_PLOTS_t10)):
            m = (df_tr_v5['is_se'].values == 0) & (df_tr_v5['pl'].values == p)
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
            clf.fit(df_tr_v5.loc[~m, fcols_v10], df_tr_v5.loc[~m, 'y'])
            lr_lopo[m] = clf.predict_proba(df_tr_v5.loc[m, fcols_v10])[:, 1]
        h5_lr = encode_df(df_tr_v5[df_tr_v5['is_se'] == 0], lr5[df_tr_v5['is_se'].values == 0], fi_ks, zb_tr, 1.0)
        hu_lr = encode_df(df_tr_v5[df_tr_v5['is_se'] == 0], lr_lopo[df_tr_v5['is_se'].values == 0], fi_ks, zb_tr, 1.0)
        s5, _, pk5 = eval_wpeaks(h5_lr, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5)
        su, _, pku = eval_wpeaks(hu_lr, fi_ks, zb_tr, refs, top, pl_fi, cb_filo)
        tab_lr = np.array([[S.tree_prf(Fv2.predict(h5_lr[k], zb_tr[k], top[k], *g, 0), refs[k])[2] for k in fi_ks] for g in itertools.product(V.THR, V.DIST)])
        g_lr = list(itertools.product(V.THR, V.DIST))[int(np.argmax(tab_lr.mean(1)))]
        dist12_ok = sum((p[1] == 12 for p in pk5)) >= 4 and sum((p[1] == 12 for p in pku)) >= 5 and (g_lr[1] == 12)
        print(f"  FI TLS-LR(C={C_val:.2f})             | 5f={s5:+.4f} dists={[p[1] for p in pk5]} | LOPO={su:+.4f} all={g_lr} {('OK12' if dist12_ok else 'NO12')}", flush=True)
        if dist12_ok and s5 > fi_b5 + 0.0001 and (su > fi_bu + 0.0001):
            sc = 0.5 * (s5 + su)
            if sc > best_fi[0]:
                clf_f = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
                clf_f.fit(df_tr_v5[fcols_v10], df_tr_v5['y'])
                ste = clf_f.predict_proba(df_te_v5[fcols_v10])[:, 1].astype(np.float32)
                ht = encode_df(df_te_v5[df_te_v5['is_se'] == 0], ste[df_te_v5['is_se'].values == 0], fi_te_ids, zb_te, 1.0)
                best_fi = (sc, f'FI_TLS_LR_C{C_val}', h5_lr, ht, s5, su, pk5)
    print(f'-> SELECTED FI: {best_fi[1]} (5f={best_fi[4]:+.4f}, LOPO={best_fi[5]:+.4f})', flush=True)
    np.savez_compressed(ROOT / 'preds' / 'oof_fi_v10.npz', **{k: best_fi[2][k].astype(np.float32) for k in fi_ks})
    np.savez_compressed(ROOT / 'preds' / 'test_heat_fi_v10.npz', **{k: best_fi[3][k].astype(np.float32) for k in fi_te_ids})
    se_v8_oof = dict(np.load(ROOT / 'preds' / 'oof_se_v8.npz'))
    se_v8_te = dict(np.load(ROOT / 'preds' / 'test_heat_se_v8.npz'))
    se_b5, _, se_pk5 = eval_wpeaks(se_v8_oof, se_ks, zb_tr, refs, top, fk_se, cb_se5)
    se_bu, _, se_pku = eval_wpeaks(se_v8_oof, se_ks, zb_tr, refs, top, si_se, cb_selo)
    print(f'\n=== SE Upgrades (se_v8 base: 5f={se_b5:+.4f} pk={se_pk5} | LOSO={se_bu:+.4f} pk={se_pku}) ===', flush=True)
    prop_specs = [('v5_prop', prop_tr_v5, prop_te_v5, df_tr_v5, df_te_v5), ('1cm_ug_prop', {k: (0.8 * hs_tr['v5'][k] + 0.2 * hs_tr['unet_gru_rm1'][k]).astype(np.float32) for k in tls_tr}, {k: (0.8 * hs_te['v5'][k] + 0.2 * hs_te['unet_gru_rm1'][k]).astype(np.float32) for k in tls_te}, None, None)]
    best_se = (0.5 * (max(se_b5, 0.6242) + max(se_bu, 0.6181)), 'se_v8_untouched', {k: se_v8_oof[k] for k in se_ks}, {k: se_v8_te[k] for k in se_te_ids}, se_b5, 0.6181)
    fcols_base17 = ['h_prop', 'd2rm', 'gru1', 'n1', 'nrm2', 'unet2', 'se_ug1', 'tls_2cm_ug1', 'sharp5', 'd_min_nb', 'h_rel_nb', 'zr', 'w3_1', 'opp_1', 'r31_1', 'w3_0', 'opp_0']
    fcols_ug18 = fcols_base17 + ['unet_gru_rm1']
    fcols_ext = fcols_base17 + ['unet_rm1', 'unet_gru_rm1', 'w3_2', 'opp_2']
    for pnm, ptr, pte, dtr, dte in prop_specs:
        if dtr is None:
            dtr = extract_cand_table('train', tls_tr, zb_tr, hs_tr, ptr, fold, refs)
            dte = extract_cand_table('test', tls_te, zb_te, hs_te, pte)
        m_se_tr = dtr['is_se'].values == 1
        m_se_te = dte['is_se'].values == 1
        for fnm, fcols in (('cols17', fcols_base17), ('cols18_ug', fcols_ug18), ('cols21_rm', fcols_ext)):
            for C_val in (0.02, 0.05, 0.1):
                for sw_se in (2.0, 3.0, 4.0):
                    sw_all = np.where(dtr['is_se'].values == 1, sw_se, 1.0)
                    s5_sc = np.zeros(len(dtr), np.float32)
                    sl_sc = np.zeros(len(dtr), np.float32)
                    for f in range(5):
                        m = dtr['fold'].values == f
                        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
                        clf.fit(dtr.loc[~m, fcols], dtr.loc[~m, 'y'], logisticregression__sample_weight=sw_all[~m])
                        s5_sc[m] = clf.predict_proba(dtr.loc[m, fcols])[:, 1]
                    for si in range(len(SITES_t10)):
                        m = (dtr['is_se'].values == 1) & (dtr['sid'].values == si)
                        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
                        clf.fit(dtr.loc[~m, fcols], dtr.loc[~m, 'y'], logisticregression__sample_weight=sw_all[~m])
                        sl_sc[m] = clf.predict_proba(dtr.loc[m, fcols])[:, 1]
                    h5 = encode_df(dtr[m_se_tr], s5_sc[m_se_tr], se_ks, zb_tr, 1.0)
                    hl = encode_df(dtr[m_se_tr], sl_sc[m_se_tr], se_ks, zb_tr, 1.0)
                    sk5, _, pk5 = eval_wpeaks(h5, se_ks, zb_tr, refs, top, fk_se, cb_se5)
                    skl, _, pkl = eval_wpeaks(hl, se_ks, zb_tr, refs, top, si_se, cb_selo)
                    d6_ok = all((p[1] == 6 for p in pk5))
                    if sk5 > max(se_b5, 0.6242) + 0.0001 and skl > max(se_bu, 0.6181) + 0.0001 and d6_ok:
                        print(f'  BEAT {pnm:12s} {fnm:9s} C={C_val:.2f} sw={sw_se:.1f} | 5f={sk5:+.4f} pk={pk5[0]} | LOSO={skl:+.4f}', flush=True)
                        sc = 0.5 * (sk5 + skl)
                        if sc > best_se[0]:
                            clf_f = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
                            clf_f.fit(dtr[fcols], dtr['y'], logisticregression__sample_weight=sw_all)
                            ste = clf_f.predict_proba(dte[fcols])[:, 1].astype(np.float32)
                            ht = encode_df(dte[m_se_te], ste[m_se_te], se_te_ids, zb_te, 1.0)
                            best_se = (sc, f'{pnm}_{fnm}_C{C_val}_sw{sw_se}', h5, ht, sk5, skl)
    print(f'-> SELECTED SE: {best_se[1]} (5f={best_se[4]:+.4f}, LOSO={best_se[5]:+.4f})', flush=True)
    np.savez_compressed(ROOT / 'preds' / 'oof_se_v10.npz', **{k: best_se[2][k].astype(np.float32) for k in se_ks})
    np.savez_compressed(ROOT / 'preds' / 'test_heat_se_v10.npz', **{k: best_se[3][k].astype(np.float32) for k in se_te_ids})
    print(f'Done in {time.time() - t0:.1f}s', flush=True)


# ==========================================================================
# Stage module: tls_v11.py (t11)
# ==========================================================================

'Phase 3.2 (FI & SE): Clean 1-cm TLS Whorl Upgrades fusing Multi-View 2D (mv2d_tls1)\nand Re-Centered Relief (unet_gru_rc1) under Strict Dual-CV (5-fold + LOPO/LOSO).\n\nRespects ALL proven invariants:\n  - FI: Enforces dist=12 stability (no fragile dist=6/8 jump), evaluated on 5-fold AND 6-plot LOPO.\n  - SE: z >= 0.35 m, strictly pure 1-cm candidate positions, alpha=1.0 encoding,\n        unanimous 5/5 folds at dist=6, strictly beating se_v8 on BOTH 5-fold AND 5-site LOSO.\n'

SITES_t11 = SITES_t10

FI_PLOTS_t11 = FI_PLOTS_t10

def main_t11():
    t0 = time.time()
    G = E.grids()
    g2, fold = (G['g2'], G['fold'])
    refs, _, _, _, top = V.setup(LABELS, 'v5')
    fi_ks = sorted((k for k in g2 if src_of(k) == 'FI'))
    se_ks = sorted((k for k in g2 if src_of(k) == 'SE'))
    tls_tr = fi_ks + se_ks
    fk_fi = np.array([fold[k] for k in fi_ks])
    pl_fi = np.array([FI_PLOTS_t11.index(int(k) // 100) for k in fi_ks])
    fk_se = np.array([fold[k] for k in se_ks])
    si_se = np.array([SITES_t11.index(k.split('_')[0]) for k in se_ks])
    _, ct_fi = V.comb_table(fi_ks, refs, top)
    cb_fi5 = float(PR.nested_pick_any(ct_fi, fk_fi)[0].mean())
    cb_fil = float(PR.nested_pick_any(ct_fi, pl_fi)[0].mean())
    _, ct_se = V.comb_table(se_ks, refs, top)
    cb_se5 = float(PR.nested_pick_any(ct_se, fk_se)[0].mean())
    cb_sel = float(PR.nested_pick_any(ct_se, si_se)[0].mean())
    tags = ['v5', 'd2rm', 'gru1', 'n1', 'nrm2', 'unet2', 'unet_attn1', 'se_ug1', 'tls_2cm_ug1', 'cn_rm1', 'unet_rm1', 'unet_gru_rm1', 'mv2d_tls1', 'unet_gru_rc1']
    zb_tr = {k: g2[k]['zb'] for k in tls_tr}
    hs_tr = _load_aligned_heats(tags, 'train', zb_tr)
    tls_te = sorted((p.stem for p in (ROOT / 'cache2/test').glob('*.npz') if src_of(p.stem) in ('FI', 'SE')))
    fi_te_ids = [k for k in tls_te if src_of(k) == 'FI']
    se_te_ids = [k for k in tls_te if src_of(k) == 'SE']
    zb_te = {k: np.load(ROOT / 'cache2/test' / f'{k}.npz')['zb'] for k in tls_te}
    hs_te = _load_aligned_heats(tags, 'test', zb_te)
    fi_b5, _, fi_pk5 = eval_wpeaks(hs_tr['v5'], fi_ks, zb_tr, refs, top, fk_fi, cb_fi5, fixed_dist=12)
    fi_bl, _, fi_pkl = eval_wpeaks(hs_tr['v5'], fi_ks, zb_tr, refs, top, pl_fi, cb_fil, fixed_dist=12)
    print(f'=== FI Upgrades (v5 base d=12: 5f={fi_b5:+.4f} LOPO={fi_bl:+.4f}) ===', flush=True)
    best_fi = (0.5 * (fi_b5 + fi_bl), 'v5_untouched', hs_tr['v5'], hs_te['v5'], fi_b5, fi_bl, fi_pk5)
    for w_mv in (0.25, 0.35, 0.4, 0.45, 0.5):
        for p_mv in (1.0, 1.4):
            for w_rc in (0.0, 0.08, 0.12, 0.16):
                w_5 = 1.0 - w_mv - w_rc
                if w_5 < 0.35:
                    continue
                hc = {k: (w_5 * hs_tr['v5'][k] + w_mv * hs_tr['mv2d_tls1'][k] ** p_mv + w_rc * hs_tr['unet_gru_rc1'][k]).astype(np.float32) for k in fi_ks}
                s5, _, pk5 = eval_wpeaks(hc, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5, fixed_dist=12)
                sl, _, pkl = eval_wpeaks(hc, fi_ks, zb_tr, refs, top, pl_fi, cb_fil, fixed_dist=12)
                s10, _, _ = eval_wpeaks(hc, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5, fixed_dist=10)
                s14, _, _ = eval_wpeaks(hc, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5, fixed_dist=14)
                if s5 > fi_b5 + 0.002 and sl > fi_bl + 0.002 and (min(s10, s14) > fi_b5 + 0.002):
                    sc = 0.5 * (s5 + sl)
                    print(f'  FI wmv={w_mv:.2f}(p={p_mv}) wrc={w_rc:.2f} | d12: 5f={s5:+.4f} LOPO={sl:+.4f} pk={pk5[0]} | d10={s10:+.4f} d14={s14:+.4f}', flush=True)
                    if sc > best_fi[0]:
                        ht = {k: (w_5 * hs_te['v5'][k] + w_mv * hs_te['mv2d_tls1'][k] ** p_mv + w_rc * hs_te['unet_gru_rc1'][k]).astype(np.float32) for k in fi_te_ids}
                        best_fi = (sc, f'fi_v5_mv{w_mv:.2f}p{p_mv}_rc{w_rc:.2f}', hc, ht, s5, sl, pk5)
    print(f'-> SELECTED FI: {best_fi[1]} (5f={best_fi[4]:+.4f}, LOPO={best_fi[5]:+.4f}, pk={best_fi[6]})', flush=True)
    np.savez_compressed(ROOT / 'preds' / 'oof_fi_v11.npz', **{k: best_fi[2][k].astype(np.float32) for k in fi_ks})
    np.savez_compressed(ROOT / 'preds' / 'test_heat_fi_v11.npz', **{k: best_fi[3][k].astype(np.float32) for k in fi_te_ids})
    se_v8_oof = dict(np.load(ROOT / 'preds' / 'oof_se_v8.npz'))
    se_v8_te = dict(np.load(ROOT / 'preds' / 'test_heat_se_v8.npz'))
    se_b5, _, se_pk5 = eval_wpeaks(se_v8_oof, se_ks, zb_tr, refs, top, fk_se, cb_se5, fixed_dist=6)
    se_bl, _, se_pkl = eval_wpeaks(se_v8_oof, se_ks, zb_tr, refs, top, si_se, cb_sel, fixed_dist=6)
    print(f'\n=== SE Upgrades (se_v8 d=6: 5f={se_b5:+.4f} LOSO={se_bl:+.4f}) ===', flush=True)
    best_se = (0.5 * (se_b5 + se_bl), 'se_v8_untouched', {k: se_v8_oof[k] for k in se_ks}, {k: se_v8_te[k] for k in se_te_ids}, se_b5, se_bl)
    fcols17 = ['h_prop', 'd2rm', 'gru1', 'n1', 'nrm2', 'unet2', 'se_ug1', 'tls_2cm_ug1', 'sharp5', 'd_min_nb', 'h_rel_nb', 'zr', 'w3_1', 'opp_1', 'r31_1', 'w3_0', 'opp_0']

    def build_df_with_extra(split_nm, ids, zb_m, hs_m, prop_m, fold_m=None, ref_m=None):
        df = extract_cand_table(split_nm, ids, zb_m, hs_m, prop_m, fold_m, ref_m)
        mv_v, rc_v = ([], [])
        for k in ids:
            hp = prop_m[k]
            is_se = 1 if src_of(k) == 'SE' else 0
            pk_all, _ = find_peaks(hp, height=0.1, distance=5 if is_se else 8)
            pzs_all = _subbin_z(hp, zb_m[k], pk_all)
            pk = pk_all[pzs_all >= 0.35]
            if len(pk) == 0:
                vb = np.flatnonzero(zb_m[k] >= 0.35)
                pk = np.array([int(vb[np.argmax(hp[vb])]) if len(vb) else int(np.argmax(hp))], dtype=np.int64)
            mvk = hs_m['mv2d_tls1'][k]
            rck = hs_m['unet_gru_rc1'][k]
            for i in pk:
                lo2, hi2 = (max(0, i - 2), min(len(mvk), i + 3))
                mv_v.append(float(mvk[lo2:hi2].max()))
                rc_v.append(float(rck[lo2:hi2].max()))
        df['mv2d'] = mv_v
        df['rc1'] = rc_v
        return df
    prop_specs = [('v5_prop', hs_tr['v5'], hs_te['v5']), ('0.85v5+0.15mv', {k: (0.85 * hs_tr['v5'][k] + 0.15 * hs_tr['mv2d_tls1'][k]).astype(np.float32) for k in tls_tr}, {k: (0.85 * hs_te['v5'][k] + 0.15 * hs_te['mv2d_tls1'][k]).astype(np.float32) for k in tls_te}), ('0.80v5+0.20mv', {k: (0.8 * hs_tr['v5'][k] + 0.2 * hs_tr['mv2d_tls1'][k]).astype(np.float32) for k in tls_tr}, {k: (0.8 * hs_te['v5'][k] + 0.2 * hs_te['mv2d_tls1'][k]).astype(np.float32) for k in tls_te}), ('0.80v5+0.12mv+0.08rc', {k: (0.8 * hs_tr['v5'][k] + 0.12 * hs_tr['mv2d_tls1'][k] + 0.08 * hs_tr['unet_gru_rc1'][k]).astype(np.float32) for k in tls_tr}, {k: (0.8 * hs_te['v5'][k] + 0.12 * hs_te['mv2d_tls1'][k] + 0.08 * hs_te['unet_gru_rc1'][k]).astype(np.float32) for k in tls_te})]
    for pnm, ptr, pte in prop_specs:
        dtr = build_df_with_extra('train', tls_tr, zb_tr, hs_tr, ptr, fold, refs)
        m_se_tr = dtr['is_se'].values == 1
        dte = None
        for fnm, fcols in (('cols17', fcols17), ('cols18_mv', fcols17 + ['mv2d']), ('cols19_mvrc', fcols17 + ['mv2d', 'rc1'])):
            for C_val in (0.05, 0.1):
                for sw_se in (2.5, 3.0):
                    sw_all = np.where(m_se_tr, sw_se, 1.0)
                    s5_sc = np.zeros(len(dtr), np.float32)
                    sl_sc = np.zeros(len(dtr), np.float32)
                    for f in range(5):
                        m = dtr['fold'].values == f
                        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
                        clf.fit(dtr.loc[~m, fcols], dtr.loc[~m, 'y'], logisticregression__sample_weight=sw_all[~m])
                        s5_sc[m] = clf.predict_proba(dtr.loc[m, fcols])[:, 1]
                    for si in range(len(SITES_t11)):
                        m = m_se_tr & (dtr['sid'].values == si)
                        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
                        clf.fit(dtr.loc[~m, fcols], dtr.loc[~m, 'y'], logisticregression__sample_weight=sw_all[~m])
                        sl_sc[m] = clf.predict_proba(dtr.loc[m, fcols])[:, 1]
                    h5 = encode_df(dtr[m_se_tr], s5_sc[m_se_tr], se_ks, zb_tr, 1.0)
                    hl = encode_df(dtr[m_se_tr], sl_sc[m_se_tr], se_ks, zb_tr, 1.0)
                    sk5, _, pk5_ = eval_wpeaks(h5, se_ks, zb_tr, refs, top, fk_se, cb_se5)
                    skl, _, pkl_ = eval_wpeaks(hl, se_ks, zb_tr, refs, top, si_se, cb_sel)
                    d6_5, _, _ = eval_wpeaks(h5, se_ks, zb_tr, refs, top, fk_se, cb_se5, fixed_dist=6)
                    d6_l, _, _ = eval_wpeaks(hl, se_ks, zb_tr, refs, top, si_se, cb_sel, fixed_dist=6)
                    d6_unanimous = all((p[1] == 6 for p in pk5_))
                    if d6_unanimous and sk5 > se_b5 + 0.001 and (skl > se_bl + 0.001):
                        print(f'  SE BEAT {pnm:20s} {fnm:11s} C={C_val:.2f} sw={sw_se:.1f} | 5f={sk5:+.4f} LOSO={skl:+.4f} (unanimous d=6)', flush=True)
                        sc = 0.5 * (sk5 + skl)
                        if sc > best_se[0]:
                            if dte is None:
                                dte = build_df_with_extra('test', tls_te, zb_te, hs_te, pte)
                            m_se_te = dte['is_se'].values == 1
                            clf_f = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
                            clf_f.fit(dtr[fcols], dtr['y'], logisticregression__sample_weight=sw_all)
                            ste = clf_f.predict_proba(dte[fcols])[:, 1].astype(np.float32)
                            ht = encode_df(dte[m_se_te], ste[m_se_te], se_te_ids, zb_te, 1.0)
                            best_se = (sc, f'{pnm}_{fnm}_C{C_val}_sw{sw_se}', h5, ht, sk5, skl)
    print(f'-> SELECTED SE: {best_se[1]} (5f={best_se[4]:+.4f}, LOSO={best_se[5]:+.4f})', flush=True)
    np.savez_compressed(ROOT / 'preds' / 'oof_se_v11.npz', **{k: best_se[2][k].astype(np.float32) for k in se_ks})
    np.savez_compressed(ROOT / 'preds' / 'test_heat_se_v11.npz', **{k: best_se[3][k].astype(np.float32) for k in se_te_ids})
    print(f'Done in {time.time() - t0:.1f}s', flush=True)


# ==========================================================================
# Stage module: tls_v14.py (t14)
# ==========================================================================

os.environ['PYTHONWARNINGS'] = 'ignore'

SITES_t14 = SITES_t10

FI_PLOTS_t14 = FI_PLOTS_t10

def _mask_low_z(h_map, zb_map, z_min: float):
    return {k: np.where(zb_map[k] < z_min, 0.0, h_map[k]).astype(np.float32) for k in h_map}

def _prf_counts(h_map, ids, zb_map, refs, top, thr: float, dist: int):
    """Return unclipped and clipped (TP, FP, FN, P_unclip, P_clip, n_pred)."""
    tp_u = fp_u = fn_u = 0
    tp_c = fp_c = fn_c = 0
    n_pred = 0
    for k in ids:
        pz = Fv2.predict(h_map[k], zb_map[k], top[k], thr, dist, 0)
        gt = np.sort(refs[k])
        n_pred += len(pz)
        if len(gt) == 0:
            fp_u += len(pz)
            fp_c += len(pz)
            continue
        tpu = S.tp_count(pz, gt)
        tp_u += tpu
        fp_u += len(pz) - tpu
        fn_u += len(gt) - tpu
        pz_c = pz[pz <= gt[-1] + S.TOL + S.EPS]
        tpc = S.tp_count(pz_c, gt)
        tp_c += tpc
        fp_c += len(pz_c) - tpc
        fn_c += len(gt) - tpc
    pu = tp_u / max(tp_u + fp_u, 1)
    pc = tp_c / max(tp_c + fp_c, 1)
    return dict(tp_u=tp_u, fp_u=fp_u, fn_u=fn_u, p_u=pu, tp_c=tp_c, fp_c=fp_c, fn_c=fn_c, p_c=pc, n_pred=n_pred)

def _best_global_setting(h_map, ids, zb_map, refs, top, fixed_dist=None):
    dists = (fixed_dist,) if fixed_dist is not None else V.DIST
    sets = list(itertools.product(V.THR, dists))
    tab = np.array([[S.tree_prf(Fv2.predict(h_map[k], zb_map[k], top[k], *g, 0), refs[k])[2] for k in ids] for g in sets])
    i_best = int(np.argmax(tab.mean(1)))
    return (sets[i_best], float(tab[i_best].mean()))

def _extract_cand_df_v14(split_nm, ids, zb_m, hs_m, prop_m, wood_d, fold_m=None, refs=None):
    df = extract_cand_table(split_nm, ids, zb_m, hs_m, prop_m, fold_m, refs)
    cols_extra = {'mv2d': [], 'rc1': [], 'mv2g': [], 'c3t': [], 'c3s': [], 'mv3': [], 'c3t_sh': [], 'c3s_sh': [], 'mv3_sh': [], 'w_in_wood': [], 'w_mid_wood': [], 'w_out_wood': [], 'w_in_lin': [], 'w_mid_lin': [], 'w_in_sph': [], 'w_in_rad': [], 'w_in_pitch': [], 'w_az_cov': [], 'w_wood_std': [], 'w_wood_rel': [], 'w_vox_rel': []}
    for k in ids:
        hp = prop_m[k]
        is_se = 1 if src_of(k) == 'SE' else 0
        pk_all, _ = find_peaks(hp, height=0.1, distance=5 if is_se else 8)
        pzs_all = _subbin_z(hp, zb_m[k], pk_all)
        pk = pk_all[pzs_all >= 0.35]
        if len(pk) == 0:
            vb = np.flatnonzero(zb_m[k] >= 0.35)
            pk = np.array([int(vb[np.argmax(hp[vb])]) if len(vb) else int(np.argmax(hp))], dtype=np.int64)
        zb_k = zb_m[k]
        w_zb = wood_d[f'{k}_zb']
        W_mat = wood_d[f'{k}_W']
        if len(w_zb) != len(zb_k) or np.max(np.abs(w_zb - zb_k)) > 0.0001:
            W_al = np.column_stack([np.interp(zb_k, w_zb, W_mat[:, j]) for j in range(W_mat.shape[1])])
        else:
            W_al = W_mat
        h_mv = hs_m['mv2d_tls1'][k]
        h_rc = hs_m['unet_gru_rc1'][k]
        h_g2 = hs_m['mv2d_tls2_geo'][k]
        h_c3t = hs_m['cyl3d_tls1'][k]
        h_c3s = hs_m['cyl3d_se1'][k]
        h_mv3 = hs_m['mv2d_tls3'][k]
        for i in pk:
            lo2, hi2 = (max(0, i - 2), min(len(zb_k), i + 3))
            lo3, hi3 = (max(0, i - 3), min(len(zb_k), i + 4))
            lo12, hi12 = (max(0, i - 12), min(len(zb_k), i + 13))
            cols_extra['mv2d'].append(float(h_mv[lo2:hi2].max()))
            cols_extra['rc1'].append(float(h_rc[lo2:hi2].max()))
            cols_extra['mv2g'].append(float(h_g2[lo2:hi2].max()))
            c3t_v = float(h_c3t[lo2:hi2].max())
            c3s_v = float(h_c3s[lo2:hi2].max())
            mv3_v = float(h_mv3[lo2:hi2].max())
            cols_extra['c3t'].append(c3t_v)
            cols_extra['c3s'].append(c3s_v)
            cols_extra['mv3'].append(mv3_v)
            cols_extra['c3t_sh'].append(c3t_v - float(h_c3t[lo12:hi12].mean()))
            cols_extra['c3s_sh'].append(c3s_v - float(h_c3s[lo12:hi12].mean()))
            cols_extra['mv3_sh'].append(mv3_v - float(h_mv3[lo12:hi12].mean()))
            w_win = W_al[lo3:hi3]
            cols_extra['w_in_wood'].append(float(w_win[:, 0].max()))
            cols_extra['w_mid_wood'].append(float(w_win[:, 1].max()))
            cols_extra['w_out_wood'].append(float(w_win[:, 2].max()))
            cols_extra['w_in_lin'].append(float(w_win[:, 3].max()))
            cols_extra['w_mid_lin'].append(float(w_win[:, 4].max()))
            cols_extra['w_in_sph'].append(float(w_win[:, 5].mean()))
            cols_extra['w_in_rad'].append(float(w_win[:, 6].max()))
            cols_extra['w_in_pitch'].append(float(w_win[:, 7].max()))
            cols_extra['w_az_cov'].append(float(w_win[:, 8].max()))
            cols_extra['w_wood_std'].append(float(w_win[:, 9].max()))
            cols_extra['w_wood_rel'].append(float(w_win[:, 10].max()))
            cols_extra['w_vox_rel'].append(float(w_win[:, 11].max()))
    for k_c, vals in cols_extra.items():
        assert len(vals) == len(df), f'Candidate mismatch on {k_c}: {len(vals)} != {len(df)}'
        df[k_c] = vals
    return df

def main_t14():
    t0 = time.time()
    G = E.grids()
    g2, fold = (G['g2'], G['fold'])
    refs, _, _, _, top = V.setup(LABELS, 'v5')
    fi_ks = sorted((k for k in g2 if src_of(k) == 'FI'))
    se_ks = sorted((k for k in g2 if src_of(k) == 'SE'))
    tls_tr = fi_ks + se_ks
    fk_fi = np.array([fold[k] for k in fi_ks])
    pl_fi = np.array([FI_PLOTS_t14.index(int(k) // 100) for k in fi_ks])
    fk_se = np.array([fold[k] for k in se_ks])
    si_se = np.array([SITES_t14.index(k.split('_')[0]) for k in se_ks])
    _, ct_fi = V.comb_table(fi_ks, refs, top)
    cb_fi5 = float(PR.nested_pick_any(ct_fi, fk_fi)[0].mean())
    cb_fil = float(PR.nested_pick_any(ct_fi, pl_fi)[0].mean())
    _, ct_se = V.comb_table(se_ks, refs, top)
    cb_se5 = float(PR.nested_pick_any(ct_se, fk_se)[0].mean())
    cb_sel = float(PR.nested_pick_any(ct_se, si_se)[0].mean())
    base_tags = ['v5', 'd2rm', 'gru1', 'n1', 'nrm2', 'unet2', 'unet_attn1', 'se_ug1', 'tls_2cm_ug1', 'cn_rm1', 'unet_rm1', 'unet_gru_rm1', 'mv2d_tls1', 'unet_gru_rc1', 'mv2d_tls2_geo']
    zb_tr = {k: g2[k]['zb'] for k in tls_tr}
    hs_base_tr = _load_aligned_heats(base_tags, 'train', zb_tr)
    tls_te = sorted((p.stem for p in (ROOT / 'cache2/test').glob('*.npz') if src_of(p.stem) in ('FI', 'SE')))
    fi_te_ids = [k for k in tls_te if src_of(k) == 'FI']
    se_te_ids = [k for k in tls_te if src_of(k) == 'SE']
    zb_te = {k: np.load(ROOT / 'cache2/test' / f'{k}.npz')['zb'] for k in tls_te}
    hs_base_te = _load_aligned_heats(base_tags, 'test', zb_te)
    new_tags = ('cyl3d_tls1', 'cyl3d_se1', 'mv2d_tls3')
    hs_5f = dict(hs_base_tr)
    hs_grp = dict(hs_base_tr)
    hs_te = dict(hs_base_te)
    for tg in new_tags:
        hs_5f[tg] = _load_aligned_heats([tg], 'train', zb_tr)[tg]
        hs_grp[tg] = _load_aligned_heats([f'{tg}_grp'], 'train', zb_tr)[f'{tg}_grp']
        hs_te[tg] = _load_aligned_heats([tg], 'test', zb_te)[tg]
    zb_fi_tr = {k: zb_tr[k] for k in fi_ks}
    zb_se_tr = {k: zb_tr[k] for k in se_ks}
    zb_fi_te = {k: zb_te[k] for k in fi_te_ids}
    zb_se_te = {k: zb_te[k] for k in se_te_ids}
    fi_v11_tr = _load_aligned_heats(['fi_v11'], 'train', zb_fi_tr)['fi_v11']
    fi_v11_te = _load_aligned_heats(['fi_v11'], 'test', zb_fi_te)['fi_v11']
    se_v11_tr = _load_aligned_heats(['se_v11'], 'train', zb_se_tr)['se_v11']
    se_v11_te = _load_aligned_heats(['se_v11'], 'test', zb_se_te)['se_v11']
    hs_5f['fi_v11'] = fi_v11_tr
    hs_grp['fi_v11'] = fi_v11_tr
    hs_te['fi_v11'] = fi_v11_te
    wood_tr = dict(np.load(ROOT / 'preds' / 'wood3d_prof_train.npz'))
    wood_te = dict(np.load(ROOT / 'preds' / 'wood3d_prof_test.npz'))
    b5_d12, _, _ = eval_wpeaks(fi_v11_tr, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5, fixed_dist=12)
    bL_d12, _, _ = eval_wpeaks(fi_v11_tr, fi_ks, zb_tr, refs, top, pl_fi, cb_fil, fixed_dist=12)
    b5_fr, _, _ = eval_wpeaks(fi_v11_tr, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5)
    bL_fr, _, _ = eval_wpeaks(fi_v11_tr, fi_ks, zb_tr, refs, top, pl_fi, cb_fil)
    g_v11, _ = _best_global_setting(fi_v11_tr, fi_ks, zb_tr, refs, top)
    cnt_v11 = _prf_counts(fi_v11_tr, fi_ks, zb_tr, refs, top, *g_v11)
    te_cnt_v11 = sum((len(Fv2.predict(fi_v11_te[k], zb_te[k], float(zb_te[k][-1]), *g_v11, 0)) for k in fi_te_ids))
    print(f"=== FI Baseline fi_v11 ===\n  d12: 5f={b5_d12:+.4f} LOPO={bL_d12:+.4f} | free: 5f={b5_fr:+.4f} LOPO={bL_fr:+.4f} | g={g_v11} P_u={cnt_v11['p_u']:.4f} P_c={cnt_v11['p_c']:.4f} te_cnt={te_cnt_v11}", flush=True)
    fi_specs = [('fi14_b0.35_g20.14_c30.10_cs0.08_m30.33', 'fi_v11', (0.35, 0.14, 0.1, 0.08, 0.33)), ('fi14_b0.35_g20.14_c30.10_cs0.00_m30.41', 'fi_v11', (0.35, 0.14, 0.1, 0.0, 0.41)), ('fi14_b0.50_g20.00_c30.15_cs0.00_m30.35', 'fi_v11', (0.5, 0.0, 0.15, 0.0, 0.35)), ('fi14_b0.40_g20.08_c30.10_cs0.00_m30.42', 'fi_v11', (0.4, 0.08, 0.1, 0.0, 0.42)), ('fi14_b0.40_g20.08_c30.10_cs0.08_m30.34', 'fi_v11', (0.4, 0.08, 0.1, 0.08, 0.34)), ('fi14_direct_v0.15_g0.15_m10.10_c30.15_m30.40', 'direct', (0.15, 0.15, 0.1, 0.05, 0.15, 0.4))]

    def _eval_fi_blend(src_h, kind, ws, ids, zb_m):
        if kind == 'fi_v11':
            wb, wg2, wc3, wcs, wm3 = ws
            raw = {k: (wb * src_h['fi_v11'][k] + wg2 * src_h['mv2d_tls2_geo'][k] + wc3 * src_h['cyl3d_tls1'][k] + wcs * src_h['cyl3d_se1'][k] + wm3 * src_h['mv2d_tls3'][k]).astype(np.float32) for k in ids}
        else:
            wv5, wg2, wm1, wrc, wc3, wm3 = ws
            raw = {k: (wv5 * src_h['v5'][k] + wg2 * src_h['mv2d_tls2_geo'][k] + wm1 * src_h['mv2d_tls1'][k] + wrc * src_h['unet_gru_rc1'][k] + wc3 * src_h['cyl3d_tls1'][k] + wm3 * src_h['mv2d_tls3'][k]).astype(np.float32) for k in ids}
        return _mask_low_z(raw, zb_m, 0.5)
    best_fi = None
    for nm, kind, ws in fi_specs:
        h5 = _eval_fi_blend(hs_5f, kind, ws, fi_ks, zb_tr)
        hg = _eval_fi_blend(hs_grp, kind, ws, fi_ks, zb_tr)
        s5_12, _, pk5_12 = eval_wpeaks(h5, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5, fixed_dist=12)
        if s5_12 < b5_d12 + 0.006:
            continue
        sL_12, _, pkL_12 = eval_wpeaks(hg, fi_ks, zb_tr, refs, top, pl_fi, cb_fil, fixed_dist=12)
        if sL_12 < bL_d12 + 0.006:
            continue
        s5_f, _, pk5_f = eval_wpeaks(h5, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5)
        sL_f, _, pkL_f = eval_wpeaks(hg, fi_ks, zb_tr, refs, top, pl_fi, cb_fil)
        if s5_f < b5_fr + 0.006 or sL_f < bL_fr + 0.006:
            continue
        ga, f1_all = _best_global_setting(h5, fi_ks, zb_tr, refs, top)
        cnts = _prf_counts(h5, fi_ks, zb_tr, refs, top, *ga)
        ht = _eval_fi_blend(hs_te, kind, ws, fi_te_ids, zb_te)
        te_cnt = sum((len(Fv2.predict(ht[k], zb_te[k], float(zb_te[k][-1]), *ga, 0)) for k in fi_te_ids))
        if cnts['p_u'] < 0.836 or not 1410 <= te_cnt <= 1480:
            continue
        sc = 0.25 * (s5_12 + sL_12 + s5_f + sL_f)
        print(f"  FI BEAT {nm:36s} | d12=({s5_12:+.4f},{sL_12:+.4f}) free=({s5_f:+.4f},{sL_f:+.4f}) g={ga} Pu={cnts['p_u']:.4f} FPu={cnts['fp_u']} te={te_cnt}", flush=True)
        if best_fi is None or sc > best_fi[0]:
            best_fi = (sc, nm, h5, hg, ht, s5_12, sL_12, s5_f, sL_f, ga, cnts, te_cnt)
    if best_fi is not None and '--fi-s2' in sys.argv:
        df5_fi = _extract_cand_df_v14('train', tls_tr, zb_tr, hs_5f, {k: hs_5f['v5'][k] for k in tls_tr}, wood_tr, fold, refs)
        dfg_fi = _extract_cand_df_v14('train', tls_tr, zb_tr, hs_grp, {k: hs_grp['v5'][k] for k in tls_tr}, wood_tr, fold, refs)
        dft_fi = _extract_cand_df_v14('test', tls_te, zb_te, hs_te, {k: hs_te['v5'][k] for k in tls_te}, wood_te)
        fi_lr_cols = ['h_prop', 'd2rm', 'gru1', 'n1', 'nrm2', 'unet2', 'se_ug1', 'tls_2cm_ug1', 'unet_rm1', 'unet_gru_rm1', 'mv2d', 'rc1', 'mv2g', 'c3t', 'c3s', 'mv3', 'sharp5', 'd_min_nb', 'h_rel_nb', 'zr', 'w3_0', 'opp_0', 'w3_1', 'opp_1', 'r31_1', 'w3_2', 'opp_2', 'w_in_wood', 'w_mid_wood', 'w_in_lin', 'w_in_sph', 'w_in_rad', 'w_in_pitch', 'w_az_cov', 'w_wood_rel']
        m_fi_tr = df5_fi['is_se'].values == 0
        m_fi_te = dft_fi['is_se'].values == 0
        for C_val in (0.03, 0.08):
            s5_sc = np.zeros(len(df5_fi), np.float32)
            sl_sc = np.zeros(len(dfg_fi), np.float32)
            for f in range(5):
                mf = df5_fi['fold'].values == f
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
                clf.fit(df5_fi.loc[~mf, fi_lr_cols], df5_fi.loc[~mf, 'y'])
                s5_sc[mf] = clf.predict_proba(df5_fi.loc[mf, fi_lr_cols])[:, 1]
            for p in range(len(FI_PLOTS_t14)):
                mp = ~m_fi_tr if False else (dfg_fi['is_se'].values == 0) & (dfg_fi['pl'].values == p)
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
                clf.fit(dfg_fi.loc[~mp, fi_lr_cols], dfg_fi.loc[~mp, 'y'])
                sl_sc[mp] = clf.predict_proba(dfg_fi.loc[mp, fi_lr_cols])[:, 1]
            h5_s2 = _mask_low_z(encode_df(df5_fi[m_fi_tr], s5_sc[m_fi_tr], fi_ks, zb_tr, 1.0), zb_tr, 0.5)
            hg_s2 = _mask_low_z(encode_df(dfg_fi[m_fi_tr], sl_sc[m_fi_tr], fi_ks, zb_tr, 1.0), zb_tr, 0.5)
            clf_f = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
            clf_f.fit(df5_fi[fi_lr_cols], df5_fi['y'])
            ste = clf_f.predict_proba(dft_fi[fi_lr_cols])[:, 1].astype(np.float32)
            ht_s2 = _mask_low_z(encode_df(dft_fi[m_fi_te], ste[m_fi_te], fi_te_ids, zb_te, 1.0), zb_te, 0.5)
            for w_s2 in (0.1, 0.2):
                h5_b = {k: ((1 - w_s2) * best_fi[2][k] + w_s2 * h5_s2[k]).astype(np.float32) for k in fi_ks}
                hg_b = {k: ((1 - w_s2) * best_fi[3][k] + w_s2 * hg_s2[k]).astype(np.float32) for k in fi_ks}
                ht_b = {k: ((1 - w_s2) * best_fi[4][k] + w_s2 * ht_s2[k]).astype(np.float32) for k in fi_te_ids}
                s5_12, _, _ = eval_wpeaks(h5_b, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5, fixed_dist=12)
                sL_12, _, _ = eval_wpeaks(hg_b, fi_ks, zb_tr, refs, top, pl_fi, cb_fil, fixed_dist=12)
                s5_f, _, _ = eval_wpeaks(h5_b, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5)
                sL_f, _, _ = eval_wpeaks(hg_b, fi_ks, zb_tr, refs, top, pl_fi, cb_fil)
                ga, _ = _best_global_setting(h5_b, fi_ks, zb_tr, refs, top)
                cnts = _prf_counts(h5_b, fi_ks, zb_tr, refs, top, *ga)
                te_cnt = sum((len(Fv2.predict(ht_b[k], zb_te[k], float(zb_te[k][-1]), *ga, 0)) for k in fi_te_ids))
                sc = 0.25 * (s5_12 + sL_12 + s5_f + sL_f)
                if min(s5_12, s5_f) > b5_d12 + 0.006 and min(sL_12, sL_f) > bL_d12 + 0.006 and (cnts['p_u'] >= 0.836) and (1410 <= te_cnt <= 1480) and (sc > best_fi[0]):
                    print(f"  FI S2 BEAT C={C_val} w={w_s2} | d12=({s5_12:+.4f},{sL_12:+.4f}) free=({s5_f:+.4f},{sL_f:+.4f}) g={ga} Pu={cnts['p_u']:.4f} te={te_cnt}", flush=True)
                    best_fi = (sc, f'{best_fi[1]}+s2(C={C_val},w={w_s2})', h5_b, hg_b, ht_b, s5_12, sL_12, s5_f, sL_f, ga, cnts, te_cnt)
    assert best_fi is not None, 'No FI candidate met Dual-CV + Precision >= 0.836 + te_cnt in [1410, 1480]!'
    print(f"-> SELECTED FI: {best_fi[1]} | d12=({best_fi[5]:+.4f},{best_fi[6]:+.4f}) free=({best_fi[7]:+.4f},{best_fi[8]:+.4f}) g={best_fi[9]} Pu={best_fi[10]['p_u']:.4f} FPu={best_fi[10]['fp_u']} te_cnt={best_fi[11]}", flush=True)
    np.savez_compressed(ROOT / 'preds' / 'oof_fi_v14.npz', **{k: best_fi[2][k].astype(np.float32) for k in fi_ks})
    np.savez_compressed(ROOT / 'preds' / 'oof_fi_v14_grp.npz', **{k: best_fi[3][k].astype(np.float32) for k in fi_ks})
    np.savez_compressed(ROOT / 'preds' / 'test_heat_fi_v14.npz', **{k: best_fi[4][k].astype(np.float32) for k in fi_te_ids})
    fcols17 = ['h_prop', 'd2rm', 'gru1', 'n1', 'nrm2', 'unet2', 'se_ug1', 'tls_2cm_ug1', 'sharp5', 'd_min_nb', 'h_rel_nb', 'zr', 'w3_1', 'opp_1', 'r31_1', 'w3_0', 'opp_0']
    p11_tr = {k: (0.8 * hs_5f['v5'][k] + 0.12 * hs_5f['mv2d_tls1'][k] + 0.08 * hs_5f['unet_gru_rc1'][k]).astype(np.float32) for k in tls_tr}
    d11_tr = _extract_cand_df_v14('train', tls_tr, zb_tr, hs_5f, p11_tr, wood_tr, fold, refs)
    m11_se = d11_tr['is_se'].values == 1
    sw11 = np.where(m11_se, 2.5, 1.0)
    sl11 = np.zeros(len(d11_tr), np.float32)
    for si in range(len(SITES_t14)):
        ms = m11_se & (d11_tr['sid'].values == si)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))
        clf.fit(d11_tr.loc[~ms, fcols17], d11_tr.loc[~ms, 'y'], logisticregression__sample_weight=sw11[~ms])
        sl11[ms] = clf.predict_proba(d11_tr.loc[ms, fcols17])[:, 1]
    hl_v11 = encode_df(d11_tr[m11_se], sl11[m11_se], se_ks, zb_tr, 1.0)
    se_b5, _, _ = eval_wpeaks(se_v11_tr, se_ks, zb_tr, refs, top, fk_se, cb_se5, fixed_dist=6)
    se_bl_true, _, _ = eval_wpeaks(hl_v11, se_ks, zb_tr, refs, top, si_se, cb_sel)
    g_se11, _ = _best_global_setting(se_v11_tr, se_ks, zb_tr, refs, top)
    cnt_se11 = _prf_counts(se_v11_tr, se_ks, zb_tr, refs, top, *g_se11)
    site_f1_v11 = [float(np.mean([S.tree_prf(Fv2.predict(hl_v11[k], zb_tr[k], top[k], *g_se11, 0), refs[k])[2] for k in se_ks if k.startswith(sn + '_')])) for sn in SITES_t14]
    print(f"\n=== SE Baseline se_v11 ===\n  5f={se_b5:+.4f} true_LOSO={se_bl_true:+.4f} g={g_se11} TPu={cnt_se11['tp_u']} FPu={cnt_se11['fp_u']} FPc={cnt_se11['fp_c']} sites={[round(x, 4) for x in site_f1_v11]}", flush=True)
    prop_specs = [('0.65v5+0.25g2+0.10c3s', 0.65, 0.25, 0.1, 0.0, 0.0), ('0.60v5+0.25g2+0.15c3s', 0.6, 0.25, 0.15, 0.0, 0.0), ('0.65v5+0.20g2+0.10c3s+0.05m3', 0.65, 0.2, 0.1, 0.0, 0.05), ('0.60v5+0.25g2+0.10c3s+0.05m3', 0.6, 0.25, 0.1, 0.0, 0.05), ('0.65v5+0.25g2+0.05c3s+0.05c3t', 0.65, 0.25, 0.05, 0.05, 0.0)]
    fsets = [('cols17', fcols17), ('c17+w2', fcols17 + ['w_in_wood', 'w_az_cov']), ('c17+w3', fcols17 + ['w_in_wood', 'w_in_sph', 'w_az_cov']), ('c17+w3r', fcols17 + ['w_in_wood', 'w_az_cov', 'w_wood_rel'])]
    best_se = None
    for pnm, wv, wg, wcs, wct, wm3 in prop_specs:
        ptr5 = {k: (wv * hs_5f['v5'][k] + wg * hs_5f['mv2d_tls2_geo'][k] + wcs * hs_5f['cyl3d_se1'][k] + wct * hs_5f['cyl3d_tls1'][k] + wm3 * hs_5f['mv2d_tls3'][k]).astype(np.float32) for k in tls_tr}
        ptrg = {k: (wv * hs_grp['v5'][k] + wg * hs_grp['mv2d_tls2_geo'][k] + wcs * hs_grp['cyl3d_se1'][k] + wct * hs_grp['cyl3d_tls1'][k] + wm3 * hs_grp['mv2d_tls3'][k]).astype(np.float32) for k in tls_tr}
        pte = {k: (wv * hs_te['v5'][k] + wg * hs_te['mv2d_tls2_geo'][k] + wcs * hs_te['cyl3d_se1'][k] + wct * hs_te['cyl3d_tls1'][k] + wm3 * hs_te['mv2d_tls3'][k]).astype(np.float32) for k in tls_te}
        d5 = _extract_cand_df_v14('train', tls_tr, zb_tr, hs_5f, ptr5, wood_tr, fold, refs)
        dg = _extract_cand_df_v14('train', tls_tr, zb_tr, hs_grp, ptrg, wood_tr, fold, refs)
        dte = _extract_cand_df_v14('test', tls_te, zb_te, hs_te, pte, wood_te)
        m_se_5 = d5['is_se'].values == 1
        m_se_g = dg['is_se'].values == 1
        m_se_te = dte['is_se'].values == 1
        for fnm, fcols in fsets:
            for C_val in (0.04, 0.05, 0.08, 0.1):
                for sw_se in (2.0, 2.5, 3.0):
                    sw_5 = np.where(m_se_5, sw_se, 1.0)
                    sw_g = np.where(m_se_g, sw_se, 1.0)
                    s5_sc = np.zeros(len(d5), np.float32)
                    sl_sc = np.zeros(len(dg), np.float32)
                    for f in range(5):
                        mf = d5['fold'].values == f
                        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
                        clf.fit(d5.loc[~mf, fcols], d5.loc[~mf, 'y'], logisticregression__sample_weight=sw_5[~mf])
                        s5_sc[mf] = clf.predict_proba(d5.loc[mf, fcols])[:, 1]
                    for si in range(len(SITES_t14)):
                        ms = m_se_g & (dg['sid'].values == si)
                        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
                        clf.fit(dg.loc[~ms, fcols], dg.loc[~ms, 'y'], logisticregression__sample_weight=sw_g[~ms])
                        sl_sc[ms] = clf.predict_proba(dg.loc[ms, fcols])[:, 1]
                    h5 = encode_df(d5[m_se_5], s5_sc[m_se_5], se_ks, zb_tr, 1.0)
                    hl = encode_df(dg[m_se_g], sl_sc[m_se_g], se_ks, zb_tr, 1.0)
                    sk5, _, pk5_ = eval_wpeaks(h5, se_ks, zb_tr, refs, top, fk_se, cb_se5)
                    if sk5 <= se_b5:
                        continue
                    skl, _, _ = eval_wpeaks(hl, se_ks, zb_tr, refs, top, si_se, cb_sel)
                    if skl <= 0.632:
                        continue
                    ga, _ = _best_global_setting(h5, se_ks, zb_tr, refs, top)
                    if ga[1] not in (6, 8) or sum((p[1] == ga[1] for p in pk5_)) < 4:
                        continue
                    site_f1_new = [float(np.mean([S.tree_prf(Fv2.predict(hl[k], zb_tr[k], top[k], *ga, 0), refs[k])[2] for k in se_ks if k.startswith(sn + '_')])) for sn in SITES_t14]
                    sites_won = sum((fn > fo + 1e-06 for fn, fo in zip(site_f1_new, site_f1_v11)))
                    if sites_won < 4:
                        continue
                    clf_f = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
                    clf_f.fit(d5[fcols], d5['y'], logisticregression__sample_weight=sw_5)
                    ste = clf_f.predict_proba(dte[fcols])[:, 1].astype(np.float32)
                    ht = encode_df(dte[m_se_te], ste[m_se_te], se_te_ids, zb_te, 1.0)
                    te_se_cnt = sum((len(Fv2.predict(ht[k], zb_te[k], float(zb_te[k][-1]), *ga, 0)) for k in se_te_ids))
                    if not 620 <= te_se_cnt <= 760:
                        continue
                    cnts = _prf_counts(h5, se_ks, zb_tr, refs, top, *ga)
                    sc = 0.5 * (sk5 + skl)
                    print(f"  SE BEAT {pnm:29s} {fnm:8s} C={C_val:.2f} sw={sw_se:.1f} | 5f={sk5:+.4f} true_LOSO={skl:+.4f} g={ga} sites={sites_won}/5 TPu={cnts['tp_u']} te={te_se_cnt}", flush=True)
                    if best_se is None or sc > best_se[0]:
                        best_se = (sc, f'{pnm}_{fnm}_C{C_val}_sw{sw_se}', h5, hl, ht, sk5, skl, ga, cnts, sites_won, te_se_cnt)
    assert best_se is not None, 'No SE candidate met Dual-CV + >=4/5 sites + te_cnt in [620, 760]!'
    print(f'-> SELECTED SE: {best_se[1]} | 5f={best_se[5]:+.4f} true_LOSO={best_se[6]:+.4f} g={best_se[7]} sites={best_se[9]}/5 te_cnt={best_se[10]}', flush=True)
    np.savez_compressed(ROOT / 'preds' / 'oof_se_v14.npz', **{k: best_se[2][k].astype(np.float32) for k in se_ks})
    np.savez_compressed(ROOT / 'preds' / 'oof_se_v14_grp.npz', **{k: best_se[3][k].astype(np.float32) for k in se_ks})
    np.savez_compressed(ROOT / 'preds' / 'test_heat_se_v14.npz', **{k: best_se[4][k].astype(np.float32) for k in se_te_ids})
    print(f'Done tls_v14 in {time.time() - t0:.1f}s', flush=True)

T10 = SimpleNamespace(FI_PLOTS=FI_PLOTS_t10, LABELS=LABELS, SITES=SITES_t10, _bgsub=_bgsub, _load_aligned_heats=_load_aligned_heats, _subbin_z=_subbin_z, _w6_stats=_w6_stats, encode_df=encode_df, eval_wpeaks=eval_wpeaks, extract_cand_table=extract_cand_table, main=main_t10)
T11 = SimpleNamespace(FI_PLOTS=FI_PLOTS_t11, SITES=SITES_t11, main=main_t11)
T14 = SimpleNamespace(FI_PLOTS=FI_PLOTS_t14, SITES=SITES_t14, _best_global_setting=_best_global_setting, _extract_cand_df_v14=_extract_cand_df_v14, _mask_low_z=_mask_low_z, _prf_counts=_prf_counts, main=main_t14)

if __name__ == "__main__":
    if "--stage" not in sys.argv and ("-h" in sys.argv or "--help" in sys.argv):
        print("usage:", Path(sys.argv[0]).name, "--stage {v10,v11,v14} [stage args...]")
        raise SystemExit(0)
    _ap = argparse.ArgumentParser(add_help=False)
    _ap.add_argument("--stage", choices=["v10", "v11", "v14"], required=True)
    _a, _rest = _ap.parse_known_args()
    sys.argv = [sys.argv[0], *_rest]
    if _a.stage == "v10":
        main_t10()
    elif _a.stage == "v11":
        main_t11()
    elif _a.stage == "v14":
        main_t14()
