"""Norway legacy base tabular (v1 & v2), meta-stacker, and v10/v11 heatmap ensemble builders."""
import os
os.environ["PYTHONWARNINGS"] = "ignore"

import argparse
import itertools
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import laspy
import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter, uniform_filter1d
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
from core import E, EN, F2, S, V, src_of


# ==========================================================================
# Stage module: no_tabular.py (nt)
# ==========================================================================

'Dedicated NO tabular ensemble on cache_no (LAS classes 4/5/6, cone-focused shells, azimuthal branch-ray continuity).\n\nUses the exact same 5-fold tree split as evalcv/compare_board/eval_no, plus prints unseen-plot CV sanity check.\nSaves OOF and test heatmaps to preds/{oof,test_heat}_no_{lgb5,lgb4,hgb5,et5,lr5,tab1}.npz.\nusage: python src/no_tabular.py\n'

def extract_ray_feats(R):
    """Compute azimuthal branch-ray continuity & stem-attachment maps from R (nb, 36, 6)."""
    R = R.astype(np.float32)
    pairs = [(0, 1), (2, 3), (4, 5), (0, 2), (0, 4)]
    out = []
    for a, b in pairs:
        rb = np.maximum.reduce([R[:, :, b], np.roll(R[:, :, b], 1, 1), np.roll(R[:, :, b], -1, 1)])
        prod = np.sqrt(np.maximum(R[:, :, a], 0.0) * np.maximum(rb, 0.0))
        ps = -np.sort(-prod, axis=1)
        out.append(np.column_stack([ps[:, 0], ps[:, :3].mean(1), ps[:, :6].mean(1), prod.mean(1), (prod > 0.25).mean(1)]))
    M = np.hstack(out).astype(np.float32)
    M_s4 = gaussian_filter1d(M, 4.0, axis=0, mode='nearest')
    M_bg = gaussian_filter1d(M, 20.0, axis=0, mode='nearest')
    return np.hstack([M, M_s4, M_s4 - M_bg]).astype(np.float32)

def make_feats(split: str, tid: str):
    d = np.load(ROOT / 'cache_no' / split / f'{tid}.npz')
    zb = d['zb'].astype(np.float32)
    X = d['X'].astype(np.float32)
    Ray = extract_ray_feats(d['R'])
    X_s4 = gaussian_filter1d(X, 4.0, axis=0, mode='nearest')
    X_s12 = gaussian_filter1d(X, 12.0, axis=0, mode='nearest')
    K = np.hstack([X[:, -67:], Ray[:, :25]])
    K_s4 = gaussian_filter1d(K, 4.0, axis=0, mode='nearest')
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
    return (zb, F_all)

def _run_tab_version(sfx: str, tr_f: dict, te_f: dict, ks: list, te_ids: list, fold: dict, refs: dict, g2: dict, top: dict, heat_v5: dict):
    fk = np.array([fold[k] for k in ks])
    if sfx == 'v1':
        specs = [('no_lgb5', 0.05, lambda s: lgb.LGBMClassifier(n_estimators=280, learning_rate=0.025, num_leaves=15, min_child_samples=80, subsample=0.75, subsample_freq=1, colsample_bytree=0.3, reg_lambda=30.0, reg_alpha=2.0, random_state=100 + s, n_jobs=6, verbose=-1)), ('no_lgb4', 0.04, lambda s: lgb.LGBMClassifier(n_estimators=280, learning_rate=0.025, num_leaves=15, min_child_samples=80, subsample=0.75, subsample_freq=1, colsample_bytree=0.3, reg_lambda=30.0, reg_alpha=2.0, random_state=150 + s, n_jobs=6, verbose=-1)), ('no_hgb5', 0.05, lambda s: HistGradientBoostingClassifier(max_iter=240, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=80, l2_regularization=25.0, random_state=200 + s)), ('no_et5', 0.05, lambda s: ExtraTreesClassifier(n_estimators=400, min_samples_leaf=40, max_features='sqrt', random_state=300 + s, n_jobs=6)), ('no_lr5', 0.05, lambda s: make_pipeline(StandardScaler(), LogisticRegression(C=0.02, max_iter=300)))]
        ws = {'no_lgb5': 0.4, 'no_hgb5': 0.35, 'no_et5': 0.15, 'no_lr5': 0.1}
        tab_name = 'no_tab_v1'
    else:
        specs = [(f'no_lgb5_{sfx}', 0.05, lambda s: lgb.LGBMClassifier(n_estimators=280, learning_rate=0.025, num_leaves=15, min_child_samples=80, subsample=0.75, subsample_freq=1, colsample_bytree=0.3, reg_lambda=30.0, reg_alpha=2.0, random_state=100 + s, n_jobs=6, verbose=-1)), (f'no_lgb4_{sfx}', 0.04, lambda s: lgb.LGBMClassifier(n_estimators=280, learning_rate=0.025, num_leaves=15, min_child_samples=80, subsample=0.75, subsample_freq=1, colsample_bytree=0.3, reg_lambda=30.0, reg_alpha=2.0, random_state=150 + s, n_jobs=6, verbose=-1)), (f'no_hgb5_{sfx}', 0.05, lambda s: HistGradientBoostingClassifier(max_iter=240, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=80, l2_regularization=25.0, random_state=200 + s)), (f'no_mlp5_{sfx}', 0.05, lambda s: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1.0, max_iter=60, early_stopping=True, random_state=400 + s))), (f'no_lr5_{sfx}', 0.05, lambda s: make_pipeline(StandardScaler(), LogisticRegression(C=0.02, max_iter=300)))]
        ws = {f'no_lgb5_{sfx}': 0.4, f'no_lgb4_{sfx}': 0.15, f'no_hgb5_{sfx}': 0.35, f'no_mlp5_{sfx}': 0.1}
        tab_name = f'no_tab_{sfx}'
    (ROOT / 'preds').mkdir(parents=True, exist_ok=True)
    oofs, tests = ({}, {})
    for name, tol_y, fn in specs:
        ts = time.time()
        oof = {}
        for kf in range(5):
            tr = [k for k in ks if fold[k] != kf]
            te = [k for k in ks if fold[k] == kf]
            Xtr, ytr = ([], [])
            for k in tr:
                zb, X = tr_f[k]
                zr = refs[k]
                sl = slice(None, None, 2)
                zbs = zb[sl]
                dmin = np.min(np.abs(zbs[:, None] - zr[None, :]), axis=1)
                y = (dmin <= tol_y).astype(np.float32)
                m = zbs <= zr[-1] + 0.05
                Xtr.append(X[sl][m])
                ytr.append(y[m])
            clf = fn(kf).fit(np.vstack(Xtr), np.concatenate(ytr))
            for k in te:
                oof[k] = clf.predict_proba(tr_f[k][1])[:, 1].astype(np.float32)
        Xall, yall = ([], [])
        for k in ks:
            zb, X = tr_f[k]
            zr = refs[k]
            sl = slice(None, None, 2)
            zbs = zb[sl]
            dmin = np.min(np.abs(zbs[:, None] - zr[None, :]), axis=1)
            y = (dmin <= tol_y).astype(np.float32)
            m = zbs <= zr[-1] + 0.05
            Xall.append(X[sl][m])
            yall.append(y[m])
        clf_f = fn(99).fit(np.vstack(Xall), np.concatenate(yall))
        te_p = {k: clf_f.predict_proba(te_f[k][1])[:, 1].astype(np.float32) for k in te_ids}
        np.savez_compressed(ROOT / 'preds' / f'oof_{name}.npz', **oof)
        np.savez_compressed(ROOT / 'preds' / f'test_heat_{name}.npz', **te_p)
        oofs[name] = oof
        tests[name] = te_p
        print(f'  done {name} ({time.time() - ts:.1f}s)', flush=True)
    oof_tab = {k: sum((w * oofs[m][k] for m, w in ws.items())).astype(np.float32) for k in ks}
    te_tab = {k: sum((w * tests[m][k] for m, w in ws.items())).astype(np.float32) for k in te_ids}
    np.savez_compressed(ROOT / 'preds' / f'oof_{tab_name}.npz', **oof_tab)
    np.savez_compressed(ROOT / 'preds' / f'test_heat_{tab_name}.npz', **te_tab)
    hm5 = {k: maximum_filter1d(heat_v5[k], 11) for k in ks}
    cset = list(itertools.product(EN.Z0S, EN.SS, EN.TAUS))
    ctab5 = np.array([[S.tree_prf(EN.fcomb(hm5[k], g2[k]['zb'], c[0], c[1], top[k], c[2]), refs[k])[2] for k in ks] for c in cset])
    plain = np.array([c[2] == 0 for c in cset])
    comb_f, _ = V.nested_pick(np.where(plain[:, None], ctab5, -1), fk)
    fc5, _ = V.nested_pick(ctab5, fk)
    sk5 = S.skill(fc5.mean(), comb_f.mean())

    def score_h(hd, label):
        hm = {k: maximum_filter1d(hd[k], 11) for k in ks}
        ctab = np.array([[S.tree_prf(EN.fcomb(hm[k], g2[k]['zb'], c[0], c[1], top[k], c[2]), refs[k])[2] for k in ks] for c in cset])
        psets = list(itertools.product(V.THR, V.DIST))
        ptab = np.array([[S.tree_prf(F2.predict(hd[k], g2[k]['zb'], top[k], g[0], g[1], 0), refs[k])[2] for k in ks] for g in psets])
        fc, _ = V.nested_pick(ctab, fk)
        auto, _ = V.nested_pick(np.vstack([ctab, ptab]), fk)
        sk_a = S.skill(auto.mean(), comb_f.mean())
        print(f'{label:28s} | fc={S.skill(fc.mean(), comb_f.mean()):+.4f} | auto={sk_a:+.4f} (d_v5={sk_a - sk5:+.4f})', flush=True)
    print(f'\n=== Strict Nested 5-Fold NO Eval ({sfx}) | comb={comb_f.mean():.4f} | v5 Sk={sk5:+.4f} ===', flush=True)
    for m in list(oofs.keys()):
        score_h(oofs[m], m)
    score_h(oof_tab, tab_name)

def main_nt():
    t0 = time.time()
    mode_arg = sys.argv[1] if len(sys.argv) > 1 else 'all'
    labels = str(DATA / 'train/branch_references.csv')
    refs, g2, fold, heat_v5, top = V.setup(labels, 'v5')
    ks = sorted((k for k in heat_v5 if src_of(k) == 'NO' and k in refs))
    te_ids = sorted((p.stem for p in (ROOT / 'cache_no/test').glob('*.npz')))
    tr_f = {k: make_feats('train', k) for k in ks}
    te_f = {k: make_feats('test', k) for k in te_ids}
    print(f'Prepared NO tabular features ({mode_arg}): {len(ks)} train, {len(te_ids)} test, C={tr_f[ks[0]][1].shape[1]} ({time.time() - t0:.1f}s)', flush=True)
    modes = ('v1', 'v2') if mode_arg == 'all' else (mode_arg,)
    for m_sfx in modes:
        _run_tab_version(m_sfx, tr_f, te_f, ks, te_ids, fold, refs, g2, top, heat_v5)


# ==========================================================================
# Stage module: no_meta.py (nm)
# ==========================================================================

'Phase 3.1: 100% Pure FOR-wood Stage-2 Temporal Meta-Stacker for NO whorls.\n\nEvaluates BOTH exact 5-fold Tree-CV and 16-plot LOPO CV strictly inside folds/plots\nwith zero leakage, sweeping pure LR / shallow LGB / tiny 1D-CNN + smooth filters.\n'

LABELS = str(DATA / 'train' / 'branch_references.csv')

BASE_MODELS = ['v4_clean', 'no_pure_ug1', 'no_box5_ug2', 'no_pure_cn1', 'no_ray_u1', 'no_lgb5_v2', 'no_lgb4_v2', 'no_hgb5_v2', 'no_mlp5_v2', 'no_lgb5', 'no_hgb5', 'no_et5', 'no_lr5']

Z0S = np.round(np.arange(0.8, 2.21, 0.2), 2)

SS = (0.1, 0.11, 0.12)

TAUS = np.round(np.arange(0.12, 0.35, 0.01), 2)

FILTERS_nm = {'gauss3.5': lambda x: gaussian_filter1d(x, 3.5), 'gauss4': lambda x: gaussian_filter1d(x, 4.0), 'gauss4.5': lambda x: gaussian_filter1d(x, 4.5), 'gauss5': lambda x: gaussian_filter1d(x, 5.0), 'mean9': lambda x: uniform_filter1d(x, 9), 'mean11': lambda x: uniform_filter1d(x, 11), 'mean13': lambda x: uniform_filter1d(x, 13)}

def _lag(arr, shift):
    out = np.roll(arr, shift, axis=0)
    if shift > 0:
        out[:shift] = arr[0]
    elif shift < 0:
        out[shift:] = arr[-1]
    return out

def build_tree_meta(split: str, tid: str, mod_dicts: dict):
    cno = np.load(ROOT / 'cache_no' / split / f'{tid}.npz')
    zb = cno['zb'].astype(np.float32)
    H = max(float(cno['H']), 1.0)
    sz4, sr4 = (cno['sz4'].astype(np.float32), cno['sr4'].astype(np.float32))
    sr4_z = np.interp(zb, sz4, sr4).astype(np.float32)
    raw = np.column_stack([np.asarray(mod_dicts[m][tid], np.float32) for m in BASE_MODELS])
    nn_cols = raw[:, :5]
    tab_cols = raw[:, 5:]
    nn_avg = nn_cols.mean(1, keepdims=True)
    tab_avg = tab_cols.mean(1, keepdims=True)
    nn_v9 = (0.5 * raw[:, 0] + 0.35 * raw[:, 1] + 0.15 * raw[:, 2])[:, None]
    tab_v9 = (0.55 * (0.4 * raw[:, 5] + 0.15 * raw[:, 6] + 0.35 * raw[:, 7] + 0.1 * raw[:, 8]) + 0.45 * (0.4 * raw[:, 9] + 0.35 * raw[:, 10] + 0.15 * raw[:, 11] + 0.1 * raw[:, 12]))[:, None]
    all_avg = raw.mean(1, keepdims=True)
    nn_std = nn_cols.std(1, keepdims=True)
    tab_std = tab_cols.std(1, keepdims=True)
    ctx_src = np.hstack([nn_avg, tab_avg, all_avg, nn_v9, tab_v9, raw[:, [0, 1, 5, 7]]])
    ctx_g4 = gaussian_filter1d(ctx_src, 4.0, axis=0, mode='nearest')
    ctx_m11 = uniform_filter1d(ctx_src, 11, axis=0, mode='nearest')
    ctx_g20 = gaussian_filter1d(ctx_src, 20.0, axis=0, mode='nearest')
    ctx_con = ctx_g4 - ctx_g20
    sm_tracks = np.hstack([ctx_g4[:, :2], ctx_g4[:, 3:5]])
    lag_feats = []
    for d in (5, 11, 22, 33, 45):
        lp = _lag(sm_tracks, d)
        lm = _lag(sm_tracks, -d)
        lag_feats.append(0.5 * (lp + lm))
        lag_feats.append(lp - lm)
    lags_mat = np.hstack(lag_feats)
    zr = (zb / H)[:, None]
    rem = (np.clip(H - zb, 0.0, 40.0) / 10.0)[:, None]
    meta_h = np.hstack([zr, rem, sr4_z[:, None] * 10.0, np.full_like(zr, H / 25.0)])
    X_tab = np.hstack([raw, nn_avg, tab_avg, nn_v9, tab_v9, all_avg, nn_std, tab_std, ctx_g4, ctx_m11, ctx_con, lags_mat, meta_h]).astype(np.float32)
    X_seq = np.hstack([raw, nn_v9, tab_v9, zr, sr4_z[:, None] * 10.0]).astype(np.float32)
    return (zb, X_tab, X_seq)

class MetaCNN(nn.Module):

    def __init__(self, c_in):
        super().__init__()
        w = 24
        self.inp = nn.Conv1d(c_in, w, 5, padding=2)
        self.c1 = nn.Conv1d(w, w, 5, padding=2, dilation=1)
        self.n1 = nn.GroupNorm(4, w)
        self.d1 = nn.Dropout(0.25)
        self.c2 = nn.Conv1d(w, w, 5, padding=8, dilation=4)
        self.n2 = nn.GroupNorm(4, w)
        self.d2 = nn.Dropout(0.25)
        self.c3 = nn.Conv1d(w, w, 5, padding=24, dilation=12)
        self.n3 = nn.GroupNorm(4, w)
        self.d3 = nn.Dropout(0.25)
        self.out = nn.Conv1d(w, 1, 1)

    def forward(self, x):
        h = F.gelu(self.inp(x))
        h = h + self.d1(F.gelu(self.n1(self.c1(h))))
        h = h + self.d2(F.gelu(self.n2(self.c2(h))))
        h = h + self.d3(F.gelu(self.n3(self.c3(h))))
        return self.out(h).squeeze(1)

def fit_predict_cnn(tr_seqs, te_seqs, tr_ys, tr_ms, tr_ids, te_ids, seeds=3, epochs=45):
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    Xtr_all = np.vstack([tr_seqs[k] for k in tr_ids])
    mu = Xtr_all.mean(0, keepdims=True)
    sd = Xtr_all.std(0, keepdims=True) + 1e-05
    c_in = Xtr_all.shape[1]
    max_l = max((len(tr_seqs[k]) for k in tr_ids))
    L_pad = (max_l + 15) // 16 * 16
    N_tr = len(tr_ids)
    X_pad = np.zeros((N_tr, c_in, L_pad), np.float32)
    Y_pad = np.zeros((N_tr, L_pad), np.float32)
    M_pad = np.zeros((N_tr, L_pad), np.float32)
    for i, k in enumerate(tr_ids):
        L = len(tr_seqs[k])
        X_pad[i, :, :L] = ((tr_seqs[k] - mu) / sd).T
        Y_pad[i, :L] = tr_ys[k]
        M_pad[i, :L] = tr_ms[k]
    Xt = torch.from_numpy(X_pad).to(dev)
    Yt = torch.from_numpy(Y_pad).to(dev)
    Mt = torch.from_numpy(M_pad).to(dev)
    preds = {k: np.zeros(len(te_seqs[k]), dtype=np.float64) for k in te_ids}
    for s in range(seeds):
        torch.manual_seed(700 + s)
        if dev.type == 'cuda':
            torch.cuda.manual_seed_all(700 + s)
        net = MetaCNN(c_in).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        for _ in range(epochs):
            net.train()
            perm = torch.randperm(N_tr, device=dev)
            for st in range(0, N_tr, 16):
                idx = perm[st:st + 16]
                xb = Xt[idx] + 0.03 * torch.randn_like(Xt[idx])
                logits = net(xb)
                loss = (F.binary_cross_entropy_with_logits(logits, Yt[idx], reduction='none') * Mt[idx]).sum() / Mt[idx].sum().clamp_min(1.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            for k in te_ids:
                L = len(te_seqs[k])
                xk = torch.from_numpy(((te_seqs[k] - mu) / sd).T[None]).to(dev)
                pr = torch.sigmoid(net(xk)[0, :L]).cpu().numpy()
                preds[k] += pr / seeds
    return {k: v.astype(np.float32) for k, v in preds.items()}

def fit_meta_split(split_dict, tr_ids, tr_tabs, tr_seqs, tr_zb, refs, te_ids=None, te_tabs=None, te_seqs=None, te_zb=None):
    """Fit LR(C=0.005, 0.01, 0.03), shallow LGBM, and MetaCNN strictly on CV groups in split_dict (or full->te)."""
    ys, ms = ({}, {})
    for k in tr_ids:
        zb = tr_zb[k]
        zr = refs[k]
        dmin = np.min(np.abs(zb[:, None] - zr[None, :]), axis=1)
        ys[k] = (dmin <= S.TOL + S.EPS).astype(np.float32)
        ms[k] = ((zb >= 0.7) & (zb <= zr[-1] + S.TOL + S.EPS)).astype(np.float32)
    out_keys = te_ids if te_ids is not None else tr_ids
    res = {m: {k: np.zeros(len((te_zb or tr_zb)[k]), np.float32) for k in out_keys} for m in ('lr_c005', 'lr_c01', 'lr_c03', 'lgb', 'cnn')}
    if te_ids is not None:
        splits = [(tr_ids, te_ids)]
        tabs_eval, seqs_eval, zb_eval = (te_tabs, te_seqs, te_zb)
    else:
        uniq = sorted(set(split_dict.values()))
        splits = [([k for k in tr_ids if split_dict[k] != u], [k for k in tr_ids if split_dict[k] == u]) for u in uniq]
        tabs_eval, seqs_eval, zb_eval = (tr_tabs, tr_seqs, tr_zb)
    for tr_k, ev_k in splits:
        Xtr, ytr = ([], [])
        for k in tr_k:
            sl = slice(None, None, 2)
            m = ms[k][sl] > 0.5
            Xtr.append(tr_tabs[k][sl][m])
            ytr.append(ys[k][sl][m].astype(int))
        Xtr = np.vstack(Xtr)
        ytr = np.concatenate(ytr)
        for nm, C_val in (('lr_c005', 0.005), ('lr_c01', 0.01), ('lr_c03', 0.03)):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=500))
            clf.fit(Xtr, ytr)
            for k in ev_k:
                pr = clf.predict_proba(tabs_eval[k])[:, 1]
                res[nm][k] = np.where(zb_eval[k] < 0.7, 0.0, pr).astype(np.float32)
        lgb_p = {k: np.zeros(len(zb_eval[k]), np.float64) for k in ev_k}
        for s in range(3):
            clf_l = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.03, max_depth=3, num_leaves=7, min_child_samples=200, subsample=0.75, subsample_freq=1, colsample_bytree=0.5, reg_lambda=50.0, reg_alpha=5.0, random_state=300 + s, n_jobs=4, verbose=-1)
            clf_l.fit(Xtr, ytr)
            for k in ev_k:
                lgb_p[k] += clf_l.predict_proba(tabs_eval[k])[:, 1] / 3.0
        for k in ev_k:
            res['lgb'][k] = np.where(zb_eval[k] < 0.7, 0.0, lgb_p[k]).astype(np.float32)
        cnn_p = fit_predict_cnn(tr_seqs, seqs_eval, ys, ms, tr_k, ev_k, seeds=3, epochs=45)
        for k in ev_k:
            res['cnn'][k] = np.where(zb_eval[k] < 0.7, 0.0, cnn_p[k]).astype(np.float32)
    return res

def eval_hd(hd, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, filt_names):
    ps = np.concatenate([hd[k] for k in no_tr])
    auc = float(roc_auc_score(ys_eval, ps))
    ap = float(average_precision_score(ys_eval, ps))
    cset = list(itertools.product(Z0S, SS, TAUS))
    out = {}
    for fnm in filt_names:
        fn = FILTERS_nm[fnm]
        hf = {k: fn(hd[k]) for k in no_tr}
        ctab = np.array([[S.tree_prf(EN.fcomb(hf[k], g2[k]['zb'], c[0], c[1], top[k], c[2]), refs[k])[2] for k in no_tr] for c in cset])
        n5, _ = V.nested_pick(ctab, fk)
        nl = np.zeros(len(no_tr), dtype=np.float64)
        for p in range(n_plots):
            tr, te = (pid != p, pid == p)
            i = int(np.argmax(ctab[:, tr].mean(axis=1)))
            nl[te] = ctab[i, te]
        sk5 = float(S.skill(n5.mean(), cb5_mean))
        skl = float(S.skill(nl.mean(), cbl_mean))
        best_c = cset[int(np.argmax(ctab.mean(axis=1)))]
        out[fnm] = dict(sk5=sk5, skl=skl, diff=abs(sk5 - skl), best=best_c)
    return (auc, ap, out)

def main_nm():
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
        i = int(np.argmax(ct0[:, tr].mean(axis=1)))
        cbl[te] = ct0[i, te]
    cbl_mean = float(cbl.mean())
    tr_mods = {m: dict(np.load(ROOT / 'preds' / f'oof_{m}.npz')) for m in BASE_MODELS}
    te_mods = {m: dict(np.load(ROOT / 'preds' / f'test_heat_{m}.npz')) for m in BASE_MODELS}
    v9_oof = dict(np.load(ROOT / 'preds' / 'oof_v9_pure.npz'))
    v9_te = dict(np.load(ROOT / 'preds' / 'test_heat_v9_pure.npz'))
    tr_zb, tr_tabs, tr_seqs = ({}, {}, {})
    for k in no_tr:
        tr_zb[k], tr_tabs[k], tr_seqs[k] = build_tree_meta('train', k, tr_mods)
    te_zb, te_tabs, te_seqs = ({}, {}, {})
    for k in no_te:
        te_zb[k], te_tabs[k], te_seqs[k] = build_tree_meta('test', k, te_mods)
    print(f'Built NO meta features: C_tab={tr_tabs[no_tr[0]].shape[1]}, C_seq={tr_seqs[no_tr[0]].shape[1]} ({time.time() - t0:.1f}s)', flush=True)
    auc_v9, ap_v9, r_v9 = eval_hd({k: v9_oof[k] for k in no_tr}, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, ('gauss4', 'mean11', 'gauss4.5', 'gauss5'))
    print(f"Baseline v9_pure | AUC {auc_v9:.4f} AP {ap_v9:.4f} | gauss4 5f={r_v9['gauss4']['sk5']:+.4f} LOPO={r_v9['gauss4']['skl']:+.4f} | mean11 5f={r_v9['mean11']['sk5']:+.4f} LOPO={r_v9['mean11']['skl']:+.4f} | gauss5 5f={r_v9['gauss5']['sk5']:+.4f} LOPO={r_v9['gauss5']['skl']:+.4f}", flush=True)
    sp_5f = {k: fold[k] for k in no_tr}
    sp_lp = {k: tr_plots.index(k.split('_')[0]) for k in no_tr}
    t1 = time.time()
    oof_5f = fit_meta_split(sp_5f, no_tr, tr_tabs, tr_seqs, tr_zb, refs)
    print(f'Finished 5-fold meta training ({time.time() - t1:.1f}s)', flush=True)
    t2 = time.time()
    oof_lp = fit_meta_split(sp_lp, no_tr, tr_tabs, tr_seqs, tr_zb, refs)
    print(f'Finished 16-plot LOPO meta training ({time.time() - t2:.1f}s)', flush=True)
    print('\n=== Solo Meta-Learners (strict OOF-in-5f / OOF-in-LOPO) ===', flush=True)
    for m in ('lr_c005', 'lr_c01', 'lr_c03', 'lgb', 'cnn'):
        a5, ap5, r5 = eval_hd(oof_5f[m], no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, ('gauss4', 'mean11'))
        al, apl, rl = eval_hd(oof_lp[m], no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, ('gauss4', 'mean11'))
        print(f"  {m:10s} | 5f AUC {a5:.4f} g4={r5['gauss4']['sk5']:+.4f} m11={r5['mean11']['sk5']:+.4f} | LOPO AUC {al:.4f} g4={rl['gauss4']['skl']:+.4f} m11={rl['mean11']['skl']:+.4f}", flush=True)
    print('\n=== Pure Meta-Blends & Filter Sweep ===', flush=True)
    meta_specs = [('meta_ens', lambda d, k: 0.4 * d['lr_c01'][k] + 0.35 * d['lgb'][k] + 0.25 * d['cnn'][k]), ('meta_lrc', lambda d, k: 0.55 * d['lr_c01'][k] + 0.45 * d['cnn'][k]), ('meta_lrl', lambda d, k: 0.55 * d['lr_c01'][k] + 0.45 * d['lgb'][k])]
    cands = []
    filt_list = ('gauss3.5', 'gauss4', 'gauss4.5', 'gauss5', 'mean9', 'mean11', 'mean13')
    for mname, fn_m in meta_specs:
        for w_meta in (0.3, 0.45, 0.6, 0.75, 1.0):
            hd_5f = {k: ((1.0 - w_meta) * v9_oof[k] + w_meta * fn_m(oof_5f, k)).astype(np.float32) for k in no_tr}
            hd_lp = {k: ((1.0 - w_meta) * v9_oof[k] + w_meta * fn_m(oof_lp, k)).astype(np.float32) for k in no_tr}
            a5, ap5, r5 = eval_hd(hd_5f, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, filt_list)
            al, apl, rl = eval_hd(hd_lp, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, filt_list)
            for fnm in filt_list:
                s5 = r5[fnm]['sk5']
                sl = rl[fnm]['skl']
                df = abs(s5 - sl)
                ok_beat = s5 > r_v9['gauss4']['sk5'] + 0.0001 and sl > r_v9['gauss4']['skl'] + 0.0001 and (df <= 0.005)
                if ok_beat:
                    cands.append((min(s5, sl), 0.5 * (s5 + sl), mname, w_meta, fnm, s5, sl, a5, al, r5[fnm]['best']))
    cands.sort(reverse=True)
    for row in cands[:12]:
        _, _, mn, wm, fnm, s5, sl, a5, al, bc = row
        print(f'  BEAT {mn:9s} w={wm:.2f} [{fnm:8s}] | AUC {a5:.4f}/{al:.4f} | 5f {s5:+.4f} LOPO {sl:+.4f} diff={abs(s5 - sl):.4f} best={bc}', flush=True)
    if not cands:
        print('>>> NO pure meta-stacker strictly beat v9_pure:gauss4 on BOTH 5f and 16-plot LOPO!', flush=True)
        return
    _, _, best_mn, best_wm, best_filt, s5, sl, _, _, _ = cands[0]
    fn_best = dict(meta_specs)[best_mn]
    full_te = fit_meta_split(None, no_tr, tr_tabs, tr_seqs, tr_zb, refs, no_te, te_tabs, te_seqs, te_zb)
    oof_out = {k: ((1.0 - best_wm) * v9_oof[k] + best_wm * fn_best(oof_5f, k)).astype(np.float32) for k in no_tr}
    te_out = {k: ((1.0 - best_wm) * v9_te[k] + best_wm * fn_best(full_te, k)).astype(np.float32) for k in no_te}
    np.savez_compressed(ROOT / 'preds' / 'oof_no_meta_pure.npz', **oof_out)
    np.savez_compressed(ROOT / 'preds' / 'test_heat_no_meta_pure.npz', **te_out)
    print(f'\n>>> SAVED preds/{{oof,test_heat}}_no_meta_pure.npz ({best_mn}, w={best_wm:.2f}, filt={best_filt}: 5f={s5:+.4f}, LOPO={sl:+.4f})', flush=True)


# ==========================================================================
# Stage module: no_v10.py (n10)
# ==========================================================================

'Phase 3.1: Multi-angle cone-focused NO tabular v3 + gentle meta-LGB blend + 1-DOF tau(z) check.\n\nEvaluates strictly on BOTH 5-fold Tree-CV and 16-plot LOPO CV with inclusive 5-cm rules.\n'

SLOPES = (0.15, 0.28, 0.45)

NS = 36

FILTERS_n10 = {'gauss3.5': lambda x: gaussian_filter1d(x, 3.5), 'gauss4': lambda x: gaussian_filter1d(x, 4.0), 'gauss4.5': lambda x: gaussian_filter1d(x, 4.5), 'mean11': lambda x: uniform_filter1d(x, 11)}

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
    return (w3 / 3.0, opp / 3.0)

def build_tree_v3_feats(split: str, tid: str):
    cno = np.load(ROOT / 'cache_no' / split / f'{tid}.npz')
    zb = cno['zb'].astype(np.float32)
    X_old = cno['X'].astype(np.float32)
    nb = len(zb)
    binw = round(float(zb[1] - zb[0]), 4)
    H = max(float(cno['H']), 1.0)
    sz4, sx4, sy4, sr4 = (cno['sz4'], cno['sx4'], cno['sy4'], cno['sr4'])
    las = laspy.read(str(DATA / split / 'laz' / f'{tid}.laz'))
    x = np.asarray(las.x, np.float64)
    y = np.asarray(las.y, np.float64)
    z = np.asarray(las.z, np.float64)
    cls = np.asarray(las.classification, np.int32)
    cx = np.interp(z, sz4, sx4)
    cy = np.interp(z, sz4, sy4)
    rr = np.interp(z, sz4, sr4)
    dx, dy = (x - cx, y - cy)
    rad = np.hypot(dx, dy)
    rho = np.maximum(0.0, rad - rr)
    ang = ((np.arctan2(dy, dx) + np.pi) / (2.0 * np.pi) * NS).astype(np.int32) % NS
    feats = []
    for sl in SLOPES:
        for cval, r0, r1 in ((4, 0.08, 0.65), (6, 0.05, 1.15), (5, 0.1, 1.55)):
            m = (cls == cval) & (rad >= r0) & (rad < r1)
            zproj = z[m] - sl * rho[m]
            hb = np.clip(np.floor(zproj / binw).astype(np.int32), 0, nb - 1)
            C = np.zeros(nb, dtype=np.float32)
            np.add.at(C, hb, 1.0)
            loc = uniform_filter1d(C, size=41, mode='nearest') + 0.25
            rel = C / loc
            g4 = gaussian_filter1d(rel, sigma=2.5, mode='nearest')
            g20 = gaussian_filter1d(rel, sigma=18.0, mode='nearest')
            m11 = uniform_filter1d(rel, size=11, mode='nearest')
            feats.append(np.column_stack([g4, g4 - g20, m11, m11 - g20]))
            G = np.zeros((nb, NS), dtype=np.float32)
            np.add.at(G, (hb, ang[m]), 1.0)
            dens = uniform_filter1d(G, size=31, axis=0, mode='nearest') + 0.5
            Gn = uniform_filter(G / dens, size=(3, 3), mode=('nearest', 'wrap'))
            gs = -np.sort(-Gn, axis=1)
            w3, opp = _w6_stats(Gn)
            az_f = np.column_stack([gs[:, :3].mean(1), (Gn > 0.35).mean(1), w3, opp])
            feats.append(uniform_filter1d(az_f, size=5, axis=0, mode='nearest'))
    u = X_old[:, -45:]
    u_m11 = uniform_filter1d(u, size=11, axis=0, mode='nearest')
    u_g4 = gaussian_filter1d(u, sigma=4.0, axis=0, mode='nearest')
    feats.extend([u, u_m11, u_g4 - gaussian_filter1d(u, sigma=18.0, axis=0, mode='nearest')])
    return (zb, np.hstack(feats).astype(np.float32))

def fit_v3_split(split_dict, tr_ids, tr_feats, refs, eval_ids=None, eval_feats=None):
    if eval_ids is not None:
        splits = [(tr_ids, eval_ids)]
        ev_f = eval_feats
    else:
        uniq = sorted(set(split_dict.values()))
        splits = [([k for k in tr_ids if split_dict[k] != u], [k for k in tr_ids if split_dict[k] == u]) for u in uniq]
        ev_f = tr_feats
    out_lgb = {k: np.zeros(len(ev_f[k][0]), np.float32) for k in eval_ids or tr_ids}
    out_hgb = {k: np.zeros(len(ev_f[k][0]), np.float32) for k in eval_ids or tr_ids}
    for tr_k, ev_k in splits:
        Xtr, ytr = ([], [])
        for k in tr_k:
            zb, X = tr_feats[k]
            zr = refs[k]
            sl = slice(None, None, 2)
            zbs = zb[sl]
            dmin = np.min(np.abs(zbs[:, None] - zr[None, :]), axis=1)
            m = zbs <= zr[-1] + S.TOL + S.EPS
            Xtr.append(X[sl][m])
            ytr.append((dmin[m] <= S.TOL + S.EPS).astype(int))
        Xtr = np.vstack(Xtr)
        ytr = np.concatenate(ytr)
        for k_s, clf_fn, dest in (('lgb', lambda s: lgb.LGBMClassifier(n_estimators=260, learning_rate=0.025, num_leaves=15, min_child_samples=90, subsample=0.75, subsample_freq=1, colsample_bytree=0.3, reg_lambda=35.0, reg_alpha=3.0, random_state=400 + s, n_jobs=6, verbose=-1), out_lgb), ('hgb', lambda s: HistGradientBoostingClassifier(max_iter=220, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=90, l2_regularization=30.0, random_state=500 + s), out_hgb)):
            acc = {k: np.zeros(len(ev_f[k][0]), np.float64) for k in ev_k}
            for s in range(2):
                clf = clf_fn(s).fit(Xtr, ytr)
                for k in ev_k:
                    zb, Xk = ev_f[k]
                    pr = np.zeros(len(zb), np.float64)
                    for off in (0, 1):
                        sl = slice(off, None, 2)
                        pr[sl] = clf.predict_proba(Xk[sl])[:, 1]
                    acc[k] += np.where(zb < 0.7, 0.0, pr) / 2.0
            for k in ev_k:
                dest[k] = acc[k].astype(np.float32)
    return (out_lgb, out_hgb)

def fit_meta_lgb_cpu(split_dict, tr_ids, tr_tabs, tr_zb, refs, eval_ids=None, eval_tabs=None, eval_zb=None):
    """Fit ONLY the 3-seed CPU LGBMClassifier meta strictly inside split_dict (zero GPU usage)."""
    ys, ms = ({}, {})
    for k in tr_ids:
        zb = tr_zb[k]
        zr = refs[k]
        dmin = np.min(np.abs(zb[:, None] - zr[None, :]), axis=1)
        ys[k] = (dmin <= S.TOL + S.EPS).astype(int)
        ms[k] = (zb >= 0.7) & (zb <= zr[-1] + S.TOL + S.EPS)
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
        Xtr, ytr = ([], [])
        for k in tr_k:
            sl = slice(None, None, 2)
            m = ms[k][sl]
            Xtr.append(tr_tabs[k][sl][m])
            ytr.append(ys[k][sl][m])
        Xtr = np.vstack(Xtr)
        ytr = np.concatenate(ytr)
        acc = {k: np.zeros(len(zb_eval[k]), np.float64) for k in ev_k}
        for s in range(3):
            clf = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.03, max_depth=3, num_leaves=7, min_child_samples=200, subsample=0.75, subsample_freq=1, colsample_bytree=0.5, reg_lambda=50.0, reg_alpha=5.0, random_state=300 + s, n_jobs=4, verbose=-1).fit(Xtr, ytr)
            for k in ev_k:
                pr = clf.predict_proba(tabs_eval[k])[:, 1]
                acc[k] += np.where(zb_eval[k] < 0.7, 0.0, pr) / 3.0
        for k in ev_k:
            out[k] = acc[k].astype(np.float32)
    return out

def main_n10():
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
    tr_f3 = {k: build_tree_v3_feats('train', k) for k in no_tr}
    te_f3 = {k: build_tree_v3_feats('test', k) for k in no_te}
    print(f'Built NO v3 multi-angle cone feats: C={tr_f3[no_tr[0]][1].shape[1]} ({time.time() - t0:.1f}s)', flush=True)
    sp_5f = {k: fold[k] for k in no_tr}
    sp_lp = {k: tr_plots.index(k.split('_')[0]) for k in no_tr}
    v3_5l, v3_5h = fit_v3_split(sp_5f, no_tr, tr_f3, refs)
    v3_ll, v3_lh = fit_v3_split(sp_lp, no_tr, tr_f3, refs)
    v3_5 = {k: (0.5 * v3_5l[k] + 0.5 * v3_5h[k]).astype(np.float32) for k in no_tr}
    v3_l = {k: (0.5 * v3_ll[k] + 0.5 * v3_lh[k]).astype(np.float32) for k in no_tr}
    tr_mods = {m: dict(np.load(ROOT / 'preds' / f'oof_{m}.npz')) for m in BASE_MODELS}
    te_mods = {m: dict(np.load(ROOT / 'preds' / f'test_heat_{m}.npz')) for m in BASE_MODELS}
    tr_zb, tr_tabs = ({}, {})
    for k in no_tr:
        tr_zb[k], tr_tabs[k], _ = build_tree_meta('train', k, tr_mods)
    te_zb, te_tabs = ({}, {})
    for k in no_te:
        te_zb[k], te_tabs[k], _ = build_tree_meta('test', k, te_mods)
    meta_5f = fit_meta_lgb_cpu(sp_5f, no_tr, tr_tabs, tr_zb, refs)
    meta_lp = fit_meta_lgb_cpu(sp_lp, no_tr, tr_tabs, tr_zb, refs)
    v9_oof = dict(np.load(ROOT / 'preds' / 'oof_v9_pure.npz'))
    v9_te = dict(np.load(ROOT / 'preds' / 'test_heat_v9_pure.npz'))
    _, _, r_v9 = eval_hd({k: v9_oof[k] for k in no_tr}, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, ('gauss4',))
    a_v3_5, _, rv3_5 = eval_hd(v3_5, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, ('gauss4', 'mean11'))
    a_v3_l, _, rv3_l = eval_hd(v3_l, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, ('gauss4', 'mean11'))
    print(f"Baseline v9_pure [gauss4]  | 5f={r_v9['gauss4']['sk5']:+.4f} LOPO={r_v9['gauss4']['skl']:+.4f}", flush=True)
    print(f"Solo v3 multi-angle cone   | AUC 5f={a_v3_5:.4f} LOPO={a_v3_l:.4f} | g4 5f={rv3_5['gauss4']['sk5']:+.4f} LOPO={rv3_l['gauss4']['skl']:+.4f}", flush=True)
    rows = []
    filt_list = ('gauss3.5', 'gauss4', 'gauss4.5', 'mean11')
    for w_v3 in (0.0, 0.15, 0.25, 0.35):
        for w_m in (0.0, 0.1, 0.15, 0.2, 0.25):
            if w_v3 == 0.0 and w_m == 0.0:
                continue
            w_b = 1.0 - w_v3 - w_m
            hd_5 = {k: (w_b * v9_oof[k] + w_v3 * v3_5[k] + w_m * meta_5f[k]).astype(np.float32) for k in no_tr}
            hd_l = {k: (w_b * v9_oof[k] + w_v3 * v3_l[k] + w_m * meta_lp[k]).astype(np.float32) for k in no_tr}
            a5, _, r5 = eval_hd(hd_5, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, filt_list)
            al, _, rl = eval_hd(hd_l, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, filt_list)
            for fnm in filt_list:
                s5 = r5[fnm]['sk5']
                sl = rl[fnm]['skl']
                df = abs(s5 - sl)
                rows.append((min(s5, sl) - (0.01 if df > 0.005 else 0.0), s5, sl, df, w_v3, w_m, fnm, a5, al, r5[fnm]['best']))
    rows.sort(reverse=True)
    print('\n=== Top-10 Gentle Blends (v9_pure + NO v3 + meta-LGB) ===', flush=True)
    for _, s5, sl, df, wv, wm, fnm, a5, al, bc in rows[:10]:
        mark = 'BEAT' if s5 > 0.1476 and sl > 0.1483 and (df <= 0.005) else '    '
        print(f'  {mark} wv3={wv:.2f} w_m={wm:.2f} [{fnm:8s}] | AUC {a5:.4f}/{al:.4f} | 5f {s5:+.4f} LOPO {sl:+.4f} diff={df:.4f} best={bc}', flush=True)

    def check_tau_slope(hd_map, fnm, tag_nm):
        hf = {k: FILTERS_n10[fnm](hd_map[k]) for k in no_tr}
        cset_s = list(itertools.product(Z0S, SS, TAUS, (-0.04, -0.02, 0.0, 0.02, 0.04)))

        def _pred_s(k, c):
            z0, s, tau0, slz = c
            t = S.comb(z0, s, top[k])
            if len(t) == 0:
                return t
            zb = g2[k]['zb']
            H = max(float(g2[k]['H']), 1.0)
            i = np.clip(np.round((t - zb[0]) / (zb[1] - zb[0])).astype(int), 0, len(zb) - 1)
            th = tau0 + slz * (t / H - 0.5)
            return t[hf[k][i] >= th]
        ctab = np.array([[S.tree_prf(_pred_s(k, c), refs[k])[2] for k in no_tr] for c in cset_s])
        n5, _ = V.nested_pick(ctab, fk)
        nl = np.zeros(len(no_tr))
        for p in range(n_plots):
            tr, te = (pid != p, pid == p)
            nl[te] = ctab[int(np.argmax(ctab[:, tr].mean(axis=1))), te]
        print(f'  1-DOF tau(z) [{tag_nm} | {fnm}]: 5f={S.skill(n5.mean(), cb5_mean):+.4f} LOPO={S.skill(nl.mean(), cbl_mean):+.4f}', flush=True)
    check_tau_slope({k: v9_oof[k] for k in no_tr}, 'gauss4', 'v9_pure')
    _, best_s5, best_sl, best_df, best_wv, best_wm, best_fnm, _, _, _ = rows[0]
    w_b = 1.0 - best_wv - best_wm
    best_hd5 = {k: (w_b * v9_oof[k] + best_wv * v3_5[k] + best_wm * meta_5f[k]).astype(np.float32) for k in no_tr}
    check_tau_slope(best_hd5, best_fnm, 'top_cand')
    if best_s5 > r_v9['gauss4']['sk5'] + 0.0001 and best_sl > r_v9['gauss4']['skl'] + 0.0001 and (best_df <= 0.005):
        te_v3_l, te_v3_h = fit_v3_split(None, no_tr, tr_f3, refs, no_te, te_f3)
        te_v3 = {k: (0.5 * te_v3_l[k] + 0.5 * te_v3_h[k]).astype(np.float32) for k in no_te}
        te_meta = fit_meta_lgb_cpu(None, no_tr, tr_tabs, tr_zb, refs, no_te, te_tabs, te_zb)
        te_out = {k: (w_b * v9_te[k] + best_wv * te_v3[k] + best_wm * te_meta[k]).astype(np.float32) for k in no_te}
        np.savez_compressed(ROOT / 'preds' / 'oof_no_v10_pure.npz', **best_hd5)
        np.savez_compressed(ROOT / 'preds' / 'test_heat_no_v10_pure.npz', **te_out)
        print(f'\n>>> SAVED preds/{{oof,test_heat}}_no_v10_pure.npz (wv3={best_wv:.2f}, wm={best_wm:.2f}, filt={best_fnm})', flush=True)
    else:
        print(f'\n>>> Keeping v9_pure:gauss4 for NO (top candidate 5f={best_s5:+.4f}, LOPO={best_sl:+.4f} did not beat both).', flush=True)


# ==========================================================================
# Stage module: build_no_v10.py (bn10)
# ==========================================================================

'Step 2 of Final Execution: Select & save winning 100% pure FOR-wood NO ensemble -> preds/{oof,test_heat}_no_v10_pure.npz.\n\nEvaluates blends of v9_pure + unet_rm1 + unet_gru_rm1 + CPU 3-seed meta_LGB strictly inside\n5-fold Tree-CV and 16-plot LOPO CV.\n'

def main_bn10():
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
    v9_oof = dict(np.load(ROOT / 'preds' / 'oof_v9_pure.npz'))
    v9_te = dict(np.load(ROOT / 'preds' / 'test_heat_v9_pure.npz'))
    urm_oof = dict(np.load(ROOT / 'preds' / 'oof_unet_rm1.npz'))
    urm_te = dict(np.load(ROOT / 'preds' / 'test_heat_unet_rm1.npz'))
    ugrm_oof = dict(np.load(ROOT / 'preds' / 'oof_unet_gru_rm1.npz'))
    ugrm_te = dict(np.load(ROOT / 'preds' / 'test_heat_unet_gru_rm1.npz'))
    tr_mods = {m: dict(np.load(ROOT / 'preds' / f'oof_{m}.npz')) for m in BASE_MODELS}
    te_mods = {m: dict(np.load(ROOT / 'preds' / f'test_heat_{m}.npz')) for m in BASE_MODELS}
    tr_zb, tr_tabs = ({}, {})
    for k in no_tr:
        tr_zb[k], tr_tabs[k], _ = build_tree_meta('train', k, tr_mods)
    te_zb, te_tabs = ({}, {})
    for k in no_te:
        te_zb[k], te_tabs[k], _ = build_tree_meta('test', k, te_mods)
    sp_5f = {k: fold[k] for k in no_tr}
    sp_lp = {k: tr_plots.index(k.split('_')[0]) for k in no_tr}
    m5 = fit_meta_lgb_cpu(sp_5f, no_tr, tr_tabs, tr_zb, refs)
    ml = fit_meta_lgb_cpu(sp_lp, no_tr, tr_tabs, tr_zb, refs)
    a_b, _, r_b = eval_hd({k: v9_oof[k] for k in no_tr}, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, ('gauss4',))
    b5 = r_b['gauss4']['sk5']
    bl = r_b['gauss4']['skl']
    print(f'Baseline v9_pure [gauss4] | AUC={a_b:.4f} | 5f={b5:+.4f} LOPO={bl:+.4f}', flush=True)
    cands = []
    filts = ('gauss3.5', 'gauss4', 'mean11')
    for wu in (0.0, 0.04, 0.05, 0.08):
        for wg in (0.0, 0.04, 0.06, 0.08):
            for wm in (0.0, 0.1, 0.15, 0.2):
                if wu + wg > 0.14 or (wu == 0.0 and wg == 0.0 and (wm == 0.0)):
                    continue
                wb = 1.0 - wu - wg - wm
                hd5 = {k: (wb * v9_oof[k] + wu * np.where(tr_zb[k] < 0.7, 0.0, urm_oof[k]) + wg * np.where(tr_zb[k] < 0.7, 0.0, ugrm_oof[k]) + wm * m5[k]).astype(np.float32) for k in no_tr}
                hdl = {k: (wb * v9_oof[k] + wu * np.where(tr_zb[k] < 0.7, 0.0, urm_oof[k]) + wg * np.where(tr_zb[k] < 0.7, 0.0, ugrm_oof[k]) + wm * ml[k]).astype(np.float32) for k in no_tr}
                a5, _, r5 = eval_hd(hd5, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, filts)
                al, _, rl = eval_hd(hdl, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, filts)
                for fnm in filts:
                    s5 = r5[fnm]['sk5']
                    sl = rl[fnm]['skl']
                    df = abs(s5 - sl)
                    if s5 > b5 + 0.0001 and sl > bl + 0.0001 and (df <= 0.005) and (a5 >= a_b - 0.0001):
                        sc = min(s5, sl) + 0.3 * 0.5 * (s5 + sl)
                        cands.append((sc, s5, sl, df, wu, wg, wm, fnm, a5, al, r5[fnm]['best'], hd5, hdl))
    cands.sort(reverse=True, key=lambda x: x[0])
    print('\n=== Top-12 NO Pure Candidates (strict 5f + 16-plot LOPO) ===', flush=True)
    for row in cands[:12]:
        _, s5, sl, df, wu, wg, wm, fnm, a5, al, bc, _, _ = row
        print(f'  wu={wu:.2f} wg={wg:.2f} wm={wm:.2f} [{fnm:8s}] | AUC {a5:.4f}/{al:.4f} | 5f {s5:+.4f} LOPO {sl:+.4f} diff={df:.4f} best={bc}', flush=True)
    if not cands:
        print('No candidate beat v9_pure:gauss4 cleanly -> saving v9_pure copy for NO.', flush=True)
        oof_pure = {k: v9_oof[k].astype(np.float32) for k in no_tr}
        te_pure = {k: v9_te[k].astype(np.float32) for k in no_te}
        best_filt = 'gauss4'
    else:
        _, s5, sl, df, wu, wg, wm, best_filt, a5, al, _, oof_pure, hdl_best = cands[0]
        wb = 1.0 - wu - wg - wm
        te_meta = fit_meta_lgb_cpu(None, no_tr, tr_tabs, tr_zb, refs, no_te, te_tabs, te_zb)
        te_pure = {k: (wb * v9_te[k] + wu * np.where(te_zb[k] < 0.7, 0.0, urm_te[k]) + wg * np.where(te_zb[k] < 0.7, 0.0, ugrm_te[k]) + wm * te_meta[k]).astype(np.float32) for k in no_te}
        print(f'\n>>> WINNING NO PURE: wu={wu:.2f} wg={wg:.2f} wm={wm:.2f} filt={best_filt} | AUC {a5:.4f} | 5f={s5:+.4f} LOPO={sl:+.4f}', flush=True)
    np.savez_compressed(ROOT / 'preds' / 'oof_no_v10_pure.npz', **oof_pure)
    np.savez_compressed(ROOT / 'preds' / 'test_heat_no_v10_pure.npz', **te_pure)
    print(f'Saved preds/{{oof,test_heat}}_no_v10_pure.npz (best_filt={best_filt}) in {time.time() - t0:.1f}s', flush=True)


# ==========================================================================
# Stage module: build_no_v11.py (bn11)
# ==========================================================================

'Phase 3.2 (NO): Upgrade 100% pure NO ensemble with Multi-View 2D side-projection detector (mv2d_no1)\nand expanded Meta-LGB (adding mv2d_no1 + unet_rm1 + unet_gru_rm1 context), strictly gated on BOTH\n5-fold Tree-CV and 16-plot LOPO CV against v10_pure.\n\nUsage: python src/build_no_v11.py\n'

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

def build_tabs_v11(ids, split: str, tr_mods: dict, mv_map: dict, urm_map: dict, ugrm_map: dict):
    zbs, tabs = ({}, {})
    for k in ids:
        zb, xt, _ = build_tree_meta(split, k, tr_mods)
        zbs[k] = zb
        ex = np.hstack([_extra_cols(mv_map[k]), _extra_cols(urm_map[k]), _extra_cols(ugrm_map[k])])
        tabs[k] = np.hstack([xt, ex]).astype(np.float32)
    return (zbs, tabs)

def main_bn11():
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
    v9_oof = dict(np.load(ROOT / 'preds' / 'oof_v9_pure.npz'))
    v9_te = dict(np.load(ROOT / 'preds' / 'test_heat_v9_pure.npz'))
    urm_oof = dict(np.load(ROOT / 'preds' / 'oof_unet_rm1.npz'))
    urm_te = dict(np.load(ROOT / 'preds' / 'test_heat_unet_rm1.npz'))
    ugrm_oof = dict(np.load(ROOT / 'preds' / 'oof_unet_gru_rm1.npz'))
    ugrm_te = dict(np.load(ROOT / 'preds' / 'test_heat_unet_gru_rm1.npz'))
    tr_mods = {m: dict(np.load(ROOT / 'preds' / f'oof_{m}.npz')) for m in BASE_MODELS}
    te_mods = {m: dict(np.load(ROOT / 'preds' / f'test_heat_{m}.npz')) for m in BASE_MODELS}
    tr_zb_10, tabs_10 = ({}, {})
    for k in no_tr:
        tr_zb_10[k], tabs_10[k], _ = build_tree_meta('train', k, tr_mods)
    sp_5f = {k: fold[k] for k in no_tr}
    sp_lp = {k: tr_plots.index(k.split('_')[0]) for k in no_tr}
    m10_5 = fit_meta_lgb_cpu(sp_5f, no_tr, tabs_10, tr_zb_10, refs)
    m10_l = fit_meta_lgb_cpu(sp_lp, no_tr, tabs_10, tr_zb_10, refs)
    v10_5f = {k: (0.8 * v9_oof[k] + 0.05 * np.where(tr_zb_10[k] < 0.7, 0.0, urm_oof[k]) + 0.15 * m10_5[k]).astype(np.float32) for k in no_tr}
    v10_lopo = {k: (0.8 * v9_oof[k] + 0.05 * np.where(tr_zb_10[k] < 0.7, 0.0, urm_oof[k]) + 0.15 * m10_l[k]).astype(np.float32) for k in no_tr}
    v10_oof = dict(np.load(ROOT / 'preds' / 'oof_no_v10_pure.npz'))
    v10_te = dict(np.load(ROOT / 'preds' / 'test_heat_no_v10_pure.npz'))
    mv_5f = dict(np.load(ROOT / 'preds' / 'oof_mv2d_no1.npz'))
    mv_lp = dict(np.load(ROOT / 'preds' / 'oof_mv2d_no1_lopo.npz'))
    mv_te = dict(np.load(ROOT / 'preds' / 'test_heat_mv2d_no1.npz'))
    tr_zb, tabs_5f = build_tabs_v11(no_tr, 'train', tr_mods, mv_5f, urm_oof, ugrm_oof)
    _, tabs_lp = build_tabs_v11(no_tr, 'train', tr_mods, mv_lp, urm_oof, ugrm_oof)
    te_zb, tabs_te = build_tabs_v11(no_te, 'test', te_mods, mv_te, urm_te, ugrm_te)
    m11_5 = fit_meta_lgb_cpu(sp_5f, no_tr, tabs_5f, tr_zb, refs)
    m11_l = fit_meta_lgb_cpu(sp_lp, no_tr, tabs_lp, tr_zb, refs)
    mv_cal_5, mv_cal_l = ({}, {})
    for sp_map, mv_src, v_ref, dest in ((sp_5f, mv_5f, v10_5f, mv_cal_5), (sp_lp, mv_lp, v10_lopo, mv_cal_l)):
        for sv in sorted(set(sp_map.values())):
            tr_k = [k for k in no_tr if sp_map[k] != sv]
            ev_k = [k for k in no_tr if sp_map[k] == sv]
            x_v = np.concatenate([mv_src[k][tr_zb[k] >= 0.7] for k in tr_k])
            y_v = np.concatenate([v_ref[k][tr_zb[k] >= 0.7] for k in tr_k])
            sl_c, ic_c = np.polyfit(x_v, y_v, 1)
            for k in ev_k:
                dest[k] = np.clip(sl_c * mv_src[k] + ic_c, 0.0, 1.0).astype(np.float32)
    x_all = np.concatenate([mv_5f[k][tr_zb[k] >= 0.7] for k in no_tr])
    y_all = np.concatenate([v10_5f[k][tr_zb[k] >= 0.7] for k in no_tr])
    sl_f, ic_f = np.polyfit(x_all, y_all, 1)
    mv_cal_te = {k: np.clip(sl_f * mv_te[k] + ic_f, 0.0, 1.0).astype(np.float32) for k in no_te}
    a_b5, _, r_b5 = eval_hd(v10_5f, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, ('gauss4',))
    a_bl, _, r_bl = eval_hd(v10_lopo, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, ('gauss4',))
    b5 = r_b5['gauss4']['sk5']
    bl = r_bl['gauss4']['skl']
    print(f'Leakage-free v10_pure [gauss4] | AUC={a_b5:.4f} | 5f={b5:+.4f} LOPO={bl:+.4f}', flush=True)
    a_m, _, rm_5 = eval_hd(m11_5, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, ('gauss4',))
    _, _, rm_l = eval_hd(m11_l, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, ('gauss4',))
    print(f"Solo meta_v11_LGB     [gauss4] | AUC={a_m:.4f} | 5f={rm_5['gauss4']['sk5']:+.4f} LOPO={rm_l['gauss4']['skl']:+.4f}", flush=True)
    cands = []
    filts = ('gauss3.5', 'gauss4', 'gauss4.5', 'mean11')
    for w_mv in (0.0, 0.02, 0.04, 0.06):
        for w_lgb in (0.0, 0.03, 0.06, 0.1, 0.14):
            if w_mv == 0.0 and w_lgb == 0.0:
                continue
            w_b = 1.0 - w_mv - w_lgb
            hd5 = {k: (w_b * v10_5f[k] + w_mv * np.where(tr_zb[k] < 0.7, 0.0, mv_cal_5[k]) + w_lgb * m11_5[k]).astype(np.float32) for k in no_tr}
            hdl = {k: (w_b * v10_lopo[k] + w_mv * np.where(tr_zb[k] < 0.7, 0.0, mv_cal_l[k]) + w_lgb * m11_l[k]).astype(np.float32) for k in no_tr}
            a5, _, r5 = eval_hd(hd5, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, filts)
            al, _, rl = eval_hd(hdl, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, filts)
            for fnm in filts:
                s5 = r5[fnm]['sk5']
                sl = rl[fnm]['skl']
                df = abs(s5 - sl)
                if s5 > b5 + 0.0001 and sl > bl + 0.0001 and (df <= 0.005) and (a5 >= a_b5 - 0.0001):
                    sc = min(s5, sl) + 0.3 * 0.5 * (s5 + sl)
                    cands.append((sc, s5, sl, df, w_mv, w_lgb, fnm, a5, al, r5[fnm]['best'], hd5))
    cands.sort(reverse=True, key=lambda x: x[0])
    print('\n=== Top-12 NO v11 Candidates (strict 5f + 16-plot LOPO) ===', flush=True)
    for row in cands[:12]:
        _, s5, sl, df, wmv, wlg, fnm, a5, al, bc, _ = row
        print(f'  wmv={wmv:.2f} wlgb={wlg:.2f} [{fnm:8s}] | AUC {a5:.4f}/{al:.4f} | 5f {s5:+.4f} LOPO {sl:+.4f} diff={df:.4f} best={bc}', flush=True)
    if not cands:
        print('No candidate beat v10_pure:gauss4 cleanly -> keeping v10_pure copy for NO.', flush=True)
        oof_pure = {k: v10_oof[k].astype(np.float32) for k in no_tr}
        te_pure = {k: v10_te[k].astype(np.float32) for k in no_te}
        best_filt = 'gauss4'
    else:
        _, s5, sl, df, wmv, wlg, best_filt, a5, al, _, oof_pure = cands[0]
        wb = 1.0 - wmv - wlg
        te_m11 = fit_meta_lgb_cpu(None, no_tr, tabs_5f, tr_zb, refs, no_te, tabs_te, te_zb)
        te_pure = {k: (wb * v10_te[k] + wmv * np.where(te_zb[k] < 0.7, 0.0, mv_cal_te[k]) + wlg * te_m11[k]).astype(np.float32) for k in no_te}
        print(f'\n>>> WINNING NO v11: wmv={wmv:.2f} wlgb={wlg:.2f} filt={best_filt} | AUC {a5:.4f} | 5f={s5:+.4f} LOPO={sl:+.4f}', flush=True)
    np.savez_compressed(ROOT / 'preds' / 'oof_no_v11_pure.npz', **oof_pure)
    np.savez_compressed(ROOT / 'preds' / 'test_heat_no_v11_pure.npz', **te_pure)
    print(f'Saved preds/{{oof,test_heat}}_no_v11_pure.npz (best_filt={best_filt}) in {time.time() - t0:.1f}s', flush=True)

NT = SimpleNamespace(_run_tab_version=_run_tab_version, extract_ray_feats=extract_ray_feats, main=main_nt, make_feats=make_feats)
NM = SimpleNamespace(BASE_MODELS=BASE_MODELS, FILTERS=FILTERS_nm, LABELS=LABELS, MetaCNN=MetaCNN, SS=SS, TAUS=TAUS, Z0S=Z0S, _lag=_lag, build_tree_meta=build_tree_meta, eval_hd=eval_hd, fit_meta_split=fit_meta_split, fit_predict_cnn=fit_predict_cnn, main=main_nm)
N10 = SimpleNamespace(FILTERS=FILTERS_n10, NS=NS, SLOPES=SLOPES, _w6_stats=_w6_stats, build_tree_v3_feats=build_tree_v3_feats, fit_meta_lgb_cpu=fit_meta_lgb_cpu, fit_v3_split=fit_v3_split, main=main_n10)
BN10 = SimpleNamespace(main=main_bn10)
BN11 = SimpleNamespace(_extra_cols=_extra_cols, build_tabs_v11=build_tabs_v11, main=main_bn11)

if __name__ == "__main__":
    if "--stage" not in sys.argv and ("-h" in sys.argv or "--help" in sys.argv):
        print("usage:", Path(sys.argv[0]).name, "--stage {tabular,meta,v10,bv10,bv11} [stage args...]")
        raise SystemExit(0)
    _ap = argparse.ArgumentParser(add_help=False)
    _ap.add_argument("--stage", choices=["tabular", "meta", "v10", "bv10", "bv11"], required=True)
    _a, _rest = _ap.parse_known_args()
    sys.argv = [sys.argv[0], *_rest]
    if _a.stage == "tabular":
        main_nt()
    elif _a.stage == "meta":
        main_nm()
    elif _a.stage == "v10":
        main_n10()
    elif _a.stage == "bv10":
        main_bn10()
    elif _a.stage == "bv11":
        main_bn11()
