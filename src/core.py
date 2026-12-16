"""Shared evaluation, folding, prediction combination, verification, and submission packaging utilities.

Consolidates: score_v2, ensemble, evalcv, eval_v2, eval_no, final_v2, verify_sub, package, blend_search.
"""
import os
os.environ["PYTHONWARNINGS"] = "ignore"

import argparse
import itertools
import json
import pickle
import re
import sys
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"


def _W():
    import train_whorl_1d_base as W
    return W


# ==========================================================================
# Stage module: score_v2.py (s2)
# ==========================================================================

"Local copy of the 9 Nov 2026 FOR-wood whorl scorer (Skill), plus the blind comb baseline it is measured against.\n\nRules (Codabench page, update 2026-11-09):\n  - per tree, predictions are matched one-to-one to reference whorls within +-5 cm: the largest number of pairs, and among\n    those the smallest total height error (here: Hungarian assignment with a large cost for pairs beyond 5 cm)\n  - predictions more than 5 cm above the tree's highest reference whorl are ignored; there is no lower limit\n  - per-tree precision / recall / F1; a missing tree counts as F1 0\n  - Skill per source = (F1 - F1_comb) / (1 - F1_comb), F1 = mean tree F1 over the source's trees; board Skill = mean of FI, NO, SE\n  - the comb ignores the point cloud: whorls evenly spaced from a fixed start height to the top of the tree, spacing and start\n    tuned per source on the training data\n"

TOL = 0.05

EPS = 1e-09

def match(pred, ref, tol=TOL):
    """max-cardinality, then min-total-error one-to-one matching; returns (tp, errors)"""
    if len(pred) == 0 or len(ref) == 0:
        return (0, [])
    t = tol + EPS
    D = np.abs(np.asarray(pred, float)[:, None] - np.asarray(ref, float)[None, :])
    C = np.where(D <= t, D, 1000.0)
    r, c = linear_sum_assignment(C)
    ok = D[r, c] <= t
    return (int(ok.sum()), list(D[r, c][ok]))

def tp_count(pred, ref, tol=TOL):
    """maximum number of one-to-one pairs within tol; on a line the two-pointer sweep over sorted heights is optimal
    (same count as match(), which additionally minimises the total error)"""
    t = tol + EPS
    i = j = tp = 0
    while i < len(pred) and j < len(ref):
        if pred[i] < ref[j] - t:
            i += 1
        elif ref[j] < pred[i] - t:
            j += 1
        else:
            tp += 1
            i += 1
            j += 1
    return tp

def tree_prf(pred, ref, tol=TOL):
    """precision, recall, F1 of one tree under the new rules (predictions > top label + tol are ignored)"""
    t = tol + EPS
    ref = np.sort(np.asarray(ref, float))
    pred = np.sort(np.asarray(pred, float))
    if len(ref):
        pred = pred[pred <= ref[-1] + t]
    tp = tp_count(pred, ref, tol)
    P = tp / len(pred) if len(pred) else 0.0
    R = tp / len(ref) if len(ref) else 0.0
    return (P, R, 2 * P * R / (P + R) if P + R > 0 else 0.0)

def comb(z0, s, top):
    """the blind baseline: evenly spaced heights from z0 to the tree top"""
    return np.arange(z0, top + 1e-09, s) if top >= z0 else np.zeros(0)

def fit_comb(trees, z0s=np.arange(0.0, 12.01, 0.1), ss=np.arange(0.1, 1.001, 0.01)):
    """trees: list of (refs, top). Grid-search the (start, spacing) that maximises mean tree F1; returns (z0, s, F1)"""
    best = (0.0, 0.5, -1.0)
    for s in ss:
        for z0 in z0s:
            f = np.mean([tree_prf(comb(z0, s, top), ref)[2] for ref, top in trees])
            if f > best[2]:
                best = (float(z0), float(s), float(f))
    return best

def skill(f1, f1_comb):
    return (f1 - f1_comb) / (1 - f1_comb)


# ==========================================================================
# Stage module: ensemble.py (ens)
# ==========================================================================

'Average two whorl heatmap models on the 1-cm grid and pick peaks.\nusage: python src/ensemble.py oof <tag1(2cm)> <tag2(1cm)> [w1]          -> tune thr/dist on out-of-fold heatmaps, write preds/ens_<t1>_<t2>.json\n       python src/ensemble.py test <tag1> <tag2> <out_tag>              -> preds/whorls_<out_tag>.csv from preds/test_heat_<tag>.npz'

def load_grid(cache, split):
    _W().CACHE = cache
    return _W().load(split)

def src_of(t):
    import re
    if re.fullmatch('\\d+', t):
        return 'FI'
    if re.fullmatch('plot\\d+_tree\\d+', t):
        return 'NO'
    return 'SE'

def main_ens():
    mode, t1, t2 = sys.argv[1:4]
    if mode == 'oofsrc':
        w1 = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
        b = pd.read_csv(_W().DATA / 'train/branch_references.csv')
        b['TreeID'] = b.TreeID.astype(str)
        refs = {k: g.Z.values for k, g in b.groupby('TreeID')}
        g2 = load_grid('cache2', 'train')
        _W().targets(g2, refs)
        g1 = load_grid('cache', 'train')
        o1 = dict(np.load(ROOT / 'preds' / f'oof_{t1}.npz'))
        o2 = dict(np.load(ROOT / 'preds' / f'oof_{t2}.npz'))
        ens = {k: w1 * np.interp(g2[k]['zb'], g1[k]['zb'], o1[k]) + (1 - w1) * o2[k] for k in o2}
        cfg = {'w1': w1, 'per_source': {}}
        tp = fp = fn = 0
        for s_ in ('FI', 'SE', 'NO'):
            sub = {k: v for k, v in ens.items() if src_of(k) == s_}
            best = None
            for thr in np.arange(0.1, 0.61, 0.05):
                for dist in (4, 5, 6, 7, 8, 10, 12):
                    r = _W().evaluate(sub, g2, thr, dist)['all']
                    if best is None or r['F1'] > best[0]['F1']:
                        best = (r, float(round(thr, 2)), dist)
            r, thr, dist = best
            cfg['per_source'][s_] = dict(thr=thr, dist=dist, F1=r['F1'])
            for k, v in sub.items():
                z = _W().peaks(v, g2[k]['zb'], thr, dist)
                a, b_, c, _ = _W().match(z, g2[k]['Z'], 0.05)
                tp += a
                fp += b_
                fn += c
            print(f"{s_}: F1 {r['F1']:.4f} P {r['P']:.3f} R {r['R']:.3f} thr {thr} dist {dist}")
        P = tp / max(tp + fp, 1)
        R = tp / max(tp + fn, 1)
        cfg['F1'] = 2 * P * R / (P + R)
        print(f"per-source ensemble overall F1 {cfg['F1']:.4f}")
        (ROOT / 'preds').mkdir(parents=True, exist_ok=True)
        json.dump(cfg, open(ROOT / 'preds' / f'enssrc_{t1}_{t2}.json', 'w'), indent=1)
        return
    if mode == 'testsrc':
        out = sys.argv[4]
        cfg = json.load(open(sys.argv[5] if len(sys.argv) > 5 else ROOT / 'preds' / f'enssrc_{t1}_{t2}.json'))
        g2 = load_grid('cache2', 'test')
        g1 = load_grid('cache', 'test')
        h1 = dict(np.load(ROOT / 'preds' / f'test_heat_{t1}.npz'))
        h2 = dict(np.load(ROOT / 'preds' / f'test_heat_{t2}.npz'))
        rows = []
        for k in h2:
            c = cfg['per_source'][src_of(k)]
            p = cfg['w1'] * np.interp(g2[k]['zb'], g1[k]['zb'], h1[k]) + (1 - cfg['w1']) * h2[k]
            z = np.sort(_W().peaks(p, g2[k]['zb'], c['thr'], c['dist']))
            if len(z) == 0:
                z = np.array([float(g2[k]['zb'][int(np.argmax(p))])])
            rows += [(k, round(float(v), 4), j + 1) for j, v in enumerate(z)]
        pd.DataFrame(rows, columns=['TreeID', 'Z', 'whorl_number']).to_csv((ROOT / 'preds').mkdir(parents=True, exist_ok=True) or ROOT / 'preds' / f'whorls_{out}.csv', index=False)
        print('test trees', len(h2), 'whorls', len(rows))
        return
    if mode == 'oof':
        w1 = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
        b = pd.read_csv(_W().DATA / 'train/branch_references.csv')
        b['TreeID'] = b.TreeID.astype(str)
        refs = {k: g.Z.values for k, g in b.groupby('TreeID')}
        src = dict(zip(b.TreeID, b.source))
        g2 = load_grid('cache2', 'train')
        _W().targets(g2, refs)
        g1 = load_grid('cache', 'train')
        o1 = dict(np.load(ROOT / 'preds' / f'oof_{t1}.npz'))
        o2 = dict(np.load(ROOT / 'preds' / f'oof_{t2}.npz'))
        ens = {k: w1 * np.interp(g2[k]['zb'], g1[k]['zb'], o1[k]) + (1 - w1) * o2[k] for k in o2}
        best = None
        for thr in np.arange(0.15, 0.56, 0.05):
            for dist in (5, 6, 7, 8, 10, 12):
                r = _W().evaluate(ens, g2, thr, dist)['all']
                if best is None or r['F1'] > best[0]['F1']:
                    best = (r, float(round(thr, 2)), dist)
        r, thr, dist = best
        bs = _W().evaluate(ens, g2, thr, dist, by=lambda t: src[t])
        print(f"ensemble w1 {w1}: F1 {r['F1']:.4f} P {r['P']:.3f} R {r['R']:.3f} thr {thr} dist {dist} | " + ' '.join((f"{k} {v['F1']:.3f}" for k, v in bs.items())))
        (ROOT / 'preds').mkdir(parents=True, exist_ok=True)
        json.dump(dict(w1=w1, thr=thr, dist=dist, F1=r['F1'], by_source={k: v['F1'] for k, v in bs.items()}), open(ROOT / 'preds' / f'ens_{t1}_{t2}.json', 'w'), indent=1)
    else:
        out = sys.argv[4]
        cfg = json.load(open(ROOT / 'preds' / f'ens_{t1}_{t2}.json'))
        g2 = load_grid('cache2', 'test')
        g1 = load_grid('cache', 'test')
        h1 = dict(np.load(ROOT / 'preds' / f'test_heat_{t1}.npz'))
        h2 = dict(np.load(ROOT / 'preds' / f'test_heat_{t2}.npz'))
        rows = []
        for k in h2:
            p = cfg['w1'] * np.interp(g2[k]['zb'], g1[k]['zb'], h1[k]) + (1 - cfg['w1']) * h2[k]
            z = np.sort(_W().peaks(p, g2[k]['zb'], cfg['thr'], cfg['dist']))
            rows += [(k, round(float(v), 4), j + 1) for j, v in enumerate(z)]
        pd.DataFrame(rows, columns=['TreeID', 'Z', 'whorl_number']).to_csv((ROOT / 'preds').mkdir(parents=True, exist_ok=True) or ROOT / 'preds' / f'whorls_{out}.csv', index=False)
        print('test trees', len(h2), 'whorls', len(rows))


# ==========================================================================
# Stage module: evalcv.py (ecv)
# ==========================================================================

"Honest out-of-fold evaluation of whorl heatmaps for the official metric (mean per-tree F1 at +-5 cm).\n\nPer-source (thr, dist) are tuned with NESTED CV: for each outer fold the setting is chosen on the other 4 folds' OOF trees\nand applied to the held-out fold, so the reported number carries no threshold-tuning optimism. Also reports the score at\nv3's fixed settings (FI 0.2/8, SE 0.3/5, NO 0.6/4 on the 1-cm grid). Test-mix estimate weights sources by test tree counts.\n\nusage: python src/evalcv.py <tag_2cm or -> <tag_1cm or -> [w1=0.5]\n       a tag may be a comma list (averaged), e.g. v1s3m_src,v1x  ;  '-' skips that grid\n"

NTEST = {'FI': 45, 'SE': 12, 'NO': 7}

V3 = {'FI': (0.2, 8), 'SE': (0.3, 5), 'NO': (0.6, 4)}

GRID = [(round(t, 2), d) for t in np.arange(0.1, 0.61, 0.05) for d in (4, 5, 6, 8, 10, 12)]

_G = {}

def grids():
    if not _G:
        b = pd.read_csv(_W().DATA / 'train/branch_references.csv')
        b['TreeID'] = b.TreeID.astype(str)
        refs = {k: g.Z.values for k, g in b.groupby('TreeID')}
        g2 = load_grid('cache2', 'train')
        _W().targets(g2, refs)
        g1 = load_grid('cache', 'train')
        src = dict(zip(b.TreeID, b.source))
        fold = _W().folds_for(sorted(g2), src)
        _G.update(g1=g1, g2=g2, fold=fold)
    return _G

def to1cm(h):
    """map a heatmap dict onto the 1-cm (cache2) grid; 2-cm (cache) heatmaps are linearly interpolated"""
    G = grids()
    g1, g2 = (G['g1'], G['g2'])
    return {k: v if len(v) == len(g2[k]['zb']) else np.interp(g2[k]['zb'], g1[k]['zb'], v) for k, v in h.items()}

def load_tags(spec):
    if spec == '-':
        return None
    hs = [to1cm(dict(np.load(ROOT / 'preds' / f'oof_{t}.npz'))) for t in spec.split(',')]
    return {k: np.mean([h[k] for h in hs], 0) for k in hs[0]}

def combine(o1, o2, w1=0.5):
    if o1 is None:
        return o2
    if o2 is None:
        return o1
    return {k: w1 * o1[k] + (1 - w1) * o2[k] for k in o2}

def combine_many(hs, ws=None):
    hs = [h for h in hs if h is not None]
    ws = ws or [1.0 / len(hs)] * len(hs)
    return {k: sum((w * h[k] for w, h in zip(ws, hs))) for k in hs[0]}

def tree_f1(v, k, thr, dist):
    g2 = grids()['g2']
    z = _W().peaks(v, g2[k]['zb'], thr, dist)
    if len(z) == 0:
        z = np.array([float(g2[k]['zb'][int(np.argmax(v))])])
    tp, fp, fn, _ = _W().match(z, g2[k]['Z'], 0.05)
    P = tp / max(tp + fp, 1)
    R = tp / max(tp + fn, 1)
    return (2 * P * R / max(P + R, 1e-09), P, R)

def score(ens, verbose=True, label=''):
    """returns dict with nested per-source mean tree F1, fixed-v3 F1 and the test-mix estimates"""
    G = grids()
    fold = G['fold']
    out = {}
    for s in ('FI', 'SE', 'NO'):
        ks = sorted((k for k in ens if src_of(k) == s))
        tab = {g: {k: tree_f1(ens[k], k, *g) for k in ks} for g in GRID}
        nested = []
        for f in range(5):
            tr = [k for k in ks if fold[k] != f]
            te = [k for k in ks if fold[k] == f]
            best = max(GRID, key=lambda g: np.mean([tab[g][k][0] for k in tr]))
            nested += [tab[best][k] for k in te]
        fixed = [tree_f1(ens[k], k, *V3[s]) for k in ks]
        best_all = max(GRID, key=lambda g: np.mean([tab[g][k][0] for k in ks]))
        out[s] = dict(nested=np.mean([x[0] for x in nested]), nP=np.mean([x[1] for x in nested]), nR=np.mean([x[2] for x in nested]), fixed=np.mean([x[0] for x in fixed]), best=np.mean([tab[best_all][k][0] for k in ks]), best_g=best_all, per_tree=np.array([x[0] for x in nested]))
    mix_nested = sum((NTEST[s] * (out[s]['nested'] if s != 'NO' else out[s]['fixed']) for s in NTEST)) / 64
    mix_fixed = sum((NTEST[s] * out[s]['fixed'] for s in NTEST)) / 64
    out['mix_nested'] = mix_nested
    out['mix_fixed'] = mix_fixed
    out['fise_nested'] = (45 * out['FI']['nested'] + 12 * out['SE']['nested']) / 57
    if verbose:
        print(f"{label:28s} FI nested {out['FI']['nested']:.4f} (P {out['FI']['nP']:.3f} R {out['FI']['nR']:.3f}) fixed {out['FI']['fixed']:.4f} | SE nested {out['SE']['nested']:.4f} fixed {out['SE']['fixed']:.4f} | NO fixed {out['NO']['fixed']:.4f} nested {out['NO']['nested']:.4f} | FI+SE nested {out['fise_nested']:.4f} | mix nested {mix_nested:.4f} fixed {mix_fixed:.4f}", flush=True)
    return out


# ==========================================================================
# Stage module: eval_v2.py (ev2)
# ==========================================================================

"Out-of-fold evaluation under the 9 Nov 2026 rules (score_v2): per-source mean tree F1, Skill vs a nested comb, board-style mean.\n\nEverything is nested over the 5 tree folds (grouped by tree, stratified by source): the comb (start, spacing) and every\nstrategy's settings are chosen on the other 4 folds and scored on the held-out fold, like the comb the organisers tune on train.\n\nusage: python src/eval_v2.py <labels.csv> <tags,comma,sep>      e.g. data/.../train/branch_references.csv v1s8_src,v2s8_src,d1es,d2es\n"

THR = [round(t, 2) for t in np.arange(0.05, 0.61, 0.05)]

DIST = (4, 6, 8, 10, 12, 16, 20, 30, 40)

Z0S_ev2 = np.arange(0.0, 12.01, 0.1)

SS_ev2 = np.arange(0.1, 1.001, 0.01)

def setup(labels, tags):
    b = pd.read_csv(labels)
    b['TreeID'] = b.TreeID.astype(str)
    refs = {k: np.sort(g.Z.values) for k, g in b.groupby('TreeID')}
    g2 = grids()['g2']
    fold = grids()['fold']
    heat = combine_many([load_tags(t) for t in tags.split(',')])
    top = {k: float(g2[k]['zb'][-1]) for k in heat}
    return (refs, g2, fold, heat, top)

def comb_table(ks, refs, top):
    """F1 of every (start, spacing) comb on every tree: array [n_combos, n_trees]"""
    combos = list(itertools.product(Z0S_ev2, SS_ev2))
    return (combos, np.array([[tree_prf(comb(z0, s, top[k]), refs[k])[2] for k in ks] for z0, s in combos]))

def nested_pick(table, fk):
    """for each outer fold pick the row with the best mean on the other folds; returns held-out per-tree values and picks"""
    out = np.zeros(table.shape[1])
    picks = []
    for f in range(5):
        tr, te = (fk != f, fk == f)
        i = int(np.argmax(table[:, tr].mean(1)))
        out[te] = table[i, te]
        picks.append(i)
    return (out, picks)

def peaks_table(ks, heat, g2, refs, extra=None):
    """F1 of model peaks for every (thr, dist) on every tree; extra(k, z) may add predictions (e.g. comb teeth)"""
    rows, settings = ([], list(itertools.product(THR, DIST)))
    for thr, dist in settings:
        r = []
        for k in ks:
            z = _W().peaks(heat[k], g2[k]['zb'], thr, dist)
            if len(z) == 0:
                z = np.array([float(g2[k]['zb'][int(np.argmax(heat[k]))])])
            if extra is not None:
                z = extra(k, np.sort(z))
            r.append(tree_prf(z, refs[k])[2])
        rows.append(r)
    return (settings, np.array(rows))

def main_ev2():
    labels, tags = (sys.argv[1], sys.argv[2])
    refs, g2, fold, heat, top = setup(labels, tags)
    res = {}
    for s in ('FI', 'SE', 'NO'):
        ks = sorted((k for k in heat if src_of(k) == s and k in refs))
        fk = np.array([fold[k] for k in ks])
        combos, ct = comb_table(ks, refs, top)
        comb_f, cp = nested_pick(ct, fk)
        sets, pt = peaks_table(ks, heat, g2, refs)
        model_f, mp = nested_pick(pt, fk)
        fixed = {'FI': (0.3, 12), 'SE': (0.35, 4), 'NO': (0.6, 4)}[s]
        v7_f = pt[sets.index(fixed)] if fixed in sets else None
        cb = combos[int(np.argmax(ct.mean(1)))]
        res[s] = dict(comb=comb_f.mean(), model=model_f.mean(), v7=v7_f.mean() if v7_f is not None else np.nan, comb_all=cb)
        print(f"{s}: trees {len(ks)} | comb F1 {comb_f.mean():.4f} (all-train pick start {cb[0]:.1f} m, spacing {cb[1]:.2f} m) | model nested F1 {model_f.mean():.4f} (picks {[sets[i] for i in mp]}) | v7 setting {res[s]['v7']:.4f}", flush=True)
        for name in ('model', 'v7'):
            print(f"    skill {name}: {skill(res[s][name], res[s]['comb']):+.4f}")
    for name in ('model', 'v7'):
        print(f"board-style mean skill ({name}): {np.mean([skill(res[s][name], res[s]['comb']) for s in ('FI', 'SE', 'NO')]):+.4f}")


# ==========================================================================
# Stage module: eval_no.py (eno)
# ==========================================================================

"Strategies for a weak source (Norway) under the 9 Nov rules, all nested over the 5 tree folds:\n  comb      the organisers' blind baseline (start, spacing) tuned on the training folds  -> Skill 0 by definition\n  fcomb     the same dense comb, but teeth are dropped where the model heatmap (max within +-5 cm) is below tau\n  model     model peaks (thr, dist)\nusage: python src/eval_no.py <labels.csv> <tags> [source=NO]\n"

Z0S_eno = np.arange(0.0, 8.01, 0.2)

SS_eno = (0.1, 0.11, 0.12, 0.13, 0.15, 0.2, 0.25, 0.3)

TAUS = (0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.16, 0.2, 0.25, 0.3)

def fcomb(heat_max, zb, z0, s, top, tau):
    t = comb(z0, s, top)
    if tau <= 0 or len(t) == 0:
        return t
    i = np.clip(np.round((t - zb[0]) / (zb[1] - zb[0])).astype(int), 0, len(zb) - 1)
    return t[heat_max[i] >= tau]

def main_eno():
    labels, tags = (sys.argv[1], sys.argv[2])
    src = sys.argv[3] if len(sys.argv) > 3 else 'NO'
    refs, g2, fold, heat, top = setup(labels, tags)
    ks = sorted((k for k in heat if src_of(k) == src and k in refs))
    fk = np.array([fold[k] for k in ks])
    hm = {k: maximum_filter1d(heat[k], 11) for k in ks}
    combos = list(itertools.product(Z0S_eno, SS_eno, TAUS))
    tab = np.array([[tree_prf(fcomb(hm[k], g2[k]['zb'], z0, s, top[k], tau), refs[k])[2] for k in ks] for z0, s, tau in combos])
    plain = np.array([c[2] == 0 for c in combos])
    comb_f, cp = nested_pick(np.where(plain[:, None], tab, -1), fk)
    fc_f, fp = nested_pick(tab, fk)
    sets, pt = peaks_table(ks, heat, g2, refs)
    mod_f, mp = nested_pick(pt, fk)
    best_all = combos[int(np.argmax(tab.mean(1)))]
    print(f'{src}: {len(ks)} trees | comb F1 {comb_f.mean():.4f} picks {[tuple((round(x, 2) for x in combos[i])) for i in cp]}')
    print(f'   filtered comb F1 {fc_f.mean():.4f} picks {[tuple((round(x, 2) for x in combos[i])) for i in fp]} | skill {skill(fc_f.mean(), comb_f.mean()):+.4f}')
    print(f'   model peaks F1 {mod_f.mean():.4f} | skill {skill(mod_f.mean(), comb_f.mean()):+.4f} | all-train best filtered comb {best_all}')
    d = fc_f - comb_f
    rng = np.random.default_rng(0)
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    print(f'   filtered - comb per-tree F1: {d.mean():+.4f} [95% boot {np.percentile(boots, 2.5):+.4f}, {np.percentile(boots, 97.5):+.4f}]')


# ==========================================================================
# Stage module: final_v2.py (fv2)
# ==========================================================================

"Final whorl predictions for the 9 Nov 2026 rules (Skill per source, predictions above a tree's top label ignored).\n\nFI and SE: average the CNN heatmaps, pick peaks with (thr, dist) and optionally extend above the highest peak with teeth every\n`ext` m up to the tree top (`ext` 0 = off); the setting is chosen on the out-of-fold heatmaps of the same ensemble against the\ngiven labels (mean tree F1, score_v2). NO: the model is no better than the blind comb there (nested CV, 9 Nov), so predict the\ncomb (start, spacing) tuned on the training trees, from the start height to the tree top. Writes preds/whorls_<out>.csv.\n\nusage: python src/final_v2.py <out_tag> <labels.csv> <tag1> <tag2> ... [--no-rule comb|auto]\n  --no-rule auto (v8b): for NO pick, on all training trees, the best of the plain comb, the heatmap-filtered comb (teeth kept only\n  where the heatmap max within +-5 cm reaches tau; eval_no.py) and model peaks. Default comb = v8a.\n"

EXT = (0,)

def _no_filter(h, kind):
    if kind.startswith('gauss'):
        return gaussian_filter1d(h, float(kind[5:]))
    if kind == 'mean11':
        return uniform_filter1d(h, 11)
    if kind == 'mean9':
        return uniform_filter1d(h, 9)
    return maximum_filter1d(h, 11)

def predict(h, zb, top, thr, dist, ext):
    z = np.sort(_W().peaks(h, zb, thr, dist))
    if len(z) == 0:
        z = np.array([float(zb[int(np.argmax(h))])])
    if ext > 0:
        z = np.concatenate([z, comb(z.max() + ext, ext, top)])
    return z

def main_fv2():
    rule = sys.argv[sys.argv.index('--no-rule') + 1] if '--no-rule' in sys.argv else 'comb'
    no_filt = sys.argv[sys.argv.index('--no-filt') + 1] if '--no-filt' in sys.argv else 'max11'
    skip_idx = set()
    for flag in ('--no-rule', '--no-filt'):
        if flag in sys.argv:
            j = sys.argv.index(flag)
            skip_idx.update((j, j + 1))
    args = [a for i, a in enumerate(sys.argv[1:], 1) if i not in skip_idx]
    out, labels, tags = (args[0], args[1], args[2:])
    refs, g2, fold, oof, top = setup(labels, ','.join(tags))
    cfg = {'tags': tags, 'labels': labels, 'per_source': {}}
    for s in ('FI', 'SE'):
        ks = sorted((k for k in oof if src_of(k) == s and k in refs))
        res = {g: np.mean([tree_prf(predict(oof[k], g2[k]['zb'], top[k], *g), refs[k])[2] for k in ks]) for g in itertools.product(THR, DIST, EXT)}
        g = max(res, key=res.get)
        cfg['per_source'][s] = dict(rule='peaks', thr=float(g[0]), dist=int(g[1]), ext=float(g[2]), oof_tree_F1=float(res[g]))
    ks = sorted((k for k in oof if src_of(k) == 'NO' and k in refs))
    z0, sp, f = fit_comb([(refs[k], top[k]) for k in ks], z0s=np.arange(0.0, 8.01, 0.1), ss=np.arange(0.1, 0.601, 0.01))
    cfg['per_source']['NO'] = dict(rule='comb', start=round(z0, 2), spacing=round(sp, 2), train_tree_F1=f)
    if rule == 'auto':
        hm = {k: _no_filter(oof[k], no_filt) for k in ks}
        taus = TAUS if no_filt == 'max11' else tuple(np.round(np.arange(0.12, 0.35, 0.01), 2))
        cand = {('fcomb',) + c: np.mean([tree_prf(fcomb(hm[k], g2[k]['zb'], c[0], c[1], top[k], c[2]), refs[k])[2] for k in ks]) for c in itertools.product(Z0S_eno, SS_eno, taus)}
        cand.update({('peaks', g[0], g[1]): np.mean([tree_prf(predict(oof[k], g2[k]['zb'], top[k], g[0], g[1], 0), refs[k])[2] for k in ks]) for g in itertools.product(THR, DIST)})
        b = max(cand, key=cand.get)
        if cand[b] > f:
            cfg['per_source']['NO'] = dict(rule='fcomb', no_filt=no_filt, start=round(float(b[1]), 2), spacing=float(b[2]), tau=float(b[3]), train_tree_F1=float(cand[b])) if b[0] == 'fcomb' else dict(rule='peaks', thr=float(b[1]), dist=int(b[2]), ext=0.0, train_tree_F1=float(cand[b]))
    t2 = load_grid('cache2', 'test')
    t1 = load_grid('cache', 'test')
    heats = [dict(np.load(ROOT / 'preds' / f'test_heat_{t}.npz')) for t in tags]
    rows = []
    for k in sorted(t2):
        zb = t2[k]['zb']
        tp = float(zb[-1])
        c = cfg['per_source'][src_of(k)]
        h = np.mean([x[k] if len(x[k]) == len(zb) else np.interp(zb, t1[k]['zb'], x[k]) for x in heats], 0)
        if c['rule'] == 'comb':
            z = comb(c['start'], c['spacing'], tp)
        elif c['rule'] == 'fcomb':
            z = fcomb(_no_filter(h, no_filt), zb, c['start'], c['spacing'], tp, c['tau'])
        else:
            z = predict(h, zb, tp, c['thr'], c['dist'], c['ext'])
        if len(z) == 0:
            z = np.array([float(zb[int(np.argmax(h))])])
        rows += [(k, round(float(v), 4), j + 1) for j, v in enumerate(np.sort(z))]
    pd.DataFrame(rows, columns=['TreeID', 'Z', 'whorl_number']).to_csv((ROOT / 'preds').mkdir(parents=True, exist_ok=True) or ROOT / 'preds' / f'whorls_{out}.csv', index=False)
    json.dump(cfg, open(ROOT / 'preds' / f'final_{out}.json', 'w'), indent=1)
    print(json.dumps(cfg['per_source']), '| test whorls', len(rows), {s: sum((1 for r in rows if src_of(r[0]) == s)) for s in ('FI', 'SE', 'NO')})


# ==========================================================================
# Stage module: verify_sub.py (vs)
# ==========================================================================

'Verify final submission CSVs and zip archive schema against test dataset requirements.'

def verify_zip(zip_path: Path):
    test_ids = sorted((p.stem for p in (ROOT / 'data/ST_WhorlDetection_StemEstimation/test/laz').glob('*.laz')))
    with zipfile.ZipFile(zip_path, 'r') as zf:
        names = zf.namelist()
        print('ZIP contents:', names)
        assert 'branch_references.csv' in names, 'Missing branch_references.csv'
        assert 'stem_references.csv' in names, 'Missing stem_references.csv'
        with zf.open('branch_references.csv') as f:
            w = pd.read_csv(f)
        with zf.open('stem_references.csv') as f:
            s = pd.read_csv(f)
    w['TreeID'] = w['TreeID'].astype(str)
    s['TreeID'] = s['TreeID'].astype(str)
    assert list(w.columns) == ['TreeID', 'Z', 'whorl_number'], f'Bad whorl cols: {w.columns}'
    assert list(s.columns) == ['TreeID', 'Z', 'D'], f'Bad stem cols: {s.columns}'
    assert not w.isna().any().any(), 'NaNs in whorl_detections.csv'
    assert not s.isna().any().any(), 'NaNs in stem_profiles.csv'
    w_ids = set(w['TreeID'].unique())
    s_ids = set(s['TreeID'].unique())
    missing_w = set(test_ids) - w_ids
    missing_s = set(test_ids) - s_ids
    print(f'Whorls: {len(w)} rows across {len(w_ids)}/{len(test_ids)} trees (missing {len(missing_w)})')
    print(f'Stem:   {len(s)} rows across {len(s_ids)}/{len(test_ids)} trees (missing {len(missing_s)})')
    assert not missing_s, f'Missing stem trees: {missing_s}'
    for tid, g in w.groupby('TreeID'):
        z = g['Z'].values
        assert np.all(np.diff(z) >= 0), f'Non-sorted Z in {tid}'
        assert list(g['whorl_number']) == list(range(1, len(g) + 1)), f'Bad whorl_number in {tid}'
    for tid, g in s.groupby('TreeID'):
        d = g['D'].values
        assert np.all(np.isfinite(d)) and np.all(d > 0) and np.all(d < 2.0), f'Invalid D in {tid}'
    print('ALL SUBMISSION SCHEMA CHECKS PASSED!')


# ==========================================================================
# Stage module: package.py (pkg)
# ==========================================================================

'Build a FOR-wood submission zip from preds/whorls_<wtag>.csv and preds/stem_<stag>.csv.\n\nusage: python src/package.py <whorl_tag> <stem_tag> <name>   -> submissions/<name>.zip (branch_references.csv + stem_references.csv)\nChecks: exact column names, every test tree present, finite values, whorl_number = 1..n in height order.'

TEST = sorted((p.stem for p in (ROOT / 'data/ST_WhorlDetection_StemEstimation/test/laz').glob('*.laz')))

def main_pkg():
    wtag, stag, name = sys.argv[1:4]
    w = pd.read_csv(ROOT / 'preds' / f'whorls_{wtag}.csv')
    s = pd.read_csv(ROOT / 'preds' / f'stem_{stag}.csv')
    w['TreeID'] = w.TreeID.astype(str)
    s['TreeID'] = s.TreeID.astype(str)
    w = w.sort_values(['TreeID', 'Z'])
    w['whorl_number'] = w.groupby('TreeID').cumcount() + 1
    assert list(w.columns) == ['TreeID', 'Z', 'whorl_number'], w.columns
    assert list(s.columns) == ['TreeID', 'Z', 'D'], s.columns
    assert np.isfinite(w.Z).all() and np.isfinite(s[['Z', 'D']].values).all()
    miss_w = set(TEST) - set(w.TreeID)
    miss_s = set(TEST) - set(s.TreeID)
    print(f'whorls: {len(w)} rows, {w.TreeID.nunique()} trees (missing {sorted(miss_w)[:5]}) | stem: {len(s)} rows, {s.TreeID.nunique()} trees (missing {sorted(miss_s)[:5]})')
    out = ROOT / 'submissions' / f'{name}.zip'
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('branch_references.csv', w.to_csv(index=False))
        z.writestr('stem_references.csv', s.to_csv(index=False))
    print('wrote', out, out.stat().st_size, 'bytes')


# ==========================================================================
# Stage module: blend_search.py (bs)
# ==========================================================================

'Fast nested-CV per-source heatmap blend evaluator & composite exporter.'

SRCS = ('FI', 'SE', 'NO')

src_of_bs = src_of

def get_comb_cache(labels, ids):
    cache_p = ROOT / 'preds' / 'comb_cache_v2.pkl'
    if cache_p.exists():
        with open(cache_p, 'rb') as f:
            return pickle.load(f)
    b = pd.read_csv(labels)
    b['TreeID'] = b.TreeID.astype(str)
    refs = {k: np.sort(g.Z.values) for k, g in b.groupby('TreeID')}
    G = grids()
    g2 = G['g2']
    fold = G['fold']
    top = {k: float(g2[k]['zb'][-1]) for k in ids}
    cache = {}
    for s in SRCS:
        ks = sorted((k for k in ids if src_of_bs(k) == s and k in refs))
        fk = np.array([fold[k] for k in ks])
        f1 = lambda fn: np.array([tree_prf(fn(k), refs[k])[2] for k in ks])
        if s == 'NO':
            cset = [c for c in itertools.product(Z0S_eno, SS_eno, (0.0,))]
            ctab = np.array([f1(lambda k, c=c: comb(c[0], c[1], top[k])) for c in cset])
            comb, _ = nested_pick(ctab, fk)
        else:
            _, ct = comb_table(ks, refs, top)
            comb, _ = nested_pick(ct, fk)
        cache[s] = (ks, fk, comb, refs, top, g2)
    cache_p.parent.mkdir(exist_ok=True)
    with open(cache_p, 'wb') as f:
        pickle.dump(cache, f)
    return cache

def load_all_heats(tags, mode='train', g2=None, g1=None, test_grids=None):
    out = {}
    for t in tags:
        p = ROOT / 'preds' / (f'oof_{t}.npz' if mode == 'train' else f'test_heat_{t}.npz')
        if not p.exists():
            continue
        d = dict(np.load(p))
        aligned = {}
        if mode == 'train':
            for k, v in d.items():
                zb2 = g2[k]['zb']
                aligned[k] = np.asarray(v, np.float32) if len(v) == len(zb2) else np.interp(zb2, g1[k]['zb'], v).astype(np.float32)
        else:
            for k, v in d.items():
                zb2 = test_grids[k]['zb']
                if len(v) == len(zb2):
                    aligned[k] = np.asarray(v, np.float32)
                else:
                    zb1 = np.load(ROOT / 'cache' / 'test' / f'{k}.npz')['zb']
                    aligned[k] = np.interp(zb2, zb1, v).astype(np.float32)
        out[t] = aligned
    return out

def eval_per_source(comb_cache, heat_dict, name='', use_fcomb=True):
    skills = {}
    f1s = {}
    for s in SRCS:
        ks, fk, comb, refs, top, g2 = comb_cache[s]
        f1 = lambda fn: np.array([tree_prf(fn(k), refs[k])[2] for k in ks])
        psets = list(itertools.product(THR, DIST))
        ptab = np.array([f1(lambda k, g=g: predict(heat_dict[k], g2[k]['zb'], top[k], g[0], g[1], 0)) for g in psets])
        if s == 'NO' and use_fcomb:
            hm = {k: maximum_filter1d(heat_dict[k], 11) for k in ks}
            cset = list(itertools.product(Z0S_eno, SS_eno, TAUS))
            ctab = np.array([f1(lambda k, c=c: fcomb(hm[k], g2[k]['zb'], c[0], c[1], top[k], c[2])) for c in cset])
            new, _ = nested_pick(np.vstack([ctab, ptab]), fk)
        else:
            new, _ = nested_pick(ptab, fk)
        skills[s] = skill(new.mean(), comb.mean())
        f1s[s] = float(new.mean())
    board = float(np.mean(list(skills.values())))
    print(f"{name:34s} | FI {skills['FI']:+.4f} ({f1s['FI']:.4f})  SE {skills['SE']:+.4f} ({f1s['SE']:.4f})  NO {skills['NO']:+.4f} ({f1s['NO']:.4f}) | board {board:+.4f}", flush=True)
    return (skills, board)

def smooth_rerank_blend(base_dict, rerank_dict, ids, alpha=0.35):
    kern = ((-2, 0.35), (-1, 0.7), (0, 1.0), (1, 0.7), (2, 0.35))
    out = {}
    for k in ids:
        base = base_dict[k]
        rr = rerank_dict[k]
        L = len(base)
        nz = np.flatnonzero(rr > 0)
        bump = np.zeros(L, dtype=np.float32)
        for c in nz:
            p = float(rr[c])
            for off, w_ in kern:
                j = int(c) + off
                if 0 <= j < L:
                    bump[j] = max(bump[j], p * w_)
        out[k] = (1.0 - alpha) * base + alpha * bump
    return out

def _parse_term(term):
    w = 1.0
    p = 1.0
    t = term.strip()
    if '*' in t:
        w_s, t = t.split('*', 1)
        w = float(w_s)
    if '^' in t:
        t, p_s = t.split('^', 1)
        p = float(p_s)
    return (t.strip(), w, p)

def eval_spec(comb_cache, heats, rr_dict, ids, spec):
    """Evaluate a spec like 'd2rm+unet2' or '0.18*n2+0.10*unet_attn1^1.8'."""
    alpha = 0.0
    if '@rr:' in spec:
        mstr, astr = spec.split('@rr:')
        alpha = float(astr)
    else:
        mstr = spec
    terms = [_parse_term(tok) for tok in mstr.split('+') if _parse_term(tok)[0] in heats]
    wsum = sum((w for _, w, _ in terms))
    hd = {k: sum((w * (heats[m][k] ** p if p != 1.0 else heats[m][k]) for m, w, p in terms)) / wsum for k in ids}
    if alpha > 0 and rr_dict is not None:
        hd = smooth_rerank_blend(hd, rr_dict, ids, alpha=alpha)
    return hd

def main_bs():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument('--tags', default='n1,n2,nrm1,nrm2,gru1,d2rm,unet2,unet_fast1,cn_v1,cn_bal,unet_attn1')
    ap.add_argument('--rerank', default='')
    ap.add_argument('--fi', default='')
    ap.add_argument('--se', default='')
    ap.add_argument('--no', default='')
    ap.add_argument('--out-tag', default='')
    ap.add_argument('--fit-test', action='store_true')
    ap.add_argument('--labels', default=str(ROOT / 'data/ST_WhorlDetection_StemEstimation/train/branch_references.csv'))
    a = ap.parse_args()
    G = grids()
    g1, g2 = (G['g1'], G['g2'])
    b = pd.read_csv(a.labels)
    b['TreeID'] = b.TreeID.astype(str)
    refs = {k: np.sort(g.Z.values) for k, g in b.groupby('TreeID')}
    ids = sorted((k for k in g2 if k in refs))
    comb_cache = get_comb_cache(a.labels, ids)
    print(f'Loaded comb_cache in {time.time() - t0:.1f}s', flush=True)
    tags = [t.strip() for t in a.tags.split(',') if t.strip()]
    heats = load_all_heats(tags, 'train', g2=g2, g1=g1)
    avail = list(heats.keys())
    print('Available OOFs:', avail, flush=True)
    rr_dict = None
    if a.rerank:
        p = ROOT / 'preds' / f'{a.rerank}.npz'
        if p.exists():
            rr_dict = {k: np.asarray(v, np.float32) for k, v in dict(np.load(p)).items()}
    if a.fi and a.se and a.no:
        src_specs = {'FI': a.fi, 'SE': a.se, 'NO': a.no}
        hd_comp = {}
        for s, sp in src_specs.items():
            sub_ids = [k for k in ids if src_of_bs(k) == s]
            hd_comp.update(eval_spec(comb_cache, heats, rr_dict, sub_ids, sp))
        eval_per_source(comb_cache, hd_comp, name=f'COMP({a.fi}|{a.se}|{a.no})', use_fcomb=True)
        if a.out_tag:
            np.savez_compressed(ROOT / 'preds' / f'oof_{a.out_tag}.npz', **hd_comp)
            print('Saved', ROOT / 'preds' / f'oof_{a.out_tag}.npz', flush=True)
            if a.fit_test:
                test_ids = sorted((p.stem for p in (ROOT / 'cache2' / 'test').glob('*.npz')))
                test_grids = {k: dict(np.load(ROOT / 'cache2' / 'test' / f'{k}.npz')) for k in test_ids}
                heats_te = load_all_heats(tags, 'test', test_grids=test_grids)
                rr_te = None
                if a.rerank:
                    te_name = a.rerank.replace('oof_', 'test_heat_')
                    tp = ROOT / 'preds' / f'{te_name}.npz'
                    if tp.exists():
                        rr_te = {k: np.asarray(v, np.float32) for k, v in dict(np.load(tp)).items()}
                hd_te = {}
                for s, sp in src_specs.items():
                    sub_ids = [k for k in test_ids if src_of_bs(k) == s]
                    hd_te.update(eval_spec(comb_cache, heats_te, rr_te, sub_ids, sp))
                np.savez_compressed(ROOT / 'preds' / f'test_heat_{a.out_tag}.npz', **hd_te)
                print('Saved', ROOT / 'preds' / f'test_heat_{a.out_tag}.npz', flush=True)
        return
    candidates = [('base6', ['n1', 'n2', 'nrm2', 'nrm1', 'gru1', 'd2rm']), ('core4', ['nrm2', 'gru1', 'd2rm', 'unet2']), ('gru1+d2rm+unet2', ['gru1', 'd2rm', 'unet2']), ('nrm2+d2rm+unet2', ['nrm2', 'd2rm', 'unet2']), ('d2rm+unet2', ['d2rm', 'unet2']), ('n2+core4', ['n2', 'nrm2', 'gru1', 'd2rm', 'unet2']), ('core4+uf1', ['nrm2', 'gru1', 'd2rm', 'unet2', 'unet_fast1']), ('best_1cm', ['n2', 'nrm2', 'd2rm', 'unet2'])]
    for extra in ('cn_v1', 'cn_bal', 'unet_c8b'):
        if extra in heats:
            candidates.append((f'core4+{extra}', ['nrm2', 'gru1', 'd2rm', 'unet2', extra]))
            candidates.append((f'only_{extra}', [extra]))
            candidates.append((f'd2rm+unet2+{extra}', ['d2rm', 'unet2', extra]))
    if 'cn_v1' in heats and 'unet_c8b' in heats:
        candidates.append(('core4+cn_v1+unet_c8b', ['nrm2', 'gru1', 'd2rm', 'unet2', 'cn_v1', 'unet_c8b']))
        candidates.append(('core3+cn_v1+unet_c8b', ['nrm2', 'd2rm', 'unet2', 'cn_v1', 'unet_c8b']))
        candidates.append(('1cm_all+gru1', ['n2', 'nrm2', 'gru1', 'd2rm', 'unet2', 'cn_v1', 'unet_c8b']))
    if 'cn_v1' in heats and 'cn_bal' in heats:
        candidates.append(('core4+cn_v1+cn_bal', ['nrm2', 'gru1', 'd2rm', 'unet2', 'cn_v1', 'cn_bal']))
    for cname, mlist in candidates:
        mlist = [m for m in mlist if m in heats]
        if not mlist:
            continue
        hd = {k: np.mean([heats[m][k] for m in mlist], axis=0) for k in ids}
        eval_per_source(comb_cache, hd, name=cname, use_fcomb=True)
        if rr_dict is not None and len(mlist) >= 3:
            for alpha in (0.3, 0.45):
                bhd = smooth_rerank_blend(hd, rr_dict, ids, alpha=alpha)
                eval_per_source(comb_cache, bhd, name=f'{cname}+rr_{alpha:.2f}', use_fcomb=True)



def package_submission(wtag: str, stag: str, name: str, root: Path = ROOT) -> Path:
    test_ids = sorted(p.stem for p in (root / "data/ST_WhorlDetection_StemEstimation/test/laz").glob("*.laz"))
    w = pd.read_csv(root / "preds" / f"whorls_{wtag}.csv")
    s = pd.read_csv(root / "preds" / f"stem_{stag}.csv")
    w["TreeID"] = w.TreeID.astype(str); s["TreeID"] = s.TreeID.astype(str)
    w = w.sort_values(["TreeID", "Z"], kind="mergesort")
    w["whorl_number"] = w.groupby("TreeID").cumcount() + 1
    assert list(w.columns) == ["TreeID", "Z", "whorl_number"], w.columns
    assert list(s.columns) == ["TreeID", "Z", "D"], s.columns
    assert np.isfinite(w.Z).all() and np.isfinite(s[["Z", "D"]].values).all()
    miss_w = set(test_ids) - set(w.TreeID); miss_s = set(test_ids) - set(s.TreeID)
    assert not miss_w and not miss_s, (miss_w, miss_s)
    out = root / "submissions" / f"{name}.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("branch_references.csv", w.to_csv(index=False))
        z.writestr("stem_references.csv", s.to_csv(index=False))
    print("wrote", out, out.stat().st_size, "bytes")
    return out

S = SimpleNamespace(EPS=EPS, TOL=TOL, comb=comb, fit_comb=fit_comb, match=match, skill=skill, tp_count=tp_count, tree_prf=tree_prf)
ENS = SimpleNamespace(load_grid=load_grid, main=main_ens, src_of=src_of)
E = SimpleNamespace(GRID=GRID, NTEST=NTEST, V3=V3, _G=_G, combine=combine, combine_many=combine_many, grids=grids, load_tags=load_tags, score=score, to1cm=to1cm, tree_f1=tree_f1)
V = SimpleNamespace(DIST=DIST, SS=SS_ev2, THR=THR, Z0S=Z0S_ev2, comb_table=comb_table, main=main_ev2, nested_pick=nested_pick, peaks_table=peaks_table, setup=setup)
EN = SimpleNamespace(SS=SS_eno, TAUS=TAUS, Z0S=Z0S_eno, fcomb=fcomb, main=main_eno)
F2 = SimpleNamespace(EXT=EXT, _no_filter=_no_filter, main=main_fv2, predict=predict)
VS = SimpleNamespace(verify_zip=verify_zip)
PKG = SimpleNamespace(TEST=TEST, main=main_pkg)
BS = SimpleNamespace(SRCS=SRCS, _parse_term=_parse_term, eval_per_source=eval_per_source, eval_spec=eval_spec, get_comb_cache=get_comb_cache, load_all_heats=load_all_heats, main=main_bs, smooth_rerank_blend=smooth_rerank_blend, src_of=src_of_bs)

def _main_verify():
    verify_zip(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'submissions/sub_v18_pure.zip')


if __name__ == "__main__":
    if "--stage" not in sys.argv and ("-h" in sys.argv or "--help" in sys.argv):
        print("usage:", Path(sys.argv[0]).name, "--stage {final,blend,package,verify} [stage args...]")
        raise SystemExit(0)
    _ap = argparse.ArgumentParser(add_help=False)
    _ap.add_argument("--stage", choices=["final", "blend", "package", "verify"], required=True)
    _a, _rest = _ap.parse_known_args()
    sys.argv = [sys.argv[0], *_rest]
    if _a.stage == "final":
        main_fv2()
    elif _a.stage == "blend":
        main_bs()
    elif _a.stage == "package":
        main_pkg()
    elif _a.stage == "verify":
        _main_verify()
