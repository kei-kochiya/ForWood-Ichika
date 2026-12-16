"""TLS candidate patch refiners (`patch_refiner` v10 + `patch_refiner_v15`)."""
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import maximum_filter1d
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
from core import E, F2 as Fv2, S, V, src_of
from tls_patches import PP


# ==========================================================================
# Stage module: patch_refiner.py (pr10)
# ==========================================================================

'Raw .laz 2D (dz, rho) branch-ray PatchLocNet (sub-cm dz) & PatchClsNet + TLS-LR + Heatmap Encoder.\n\nDocker-safe GPU footprint: batch_size=128, bfloat16 AMP, <500 MB VRAM total.\nStrictly evaluates every model/blend on:\n  - 5-fold Tree-CV (W.folds_for over all 189 trees)\n  - FI 6-Plot Leave-One-Plot-Out (LOPO) CV (plots 1,2,3,4,6,7)\n  - SE 5-Site Leave-One-Site-Out (LOSO) CV (center, edge, north, road, west)\n\nUsage:\n  e:\\coda\\.venv\\Scripts\\python.exe src/patch_refiner.py [--seeds 3] [--bs 128]\n'

DZ_STEP_pr10 = 0.0075

CROP_LEN = 41

HALF_CROP = 20

CENTER_BIN = 32

SITES = ('center', 'edge', 'north', 'road', 'west')

FI_PLOTS = (1, 2, 3, 4, 6, 7)

TLS_LR_COLS = list(range(17))

class Res2d(nn.Module):

    def __init__(self, ch):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.n1 = nn.GroupNorm(8, ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.n2 = nn.GroupNorm(8, ch)

    def forward(self, x):
        h = F.gelu(self.n1(self.c1(x)))
        return F.gelu(x + self.n2(self.c2(h)))

class Res1d(nn.Module):

    def __init__(self, ch, k=5, drop=0.1):
        super().__init__()
        self.c1 = nn.Conv1d(ch, ch, k, padding=k // 2)
        self.n1 = nn.GroupNorm(8, ch)
        self.c2 = nn.Conv1d(ch, ch, k, padding=k // 2)
        self.n2 = nn.GroupNorm(8, ch)
        self.drop = nn.Dropout1d(drop) if drop > 0 else nn.Identity()

    def forward(self, x):
        h = self.drop(F.gelu(self.n1(self.c1(x))))
        return F.gelu(x + self.n2(self.c2(h)))

class Backbone2d(nn.Module):
    """2-D (dz, rho) branch-ray feature extractor: (B, 6, 41, 18) -> (B, 64, 41)."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(6, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.GELU())
        self.b1 = Res2d(32)
        self.b2 = Res2d(32)
        self.b3 = Res2d(32)
        self.pool = nn.AvgPool2d((1, 2))

    def forward(self, p):
        h = self.b1(self.stem(p))
        h = self.pool(h)
        h = self.pool(self.b2(h))
        h = self.b3(h)
        return torch.cat([h.mean(-1), h.amax(-1)], dim=1)

class PatchLocNet(nn.Module):
    """Equivariant soft-argmax 1-D sub-cm offset predictor over [-15..+15 cm]."""

    def __init__(self):
        super().__init__()
        self.bb = Backbone2d()
        self.in1d = nn.Sequential(nn.Conv1d(64 + 8 + 2, 64, 1), nn.GroupNorm(8, 64), nn.GELU())
        self.blocks = nn.Sequential(Res1d(64, 5, 0.1), Res1d(64, 5, 0.1), Res1d(64, 5, 0.1))
        self.head = nn.Conv1d(64, 1, 1)
        dz_g = (torch.arange(CROP_LEN, dtype=torch.float32) - HALF_CROP) * DZ_STEP_pr10
        self.register_buffer('dz_grid', dz_g[None, :])

    def forward(self, p, hp, sc2):
        f2 = self.bb(p)
        sc_b = sc2[:, :, None].expand(-1, -1, CROP_LEN)
        h = self.in1d(torch.cat([f2, hp, sc_b], dim=1))
        h = self.blocks(h)
        logits = self.head(h).squeeze(1)
        probs = F.softmax(logits, dim=1)
        dz_hat = (probs * self.dz_grid).sum(dim=1)
        return (dz_hat, logits)

class PatchClsNet(nn.Module):
    """Raw 2-D (dz, rho) branch-ray + scalar meta whorl classifier."""

    def __init__(self, n_scalars):
        super().__init__()
        self.bb = Backbone2d()
        self.in1d = nn.Sequential(nn.Conv1d(64 + 8 + 2, 64, 1), nn.GroupNorm(8, 64), nn.GELU())
        self.blocks = nn.Sequential(Res1d(64, 5, 0.15), Res1d(64, 5, 0.15))
        self.attn_w = nn.Conv1d(64, 1, 1)
        self.mlp = nn.Sequential(nn.Linear(192 + n_scalars, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(0.25), nn.Linear(96, 48), nn.GELU(), nn.Dropout(0.15), nn.Linear(48, 1))

    def forward(self, p, hp, sc2, sc_all):
        f2 = self.bb(p)
        sc_b = sc2[:, :, None].expand(-1, -1, CROP_LEN)
        h = self.blocks(self.in1d(torch.cat([f2, hp, sc_b], dim=1)))
        c_band = h[:, :, 17:24]
        c_mean = c_band.mean(-1)
        c_max = c_band.amax(-1)
        aw = F.softmax(self.attn_w(h), dim=-1)
        a_pool = (h * aw).sum(-1)
        feat = torch.cat([c_mean, c_max, a_pool, sc_all], dim=1)
        return self.mlp(feat).squeeze(1)

def _crop_batch(P_dev, H_dev, idx, shifts):
    """Vectorized crop of 41-bin windows from 65-bin buffers on GPU: shifts in integer bins."""
    B = idx.shape[0]
    starts = CENTER_BIN - HALF_CROP + shifts
    pos = starts[:, None] + torch.arange(CROP_LEN, device=P_dev.device)[None, :]
    p_b = P_dev[idx].float()
    h_b = H_dev[idx].float()
    p_crop = torch.gather(p_b, 2, pos[:, None, :, None].expand(B, 6, CROP_LEN, 18))
    h_crop = torch.gather(h_b, 2, pos[:, None, :].expand(B, 8, CROP_LEN))
    return (p_crop, h_crop)

def train_eval_loc(P_dev, H_dev, sc2_norm, d_gt_dev, is_se_dev, tr_mask_np, te_idx_np, te_all_dev, epochs=40, bs=128, seeds=3, lr=0.002):
    dev = P_dev.device
    tr_idx_np = np.flatnonzero(tr_mask_np)
    tr_idx_dev = torch.from_numpy(tr_idx_np).to(dev)
    te_idx_dev = torch.from_numpy(te_idx_np).to(dev)
    n_tr = len(tr_idx_np)
    steps_per_ep = max(25, (n_tr + bs - 1) // bs)
    dz_g = ((torch.arange(CROP_LEN, device=dev, dtype=torch.float32) - HALF_CROP) * DZ_STEP_pr10)[None, :]
    tta_shifts = (-4, -2, 0, 2, 4)

    def _predict_set(net, q_idx_dev):
        net.eval()
        out = torch.zeros(len(q_idx_dev), device=dev)
        with torch.no_grad():
            for st in range(0, len(q_idx_dev), 256):
                qi = q_idx_dev[st:st + 256]
                acc = torch.zeros(len(qi), device=dev)
                for sb in tta_shifts:
                    sh = torch.full((len(qi),), sb, device=dev, dtype=torch.long)
                    pc, hc = _crop_batch(P_dev, H_dev, qi, sh)
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
                        dz_h, _ = net(pc, hc, sc2_norm[qi])
                    acc += dz_h.float() + sb * DZ_STEP_pr10
                out[st:st + 256] = acc / len(tta_shifts)
        return out.cpu().numpy()
    pred_te = np.zeros(len(te_idx_np), dtype=np.float64)
    pred_tr_oof_ref = np.zeros(len(te_all_dev), dtype=np.float64)
    for s in range(seeds):
        torch.manual_seed(100 + s)
        if dev.type == 'cuda':
            torch.cuda.manual_seed_all(100 + s)
        net = PatchLocNet().to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.001)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per_ep)
        for _ in range(epochs):
            net.train()
            for _ in range(steps_per_ep):
                r = torch.randint(0, n_tr, (bs,), device=dev)
                bi = tr_idx_dev[r]
                sh = torch.randint(-8, 9, (bs,), device=dev)
                delta = sh.float() * DZ_STEP_pr10
                dz_tgt = d_gt_dev[bi] - delta
                ok = (torch.abs(dz_tgt) <= 0.13).float()
                sw = torch.where(is_se_dev[bi] == 1, 2.0, 1.0) * ok
                pc, hc = _crop_batch(P_dev, H_dev, bi, sh)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
                    dz_h, logits = net(pc, hc, sc2_norm[bi])
                l1 = F.smooth_l1_loss(dz_h.float(), dz_tgt, beta=0.015, reduction='none')
                gt_g = torch.exp(-0.5 * ((dz_g - dz_tgt[:, None]) / 0.015) ** 2)
                gt_g = gt_g / gt_g.sum(dim=1, keepdim=True).clamp_min(1e-09)
                kl = F.kl_div(F.log_softmax(logits.float(), dim=1), gt_g, reduction='none').sum(dim=1)
                loss = ((l1 + 0.25 * kl) * sw).sum() / sw.sum().clamp_min(1.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                sched.step()
        pred_te += _predict_set(net, te_idx_dev) / seeds
        if len(te_all_dev):
            pred_tr_oof_ref += _predict_set(net, te_all_dev) / seeds
    return (pred_te.astype(np.float32), pred_tr_oof_ref.astype(np.float32))

def train_eval_cls(P_dev, H_dev, sc2_norm, sc_all_norm, y_dev, is_se_dev, center_shift_dev, tr_idx_np, te_idx_np, epochs=30, bs=128, seeds=3, lr=0.0015):
    dev = P_dev.device
    tr_idx_dev = torch.from_numpy(tr_idx_np).to(dev)
    te_idx_dev = torch.from_numpy(te_idx_np).to(dev)
    n_tr = len(tr_idx_np)
    steps_per_ep = max(30, (n_tr + bs - 1) // bs)
    n_sc = sc_all_norm.shape[1]

    def _predict_set(net, q_idx_dev):
        net.eval()
        out = torch.zeros(len(q_idx_dev), device=dev)
        with torch.no_grad():
            for st in range(0, len(q_idx_dev), 256):
                qi = q_idx_dev[st:st + 256]
                sh = center_shift_dev[qi]
                pc, hc = _crop_batch(P_dev, H_dev, qi, sh)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
                    logits = net(pc, hc, sc2_norm[qi], sc_all_norm[qi])
                out[st:st + 256] = torch.sigmoid(logits.float())
        return out.cpu().numpy()
    pred_te = np.zeros(len(te_idx_np), dtype=np.float64)
    for s in range(seeds):
        torch.manual_seed(500 + s)
        if dev.type == 'cuda':
            torch.cuda.manual_seed_all(500 + s)
        net = PatchClsNet(n_sc).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.002)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per_ep)
        for _ in range(epochs):
            net.train()
            for _ in range(steps_per_ep):
                r = torch.randint(0, n_tr, (bs,), device=dev)
                bi = tr_idx_dev[r]
                jitter = torch.randint(-1, 2, (bs,), device=dev)
                sh = torch.clamp(center_shift_dev[bi] + jitter, -8, 8)
                pc, hc = _crop_batch(P_dev, H_dev, bi, sh)
                sc_noisy = sc_all_norm[bi] + 0.05 * torch.randn_like(sc_all_norm[bi])
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
                    logits = net(pc, hc, sc2_norm[bi], sc_noisy)
                sw = torch.where(is_se_dev[bi] == 1, 2.5, 1.0)
                loss = (F.binary_cross_entropy_with_logits(logits.float(), y_dev[bi].float(), reduction='none') * sw).sum() / sw.sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                sched.step()
        pred_te += _predict_set(net, te_idx_dev) / seeds
    return pred_te.astype(np.float32)

def _norm_fit_apply(patches_np, scalars_np, tr_mask):
    p_tr = patches_np[tr_mask].astype(np.float32)
    p_mu = p_tr.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
    p_sd = (p_tr.std(axis=(0, 2, 3), keepdims=True) + 1e-06).astype(np.float32)
    s_tr = scalars_np[tr_mask].astype(np.float32)
    s_mu = s_tr.mean(axis=0, keepdims=True).astype(np.float32)
    s_sd = (s_tr.std(axis=0, keepdims=True) + 1e-06).astype(np.float32)
    return (p_mu, p_sd, s_mu, s_sd)

def encode_candidates_to_heatmap(zs, scores, zb, scale=1.0):
    L = len(zb)
    dz = float(zb[1] - zb[0])
    h = np.zeros(L, np.float32)
    for z, p in zip(zs, scores):
        if p <= 0.0:
            continue
        i = int(np.clip(round((float(z) - float(zb[0])) / dz), 1, L - 2))
        off = float(np.clip((float(z) - float(zb[i])) / dz, -0.45, 0.45))
        ps = float(p * scale)
        a = max(0.0, ps * (0.6 - 0.8 * off))
        c = max(0.0, ps * (0.6 + 0.8 * off))
        if ps > h[i]:
            h[i] = ps
        if a > h[i - 1]:
            h[i - 1] = a
        if c > h[i + 1]:
            h[i + 1] = c
    return h

def nested_pick_any(table, gvec):
    """Exact nested CV parameter selection across arbitrary fold/site/plot IDs."""
    uniq = sorted(set((int(x) for x in gvec)))
    out = np.zeros(table.shape[1], dtype=np.float64)
    picks = []
    for u in uniq:
        tr, te = (gvec != u, gvec == u)
        i = int(np.argmax(table[:, tr].mean(axis=1)))
        out[te] = table[i, te]
        picks.append(i)
    return (out, picks)

def eval_nms(zs_all, scores, ks_col, tree_ids, refs, gvec, comb_mean, dist_list_m, thr_list=None, label=''):
    if thr_list is None:
        thr_list = np.round(np.arange(0.15, 0.76, 0.05), 2)
    glist = [(float(t), float(d)) for t in thr_list for d in dist_list_m]
    tree_idx = {k: np.flatnonzero(ks_col == k) for k in tree_ids}
    tab = np.zeros((len(glist), len(tree_ids)))
    tab3 = np.zeros((len(glist), len(tree_ids)))
    for gi, (t, d) in enumerate(glist):
        for ki, k in enumerate(tree_ids):
            ti = tree_idx[k]
            zs_k = zs_all[ti]
            ps_k = scores[ti]
            m = ps_k >= t
            if not m.any():
                pz = np.array([float(zs_k[int(np.argmax(ps_k))])])
            else:
                zm, pm = (zs_k[m], ps_k[m])
                ord_ = np.argsort(-pm)
                keep = []
                for idx in ord_:
                    z_i = float(zm[idx])
                    if all((abs(z_i - kz) >= d - 1e-06 for kz in keep)):
                        keep.append(z_i)
                pz = np.sort(keep)
            tab[gi, ki] = S.tree_prf(pz, refs[k])[2]
            tab3[gi, ki] = S.tree_prf(pz, refs[k], tol=0.03)[2]
    n5, pk = nested_pick_any(tab, gvec)
    f3 = float(np.mean([tab3[pk[u], ki] for ki, k in enumerate(tree_ids) for u, ug in enumerate(sorted(set((int(x) for x in gvec)))) if gvec[ki] == ug]))
    picked = [glist[i] for i in pk]
    sk = S.skill(n5.mean(), comb_mean)
    return (sk, float(n5.mean()), f3, picked, n5, tab, glist)

def main_pr10():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--bs', type=int, default=128)
    args = ap.parse_args()
    t_all = time.time()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'PatchRefiner starting on {dev} (seeds={args.seeds}, bs={args.bs})', flush=True)
    tr_d = np.load(ROOT / 'preds/tls_patches_train.npz', allow_pickle=False)
    te_d = np.load(ROOT / 'preds/tls_patches_test.npz', allow_pickle=False)
    patches_tr = tr_d['patches']
    hpatch_tr = tr_d['hpatch']
    scalars_tr = tr_d['scalars']
    z_tr = tr_d['z']
    is_se_tr = tr_d['is_se']
    fold_tr = tr_d['fold']
    site_tr = tr_d['site']
    plot_tr = tr_d['plot']
    k_tr = tr_d['k']
    d_gt_tr = tr_d['d_gt']
    y_cls_tr = tr_d['y_cls']
    has_loc_tr = tr_d['has_loc']
    patches_te = te_d['patches']
    hpatch_te = te_d['hpatch']
    scalars_te = te_d['scalars']
    z_te = te_d['z']
    is_se_te = te_d['is_se']
    k_te = te_d['k']
    labels = str(DATA / 'train/branch_references.csv')
    G = E.grids()
    g2, fold_map = (G['g2'], G['fold'])
    refs, _, _, _, top = V.setup(labels, 'v5')
    fi_ks = sorted((k for k in g2 if src_of(k) == 'FI'))
    se_ks = sorted((k for k in g2 if src_of(k) == 'SE'))
    fk_fi = np.array([fold_map[k] for k in fi_ks])
    pl_fi = np.array([int(k) // 100 for k in fi_ks])
    fk_se = np.array([fold_map[k] for k in se_ks])
    si_se = np.array([SITES.index(k.split('_')[0]) for k in se_ks])
    _, ct_fi = V.comb_table(fi_ks, refs, top)
    cb_fi5 = float(nested_pick_any(ct_fi, fk_fi)[0].mean())
    cb_filo = float(nested_pick_any(ct_fi, pl_fi)[0].mean())
    _, ct_se = V.comb_table(se_ks, refs, top)
    cb_se5 = float(nested_pick_any(ct_se, fk_se)[0].mean())
    cb_selo = float(nested_pick_any(ct_se, si_se)[0].mean())
    v5_oof = dict(np.load(ROOT / 'preds/oof_v5.npz'))
    print(f'Comb baselines (inclusive 5cm) | FI 5f={cb_fi5:.4f} LOPO={cb_filo:.4f} | SE 5f={cb_se5:.4f} LOSO={cb_selo:.4f}', flush=True)
    for nm, ks, gv5, cb5, gvl, cbl in [('FI v5 baseline', fi_ks, fk_fi, cb_fi5, pl_fi, cb_filo), ('SE v5 baseline', se_ks, fk_se, cb_se5, si_se, cb_selo)]:
        sets = list(itertools.product(V.THR, V.DIST))
        tab = np.array([[S.tree_prf(Fv2.predict(v5_oof[k], g2[k]['zb'], top[k], *g, 0), refs[k])[2] for k in ks] for g in sets])
        n5, _ = nested_pick_any(tab, gv5)
        nl, _ = nested_pick_any(tab, gvl)
        print(f'  {nm:26s} | 5f {S.skill(n5.mean(), cb5):+.4f} ({n5.mean():.4f}) | Unseen {S.skill(nl.mean(), cbl):+.4f} ({nl.mean():.4f})', flush=True)
    print('\n=== STAGE A: Training PatchLocNet (5-fold, FI-LOPO, SE-LOSO, Full-Test) ===', flush=True)
    t_loc = time.time()
    H_tr_dev = torch.from_numpy(hpatch_tr).to(dev)
    H_te_dev = torch.from_numpy(hpatch_te).to(dev)
    d_gt_dev = torch.from_numpy(d_gt_tr).to(dev)
    is_se_dev = torch.from_numpy(is_se_tr).to(dev)
    y_dev = torch.from_numpy(y_cls_tr).to(dev)
    dz_oof5 = np.zeros(len(z_tr), dtype=np.float32)
    dz_lopo_fi = np.zeros(len(z_tr), dtype=np.float32)
    dz_loso_se = np.zeros(len(z_tr), dtype=np.float32)

    def _run_loc_split(tr_tree_mask, te_tree_mask):
        p_mu, p_sd, s_mu, s_sd = _norm_fit_apply(patches_tr, scalars_tr, tr_tree_mask)
        P_norm_tr = ((patches_tr.astype(np.float32) - p_mu) / p_sd).astype(np.float16)
        P_dev = torch.from_numpy(P_norm_tr).to(dev)
        rb_idx = 17
        sc2_tr = np.column_stack([(scalars_tr[:, rb_idx:rb_idx + 1] - s_mu[:, rb_idx:rb_idx + 1]) / s_sd[:, rb_idx:rb_idx + 1], scalars_tr[:, 20:21]]).astype(np.float32)
        sc2_dev = torch.from_numpy(sc2_tr).to(dev)
        fit_mask = tr_tree_mask & (has_loc_tr == 1)
        te_idx = np.flatnonzero(te_tree_mask)
        pred_te, _ = train_eval_loc(P_dev, H_tr_dev, sc2_dev, d_gt_dev, is_se_dev, fit_mask, te_idx, torch.zeros(0, device=dev, dtype=torch.long), epochs=40, bs=args.bs, seeds=args.seeds)
        del P_dev
        torch.cuda.empty_cache()
        return pred_te
    for f in range(5):
        dz_oof5[fold_tr == f] = _run_loc_split(fold_tr != f, fold_tr == f)
    for p in FI_PLOTS:
        te_m = (is_se_tr == 0) & (plot_tr == p)
        dz_lopo_fi[te_m] = _run_loc_split(~te_m, te_m)
    for s_i in range(len(SITES)):
        te_m = (is_se_tr == 1) & (site_tr == s_i)
        dz_loso_se[te_m] = _run_loc_split(~te_m, te_m)
    p_mu_f, p_sd_f, s_mu_f, s_sd_f = _norm_fit_apply(patches_tr, scalars_tr, np.ones(len(z_tr), bool))
    P_tr_f = torch.from_numpy(((patches_tr.astype(np.float32) - p_mu_f) / p_sd_f).astype(np.float16)).to(dev)
    P_te_f = torch.from_numpy(((patches_te.astype(np.float32) - p_mu_f) / p_sd_f).astype(np.float16)).to(dev)
    sc2_tr_f = torch.from_numpy(np.column_stack([(scalars_tr[:, 17:18] - s_mu_f[:, 17:18]) / s_sd_f[:, 17:18], scalars_tr[:, 20:21]]).astype(np.float32)).to(dev)
    sc2_te_f = torch.from_numpy(np.column_stack([(scalars_te[:, 17:18] - s_mu_f[:, 17:18]) / s_sd_f[:, 17:18], scalars_te[:, 20:21]]).astype(np.float32)).to(dev)
    fit_m_f = has_loc_tr == 1
    P_both = torch.cat([P_tr_f, P_te_f], dim=0)
    H_both = torch.cat([H_tr_dev, H_te_dev], dim=0)
    sc2_both = torch.cat([sc2_tr_f, sc2_te_f], dim=0)
    te_offset_idx = np.arange(len(z_tr), len(z_tr) + len(z_te))
    d_gt_both = torch.cat([d_gt_dev, torch.zeros(len(z_te), device=dev)], dim=0)
    is_se_both = torch.cat([is_se_dev, torch.zeros(len(z_te), device=dev, dtype=torch.long)], dim=0)
    dz_test, _ = train_eval_loc(P_both, H_both, sc2_both, d_gt_both, is_se_both, np.concatenate([fit_m_f, np.zeros(len(z_te), bool)]), te_offset_idx, torch.zeros(0, device=dev, dtype=torch.long), epochs=40, bs=args.bs, seeds=args.seeds)
    del P_tr_f, P_te_f, P_both, H_both, sc2_both, d_gt_both, is_se_both
    torch.cuda.empty_cache()
    print(f'PatchLocNet finished all splits in {time.time() - t_loc:.1f}s (max GPU mem {torch.cuda.max_memory_allocated() / 1000000.0:.0f} MB)', flush=True)
    fi_m = is_se_tr == 0
    se_m = is_se_tr == 1
    fi_loc_m = fi_m & (has_loc_tr == 1)
    se_loc_m = se_m & (has_loc_tr == 1)
    best_beta = {'FI': 0.0, 'SE': 0.0}
    for src_nm, m_src, m_loc, dz5, dz_un, ks, gv5, cb5, gvl, cbl, dlist in [('FI', fi_m, fi_loc_m, dz_oof5, dz_lopo_fi, fi_ks, fk_fi, cb_fi5, pl_fi, cb_filo, [0.08, 0.1, 0.12]), ('SE', se_m, se_loc_m, dz_oof5, dz_loso_se, se_ks, fk_se, cb_se5, si_se, cb_selo, [0.04, 0.06, 0.08])]:
        print(f'\n--- PatchLocNet Evaluation on {src_nm} (using pure v5 scores) ---', flush=True)
        best_sc = -1000000000.0
        base_bal = None
        for beta in (0.0, 0.5, 0.75, 1.0):
            mae5 = np.mean(np.abs(d_gt_tr[m_loc] - beta * dz5[m_loc])) * 100.0
            mae_u = np.mean(np.abs(d_gt_tr[m_loc] - beta * dz_un[m_loc])) * 100.0
            r5 = eval_nms((z_tr + beta * dz5)[m_src], scalars_tr[m_src, 0], k_tr[m_src], ks, refs, gv5, cb5, dlist)
            ru = eval_nms((z_tr + beta * dz_un)[m_src], scalars_tr[m_src, 0], k_tr[m_src], ks, refs, gvl, cbl, dlist)
            print(f'  beta={beta:.2f} | MAE(<=12) 5f={mae5:.2f}cm Un={mae_u:.2f}cm | 5f Sk {r5[0]:+.4f} F1@5={r5[1]:.4f} F1@3={r5[2]:.4f} | Un Sk {ru[0]:+.4f} F1@5={ru[1]:.4f} F1@3={ru[2]:.4f}', flush=True)
            bal = 0.5 * (r5[0] + ru[0])
            if beta == 0.0:
                base_bal = bal
            elif bal > best_sc and bal > base_bal + 0.0001:
                best_sc = bal
                best_beta[src_nm] = beta
        print(f'  -> Best {src_nm} PatchLocNet beta = {best_beta[src_nm]:.2f}', flush=True)
    if best_beta['FI'] > 0:
        b_f = best_beta['FI']
        print('  FI outlier tree check (F1@5cm at v5 thr=0.30, dist=12cm):')
        for tid in ('301', '403', '204', '215', '430', '211', '219'):
            tm = k_tr == tid
            if not tm.any():
                continue
            sc = scalars_tr[tm, 0] >= 0.3
            p0 = np.sort(z_tr[tm][sc])
            p1 = np.sort((z_tr + b_f * dz_oof5)[tm][sc])
            print(f'    {tid}: base={S.tree_prf(p0, refs[tid])[2]:.3f} -> loc={S.tree_prf(p1, refs[tid])[2]:.3f}')

    def _apply_beta(dz_fi, dz_se):
        sh = np.where(is_se_tr == 1, best_beta['SE'] * dz_se, best_beta['FI'] * dz_fi)
        return z_tr + sh
    z_ref5 = _apply_beta(dz_oof5, dz_oof5)
    z_ref_un = _apply_beta(dz_lopo_fi, dz_loso_se)
    z_ref_te = z_te + np.where(is_se_te == 1, best_beta['SE'] * dz_test, best_beta['FI'] * dz_test)
    cshift_5 = np.clip(np.round((z_ref5 - z_tr) / DZ_STEP_pr10).astype(np.int64), -8, 8)
    cshift_un = np.clip(np.round((z_ref_un - z_tr) / DZ_STEP_pr10).astype(np.int64), -8, 8)
    cshift_te = np.clip(np.round((z_ref_te - z_te) / DZ_STEP_pr10).astype(np.int64), -8, 8)
    print('\n=== STAGE B: Training PatchClsNet + Clean TLS-LR (5-fold, FI-LOPO, SE-LOSO, Full-Test) ===', flush=True)
    t_cls = time.time()
    n_sc_all = scalars_tr.shape[1]

    def _run_cls_split(tr_mask, te_mask, cshift_arr):
        p_mu, p_sd, s_mu, s_sd = _norm_fit_apply(patches_tr, scalars_tr, tr_mask)
        P_dev = torch.from_numpy(((patches_tr.astype(np.float32) - p_mu) / p_sd).astype(np.float16)).to(dev)
        sc_norm = ((scalars_tr - s_mu) / s_sd).astype(np.float32)
        sc_all_dev = torch.from_numpy(sc_norm).to(dev)
        sc2_dev = torch.from_numpy(np.column_stack([sc_norm[:, 17:18], scalars_tr[:, 20:21]]).astype(np.float32)).to(dev)
        cs_dev = torch.from_numpy(cshift_arr).to(dev)
        p_cls = train_eval_cls(P_dev, H_tr_dev, sc2_dev, sc_all_dev, y_dev, is_se_dev, cs_dev, np.flatnonzero(tr_mask), np.flatnonzero(te_mask), epochs=30, bs=args.bs, seeds=args.seeds)
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=1000))
        sw = np.where(is_se_tr[tr_mask] == 1, 3.0, 1.0)
        lr.fit(scalars_tr[tr_mask][:, TLS_LR_COLS], y_cls_tr[tr_mask], logisticregression__sample_weight=sw)
        p_lr = lr.predict_proba(scalars_tr[te_mask][:, TLS_LR_COLS])[:, 1].astype(np.float32)
        del P_dev, sc_all_dev, sc2_dev, cs_dev
        torch.cuda.empty_cache()
        return (p_cls, p_lr)
    cls_5, lr_5 = (np.zeros(len(z_tr), np.float32), np.zeros(len(z_tr), np.float32))
    cls_lopo, lr_lopo = (np.zeros(len(z_tr), np.float32), np.zeros(len(z_tr), np.float32))
    cls_loso, lr_loso = (np.zeros(len(z_tr), np.float32), np.zeros(len(z_tr), np.float32))
    for f in range(5):
        m = fold_tr == f
        cls_5[m], lr_5[m] = _run_cls_split(~m, m, cshift_5)
    for p in FI_PLOTS:
        m = (is_se_tr == 0) & (plot_tr == p)
        cls_lopo[m], lr_lopo[m] = _run_cls_split(~m, m, cshift_un)
    for s_i in range(len(SITES)):
        m = (is_se_tr == 1) & (site_tr == s_i)
        cls_loso[m], lr_loso[m] = _run_cls_split(~m, m, cshift_un)
    p_mu_f, p_sd_f, s_mu_f, s_sd_f = _norm_fit_apply(patches_tr, scalars_tr, np.ones(len(z_tr), bool))
    P_both = torch.cat([torch.from_numpy(((patches_tr.astype(np.float32) - p_mu_f) / p_sd_f).astype(np.float16)).to(dev), torch.from_numpy(((patches_te.astype(np.float32) - p_mu_f) / p_sd_f).astype(np.float16)).to(dev)], dim=0)
    H_both = torch.cat([H_tr_dev, H_te_dev], dim=0)
    sc_norm_tr = ((scalars_tr - s_mu_f) / s_sd_f).astype(np.float32)
    sc_norm_te = ((scalars_te - s_mu_f) / s_sd_f).astype(np.float32)
    sc_both = torch.cat([torch.from_numpy(sc_norm_tr).to(dev), torch.from_numpy(sc_norm_te).to(dev)], dim=0)
    sc2_both = torch.cat([torch.from_numpy(np.column_stack([sc_norm_tr[:, 17:18], scalars_tr[:, 20:21]]).astype(np.float32)).to(dev), torch.from_numpy(np.column_stack([sc_norm_te[:, 17:18], scalars_te[:, 20:21]]).astype(np.float32)).to(dev)], dim=0)
    y_both = torch.cat([y_dev, torch.zeros(len(z_te), device=dev, dtype=torch.long)], dim=0)
    se_both = torch.cat([is_se_dev, torch.zeros(len(z_te), device=dev, dtype=torch.long)], dim=0)
    cs_both = torch.cat([torch.from_numpy(cshift_5).to(dev), torch.from_numpy(cshift_te).to(dev)], dim=0)
    cls_te = train_eval_cls(P_both, H_both, sc2_both, sc_both, y_both, se_both, cs_both, np.arange(len(z_tr)), np.arange(len(z_tr), len(z_tr) + len(z_te)), epochs=30, bs=args.bs, seeds=args.seeds)
    lr_full = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=1000))
    lr_full.fit(scalars_tr[:, TLS_LR_COLS], y_cls_tr, logisticregression__sample_weight=np.where(is_se_tr == 1, 3.0, 1.0))
    lr_te = lr_full.predict_proba(scalars_te[:, TLS_LR_COLS])[:, 1].astype(np.float32)
    del P_both, H_both, sc_both, sc2_both, y_both, se_both, cs_both
    torch.cuda.empty_cache()
    print(f'PatchClsNet + TLS-LR finished in {time.time() - t_cls:.1f}s', flush=True)
    v5_te = dict(np.load(ROOT / 'preds/test_heat_v5.npz'))
    test_ids_fi = sorted((p.stem for p in (ROOT / 'cache2/test').glob('*.npz') if src_of(p.stem) == 'FI'))
    test_ids_se = sorted((p.stem for p in (ROOT / 'cache2/test').glob('*.npz') if src_of(p.stem) == 'SE'))
    test_g2 = {k: dict(np.load(ROOT / 'cache2/test' / f'{k}.npz')) for k in test_ids_fi + test_ids_se}

    def select_and_encode(src_nm, m_src, ks, gv5, cb5, gvl, cbl, dz_un, cls_un, lr_un, dlist, te_ids, base_sk5, base_sk_un):
        print(f'\n=== Strict Comparison & Adoption for {src_nm} (base W.peaks: 5f {base_sk5:+.4f}, Un {base_sk_un:+.4f}) ===', flush=True)
        z0 = z_tr[m_src]
        zr5 = z_ref5[m_src]
        zru = z_ref_un[m_src]
        zrte = z_ref_te[is_se_te == (1 if src_nm == 'SE' else 0)]
        z0te = z_te[is_se_te == (1 if src_nm == 'SE' else 0)]
        hv5_tr = scalars_tr[m_src, 0]
        lr5_s, lru_s = (lr_5[m_src], lr_un[m_src])
        cl5_s, clu_s = (cls_5[m_src], cls_un[m_src])
        m_te_src = is_se_te == (1 if src_nm == 'SE' else 0)
        hv5_te_s = scalars_te[m_te_src, 0]
        lr_te_s, cl_te_s = (lr_te[m_te_src], cls_te[m_te_src])
        cands = [('v5_cand (z0)', z0, z0, z0te, hv5_tr, hv5_tr, hv5_te_s), ('v5_cand + Loc', zr5, zru, zrte, hv5_tr, hv5_tr, hv5_te_s), ('TLS-LR (z0)', z0, z0, z0te, lr5_s, lru_s, lr_te_s), ('TLS-LR + Loc', zr5, zru, zrte, lr5_s, lru_s, lr_te_s), ('PatchCls (z_ref)', zr5, zru, zrte, cl5_s, clu_s, cl_te_s), ('0.5*LR+0.5*Cls (z0)', z0, z0, z0te, 0.5 * lr5_s + 0.5 * cl5_s, 0.5 * lru_s + 0.5 * clu_s, 0.5 * lr_te_s + 0.5 * cl_te_s), ('0.5*LR+0.5*Cls+Loc', zr5, zru, zrte, 0.5 * lr5_s + 0.5 * cl5_s, 0.5 * lru_s + 0.5 * clu_s, 0.5 * lr_te_s + 0.5 * cl_te_s), ('0.5*v5+0.5*Cls+Loc', zr5, zru, zrte, 0.5 * hv5_tr + 0.5 * cl5_s, 0.5 * hv5_tr + 0.5 * clu_s, 0.5 * hv5_te_s + 0.5 * cl_te_s)]
        best = None
        for cname, za5, zau, zate, s5, su, ste in cands:
            r5 = eval_nms(za5, s5, k_tr[m_src], ks, refs, gv5, cb5, dlist)
            ru = eval_nms(zau, su, k_tr[m_src], ks, refs, gvl, cbl, dlist)
            extra = ''
            if src_nm == 'SE':
                sh_m = np.array([g2[k]['H'] < 13.0 for k in ks])
                ed_m = np.array([k.startswith('edge_') for k in ks])
                extra = f' | Sh {r5[4][sh_m].mean():.4f} Ed {r5[4][ed_m].mean():.4f}'
            print(f'  {cname:22s} | 5f {r5[0]:+.4f} ({r5[1]:.4f}) pk={r5[3][0]} | Un {ru[0]:+.4f} ({ru[1]:.4f}){extra}', flush=True)
            if r5[0] > base_sk5 + 0.0001 and ru[0] > base_sk_un + 0.0001:
                bal = 0.5 * (r5[0] + ru[0])
                if best is None or bal > best[0]:
                    best = (bal, cname, za5, zau, zate, s5, su, ste, r5)
        if best is None:
            print(f'  -> KEEPING v5 UNTOUCHED for {src_nm} (no candidate beat base on BOTH 5f and Unseen CV!)', flush=True)
            return ({k: v5_oof[k].astype(np.float32) for k in ks}, {k: v5_te[k].astype(np.float32) for k in te_ids}, 'v5_untouched')
        _, cname, za5, zau, zate, s5, su, ste, r5 = best
        picked_thrs = [p[0] for p in r5[3]]
        med_thr = float(np.median(picked_thrs))
        scale = 0.7 if med_thr >= 0.5 else 1.0
        print(f'  -> ADOPTED [{cname}] for {src_nm} (med_thr={med_thr:.2f} -> scale={scale:.2f})', flush=True)
        ks_col = k_tr[m_src]
        kte_col = k_te[m_te_src]
        h_oof5 = {k: encode_candidates_to_heatmap(za5[ks_col == k], s5[ks_col == k], g2[k]['zb'], scale=scale) for k in ks}
        h_oofl = {k: encode_candidates_to_heatmap(zau[ks_col == k], su[ks_col == k], g2[k]['zb'], scale=scale) for k in ks}
        h_test = {k: encode_candidates_to_heatmap(zate[kte_col == k], ste[kte_col == k], test_g2[k]['zb'], scale=scale) for k in te_ids}
        sets = list(itertools.product(V.THR, V.DIST))
        t5 = np.array([[S.tree_prf(Fv2.predict(h_oof5[k], g2[k]['zb'], top[k], *g, 0), refs[k])[2] for k in ks] for g in sets])
        tl = np.array([[S.tree_prf(Fv2.predict(h_oofl[k], g2[k]['zb'], top[k], *g, 0), refs[k])[2] for k in ks] for g in sets])
        w5, pk5 = nested_pick_any(t5, gv5)
        wl, pkl = nested_pick_any(tl, gvl)
        sk5, skl = (S.skill(w5.mean(), cb5), S.skill(wl.mean(), cbl))
        print(f'  -> Encoded W.peaks verify: 5f {sk5:+.4f} ({w5.mean():.4f}) picks={[sets[i] for i in pk5]} | Un {skl:+.4f} ({wl.mean():.4f}) picks={[sets[i] for i in pkl]}', flush=True)
        if not (sk5 > base_sk5 + 0.0001 and skl > base_sk_un + 0.0001):
            print(f'  -> FALLBACK to v5 for {src_nm} because W.peaks verification dropped!', flush=True)
            return ({k: v5_oof[k].astype(np.float32) for k in ks}, {k: v5_te[k].astype(np.float32) for k in te_ids}, 'v5_fallback')
        return (h_oof5, h_test, cname)
    sets = list(itertools.product(V.THR, V.DIST))
    tab_fi_v5 = np.array([[S.tree_prf(Fv2.predict(v5_oof[k], g2[k]['zb'], top[k], *g, 0), refs[k])[2] for k in fi_ks] for g in sets])
    fi_b5 = S.skill(nested_pick_any(tab_fi_v5, fk_fi)[0].mean(), cb_fi5)
    fi_bu = S.skill(nested_pick_any(tab_fi_v5, pl_fi)[0].mean(), cb_filo)
    tab_se_v5 = np.array([[S.tree_prf(Fv2.predict(v5_oof[k], g2[k]['zb'], top[k], *g, 0), refs[k])[2] for k in se_ks] for g in sets])
    se_b5 = S.skill(nested_pick_any(tab_se_v5, fk_se)[0].mean(), cb_se5)
    se_bu = S.skill(nested_pick_any(tab_se_v5, si_se)[0].mean(), cb_selo)
    fi_oof, fi_te, fi_pick = select_and_encode('FI', fi_m, fi_ks, fk_fi, cb_fi5, pl_fi, cb_filo, dz_lopo_fi, cls_lopo, lr_lopo, [0.08, 0.1, 0.12], test_ids_fi, fi_b5, fi_bu)
    se_oof, se_te, se_pick = select_and_encode('SE', se_m, se_ks, fk_se, cb_se5, si_se, cb_selo, dz_loso_se, cls_loso, lr_loso, [0.04, 0.06, 0.08], test_ids_se, se_b5, se_bu)
    np.savez_compressed(ROOT / 'preds/oof_fi_v8.npz', **fi_oof)
    np.savez_compressed(ROOT / 'preds/test_heat_fi_v8.npz', **fi_te)
    np.savez_compressed(ROOT / 'preds/oof_se_v8.npz', **se_oof)
    np.savez_compressed(ROOT / 'preds/test_heat_se_v8.npz', **se_te)
    print(f'\nSaved FI ({fi_pick}) and SE ({se_pick}) v8 heatmaps in {time.time() - t_all:.1f}s total!', flush=True)


# ==========================================================================
# Stage module: patch_refiner_v15.py (pr15)
# ==========================================================================

'Phase 2.2 (Refined 2B): v14-Anchored CoordSoftArgmaxLocNet + PointPatchClsNet + Residual Re-scoring.\n\nUpgrades from Phase 2A diagnosis:\n  1. Anchors directly on clean `fi_v14`/`se_v14` candidate peaks (`(beta=0, alpha=0)` reproduces v14).\n  2. `CoordSoftArgmaxLocNet`: preserves FULL 5 mm (`L=65`) vertical resolution with CoordConv 2D/1D +\n     scatter-max-pooled 3D bin features + 65-bin Soft-Argmax (DSNT) + sub-bin residual (`[-0.10, +0.10]`).\n     Evaluates damped localization `z_ref = z + beta * dz_hat` with exact `h_v14` scores FIRST.\n  3. `PointPatchClsNet` + clean `v14_c19b+mv4` LR + LGB residual re-scorable via\n     `score = (1 - a) * h_v14 + a * s_res` across `FI dists=(0.06, 0.08, 0.10, 0.12)` and `SE dists=(0.04, 0.06, 0.08)`.\n  4. Strict Dual-CV Gate per species (`> v14 + 5e-4` on BOTH 5f & Unseen-Group, P/R & test-count guards).\n\nUsage:\n  e:\\coda\\.venv\\Scripts\\python.exe src/patch_refiner_v15.py\n'

os.environ['PYTHONWARNINGS'] = 'ignore'

torch.backends.cudnn.benchmark = False

LABELS = str(DATA / 'train' / 'branch_references.csv')

DZ_STEP_pr15 = 0.005

N_DZ = 65

V14_TAGS = ['v5', 'd2rm', 'gru1', 'n1', 'nrm2', 'unet2', 'se_ug1', 'tls_2cm_ug1', 'unet_rm1', 'unet_gru_rm1', 'mv2d_tls2_geo']

def _shift_bins_np(arr: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    """Shift vertical axis (axis=2, length L=65) left by `shifts` bins."""
    N = arr.shape[0]
    L = arr.shape[2]
    out = np.zeros_like(arr)
    for i in range(N):
        sh = int(shifts[i])
        if sh == 0:
            out[i] = arr[i]
        elif 0 < sh < L:
            out[i, :, :L - sh] = arr[i, :, sh:]
        elif sh < 0 and -sh < L:
            s = -sh
            out[i, :, s:] = arr[i, :, :L - s]
    return out

class ResBlock2d(nn.Module):

    def __init__(self, ch: int):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(ch)

    def forward(self, x):
        h = F.silu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return F.silu(x + h)

class ResBlock1d(nn.Module):

    def __init__(self, ch: int, k: int=5):
        super().__init__()
        pad = k // 2
        self.c1 = nn.Conv1d(ch, ch, k, padding=pad, bias=False)
        self.b1 = nn.BatchNorm1d(ch)
        self.c2 = nn.Conv1d(ch, ch, k, padding=pad, bias=False)
        self.b2 = nn.BatchNorm1d(ch)

    def forward(self, x):
        h = F.silu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return F.silu(x + h)

class CoordSoftArgmaxLocNet(nn.Module):
    """Full-5mm resolution multi-modal keypoint localizer via CoordConv + Soft-Argmax (DSNT)."""

    def __init__(self, c2d=9, c1d=12, c3d=8, n_geo=3):
        super().__init__()
        dz_lin = torch.linspace(-1.0, 1.0, N_DZ)
        rh_lin = torch.linspace(-1.0, 1.0, 18)
        c2 = torch.stack([dz_lin[:, None].expand(N_DZ, 18), rh_lin[None, :].expand(N_DZ, 18)], dim=0).unsqueeze(0)
        self.register_buffer('coord2d', c2)
        self.register_buffer('coord1d', dz_lin.view(1, 1, N_DZ))
        self.register_buffer('dz_offs', torch.arange(-(N_DZ // 2), N_DZ // 2 + 1, dtype=torch.float32) * DZ_STEP_pr15)
        self.net2d = nn.Sequential(nn.Conv2d(c2d + 2, 24, 3, padding=1, bias=False), nn.BatchNorm2d(24), nn.SiLU(), ResBlock2d(24), nn.Conv2d(24, 36, 3, stride=(1, 2), padding=1, bias=False), nn.BatchNorm2d(36), nn.SiLU(), nn.Conv2d(36, 48, 3, stride=(1, 2), padding=1, bias=False), nn.BatchNorm2d(48), nn.SiLU(), nn.AdaptiveAvgPool2d((N_DZ, 1)))
        self.net1d = nn.Sequential(nn.Conv1d(c1d + 1, 24, 5, padding=2, bias=False), nn.BatchNorm1d(24), nn.SiLU(), nn.Conv1d(24, 32, 5, padding=2, bias=False), nn.BatchNorm1d(32), nn.SiLU(), nn.Conv1d(32, 32, 3, padding=1, bias=False), nn.BatchNorm1d(32), nn.SiLU())
        self.p3_mlp = nn.Sequential(nn.Linear(c3d, 48), nn.LayerNorm(48), nn.SiLU(), nn.Linear(48, 48), nn.LayerNorm(48), nn.SiLU())
        self.p3_bin = nn.Linear(48, 24)
        self.p3_glob = nn.Linear(48, 24)
        self.fuse = nn.Sequential(nn.Conv1d(48 + 48 + 32 + n_geo, 64, 5, padding=2, bias=False), nn.BatchNorm1d(64), nn.SiLU(), ResBlock1d(64, 5), ResBlock1d(64, 5))
        self.attn_head = nn.Conv1d(64, 1, 1)
        self.res_head = nn.Linear(64, 1)

    def forward(self, x2d, x3d, x1d, geo):
        B = x2d.shape[0]
        f2 = self.net2d(torch.cat([x2d, self.coord2d.expand(B, -1, -1, -1)], dim=1)).squeeze(-1)
        f1 = self.net1d(torch.cat([x1d, self.coord1d.expand(B, -1, -1)], dim=1))
        mask = x3d[..., 7] > 0.5
        h3 = self.p3_mlp(x3d)
        m3 = mask.unsqueeze(-1).float()
        h_glob = (h3 * m3 + (1.0 - m3) * -10000.0).amax(dim=1)
        h_glob = torch.where(mask.sum(1, keepdim=True) > 0, h_glob, torch.zeros_like(h_glob))
        f3_glob = self.p3_glob(h_glob).unsqueeze(-1).expand(-1, -1, N_DZ)
        h_bin_src = self.p3_bin(h3).transpose(1, 2)
        bz = torch.clamp(torch.floor((x3d[..., 2] + 0.1625) / DZ_STEP_pr15).long(), 0, N_DZ - 1)
        idx_b = bz.unsqueeze(1).expand(-1, 24, -1)
        src_masked = torch.where(mask.unsqueeze(1), h_bin_src, torch.full_like(h_bin_src, -10000.0))
        f3_bin = torch.full((B, 24, N_DZ), -10000.0, device=x3d.device, dtype=h_bin_src.dtype)
        f3_bin.scatter_reduce_(2, idx_b, src_masked, reduce='amax', include_self=True)
        f3_bin = torch.where(f3_bin > -1000.0, f3_bin, torch.zeros_like(f3_bin))
        f3 = torch.cat([f3_bin, f3_glob], dim=1)
        fg = geo.unsqueeze(-1).expand(-1, -1, N_DZ)
        ff = self.fuse(torch.cat([f2, f3, f1, fg], dim=1))
        w = torch.softmax(self.attn_head(ff).squeeze(1), dim=-1)
        dz_c = (w * self.dz_offs[None, :]).sum(dim=-1)
        att_f = (ff * w.unsqueeze(1)).sum(dim=-1)
        dz_r = 0.005 * torch.tanh(self.res_head(att_f).squeeze(-1))
        return torch.clamp(dz_c + dz_r, -0.1, 0.1)

class PointPatchClsNet(nn.Module):
    """Multi-modal whorl vs false-positive classifier at refined position `z_ref`."""

    def __init__(self, c2d=9, c1d=12, c3d=8, n_scalars=34):
        super().__init__()
        self.net2d = nn.Sequential(nn.Conv2d(c2d, 24, 3, padding=1, bias=False), nn.BatchNorm2d(24), nn.SiLU(), ResBlock2d(24), nn.Conv2d(24, 48, 3, stride=(2, 2), padding=1, bias=False), nn.BatchNorm2d(48), nn.SiLU(), ResBlock2d(48), nn.Conv2d(48, 64, 3, stride=(2, 2), padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(), nn.AdaptiveAvgPool2d((3, 2)))
        self.p3_mlp = nn.Sequential(nn.Linear(c3d, 48), nn.LayerNorm(48), nn.SiLU(), nn.Linear(48, 80), nn.LayerNorm(80), nn.SiLU())
        self.net1d = nn.Sequential(nn.Conv1d(c1d, 24, 5, padding=2, bias=False), nn.BatchNorm1d(24), nn.SiLU(), nn.Conv1d(24, 32, 5, stride=2, padding=2, bias=False), nn.BatchNorm1d(32), nn.SiLU(), nn.AdaptiveAvgPool1d(4))
        self.sc_mlp = nn.Sequential(nn.Linear(n_scalars, 64), nn.LayerNorm(64), nn.SiLU())
        in_d = 64 * 6 + 80 * 2 + 32 * 4 + 64
        self.head = nn.Sequential(nn.Linear(in_d, 160), nn.LayerNorm(160), nn.SiLU(), nn.Dropout(0.2), nn.Linear(160, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, x2d, x3d, x1d, sc):
        f2 = self.net2d(x2d).flatten(1)
        mask = (x3d[..., 7:8] > 0.5).float()
        h3 = self.p3_mlp(x3d)
        denom = mask.sum(dim=1).clamp_min(1.0)
        h_mean = (h3 * mask).sum(dim=1) / denom
        h_max = torch.where(mask.sum(1) > 0, (h3 * mask + (1.0 - mask) * -10000.0).amax(dim=1), torch.zeros_like(h_mean))
        f3 = torch.cat([h_max, h_mean], dim=1)
        f1 = self.net1d(x1d).flatten(1)
        fs = self.sc_mlp(sc)
        return self.head(torch.cat([f2, f3, f1, fs], dim=1)).squeeze(-1)

def _norm_stats_and_apply(X_tr, X_va, X_te=None, axes=(0, 2, 3)):
    mu = X_tr.astype(np.float32).mean(axis=axes, keepdims=True)
    sd = np.maximum(X_tr.astype(np.float32).std(axis=axes, keepdims=True), 0.001)
    o_tr = ((X_tr.astype(np.float32) - mu) / sd).astype(np.float32)
    o_va = ((X_va.astype(np.float32) - mu) / sd).astype(np.float32)
    o_te = ((X_te.astype(np.float32) - mu) / sd).astype(np.float32) if X_te is not None else None
    return (o_tr, o_va, o_te)

@torch.no_grad()
def _aug_batch(x2, x3, x1, tgt=None, z_shift_aug=False):
    B = x3.shape[0]
    dev = x3.device
    phi = torch.rand(B, 1, device=dev) * (2.0 * np.pi)
    c, s = (torch.cos(phi), torch.sin(phi))
    dx = x3[..., 0].clone()
    dy = x3[..., 1].clone()
    x3 = x3.clone()
    x3[..., 0] = c * dx - s * dy
    x3[..., 1] = s * dx + c * dy
    if z_shift_aug and tgt is not None:
        sh = torch.randint(-2, 3, (B,), device=dev)
        ok = torch.abs(tgt - sh.float() * DZ_STEP_pr15) <= 0.098
        sh = torch.where(ok, sh, torch.zeros_like(sh))
        x2n = torch.zeros_like(x2)
        x1n = torch.zeros_like(x1)
        L = x1.shape[-1]
        for k_s in (-2, -1, 0, 1, 2):
            m = sh == k_s
            if not m.any():
                continue
            if k_s == 0:
                x2n[m] = x2[m]
                x1n[m] = x1[m]
            elif k_s > 0:
                x2n[m, :, :L - k_s] = x2[m, :, k_s:]
                x1n[m, :, :L - k_s] = x1[m, :, k_s:]
            else:
                ab = -k_s
                x2n[m, :, ab:] = x2[m, :, :L - ab]
                x1n[m, :, ab:] = x1[m, :, :L - ab]
        x2 = x2n
        x1 = x1n
        mask = x3[..., 7] > 0.5
        x3[..., 2] = torch.where(mask, x3[..., 2] - sh[:, None].float() * DZ_STEP_pr15, x3[..., 2])
        tgt = tgt - sh.float() * DZ_STEP_pr15
    x2 = x2 + 0.02 * torch.randn_like(x2)
    x1 = x1 + 0.02 * torch.randn_like(x1)
    return (x2, x3, x1, tgt) if tgt is not None else (x2, x3, x1)

def _train_loc_fold(d_tr, d_te, fold_arr, n_folds, dev, seeds=(0, 1, 2), epochs=30, bs=128):
    N = len(d_tr['z'])
    oof_dz = np.zeros(N, dtype=np.float32)
    te_dz = np.zeros(len(d_te['z']), dtype=np.float32) if d_te is not None else None
    p2_all, p3_all, p1_all, S_all = (d_tr['p2d'], d_tr['p3d'], d_tr['p1d'], d_tr['S'])
    G_all = np.column_stack([S_all[:, 18], S_all[:, 29], S_all[:, 16]]).astype(np.float32)
    if d_te is not None:
        G_te = np.column_stack([d_te['S'][:, 18], d_te['S'][:, 29], d_te['S'][:, 16]]).astype(np.float32)
    loc_mask = (np.abs(d_tr['d_gt']) <= 0.1 + 1e-06) & (d_tr['h_v14'] >= 0.15)
    d_gt = d_tr['d_gt'].astype(np.float32)
    is_se_arr = d_tr['is_se'].astype(bool)
    for f in range(n_folds):
        va_m = fold_arr == f
        tr_m = ~va_m & loc_mask
        va_idx = np.flatnonzero(va_m)
        tr_idx = np.flatnonzero(tr_m)
        x2_tr, x2_va, x2_te = _norm_stats_and_apply(p2_all[tr_idx], p2_all[va_idx], d_te['p2d'] if d_te is not None else None, axes=(0, 2, 3))
        x1_tr, x1_va, x1_te = _norm_stats_and_apply(p1_all[tr_idx], p1_all[va_idx], d_te['p1d'] if d_te is not None else None, axes=(0, 2))
        g_mu = G_all[tr_idx].mean(axis=0, keepdims=True)
        g_sd = np.maximum(G_all[tr_idx].std(axis=0, keepdims=True), 0.001)
        g_tr = (G_all[tr_idx] - g_mu) / g_sd
        g_va = (G_all[va_idx] - g_mu) / g_sd
        g_te_n = (G_te - g_mu) / g_sd if d_te is not None else None
        x3_tr = p3_all[tr_idx].astype(np.float32)
        x3_va = p3_all[va_idx].astype(np.float32)
        y_tr = d_gt[tr_idx]
        w_tr = np.where(is_se_arr[tr_idx], 1.8, 1.0).astype(np.float32)
        t_x2 = torch.from_numpy(x2_tr).to(dev)
        t_x3 = torch.from_numpy(x3_tr).to(dev)
        t_x1 = torch.from_numpy(x1_tr).to(dev)
        t_g = torch.from_numpy(g_tr).to(dev)
        t_y = torch.from_numpy(y_tr).to(dev)
        t_w = torch.from_numpy(w_tr).to(dev)
        steps_ep = (len(tr_idx) + bs - 1) // bs
        p_va = np.zeros(len(va_idx), dtype=np.float64)
        p_te = np.zeros(len(d_te['z']), dtype=np.float64) if d_te is not None else None
        for sd in seeds:
            torch.manual_seed(sd + 100 * f)
            np.random.seed(sd + 100 * f)
            net = CoordSoftArgmaxLocNet(c2d=p2_all.shape[1], c1d=p1_all.shape[1]).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.0001)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.002, total_steps=epochs * steps_ep, pct_start=0.12)
            for _ in range(epochs):
                net.train()
                perm = torch.randperm(len(tr_idx), device=dev)
                for st in range(0, len(tr_idx), bs):
                    bi = perm[st:st + bs]
                    xb2, xb3, xb1, yb = _aug_batch(t_x2[bi], t_x3[bi], t_x1[bi], t_y[bi], z_shift_aug=True)
                    opt.zero_grad(set_to_none=True)
                    pred = net(xb2, xb3, xb1, t_g[bi])
                    loss = (F.smooth_l1_loss(pred, yb, beta=0.008, reduction='none') * t_w[bi]).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    sched.step()
            net.eval()
            with torch.no_grad():
                for st in range(0, len(va_idx), 256):
                    p_va[st:st + 256] += net(torch.from_numpy(x2_va[st:st + 256]).to(dev), torch.from_numpy(x3_va[st:st + 256]).to(dev), torch.from_numpy(x1_va[st:st + 256]).to(dev), torch.from_numpy(g_va[st:st + 256]).to(dev)).cpu().numpy() / len(seeds)
                if d_te is not None:
                    x3_te_f = d_te['p3d'].astype(np.float32)
                    for st in range(0, len(d_te['z']), 256):
                        p_te[st:st + 256] += net(torch.from_numpy(x2_te[st:st + 256]).to(dev), torch.from_numpy(x3_te_f[st:st + 256]).to(dev), torch.from_numpy(x1_te[st:st + 256]).to(dev), torch.from_numpy(g_te_n[st:st + 256]).to(dev)).cpu().numpy() / (len(seeds) * n_folds)
        oof_dz[va_idx] = p_va.astype(np.float32)
        if te_dz is not None:
            te_dz += p_te.astype(np.float32)
        del t_x2, t_x3, t_x1, t_g, t_y, t_w
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
    return (oof_dz, te_dz)

def _recenter_inputs(d, dz_hat):
    sh = np.round(dz_hat / DZ_STEP_pr15).astype(np.int32)
    p2r = _shift_bins_np(d['p2d'], sh)
    p1r = _shift_bins_np(d['p1d'], sh)
    p3r = d['p3d'].astype(np.float32).copy()
    m3 = p3r[..., 7] > 0.5
    p3r[..., 2] = np.where(m3, p3r[..., 2] - dz_hat[:, None], p3r[..., 2])
    Sr = np.column_stack([d['S'], dz_hat, np.abs(dz_hat)]).astype(np.float32)
    return (p2r, p3r, p1r, Sr)

def _train_cls_fold(d_tr, dz_tr, y_ref, d_te, dz_te, fold_arr, n_folds, dev, seeds=(0, 1, 2), epochs=26, bs=128):
    N = len(d_tr['z'])
    oof_log = np.zeros(N, dtype=np.float32)
    te_log = np.zeros(len(d_te['z']), dtype=np.float32) if d_te is not None else None
    p2_r, p3_r, p1_r, S_r = _recenter_inputs(d_tr, dz_tr)
    if d_te is not None:
        p2_te, p3_te, p1_te, S_te = _recenter_inputs(d_te, dz_te)
    is_se_arr = d_tr['is_se'].astype(bool)
    for f in range(n_folds):
        va_idx = np.flatnonzero(fold_arr == f)
        tr_idx = np.flatnonzero(fold_arr != f)
        x2_tr, x2_va, x2_te = _norm_stats_and_apply(p2_r[tr_idx], p2_r[va_idx], p2_te if d_te is not None else None, axes=(0, 2, 3))
        x1_tr, x1_va, x1_te = _norm_stats_and_apply(p1_r[tr_idx], p1_r[va_idx], p1_te if d_te is not None else None, axes=(0, 2))
        s_mu = S_r[tr_idx].mean(axis=0, keepdims=True)
        s_sd = np.maximum(S_r[tr_idx].std(axis=0, keepdims=True), 0.001)
        s_tr = (S_r[tr_idx] - s_mu) / s_sd
        s_va = (S_r[va_idx] - s_mu) / s_sd
        s_te_n = (S_te - s_mu) / s_sd if d_te is not None else None
        y_tr = y_ref[tr_idx].astype(np.float32)
        w_tr = np.where(is_se_arr[tr_idx], 1.8, 1.0).astype(np.float32)
        t_x2 = torch.from_numpy(x2_tr).to(dev)
        t_x3 = torch.from_numpy(p3_r[tr_idx]).to(dev)
        t_x1 = torch.from_numpy(x1_tr).to(dev)
        t_s = torch.from_numpy(s_tr).to(dev)
        t_y = torch.from_numpy(y_tr).to(dev)
        t_w = torch.from_numpy(w_tr).to(dev)
        steps_ep = (len(tr_idx) + bs - 1) // bs
        p_va = np.zeros(len(va_idx), dtype=np.float64)
        p_te = np.zeros(len(d_te['z']), dtype=np.float64) if d_te is not None else None
        for sd in seeds:
            torch.manual_seed(sd + 200 * f + 50)
            np.random.seed(sd + 200 * f + 50)
            net = PointPatchClsNet(c2d=p2_r.shape[1], c1d=p1_r.shape[1], n_scalars=S_r.shape[1]).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.0003)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.002, total_steps=epochs * steps_ep, pct_start=0.12)
            for _ in range(epochs):
                net.train()
                perm = torch.randperm(len(tr_idx), device=dev)
                for st in range(0, len(tr_idx), bs):
                    bi = perm[st:st + bs]
                    xb2, xb3, xb1 = _aug_batch(t_x2[bi], t_x3[bi], t_x1[bi], tgt=None, z_shift_aug=False)
                    opt.zero_grad(set_to_none=True)
                    logits = net(xb2, xb3, xb1, t_s[bi])
                    loss = (F.binary_cross_entropy_with_logits(logits, t_y[bi], reduction='none') * t_w[bi]).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    sched.step()
            net.eval()
            with torch.no_grad():
                for st in range(0, len(va_idx), 256):
                    p_va[st:st + 256] += net(torch.from_numpy(x2_va[st:st + 256]).to(dev), torch.from_numpy(p3_r[va_idx][st:st + 256]).to(dev), torch.from_numpy(x1_va[st:st + 256]).to(dev), torch.from_numpy(s_va[st:st + 256]).to(dev)).cpu().numpy() / len(seeds)
                if d_te is not None:
                    for st in range(0, len(d_te['z']), 256):
                        p_te[st:st + 256] += net(torch.from_numpy(x2_te[st:st + 256]).to(dev), torch.from_numpy(p3_te[st:st + 256]).to(dev), torch.from_numpy(x1_te[st:st + 256]).to(dev), torch.from_numpy(s_te_n[st:st + 256]).to(dev)).cpu().numpy() / (len(seeds) * n_folds)
        oof_log[va_idx] = p_va.astype(np.float32)
        if te_log is not None:
            te_log += p_te.astype(np.float32)
        del t_x2, t_x3, t_x1, t_s, t_y, t_w
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
    return (oof_log, te_log)

def _sample_cache6_wstats(zs, ks, base_split):
    """Extract shift-safe 6-sector relief stats from cache6 R maps at exact continuous z."""
    n = len(zs)
    cols = {c: np.zeros(n, dtype=np.float32) for c in ('w3_0', 'opp_0', 'w3_1', 'opp_1', 'r31_1', 'w3_2', 'opp_2')}
    by_k = {}
    for idx, k in enumerate(ks):
        by_k.setdefault(str(k), []).append(idx)
    c6_dir = ROOT / 'cache6' / base_split
    for k, idxs in by_k.items():
        c6 = np.load(c6_dir / f'{k}.npz')
        zb = c6['zb'].astype(np.float64)
        R = c6['R'].astype(np.float32)
        w1_1, w3_1, opp_1 = PP._w6_stats(maximum_filter1d(PP._bgsub(R[:, :, 1]), 5, axis=0))
        _, w3_0, opp_0 = PP._w6_stats(maximum_filter1d(PP._bgsub(R[:, :, 0]), 5, axis=0))
        _, w3_2, opp_2 = PP._w6_stats(maximum_filter1d(PP._bgsub(R[:, :, 2]), 5, axis=0))
        r31_1 = w3_1 / (w1_1 + 0.05)
        kz = zs[idxs]
        cols['w3_0'][idxs] = np.interp(kz, zb, w3_0)
        cols['opp_0'][idxs] = np.interp(kz, zb, opp_0)
        cols['w3_1'][idxs] = np.interp(kz, zb, w3_1)
        cols['opp_1'][idxs] = np.interp(kz, zb, opp_1)
        cols['r31_1'][idxs] = np.interp(kz, zb, r31_1)
        cols['w3_2'][idxs] = np.interp(kz, zb, w3_2)
        cols['opp_2'][idxs] = np.interp(kz, zb, opp_2)
    return cols

def _sample_heat_features(zs, ks, zb_map, heats_dict):
    n = len(zs)
    cols = {}
    for nm, hd in heats_dict.items():
        v_at = np.zeros(n, dtype=np.float32)
        v_max2 = np.zeros(n, dtype=np.float32)
        for i in range(n):
            k = str(ks[i])
            if k not in hd:
                continue
            zb = zb_map[k]
            h = hd[k]
            z_i = float(zs[i])
            v_at[i] = float(np.interp(z_i, zb, h))
            lo = int(np.searchsorted(zb, z_i - 0.02))
            hi = int(np.searchsorted(zb, z_i + 0.02 + 1e-06))
            v_max2[i] = float(h[lo:hi].max()) if hi > lo else v_at[i]
        cols[f'{nm}_at'] = v_at
        cols[f'{nm}_m2'] = v_max2
    return cols

def _load_meta_heats(mode: str, ids, zb_map):
    out = {}
    if mode == '5f':
        pairs = [('mv4', 'oof_mv2d_tls4_ms.npz'), ('mv3', 'oof_mv2d_tls3.npz'), ('c3t', 'oof_cyl3d_tls1.npz'), ('c3s', 'oof_cyl3d_se1.npz'), ('fi14', 'oof_fi_v14.npz'), ('se14', 'oof_se_v14.npz')] + [(t, f'oof_{t}.npz') for t in V14_TAGS]
    elif mode == 'grp':
        pairs = [('mv4', 'oof_mv2d_tls4_ms_grp.npz'), ('mv3', 'oof_mv2d_tls3_grp.npz'), ('c3t', 'oof_cyl3d_tls1_grp.npz'), ('c3s', 'oof_cyl3d_se1_grp.npz'), ('fi14', 'oof_fi_v14_grp.npz'), ('se14', 'oof_se_v14_grp.npz')] + [(t, f'oof_{t}.npz') for t in V14_TAGS]
    else:
        pairs = [('mv4', 'test_heat_mv2d_tls4_ms.npz'), ('mv3', 'test_heat_mv2d_tls3.npz'), ('c3t', 'test_heat_cyl3d_tls1.npz'), ('c3s', 'test_heat_cyl3d_se1.npz'), ('fi14', 'test_heat_fi_v14.npz'), ('se14', 'test_heat_se_v14.npz')] + [(t, f'test_heat_{t}.npz') for t in V14_TAGS]
    for nm, fn in pairs:
        raw = dict(np.load(ROOT / 'preds' / fn))
        al = {}
        for k in ids:
            zb = zb_map[k]
            if k in raw:
                v = np.asarray(raw[k], dtype=np.float32)
                if len(v) != len(zb):
                    sb = np.linspace(float(zb[0]), float(zb[-1]), len(v))
                    v = np.interp(zb, sb, v).astype(np.float32)
                al[k] = v
            else:
                al[k] = np.zeros(len(zb), dtype=np.float32)
        out[nm] = al
    return out

def _continuous_nms_tree(zs, scs, thr, min_dist_m):
    order = np.argsort(-scs)
    kept_z = []
    kept_s = []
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
                p_tab[gi, ti], r_tab[gi, ti], tab[gi, ti] = (pr, rc, f1)
    n_f, pks = nested_pick_any(tab, gvec)
    n_p = np.empty(len(tree_ids), dtype=np.float64)
    n_r = np.empty(len(tree_ids), dtype=np.float64)
    for fi, gval in enumerate(sorted(set(gvec.tolist()))):
        m = gvec == gval
        n_p[m] = p_tab[pks[fi], m]
        n_r[m] = r_tab[pks[fi], m]
    all_bi = int(np.argmax(tab.mean(axis=1)))
    return (S.skill(float(n_f.mean()), comb_mean), float(n_f.mean()), float(n_p.mean()), float(n_r.mean()), [sets[i] for i in pks], sets[all_bi], n_f, n_p, n_r)

def _meta_cv(X_tr, y_tr, f_tr, X_te, sample_w=None, lr_C=0.04):
    lr_oof = np.zeros(len(y_tr), dtype=np.float32)
    lgb_oof = np.zeros(len(y_tr), dtype=np.float32)
    uniq = sorted(set(f_tr.tolist()))
    lr_te = np.zeros(len(X_te), dtype=np.float64) if X_te is not None else None
    lgb_te = np.zeros(len(X_te), dtype=np.float64) if X_te is not None else None
    for f in uniq:
        tr, va = (f_tr != f, f_tr == f)
        sw_tr = sample_w[tr] if sample_w is not None else None
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=lr_C, max_iter=1000))
        clf.fit(X_tr[tr], y_tr[tr], logisticregression__sample_weight=sw_tr)
        lr_oof[va] = clf.predict_proba(X_tr[va])[:, 1]
        gbm = lgb.LGBMClassifier(n_estimators=180, learning_rate=0.03, num_leaves=10, min_child_samples=45, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=25.0, random_state=42 + int(f), n_jobs=6, verbose=-1)
        gbm.fit(X_tr[tr], y_tr[tr], sample_weight=sw_tr)
        lgb_oof[va] = gbm.predict_proba(X_tr[va])[:, 1]
        if X_te is not None:
            lr_te += clf.predict_proba(X_te)[:, 1] / len(uniq)
            lgb_te += gbm.predict_proba(X_te)[:, 1] / len(uniq)
    return (lr_oof, lgb_oof, lr_te.astype(np.float32) if X_te is not None else None, lgb_te.astype(np.float32) if X_te is not None else None)

def _encode_gauss(ks_col, zs_col, sc_col, ids, zb_map, sigma=0.03):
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

def main_pr15():
    t0 = time.time()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'patch_refiner_v15 (2B CoordSoftArgmax) device={dev}', flush=True)
    G = E.grids()
    g2 = G['g2']
    refs, _, _, _, top = V.setup(LABELS, 'v5')
    fi_ks = sorted((k for k in g2 if src_of(k) == 'FI'))
    se_ks = sorted((k for k in g2 if src_of(k) == 'SE'))
    tls_tr = fi_ks + se_ks
    tls_te = sorted((p.stem for p in (ROOT / 'cache6' / 'test').glob('*.npz') if src_of(p.stem) in ('FI', 'SE')))
    zb_tr = {k: g2[k]['zb'] for k in tls_tr}
    zb_te = {k: np.load(ROOT / 'cache6' / 'test' / f'{k}.npz')['zb'].astype(np.float64) for k in tls_te}
    d5 = dict(np.load(ROOT / 'preds' / 'patches_v15_train_5f.npz'))
    dg = dict(np.load(ROOT / 'preds' / 'patches_v15_train_grp.npz'))
    dt = dict(np.load(ROOT / 'preds' / 'patches_v15_test.npz'))
    fk_fi = np.array([G['fold'][k] for k in fi_ks])
    pl_fi = np.array([FI_PLOTS.index(int(k) // 100) for k in fi_ks])
    fk_se = np.array([G['fold'][k] for k in se_ks])
    si_se = np.array([SITES.index(k.split('_')[0]) for k in se_ks])
    _, ct_fi = V.comb_table(fi_ks, refs, top)
    cb_fi5 = float(nested_pick_any(ct_fi, fk_fi)[0].mean())
    cb_filo = float(nested_pick_any(ct_fi, pl_fi)[0].mean())
    _, ct_se = V.comb_table(se_ks, refs, top)
    cb_se5 = float(nested_pick_any(ct_se, fk_se)[0].mean())
    cb_selo = float(nested_pick_any(ct_se, si_se)[0].mean())

    def _base_v14_eval(tag_oof, tag_grp, ks, g5, gg, cb5, cbg):
        h5 = dict(np.load(ROOT / 'preds' / f'oof_{tag_oof}.npz'))
        hg = dict(np.load(ROOT / 'preds' / f'oof_{tag_grp}.npz'))
        sets = list(itertools.product(V.THR, V.DIST))

        def _prf_nested(hm_d, gvec):
            f_t = np.empty((len(sets), len(ks)), dtype=np.float64)
            p_t = np.empty_like(f_t)
            r_t = np.empty_like(f_t)
            for gi, g in enumerate(sets):
                for ti, k in enumerate(ks):
                    pr, rc, f1 = S.tree_prf(Fv2.predict(hm_d[k], zb_tr[k], top[k], *g, 0), refs[k])
                    p_t[gi, ti], r_t[gi, ti], f_t[gi, ti] = (pr, rc, f1)
            nf, pks = nested_pick_any(f_t, gvec)
            np_v = np.empty(len(ks), dtype=np.float64)
            nr_v = np.empty(len(ks), dtype=np.float64)
            for fi, gval in enumerate(sorted(set(gvec.tolist()))):
                m = gvec == gval
                np_v[m] = p_t[pks[fi], m]
                nr_v[m] = r_t[pks[fi], m]
            bi = int(np.argmax(f_t.mean(1)))
            return (nf, np_v, nr_v, sets[bi], float(np_v.mean()), float(nr_v.mean()))
        n5, p5_b, r5_b, best_all, mp5, mr5 = _prf_nested(h5, g5)
        ng, pg_b, rg_b, _, mpg, mrg = _prf_nested(hg, gg)
        return (S.skill(float(n5.mean()), cb5), S.skill(float(ng.mean()), cbg), best_all, h5, hg, (n5, p5_b, r5_b, ng, pg_b, rg_b), mp5, mr5, mpg, mrg)
    b_fi5, b_filo, g_fi14, o5_fi14, og_fi14, b_fi_arrs, bf_p5, bf_r5, bf_pg, bf_rg = _base_v14_eval('fi_v14', 'fi_v14_grp', fi_ks, fk_fi, pl_fi, cb_fi5, cb_filo)
    b_se5, b_selo, g_se14, o5_se14, og_se14, b_se_arrs, bs_p5, bs_r5, bs_pg, bs_rg = _base_v14_eval('se_v14', 'se_v14_grp', se_ks, fk_se, si_se, cb_se5, cb_selo)
    print(f'Baselines: fi_v14 5f={b_fi5:+.4f} LOPO={b_filo:+.4f} ({g_fi14}) | se_v14 5f={b_se5:+.4f} LOSO={b_selo:+.4f} ({g_se14})', flush=True)
    print('\n=== Stage A: CoordSoftArgmaxLocNet ===', flush=True)
    dz5_tr, dz_te = _train_loc_fold(d5, dt, d5['fold'], 5, dev, seeds=(0, 1, 2), epochs=30)
    dzg_tr, _ = _train_loc_fold(dg, None, dg['grp_fold'], 6, dev, seeds=(0, 1, 2), epochs=30)
    for nm, d, dz in (('5f', d5, dz5_tr), ('grp', dg, dzg_tr)):
        for snm, sbit in (('FI', 0), ('SE', 1)):
            m = (d['is_se'] == sbit) & (np.abs(d['d_gt']) <= 0.1 + 1e-06) & (d['h_v14'] >= 0.15)
            mae0 = float(np.abs(d['d_gt'][m]).mean())
            mae1 = float(np.abs(d['d_gt'][m] - dz[m]).mean())
            w5_0 = float((np.abs(d['d_gt'][m]) <= 0.05).mean())
            w5_1 = float((np.abs(d['d_gt'][m] - dz[m]) <= 0.05).mean())
            print(f'  CoordLocNet {nm:3s} {snm}: MAE {mae0:.4f} -> {mae1:.4f} | <=5cm {100 * w5_0:.2f}% -> {100 * w5_1:.2f}%', flush=True)
    best_beta = {'FI': 0.0, 'SE': 0.0}
    dist_map = {'FI': (0.06, 0.08, 0.1, 0.12), 'SE': (0.04, 0.06, 0.08)}
    for src, is_s, ks_s, g5, gg, cb5, cbg, b5, bg in [('FI', 0, fi_ks, fk_fi, pl_fi, cb_fi5, cb_filo, b_fi5, b_filo), ('SE', 1, se_ks, fk_se, si_se, cb_se5, cb_selo, b_se5, b_selo)]:
        print(f'\n--- Pure-Localization Damped Beta Sweep ({src}, exact h_v14 scores) ---', flush=True)
        m5 = d5['is_se'] == is_s
        mg = dg['is_se'] == is_s
        base_bal = None
        best_sc = -1000000000.0
        for beta in (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0):
            z5_b = d5['z'][m5] + beta * dz5_tr[m5]
            zg_b = dg['z'][mg] + beta * dzg_tr[mg]
            sk5, f15, p5, r5, _, all5, _, _, _ = _eval_cont_nms(z5_b, d5['h_v14'][m5], d5['k'][m5], ks_s, refs, g5, cb5, dist_map[src], V.THR)
            skg, f1g, pg, rg, _, _, _, _, _ = _eval_cont_nms(zg_b, dg['h_v14'][mg], dg['k'][mg], ks_s, refs, gg, cbg, dist_map[src], V.THR)
            print(f'  beta={beta:.2f} | 5f={sk5:+.4f} (d={sk5 - b5:+.4f} P={p5:.3f} R={r5:.3f} all={all5}) | GRP={skg:+.4f} (d={skg - bg:+.4f})', flush=True)
            if beta == 0.0:
                base_bal = (sk5, skg)
            elif sk5 > max(b5, base_bal[0]) + 0.0001 and skg > max(bg, base_bal[1]) + 0.0001:
                sc = min(sk5 - base_bal[0], skg - base_bal[1]) + 0.3 * 0.5 * (sk5 + skg)
                if sc > best_sc:
                    best_sc = sc
                    best_beta[src] = beta
        print(f'-> Best {src} damping beta = {best_beta[src]:.2f}', flush=True)
    b5_vec = np.where(d5['is_se'] == 1, best_beta['SE'], best_beta['FI']).astype(np.float32)
    bg_vec = np.where(dg['is_se'] == 1, best_beta['SE'], best_beta['FI']).astype(np.float32)
    bt_vec = np.where(dt['is_se'] == 1, best_beta['SE'], best_beta['FI']).astype(np.float32)
    dz5_u = dz5_tr * b5_vec
    dzg_u = dzg_tr * bg_vec
    dzt_u = dz_te * bt_vec

    def _post_target(d, dz_used):
        z_ref = d['z'] + dz_used
        y_ref = np.zeros(len(z_ref), dtype=np.uint8)
        for i in range(len(z_ref)):
            gt = refs[str(d['k'][i])]
            if np.min(np.abs(gt - float(z_ref[i]))) <= S.TOL + S.EPS:
                y_ref[i] = 1
        return (z_ref.astype(np.float32), y_ref)
    z5_ref, y5_ref = _post_target(d5, dz5_u)
    zg_ref, yg_ref = _post_target(dg, dzg_u)
    zt_ref = (dt['z'] + dzt_u).astype(np.float32)
    print('\n=== Stage B: PointPatchClsNet + Clean Residual Classifiers ===', flush=True)
    cls5_tr, cls_te = _train_cls_fold(d5, dz5_u, y5_ref, dt, dzt_u, d5['fold'], 5, dev, seeds=(0, 1, 2), epochs=26)
    clsg_tr, _ = _train_cls_fold(dg, dzg_u, yg_ref, None, None, dg['grp_fold'], 6, dev, seeds=(0, 1, 2), epochs=26)
    hm5 = _load_meta_heats('5f', tls_tr, zb_tr)
    hmg = _load_meta_heats('grp', tls_tr, zb_tr)
    hmt = _load_meta_heats('test', tls_te, zb_te)
    hf5 = _sample_heat_features(z5_ref, d5['k'], zb_tr, hm5)
    hfg = _sample_heat_features(zg_ref, dg['k'], zb_tr, hmg)
    hft = _sample_heat_features(zt_ref, dt['k'], zb_te, hmt)
    w6_5 = _sample_cache6_wstats(z5_ref, d5['k'], 'train')
    w6_g = _sample_cache6_wstats(zg_ref, dg['k'], 'train')
    w6_t = _sample_cache6_wstats(zt_ref, dt['k'], 'test')

    def _build_c19b_mv4(d, hf, w6):
        cols = [d['h_v14'], hf['d2rm_m2'], hf['gru1_m2'], hf['n1_m2'], hf['nrm2_m2'], hf['unet2_m2'], hf['se_ug1_m2'], hf['tls_2cm_ug1_m2'], d['S'][:, 7], d['S'][:, 10], d['S'][:, 11], d['S'][:, 16], w6['w3_1'], w6['opp_1'], w6['r31_1'], w6['w3_0'], w6['opp_0'], d['S'][:, 19], d['S'][:, 22], hf['mv4_m2'], hf['mv3_m2']]
        return np.column_stack(cols).astype(np.float32)

    def _build_full_tab(d, dz_used, cls_log, hf, w6):
        cols = [d['h_v14'], cls_log, dz_used, np.abs(dz_used)]
        for ci in range(d['S'].shape[1]):
            cols.append(d['S'][:, ci])
        for wn in ('w3_0', 'opp_0', 'w3_1', 'opp_1', 'r31_1', 'w3_2', 'opp_2'):
            cols.append(w6[wn])
        for nm in ['mv4', 'mv3', 'c3t', 'c3s'] + V14_TAGS:
            cols.append(hf[f'{nm}_at'])
            cols.append(hf[f'{nm}_m2'])
        return np.column_stack(cols).astype(np.float32)
    X5_c19 = _build_c19b_mv4(d5, hf5, w6_5)
    Xg_c19 = _build_c19b_mv4(dg, hfg, w6_g)
    Xt_c19 = _build_c19b_mv4(dt, hft, w6_t)
    X5_full = _build_full_tab(d5, dz5_u, cls5_tr, hf5, w6_5)
    Xg_full = _build_full_tab(dg, dzg_u, clsg_tr, hfg, w6_g)
    Xt_full = _build_full_tab(dt, dzt_u, cls_te, hft, w6_t)

    def _sigmoid(x):
        return (1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))).astype(np.float32)
    results_meta = {}
    alphas = (0.0, 0.05, 0.1, 0.15, 0.25, 0.35, 0.5)
    for src, is_s, ks_s, g5, gg, cb5, cbg, b5, bg, bp5, br5, bpg, brg, b_arrs, te_file_v14, cnt_rng in [('FI', 0, fi_ks, fk_fi, pl_fi, cb_fi5, cb_filo, b_fi5, b_filo, bf_p5, bf_r5, bf_pg, bf_rg, b_fi_arrs, 'test_heat_fi_v14.npz', (1380, 1520)), ('SE', 1, se_ks, fk_se, si_se, cb_se5, cb_selo, b_se5, b_selo, bs_p5, bs_r5, bs_pg, bs_rg, b_se_arrs, 'test_heat_se_v14.npz', (600, 780))]:
        print(f'\n=== Stage C Residual Blend Dual-CV Sweep ({src}, beta={best_beta[src]:.2f}) ===', flush=True)
        m5 = d5['is_se'] == is_s
        mg = dg['is_se'] == is_s
        mt = dt['is_se'] == is_s
        te_ids_s = [k for k in tls_te if (1 if src_of(k) == 'SE' else 0) == is_s]
        sw5_se = np.where(d5['is_se'] == 1, 3.0 if is_s == 1 else 0.4, 1.0).astype(np.float32)
        swg_se = np.where(dg['is_se'] == 1, 3.0 if is_s == 1 else 0.4, 1.0).astype(np.float32)
        lr5_c19, _, lrte_c19, _ = _meta_cv(X5_c19, y5_ref, d5['fold'], Xt_c19, sample_w=sw5_se, lr_C=0.04)
        lrg_c19, _, _, _ = _meta_cv(Xg_c19, yg_ref, dg['grp_fold'], None, sample_w=swg_se, lr_C=0.04)
        lr5_f, lgb5_f, lrte_f, lgbte_f = _meta_cv(X5_full, y5_ref, d5['fold'], Xt_full, sample_w=sw5_se, lr_C=0.04)
        lrg_f, lgbg_f, _, _ = _meta_cv(Xg_full, yg_ref, dg['grp_fold'], None, sample_w=swg_se, lr_C=0.04)
        cls5_p = _sigmoid(cls5_tr[m5])
        clsg_p = _sigmoid(clsg_tr[mg])
        clst_p = _sigmoid(cls_te[mt])
        res_sources = [('Loc_h14_only', d5['h_v14'][m5], dg['h_v14'][mg], dt['h_v14'][mt]), ('ClsNet', cls5_p, clsg_p, clst_p), ('LR_c19b_mv4', lr5_c19[m5], lrg_c19[mg], lrte_c19[mt]), ('LGB_res', lgb5_f[m5], lgbg_f[mg], lgbte_f[mt]), ('50Cls_50LR19', 0.5 * cls5_p + 0.5 * lr5_c19[m5], 0.5 * clsg_p + 0.5 * lrg_c19[mg], 0.5 * clst_p + 0.5 * lrte_c19[mt]), ('LR_full', lr5_f[m5], lrg_f[mg], lrte_f[mt])]
        hv14_5 = d5['h_v14'][m5]
        hv14_g = dg['h_v14'][mg]
        hv14_t = dt['h_v14'][mt]
        k_te_s = dt['k'][mt]
        z_te_s = zt_ref[mt]
        best_c = None
        seen_a0 = False
        for rnm, r5_s, rg_s, rte_s in res_sources:
            for a in alphas:
                if a == 0.0 and seen_a0:
                    continue
                if a == 0.0:
                    seen_a0 = True
                if rnm == 'Loc_h14_only' and a > 0.0:
                    continue
                s5_v = (1.0 - a) * hv14_5 + a * r5_s
                sg_v = (1.0 - a) * hv14_g + a * rg_s
                ste_v = (1.0 - a) * hv14_t + a * rte_s
                sk5, f15, p5, r5, pk5, all5, nf5, np5, nr5 = _eval_cont_nms(z5_ref[m5], s5_v, d5['k'][m5], ks_s, refs, g5, cb5, dist_map[src], V.THR)
                skg, f1g, pg, rg, pkg, allg, nfg, npg, nrg = _eval_cont_nms(zg_ref[mg], sg_v, dg['k'][mg], ks_s, refs, gg, cbg, dist_map[src], V.THR)
                thr_f, dist_f = all5
                te_cnt = 0
                for tid in te_ids_s:
                    mk = k_te_s == tid
                    pz, _ = _continuous_nms_tree(z_te_s[mk], ste_v[mk], thr_f, dist_f)
                    te_cnt += len(pz)
                pr_ok = p5 >= bp5 - 0.015 and r5 >= br5 - 0.015 and (pg >= bpg - 0.015) and (rg >= brg - 0.015)
                cnt_ok = cnt_rng[0] <= te_cnt <= cnt_rng[1]
                beats = sk5 > b5 + 0.0005 and skg > bg + 0.0005 and pr_ok and cnt_ok
                if beats or a == 0.0:
                    tag_b = 'PASS' if beats else 'BASE'
                    print(f'  {tag_b} {rnm:14s} a={a:.2f} | 5f={sk5:+.4f} ({sk5 - b5:+.4f} P={p5:.3f} R={r5:.3f} all={all5}) | GRP={skg:+.4f} ({skg - bg:+.4f} P={pg:.3f} R={rg:.3f}) | te={te_cnt}', flush=True)
                if beats:
                    sc = min(sk5 - b5, skg - bg) + 0.4 * 0.5 * (sk5 + skg)
                    if best_c is None or sc > best_c[0]:
                        best_c = (sc, f'{rnm}_a{a:.2f}_b{best_beta[src]:.2f}', sk5, skg, f15, f1g, all5, s5_v, sg_v, ste_v, (nf5, np5, nr5, nfg, npg, nrg))
        if best_c is not None:
            _, nm_win, sk5, skg, f15, f1g, best_cfg, s5_v, sg_v, ste_v, eval_arrs = best_c
            adopted = True
            print(f'-> ADOPTED {src} v15: {nm_win} | 5f={sk5:+.4f} GRP={skg:+.4f} cfg={best_cfg}', flush=True)
            thr_f, dist_f = best_cfg
            rows = []
            for tid in te_ids_s:
                mk = k_te_s == tid
                pz, _ = _continuous_nms_tree(z_te_s[mk], ste_v[mk], thr_f, dist_f)
                rows += [(tid, round(float(z), 3), j + 1) for j, z in enumerate(pz)]
                if tid == 'west_008':
                    low_c = int(np.sum((pz >= 2.8) & (pz <= 4.6)))
                    up_c = int(np.sum(pz > 16.0))
                    print(f'  [SANITY west_008]: {len(pz)} whorls min={pz.min():.3f} max={pz.max():.3f} low[2.8..4.6]={low_c} upper(>16)={up_c} Zs={np.round(pz, 2).tolist()}', flush=True)
            oof_h5 = _encode_gauss(d5['k'][m5], z5_ref[m5], s5_v, ks_s, zb_tr)
            oof_hg = _encode_gauss(dg['k'][mg], zg_ref[mg], sg_v, ks_s, zb_tr)
            te_h = _encode_gauss(k_te_s, z_te_s, ste_v, te_ids_s, zb_te)
            cfg_meta = dict(thr=float(thr_f), dist_m=float(dist_f), beta=float(best_beta[src]), n_whorls=len(rows))
            ef5, ep5, er5, efg, epg, erg = eval_arrs
            eval_payload = dict(ids=np.array(ks_s), adopted=np.array([1]), f1_5f=ef5, p_5f=ep5, r_5f=er5, f1_grp=efg, p_grp=epg, r_grp=erg, k_5f=d5['k'][m5], z_5f=z5_ref[m5], sc_5f=s5_v, k_grp=dg['k'][mg], z_grp=zg_ref[mg], sc_grp=sg_v, thr=np.array([float(thr_f)]), dist_m=np.array([float(dist_f)]))
        else:
            adopted = False
            nm_win = f'{src.lower()}_v14_fallback'
            sk5, skg = (b5, bg)
            print(f'-> GATE {src}: No candidate beat {src.lower()}_v14 on BOTH 5f & GRP -> preserving v14.', flush=True)
            w14 = pd.read_csv(ROOT / 'preds' / 'whorls_v14_pure.csv')
            w14['TreeID'] = w14['TreeID'].astype(str)
            w_s = w14[w14['TreeID'].map(src_of) == src].copy()
            rows = list(zip(w_s['TreeID'], w_s['Z'], w_s['whorl_number']))
            oof_h5 = o5_fi14 if is_s == 0 else o5_se14
            oof_hg = og_fi14 if is_s == 0 else og_se14
            te_h = dict(np.load(ROOT / 'preds' / te_file_v14))
            cfg_meta = dict(fallback='v14', beta=float(best_beta[src]), n_whorls=len(rows))
            ef5, ep5, er5, efg, epg, erg = b_arrs
            eval_payload = dict(ids=np.array(ks_s), adopted=np.array([0]), f1_5f=ef5, p_5f=ep5, r_5f=er5, f1_grp=efg, p_grp=epg, r_grp=erg)
        pd.DataFrame(rows, columns=['TreeID', 'Z', 'whorl_number']).to_csv(ROOT / 'preds' / f'whorls_{src.lower()}_v15.csv', index=False)
        np.savez_compressed(ROOT / 'preds' / f'oof_{src.lower()}_v15.npz', **{k: oof_h5[k].astype(np.float32) for k in ks_s})
        np.savez_compressed(ROOT / 'preds' / f'oof_{src.lower()}_v15_grp.npz', **{k: oof_hg[k].astype(np.float32) for k in ks_s})
        np.savez_compressed(ROOT / 'preds' / f'test_heat_{src.lower()}_v15.npz', **{k: te_h[k].astype(np.float32) for k in te_ids_s})
        np.savez_compressed(ROOT / 'preds' / f'oof_eval_{src.lower()}_v15.npz', **eval_payload)
        results_meta[src] = dict(adopted=adopted, name=nm_win, base_5f=b5, base_grp=bg, v15_5f=sk5, v15_grp=skg, cfg=cfg_meta)
    with open(ROOT / 'preds' / 'v15_whorl_meta.json', 'w') as f:
        json.dump(results_meta, f, indent=2)
    print(f'\nCompleted Phase 2B in {time.time() - t0:.1f}s -> preds/v15_whorl_meta.json', flush=True)

PR = SimpleNamespace(Backbone2d=Backbone2d, CENTER_BIN=CENTER_BIN, CROP_LEN=CROP_LEN, DZ_STEP=DZ_STEP_pr10, FI_PLOTS=FI_PLOTS, HALF_CROP=HALF_CROP, PatchClsNet=PatchClsNet, PatchLocNet=PatchLocNet, Res1d=Res1d, Res2d=Res2d, SITES=SITES, TLS_LR_COLS=TLS_LR_COLS, _crop_batch=_crop_batch, _norm_fit_apply=_norm_fit_apply, encode_candidates_to_heatmap=encode_candidates_to_heatmap, eval_nms=eval_nms, main=main_pr10, nested_pick_any=nested_pick_any, train_eval_cls=train_eval_cls, train_eval_loc=train_eval_loc)
PR15 = SimpleNamespace(CoordSoftArgmaxLocNet=CoordSoftArgmaxLocNet, DZ_STEP=DZ_STEP_pr15, LABELS=LABELS, N_DZ=N_DZ, PointPatchClsNet=PointPatchClsNet, ResBlock1d=ResBlock1d, ResBlock2d=ResBlock2d, V14_TAGS=V14_TAGS, _aug_batch=_aug_batch, _continuous_nms_tree=_continuous_nms_tree, _encode_gauss=_encode_gauss, _eval_cont_nms=_eval_cont_nms, _load_meta_heats=_load_meta_heats, _meta_cv=_meta_cv, _norm_stats_and_apply=_norm_stats_and_apply, _recenter_inputs=_recenter_inputs, _sample_cache6_wstats=_sample_cache6_wstats, _sample_heat_features=_sample_heat_features, _shift_bins_np=_shift_bins_np, _train_cls_fold=_train_cls_fold, _train_loc_fold=_train_loc_fold, main=main_pr15)

if __name__ == "__main__":
    if "--stage" not in sys.argv and ("-h" in sys.argv or "--help" in sys.argv):
        print("usage:", Path(sys.argv[0]).name, "--stage {v10,v15} [stage args...]")
        raise SystemExit(0)
    _ap = argparse.ArgumentParser(add_help=False)
    _ap.add_argument("--stage", choices=["v10", "v15"], required=True)
    _a, _rest = _ap.parse_known_args()
    sys.argv = [sys.argv[0], *_rest]
    if _a.stage == "v10":
        main_pr10()
    elif _a.stage == "v15":
        main_pr15()
