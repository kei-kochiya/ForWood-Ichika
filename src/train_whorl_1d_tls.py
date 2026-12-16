"""TLS 1D centerline-refreshed deep models (`whorl_1d_v16`..`whorl_1d_v18`)."""
import os
os.environ["PYTHONWARNINGS"] = "ignore"

import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
from core import E
from stem_extract import SD
from train_mv2d_v1_v4 import MV3


# ==========================================================================
# Stage module: whorl_1d_v16.py (w16)
# ==========================================================================

'Phase 2A (v16): Top-Masked 0%-Intensity 1D Deep Ensemble (`cnn1d_tls_tm`).\n\nLoads pure 100% geometric features on 1-cm grid for TLS trees (`FI` & `SE`):\n- `cache2` geometry (`0..58`, explicitly dropping col 59 intensity & raw positional cols 60..61)\n  plus `[stem_r*10, rel, log10(n_points)/7]` (`62..64`)\n- `cache6` 36-sector relief pooled channels (`65..78`, 14 cols)\n- `cache6_rc` re-centered stem geometry + relief (`0..58` + `65..78`, 73 cols)\n- `wood3d_prof` 2.5 cm PCA wood/linear/radial/pitch profiles (`12` cols)\n- Separate upper-capped positional tensor `pos` (`[min(z/H, 0.68), clip((H-z)/10, 0.35, 4.0), min(H/25, 1.5)]`)\n\nTrains a diverse 2-backbone ensemble (Dilated UNet+Attention + UNet+2-Layer BiGRU) with:\n- Exact top-masked BCE loss (`zb <= max_gt_z + 0.08`) fixing upper-crown fake negatives\n- Per-species Z-scale jitter (`SE: 0.65..1.20x`, `FI: 0.85..1.15x`) & `25%` upper-crown crop bias\n- Paired `5f` (`--save-test` 5-fold bagged) and `grp` (Unseen-Group) Dual-CV.\n\nUsage:\n  python src/whorl_1d_v16.py cv --split 5f --save-test --tag cnn1d_tls_tm\n  python src/whorl_1d_v16.py cv --split grp --tag cnn1d_tls_tm\n'

os.environ['PYTHONWARNINGS'] = 'ignore'

torch.backends.cudnn.benchmark = False

CROP_w16 = 1024

def pos1d_capped(zb, H):
    Hm = max(float(H), 1.0)
    return np.stack([np.minimum(zb / Hm, 0.68), np.clip((Hm - zb) / 10.0, 0.35, 4.0), np.full_like(zb, min(Hm / 25.0, 1.5))], axis=0).astype(np.float32)

class Res1D(nn.Module):

    def __init__(self, w: int, k: int=5, dil: int=1, drop: float=0.08):
        super().__init__()
        p = dil * (k // 2)
        self.c1 = nn.Conv1d(w, w, k, padding=p, dilation=dil)
        self.n1 = nn.GroupNorm(8, w)
        self.c2 = nn.Conv1d(w, w, k, padding=p, dilation=dil)
        self.n2 = nn.GroupNorm(8, w)
        self.drop = nn.Dropout1d(drop) if drop > 0 else nn.Identity()

    def forward(self, x):
        h = self.drop(F.gelu(self.n1(self.c1(x))))
        h = self.n2(self.c2(h))
        return F.gelu(x + h)

class UNetAttn1D(nn.Module):
    """3-level Dilated ResUNet + Transformer Attention Bottleneck."""

    def __init__(self, in_ch: int, pos_ch: int=3, width: int=128):
        super().__init__()
        self.inp = nn.Sequential(nn.Conv1d(in_ch + pos_ch, width, 5, padding=2), nn.GroupNorm(8, width), nn.GELU())
        self.stem = nn.Sequential(Res1D(width, 5, 1), Res1D(width, 5, 2), Res1D(width, 5, 4), Res1D(width, 5, 8))
        self.d1 = nn.Conv1d(width, width, 5, stride=2, padding=2)
        self.b1 = nn.Sequential(Res1D(width, 5, 1), Res1D(width, 5, 2))
        self.d2 = nn.Conv1d(width, width, 5, stride=2, padding=2)
        self.b2 = nn.Sequential(Res1D(width, 5, 1), Res1D(width, 5, 2))
        self.d3 = nn.Conv1d(width, width, 5, stride=2, padding=2)
        self.b3 = nn.Sequential(Res1D(width, 5, 1), Res1D(width, 5, 2))
        self.an1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, num_heads=4, dropout=0.1, batch_first=True)
        self.ffn = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.u3 = nn.ConvTranspose1d(width, width, 4, stride=2, padding=1)
        self.m3 = nn.Conv1d(2 * width, width, 3, padding=1)
        self.b3u = Res1D(width, 5, 1)
        self.u2 = nn.ConvTranspose1d(width, width, 4, stride=2, padding=1)
        self.m2 = nn.Conv1d(2 * width, width, 3, padding=1)
        self.b2u = Res1D(width, 5, 1)
        self.u1 = nn.ConvTranspose1d(width, width, 4, stride=2, padding=1)
        self.m1 = nn.Conv1d(2 * width, width, 3, padding=1)
        self.b1u = Res1D(width, 5, 1)
        self.out = nn.Sequential(nn.Conv1d(width, width // 2, 3, padding=1), nn.GELU(), nn.Conv1d(width // 2, 1, 1))

    def forward(self, x, pos):
        h = self.stem(self.inp(torch.cat([x, pos], dim=1)))
        s1 = self.b1(F.gelu(self.d1(h)))
        s2 = self.b2(F.gelu(self.d2(s1)))
        s3 = self.b3(F.gelu(self.d3(s2)))
        ht = s3.transpose(1, 2)
        hn = self.an1(ht)
        a, _ = self.attn(hn, hn, hn, need_weights=False)
        ht = ht + a
        ht = ht + self.ffn(ht)
        s3 = ht.transpose(1, 2)
        u3 = self.u3(s3)
        if u3.shape[-1] != s2.shape[-1]:
            u3 = F.interpolate(u3, size=s2.shape[-1], mode='linear', align_corners=False)
        u3 = self.b3u(F.gelu(self.m3(torch.cat([u3, s2], dim=1))))
        u2 = self.u2(u3)
        if u2.shape[-1] != s1.shape[-1]:
            u2 = F.interpolate(u2, size=s1.shape[-1], mode='linear', align_corners=False)
        u2 = self.b2u(F.gelu(self.m2(torch.cat([u2, s1], dim=1))))
        u1 = self.u1(u2)
        if u1.shape[-1] != h.shape[-1]:
            u1 = F.interpolate(u1, size=h.shape[-1], mode='linear', align_corners=False)
        h = h + self.b1u(F.gelu(self.m1(torch.cat([u1, h], dim=1))))
        return self.out(h).squeeze(1)

class UNetBiGRU1D(nn.Module):
    """2-level Dilated ResUNet + 2-Layer Bidirectional GRU."""

    def __init__(self, in_ch: int, pos_ch: int=3, width: int=128):
        super().__init__()
        self.inp = nn.Sequential(nn.Conv1d(in_ch + pos_ch, width, 5, padding=2), nn.GroupNorm(8, width), nn.GELU())
        self.stem = nn.Sequential(Res1D(width, 5, 1), Res1D(width, 5, 2), Res1D(width, 5, 4), Res1D(width, 5, 8))
        self.d1 = nn.Conv1d(width, width, 5, stride=2, padding=2)
        self.b1 = nn.Sequential(Res1D(width, 5, 1), Res1D(width, 5, 2))
        self.d2 = nn.Conv1d(width, width, 5, stride=2, padding=2)
        self.b2 = nn.Sequential(Res1D(width, 5, 1), Res1D(width, 5, 2))
        self.u2 = nn.ConvTranspose1d(width, width, 4, stride=2, padding=1)
        self.m2 = nn.Conv1d(2 * width, width, 3, padding=1)
        self.b2u = Res1D(width, 5, 1)
        self.u1 = nn.ConvTranspose1d(width, width, 4, stride=2, padding=1)
        self.m1 = nn.Conv1d(2 * width, width, 3, padding=1)
        self.b1u = Res1D(width, 5, 1)
        self.gru = nn.GRU(width, width // 2, num_layers=2, dropout=0.1, batch_first=True, bidirectional=True)
        self.gn = nn.GroupNorm(8, width)
        self.out = nn.Sequential(nn.Conv1d(width, width // 2, 3, padding=1), nn.GELU(), nn.Conv1d(width // 2, 1, 1))

    def forward(self, x, pos):
        h = self.stem(self.inp(torch.cat([x, pos], dim=1)))
        s1 = self.b1(F.gelu(self.d1(h)))
        s2 = self.b2(F.gelu(self.d2(s1)))
        u2 = self.u2(s2)
        if u2.shape[-1] != s1.shape[-1]:
            u2 = F.interpolate(u2, size=s1.shape[-1], mode='linear', align_corners=False)
        u2 = self.b2u(F.gelu(self.m2(torch.cat([u2, s1], dim=1))))
        u1 = self.u1(u2)
        if u1.shape[-1] != h.shape[-1]:
            u1 = F.interpolate(u1, size=h.shape[-1], mode='linear', align_corners=False)
        h = h + self.b1u(F.gelu(self.m1(torch.cat([u1, h], dim=1))))
        g, _ = self.gru(h.transpose(1, 2))
        h = F.gelu(h + self.gn(g.transpose(1, 2)))
        return self.out(h).squeeze(1)

def load_1d_trees(split: str, refs=None):
    w3d = dict(np.load(ROOT / 'preds' / f'wood3d_prof_{split}.npz'))
    trees = {}
    geo_c2_idx = list(range(59)) + [62, 63, 64]
    for f in sorted((ROOT / 'cache6' / split).glob('*.npz')):
        tid = f.stem
        if SD.source_of(tid) not in ('FI', 'SE'):
            continue
        d6 = np.load(f)
        d6r = np.load(ROOT / 'cache6_rc' / split / f'{tid}.npz')
        zb = d6['zb'].astype(np.float32)
        X6 = d6['X'].astype(np.float32)
        X6r = d6r['X'].astype(np.float32)
        w_zb = w3d[f'{tid}_zb']
        W_raw = w3d[f'{tid}_W'].astype(np.float32)
        if len(w_zb) != len(zb) or np.max(np.abs(w_zb - zb)) > 0.0001:
            W_al = np.column_stack([np.interp(zb, w_zb, W_raw[:, j]) for j in range(W_raw.shape[1])]).astype(np.float32)
        else:
            W_al = W_raw
        X_geo = np.hstack([X6[:, geo_c2_idx], X6[:, 65:], X6r[:, :59], X6r[:, 65:], W_al]).astype(np.float32)
        Z = np.sort(refs.get(tid, np.zeros(0))) if refs is not None else np.zeros(0)
        trees[tid] = dict(X=X_geo, zb=zb, H=float(d6['H']), Z=Z.astype(np.float32))
    return trees

def compute_norm_stats(trees, ids):
    c = trees[ids[0]]['X'].shape[1]
    s1 = np.zeros(c, dtype=np.float64)
    s2 = np.zeros(c, dtype=np.float64)
    n = 0
    for tid in ids:
        arr = trees[tid]['X'].astype(np.float64)
        s1 += arr.sum(axis=0)
        s2 += (arr * arr).sum(axis=0)
        n += arr.shape[0]
    mu = (s1 / max(n, 1)).astype(np.float32)
    sd = np.sqrt(np.maximum(s2 / max(n, 1) - mu * mu, 1e-06)).astype(np.float32)
    return (mu, sd)

def prepare_gpu_1d(trees, ids, mu, sd, sigma_fi, sigma_se, dev):
    N = len(ids)
    C = len(mu)
    lens_np = np.array([len(trees[i]['zb']) for i in ids], dtype=np.int64)
    Lmax = max(int(lens_np.max()), CROP_w16)
    X_pad = np.zeros((N, Lmax, C), dtype=np.float32)
    P_pad = np.zeros((N, Lmax, 3), dtype=np.float32)
    z0_np = np.zeros(N, dtype=np.float32)
    zmax_gt_np = np.zeros(N, dtype=np.float32)
    max_gt_idx_np = np.zeros(N, dtype=np.float32)
    sig_np = np.zeros(N, dtype=np.float32)
    is_se_np = np.zeros(N, dtype=np.bool_)
    max_z = max((len(trees[i]['Z']) for i in ids), default=1)
    max_z = max(max_z, 1)
    Z_pad = np.full((N, max_z), 1000000.0, dtype=np.float32)
    binw = float(trees[ids[0]]['zb'][1] - trees[ids[0]]['zb'][0])
    for k, tid in enumerate(ids):
        t = trees[tid]
        n = len(t['zb'])
        X_pad[k, :n] = (t['X'] - mu) / sd
        P_pad[k, :n] = pos1d_capped(t['zb'], t['H']).T
        z0 = float(t['zb'][0])
        z0_np[k] = z0
        zg_m = float(t['Z'].max()) if len(t['Z']) else float(t['zb'][-1])
        zmax_gt_np[k] = zg_m
        max_gt_idx_np[k] = float(min(n - 1, max(16, int(round((zg_m - z0) / binw)) + 8)))
        is_se = SD.source_of(tid) == 'SE'
        is_se_np[k] = is_se
        sig_np[k] = sigma_se if is_se else sigma_fi
        if len(t['Z']):
            Z_pad[k, :len(t['Z'])] = t['Z']
    return dict(X=torch.from_numpy(X_pad).to(dev), P=torch.from_numpy(P_pad).to(dev), lens=torch.from_numpy(lens_np).to(dev), Z=torch.from_numpy(Z_pad).to(dev), z0=torch.from_numpy(z0_np).to(dev), z_max_gt=torch.from_numpy(zmax_gt_np).to(dev), max_gt_idx=torch.from_numpy(max_gt_idx_np).to(dev), sig=torch.from_numpy(sig_np).to(dev), is_se=is_se_np, is_se_dev=torch.from_numpy(is_se_np).to(dev), binw=binw, Lmax=Lmax, N=N, C=C)

@torch.no_grad()
def batches_gpu_1d(gdata, sample_probs, bs, upper_prob, dev):
    N, Lmax, C = (gdata['N'], gdata['Lmax'], gdata['C'])
    lens = gdata['lens']
    idx = torch.multinomial(sample_probs, bs, replacement=True)
    is_se_b = gdata['is_se_dev'][idx]
    u_sc = torch.rand(bs, device=dev)
    f = torch.where(is_se_b, 0.65 + 0.55 * u_sc, 0.85 + 0.3 * u_sc)
    lens_f = lens[idx].float()
    max_lbl = torch.minimum(lens_f - 1.0, gdata['max_gt_idx'][idx] + 20.0)
    span = CROP_w16 / f
    max_s = torch.clamp(max_lbl - span, min=0.0)
    lo_up = torch.minimum(0.45 * gdata['max_gt_idx'][idx], max_s)
    r_pos = torch.rand(bs, device=dev)
    use_up = torch.rand(bs, device=dev) < upper_prob
    s0 = torch.where(use_up, lo_up + r_pos * (max_s - lo_up), r_pos * max_s)
    ar = torch.arange(CROP_w16, device=dev, dtype=torch.float32)[None, :]
    u = s0[:, None] + ar / f[:, None]
    zb = gdata['z0'][idx][:, None] + u * gdata['binw']
    valid = ((u <= lens_f[:, None] - 1.0) & (zb <= gdata['z_max_gt'][idx][:, None] + 0.08)).float()
    u_c = torch.clamp(u, min=0.0, max=float(Lmax - 1))
    i0 = torch.minimum(u_c.long(), torch.clamp(lens[idx][:, None] - 2, min=0))
    i1 = torch.clamp(i0 + 1, max=Lmax - 1)
    w_ = u_c - i0.float()
    b_idx = idx[:, None]
    X_t = gdata['X']
    xb = (X_t[b_idx, i0] * (1.0 - w_[:, :, None]) + X_t[b_idx, i1] * w_[:, :, None]).transpose(1, 2).contiguous()
    if torch.rand(1, device=dev).item() < 0.8:
        xb = xb * (1.0 + 0.04 * torch.randn(bs, C, 1, device=dev))
        xb = xb + 0.04 * torch.randn_like(xb)
    P_t = gdata['P']
    pb = (P_t[b_idx, i0] * (1.0 - w_[:, :, None]) + P_t[b_idx, i1] * w_[:, :, None]).transpose(1, 2).clone()
    pb[:, 0, :] = torch.clamp(pb[:, 0, :], 0.0, 0.68)
    pb[:, 1, :] = torch.clamp(pb[:, 1, :] * f[:, None], 0.35, 4.0)
    pb[:, 2, :] = torch.clamp(pb[:, 2, :] * f[:, None], 0.1, 1.5)
    Z_sub = gdata['Z'][idx]
    dist = torch.abs(zb[:, :, None] - Z_sub[:, None, :]) * f[:, None, None] / gdata['sig'][idx][:, None, None]
    y_tgt = torch.exp(-0.5 * dist ** 2).amax(dim=-1) * valid
    return (xb, pb, y_tgt, valid)

def train_1d(arch: str, gdata, epochs: int, dev, seed: int, steps_per_epoch: int, bs: int, se_weight: float, upper_prob: float):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_se = int(gdata['is_se'].sum())
    n_fi = int((~gdata['is_se']).sum())
    w_se = se_weight / max(n_se, 1)
    w_fi = (1.0 - se_weight) / max(n_fi, 1)
    probs = torch.tensor([w_se if s else w_fi for s in gdata['is_se']], dtype=torch.float32, device=dev)
    cls = UNetAttn1D if arch == 'attn' else UNetBiGRU1D
    net = cls(in_ch=gdata['C'], pos_ch=3, width=128).to(dev)
    ema = cls(in_ch=gdata['C'], pos_ch=3, width=128).to(dev)
    ema.load_state_dict(net.state_dict())
    ema.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.0002)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0025, total_steps=epochs * steps_per_epoch, pct_start=0.1)
    for _ in range(epochs):
        net.train()
        for _ in range(steps_per_epoch):
            xb, pb, yb, vb = batches_gpu_1d(gdata, probs, bs, upper_prob=upper_prob, dev=dev)
            w = (1.0 + 3.0 * (yb > 0.3).float()) * vb
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                logits = net(xb, pb)
                loss = (F.binary_cross_entropy_with_logits(logits.float(), yb, reduction='none') * w).sum() / w.sum().clamp_min(1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), net.parameters()):
                    pe.mul_(0.995).add_(p, alpha=0.005)
                for be, b in zip(ema.buffers(), net.buffers()):
                    be.copy_(b)
    return ema

@torch.no_grad()
def predict_1d(net, tree, mu, sd, dev):
    net.eval()
    x_seq = torch.from_numpy(((tree['X'] - mu) / sd).T[None].astype(np.float32)).to(dev)
    p_seq = torch.from_numpy(pos1d_capped(tree['zb'], tree['H'])[None].astype(np.float32)).to(dev)
    L = x_seq.shape[-1]
    acc = np.zeros(L, dtype=np.float64)
    for sf in (0.95, 1.0, 1.05):
        Ls = max(16, int(round(L * sf)))
        if Ls == L:
            xs, ps = (x_seq, p_seq)
        else:
            xs = F.interpolate(x_seq, size=Ls, mode='linear', align_corners=False)
            ps = F.interpolate(p_seq, size=Ls, mode='linear', align_corners=False).clone()
            ps[:, 1, :] = torch.clamp(ps[:, 1, :] * sf, 0.35, 4.0)
            ps[:, 2, :] = torch.clamp(ps[:, 2, :] * sf, 0.1, 1.5)
        pad = (8 - Ls % 8) % 8
        xi = F.pad(xs, (0, pad)) if pad else xs
        pi = F.pad(ps, (0, pad)) if pad else ps
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            pr = torch.sigmoid(net(xi, pi).float())[:, :Ls]
        if Ls != L:
            pr = F.interpolate(pr.unsqueeze(1), size=L, mode='linear', align_corners=False).squeeze(1)
        acc += pr[0].cpu().numpy()
    return (acc / 3.0).astype(np.float32)

def main_w16():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['cv', 'fit'])
    ap.add_argument('--split', choices=['5f', 'grp'], default='5f')
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--steps', type=int, default=30)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--se-weight', type=float, default=0.55)
    ap.add_argument('--sigma-fi', type=float, default=0.03)
    ap.add_argument('--sigma-se', type=float, default=0.024)
    ap.add_argument('--upper-prob', type=float, default=0.25)
    ap.add_argument('--save-test', action='store_true')
    ap.add_argument('--tag', default='cnn1d_tls_tm')
    a = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    (ROOT / 'preds').mkdir(exist_ok=True)
    t0 = time.time()
    b = pd.read_csv(DATA / 'train' / 'branch_references.csv')
    b['TreeID'] = b['TreeID'].astype(str)
    refs = {k: g['Z'].values for k, g in b.groupby('TreeID')}
    trees = load_1d_trees('train', refs)
    ids = sorted(trees)
    mu, sd = compute_norm_stats(trees, ids)
    models_spec = [('attn', 0), ('attn', 1), ('gru', 2), ('gru', 3)]
    if a.mode == 'cv':
        folds_map = {f: [i for i in ids if E.grids()['fold'][i] == f] for f in range(5)} if a.split == '5f' else MV3.paired_grp_splits(ids)
        test_trees = load_1d_trees('test') if a.save_test else None
        te_ids_all = sorted(test_trees) if test_trees is not None else []
        ps_te = {i: np.zeros(len(test_trees[i]['zb']), dtype=np.float64) for i in te_ids_all} if test_trees is not None else None
        n_te_models = len(folds_map) * len(models_spec)
        oof = {}
        for f_k, te_ids in sorted(folds_map.items()):
            te_set = set(te_ids)
            tr_ids = [i for i in ids if i not in te_set]
            gdata = prepare_gpu_1d(trees, tr_ids, mu, sd, a.sigma_fi, a.sigma_se, dev)
            ps = {i: np.zeros(len(trees[i]['zb']), dtype=np.float32) for i in te_ids}
            for arch, s in models_spec:
                net = train_1d(arch, gdata, a.epochs, dev, seed=s + 100 * f_k, steps_per_epoch=a.steps, bs=a.bs, se_weight=a.se_weight, upper_prob=a.upper_prob)
                for i in te_ids:
                    ps[i] += predict_1d(net, trees[i], mu, sd, dev) / len(models_spec)
                if ps_te is not None:
                    for i in te_ids_all:
                        ps_te[i] += predict_1d(net, test_trees[i], mu, sd, dev) / n_te_models
            del gdata
            torch.cuda.empty_cache()
            oof.update(ps)
            print(f'[{a.tag}] {a.split} fold {f_k + 1}/{len(folds_map)} ({len(te_ids)} te) {time.time() - t0:.1f}s', flush=True)
        out_name = f'oof_{a.tag}_grp.npz' if a.split == 'grp' and (not a.tag.endswith('_grp')) else f'oof_{a.tag}.npz'
        out_p = ROOT / 'preds' / out_name
        np.savez_compressed(out_p, **{k: v.astype(np.float32) for k, v in oof.items()})
        print(f'Saved {out_p} ({len(oof)} trees) in {time.time() - t0:.1f}s', flush=True)
        MV3.eval_solo_and_bias(oof, trees, refs)
        if ps_te is not None:
            te_p = ROOT / 'preds' / f'test_heat_{a.tag}.npz'
            np.savez_compressed(te_p, **{k: v.astype(np.float32) for k, v in ps_te.items()})
            print(f'Saved 5-fold bagged {te_p} ({len(ps_te)} trees) in {time.time() - t0:.1f}s', flush=True)
    else:
        test_trees = load_1d_trees('test')
        tids = sorted(test_trees)
        gdata = prepare_gpu_1d(trees, ids, mu, sd, a.sigma_fi, a.sigma_se, dev)
        ps = {i: np.zeros(len(test_trees[i]['zb']), dtype=np.float32) for i in tids}
        for arch, s in models_spec:
            net = train_1d(arch, gdata, a.epochs, dev, seed=s + 777, steps_per_epoch=a.steps, bs=a.bs, se_weight=a.se_weight, upper_prob=a.upper_prob)
            for i in tids:
                ps[i] += predict_1d(net, test_trees[i], mu, sd, dev) / len(models_spec)
            print(f'[{a.tag}] fit {arch} seed {s} {time.time() - t0:.1f}s', flush=True)
        out_p = ROOT / 'preds' / f'test_heat_{a.tag}.npz'
        np.savez_compressed(out_p, **{k: v.astype(np.float32) for k, v in ps.items()})
        print(f'Saved {out_p} ({len(ps)} trees) in {time.time() - t0:.1f}s', flush=True)


# ==========================================================================
# Stage module: whorl_1d_v17.py (w17)
# ==========================================================================

'Phase 4A (v17): Top-Masked 0%-Intensity 1D Deep Ensemble with Bark-Attachment Profiles (`cnn1d_att_tm`).\n\nLoads pure 100% geometric features on 1-cm grid for TLS trees (`FI` & `SE`):\n- `cache2` geometry (`0..58`, zero intensity col 59, zero raw pos cols 60..61) + `[stem_r*10, rel, log10(n_points)/7]`\n- `cache6` 36-sector relief pooled channels (`65..78`, 14 cols)\n- `cache6_rc` re-centered stem geometry + relief (`0..58` + `65..78`, 73 cols)\n- `wood3d_prof` 2.5 cm PCA wood/linear/radial/pitch profiles (`12` cols)\n- NEW `attach_prof` 3D branch-ray bark-attachment Hough + azimuth-consensus + stub profiles (`18` cols)\n- Separate upper-capped positional tensor `pos1d_capped`\n\nTrains 2 backbones (`UNetAttn1D` + `UNetBiGRU1D`, 3 seeds each = 6 models) with:\n- Exact top-masked BCE + 0.15 Masked Soft-Dice loss (`zb <= max_gt_z + 0.08`)\n- Sharper Gaussians (`sigma_fi=0.022`, `sigma_se=0.020`), FI-strong sampling (`se_weight=0.30`)\n- Zero Z-scale blur on FI (`f=1.0`), mild `0.72..1.18x` on SE, `25%` upper-crown crop bias\n\nUsage:\n  python src/whorl_1d_v17.py cv --split 5f --save-test --tag cnn1d_att_tm --epochs 50 --se-weight 0.30 --sigma-fi 0.022 --sigma-se 0.020\n  python src/whorl_1d_v17.py cv --split grp --tag cnn1d_att_tm --epochs 50 --se-weight 0.30 --sigma-fi 0.022 --sigma-se 0.020\n'

os.environ['PYTHONWARNINGS'] = 'ignore'

torch.backends.cudnn.benchmark = False

CROP_w17 = CROP_w16

def _align_prof(zb, p_zb, M):
    if len(p_zb) == len(zb) and np.max(np.abs(p_zb - zb)) <= 0.0001:
        return M.astype(np.float32)
    return np.column_stack([np.interp(zb, p_zb, M[:, j]) for j in range(M.shape[1])]).astype(np.float32)

def load_1d_att_trees(split: str, refs=None):
    w3d = dict(np.load(ROOT / 'preds' / f'wood3d_prof_{split}.npz'))
    att = dict(np.load(ROOT / 'preds' / f'attach_prof_{split}.npz'))
    trees = {}
    geo_c2_idx = list(range(59)) + [62, 63, 64]
    for f in sorted((ROOT / 'cache6' / split).glob('*.npz')):
        tid = f.stem
        if SD.source_of(tid) not in ('FI', 'SE'):
            continue
        d6 = np.load(f)
        d6r = np.load(ROOT / 'cache6_rc' / split / f'{tid}.npz')
        zb = d6['zb'].astype(np.float32)
        X6 = d6['X'].astype(np.float32)
        X6r = d6r['X'].astype(np.float32)
        W_al = _align_prof(zb, w3d[f'{tid}_zb'], w3d[f'{tid}_W'].astype(np.float32))
        A_al = _align_prof(zb, att[f'{tid}_zb'], att[f'{tid}_A'].astype(np.float32))
        X_geo = np.hstack([X6[:, geo_c2_idx], X6[:, 65:], X6r[:, :59], X6r[:, 65:], W_al, A_al]).astype(np.float32)
        Z = np.sort(refs.get(tid, np.zeros(0))) if refs is not None else np.zeros(0)
        trees[tid] = dict(X=X_geo, zb=zb, H=float(d6['H']), Z=Z.astype(np.float32))
    return trees

@torch.no_grad()
def batches_gpu_1d_v17(gdata, sample_probs, bs, upper_prob, dev):
    N, Lmax, C = (gdata['N'], gdata['Lmax'], gdata['C'])
    lens = gdata['lens']
    idx = torch.multinomial(sample_probs, bs, replacement=True)
    is_se_b = gdata['is_se_dev'][idx]
    u_sc = torch.rand(bs, device=dev)
    f = torch.where(is_se_b, 0.72 + 0.46 * u_sc, torch.ones_like(u_sc))
    lens_f = lens[idx].float()
    max_lbl = torch.minimum(lens_f - 1.0, gdata['max_gt_idx'][idx] + 20.0)
    span = CROP_w17 / f
    max_s = torch.clamp(max_lbl - span, min=0.0)
    lo_up = torch.minimum(0.45 * gdata['max_gt_idx'][idx], max_s)
    r_pos = torch.rand(bs, device=dev)
    use_up = torch.rand(bs, device=dev) < upper_prob
    s0 = torch.where(use_up, lo_up + r_pos * (max_s - lo_up), r_pos * max_s)
    ar = torch.arange(CROP_w17, device=dev, dtype=torch.float32)[None, :]
    u = s0[:, None] + ar / f[:, None]
    zb = gdata['z0'][idx][:, None] + u * gdata['binw']
    valid = ((u <= lens_f[:, None] - 1.0) & (zb <= gdata['z_max_gt'][idx][:, None] + 0.08)).float()
    u_c = torch.clamp(u, min=0.0, max=float(Lmax - 1))
    i0 = torch.minimum(u_c.long(), torch.clamp(lens[idx][:, None] - 2, min=0))
    i1 = torch.clamp(i0 + 1, max=Lmax - 1)
    w_ = u_c - i0.float()
    b_idx = idx[:, None]
    X_t = gdata['X']
    xb = (X_t[b_idx, i0] * (1.0 - w_[:, :, None]) + X_t[b_idx, i1] * w_[:, :, None]).transpose(1, 2).contiguous()
    if torch.rand(1, device=dev).item() < 0.8:
        xb = xb * (1.0 + 0.04 * torch.randn(bs, C, 1, device=dev))
        xb = xb + 0.04 * torch.randn_like(xb)
    P_t = gdata['P']
    pb = (P_t[b_idx, i0] * (1.0 - w_[:, :, None]) + P_t[b_idx, i1] * w_[:, :, None]).transpose(1, 2).clone()
    pb[:, 0, :] = torch.clamp(pb[:, 0, :], 0.0, 0.68)
    pb[:, 1, :] = torch.clamp(pb[:, 1, :] * f[:, None], 0.35, 4.0)
    pb[:, 2, :] = torch.clamp(pb[:, 2, :] * f[:, None], 0.1, 1.5)
    Z_sub = gdata['Z'][idx]
    dist = torch.abs(zb[:, :, None] - Z_sub[:, None, :]) * f[:, None, None] / gdata['sig'][idx][:, None, None]
    y_tgt = torch.exp(-0.5 * dist ** 2).amax(dim=-1) * valid
    return (xb, pb, y_tgt, valid)

def train_1d_v17(arch: str, gdata, epochs: int, dev, seed: int, steps_per_epoch: int, bs: int, se_weight: float, upper_prob: float):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_se = int(gdata['is_se'].sum())
    n_fi = int((~gdata['is_se']).sum())
    w_se = se_weight / max(n_se, 1)
    w_fi = (1.0 - se_weight) / max(n_fi, 1)
    probs = torch.tensor([w_se if s else w_fi for s in gdata['is_se']], dtype=torch.float32, device=dev)
    cls = UNetAttn1D if arch == 'attn' else UNetBiGRU1D
    net = cls(in_ch=gdata['C'], pos_ch=3, width=128).to(dev)
    ema = cls(in_ch=gdata['C'], pos_ch=3, width=128).to(dev)
    ema.load_state_dict(net.state_dict())
    ema.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.0002)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0025, total_steps=epochs * steps_per_epoch, pct_start=0.1)
    for _ in range(epochs):
        net.train()
        for _ in range(steps_per_epoch):
            xb, pb, yb, vb = batches_gpu_1d_v17(gdata, probs, bs, upper_prob=upper_prob, dev=dev)
            w = (1.0 + 3.0 * (yb > 0.3).float()) * vb
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                logits = net(xb, pb)
                loss_bce = (F.binary_cross_entropy_with_logits(logits.float(), yb, reduction='none') * w).sum() / w.sum().clamp_min(1.0)
                p_m = torch.sigmoid(logits.float()) * vb
                y_m = yb.float() * vb
                loss_dice = 1.0 - (2.0 * (p_m * y_m).sum() + 0.0001) / (p_m.sum() + y_m.sum() + 0.0001)
                loss = loss_bce + 0.15 * loss_dice
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), net.parameters()):
                    pe.mul_(0.995).add_(p, alpha=0.005)
                for be, b in zip(ema.buffers(), net.buffers()):
                    be.copy_(b)
    return ema

def main_w17():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['cv'])
    ap.add_argument('--split', choices=['5f', 'grp'], default='5f')
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--steps', type=int, default=30)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--se-weight', type=float, default=0.3)
    ap.add_argument('--sigma-fi', type=float, default=0.022)
    ap.add_argument('--sigma-se', type=float, default=0.02)
    ap.add_argument('--upper-prob', type=float, default=0.25)
    ap.add_argument('--save-test', action='store_true')
    ap.add_argument('--tag', default='cnn1d_att_tm')
    a = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    (ROOT / 'preds').mkdir(exist_ok=True)
    t0 = time.time()
    b = pd.read_csv(DATA / 'train' / 'branch_references.csv')
    b['TreeID'] = b['TreeID'].astype(str)
    refs = {k: g['Z'].values for k, g in b.groupby('TreeID')}
    trees = load_1d_att_trees('train', refs)
    ids = sorted(trees)
    mu, sd = compute_norm_stats(trees, ids)
    models_spec = [('attn', 0), ('attn', 1), ('attn', 2), ('gru', 3), ('gru', 4), ('gru', 5)]
    folds_map = {f: [i for i in ids if E.grids()['fold'][i] == f] for f in range(5)} if a.split == '5f' else MV3.paired_grp_splits(ids)
    test_trees = load_1d_att_trees('test') if a.save_test else None
    te_ids_all = sorted(test_trees) if test_trees is not None else []
    ps_te = {i: np.zeros(len(test_trees[i]['zb']), dtype=np.float64) for i in te_ids_all} if test_trees is not None else None
    n_te_models = len(folds_map) * len(models_spec)
    oof = {}
    for f_k, te_ids in sorted(folds_map.items()):
        te_set = set(te_ids)
        tr_ids = [i for i in ids if i not in te_set]
        gdata = prepare_gpu_1d(trees, tr_ids, mu, sd, a.sigma_fi, a.sigma_se, dev)
        ps = {i: np.zeros(len(trees[i]['zb']), dtype=np.float32) for i in te_ids}
        for arch, s in models_spec:
            net = train_1d_v17(arch, gdata, a.epochs, dev, seed=s + 100 * f_k, steps_per_epoch=a.steps, bs=a.bs, se_weight=a.se_weight, upper_prob=a.upper_prob)
            for i in te_ids:
                ps[i] += predict_1d(net, trees[i], mu, sd, dev) / len(models_spec)
            if ps_te is not None:
                for i in te_ids_all:
                    ps_te[i] += predict_1d(net, test_trees[i], mu, sd, dev) / n_te_models
        del gdata
        torch.cuda.empty_cache()
        oof.update(ps)
        print(f'[{a.tag}] {a.split} fold {f_k + 1}/{len(folds_map)} ({len(te_ids)} te) {time.time() - t0:.1f}s', flush=True)
    out_name = f'oof_{a.tag}_grp.npz' if a.split == 'grp' and (not a.tag.endswith('_grp')) else f'oof_{a.tag}.npz'
    out_p = ROOT / 'preds' / out_name
    np.savez_compressed(out_p, **{k: v.astype(np.float32) for k, v in oof.items()})
    print(f'Saved {out_p} ({len(oof)} trees) in {time.time() - t0:.1f}s', flush=True)
    MV3.eval_solo_and_bias(oof, trees, refs)
    if ps_te is not None:
        te_p = ROOT / 'preds' / f'test_heat_{a.tag}.npz'
        np.savez_compressed(te_p, **{k: v.astype(np.float32) for k, v in ps_te.items()})
        print(f'Saved 5-fold bagged {te_p} ({len(ps_te)} trees) in {time.time() - t0:.1f}s', flush=True)


# ==========================================================================
# Stage module: whorl_1d_v18.py (w18)
# ==========================================================================

'Phase 3C (v18): Top-Masked 0%-Intensity 1D Deep Ensemble with Geodesic-Pruned & LCB Profiles (`cnn1d_geo_v18`).\n\nLoads pure 100% geometric features on 1-cm grid for TLS trees (`FI` & `SE`):\n- `cache2` geometry (`0..58`, zero intensity col 59, zero raw pos cols 60..61) + `[stem_r*10, rel, log10(n_points)/7]`\n- `cache6` 36-sector relief pooled channels (`65..78`, 14 cols)\n- `cache6_rc` re-centered stem geometry + relief (`0..58` + `65..78`, 73 cols)\n- `wood3d_prof` 2.5 cm PCA wood/linear/radial/pitch profiles (`12` cols)\n- `geo_prof_v18` geodesic-pruned 3D branch-ray bark-attachment + crown-base LCB (`cum_opp_up`, `z_rel_lcb`, `opp_ratio_max`)\n  + pruning/detour (`pruned_frac_z`, `mean_detour_z`) + `upper_norm_wood` (`24` cols)\n\nTrains 2 diverse backbones (`UNetAttn1D` + `UNetBiGRU1D`, 3 seeds each = 6 models) with\ntop-masked BCE + 0.15 Masked Soft-Dice loss, zero Z-scale blur on FI, balanced `se_weight=0.38`.\n\nUsage:\n  e:\\coda\\.venv\\Scripts\\python.exe src/whorl_1d_v18.py cv --split 5f --save-test --tag cnn1d_geo_v18 --epochs 50\n  e:\\coda\\.venv\\Scripts\\python.exe src/whorl_1d_v18.py cv --split grp --tag cnn1d_geo_v18 --epochs 50\n'

os.environ['PYTHONWARNINGS'] = 'ignore'

torch.backends.cudnn.benchmark = False

def load_1d_geo_trees(split: str, refs=None):
    w3d = dict(np.load(ROOT / 'preds' / f'wood3d_prof_{split}.npz'))
    gprof = dict(np.load(ROOT / 'preds' / f'geo_prof_v18_{split}.npz'))
    trees = {}
    geo_c2_idx = list(range(59)) + [62, 63, 64]
    for f in sorted((ROOT / 'cache6' / split).glob('*.npz')):
        tid = f.stem
        if SD.source_of(tid) not in ('FI', 'SE'):
            continue
        d6 = np.load(f)
        d6r = np.load(ROOT / 'cache6_rc' / split / f'{tid}.npz')
        zb = d6['zb'].astype(np.float32)
        X6 = d6['X'].astype(np.float32)
        X6r = d6r['X'].astype(np.float32)
        W_al = _align_prof(zb, w3d[f'{tid}_zb'], w3d[f'{tid}_W'].astype(np.float32))
        G_al = _align_prof(zb, gprof[f'{tid}_zb'], gprof[f'{tid}_G'].astype(np.float32))
        X_geo = np.hstack([X6[:, geo_c2_idx], X6[:, 65:], X6r[:, :59], X6r[:, 65:], W_al, G_al]).astype(np.float32)
        Z = np.sort(refs.get(tid, np.zeros(0))) if refs is not None else np.zeros(0)
        trees[tid] = dict(X=X_geo, zb=zb, H=float(d6['H']), Z=Z.astype(np.float32))
    return trees

def main_w18():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['cv'])
    ap.add_argument('--split', choices=['5f', 'grp'], default='5f')
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--steps', type=int, default=30)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--se-weight', type=float, default=0.38)
    ap.add_argument('--sigma-fi', type=float, default=0.022)
    ap.add_argument('--sigma-se', type=float, default=0.02)
    ap.add_argument('--upper-prob', type=float, default=0.28)
    ap.add_argument('--save-test', action='store_true')
    ap.add_argument('--tag', default='cnn1d_geo_v18')
    a = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    (ROOT / 'preds').mkdir(exist_ok=True)
    t0 = time.time()
    b = pd.read_csv(DATA / 'train' / 'branch_references.csv')
    b['TreeID'] = b['TreeID'].astype(str)
    refs = {k: g['Z'].values for k, g in b.groupby('TreeID')}
    trees = load_1d_geo_trees('train', refs)
    ids = sorted(trees)
    mu, sd = compute_norm_stats(trees, ids)
    models_spec = [('attn', 0), ('attn', 1), ('attn', 2), ('gru', 3), ('gru', 4), ('gru', 5)]
    folds_map = {f: [i for i in ids if E.grids()['fold'][i] == f] for f in range(5)} if a.split == '5f' else MV3.paired_grp_splits(ids)
    test_trees = load_1d_geo_trees('test') if a.save_test else None
    te_ids_all = sorted(test_trees) if test_trees is not None else []
    ps_te = {i: np.zeros(len(test_trees[i]['zb']), dtype=np.float64) for i in te_ids_all} if test_trees is not None else None
    n_te_models = len(folds_map) * len(models_spec)
    oof = {}
    for f_k, te_ids in sorted(folds_map.items()):
        te_set = set(te_ids)
        tr_ids = [i for i in ids if i not in te_set]
        gdata = prepare_gpu_1d(trees, tr_ids, mu, sd, a.sigma_fi, a.sigma_se, dev)
        ps = {i: np.zeros(len(trees[i]['zb']), dtype=np.float32) for i in te_ids}
        for arch, s in models_spec:
            net = train_1d_v17(arch, gdata, a.epochs, dev, seed=s + 100 * f_k, steps_per_epoch=a.steps, bs=a.bs, se_weight=a.se_weight, upper_prob=a.upper_prob)
            for i in te_ids:
                ps[i] += predict_1d(net, trees[i], mu, sd, dev) / len(models_spec)
            if ps_te is not None:
                for i in te_ids_all:
                    ps_te[i] += predict_1d(net, test_trees[i], mu, sd, dev) / n_te_models
        del gdata
        torch.cuda.empty_cache()
        oof.update(ps)
        print(f'[{a.tag}] {a.split} fold {f_k + 1}/{len(folds_map)} ({len(te_ids)} te) {time.time() - t0:.1f}s', flush=True)
    out_name = f'oof_{a.tag}_grp.npz' if a.split == 'grp' and (not a.tag.endswith('_grp')) else f'oof_{a.tag}.npz'
    out_p = ROOT / 'preds' / out_name
    np.savez_compressed(out_p, **{k: v.astype(np.float32) for k, v in oof.items()})
    print(f'Saved {out_p} ({len(oof)} trees) in {time.time() - t0:.1f}s', flush=True)
    MV3.eval_solo_and_bias(oof, trees, refs)
    if ps_te is not None:
        te_p = ROOT / 'preds' / f'test_heat_{a.tag}.npz'
        np.savez_compressed(te_p, **{k: v.astype(np.float32) for k, v in ps_te.items()})
        print(f'Saved 5-fold bagged {te_p} ({len(ps_te)} trees) in {time.time() - t0:.1f}s', flush=True)

W16 = SimpleNamespace(CROP=CROP_w16, Res1D=Res1D, UNetAttn1D=UNetAttn1D, UNetBiGRU1D=UNetBiGRU1D, batches_gpu_1d=batches_gpu_1d, compute_norm_stats=compute_norm_stats, load_1d_trees=load_1d_trees, main=main_w16, pos1d_capped=pos1d_capped, predict_1d=predict_1d, prepare_gpu_1d=prepare_gpu_1d, train_1d=train_1d)
W17 = SimpleNamespace(CROP=CROP_w17, _align_prof=_align_prof, batches_gpu_1d_v17=batches_gpu_1d_v17, load_1d_att_trees=load_1d_att_trees, main=main_w17, train_1d_v17=train_1d_v17)
W18 = SimpleNamespace(load_1d_geo_trees=load_1d_geo_trees, main=main_w18)

if __name__ == "__main__":
    if "--stage" not in sys.argv and ("-h" in sys.argv or "--help" in sys.argv):
        print("usage:", Path(sys.argv[0]).name, "--stage {v16,v17,v18} [stage args...]")
        raise SystemExit(0)
    _ap = argparse.ArgumentParser(add_help=False)
    _ap.add_argument("--stage", choices=["v16", "v17", "v18"], required=True)
    _a, _rest = _ap.parse_known_args()
    sys.argv = [sys.argv[0], *_rest]
    if _a.stage == "v16":
        main_w16()
    elif _a.stage == "v17":
        main_w17()
    elif _a.stage == "v18":
        main_w18()
