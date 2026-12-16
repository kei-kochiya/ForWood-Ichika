"""1D whorl CNN/ConvNeXt base trainer (`whorl_cnn` unprefixed for globals/core) + `whorl_no`."""
import os
os.environ["PYTHONWARNINGS"] = "ignore"

import argparse
import itertools
import json
import re
import sys
import time
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
from core import E, EN, F2, S, V, src_of


# ==========================================================================
# Stage module: whorl_cnn.py (cnn)
# ==========================================================================

'Whorl detection on the 2-cm height grid with a dilated 1-D CNN (heatmap regression) + peak picking.\n\nusage: python src/whorl_cnn.py cv [--epochs 60] [--tag v1]      5-fold grouped CV, out-of-fold F1 at +-5 cm (and 3/10/20 cm)\n       python src/whorl_cnn.py fit [--epochs 60] [--tag v1]     train on all trees, predict test -> preds/whorls_<tag>.csv\n'

SIGMA = 0.03

CROP = 512

CACHE = 'cache'

DISTS = (4, 5, 6, 7, 8, 10)

SRC_ONEHOT = False

ARCH = 'cnn'

EMA = 0.0

STRETCH = 0.0

EXTRA = False

DROP = 0.0

WD = 0.0001

RMAP = False

AZ_ROT = False

BALANCED = False

NO_JIT = 0.0

NS_R, NB_R = (36, 3)

def _src(tid):
    import re
    if re.fullmatch('\\d+', tid):
        return 0
    if re.fullmatch('plot\\d+_tree\\d+', tid):
        return 2
    return 1

def load(split):
    trees = {}
    for f in sorted((ROOT / CACHE / split).glob('*.npz')):
        d = np.load(f)
        X = d['X']
        if SRC_ONEHOT:
            oh = np.zeros((len(X), 3), np.float32)
            oh[:, _src(f.stem)] = 1.0
            X = np.hstack([X, oh])
        if EXTRA:
            zb = d['zb']
            H = max(float(d['H']), 1.0)
            zc = float(d['z_crown']) if np.isfinite(d['z_crown']) else H
            X = np.hstack([X, np.column_stack([(zb - zc) / H, (zb - zc) / 5.0, np.clip((H - zb) / H, 0, 1)]).astype(np.float32)])
        if RMAP:
            X = np.hstack([X, np.log1p(d['R'].astype(np.float32) * 10).reshape(len(X), NS_R * NB_R)])
        trees[f.stem] = dict(zb=d['zb'], X=X, H=float(d['H']), n=int(d['n_points']))
    return trees

def targets(trees, refs):
    for tid, t in trees.items():
        Z = refs.get(tid, np.zeros(0))
        y = np.zeros(len(t['zb']), np.float32)
        for z in Z:
            y = np.maximum(y, np.exp(-0.5 * ((t['zb'] - z) / SIGMA) ** 2))
        t['y'] = y.astype(np.float32)
        t['Z'] = np.sort(Z)

DIL = None

class Block(nn.Module):

    def __init__(self, w, d):
        super().__init__()
        self.c1 = nn.Conv1d(w, w, 3, padding=d, dilation=d)
        self.n1 = nn.GroupNorm(8, w)
        self.c2 = nn.Conv1d(w, w, 3, padding=d, dilation=d)
        self.n2 = nn.GroupNorm(8, w)
        self.drop = nn.Dropout1d(DROP) if DROP > 0 else nn.Identity()

    def forward(self, x):
        h = self.drop(torch.nn.functional.gelu(self.n1(self.c1(x))))
        h = self.n2(self.c2(h))
        return torch.nn.functional.gelu(x + h)

class CircConv2d(nn.Module):
    """conv over (height, azimuth): zero padding along height, circular padding along azimuth"""

    def __init__(self, ci, co, kz, ka, dz=1):
        super().__init__()
        self.pa = ka // 2
        self.c = nn.Conv2d(ci, co, (kz, ka), padding=(dz * (kz // 2), 0), dilation=(dz, 1))
        self.n = nn.GroupNorm(4, co)

    def forward(self, x):
        if self.pa:
            x = torch.cat([x[..., -self.pa:], x, x[..., :self.pa]], -1)
        return torch.nn.functional.gelu(self.n(self.c(x)))

class ConvNeXtBlock(nn.Module):

    def __init__(self, w, k=9, dil=1):
        super().__init__()
        self.dw = nn.Conv1d(w, w, k, padding=dil * (k // 2), dilation=dil, groups=w)
        self.gn = nn.GroupNorm(8, w)
        self.pw1 = nn.Conv1d(w, 2 * w, 1)
        self.se1 = nn.Conv1d(2 * w, max(8, w // 2), 1)
        self.se2 = nn.Conv1d(max(8, w // 2), 2 * w, 1)
        self.pw2 = nn.Conv1d(2 * w, w, 1)
        self.drop = nn.Dropout(DROP) if DROP > 0 else nn.Identity()

    def forward(self, x):
        h = self.gn(self.dw(x))
        h = torch.nn.functional.gelu(self.pw1(h))
        s = torch.sigmoid(self.se2(torch.nn.functional.gelu(self.se1(h.mean(-1, keepdim=True)))))
        h = self.pw2(h * s)
        return x + self.drop(h)

class Net(nn.Module):

    def __init__(self, c, w=64, dil=(1, 2, 4, 8, 16, 1, 2, 4)):
        dil = DIL if DIL else dil
        super().__init__()
        self.c1 = c - NS_R * NB_R if RMAP else c
        self.r2d = None
        if RMAP:
            self.r2d = nn.Sequential(CircConv2d(NB_R, 16, 5, 3), CircConv2d(16, 16, 5, 3, 2), CircConv2d(16, 16, 5, 3, 4))
            c = self.c1 + 32
        self.inp = nn.Conv1d(c, w, 5, padding=2)
        if ARCH == 'convnext_unet':
            self.blocks = nn.Sequential(*[ConvNeXtBlock(w, k=9, dil=d) for d in (1, 2, 4, 8, 16, 1, 2, 4)])
        else:
            self.blocks = nn.Sequential(*[Block(w, d) for d in dil])
        self.out = nn.Conv1d(w, 1, 1)
        self.gru = nn.GRU(w, w // 2, batch_first=True, bidirectional=True) if ARCH in ('gru', 'unet_gru') else None
        if self.gru is not None:
            self.gn = nn.GroupNorm(8, w)
        self.unet_down = None
        if ARCH in ('unet', 'unet_gru', 'unet_attn', 'convnext_unet'):
            self.d1 = nn.Conv1d(w, w, 4, stride=2, padding=1)
            self.b1 = nn.Sequential(ConvNeXtBlock(w, 9, 1), ConvNeXtBlock(w, 9, 2)) if ARCH == 'convnext_unet' else nn.Sequential(Block(w, 1), Block(w, 2))
            self.d2 = nn.Conv1d(w, w, 4, stride=2, padding=1)
            self.b2 = nn.Sequential(ConvNeXtBlock(w, 9, 1), ConvNeXtBlock(w, 9, 2), ConvNeXtBlock(w, 9, 4)) if ARCH == 'convnext_unet' else nn.Sequential(Block(w, 1), Block(w, 2), Block(w, 4))
            self.u2 = nn.ConvTranspose1d(w, w, 4, stride=2, padding=1)
            self.m2 = nn.Conv1d(2 * w, w, 3, padding=1)
            self.u1 = nn.ConvTranspose1d(w, w, 4, stride=2, padding=1)
            self.m1 = nn.Conv1d(2 * w, w, 3, padding=1)
        self.attn = None
        if ARCH in ('attn', 'unet_attn', 'convnext_unet'):
            self.an1 = nn.LayerNorm(w)
            self.attn = nn.MultiheadAttention(w, num_heads=4, dropout=0.1, batch_first=True)
            self.ffn = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 2 * w), nn.GELU(), nn.Linear(2 * w, w))

    def forward(self, x):
        if self.r2d is not None:
            B, _, L = x.shape
            r = x[:, self.c1:].reshape(B, NS_R, NB_R, L).permute(0, 2, 3, 1)
            h2 = self.r2d(r.contiguous())
            x = torch.cat([x[:, :self.c1], h2.amax(3), h2.mean(3)], 1)
        h0 = self.inp(x)
        h = self.blocks(h0)
        if ARCH in ('unet', 'unet_gru', 'unet_attn', 'convnext_unet'):
            s1 = self.b1(torch.nn.functional.gelu(self.d1(h)))
            s2 = self.b2(torch.nn.functional.gelu(self.d2(s1)))
            if self.attn is not None and ARCH in ('unet_attn', 'convnext_unet'):
                ht = s2.transpose(1, 2)
                ht_n = self.an1(ht)
                a, _ = self.attn(ht_n, ht_n, ht_n, need_weights=False)
                ht = ht + a
                ht = ht + self.ffn(ht)
                s2 = ht.transpose(1, 2)
            u2 = self.u2(s2)
            if u2.shape[-1] != s1.shape[-1]:
                u2 = torch.nn.functional.interpolate(u2, size=s1.shape[-1], mode='linear', align_corners=False)
            u2 = torch.nn.functional.gelu(self.m2(torch.cat([u2, s1], 1)))
            u1 = self.u1(u2)
            if u1.shape[-1] != h.shape[-1]:
                u1 = torch.nn.functional.interpolate(u1, size=h.shape[-1], mode='linear', align_corners=False)
            h = h + torch.nn.functional.gelu(self.m1(torch.cat([u1, h], 1)))
        if self.gru is not None:
            g, _ = self.gru(h.transpose(1, 2))
            h = torch.nn.functional.gelu(h + self.gn(g.transpose(1, 2)))
        if self.attn is not None and ARCH == 'attn':
            ht = h.transpose(1, 2)
            ht_n = self.an1(ht)
            a, _ = self.attn(ht_n, ht_n, ht_n, need_weights=False)
            ht = ht + a
            ht = ht + self.ffn(ht)
            h = ht.transpose(1, 2)
        return self.out(h).squeeze(1)

def prepare_gpu_data(trees, ids, mu, sd, dev):
    N = len(ids)
    C = len(mu)
    lens_np = np.array([len(trees[i]['zb']) for i in ids], dtype=np.int64)
    Lmax = max(int(lens_np.max()), CROP)
    X_pad = np.zeros((N, Lmax, C), dtype=np.float32)
    y_pad = np.zeros((N, Lmax), dtype=np.float32)
    z0_np = np.zeros(N, dtype=np.float32)
    src_np = np.array([_src(i) for i in ids], dtype=np.int64)
    max_z = max((len(trees[i]['Z']) for i in ids), default=1)
    max_z = max(max_z, 1)
    Z_pad = np.full((N, max_z), 1000000.0, dtype=np.float32)
    binw = float(trees[ids[0]]['zb'][1] - trees[ids[0]]['zb'][0])
    for k, tid in enumerate(ids):
        t = trees[tid]
        n = len(t['zb'])
        X_pad[k, :n] = (t['X'] - mu) / sd
        y_pad[k, :n] = t['y']
        z0_np[k] = float(t['zb'][0])
        if len(t['Z']):
            Z_pad[k, :len(t['Z'])] = t['Z']
    probs = None
    if BALANCED:
        counts = np.bincount(src_np, minlength=3).astype(np.float64)
        w = 1.0 / np.maximum(counts[src_np], 1.0)
        probs = torch.from_numpy((w / w.sum()).astype(np.float32)).to(dev)
    return dict(X=torch.from_numpy(X_pad).to(dev), y=torch.from_numpy(y_pad).to(dev), lens=torch.from_numpy(lens_np).to(dev), Z=torch.from_numpy(Z_pad).to(dev), z0=torch.from_numpy(z0_np).to(dev), probs=probs, binw=binw, Lmax=Lmax, N=N, C=C)

@torch.no_grad()
def batches_gpu(gdata, dev, bs=16):
    N, C, Lmax = (gdata['N'], gdata['C'], gdata['Lmax'])
    lens = gdata['lens']
    if gdata['probs'] is not None:
        idx = torch.multinomial(gdata['probs'], bs, replacement=True)
    else:
        idx = torch.randint(0, N, (bs,), device=dev)
    if STRETCH > 0:
        f = 1.0 + STRETCH * (2.0 * torch.rand(bs, device=dev) - 1.0)
        span = CROP / f
        max_s = torch.clamp(lens[idx].float() - 1.0 - span, min=0.0)
        s0 = torch.rand(bs, device=dev) * max_s
        ar = torch.arange(CROP, device=dev, dtype=torch.float32)[None, :]
        u = s0[:, None] + ar / f[:, None]
        valid = u <= lens[idx].float()[:, None] - 1.0
        u_c = torch.clamp(u, min=0.0, max=float(Lmax - 1))
        i0 = torch.minimum(u_c.long(), torch.clamp(lens[idx][:, None] - 2, min=0))
        i1 = torch.clamp(i0 + 1, max=Lmax - 1)
        w_ = (u_c - i0.float()).unsqueeze(-1)
        idx_exp = idx[:, None]
        xb = (gdata['X'][idx_exp, i0] * (1.0 - w_) + gdata['X'][idx_exp, i1] * w_) * valid.unsqueeze(-1)
        xb = xb.permute(0, 2, 1).contiguous()
        binw = gdata['binw']
        zc = (gdata['Z'][idx] - gdata['z0'][idx, None]) / binw
        jz = (zc - s0[:, None]) * f[:, None]
        jj = ar.unsqueeze(-1)
        yb = torch.exp(-0.5 * ((jj - jz[:, None, :]) * binw / SIGMA) ** 2).amax(dim=2) * valid.float()
    else:
        max_s = torch.clamp(lens[idx] - CROP, min=0)
        s = (torch.rand(bs, device=dev) * (max_s.float() + 1.0)).long()
        pos = s[:, None] + torch.arange(CROP, device=dev)[None, :]
        valid = pos < lens[idx, None]
        pos_c = torch.clamp(pos, max=Lmax - 1)
        xb = (gdata['X'][idx[:, None], pos_c] * valid.unsqueeze(-1)).permute(0, 2, 1).contiguous()
        yb = gdata['y'][idx[:, None], pos_c] * valid.float()
    if AZ_ROT and RMAP:
        c1 = C - NS_R * NB_R
        r = xb[:, c1:].reshape(bs, NS_R, NB_R, CROP)
        shift = torch.randint(0, NS_R, (bs,), device=dev)
        ar_s = (torch.arange(NS_R, device=dev)[None, :] - shift[:, None]) % NS_R
        r = r[torch.arange(bs, device=dev)[:, None], ar_s]
        xb = torch.cat([xb[:, :c1], r.reshape(bs, NS_R * NB_R, CROP)], dim=1)
    xb = xb * (1.0 + 0.05 * torch.randn(bs, C, 1, device=dev))
    return (xb, yb)

def train(trees, ids, mu, sd, epochs, dev, seed=0, steps_per_epoch=40, width=64, bs=16):
    torch.manual_seed(seed)
    if dev.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    gdata = prepare_gpu_data(trees, ids, mu, sd, dev)
    net = Net(len(mu), w=width).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=WD)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.002, total_steps=epochs * steps_per_epoch)
    ema = [q.detach().clone() for q in net.parameters()] if EMA > 0 else None
    step = 0
    use_amp = dev.type == 'cuda'
    for ep in range(epochs):
        net.train()
        for _ in range(steps_per_epoch):
            xb, yb = batches_gpu(gdata, dev, bs=bs)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                logit = net(xb)
            w = 1.0 + 4.0 * (yb > 0.3).float()
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(logit.float(), yb, reduction='none') * w).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if ema is not None:
                dec = min(EMA, (1 + step) / (10 + step))
                with torch.no_grad():
                    for e_, q in zip(ema, net.parameters()):
                        e_.mul_(dec).add_(q.detach(), alpha=1 - dec)
    if ema is not None:
        with torch.no_grad():
            for e_, q in zip(ema, net.parameters()):
                q.copy_(e_)
    return net

TTA = ()

@torch.no_grad()
def predict(net, t, mu, sd, dev):
    net.eval()
    if TTA:
        n = len(t['zb'])
        out = np.zeros(n)
        for f in TTA:
            m = int(round((n - 1) * f)) + 1
            u = np.arange(m) / f
            i0 = np.minimum(u.astype(int), n - 2)
            w_ = (u - i0)[:, None]
            Xs = t['X'][i0] * (1 - w_) + t['X'][i0 + 1] * w_
            X = torch.from_numpy(np.ascontiguousarray(((Xs - mu) / sd).T[None]).astype(np.float32)).to(dev)
            ps = torch.sigmoid(net(X)).cpu().numpy()[0]
            out += np.interp(np.arange(n) * f, np.arange(m), ps) / len(TTA)
        return out.astype(np.float32)
    X = torch.from_numpy(np.ascontiguousarray(((t['X'] - mu) / sd).T[None]).astype(np.float32)).to(dev)
    return torch.sigmoid(net(X)).cpu().numpy()[0]

def peaks(p, zb, thr, dist_bins):
    k, _ = find_peaks(p, height=thr, distance=dist_bins)
    z = []
    for i in k:
        if 0 < i < len(p) - 1:
            a, b, c = (p[i - 1], p[i], p[i + 1])
            den = a - 2 * b + c
            off = 0.5 * (a - c) / den if abs(den) > 1e-09 else 0.0
            z.append(zb[i] + np.clip(off, -0.5, 0.5) * (zb[1] - zb[0]))
        else:
            z.append(zb[i])
    return np.array(z)

def match(pred, ref, tol):
    """Greedy one-to-one matching by increasing distance within tol; returns TP, FP, FN, abs errors."""
    if len(pred) == 0 or len(ref) == 0:
        return (0, len(pred), len(ref), [])
    D = np.abs(pred[:, None] - ref[None, :])
    pairs = np.argwhere(D <= tol)
    order = np.argsort(D[pairs[:, 0], pairs[:, 1]])
    used_p, used_r, err = (set(), set(), [])
    for i in order:
        a, b = pairs[i]
        if a in used_p or b in used_r:
            continue
        used_p.add(a)
        used_r.add(b)
        err.append(D[a, b])
    tp = len(used_p)
    return (tp, len(pred) - tp, len(ref) - tp, err)

def evaluate(oof, trees, thr, dist_bins, tol=0.05, by=None):
    agg = {}
    for tid, p in oof.items():
        key = by(tid) if by else 'all'
        z = peaks(p, trees[tid]['zb'], thr, dist_bins)
        tp, fp, fn, err = match(z, trees[tid]['Z'], tol)
        a = agg.setdefault(key, [0, 0, 0, []])
        a[0] += tp
        a[1] += fp
        a[2] += fn
        a[3] += err
    out = {}
    for k, (tp, fp, fn, err) in agg.items():
        P = tp / max(tp + fp, 1)
        R = tp / max(tp + fn, 1)
        out[k] = dict(F1=2 * P * R / max(P + R, 1e-09), P=P, R=R, mae=float(np.mean(err)) if err else np.nan)
    return out

def folds_for(ids, src, k=5):
    f = {}
    for s in sorted(set(src.values())):
        members = sorted([i for i in ids if src[i] == s], key=lambda x: zlib.crc32(x.encode()))
        for j, m in enumerate(members):
            f[m] = j % k
    return f

def main_cnn():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['cv', 'fit'])
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--tag', default='v1')
    ap.add_argument('--seeds', type=int, default=1)
    ap.add_argument('--cache', default='cache')
    ap.add_argument('--width', type=int, default=64)
    ap.add_argument('--src-onehot', action='store_true')
    ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--arch', default='cnn')
    ap.add_argument('--ema', type=float, default=0.0)
    ap.add_argument('--stretch', type=float, default=0.0)
    ap.add_argument('--sigma', type=float, default=0.03)
    ap.add_argument('--extra', action='store_true')
    ap.add_argument('--dropout', type=float, default=0.0)
    ap.add_argument('--wd', type=float, default=0.0001)
    ap.add_argument('--tta', default='')
    ap.add_argument('--rmap', action='store_true')
    ap.add_argument('--az-rot', action='store_true')
    ap.add_argument('--balanced', action='store_true')
    ap.add_argument('--steps', type=int, default=40)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--labels', default=str(DATA / 'train/branch_references.csv'))
    a = ap.parse_args()
    global CACHE, CROP, DIL, DISTS, SRC_ONEHOT, ARCH, EMA, STRETCH, SIGMA, EXTRA, DROP, WD, TTA, RMAP, AZ_ROT, BALANCED
    RMAP = a.rmap
    AZ_ROT = a.az_rot
    BALANCED = a.balanced
    TTA = tuple((float(x) for x in a.tta.split(','))) if a.tta else ()
    SRC_ONEHOT = a.src_onehot
    ARCH = a.arch
    EMA = a.ema
    STRETCH = a.stretch
    SIGMA = a.sigma
    EXTRA = a.extra
    DROP = a.dropout
    WD = a.wd
    CACHE = a.cache
    _zb = np.load(next((ROOT / a.cache / 'train').glob('*.npz')))['zb']
    binw = round(float(_zb[1] - _zb[0]), 3)
    CROP = int(round(10.24 / binw / 2)) * 2 if binw == 0.01 else 512
    DIL = (1, 2, 4, 8, 16, 32, 1, 2, 4, 8) if binw == 0.01 else None
    DISTS = sorted({max(2, int(round(m / binw))) for m in (0.06, 0.08, 0.1, 0.12, 0.14, 0.16, 0.2)})
    dev = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    torch.set_num_threads(4)
    b = pd.read_csv(a.labels)
    b['TreeID'] = b.TreeID.astype(str)
    refs = {k: g.Z.values for k, g in b.groupby('TreeID')}
    src = dict(zip(b.TreeID, b.source))
    trees = load('train')
    targets(trees, refs)
    ids = sorted(trees)
    allX = np.concatenate([trees[i]['X'] for i in ids])
    mu = allX.mean(0).astype(np.float32)
    sd = (allX.std(0) + 1e-06).astype(np.float32)
    if AZ_ROT and RMAP:
        c1 = len(mu) - NS_R * NB_R
        mu[c1:] = np.tile(mu[c1:].reshape(NS_R, NB_R).mean(0), NS_R)
        sd[c1:] = np.tile(sd[c1:].reshape(NS_R, NB_R).mean(0), NS_R)
    (ROOT / 'preds').mkdir(exist_ok=True)
    if a.mode == 'cv':
        fold = folds_for(ids, src)
        oof = {}
        t0 = time.time()
        per_seed = {}
        plain = {}
        for k in range(5):
            tr = [i for i in ids if fold[i] != k]
            te = [i for i in ids if fold[i] == k]
            ps = {i: 0 for i in te}
            for s in range(a.seed0, a.seed0 + a.seeds):
                net = train(trees, tr, mu, sd, a.epochs, dev, seed=s, steps_per_epoch=a.steps, width=a.width, bs=a.bs)
                for i in te:
                    q = predict(net, trees[i], mu, sd, dev)
                    ps[i] = ps[i] + q / a.seeds
                    per_seed.setdefault(s, {})[i] = q.astype(np.float32)
                    if TTA:
                        global_tta = TTA
                        globals()['TTA'] = ()
                        q0 = predict(net, trees[i], mu, sd, dev)
                        globals()['TTA'] = global_tta
                        plain.setdefault(s, {})[i] = q0.astype(np.float32)
            oof.update(ps)
            print(f'fold {k} done {time.time() - t0:.0f}s', flush=True)
        np.savez_compressed(ROOT / 'preds' / f'oof_{a.tag}.npz', **oof)
        for s, d_ in per_seed.items():
            np.savez_compressed(ROOT / 'preds' / f'oof_{a.tag}_s{s}.npz', **d_)
        for s, d_ in plain.items():
            np.savez_compressed(ROOT / 'preds' / f'oof_{a.tag}plain_s{s}.npz', **d_)
        best = None
        for thr in (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6):
            for dist in DISTS:
                r = evaluate(oof, trees, thr, dist)['all']
                if best is None or r['F1'] > best[0]['F1']:
                    best = (r, thr, dist)
        r, thr, dist = best
        print(f"BEST oof F1@5cm {r['F1']:.4f} (P {r['P']:.3f} R {r['R']:.3f} mae {r['mae']:.4f}) thr {thr} dist {dist}")
        for tol in (0.03, 0.05, 0.1, 0.2):
            print(f"  tol {tol:.2f}: F1 {evaluate(oof, trees, thr, dist, tol)['all']['F1']:.4f}")
        bys = evaluate(oof, trees, thr, dist, by=lambda t: src[t])
        print('  by source:', {k: round(v['F1'], 4) for k, v in bys.items()})
        json.dump(dict(F1=r['F1'], P=r['P'], R=r['R'], thr=thr, dist=dist, epochs=a.epochs, seeds=a.seeds, by_source={k: v['F1'] for k, v in bys.items()}), open(ROOT / 'preds' / f'cv_{a.tag}.json', 'w'), indent=1)
    else:
        cj = ROOT / 'preds' / f'cv_{a.tag}.json'
        cfg = json.load(open(cj)) if cj.exists() else dict(thr=0.3, dist=8)
        test = load('test')
        ps = {i: 0 for i in test}
        for s in range(a.seed0, a.seed0 + a.seeds):
            net = train(trees, ids, mu, sd, a.epochs, dev, seed=s, steps_per_epoch=a.steps, width=a.width, bs=a.bs)
            for i in test:
                ps[i] = ps[i] + predict(net, test[i], mu, sd, dev) / a.seeds
        np.savez_compressed(ROOT / 'preds' / f'test_heat_{a.tag}.npz', **{k: np.asarray(v, np.float32) for k, v in ps.items()})
        rows = []
        for tid, p in ps.items():
            z = np.sort(peaks(p, test[tid]['zb'], cfg['thr'], cfg['dist']))
            rows += [(tid, round(float(v), 4), j + 1) for j, v in enumerate(z)]
        pd.DataFrame(rows, columns=['TreeID', 'Z', 'whorl_number']).to_csv(ROOT / 'preds' / f'whorls_{a.tag}.csv', index=False)
        print('test trees', len(ps), 'whorls', len(rows))


# ==========================================================================
# Stage module: whorl_no.py (no)
# ==========================================================================

'Dedicated NO (Norway spruce UAV-LS) whorl heatmap detector using cache_no (LAS classes 4/5/6 + cone focusing).\n\nUses the exact same 5-fold split as evalcv/compare_board/eval_no (zero leakage when fusing or ensembling with v5).\nusage:\n  python src/whorl_no.py cv   --tag no_ug1 --arch unet_gru --epochs 60 --seeds 3\n  python src/whorl_no.py fit  --tag no_ug1 --arch unet_gru --epochs 60 --seeds 3\n  python src/whorl_no.py both --tag no_ug1 --arch unet_gru --epochs 60 --seeds 3\n'

NS_R, NB_R = (36, 6)

BASE_TAGS = ('n2', 'nrm2', 'gru1', 'd2rm', 'unet2', 'unet_attn1')

class Block_no(nn.Module):

    def __init__(self, w, d, drop=0.2):
        super().__init__()
        self.c1 = nn.Conv1d(w, w, 3, padding=d, dilation=d)
        self.n1 = nn.GroupNorm(8, w)
        self.c2 = nn.Conv1d(w, w, 3, padding=d, dilation=d)
        self.n2 = nn.GroupNorm(8, w)
        self.drop = nn.Dropout1d(drop) if drop > 0 else nn.Identity()

    def forward(self, x):
        h = self.drop(torch.nn.functional.gelu(self.n1(self.c1(x))))
        h = self.n2(self.c2(h))
        return torch.nn.functional.gelu(x + h)

class CircConv2d_no(nn.Module):

    def __init__(self, ci, co, kz, ka, dz=1):
        super().__init__()
        self.pa = ka // 2
        self.c = nn.Conv2d(ci, co, (kz, ka), padding=(dz * (kz // 2), 0), dilation=(dz, 1))
        self.n = nn.GroupNorm(4, co)

    def forward(self, x):
        if self.pa:
            x = torch.cat([x[..., -self.pa:], x, x[..., :self.pa]], -1)
        return torch.nn.functional.gelu(self.n(self.c(x)))

class ConvNeXtBlock_no(nn.Module):

    def __init__(self, w, k=9, dil=1, drop=0.2):
        super().__init__()
        self.dw = nn.Conv1d(w, w, k, padding=dil * (k // 2), dilation=dil, groups=w)
        self.gn = nn.GroupNorm(8, w)
        self.pw1 = nn.Conv1d(w, 2 * w, 1)
        self.pw2 = nn.Conv1d(2 * w, w, 1)
        self.drop = nn.Dropout1d(drop) if drop > 0 else nn.Identity()

    def forward(self, x):
        h = self.pw2(torch.nn.functional.gelu(self.pw1(self.gn(self.dw(x)))))
        return x + self.drop(h)

class NoNet(nn.Module):

    def __init__(self, c_total, arch='unet_gru', w=48, drop=0.2, use_rmap=True):
        super().__init__()
        self.arch = arch
        self.use_rmap = use_rmap
        self.c1 = c_total - NS_R * NB_R if use_rmap else c_total
        c_in = self.c1
        if use_rmap:
            self.r2d = nn.Sequential(CircConv2d_no(NB_R, 16, 5, 3, 1), CircConv2d_no(16, 16, 5, 3, 2), CircConv2d_no(16, 16, 5, 3, 4))
            c_in += 32
        else:
            self.r2d = None
        self.inp = nn.Conv1d(c_in, w, 5, padding=2)
        dils = (1, 2, 4, 8, 16, 32, 1, 2, 4, 8)
        if arch == 'convnext_unet':
            self.blocks = nn.Sequential(*[ConvNeXtBlock_no(w, k=9, dil=d, drop=drop) for d in (1, 2, 4, 8, 16, 1, 2, 4)])
        else:
            self.blocks = nn.Sequential(*[Block_no(w, d, drop=drop) for d in dils])
        self.has_unet = arch in ('unet', 'unet_gru', 'unet_attn', 'convnext_unet')
        if self.has_unet:
            self.d1 = nn.Conv1d(w, w, 4, stride=2, padding=1)
            self.b1 = nn.Sequential(Block_no(w, 1, drop), Block_no(w, 2, drop))
            self.d2 = nn.Conv1d(w, w, 4, stride=2, padding=1)
            self.b2 = nn.Sequential(Block_no(w, 1, drop), Block_no(w, 2, drop), Block_no(w, 4, drop))
            self.u2 = nn.ConvTranspose1d(w, w, 4, stride=2, padding=1)
            self.m2 = nn.Conv1d(2 * w, w, 3, padding=1)
            self.u1 = nn.ConvTranspose1d(w, w, 4, stride=2, padding=1)
            self.m1 = nn.Conv1d(2 * w, w, 3, padding=1)
        self.gru = nn.GRU(w, w // 2, batch_first=True, bidirectional=True) if arch in ('gru', 'unet_gru') else None
        if self.gru is not None:
            self.gn = nn.GroupNorm(8, w)
        self.attn = None
        if arch in ('unet_attn', 'convnext_unet'):
            self.an1 = nn.LayerNorm(w)
            self.attn = nn.MultiheadAttention(w, num_heads=4, dropout=drop, batch_first=True)
            self.ffn = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 2 * w), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * w, w))
        self.out = nn.Conv1d(w, 1, 1)

    def forward(self, x):
        if self.r2d is not None:
            B, _, L = x.shape
            r = x[:, self.c1:].reshape(B, NS_R, NB_R, L).permute(0, 2, 3, 1)
            h2 = self.r2d(r.contiguous())
            x = torch.cat([x[:, :self.c1], h2.amax(3), h2.mean(3)], 1)
        h = self.inp(x)
        h = self.blocks(h)
        if self.has_unet:
            s1 = self.b1(torch.nn.functional.gelu(self.d1(h)))
            s2 = self.b2(torch.nn.functional.gelu(self.d2(s1)))
            if self.attn is not None:
                ht = s2.transpose(1, 2)
                ht_n = self.an1(ht)
                a, _ = self.attn(ht_n, ht_n, ht_n, need_weights=False)
                ht = ht + a
                ht = ht + self.ffn(ht)
                s2 = ht.transpose(1, 2)
            u2 = self.u2(s2)
            if u2.shape[-1] != s1.shape[-1]:
                u2 = torch.nn.functional.interpolate(u2, size=s1.shape[-1], mode='linear', align_corners=False)
            u2 = torch.nn.functional.gelu(self.m2(torch.cat([u2, s1], 1)))
            u1 = self.u1(u2)
            if u1.shape[-1] != h.shape[-1]:
                u1 = torch.nn.functional.interpolate(u1, size=h.shape[-1], mode='linear', align_corners=False)
            h = h + torch.nn.functional.gelu(self.m1(torch.cat([u1, h], 1)))
        if self.gru is not None:
            g, _ = self.gru(h.transpose(1, 2))
            h = torch.nn.functional.gelu(h + self.gn(g.transpose(1, 2)))
        return self.out(h).squeeze(1)

def load_no_trees(split: str, use_rmap=True, fuse_base=False, use_c6=False, use_ray=False):
    from no_legacy_base import extract_ray_feats
    trees = {}
    base_heats = {}
    if fuse_base:
        for t in BASE_TAGS:
            p = ROOT / 'preds' / (f'oof_{t}.npz' if split == 'train' else f'test_heat_{t}.npz')
            d = dict(np.load(p))
            base_heats[t] = d
    for f in sorted((ROOT / 'cache_no' / split).glob('*.npz')):
        tid = f.stem
        d = np.load(f)
        zb = d['zb'].astype(np.float32)
        parts = [d['X'].astype(np.float32)]
        if use_ray:
            parts.append(extract_ray_feats(d['R']))
        if use_c6:
            d6 = np.load(ROOT / 'cache6' / split / f'{tid}.npz')
            parts.append(d6['X'].astype(np.float32))
        if fuse_base:
            hs = []
            for t in BASE_TAGS:
                v = base_heats[t][tid].astype(np.float32)
                if len(v) != len(zb):
                    zb1 = np.load(ROOT / 'cache' / split / f'{tid}.npz')['zb']
                    v = np.interp(zb, zb1, v).astype(np.float32)
                hs.append(v)
                hs.append(gaussian_filter1d(v, 3.0))
                hs.append(gaussian_filter1d(v, 10.0))
            parts.append(np.column_stack(hs).astype(np.float32))
        if use_rmap:
            R = np.log1p(d['R'].astype(np.float32) * 5.0).reshape(len(zb), NS_R * NB_R)
            parts.append(R)
        X = np.hstack(parts).astype(np.float32)
        trees[tid] = dict(zb=zb, X=X, H=float(d['H']), n=int(d['n_points']))
    return trees

def compute_norm(trees, ids, use_rmap=True):
    allX = np.concatenate([trees[i]['X'] for i in ids], axis=0)
    mu = allX.mean(0).astype(np.float32)
    sd = (allX.std(0) + 1e-06).astype(np.float32)
    if use_rmap:
        c1 = len(mu) - NS_R * NB_R
        mu[c1:] = np.tile(mu[c1:].reshape(NS_R, NB_R).mean(0), NS_R)
        sd[c1:] = np.tile(sd[c1:].reshape(NS_R, NB_R).mean(0), NS_R)
    return (mu, sd)

def prepare_gpu(trees, ids, mu, sd, dev, crop):
    N = len(ids)
    C = len(mu)
    lens_np = np.array([len(trees[i]['zb']) for i in ids], dtype=np.int64)
    Lmax = max(int(lens_np.max()), crop)
    X_pad = np.zeros((N, Lmax, C), dtype=np.float32)
    z0_np = np.zeros(N, dtype=np.float32)
    max_z = max((len(trees[i]['Z']) for i in ids), default=1)
    Z_pad = np.full((N, max(max_z, 1)), 1000000.0, dtype=np.float32)
    binw = float(trees[ids[0]]['zb'][1] - trees[ids[0]]['zb'][0])
    for k, tid in enumerate(ids):
        t = trees[tid]
        n = len(t['zb'])
        X_pad[k, :n] = (t['X'] - mu) / sd
        z0_np[k] = float(t['zb'][0])
        if len(t['Z']):
            Z_pad[k, :len(t['Z'])] = t['Z']
    return dict(X=torch.from_numpy(X_pad).to(dev), lens=torch.from_numpy(lens_np).to(dev), Z=torch.from_numpy(Z_pad).to(dev), z0=torch.from_numpy(z0_np).to(dev), binw=binw, Lmax=Lmax, N=N, C=C)

@torch.no_grad()
def sample_batch(gd, dev, bs, crop, stretch, sigma, use_rmap, target_mode='gauss'):
    N, C, Lmax = (gd['N'], gd['C'], gd['Lmax'])
    lens = gd['lens']
    idx = torch.randint(0, N, (bs,), device=dev)
    f = 1.0 + stretch * (2.0 * torch.rand(bs, device=dev) - 1.0) if stretch > 0 else torch.ones(bs, device=dev)
    span = crop / f
    max_s = torch.clamp(lens[idx].float() - 1.0 - span, min=0.0)
    s0 = torch.rand(bs, device=dev) * max_s
    ar = torch.arange(crop, device=dev, dtype=torch.float32)[None, :]
    u = s0[:, None] + ar / f[:, None]
    valid = u <= lens[idx].float()[:, None] - 1.0
    u_c = torch.clamp(u, min=0.0, max=float(Lmax - 1))
    i0 = torch.minimum(u_c.long(), torch.clamp(lens[idx][:, None] - 2, min=0))
    i1 = torch.clamp(i0 + 1, max=Lmax - 1)
    w_ = (u_c - i0.float()).unsqueeze(-1)
    idx_exp = idx[:, None]
    xb = (gd['X'][idx_exp, i0] * (1.0 - w_) + gd['X'][idx_exp, i1] * w_) * valid.unsqueeze(-1)
    xb = xb.permute(0, 2, 1).contiguous()
    binw = gd['binw']
    zc = (gd['Z'][idx] - gd['z0'][idx, None]) / binw
    jz = (zc - s0[:, None]) * f[:, None]
    jj = ar.unsqueeze(-1)
    d_m = torch.abs((jj - jz[:, None, :]) * binw).amin(dim=2)
    if target_mode == 'box5':
        yb = (d_m <= 0.05).float() * valid.float()
    elif target_mode == 'box4':
        yb = (d_m <= 0.04).float() * valid.float()
    else:
        yb = torch.exp(-0.5 * (d_m / sigma) ** 2) * valid.float()
    if use_rmap:
        c1 = C - NS_R * NB_R
        r = xb[:, c1:].reshape(bs, NS_R, NB_R, crop)
        shift = torch.randint(0, NS_R, (bs,), device=dev)
        ar_s = (torch.arange(NS_R, device=dev)[None, :] - shift[:, None]) % NS_R
        r = r[torch.arange(bs, device=dev)[:, None], ar_s]
        flip = torch.rand(bs, device=dev) < 0.5
        if flip.any():
            r[flip] = torch.flip(r[flip], dims=[1])
        xb = torch.cat([xb[:, :c1], r.reshape(bs, NS_R * NB_R, crop)], dim=1)
    xb = xb * (1.0 + 0.08 * torch.randn(bs, C, 1, device=dev)) + 0.05 * torch.randn_like(xb)
    return (xb, yb)

def train_one(trees, ids, mu, sd, a, dev, seed):
    torch.manual_seed(seed)
    if dev.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    gd = prepare_gpu(trees, ids, mu, sd, dev, a.crop)
    net = NoNet(len(mu), arch=a.arch, w=a.width, drop=a.dropout, use_rmap=not a.no_rmap).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    total_steps = a.epochs * a.steps
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total_steps)
    ema = [q.detach().clone() for q in net.parameters()] if a.ema > 0 else None
    use_amp = dev.type == 'cuda'
    step = 0
    for _ in range(a.epochs):
        net.train()
        for _ in range(a.steps):
            xb, yb = sample_batch(gd, dev, a.bs, a.crop, a.stretch, a.sigma, not a.no_rmap, target_mode=a.target)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                logit = net(xb)
            w_pos = 1.0 + a.pos_w * (yb > 0.3).float() if a.pos_w > 0 else 1.0
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(logit.float(), yb, reduction='none') * w_pos).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()
            step += 1
            if ema is not None:
                dec = min(a.ema, (1 + step) / (10 + step))
                with torch.no_grad():
                    for e_, q in zip(ema, net.parameters()):
                        e_.mul_(dec).add_(q.detach(), alpha=1.0 - dec)
    if ema is not None:
        with torch.no_grad():
            for e_, q in zip(ema, net.parameters()):
                q.copy_(e_)
    return net

@torch.no_grad()
def predict_one(net, t, mu, sd, dev, tta):
    net.eval()
    if tta:
        n = len(t['zb'])
        out = np.zeros(n, dtype=np.float64)
        for f in tta:
            m = int(round((n - 1) * f)) + 1
            u = np.arange(m) / f
            i0 = np.minimum(u.astype(int), n - 2)
            w_ = (u - i0)[:, None]
            Xs = t['X'][i0] * (1.0 - w_) + t['X'][i0 + 1] * w_
            X = torch.from_numpy(np.ascontiguousarray(((Xs - mu) / sd).T[None]).astype(np.float32)).to(dev)
            ps = torch.sigmoid(net(X)).cpu().numpy()[0]
            out += np.interp(np.arange(n) * f, np.arange(m), ps) / len(tta)
        return out.astype(np.float32)
    X = torch.from_numpy(np.ascontiguousarray(((t['X'] - mu) / sd).T[None]).astype(np.float32)).to(dev)
    return torch.sigmoid(net(X)).cpu().numpy()[0].astype(np.float32)

def eval_no_nested(oof_no, tag_name):
    labels = str(DATA / 'train/branch_references.csv')
    refs, g2, fold, heat_v5, top = V.setup(labels, 'v5')
    ks = sorted((k for k in oof_no if k in refs))
    fk = np.array([fold[k] for k in ks])
    hm5 = {k: maximum_filter1d(heat_v5[k], 11) for k in ks}
    cset = list(itertools.product(EN.Z0S, EN.SS, EN.TAUS))
    ctab5 = np.array([[S.tree_prf(EN.fcomb(hm5[k], g2[k]['zb'], c[0], c[1], top[k], c[2]), refs[k])[2] for k in ks] for c in cset])
    plain = np.array([c[2] == 0 for c in cset])
    comb_f, _ = V.nested_pick(np.where(plain[:, None], ctab5, -1), fk)
    fc5, _ = V.nested_pick(ctab5, fk)

    def score_h(hd, label):
        hm = {k: maximum_filter1d(hd[k], 11) for k in ks}
        ctab = np.array([[S.tree_prf(EN.fcomb(hm[k], g2[k]['zb'], c[0], c[1], top[k], c[2]), refs[k])[2] for k in ks] for c in cset])
        psets = list(itertools.product(V.THR, V.DIST))
        ptab = np.array([[S.tree_prf(F2.predict(hd[k], g2[k]['zb'], top[k], g[0], g[1], 0), refs[k])[2] for k in ks] for g in psets])
        fc, fp = V.nested_pick(ctab, fk)
        pk, pp = V.nested_pick(ptab, fk)
        auto, ap = V.nested_pick(np.vstack([ctab, ptab]), fk)
        ap_names = [('comb' if cset[i][2] == 0 else 'fcomb') if i < len(cset) else 'peaks' for i in ap]
        rng = np.random.default_rng(0)
        b_d = [S.skill(auto[idx].mean(), comb_f[idx].mean()) - S.skill(fc5[idx].mean(), comb_f[idx].mean()) for idx in [rng.integers(0, len(ks), len(ks)) for _ in range(2000)]]
        sk_a = S.skill(auto.mean(), comb_f.mean())
        sk_5 = S.skill(fc5.mean(), comb_f.mean())
        print(f'{label:28s} | peaks F1={pk.mean():.4f} (Sk {S.skill(pk.mean(), comb_f.mean()):+.4f}) | fcomb F1={fc.mean():.4f} (Sk {S.skill(fc.mean(), comb_f.mean()):+.4f}) | auto Sk={sk_a:+.4f} (d_v5={sk_a - sk_5:+.4f} [{np.percentile(b_d, 2.5):+.4f},{np.percentile(b_d, 97.5):+.4f}]) {ap_names}', flush=True)
        return sk_a
    print(f'\n=== Strict Nested 5-Fold NO Eval ({tag_name}) | comb F1={comb_f.mean():.4f} | v5 Sk={S.skill(fc5.mean(), comb_f.mean()):+.4f} ===', flush=True)
    score_h(oof_no, f'only_{tag_name}')
    for w in (0.25, 0.5, 0.75):
        hb = {k: (1.0 - w) * heat_v5[k] + w * oof_no[k] for k in ks}
        score_h(hb, f'{1 - w:.2f}*v5+{w:.2f}*{tag_name}')

def main_no():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['cv', 'fit', 'both'])
    ap.add_argument('--tag', required=True)
    ap.add_argument('--arch', default='unet_gru', choices=['tcn', 'gru', 'unet', 'unet_gru', 'unet_attn', 'convnext_unet'])
    ap.add_argument('--width', type=int, default=48)
    ap.add_argument('--dropout', type=float, default=0.25)
    ap.add_argument('--wd', type=float, default=0.002)
    ap.add_argument('--lr', type=float, default=0.0015)
    ap.add_argument('--ema', type=float, default=0.99)
    ap.add_argument('--stretch', type=float, default=0.1)
    ap.add_argument('--sigma', type=float, default=0.035)
    ap.add_argument('--pos-w', type=float, default=4.0)
    ap.add_argument('--crop', type=int, default=1024)
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--steps', type=int, default=25)
    ap.add_argument('--bs', type=int, default=24)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--tta', default='0.96,1.0,1.04')
    ap.add_argument('--fuse-base', action='store_true')
    ap.add_argument('--use-c6', action='store_true')
    ap.add_argument('--use-ray', action='store_true')
    ap.add_argument('--target', default='gauss', choices=['gauss', 'box5', 'box4'])
    ap.add_argument('--no-rmap', action='store_true')
    a = ap.parse_args()
    tta = tuple((float(x) for x in a.tta.split(','))) if a.tta else ()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    b = pd.read_csv(DATA / 'train/branch_references.csv')
    b['TreeID'] = b.TreeID.astype(str)
    refs = {k: np.sort(g.Z.values) for k, g in b.groupby('TreeID') if src_of(k) == 'NO'}
    fold = E.grids()['fold']
    trees = load_no_trees('train', use_rmap=not a.no_rmap, fuse_base=a.fuse_base, use_c6=a.use_c6, use_ray=a.use_ray)
    targets(trees, refs)
    ids = sorted(trees)
    print(f"Loaded {len(ids)} NO train trees, C={trees[ids[0]]['X'].shape[1]}, dev={dev}, arch={a.arch}, target={a.target}", flush=True)
    if a.mode in ('cv', 'both'):
        t0 = time.time()
        oof = {}
        for k in range(5):
            tr = [i for i in ids if fold[i] != k]
            te = [i for i in ids if fold[i] == k]
            mu, sd = compute_norm(trees, tr, use_rmap=not a.no_rmap)
            ps = {i: np.zeros(len(trees[i]['zb']), dtype=np.float64) for i in te}
            for s in range(a.seeds):
                net = train_one(trees, tr, mu, sd, a, dev, seed=100 * k + s)
                for i in te:
                    ps[i] += predict_one(net, trees[i], mu, sd, dev, tta) / a.seeds
            for i in te:
                oof[i] = ps[i].astype(np.float32)
            print(f'  fold {k} done ({time.time() - t0:.1f}s)', flush=True)
        np.savez_compressed(ROOT / 'preds' / f'oof_{a.tag}.npz', **oof)
        eval_no_nested(oof, a.tag)
    if a.mode in ('fit', 'both'):
        t0 = time.time()
        test = load_no_trees('test', use_rmap=not a.no_rmap, fuse_base=a.fuse_base, use_c6=a.use_c6, use_ray=a.use_ray)
        mu, sd = compute_norm(trees, ids, use_rmap=not a.no_rmap)
        ps = {i: np.zeros(len(test[i]['zb']), dtype=np.float64) for i in test}
        for s in range(a.seeds):
            net = train_one(trees, ids, mu, sd, a, dev, seed=500 + s)
            for i in test:
                ps[i] += predict_one(net, test[i], mu, sd, dev, tta) / a.seeds
        np.savez_compressed(ROOT / 'preds' / f'test_heat_{a.tag}.npz', **{k: v.astype(np.float32) for k, v in ps.items()})
        print(f'Saved test_heat_{a.tag}.npz ({len(ps)} NO test trees) in {time.time() - t0:.1f}s', flush=True)

W_CNN = SimpleNamespace(ARCH=ARCH, AZ_ROT=AZ_ROT, BALANCED=BALANCED, Block=Block, CACHE=CACHE, CROP=CROP, CircConv2d=CircConv2d, ConvNeXtBlock=ConvNeXtBlock, DIL=DIL, DISTS=DISTS, DROP=DROP, EMA=EMA, EXTRA=EXTRA, NO_JIT=NO_JIT, Net=Net, RMAP=RMAP, SIGMA=SIGMA, SRC_ONEHOT=SRC_ONEHOT, STRETCH=STRETCH, TTA=TTA, WD=WD, _src=_src, batches_gpu=batches_gpu, evaluate=evaluate, folds_for=folds_for, load=load, main=main_cnn, match=match, peaks=peaks, predict=predict, prepare_gpu_data=prepare_gpu_data, targets=targets, train=train)
W_NO = SimpleNamespace(BASE_TAGS=BASE_TAGS, Block=Block_no, CircConv2d=CircConv2d_no, ConvNeXtBlock=ConvNeXtBlock_no, NoNet=NoNet, compute_norm=compute_norm, eval_no_nested=eval_no_nested, load_no_trees=load_no_trees, main=main_no, predict_one=predict_one, prepare_gpu=prepare_gpu, sample_batch=sample_batch, train_one=train_one)

if __name__ == "__main__":
    if "--stage" not in sys.argv and ("-h" in sys.argv or "--help" in sys.argv):
        print("usage:", Path(sys.argv[0]).name, "--stage {cnn,no} [stage args...]")
        raise SystemExit(0)
    _ap = argparse.ArgumentParser(add_help=False)
    _ap.add_argument("--stage", choices=["cnn", "no"], required=True)
    _a, _rest = _ap.parse_known_args()
    sys.argv = [sys.argv[0], *_rest]
    if _a.stage == "cnn":
        main_cnn()
    elif _a.stage == "no":
        main_no()
