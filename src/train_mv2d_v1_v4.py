"""2D multi-view CNN/ConvNeXt/UNet trainers (`whorl_mv2d`..`whorl_mv2d_v4`)."""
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
import train_whorl_1d_base as W
from core import E, S
from stem_extract import SD, ES7 as EV7


# ==========================================================================
# Stage module: whorl_mv2d.py (mv1)
# ==========================================================================

'Phase 2.2: Fast GPU-Preloaded Multi-View 2D Orthogonal Side-Projection -> 1D Whorl Detector.\n\nPreloads (N, 4, C, Lmax, 48) float16 tensors directly onto GPU, samples crops with zero CPU overhead,\nruns a crisp 2D multi-scale trunk-branch encoder with L*R symmetry + view pooling + 1D ResUNet-BiGRU.\n\nUsage:\n  python src/whorl_mv2d.py cv  --sources no  --split 5f  --epochs 50 --steps 20 --bs 8 --seeds 2 --tag mv2d_no1\n  python src/whorl_mv2d.py cv  --sources no  --split grp --epochs 50 --steps 20 --bs 8 --seeds 2 --tag mv2d_no1_lopo\n  python src/whorl_mv2d.py fit --sources no  --epochs 50 --steps 20 --bs 8 --seeds 2 --tag mv2d_no1\n  python src/whorl_mv2d.py cv  --sources tls --split 5f  --epochs 55 --steps 25 --bs 8 --seeds 3 --tag mv2d_tls1\n  python src/whorl_mv2d.py fit --sources tls --epochs 55 --steps 25 --bs 8 --seeds 3 --tag mv2d_tls1\n'

SIGMA = 0.03

CROP_mv1 = 640

def source_match(tid: str, spec: str) -> bool:
    s = SD.source_of(tid)
    if spec == 'all':
        return True
    if spec == 'tls':
        return s in ('FI', 'SE')
    return s.lower() == spec.lower()

def load_mv2d(split: str, sources: str, refs=None):
    trees = {}
    for p in sorted((ROOT / 'cache_mv2d' / split).glob('*.npz')):
        tid = p.stem
        if not source_match(tid, sources):
            continue
        d = np.load(p)
        zb = d['zb'].astype(np.float32)
        H = float(d['H'])
        mv = d['mv'].astype(np.float16)
        item = dict(zb=zb, mv=mv, H=H)
        if refs is not None:
            Z = refs.get(tid, np.zeros(0, dtype=np.float32))
            item['Z'] = np.sort(Z).astype(np.float32)
        trees[tid] = item
    return trees

class Res2DLight_mv1(nn.Module):

    def __init__(self, c, k=(5, 3), d=(1, 1)):
        super().__init__()
        p0, p1 = (d[0] * (k[0] // 2), d[1] * (k[1] // 2))
        self.c1 = nn.Conv2d(c, c, k, padding=(p0, p1), dilation=d)
        self.n1 = nn.GroupNorm(4, c)

    def forward(self, x):
        return F.gelu(x + self.n1(self.c1(x)))

class Res1D_mv1(nn.Module):

    def __init__(self, w, d=1, drop=0.1):
        super().__init__()
        self.c1 = nn.Conv1d(w, w, 3, padding=d, dilation=d)
        self.n1 = nn.GroupNorm(8, w)
        self.c2 = nn.Conv1d(w, w, 3, padding=d, dilation=d)
        self.n2 = nn.GroupNorm(8, w)
        self.drop = nn.Dropout1d(drop) if drop > 0 else nn.Identity()

    def forward(self, x):
        h = self.drop(F.gelu(self.n1(self.c1(x))))
        h = self.n2(self.c2(h))
        return F.gelu(x + h)

class MV2DNet(nn.Module):
    """Streamlined 2D side-view encoder + L/R branch symmetry + view pooling + 1D UNet-GRU."""

    def __init__(self, c_mv: int, w: int=56, drop: float=0.12):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(c_mv, 16, (5, 3), padding=(2, 1)), nn.GroupNorm(4, 16), nn.GELU(), Res2DLight_mv1(16, (5, 3), (1, 1)))
        self.dn1 = nn.Sequential(nn.Conv2d(16, 24, (3, 4), stride=(1, 2), padding=(1, 1)), nn.GroupNorm(4, 24), nn.GELU())
        self.s2 = Res2DLight_mv1(24, (5, 3), (2, 1))
        self.dn2 = nn.Sequential(nn.Conv2d(24, 32, (3, 4), stride=(1, 2), padding=(1, 1)), nn.GroupNorm(4, 32), nn.GELU())
        self.dn3 = nn.Sequential(nn.Conv2d(32, 32, (3, 4), stride=(1, 2), padding=(1, 1)), nn.GroupNorm(4, 32), nn.GELU())
        self.view_proj = nn.Sequential(nn.Conv1d(32 * 4, 48, 1), nn.GroupNorm(8, 48), nn.GELU())
        self.fuse = nn.Sequential(nn.Conv1d(48 * 2 + 3, w, 3, padding=1), nn.GroupNorm(8, w), nn.GELU())
        self.blocks = nn.Sequential(*[Res1D_mv1(w, d, drop) for d in (1, 2, 4, 8, 16, 1, 2, 4)])
        self.d1 = nn.Conv1d(w, w, 4, stride=2, padding=1)
        self.b1 = nn.Sequential(Res1D_mv1(w, 1, drop), Res1D_mv1(w, 2, drop))
        self.d2 = nn.Conv1d(w, w, 4, stride=2, padding=1)
        self.b2 = nn.Sequential(Res1D_mv1(w, 1, drop), Res1D_mv1(w, 2, drop), Res1D_mv1(w, 4, drop))
        self.u2 = nn.ConvTranspose1d(w, w, 4, stride=2, padding=1)
        self.m2 = nn.Conv1d(2 * w, w, 3, padding=1)
        self.u1 = nn.ConvTranspose1d(w, w, 4, stride=2, padding=1)
        self.m1 = nn.Conv1d(2 * w, w, 3, padding=1)
        self.gru = nn.GRU(w, w // 2, batch_first=True, bidirectional=True)
        self.gn = nn.GroupNorm(8, w)
        self.out = nn.Conv1d(w, 1, 1)

    def forward(self, mv, pos1d):
        B, V, C, L, W_u = mv.shape
        x = mv.reshape(B * V, C, L, W_u)
        x = self.stem(x)
        x = self.s2(self.dn1(x))
        x = self.dn3(self.dn2(x))
        left = torch.flip(x[..., :3], dims=[-1])
        right = x[..., 3:]
        sym_prod = (left * right).mean(dim=-1)
        sym_min = torch.minimum(left, right).mean(dim=-1)
        sym_sum = 0.5 * (left + right).mean(dim=-1)
        sym_max = x.amax(dim=-1)
        v_feat = self.view_proj(torch.cat([sym_prod, sym_min, sym_sum, sym_max], dim=1)).reshape(B, V, 48, L)
        pooled = torch.cat([v_feat.mean(dim=1), v_feat.amax(dim=1), pos1d], dim=1)
        h = self.blocks(self.fuse(pooled))
        s1 = self.b1(F.gelu(self.d1(h)))
        s2 = self.b2(F.gelu(self.d2(s1)))
        u2 = self.u2(s2)
        if u2.shape[-1] != s1.shape[-1]:
            u2 = F.interpolate(u2, size=s1.shape[-1], mode='linear', align_corners=False)
        u2 = F.gelu(self.m2(torch.cat([u2, s1], dim=1)))
        u1 = self.u1(u2)
        if u1.shape[-1] != h.shape[-1]:
            u1 = F.interpolate(u1, size=h.shape[-1], mode='linear', align_corners=False)
        h = h + F.gelu(self.m1(torch.cat([u1, h], dim=1)))
        g, _ = self.gru(h.transpose(1, 2))
        h = F.gelu(h + self.gn(g.transpose(1, 2)))
        return self.out(h).squeeze(1)

def compute_norm_stats_mv1(trees, ids):
    c = trees[ids[0]]['mv'].shape[1]
    s1 = np.zeros(c, dtype=np.float64)
    s2 = np.zeros(c, dtype=np.float64)
    n = 0
    for tid in ids:
        arr = trees[tid]['mv'].astype(np.float64)
        s1 += arr.sum(axis=(0, 2, 3))
        s2 += (arr * arr).sum(axis=(0, 2, 3))
        n += arr.shape[0] * arr.shape[2] * arr.shape[3]
    mu = (s1 / max(n, 1)).astype(np.float32)
    sd = np.sqrt(np.maximum(s2 / max(n, 1) - mu * mu, 1e-06)).astype(np.float32)
    return (mu, sd)

def _pos1d_mv1(zb, H):
    return np.stack([zb / max(H, 1.0), np.clip(H - zb, 0.0, 40.0) / 10.0, np.full_like(zb, H / 25.0)], axis=0).astype(np.float32)

def prepare_gpu_mv2d_mv1(trees, ids, mu, sd, dev):
    N = len(ids)
    C = len(mu)
    lens_np = np.array([len(trees[i]['zb']) for i in ids], dtype=np.int64)
    Lmax = max(int(lens_np.max()), CROP_mv1)
    MV_pad = np.zeros((N, 4, C, Lmax, 48), dtype=np.float16)
    P_pad = np.zeros((N, 3, Lmax), dtype=np.float32)
    z0_np = np.zeros(N, dtype=np.float32)
    max_z = max((len(trees[i]['Z']) for i in ids), default=1)
    max_z = max(max_z, 1)
    Z_pad = np.full((N, max_z), 1000000.0, dtype=np.float32)
    binw = float(trees[ids[0]]['zb'][1] - trees[ids[0]]['zb'][0])
    mu_r = mu[None, :, None, None]
    sd_r = sd[None, :, None, None]
    for k, tid in enumerate(ids):
        t = trees[tid]
        n = len(t['zb'])
        MV_pad[k, :, :, :n, :] = ((t['mv'].astype(np.float32) - mu_r) / sd_r).astype(np.float16)
        P_pad[k, :, :n] = _pos1d_mv1(t['zb'], t['H'])
        z0_np[k] = float(t['zb'][0])
        if len(t['Z']):
            Z_pad[k, :len(t['Z'])] = t['Z']
    return dict(MV=torch.from_numpy(MV_pad).to(dev), P=torch.from_numpy(P_pad).to(dev), lens=torch.from_numpy(lens_np).to(dev), Z=torch.from_numpy(Z_pad).to(dev), z0=torch.from_numpy(z0_np).to(dev), binw=binw, Lmax=Lmax, N=N, C=C)

@torch.no_grad()
def batches_gpu_mv2d_mv1(gdata, bs, stretch, dev):
    N, C, Lmax = (gdata['N'], gdata['C'], gdata['Lmax'])
    lens = gdata['lens']
    idx = torch.randint(0, N, (bs,), device=dev)
    f = 1.0 + stretch * (2.0 * torch.rand(bs, device=dev) - 1.0) if stretch > 0 else torch.ones(bs, device=dev)
    span = CROP_mv1 / f
    max_s = torch.clamp(lens[idx].float() - 1.0 - span, min=0.0)
    s0 = torch.rand(bs, device=dev) * max_s
    ar = torch.arange(CROP_mv1, device=dev, dtype=torch.float32)[None, :]
    u = s0[:, None] + ar / f[:, None]
    valid = (u <= lens[idx].float()[:, None] - 1.0).float()
    u_c = torch.clamp(u, min=0.0, max=float(Lmax - 1))
    i0 = torch.minimum(u_c.long(), torch.clamp(lens[idx][:, None] - 2, min=0))
    i1 = torch.clamp(i0 + 1, max=Lmax - 1)
    w_ = u_c - i0.float()
    w_mv = w_[:, None, None, :, None]
    v_mv = valid[:, None, None, :, None]
    MV_t = gdata['MV']
    b_idx = idx[:, None]
    mv_0 = MV_t[b_idx, :, :, i0, :].float()
    mv_1 = MV_t[b_idx, :, :, i1, :].float()
    mv_b = (mv_0 * (1.0 - w_[:, :, None, None, None]) + mv_1 * w_[:, :, None, None, None]) * valid[:, :, None, None, None]
    mv_b = mv_b.permute(0, 2, 3, 1, 4).contiguous()
    for bi in range(bs):
        perm = torch.randperm(4, device=dev)
        mv_b[bi] = mv_b[bi, perm]
        if torch.rand(1, device=dev).item() < 0.5:
            mv_b[bi] = torch.flip(mv_b[bi], dims=[-1])
    P_t = gdata['P']
    p_0 = P_t[b_idx, :, i0]
    p_1 = P_t[b_idx, :, i1]
    pos_b = (p_0 * (1.0 - w_[:, :, None]) + p_1 * w_[:, :, None]) * valid[:, :, None]
    pos_b = pos_b.permute(0, 2, 1).contiguous()
    binw = gdata['binw']
    zc = (gdata['Z'][idx] - gdata['z0'][idx, None]) / binw
    jz = (zc - s0[:, None]) * f[:, None]
    jj = ar.unsqueeze(-1)
    y_b = torch.exp(-0.5 * ((jj - jz[:, None, :]) * binw / SIGMA) ** 2).amax(dim=2) * valid
    mv_b = mv_b * (1.0 + 0.05 * torch.randn(bs, 1, C, 1, 1, device=dev))
    return (mv_b, pos_b, y_b)

def train_mv2d_mv1(gdata_tr, epochs, steps, bs, dev, seed=0, width=56, ema_d=0.995):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if dev.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    c_mv = gdata_tr['C']
    net = MV2DNet(c_mv=c_mv, w=width, drop=0.12).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.0003)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.0015, total_steps=epochs * steps)
    ema = [p.detach().clone() for p in net.parameters()] if ema_d > 0 else None
    use_amp = dev.type == 'cuda'
    step = 0
    for _ in range(epochs):
        net.train()
        for _ in range(steps):
            mv_b, pos_b, y_b = batches_gpu_mv2d_mv1(gdata_tr, bs=bs, stretch=0.08, dev=dev)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                logit = net(mv_b, pos_b)
            w = 1.0 + 4.0 * (y_b > 0.3).float()
            loss = (F.binary_cross_entropy_with_logits(logit.float(), y_b, reduction='none') * w).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()
            step += 1
            if ema is not None:
                dec = min(ema_d, (1.0 + step) / (10.0 + step))
                with torch.no_grad():
                    for e_, q in zip(ema, net.parameters()):
                        e_.mul_(dec).add_(q.detach(), alpha=1.0 - dec)
    if ema is not None:
        with torch.no_grad():
            for e_, q in zip(ema, net.parameters()):
                q.copy_(e_)
    return net

@torch.no_grad()
def predict_mv2d_mv1(net, t, mu, sd, dev, tta=(0.96, 1.0, 1.04)):
    net.eval()
    mv0 = ((t['mv'].astype(np.float32) - mu[None, :, None, None]) / sd[None, :, None, None]).astype(np.float32)
    zb0 = t['zb']
    H = t['H']
    n = len(zb0)
    use_amp = dev.type == 'cuda'
    out = np.zeros(n, dtype=np.float64)
    for f in tta:
        if abs(f - 1.0) < 1e-06:
            mv_s = mv0
            zb_s = zb0
            m = n
        else:
            m = int(round((n - 1) * f)) + 1
            u = (np.arange(m, dtype=np.float32) / np.float32(f)).astype(np.float32)
            i0 = np.minimum(u.astype(np.int64), max(n - 2, 0))
            i1 = np.minimum(i0 + 1, n - 1)
            w_ = (u - i0).astype(np.float32)[None, None, :, None]
            mv_s = (mv0[:, :, i0, :] * (1.0 - w_) + mv0[:, :, i1, :] * w_).astype(np.float32)
            w1 = (u - i0).astype(np.float32)
            zb_s = (zb0[i0] * (1.0 - w1) + zb0[i1] * w1).astype(np.float32)
        pad = (4 - m % 4) % 4
        if pad:
            mv_s = np.pad(mv_s, ((0, 0), (0, 0), (0, pad), (0, 0)), mode='edge').astype(np.float32)
            p1d = _pos1d_mv1(np.pad(zb_s, (0, pad), mode='edge'), H).astype(np.float32)
        else:
            p1d = _pos1d_mv1(zb_s, H).astype(np.float32)
        x_mv = torch.from_numpy(np.ascontiguousarray(mv_s[None].astype(np.float32))).to(dev)
        x_p = torch.from_numpy(np.ascontiguousarray(p1d[None].astype(np.float32))).to(dev)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
            pr = torch.sigmoid(net(x_mv, x_p).float()).cpu().numpy()[0][:m]
            pr_f = torch.sigmoid(net(torch.flip(x_mv, dims=[-1]), x_p).float()).cpu().numpy()[0][:m]
        pr_avg = 0.5 * (pr + pr_f)
        if abs(f - 1.0) < 1e-06:
            out += pr_avg / len(tta)
        else:
            out += np.interp(np.arange(n) * f, np.arange(m), pr_avg) / len(tta)
    return out.astype(np.float32)

def main_mv1():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['cv', 'fit'])
    ap.add_argument('--sources', default='tls', choices=['tls', 'no', 'all'])
    ap.add_argument('--split', default='5f', choices=['5f', 'grp'])
    ap.add_argument('--epochs', type=int, default=55)
    ap.add_argument('--steps', type=int, default=20)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--seeds', type=int, default=2)
    ap.add_argument('--width', type=int, default=56)
    ap.add_argument('--tag', default='mv2d_tls1')
    ap.add_argument('--labels', default=str(DATA / 'train/branch_references.csv'))
    a = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    b = pd.read_csv(a.labels)
    b['TreeID'] = b.TreeID.astype(str)
    refs = {k: g.Z.values for k, g in b.groupby('TreeID')}
    src_map = dict(zip(b.TreeID, b.source))
    trees = load_mv2d('train', a.sources, refs=refs)
    ids = sorted(trees)
    mu, sd = compute_norm_stats_mv1(trees, ids)
    print(f'MV2D [{a.mode}] sources={a.sources} split={a.split} n={len(ids)} C={len(mu)} dev={dev} tag={a.tag}', flush=True)
    (ROOT / 'preds').mkdir(exist_ok=True)
    if a.mode == 'cv':
        fold = W.folds_for(ids, src_map) if a.split == '5f' else {t: EV7.group_of(t) for t in ids}
        splits = sorted(set(fold.values()))
        oof = {}
        t0 = time.time()
        for sv in splits:
            tr = [i for i in ids if fold[i] != sv]
            te = [i for i in ids if fold[i] == sv]
            gdata_tr = prepare_gpu_mv2d_mv1(trees, tr, mu, sd, dev)
            ps = {i: np.zeros(len(trees[i]['zb']), dtype=np.float64) for i in te}
            for s in range(a.seeds):
                net = train_mv2d_mv1(gdata_tr, a.epochs, a.steps, a.bs, dev, seed=s, width=a.width)
                for i in te:
                    ps[i] += predict_mv2d_mv1(net, trees[i], mu, sd, dev) / a.seeds
                del net
            del gdata_tr
            torch.cuda.empty_cache()
            for i in te:
                oof[i] = ps[i].astype(np.float32)
            print(f'  split {sv} done in {time.time() - t0:.1f}s', flush=True)
        np.savez_compressed(ROOT / 'preds' / f'oof_{a.tag}.npz', **oof)
        dists = (6, 8, 10, 12, 14)
        best = None
        for thr in (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45):
            for dist in dists:
                r = W.evaluate(oof, trees, thr, dist)['all']
                if best is None or r['F1'] > best[0]['F1']:
                    best = (r, thr, dist)
        r, thr, dist = best
        bys = W.evaluate(oof, trees, thr, dist, by=lambda t: src_map[t])
        per_best = {}
        for s_nm in sorted({src_map[t] for t in ids}):
            sub_ids = [t for t in ids if src_map[t] == s_nm]
            sub_oof = {t: oof[t] for t in sub_ids}
            sb = None
            for th in (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45):
                for di in dists:
                    rr = W.evaluate(sub_oof, trees, th, di)['all']
                    if sb is None or rr['F1'] > sb[0]['F1']:
                        sb = (rr, th, di)
            per_best[s_nm] = f"F1={sb[0]['F1']:.4f}(t={sb[1]},d={sb[2]})"
        print(f"OOF {a.tag}: all F1={r['F1']:.4f} (thr={thr},dist={dist}) | by_src={ {k: round(v['F1'], 4) for k, v in bys.items()}} | per_src={per_best}", flush=True)
    else:
        test = load_mv2d('test', a.sources)
        gdata_tr = prepare_gpu_mv2d_mv1(trees, ids, mu, sd, dev)
        ps = {i: np.zeros(len(test[i]['zb']), dtype=np.float64) for i in test}
        t0 = time.time()
        for s in range(a.seeds):
            net = train_mv2d_mv1(gdata_tr, a.epochs, a.steps, a.bs, dev, seed=s, width=a.width)
            for i in test:
                ps[i] += predict_mv2d_mv1(net, test[i], mu, sd, dev) / a.seeds
            del net
        np.savez_compressed(ROOT / 'preds' / f'test_heat_{a.tag}.npz', **{k: v.astype(np.float32) for k, v in ps.items()})
        print(f'Saved test_heat_{a.tag}.npz ({len(ps)} trees) in {time.time() - t0:.1f}s', flush=True)


# ==========================================================================
# Stage module: whorl_mv2d_v2.py (mv2)
# ==========================================================================

'Phase 2.2: GPU-Preloaded Multi-View 2D v2 (V=8 angles + Intensity/Penetration + Dual Peak/±5cm Hit Heads).\n\nPreloads (N, 8, C, Lmax, 48) float16 tensors directly onto RTX GPU, trains MV2DNetV2 with\nL*R branch symmetry, view pooling, 1D ResUNet-BiGRU, and dual heads:\n  - Primary head: Gaussian peak heatmap (sigma = 3 cm)\n  - Auxiliary head: exact +-5 cm hit probability (BCE on min|z - z_true| <= 0.05)\n\nSaves preds/{oof,test_heat}_<tag>.npz AND preds/{oof,test_heat}_<tag>_hit.npz.\nUsage:\n  python src/whorl_mv2d_v2.py cv  --sources no  --split 5f  --epochs 55 --steps 20 --bs 8 --seeds 3 --tag mv2d_no2\n  python src/whorl_mv2d_v2.py cv  --sources no  --split grp --epochs 55 --steps 20 --bs 8 --seeds 3 --tag mv2d_no2_lopo\n  python src/whorl_mv2d_v2.py fit --sources no  --epochs 55 --steps 20 --bs 8 --seeds 3 --tag mv2d_no2\n  python src/whorl_mv2d_v2.py cv  --sources tls --split 5f  --epochs 60 --steps 25 --bs 8 --seeds 3 --tag mv2d_tls2\n  python src/whorl_mv2d_v2.py fit --sources tls --epochs 60 --steps 25 --bs 8 --seeds 3 --tag mv2d_tls2\n'

TOL_HIT = 0.052

CROP_mv2 = 640

def load_mv2d_v2(split: str, sources: str, refs=None, cache_dir: str='cache_mv2d_v2'):
    trees = {}
    for p in sorted((ROOT / cache_dir / split).glob('*.npz')):
        tid = p.stem
        if not source_match(tid, sources):
            continue
        d = np.load(p)
        zb = d['zb'].astype(np.float32)
        H = float(d['H'])
        mv = d['mv'].astype(np.float16)
        item = dict(zb=zb, mv=mv, H=H)
        if refs is not None:
            Z = refs.get(tid, np.zeros(0, dtype=np.float32))
            item['Z'] = np.sort(Z).astype(np.float32)
        trees[tid] = item
    return trees

class Res2DLight_mv2(nn.Module):

    def __init__(self, c, k=(5, 3), d=(1, 1)):
        super().__init__()
        p0, p1 = (d[0] * (k[0] // 2), d[1] * (k[1] // 2))
        self.c1 = nn.Conv2d(c, c, k, padding=(p0, p1), dilation=d)
        self.n1 = nn.GroupNorm(4, c)

    def forward(self, x):
        return F.gelu(x + self.n1(self.c1(x)))

class Res1D_mv2(nn.Module):

    def __init__(self, w, d=1, drop=0.12):
        super().__init__()
        self.c1 = nn.Conv1d(w, w, 3, padding=d, dilation=d)
        self.n1 = nn.GroupNorm(8, w)
        self.c2 = nn.Conv1d(w, w, 3, padding=d, dilation=d)
        self.n2 = nn.GroupNorm(8, w)
        self.drop = nn.Dropout1d(drop) if drop > 0 else nn.Identity()

    def forward(self, x):
        h = self.drop(F.gelu(self.n1(self.c1(x))))
        h = self.n2(self.c2(h))
        return F.gelu(x + h)

class MV2DNetV2(nn.Module):
    """8-view 2D side-projection encoder + L/R branch symmetry + view pooling + 1D UNet-GRU + dual heads."""

    def __init__(self, c_mv: int, w: int=56, drop: float=0.12):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(c_mv, 16, (5, 3), padding=(2, 1)), nn.GroupNorm(4, 16), nn.GELU(), Res2DLight_mv2(16, (5, 3), (1, 1)))
        self.dn1 = nn.Sequential(nn.Conv2d(16, 24, (3, 4), stride=(1, 2), padding=(1, 1)), nn.GroupNorm(4, 24), nn.GELU())
        self.s2 = Res2DLight_mv2(24, (5, 3), (2, 1))
        self.dn2 = nn.Sequential(nn.Conv2d(24, 32, (3, 4), stride=(1, 2), padding=(1, 1)), nn.GroupNorm(4, 32), nn.GELU())
        self.dn3 = nn.Sequential(nn.Conv2d(32, 32, (3, 4), stride=(1, 2), padding=(1, 1)), nn.GroupNorm(4, 32), nn.GELU())
        self.view_proj = nn.Sequential(nn.Conv1d(32 * 4, 48, 1), nn.GroupNorm(8, 48), nn.GELU())
        self.fuse = nn.Sequential(nn.Conv1d(48 * 2 + 3, w, 3, padding=1), nn.GroupNorm(8, w), nn.GELU())
        self.blocks = nn.Sequential(*[Res1D_mv2(w, d, drop) for d in (1, 2, 4, 8, 16, 1, 2, 4)])
        self.d1 = nn.Conv1d(w, w, 4, stride=2, padding=1)
        self.b1 = nn.Sequential(Res1D_mv2(w, 1, drop), Res1D_mv2(w, 2, drop))
        self.d2 = nn.Conv1d(w, w, 4, stride=2, padding=1)
        self.b2 = nn.Sequential(Res1D_mv2(w, 1, drop), Res1D_mv2(w, 2, drop), Res1D_mv2(w, 4, drop))
        self.u2 = nn.ConvTranspose1d(w, w, 4, stride=2, padding=1)
        self.m2 = nn.Conv1d(2 * w, w, 3, padding=1)
        self.u1 = nn.ConvTranspose1d(w, w, 4, stride=2, padding=1)
        self.m1 = nn.Conv1d(2 * w, w, 3, padding=1)
        self.gru = nn.GRU(w, w // 2, batch_first=True, bidirectional=True)
        self.gn = nn.GroupNorm(8, w)
        self.out_peak = nn.Conv1d(w, 1, 1)
        self.out_hit = nn.Conv1d(w, 1, 1)

    def forward(self, mv, pos1d):
        B, V, C, L, W_u = mv.shape
        x = mv.reshape(B * V, C, L, W_u)
        x = self.stem(x)
        x = self.s2(self.dn1(x))
        x = self.dn3(self.dn2(x))
        left = torch.flip(x[..., :3], dims=[-1])
        right = x[..., 3:]
        sym_prod = (left * right).mean(dim=-1)
        sym_min = torch.minimum(left, right).mean(dim=-1)
        sym_sum = 0.5 * (left + right).mean(dim=-1)
        sym_max = x.amax(dim=-1)
        v_feat = self.view_proj(torch.cat([sym_prod, sym_min, sym_sum, sym_max], dim=1)).reshape(B, V, 48, L)
        pooled = torch.cat([v_feat.mean(dim=1), v_feat.amax(dim=1), pos1d], dim=1)
        h = self.blocks(self.fuse(pooled))
        s1 = self.b1(F.gelu(self.d1(h)))
        s2 = self.b2(F.gelu(self.d2(s1)))
        u2 = self.u2(s2)
        if u2.shape[-1] != s1.shape[-1]:
            u2 = F.interpolate(u2, size=s1.shape[-1], mode='linear', align_corners=False)
        u2 = F.gelu(self.m2(torch.cat([u2, s1], dim=1)))
        u1 = self.u1(u2)
        if u1.shape[-1] != h.shape[-1]:
            u1 = F.interpolate(u1, size=h.shape[-1], mode='linear', align_corners=False)
        h = h + F.gelu(self.m1(torch.cat([u1, h], dim=1)))
        g, _ = self.gru(h.transpose(1, 2))
        h = F.gelu(h + self.gn(g.transpose(1, 2)))
        return (self.out_peak(h).squeeze(1), self.out_hit(h).squeeze(1))

def compute_norm_stats_mv2(trees, ids):
    c = trees[ids[0]]['mv'].shape[1]
    s1 = np.zeros(c, dtype=np.float64)
    s2 = np.zeros(c, dtype=np.float64)
    n = 0
    for tid in ids:
        arr = trees[tid]['mv'].astype(np.float64)
        s1 += arr.sum(axis=(0, 2, 3))
        s2 += (arr * arr).sum(axis=(0, 2, 3))
        n += arr.shape[0] * arr.shape[2] * arr.shape[3]
    mu = (s1 / max(n, 1)).astype(np.float32)
    sd = np.sqrt(np.maximum(s2 / max(n, 1) - mu * mu, 1e-06)).astype(np.float32)
    return (mu, sd)

def _pos1d_mv2(zb, H):
    return np.stack([zb / max(H, 1.0), np.clip(H - zb, 0.0, 40.0) / 10.0, np.full_like(zb, H / 25.0)], axis=0).astype(np.float32)

def prepare_gpu_mv2d_mv2(trees, ids, mu, sd, dev):
    N = len(ids)
    V = trees[ids[0]]['mv'].shape[0]
    C = len(mu)
    lens_np = np.array([len(trees[i]['zb']) for i in ids], dtype=np.int64)
    Lmax = max(int(lens_np.max()), CROP_mv2)
    MV_pad = np.zeros((N, Lmax, V, C, 48), dtype=np.float16)
    P_pad = np.zeros((N, Lmax, 3), dtype=np.float32)
    z0_np = np.zeros(N, dtype=np.float32)
    top_np = np.zeros(N, dtype=np.float32)
    max_z = max((len(trees[i]['Z']) for i in ids), default=1)
    max_z = max(max_z, 1)
    Z_pad = np.full((N, max_z), 1000000.0, dtype=np.float32)
    binw = float(trees[ids[0]]['zb'][1] - trees[ids[0]]['zb'][0])
    mu_r = mu[None, :, None, None]
    sd_r = sd[None, :, None, None]
    for k, tid in enumerate(ids):
        t = trees[tid]
        n = len(t['zb'])
        normed = ((t['mv'].astype(np.float32) - mu_r) / sd_r).astype(np.float16)
        MV_pad[k, :n] = np.transpose(normed, (2, 0, 1, 3))
        P_pad[k, :n] = _pos1d_mv2(t['zb'], t['H']).T
        z0_np[k] = float(t['zb'][0])
        top_np[k] = float(t['Z'].max()) if len(t['Z']) else float(t['zb'][-1])
        if len(t['Z']):
            Z_pad[k, :len(t['Z'])] = t['Z']
    return dict(MV=torch.from_numpy(MV_pad).to(dev), P=torch.from_numpy(P_pad).to(dev), lens=torch.from_numpy(lens_np).to(dev), Z=torch.from_numpy(Z_pad).to(dev), z0=torch.from_numpy(z0_np).to(dev), top=torch.from_numpy(top_np).to(dev), binw=binw, Lmax=Lmax, N=N, V=V, C=C)

@torch.no_grad()
def batches_gpu_mv2d_mv2(gdata, bs, stretch, dev):
    N, V, C, Lmax = (gdata['N'], gdata['V'], gdata['C'], gdata['Lmax'])
    lens = gdata['lens']
    idx = torch.randint(0, N, (bs,), device=dev)
    f = 1.0 + stretch * (2.0 * torch.rand(bs, device=dev) - 1.0) if stretch > 0 else torch.ones(bs, device=dev)
    span = CROP_mv2 / f
    max_s = torch.clamp(lens[idx].float() - 1.0 - span, min=0.0)
    s0 = torch.rand(bs, device=dev) * max_s
    ar = torch.arange(CROP_mv2, device=dev, dtype=torch.float32)[None, :]
    u = s0[:, None] + ar / f[:, None]
    valid = (u <= lens[idx].float()[:, None] - 1.0).float()
    u_c = torch.clamp(u, min=0.0, max=float(Lmax - 1))
    i0 = torch.minimum(u_c.long(), torch.clamp(lens[idx][:, None] - 2, min=0))
    i1 = torch.clamp(i0 + 1, max=Lmax - 1)
    w_ = u_c - i0.float()
    MV_t = gdata['MV']
    b_idx = idx[:, None]
    mv_0 = MV_t[b_idx, i0].bfloat16()
    mv_1 = MV_t[b_idx, i1].bfloat16()
    w_bf = w_.bfloat16()[:, :, None, None, None]
    v_bf = valid.bfloat16()[:, :, None, None, None]
    mv_b = (mv_0 * (1.0 - w_bf) + mv_1 * w_bf) * v_bf
    mv_b = mv_b.permute(0, 2, 3, 1, 4).contiguous()
    shift = int(torch.randint(0, V, (1,)).item())
    if shift:
        mv_b = torch.roll(mv_b, shifts=shift, dims=1)
    if torch.rand(1, device=dev).item() < 0.5:
        mv_b = torch.flip(mv_b, dims=[-1])
    P_t = gdata['P']
    p_0 = P_t[b_idx, i0]
    p_1 = P_t[b_idx, i1]
    pos_b = (p_0 * (1.0 - w_[:, :, None]) + p_1 * w_[:, :, None]) * valid[:, :, None]
    pos_b = pos_b.permute(0, 2, 1).contiguous()
    binw = gdata['binw']
    zc = (gdata['Z'][idx] - gdata['z0'][idx, None]) / binw
    jz = (zc - s0[:, None]) * f[:, None]
    jj = ar.unsqueeze(-1)
    d_bins = torch.abs(jj - jz[:, None, :]) * binw / f[:, None, None]
    d_min = d_bins.amin(dim=2)
    y_peak = torch.exp(-0.5 * (d_min / SIGMA) ** 2) * valid
    y_hit = (d_min <= TOL_HIT).float() * valid
    z_world = gdata['z0'][idx, None] + u_c * binw
    hit_mask = valid * (z_world <= gdata['top'][idx, None] + TOL_HIT).float()
    mv_b = mv_b * (1.0 + 0.05 * torch.randn(bs, 1, C, 1, 1, device=dev, dtype=mv_b.dtype))
    return (mv_b, pos_b, y_peak, y_hit, hit_mask)

def train_mv2d_mv2(gdata_tr, epochs, steps, bs, dev, seed=0, width=64, ema_d=0.995):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if dev.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    c_mv = gdata_tr['C']
    net = MV2DNetV2(c_mv=c_mv, w=width, drop=0.12).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.0003)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.0015, total_steps=epochs * steps)
    ema = [p.detach().clone() for p in net.parameters()] if ema_d > 0 else None
    use_amp = dev.type == 'cuda'
    step = 0
    for _ in range(epochs):
        net.train()
        for _ in range(steps):
            mv_b, pos_b, y_pk, y_ht, h_mask = batches_gpu_mv2d_mv2(gdata_tr, bs=bs, stretch=0.08, dev=dev)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                l_pk, l_ht = net(mv_b, pos_b)
            w_pk = 1.0 + 4.0 * (y_pk > 0.3).float()
            loss_pk = (F.binary_cross_entropy_with_logits(l_pk.float(), y_pk, reduction='none') * w_pk).mean()
            loss_ht = (F.binary_cross_entropy_with_logits(l_ht.float(), y_ht, reduction='none') * h_mask).sum() / h_mask.sum().clamp(min=1.0)
            loss = 0.75 * loss_pk + 0.25 * loss_ht
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()
            step += 1
            if ema is not None:
                dec = min(ema_d, (1.0 + step) / (10.0 + step))
                with torch.no_grad():
                    for e_, q in zip(ema, net.parameters()):
                        e_.mul_(dec).add_(q.detach(), alpha=1.0 - dec)
    if ema is not None:
        with torch.no_grad():
            for e_, q in zip(ema, net.parameters()):
                q.copy_(e_)
    return net

@torch.no_grad()
def predict_mv2d_mv2(net, t, mu, sd, dev, tta=(0.96, 1.0, 1.04)):
    net.eval()
    mv0 = ((t['mv'].astype(np.float32) - mu[None, :, None, None]) / sd[None, :, None, None]).astype(np.float32)
    zb0 = t['zb']
    H = t['H']
    n = len(zb0)
    use_amp = dev.type == 'cuda'
    out_pk = np.zeros(n, dtype=np.float64)
    out_ht = np.zeros(n, dtype=np.float64)
    for f in tta:
        if abs(f - 1.0) < 1e-06:
            mv_s = mv0
            zb_s = zb0
            m = n
        else:
            m = int(round((n - 1) * f)) + 1
            u = (np.arange(m, dtype=np.float32) / np.float32(f)).astype(np.float32)
            i0 = np.minimum(u.astype(np.int64), max(n - 2, 0))
            i1 = np.minimum(i0 + 1, n - 1)
            w_ = (u - i0).astype(np.float32)[None, None, :, None]
            mv_s = (mv0[:, :, i0, :] * (1.0 - w_) + mv0[:, :, i1, :] * w_).astype(np.float32)
            w1 = (u - i0).astype(np.float32)
            zb_s = (zb0[i0] * (1.0 - w1) + zb0[i1] * w1).astype(np.float32)
        pad = (4 - m % 4) % 4
        if pad:
            mv_s = np.pad(mv_s, ((0, 0), (0, 0), (0, pad), (0, 0)), mode='edge').astype(np.float32)
            p1d = _pos1d_mv2(np.pad(zb_s, (0, pad), mode='edge'), H).astype(np.float32)
        else:
            p1d = _pos1d_mv2(zb_s, H).astype(np.float32)
        x_mv = torch.from_numpy(np.ascontiguousarray(mv_s[None].astype(np.float32))).to(dev)
        x_p = torch.from_numpy(np.ascontiguousarray(p1d[None].astype(np.float32))).to(dev)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
            lp1, lh1 = net(x_mv, x_p)
            lp2, lh2 = net(torch.flip(x_mv, dims=[-1]), x_p)
            pr_pk = 0.5 * (torch.sigmoid(lp1.float()) + torch.sigmoid(lp2.float()))
            pr_ht = 0.5 * (torch.sigmoid(lh1.float()) + torch.sigmoid(lh2.float()))
        pk_np = pr_pk.cpu().numpy()[0][:m]
        ht_np = pr_ht.cpu().numpy()[0][:m]
        if abs(f - 1.0) < 1e-06:
            out_pk += pk_np / len(tta)
            out_ht += ht_np / len(tta)
        else:
            out_pk += np.interp(np.arange(n) * f, np.arange(m), pk_np) / len(tta)
            out_ht += np.interp(np.arange(n) * f, np.arange(m), ht_np) / len(tta)
    return (out_pk.astype(np.float32), out_ht.astype(np.float32))

def main_mv2():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['cv', 'fit'])
    ap.add_argument('--sources', default='tls', choices=['tls', 'no', 'all'])
    ap.add_argument('--split', default='5f', choices=['5f', 'grp'])
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--steps', type=int, default=22)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--width', type=int, default=56)
    ap.add_argument('--tag', default='mv2d_tls2')
    ap.add_argument('--cache', default='cache_mv2d_v2')
    ap.add_argument('--labels', default=str(DATA / 'train/branch_references.csv'))
    a = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    b = pd.read_csv(a.labels)
    b['TreeID'] = b.TreeID.astype(str)
    refs = {k: g.Z.values for k, g in b.groupby('TreeID')}
    src_map = dict(zip(b.TreeID, b.source))
    trees = load_mv2d_v2('train', a.sources, refs=refs, cache_dir=a.cache)
    ids = sorted(trees)
    mu, sd = compute_norm_stats_mv2(trees, ids)
    print(f'MV2Dv2 [{a.mode}] sources={a.sources} split={a.split} n={len(ids)} C={len(mu)} dev={dev} tag={a.tag}', flush=True)
    (ROOT / 'preds').mkdir(exist_ok=True)
    if a.mode == 'cv':
        fold = W.folds_for(ids, src_map) if a.split == '5f' else {t: EV7.group_of(t) for t in ids}
        splits = sorted(set(fold.values()))
        oof_pk, oof_ht = ({}, {})
        t0 = time.time()
        for sv in splits:
            tr = [i for i in ids if fold[i] != sv]
            te = [i for i in ids if fold[i] == sv]
            gdata_tr = prepare_gpu_mv2d_mv2(trees, tr, mu, sd, dev)
            ps_pk = {i: np.zeros(len(trees[i]['zb']), dtype=np.float64) for i in te}
            ps_ht = {i: np.zeros(len(trees[i]['zb']), dtype=np.float64) for i in te}
            for s in range(a.seeds):
                net = train_mv2d_mv2(gdata_tr, a.epochs, a.steps, a.bs, dev, seed=s, width=a.width)
                for i in te:
                    pk, ht = predict_mv2d_mv2(net, trees[i], mu, sd, dev)
                    ps_pk[i] += pk / a.seeds
                    ps_ht[i] += ht / a.seeds
                del net
            del gdata_tr
            torch.cuda.empty_cache()
            for i in te:
                oof_pk[i] = ps_pk[i].astype(np.float32)
                oof_ht[i] = ps_ht[i].astype(np.float32)
            print(f'  split {sv} done in {time.time() - t0:.1f}s', flush=True)
        np.savez_compressed(ROOT / 'preds' / f'oof_{a.tag}.npz', **oof_pk)
        np.savez_compressed(ROOT / 'preds' / f'oof_{a.tag}_hit.npz', **oof_ht)
        dists = (6, 8, 10, 12, 14)
        best = None
        for thr in (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45):
            for dist in dists:
                r = W.evaluate(oof_pk, trees, thr, dist)['all']
                if best is None or r['F1'] > best[0]['F1']:
                    best = (r, thr, dist)
        r, thr, dist = best
        bys = W.evaluate(oof_pk, trees, thr, dist, by=lambda t: src_map[t])
        per_best = {}
        for s_nm in sorted({src_map[t] for t in ids}):
            sub_ids = [t for t in ids if src_map[t] == s_nm]
            sub_oof = {t: oof_pk[t] for t in sub_ids}
            sb = None
            for th in (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45):
                for di in dists:
                    rr = W.evaluate(sub_oof, trees, th, di)['all']
                    if sb is None or rr['F1'] > sb[0]['F1']:
                        sb = (rr, th, di)
            per_best[s_nm] = f"F1={sb[0]['F1']:.4f}(t={sb[1]},d={sb[2]})"
        print(f"OOF {a.tag}: all F1={r['F1']:.4f} (thr={thr},dist={dist}) | by_src={ {k: round(v['F1'], 4) for k, v in bys.items()}} | per_src={per_best}", flush=True)
    else:
        test = load_mv2d_v2('test', a.sources, cache_dir=a.cache)
        gdata_tr = prepare_gpu_mv2d_mv2(trees, ids, mu, sd, dev)
        ps_pk = {i: np.zeros(len(test[i]['zb']), dtype=np.float64) for i in test}
        ps_ht = {i: np.zeros(len(test[i]['zb']), dtype=np.float64) for i in test}
        t0 = time.time()
        for s in range(a.seeds):
            net = train_mv2d_mv2(gdata_tr, a.epochs, a.steps, a.bs, dev, seed=s, width=a.width)
            for i in test:
                pk, ht = predict_mv2d_mv2(net, test[i], mu, sd, dev)
                ps_pk[i] += pk / a.seeds
                ps_ht[i] += ht / a.seeds
            del net
        np.savez_compressed(ROOT / 'preds' / f'test_heat_{a.tag}.npz', **{k: v.astype(np.float32) for k, v in ps_pk.items()})
        np.savez_compressed(ROOT / 'preds' / f'test_heat_{a.tag}_hit.npz', **{k: v.astype(np.float32) for k, v in ps_ht.items()})
        print(f'Saved test_heat_{a.tag}{{,_hit}}.npz ({len(ps_pk)} trees) in {time.time() - t0:.1f}s', flush=True)


# ==========================================================================
# Stage module: whorl_mv2d_v3.py (mv3)
# ==========================================================================

os.environ['PYTHONWARNINGS'] = 'ignore'

torch.backends.cudnn.benchmark = False

CROP_mv3 = 1024

class Res2DLight_mv3(nn.Module):

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.proj = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        self.c1 = nn.Conv2d(c_out, c_out, (3, 3), padding=(1, 1))
        self.g1 = nn.GroupNorm(4, c_out)
        self.c2 = nn.Conv2d(c_out, c_out, (5, 3), padding=(2, 1))
        self.g2 = nn.GroupNorm(4, c_out)

    def forward(self, x):
        h0 = self.proj(x)
        h = F.gelu(self.g1(self.c1(h0)))
        h = self.g2(self.c2(h))
        return F.gelu(h0 + h)

class Res1D_mv3(nn.Module):

    def __init__(self, w: int, k: int=5, dil: int=1):
        super().__init__()
        p = dil * (k // 2)
        self.c1 = nn.Conv1d(w, w, k, padding=p, dilation=dil)
        self.n1 = nn.GroupNorm(8, w)
        self.c2 = nn.Conv1d(w, w, k, padding=p, dilation=dil)
        self.n2 = nn.GroupNorm(8, w)

    def forward(self, x):
        h = F.gelu(self.n1(self.c1(x)))
        h = self.n2(self.c2(h))
        return F.gelu(x + h)

class MV2DNetV3(nn.Module):
    """Multi-View 2D pure-geometry + 3D-wood predictor with L*R symmetry + view pool + 1D ResUNet-BiGRU."""

    def __init__(self, in_ch: int=5, width: int=96):
        super().__init__()
        self.s1 = nn.Sequential(Res2DLight_mv3(in_ch, 24), nn.AvgPool2d((1, 2)), Res2DLight_mv3(24, 36), nn.AvgPool2d((1, 2)), Res2DLight_mv3(36, 48))
        self.sym = nn.Conv1d(48 * 4, 96, 1)
        self.fuse = nn.Sequential(nn.Conv1d(96 * 2 + 3, width, 1), nn.GroupNorm(8, width), nn.GELU())
        self.blocks = nn.Sequential(Res1D_mv3(width, 5, 1), Res1D_mv3(width, 5, 2), Res1D_mv3(width, 5, 4))
        self.d1 = nn.Conv1d(width, width, 5, stride=2, padding=2)
        self.b1 = nn.Sequential(Res1D_mv3(width, 5, 1), Res1D_mv3(width, 5, 2))
        self.d2 = nn.Conv1d(width, width, 5, stride=2, padding=2)
        self.b2 = nn.Sequential(Res1D_mv3(width, 5, 1), Res1D_mv3(width, 5, 2))
        self.u2 = nn.ConvTranspose1d(width, width, 4, stride=2, padding=1)
        self.m2 = nn.Conv1d(2 * width, width, 3, padding=1)
        self.b2u = Res1D_mv3(width, 5, 1)
        self.u1 = nn.ConvTranspose1d(width, width, 4, stride=2, padding=1)
        self.m1 = nn.Conv1d(2 * width, width, 3, padding=1)
        self.b1u = Res1D_mv3(width, 5, 1)
        self.gru = nn.GRU(width, width // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.gn = nn.GroupNorm(8, width)
        self.out = nn.Sequential(nn.Conv1d(width, width // 2, 3, padding=1), nn.GELU(), nn.Conv1d(width // 2, 1, 1))

    def forward(self, mv_seq, pos):
        B, L, V, C, U = mv_seq.shape
        x = mv_seq.permute(0, 2, 3, 1, 4).reshape(B * V, C, L, U)
        x = self.s1(x)
        u_half = x.shape[-1] // 2
        xl = torch.flip(x[..., :u_half], dims=(-1,))
        xr = x[..., u_half:]
        sym_sum = (xl + xr).mean(dim=-1)
        sym_prod = (xl * xr).mean(dim=-1)
        lr_all = x.amax(dim=-1)
        lr_std = x.float().std(dim=-1, unbiased=False).to(x.dtype)
        vf = F.gelu(self.sym(torch.cat([sym_sum, sym_prod, lr_all, lr_std], dim=1)))
        vf = vf.view(B, V, -1, L)
        v_mean = vf.mean(dim=1)
        v_max = vf.amax(dim=1)
        h = self.blocks(self.fuse(torch.cat([v_mean, v_max, pos], dim=1)))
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

def _pos1d_mv3(zb, H):
    return np.stack([zb / max(H, 1.0), np.clip(H - zb, 0.0, 40.0) / 10.0, np.full_like(zb, H / 25.0)], axis=0).astype(np.float32)

def load_mv_trees(split: str, refs=None):
    trees = {}
    for f in sorted((ROOT / 'cache_mv2d_v3' / split).glob('*.npz')):
        tid = f.stem
        if SD.source_of(tid) not in ('FI', 'SE'):
            continue
        d = np.load(f)
        Z = np.sort(refs.get(tid, np.zeros(0))) if refs is not None else np.zeros(0)
        trees[tid] = dict(mv=d['mv'], zb=d['zb'].astype(np.float32), H=float(d['H']), Z=Z.astype(np.float32))
    return trees

def compute_norm_stats_mv3(trees, ids):
    c = trees[ids[0]]['mv'].shape[1]
    s1 = np.zeros(c, dtype=np.float64)
    s2 = np.zeros(c, dtype=np.float64)
    n = 0
    for tid in ids:
        arr = trees[tid]['mv'].astype(np.float64)
        s1 += arr.sum(axis=(0, 2, 3))
        s2 += (arr * arr).sum(axis=(0, 2, 3))
        n += arr.shape[0] * arr.shape[2] * arr.shape[3]
    mu = (s1 / max(n, 1)).astype(np.float32)
    sd = np.sqrt(np.maximum(s2 / max(n, 1) - mu * mu, 1e-06)).astype(np.float32)
    return (mu, sd)

def prepare_gpu_mv(trees, ids, mu, sd, sigma_fi, sigma_se, dev):
    N = len(ids)
    V, C, _, U = trees[ids[0]]['mv'].shape
    lens_np = np.array([len(trees[i]['zb']) for i in ids], dtype=np.int64)
    Lmax = max(int(lens_np.max()), CROP_mv3)
    MV_pad = np.zeros((N, Lmax, V, C, U), dtype=np.float16)
    P_pad = np.zeros((N, Lmax, 3), dtype=np.float32)
    z0_np = np.zeros(N, dtype=np.float32)
    sig_np = np.zeros(N, dtype=np.float32)
    is_se_np = np.zeros(N, dtype=np.bool_)
    max_z = max((len(trees[i]['Z']) for i in ids), default=1)
    max_z = max(max_z, 1)
    Z_pad = np.full((N, max_z), 1000000.0, dtype=np.float32)
    binw = float(trees[ids[0]]['zb'][1] - trees[ids[0]]['zb'][0])
    mu_r = mu[None, :, None, None]
    sd_r = sd[None, :, None, None]
    for k, tid in enumerate(ids):
        t = trees[tid]
        n = len(t['zb'])
        normed = ((t['mv'].astype(np.float32) - mu_r) / sd_r).astype(np.float16)
        MV_pad[k, :n] = np.transpose(normed, (2, 0, 1, 3))
        P_pad[k, :n] = _pos1d_mv3(t['zb'], t['H']).T
        z0_np[k] = float(t['zb'][0])
        is_se = SD.source_of(tid) == 'SE'
        is_se_np[k] = is_se
        sig_np[k] = sigma_se if is_se else sigma_fi
        if len(t['Z']):
            Z_pad[k, :len(t['Z'])] = t['Z']
    return dict(MV=torch.from_numpy(MV_pad).to(dev), P=torch.from_numpy(P_pad).to(dev), lens=torch.from_numpy(lens_np).to(dev), Z=torch.from_numpy(Z_pad).to(dev), z0=torch.from_numpy(z0_np).to(dev), sig=torch.from_numpy(sig_np).to(dev), is_se=is_se_np, binw=binw, Lmax=Lmax, N=N, V=V, C=C)

@torch.no_grad()
def batches_gpu_mv(gdata, sample_probs, bs, stretch, dev):
    N, Lmax = (gdata['N'], gdata['Lmax'])
    lens = gdata['lens']
    idx = torch.multinomial(sample_probs, bs, replacement=True)
    f = 1.0 + stretch * (2.0 * torch.rand(bs, device=dev) - 1.0) if stretch > 0 else torch.ones(bs, device=dev)
    span = CROP_mv3 / f
    max_s = torch.clamp(lens[idx].float() - 1.0 - span, min=0.0)
    s0 = torch.rand(bs, device=dev) * max_s
    ar = torch.arange(CROP_mv3, device=dev, dtype=torch.float32)[None, :]
    u = s0[:, None] + ar / f[:, None]
    valid = (u <= lens[idx].float()[:, None] - 1.0).float()
    u_c = torch.clamp(u, min=0.0, max=float(Lmax - 1))
    i0 = torch.minimum(u_c.long(), torch.clamp(lens[idx][:, None] - 2, min=0))
    i1 = torch.clamp(i0 + 1, max=Lmax - 1)
    w_ = u_c - i0.float()
    MV_t = gdata['MV']
    b_idx = idx[:, None]
    mv0 = MV_t[b_idx, i0].bfloat16()
    mv1 = MV_t[b_idx, i1].bfloat16()
    w_bf = w_.bfloat16()[:, :, None, None, None]
    xb = mv0 * (1.0 - w_bf) + mv1 * w_bf
    V = xb.shape[2]
    for bi in range(bs):
        sh = int(torch.randint(0, V, (1,), device=dev).item())
        if sh:
            xb[bi] = torch.roll(xb[bi], shifts=sh, dims=1)
        if torch.rand(1, device=dev).item() < 0.5:
            xb[bi] = torch.flip(xb[bi], dims=(-1,))
    if torch.rand(1, device=dev).item() < 0.8:
        xb = xb + 0.04 * torch.randn_like(xb)
    P_t = gdata['P']
    p0 = P_t[b_idx, i0]
    p1 = P_t[b_idx, i1]
    pb = (p0 * (1.0 - w_[:, :, None]) + p1 * w_[:, :, None]).transpose(1, 2)
    zb = gdata['z0'][idx][:, None] + u * gdata['binw']
    Z_sub = gdata['Z'][idx]
    dist = torch.abs(zb[:, :, None] - Z_sub[:, None, :]) / (f[:, None, None] * gdata['sig'][idx][:, None, None])
    y_tgt = torch.exp(-0.5 * dist ** 2).amax(dim=-1) * valid
    return (xb, pb, y_tgt, valid)

def train_mv2d_v3(trees, tr_ids, mu, sd, epochs, dev, seed, steps_per_epoch, bs, se_weight, sigma_fi, sigma_se):
    torch.manual_seed(seed)
    np.random.seed(seed)
    gdata = prepare_gpu_mv(trees, tr_ids, mu, sd, sigma_fi, sigma_se, dev)
    n_se = int(gdata['is_se'].sum())
    n_fi = int((~gdata['is_se']).sum())
    w_se = se_weight / max(n_se, 1)
    w_fi = (1.0 - se_weight) / max(n_fi, 1)
    probs = torch.tensor([w_se if s else w_fi for s in gdata['is_se']], dtype=torch.float32, device=dev)
    net = MV2DNetV3(in_ch=gdata['C'], width=96).to(dev)
    ema = MV2DNetV3(in_ch=gdata['C'], width=96).to(dev)
    ema.load_state_dict(net.state_dict())
    ema.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.0002)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0025, total_steps=epochs * steps_per_epoch, pct_start=0.1)
    for _ in range(epochs):
        net.train()
        for _ in range(steps_per_epoch):
            xb, pb, yb, vb = batches_gpu_mv(gdata, probs, bs, stretch=0.08, dev=dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                logits = net(xb, pb)
                loss = (F.binary_cross_entropy_with_logits(logits, yb.to(logits.dtype), reduction='none') * vb).sum() / vb.sum().clamp_min(1.0)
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
def predict_mv2d_v3(net, tree, mu, sd, dev):
    net.eval()
    raw = tree['mv'].astype(np.float32)
    normed = (raw - mu[None, :, None, None]) / sd[None, :, None, None]
    x_seq = torch.from_numpy(np.transpose(normed, (2, 0, 1, 3))).to(dev)
    p_seq = torch.from_numpy(_pos1d_mv3(tree['zb'], tree['H'])).unsqueeze(0).to(dev)
    L = x_seq.shape[0]
    acc = np.zeros(L, dtype=np.float64)
    n_tta = 0
    for sf in (0.96, 1.0, 1.04):
        Ls = max(16, int(round(L * sf)))
        if Ls == L:
            xs = x_seq.unsqueeze(0)
            ps = p_seq
        else:
            V, C, U = (x_seq.shape[1], x_seq.shape[2], x_seq.shape[3])
            xf = x_seq.permute(1, 2, 3, 0).reshape(1, V * C * U, L)
            xs = F.interpolate(xf, size=Ls, mode='linear', align_corners=False).reshape(1, V, C, U, Ls).permute(0, 4, 1, 2, 3)
            ps = F.interpolate(p_seq, size=Ls, mode='linear', align_corners=False)
        pad = (4 - Ls % 4) % 4
        x_in = F.pad(xs, (0, 0, 0, 0, 0, 0, 0, pad)) if pad else xs
        p_in = F.pad(ps, (0, pad)) if pad else ps
        for flip_u in (False, True):
            xi = torch.flip(x_in, dims=(-1,)) if flip_u else x_in
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                pr = torch.sigmoid(net(xi.bfloat16(), p_in))[:, :Ls]
            if Ls != L:
                pr = F.interpolate(pr.unsqueeze(1), size=L, mode='linear', align_corners=False).squeeze(1)
            acc += pr[0].float().cpu().numpy()
            n_tta += 1
    return (acc / n_tta).astype(np.float32)

def paired_grp_splits(ids):
    fi_plots = sorted({EV7.group_of(t) for t in ids if SD.source_of(t) == 'FI'})
    se_sites = sorted({EV7.group_of(t) for t in ids if SD.source_of(t) == 'SE'})
    n_folds = max(len(fi_plots), len(se_sites))
    test_sets = {}
    for f in range(n_folds):
        hold = set()
        if f < len(fi_plots):
            hold.add(fi_plots[f])
        if f < len(se_sites):
            hold.add(se_sites[f])
        test_sets[f] = [t for t in ids if EV7.group_of(t) in hold]
    return test_sets

def eval_solo_and_bias(oof, trees, refs):
    from scipy.optimize import linear_sum_assignment
    for src in ('FI', 'SE'):
        ks = sorted((k for k in oof if SD.source_of(k) == src and k in refs))
        best_f1, best_td, best_pr = (-1.0, None, None)
        for thr in (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45):
            for dist in (4, 6, 8, 10, 12, 16):
                prfs = [S.tree_prf(W.peaks(oof[k], trees[k]['zb'], thr, dist), refs[k]) for k in ks]
                mf1 = float(np.mean([p[2] for p in prfs]))
                if mf1 > best_f1:
                    best_f1 = mf1
                    best_td = (thr, dist)
                    best_pr = (float(np.mean([p[0] for p in prfs])), float(np.mean([p[1] for p in prfs])))
        dzs = []
        thr_b, dist_b = best_td
        for k in ks:
            pz = W.peaks(oof[k], trees[k]['zb'], thr_b, dist_b)
            gt = np.sort(refs[k])
            if len(pz) and len(gt):
                D = np.abs(pz[:, None] - gt[None, :])
                C = np.where(D <= 0.05 + 1e-09, D, 1000.0)
                r_i, c_i = linear_sum_assignment(C)
                for ri, ci in zip(r_i, c_i):
                    if D[ri, ci] <= 0.05 + 1e-09:
                        dzs.append(float(pz[ri] - gt[ci]))
        med_dz = float(np.median(dzs)) if dzs else np.nan
        print(f'  Solo {src}: F1={best_f1:.4f} (P={best_pr[0]:.3f} R={best_pr[1]:.3f}) thr={best_td[0]} dist={best_td[1]} | matched n={len(dzs)} med_dZ={med_dz:+.4f}m', flush=True)

def main_mv3():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['cv', 'fit', 'predict'])
    ap.add_argument('--split', choices=['5f', 'grp'], default='5f')
    ap.add_argument('--epochs', type=int, default=55)
    ap.add_argument('--steps', type=int, default=25)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--se-weight', type=float, default=0.35)
    ap.add_argument('--sigma-fi', type=float, default=0.03)
    ap.add_argument('--sigma-se', type=float, default=0.025)
    ap.add_argument('--tag', default='mv2d_tls3')
    ap.add_argument('--ckpts', default='')
    a = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    (ROOT / 'preds').mkdir(exist_ok=True)
    t0 = time.time()
    if a.mode == 'predict':
        ckpt = torch.load(a.ckpts, map_location='cpu', weights_only=False)
        mu, sd, in_ch = (ckpt['mu'], ckpt['sd'], int(ckpt['in_ch']))
        test_trees = load_mv_trees('test')
        tids = sorted(test_trees)
        ps = {i: np.zeros(len(test_trees[i]['zb']), dtype=np.float32) for i in tids}
        n_s = len(ckpt['states'])
        for si, st in enumerate(ckpt['states']):
            net = MV2DNetV3(in_ch=in_ch, width=96).to(dev)
            net.load_state_dict({k: v.to(dev) for k, v in st.items()})
            for i in tids:
                ps[i] += predict_mv2d_v3(net, test_trees[i], mu, sd, dev) / n_s
            print(f'[{a.tag}] predict ckpt {si} {time.time() - t0:.1f}s', flush=True)
        out_p = ROOT / 'preds' / f'test_heat_{a.tag}.npz'
        np.savez_compressed(out_p, **{k: v.astype(np.float32) for k, v in ps.items()})
        print(f'Saved {out_p} ({len(ps)} trees) in {time.time() - t0:.1f}s', flush=True)
        return
    b = pd.read_csv(DATA / 'train' / 'branch_references.csv')
    b['TreeID'] = b['TreeID'].astype(str)
    refs = {k: g['Z'].values for k, g in b.groupby('TreeID')}
    trees = load_mv_trees('train', refs)
    ids = sorted(trees)
    mu, sd = compute_norm_stats_mv3(trees, ids)
    if a.mode == 'cv':
        if a.split == '5f':
            fold = E.grids()['fold']
            folds_map = {f: [i for i in ids if fold[i] == f] for f in range(5)}
        else:
            folds_map = paired_grp_splits(ids)
        oof = {}
        for f_k, te_ids in sorted(folds_map.items()):
            te_set = set(te_ids)
            tr_ids = [i for i in ids if i not in te_set]
            ps = {i: np.zeros(len(trees[i]['zb']), dtype=np.float32) for i in te_ids}
            for s in range(a.seed0, a.seed0 + a.seeds):
                net = train_mv2d_v3(trees, tr_ids, mu, sd, a.epochs, dev, seed=s + 100 * f_k, steps_per_epoch=a.steps, bs=a.bs, se_weight=a.se_weight, sigma_fi=a.sigma_fi, sigma_se=a.sigma_se)
                for i in te_ids:
                    ps[i] += predict_mv2d_v3(net, trees[i], mu, sd, dev) / a.seeds
            oof.update(ps)
            print(f'[{a.tag}] fold {f_k}/{len(folds_map)} ({len(te_ids)} te) {time.time() - t0:.1f}s', flush=True)
        out_p = ROOT / 'preds' / f'oof_{a.tag}.npz'
        np.savez_compressed(out_p, **{k: v.astype(np.float32) for k, v in oof.items()})
        print(f'Saved {out_p} in {time.time() - t0:.1f}s', flush=True)
        eval_solo_and_bias(oof, trees, refs)
    else:
        if a.ckpts:
            states = []
            for s in range(a.seed0, a.seed0 + a.seeds):
                net = train_mv2d_v3(trees, ids, mu, sd, a.epochs, dev, seed=s + 777, steps_per_epoch=a.steps, bs=a.bs, se_weight=a.se_weight, sigma_fi=a.sigma_fi, sigma_se=a.sigma_se)
                states.append({k: v.cpu() for k, v in net.state_dict().items()})
                print(f'[{a.tag}] fit seed {s} {time.time() - t0:.1f}s', flush=True)
            torch.save({'mu': mu, 'sd': sd, 'in_ch': int(len(mu)), 'states': states}, a.ckpts)
            print(f'Saved checkpoints to {a.ckpts} in {time.time() - t0:.1f}s', flush=True)
            return
        test_trees = load_mv_trees('test')
        tids = sorted(test_trees)
        ps = {i: np.zeros(len(test_trees[i]['zb']), dtype=np.float32) for i in tids}
        for s in range(a.seed0, a.seed0 + a.seeds):
            net = train_mv2d_v3(trees, ids, mu, sd, a.epochs, dev, seed=s + 777, steps_per_epoch=a.steps, bs=a.bs, se_weight=a.se_weight, sigma_fi=a.sigma_fi, sigma_se=a.sigma_se)
            for i in tids:
                ps[i] += predict_mv2d_v3(net, test_trees[i], mu, sd, dev) / a.seeds
            print(f'[{a.tag}] fit seed {s} {time.time() - t0:.1f}s', flush=True)
        out_p = ROOT / 'preds' / f'test_heat_{a.tag}.npz'
        np.savez_compressed(out_p, **{k: v.astype(np.float32) for k, v in ps.items()})
        print(f'Saved {out_p} ({len(ps)} trees) in {time.time() - t0:.1f}s', flush=True)


# ==========================================================================
# Stage module: whorl_mv2d_v4.py (mv4)
# ==========================================================================

'MV2DNetV4: Vertical-Scale-Jittered & Upper-Crown-Biased 6-View Geometry+3D Detector.\n\nUpgrades over whorl_mv2d_v3:\n1. Per-species Z-scale augmentation (`FI: 0.85..1.15x`, `SE: 0.60..1.20x`) with consistent scaling\n   of height-positional channels (`H - zb`, `H/25`) and output-space Gaussian target width `sigma`\n   so tall SE trees (`18-22 m`) explicitly teach young test SE whorl spacing (`6-13 m`).\n2. Upper-crown crop bias (`30%` of batches sampled from `z >= 0.45*H`) boosting thin upper-crown\n   detection (targeting SE top-of-crown blackouts and upper FI recall).\n3. SE-balanced sampling (`se_weight = 0.75`) + direct 5-fold bagged test export (`--save-test`)\n   during `5f` CV so test predictions align 1-to-1 with 5f OOF without extra training.\n\nUsage:\n  e:\\coda\\.venv\\Scripts\\python.exe src/whorl_mv2d_v4.py cv --split 5f  --save-test --tag mv2d_tls4_ms\n  e:\\coda\\.venv\\Scripts\\python.exe src/whorl_mv2d_v4.py cv --split grp --tag mv2d_tls4_ms\n'

os.environ['PYTHONWARNINGS'] = 'ignore'

torch.backends.cudnn.benchmark = False

CROP_mv4 = CROP_mv3

def prepare_gpu_mv4(trees, ids, mu, sd, sigma_fi, sigma_se, dev):
    gdata = prepare_gpu_mv(trees, ids, mu, sd, sigma_fi, sigma_se, dev)
    gdata['is_se_dev'] = torch.from_numpy(gdata['is_se']).to(dev)
    return gdata

@torch.no_grad()
def batches_gpu_mv4(gdata, sample_probs, bs, upper_prob, dev):
    N, Lmax = (gdata['N'], gdata['Lmax'])
    lens = gdata['lens']
    idx = torch.multinomial(sample_probs, bs, replacement=True)
    is_se_b = gdata['is_se_dev'][idx]
    u_sc = torch.rand(bs, device=dev)
    f = torch.where(is_se_b, 0.6 + 0.6 * u_sc, 0.85 + 0.3 * u_sc)
    lens_f = lens[idx].float()
    span = CROP_mv4 / f
    max_s = torch.clamp(lens_f - 1.0 - span, min=0.0)
    lo_up = torch.minimum(0.45 * lens_f, max_s)
    r_pos = torch.rand(bs, device=dev)
    use_up = torch.rand(bs, device=dev) < upper_prob
    s0_rand = r_pos * max_s
    s0_up = lo_up + r_pos * (max_s - lo_up)
    s0 = torch.where(use_up, s0_up, s0_rand)
    ar = torch.arange(CROP_mv4, device=dev, dtype=torch.float32)[None, :]
    u = s0[:, None] + ar / f[:, None]
    valid = (u <= lens_f[:, None] - 1.0).float()
    u_c = torch.clamp(u, min=0.0, max=float(Lmax - 1))
    i0 = torch.minimum(u_c.long(), torch.clamp(lens[idx][:, None] - 2, min=0))
    i1 = torch.clamp(i0 + 1, max=Lmax - 1)
    w_ = u_c - i0.float()
    MV_t = gdata['MV']
    b_idx = idx[:, None]
    mv0 = MV_t[b_idx, i0].bfloat16()
    mv1 = MV_t[b_idx, i1].bfloat16()
    w_bf = w_.bfloat16()[:, :, None, None, None]
    xb = mv0 * (1.0 - w_bf) + mv1 * w_bf
    V = xb.shape[2]
    for bi in range(bs):
        sh = int(torch.randint(0, V, (1,), device=dev).item())
        if sh:
            xb[bi] = torch.roll(xb[bi], shifts=sh, dims=1)
        if torch.rand(1, device=dev).item() < 0.5:
            xb[bi] = torch.flip(xb[bi], dims=(-1,))
    if torch.rand(1, device=dev).item() < 0.8:
        xb = xb + 0.04 * torch.randn_like(xb)
    P_t = gdata['P']
    p0 = P_t[b_idx, i0]
    p1 = P_t[b_idx, i1]
    pb = (p0 * (1.0 - w_[:, :, None]) + p1 * w_[:, :, None]).transpose(1, 2).clone()
    pb[:, 1, :] = torch.clamp(pb[:, 1, :] * f[:, None], 0.0, 4.0)
    pb[:, 2, :] = pb[:, 2, :] * f[:, None]
    zb = gdata['z0'][idx][:, None] + u * gdata['binw']
    Z_sub = gdata['Z'][idx]
    dist = torch.abs(zb[:, :, None] - Z_sub[:, None, :]) * f[:, None, None] / gdata['sig'][idx][:, None, None]
    y_tgt = torch.exp(-0.5 * dist ** 2).amax(dim=-1) * valid
    return (xb, pb, y_tgt, valid)

def train_mv2d_v4(trees, tr_ids, mu, sd, epochs, dev, seed, steps_per_epoch, bs, se_weight, sigma_fi, sigma_se, upper_prob=0.3, gdata=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if gdata is None:
        gdata = prepare_gpu_mv4(trees, tr_ids, mu, sd, sigma_fi, sigma_se, dev)
    n_se = int(gdata['is_se'].sum())
    n_fi = int((~gdata['is_se']).sum())
    w_se = se_weight / max(n_se, 1)
    w_fi = (1.0 - se_weight) / max(n_fi, 1)
    probs = torch.tensor([w_se if s else w_fi for s in gdata['is_se']], dtype=torch.float32, device=dev)
    net = MV2DNetV3(in_ch=gdata['C'], width=96).to(dev)
    ema = MV2DNetV3(in_ch=gdata['C'], width=96).to(dev)
    ema.load_state_dict(net.state_dict())
    ema.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.0002)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0025, total_steps=epochs * steps_per_epoch, pct_start=0.1)
    for _ in range(epochs):
        net.train()
        for _ in range(steps_per_epoch):
            xb, pb, yb, vb = batches_gpu_mv4(gdata, probs, bs, upper_prob=upper_prob, dev=dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                logits = net(xb, pb)
                loss = (F.binary_cross_entropy_with_logits(logits, yb.to(logits.dtype), reduction='none') * vb).sum() / vb.sum().clamp_min(1.0)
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
def predict_mv2d_v4(net, tree, mu, sd, dev):
    net.eval()
    raw = tree['mv'].astype(np.float32)
    normed = (raw - mu[None, :, None, None]) / sd[None, :, None, None]
    x_seq = torch.from_numpy(np.transpose(normed, (2, 0, 1, 3))).to(dev)
    p_seq = torch.from_numpy(_pos1d_mv3(tree['zb'], tree['H'])).unsqueeze(0).to(dev)
    L = x_seq.shape[0]
    acc = np.zeros(L, dtype=np.float64)
    n_tta = 0
    for sf in (0.95, 1.0, 1.05):
        Ls = max(16, int(round(L * sf)))
        if Ls == L:
            xs = x_seq.unsqueeze(0)
            ps = p_seq
        else:
            V, C, U = (x_seq.shape[1], x_seq.shape[2], x_seq.shape[3])
            xf = x_seq.permute(1, 2, 3, 0).reshape(1, V * C * U, L)
            xs = F.interpolate(xf, size=Ls, mode='linear', align_corners=False).reshape(1, V, C, U, Ls).permute(0, 4, 1, 2, 3)
            ps = F.interpolate(p_seq, size=Ls, mode='linear', align_corners=False)
        pad = (4 - Ls % 4) % 4
        x_in = F.pad(xs, (0, 0, 0, 0, 0, 0, 0, pad)) if pad else xs
        p_in = F.pad(ps, (0, pad)) if pad else ps
        for flip_u in (False, True):
            xi = torch.flip(x_in, dims=(-1,)) if flip_u else x_in
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                pr = torch.sigmoid(net(xi.bfloat16(), p_in))[:, :Ls]
            if Ls != L:
                pr = F.interpolate(pr.unsqueeze(1), size=L, mode='linear', align_corners=False).squeeze(1)
            acc += pr[0].float().cpu().numpy()
            n_tta += 1
    return (acc / n_tta).astype(np.float32)

def main_mv4():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['cv', 'fit'])
    ap.add_argument('--split', choices=['5f', 'grp'], default='5f')
    ap.add_argument('--epochs', type=int, default=45)
    ap.add_argument('--steps', type=int, default=25)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--se-weight', type=float, default=0.75)
    ap.add_argument('--sigma-fi', type=float, default=0.03)
    ap.add_argument('--sigma-se', type=float, default=0.024)
    ap.add_argument('--upper-prob', type=float, default=0.3)
    ap.add_argument('--save-test', action='store_true')
    ap.add_argument('--tag', default='mv2d_tls4_ms')
    a = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    (ROOT / 'preds').mkdir(exist_ok=True)
    t0 = time.time()
    b = pd.read_csv(DATA / 'train' / 'branch_references.csv')
    b['TreeID'] = b['TreeID'].astype(str)
    refs = {k: g['Z'].values for k, g in b.groupby('TreeID')}
    trees = load_mv_trees('train', refs)
    ids = sorted(trees)
    mu, sd = compute_norm_stats_mv3(trees, ids)
    if a.mode == 'cv':
        if a.split == '5f':
            fold = E.grids()['fold']
            folds_map = {f: [i for i in ids if fold[i] == f] for f in range(5)}
        else:
            folds_map = paired_grp_splits(ids)
        test_trees = load_mv_trees('test') if a.save_test else None
        te_ids_all = sorted(test_trees) if test_trees is not None else []
        ps_te = {i: np.zeros(len(test_trees[i]['zb']), dtype=np.float64) for i in te_ids_all} if test_trees is not None else None
        n_te_models = len(folds_map) * a.seeds
        oof = {}
        for f_k, te_ids in sorted(folds_map.items()):
            te_set = set(te_ids)
            tr_ids = [i for i in ids if i not in te_set]
            gdata = prepare_gpu_mv4(trees, tr_ids, mu, sd, a.sigma_fi, a.sigma_se, dev)
            ps = {i: np.zeros(len(trees[i]['zb']), dtype=np.float32) for i in te_ids}
            for s in range(a.seed0, a.seed0 + a.seeds):
                net = train_mv2d_v4(trees, tr_ids, mu, sd, a.epochs, dev, seed=s + 100 * f_k, steps_per_epoch=a.steps, bs=a.bs, se_weight=a.se_weight, sigma_fi=a.sigma_fi, sigma_se=a.sigma_se, upper_prob=a.upper_prob, gdata=gdata)
                for i in te_ids:
                    ps[i] += predict_mv2d_v4(net, trees[i], mu, sd, dev) / a.seeds
                if ps_te is not None:
                    for i in te_ids_all:
                        ps_te[i] += predict_mv2d_v4(net, test_trees[i], mu, sd, dev) / n_te_models
            del gdata
            torch.cuda.empty_cache()
            oof.update(ps)
            print(f'[{a.tag}] {a.split} fold {f_k + 1}/{len(folds_map)} ({len(te_ids)} te) {time.time() - t0:.1f}s', flush=True)
        out_name = f'oof_{a.tag}_grp.npz' if a.split == 'grp' and (not a.tag.endswith('_grp')) else f'oof_{a.tag}.npz'
        out_p = ROOT / 'preds' / out_name
        np.savez_compressed(out_p, **{k: v.astype(np.float32) for k, v in oof.items()})
        print(f'Saved {out_p} ({len(oof)} trees) in {time.time() - t0:.1f}s', flush=True)
        eval_solo_and_bias(oof, trees, refs)
        if ps_te is not None:
            te_p = ROOT / 'preds' / f'test_heat_{a.tag}.npz'
            np.savez_compressed(te_p, **{k: v.astype(np.float32) for k, v in ps_te.items()})
            print(f'Saved 5-fold bagged {te_p} ({len(ps_te)} trees) in {time.time() - t0:.1f}s', flush=True)
    else:
        test_trees = load_mv_trees('test')
        tids = sorted(test_trees)
        gdata = prepare_gpu_mv4(trees, ids, mu, sd, a.sigma_fi, a.sigma_se, dev)
        ps = {i: np.zeros(len(test_trees[i]['zb']), dtype=np.float32) for i in tids}
        for s in range(a.seed0, a.seed0 + a.seeds):
            net = train_mv2d_v4(trees, ids, mu, sd, a.epochs, dev, seed=s + 777, steps_per_epoch=a.steps, bs=a.bs, se_weight=a.se_weight, sigma_fi=a.sigma_fi, sigma_se=a.sigma_se, upper_prob=a.upper_prob, gdata=gdata)
            for i in tids:
                ps[i] += predict_mv2d_v4(net, test_trees[i], mu, sd, dev) / a.seeds
            print(f'[{a.tag}] fit seed {s} {time.time() - t0:.1f}s', flush=True)
        out_p = ROOT / 'preds' / f'test_heat_{a.tag}.npz'
        np.savez_compressed(out_p, **{k: v.astype(np.float32) for k, v in ps.items()})
        print(f'Saved {out_p} ({len(ps)} trees) in {time.time() - t0:.1f}s', flush=True)

MV1 = SimpleNamespace(CROP=CROP_mv1, MV2DNet=MV2DNet, Res1D=Res1D_mv1, Res2DLight=Res2DLight_mv1, SIGMA=SIGMA, _pos1d=_pos1d_mv1, batches_gpu_mv2d=batches_gpu_mv2d_mv1, compute_norm_stats=compute_norm_stats_mv1, load_mv2d=load_mv2d, main=main_mv1, predict_mv2d=predict_mv2d_mv1, prepare_gpu_mv2d=prepare_gpu_mv2d_mv1, source_match=source_match, train_mv2d=train_mv2d_mv1)
MV2 = SimpleNamespace(CROP=CROP_mv2, MV2DNetV2=MV2DNetV2, Res1D=Res1D_mv2, Res2DLight=Res2DLight_mv2, TOL_HIT=TOL_HIT, _pos1d=_pos1d_mv2, batches_gpu_mv2d=batches_gpu_mv2d_mv2, compute_norm_stats=compute_norm_stats_mv2, load_mv2d_v2=load_mv2d_v2, main=main_mv2, predict_mv2d=predict_mv2d_mv2, prepare_gpu_mv2d=prepare_gpu_mv2d_mv2, train_mv2d=train_mv2d_mv2)
MV3 = SimpleNamespace(CROP=CROP_mv3, MV2DNetV3=MV2DNetV3, Res1D=Res1D_mv3, Res2DLight=Res2DLight_mv3, _pos1d=_pos1d_mv3, batches_gpu_mv=batches_gpu_mv, compute_norm_stats=compute_norm_stats_mv3, eval_solo_and_bias=eval_solo_and_bias, load_mv_trees=load_mv_trees, main=main_mv3, paired_grp_splits=paired_grp_splits, predict_mv2d_v3=predict_mv2d_v3, prepare_gpu_mv=prepare_gpu_mv, train_mv2d_v3=train_mv2d_v3)
MV4 = SimpleNamespace(CROP=CROP_mv4, batches_gpu_mv4=batches_gpu_mv4, main=main_mv4, predict_mv2d_v4=predict_mv2d_v4, prepare_gpu_mv4=prepare_gpu_mv4, train_mv2d_v4=train_mv2d_v4)

if __name__ == "__main__":
    if "--stage" not in sys.argv and ("-h" in sys.argv or "--help" in sys.argv):
        print("usage:", Path(sys.argv[0]).name, "--stage {v1,v2,v3,v4} [stage args...]")
        raise SystemExit(0)
    _ap = argparse.ArgumentParser(add_help=False)
    _ap.add_argument("--stage", choices=["v1", "v2", "v3", "v4"], required=True)
    _a, _rest = _ap.parse_known_args()
    sys.argv = [sys.argv[0], *_rest]
    if _a.stage == "v1":
        main_mv1()
    elif _a.stage == "v2":
        main_mv2()
    elif _a.stage == "v3":
        main_mv3()
    elif _a.stage == "v4":
        main_mv4()
