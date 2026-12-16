"""Continuous 3D point-set Set-Transformer & NO 3D-2D-tabular fusion models."""
import os
os.environ["PYTHONWARNINGS"] = "ignore"

import argparse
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
from scipy.ndimage import gaussian_filter1d
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
from core import E
from stem_extract import SD
from train_attach3d import WA
from train_cyl3d import C3D


def _NT():
    from no_legacy_base import NT
    return NT


# ==========================================================================
# Stage module: whorl_pointset3d.py (ps)
# ==========================================================================

'Phase 2 (v18): Continuous 3D Point-Set + Ray-Attachment Backbone (`PointSet3DAttachNet`).\n\n100% geometric (0% intensity), 100% pure FOR-wood weights.\nReads geodesic-pruned `cache_pset_v18/{split}/{tid}.npz` (`P` shape `(L2, 64, 12)` continuous\nvoxel-PCA points in 10-cm overlapping slabs at 2-cm stride) + `preds/geo_prof_v18_{split}.npz`:\n  - Per-slab PointNet++ / Set-Context MLP (`12 -> 48 -> 64`) over continuous `(dr, cos a, sin a, ...)`\n  - 4-head masked Attention Set-Pooling + mean + max + std -> 128-ch 2-cm sequence\n  - Dual-scale 2cm -> 1cm fusion with 24-col `geo_prof_v18` + `pos1d_capped`\n  - Width=112 Multi-Scale Dilated ResUNet + 2-layer BiGRU + dual prob / sub-cm `dz` heads\n  - GPU continuous SO(2) azimuth rotation + point dropout augmentations + top-masked BCE+Dice+dz loss\n\nUsage:\n  e:\\coda\\.venv\\Scripts\\python.exe src/whorl_pointset3d.py cv --split 5f --save-test --tag pset3d_fi --epochs 50 --seeds 3 --se-weight 0.24 --sigma-fi 0.022 --sigma-se 0.020 --upper-prob 0.25\n  e:\\coda\\.venv\\Scripts\\python.exe src/whorl_pointset3d.py cv --split grp --tag pset3d_fi --epochs 50 --seeds 3 --se-weight 0.24 --sigma-fi 0.022 --sigma-se 0.020 --upper-prob 0.25\n'

os.environ['PYTHONWARNINGS'] = 'ignore'

torch.backends.cudnn.benchmark = False

CROP = 1024

CROP2 = 512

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

class PointSet3DAttachNet(nn.Module):
    """True 3D point-set per-slab set-transformer/PointNet++ + dual-scale ResUNet-BiGRU."""

    def __init__(self, pt_ch: int=12, g_ch: int=24, width: int=112, pos_ch: int=3):
        super().__init__()
        self.mlp1 = nn.Sequential(nn.Linear(pt_ch, 32), nn.LayerNorm(32), nn.GELU(), nn.Linear(32, 48), nn.LayerNorm(48), nn.GELU())
        self.proj12 = nn.Linear(48, 64)
        self.mlp2 = nn.Sequential(nn.Linear(48 * 3, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 64), nn.LayerNorm(64), nn.GELU())
        self.att_heads = nn.Sequential(nn.Linear(64, 24), nn.GELU(), nn.Linear(24, 4))
        self.post_set = nn.Sequential(nn.Conv1d(64 * 7, 128, 3, padding=1), nn.GroupNorm(8, 128), nn.GELU())
        self.up2to1 = nn.ConvTranspose1d(128, 96, kernel_size=4, stride=2, padding=1)
        self.g_enc = nn.Sequential(nn.Conv1d(g_ch, 32, 3, padding=1), nn.GroupNorm(4, 32), nn.GELU())
        self.fuse = nn.Sequential(nn.Conv1d(96 + 32 + pos_ch, width, 1), nn.GroupNorm(8, width), nn.GELU())
        self.blocks = nn.Sequential(Res1D(width, 5, 1), Res1D(width, 5, 2), Res1D(width, 5, 4), Res1D(width, 5, 8))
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
        self.out_p = nn.Sequential(nn.Conv1d(width, width // 2, 3, padding=1), nn.GELU(), nn.Conv1d(width // 2, 1, 1))
        self.out_dz = nn.Sequential(nn.Conv1d(width, width // 2, 3, padding=1), nn.GELU(), nn.Conv1d(width // 2, 1, 1))

    def forward(self, p_slab, g_prof, pos):
        L = g_prof.shape[1]
        pad_mask = p_slab.abs().sum(dim=-1) > 1e-06
        mask_f = pad_mask.unsqueeze(-1).to(p_slab.dtype)
        cnt = mask_f.sum(dim=2, keepdim=True).clamp_min(1.0)
        has_pts = pad_mask.any(dim=2, keepdim=True).unsqueeze(-1)
        h1 = self.mlp1(p_slab) * mask_f
        h1_mean = h1.sum(dim=2, keepdim=True) / cnt
        h1_max = torch.where(has_pts, h1.masked_fill(~pad_mask.unsqueeze(-1), -10000.0).amax(dim=2, keepdim=True), torch.zeros_like(h1_mean))
        h1_ctx = torch.cat([h1, (h1 - h1_mean) * mask_f, h1_max.expand_as(h1) * mask_f], dim=-1)
        h2 = (self.mlp2(h1_ctx) + self.proj12(h1)) * mask_f
        att_log = self.att_heads(h2).float().masked_fill(~pad_mask.unsqueeze(-1), -10000.0)
        att_w = torch.softmax(att_log, dim=2) * pad_mask.unsqueeze(-1).float()
        h_att = torch.einsum('blkh,blkc->blhc', att_w, h2.float()).reshape(h2.shape[0], h2.shape[1], -1).to(h2.dtype)
        h2_mean = h2.sum(dim=2) / cnt.squeeze(2) * has_pts.squeeze(-1).to(h2.dtype)
        h2_max = torch.where(has_pts.squeeze(-1), h2.masked_fill(~pad_mask.unsqueeze(-1), -10000.0).amax(dim=2), torch.zeros_like(h2_mean))
        var2 = ((h2.float() - h2_mean.float().unsqueeze(2)) ** 2 * mask_f.float()).sum(dim=2) / cnt.squeeze(2).float()
        h2_std = (torch.sqrt(var2.clamp_min(0.0) + 1e-05) * has_pts.squeeze(-1).float()).to(h2.dtype)
        set_feat = torch.cat([h_att, h2_mean, h2_max, h2_std], dim=-1).permute(0, 2, 1).contiguous()
        s2_feat = self.post_set(set_feat)
        f1 = F.gelu(self.up2to1(s2_feat))
        if f1.shape[-1] != L:
            f1 = F.interpolate(f1, size=L, mode='linear', align_corners=False)
        g1 = self.g_enc(g_prof.transpose(1, 2).contiguous())
        h = self.blocks(self.fuse(torch.cat([f1, g1, pos], dim=1)))
        d1 = self.b1(F.gelu(self.d1(h)))
        d2 = self.b2(F.gelu(self.d2(d1)))
        u2 = self.u2(d2)
        if u2.shape[-1] != d1.shape[-1]:
            u2 = F.interpolate(u2, size=d1.shape[-1], mode='linear', align_corners=False)
        u2 = self.b2u(F.gelu(self.m2(torch.cat([u2, d1], dim=1))))
        u1 = self.u1(u2)
        if u1.shape[-1] != h.shape[-1]:
            u1 = F.interpolate(u1, size=h.shape[-1], mode='linear', align_corners=False)
        h = h + self.b1u(F.gelu(self.m1(torch.cat([u1, h], dim=1))))
        g, _ = self.gru(h.transpose(1, 2))
        h = F.gelu(h + self.gn(g.transpose(1, 2)))
        logit = self.out_p(h).squeeze(1)
        dz_hat = 0.06 * torch.tanh(self.out_dz(h).squeeze(1).float())
        return (logit, dz_hat)

def load_pset_trees(split: str, refs=None):
    gprof = dict(np.load(ROOT / 'preds' / f'geo_prof_v18_{split}.npz'))
    trees = {}
    for f in sorted((ROOT / 'cache_pset_v18' / split).glob('*.npz')):
        tid = f.stem
        if SD.source_of(tid) not in ('FI', 'SE'):
            continue
        d = np.load(f)
        Z = np.sort(refs.get(tid, np.zeros(0))) if refs is not None else np.zeros(0)
        trees[tid] = dict(P=d['P'], G=gprof[f'{tid}_G'].astype(np.float32), zb=d['zb'].astype(np.float32), zb2=d['zb2'].astype(np.float32), H=float(d['H']), Z=Z.astype(np.float32))
    return trees

def compute_norm_stats_pset(trees, ids):
    s1 = np.zeros(12, dtype=np.float64)
    s2 = np.zeros(12, dtype=np.float64)
    n_p = 0
    g1 = np.zeros(24, dtype=np.float64)
    g2 = np.zeros(24, dtype=np.float64)
    n_g = 0
    for tid in ids:
        P = trees[tid]['P'].astype(np.float32)
        m = np.abs(P).sum(axis=-1) > 1e-06
        if m.any():
            Pv = P[m].astype(np.float64)
            s1 += Pv.sum(axis=0)
            s2 += (Pv * Pv).sum(axis=0)
            n_p += len(Pv)
        G = trees[tid]['G'].astype(np.float64)
        g1 += G.sum(axis=0)
        g2 += (G * G).sum(axis=0)
        n_g += len(G)
    mu_p = (s1 / max(n_p, 1)).astype(np.float32)
    sd_p = np.sqrt(np.maximum(s2 / max(n_p, 1) - mu_p * mu_p, 1e-05)).astype(np.float32)
    mu_p[1:3] = 0.0
    sd_p[1:3] = 1.0
    mu_g = (g1 / max(n_g, 1)).astype(np.float32)
    sd_g = np.sqrt(np.maximum(g2 / max(n_g, 1) - mu_g * mu_g, 1e-05)).astype(np.float32)
    return (mu_p, sd_p, mu_g, sd_g)

def prepare_gpu_pset(trees, ids, mu_p, sd_p, mu_g, sd_g, sigma_fi, sigma_se, dev):
    N = len(ids)
    lens_np = np.array([len(trees[i]['zb']) for i in ids], dtype=np.int64)
    lens2_np = np.array([len(trees[i]['zb2']) for i in ids], dtype=np.int64)
    Lmax = max(int(lens_np.max()), CROP)
    L2max = max(int(lens2_np.max()), CROP2)
    _, K, C_p = trees[ids[0]]['P'].shape
    C_g = trees[ids[0]]['G'].shape[1]
    Pt_pad = np.zeros((N, L2max, K, C_p), dtype=np.float16)
    G_pad = np.zeros((N, Lmax, C_g), dtype=np.float16)
    Pos_pad = np.zeros((N, Lmax, 3), dtype=np.float32)
    z0_np = np.zeros(N, dtype=np.float32)
    zmax_gt_np = np.zeros(N, dtype=np.float32)
    max_gt_idx_np = np.zeros(N, dtype=np.float32)
    sig_np = np.zeros(N, dtype=np.float32)
    is_se_np = np.zeros(N, dtype=np.bool_)
    max_z = max((len(trees[i]['Z']) for i in ids), default=1)
    Z_pad = np.full((N, max(max_z, 1)), 1000000.0, dtype=np.float32)
    binw = float(trees[ids[0]]['zb'][1] - trees[ids[0]]['zb'][0])
    for k, tid in enumerate(ids):
        t = trees[tid]
        n = len(t['zb'])
        n2 = len(t['zb2'])
        Pr = t['P'].astype(np.float32)
        m = (np.abs(Pr).sum(axis=-1, keepdims=True) > 1e-06).astype(np.float32)
        Pn = (Pr - mu_p[None, None, :]) / sd_p[None, None, :] * m
        Pt_pad[k, :n2] = Pn.astype(np.float16)
        G_pad[k, :n] = ((t['G'] - mu_g[None, :]) / sd_g[None, :]).astype(np.float16)
        Pos_pad[k, :n] = WA.pos1d_capped(t['zb'], t['H']).T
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
    return dict(Pt=torch.from_numpy(Pt_pad).to(dev), G=torch.from_numpy(G_pad).to(dev), Pos=torch.from_numpy(Pos_pad).to(dev), lens=torch.from_numpy(lens_np).to(dev), lens2=torch.from_numpy(lens2_np).to(dev), Z=torch.from_numpy(Z_pad).to(dev), z0=torch.from_numpy(z0_np).to(dev), z_max_gt=torch.from_numpy(zmax_gt_np).to(dev), max_gt_idx=torch.from_numpy(max_gt_idx_np).to(dev), sig=torch.from_numpy(sig_np).to(dev), is_se=is_se_np, is_se_dev=torch.from_numpy(is_se_np).to(dev), binw=binw, Lmax=Lmax, L2max=L2max, N=N)

@torch.no_grad()
def batches_gpu_pset(gdata, sample_probs, bs, upper_prob, dev):
    N, Lmax, L2max = (gdata['N'], gdata['Lmax'], gdata['L2max'])
    lens, lens2 = (gdata['lens'], gdata['lens2'])
    idx = torch.multinomial(sample_probs, bs, replacement=True)
    is_se_b = gdata['is_se_dev'][idx]
    u_sc = torch.rand(bs, device=dev)
    f = torch.where(is_se_b, 0.78 + 0.38 * u_sc, torch.ones_like(u_sc))
    lens_f = lens[idx].float()
    max_lbl = torch.minimum(lens_f - 1.0, gdata['max_gt_idx'][idx] + 20.0)
    span = CROP / f
    max_s = torch.clamp(max_lbl - span, min=0.0)
    lo_up = torch.minimum(0.45 * gdata['max_gt_idx'][idx], max_s)
    r_pos = torch.rand(bs, device=dev)
    use_up = torch.rand(bs, device=dev) < upper_prob
    s0 = torch.where(use_up, lo_up + r_pos * (max_s - lo_up), r_pos * max_s)
    s0 = torch.where(is_se_b, s0, 2.0 * torch.floor(s0 * 0.5))
    ar = torch.arange(CROP, device=dev, dtype=torch.float32)[None, :]
    u = s0[:, None] + ar / f[:, None]
    zb = gdata['z0'][idx][:, None] + u * gdata['binw']
    valid = ((u <= lens_f[:, None] - 1.0) & (zb <= gdata['z_max_gt'][idx][:, None] + 0.08)).float()
    u_c = torch.clamp(u, min=0.0, max=float(Lmax - 1))
    i0 = torch.minimum(u_c.long(), torch.clamp(lens[idx][:, None] - 2, min=0))
    i1 = torch.clamp(i0 + 1, max=Lmax - 1)
    w_ = u_c - i0.float()
    b_idx = idx[:, None]
    G_t = gdata['G']
    gb = G_t[b_idx, i0].bfloat16() * (1.0 - w_.bfloat16()[:, :, None]) + G_t[b_idx, i1].bfloat16() * w_.bfloat16()[:, :, None]
    P_t = gdata['Pos']
    pb = (P_t[b_idx, i0] * (1.0 - w_[:, :, None]) + P_t[b_idx, i1] * w_[:, :, None]).transpose(1, 2).clone()
    pb[:, 0, :] = torch.clamp(pb[:, 0, :], 0.0, 0.68)
    pb[:, 1, :] = torch.clamp(pb[:, 1, :] * f[:, None], 0.35, 4.0)
    pb[:, 2, :] = torch.clamp(pb[:, 2, :] * f[:, None], 0.1, 1.5)
    u2 = 0.5 * u[:, ::2]
    l2_max_i = torch.clamp(lens2[idx][:, None] - 1, min=0)
    i2 = torch.minimum(torch.clamp(torch.round(u2).long(), min=0, max=L2max - 1), l2_max_i)
    ptb = gdata['Pt'][b_idx, i2].bfloat16().clone()
    valid_p = ptb.abs().sum(dim=-1) > 1e-06
    ang = 2.0 * np.pi * torch.rand(bs, device=dev)
    ca = torch.cos(ang).bfloat16()[:, None, None]
    sa = torch.sin(ang).bfloat16()[:, None, None]
    c_old = ptb[..., 1].clone()
    s_old = ptb[..., 2].clone()
    ptb[..., 1] = c_old * ca - s_old * sa
    ptb[..., 2] = c_old * sa + s_old * ca
    keep_m = (torch.rand(bs, CROP2, ptb.shape[2], device=dev) > 0.08) & valid_p
    ptb = ptb * keep_m.unsqueeze(-1).bfloat16()
    if torch.rand(1, device=dev).item() < 0.75:
        ptb = ptb + 0.025 * torch.randn_like(ptb) * keep_m.unsqueeze(-1).bfloat16()
        gb = gb + 0.03 * torch.randn_like(gb)
    Z_sub = gdata['Z'][idx]
    diff_z = Z_sub[:, None, :] - zb[:, :, None]
    abs_diff = torch.abs(diff_z)
    min_abs, min_idx = abs_diff.min(dim=-1)
    dz_gt = torch.gather(diff_z, 2, min_idx.unsqueeze(-1)).squeeze(-1) * f[:, None]
    dz_mask = (valid > 0.5) & (min_abs <= 0.06)
    dist = abs_diff * f[:, None, None] / gdata['sig'][idx][:, None, None]
    y_tgt = torch.exp(-0.5 * dist ** 2).amax(dim=-1) * valid
    return (ptb, gb, pb, y_tgt, valid, dz_gt, dz_mask)

def train_pset3d(gdata, epochs, dev, seed, steps_per_epoch, bs, se_weight, upper_prob=0.25):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_se = int(gdata['is_se'].sum())
    n_fi = int((~gdata['is_se']).sum())
    w_se = se_weight / max(n_se, 1)
    w_fi = (1.0 - se_weight) / max(n_fi, 1)
    probs = torch.tensor([w_se if s else w_fi for s in gdata['is_se']], dtype=torch.float32, device=dev)
    net = PointSet3DAttachNet(pt_ch=12, g_ch=24, width=112, pos_ch=3).to(dev)
    ema = PointSet3DAttachNet(pt_ch=12, g_ch=24, width=112, pos_ch=3).to(dev)
    ema.load_state_dict(net.state_dict())
    ema.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0016, weight_decay=0.0002)
    total_steps = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=5e-05)
    for _ in range(epochs):
        net.train()
        for _ in range(steps_per_epoch):
            ptb, gb, pb, yb, vb, dz_gt, dz_mask = batches_gpu_pset(gdata, probs, bs, upper_prob=upper_prob, dev=dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                logits, dz_hat = net(ptb, gb, pb)
                v_sum = vb.sum().clamp_min(1.0)
                loss_bce = (F.binary_cross_entropy_with_logits(logits, yb.to(logits.dtype), reduction='none') * vb).sum() / v_sum
                p_m = torch.sigmoid(logits.float()) * vb
                y_m = yb.float() * vb
                loss_dice = 1.0 - (2.0 * (p_m * y_m).sum() + 0.0001) / (p_m.sum() + y_m.sum() + 0.0001)
                loss = loss_bce + 0.15 * loss_dice
                if dz_mask.any():
                    loss_dz = F.smooth_l1_loss(dz_hat[dz_mask] / 0.06, dz_gt[dz_mask] / 0.06, beta=0.25)
                    loss = loss + 0.2 * loss_dz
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
def predict_pset3d(net, tree, mu_p, sd_p, mu_g, sd_g, dev):
    net.eval()
    Pr = tree['P'].astype(np.float32)
    m = (np.abs(Pr).sum(axis=-1, keepdims=True) > 1e-06).astype(np.float32)
    Pn = (Pr - mu_p[None, None, :]) / sd_p[None, None, :] * m
    Gn = (tree['G'] - mu_g[None, :]) / sd_g[None, :]
    Pos = WA.pos1d_capped(tree['zb'], tree['H'])
    L = len(tree['zb'])
    p_seq = torch.from_numpy(Pn).unsqueeze(0).to(dev)
    g_seq = torch.from_numpy(Gn).unsqueeze(0).to(dev)
    pos_seq = torch.from_numpy(Pos).unsqueeze(0).to(dev)
    acc_p = np.zeros(L, dtype=np.float64)
    acc_dz = np.zeros(L, dtype=np.float64)
    pad1 = (4 - L % 4) % 4
    L_pad = L + pad1
    L2_tgt = (L_pad + 1) // 2
    pad2 = max(0, L2_tgt - p_seq.shape[1])
    g_in = F.pad(g_seq, (0, 0, 0, pad1)) if pad1 else g_seq
    pos_in = F.pad(pos_seq, (0, pad1)) if pad1 else pos_seq
    p_base = F.pad(p_seq, (0, 0, 0, 0, 0, pad2)) if pad2 else p_seq
    if p_base.shape[1] > L2_tgt:
        p_base = p_base[:, :L2_tgt]
    angles = torch.tensor([0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi], device=dev, dtype=torch.float32)
    ca = torch.cos(angles).bfloat16()[:, None, None]
    sa = torch.sin(angles).bfloat16()[:, None, None]
    p_rot = p_base.repeat(4, 1, 1, 1).bfloat16()
    c_old = p_rot[..., 1].clone()
    s_old = p_rot[..., 2].clone()
    p_rot[..., 1] = c_old * ca - s_old * sa
    p_rot[..., 2] = c_old * sa + s_old * ca
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        lg, dz = net(p_rot, g_in.expand(4, -1, -1).bfloat16(), pos_in.expand(4, -1, -1))
        pr = torch.sigmoid(lg)[:, :L].mean(dim=0).float().cpu().numpy()
        dz_m = dz[:, :L].mean(dim=0).float().cpu().numpy()
    return (pr.astype(np.float32), dz_m.astype(np.float32))

def main_ps():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['cv'])
    ap.add_argument('--split', choices=['5f', 'grp'], default='5f')
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--steps', type=int, default=28)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--se-weight', type=float, default=0.24)
    ap.add_argument('--sigma-fi', type=float, default=0.022)
    ap.add_argument('--sigma-se', type=float, default=0.02)
    ap.add_argument('--upper-prob', type=float, default=0.25)
    ap.add_argument('--save-test', action='store_true')
    ap.add_argument('--tag', default='pset3d_fi')
    a = ap.parse_args()
    b = pd.read_csv(DATA / 'train' / 'branch_references.csv')
    b['TreeID'] = b['TreeID'].astype(str)
    refs = {k: g['Z'].values for k, g in b.groupby('TreeID')}
    trees = load_pset_trees('train', refs)
    ids = sorted(trees)
    mu_p, sd_p, mu_g, sd_g = compute_norm_stats_pset(trees, ids)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    (ROOT / 'preds').mkdir(exist_ok=True)
    t0 = time.time()
    if a.split == '5f':
        fold = E.grids()['fold']
        folds_map = {f: [i for i in ids if fold[i] == f] for f in range(5)}
    else:
        folds_map = C3D.paired_grp_splits(ids)
    test_trees = load_pset_trees('test') if a.save_test else None
    te_ids_all = sorted(test_trees) if test_trees is not None else []
    ps_te = {i: np.zeros(len(test_trees[i]['zb']), dtype=np.float64) for i in te_ids_all} if test_trees is not None else None
    dz_te = {i: np.zeros(len(test_trees[i]['zb']), dtype=np.float64) for i in te_ids_all} if test_trees is not None else None
    n_te_models = len(folds_map) * a.seeds
    oof = {}
    oof_dz = {}
    for f_k, te_ids in sorted(folds_map.items()):
        te_set = set(te_ids)
        tr_ids = [i for i in ids if i not in te_set]
        gdata = prepare_gpu_pset(trees, tr_ids, mu_p, sd_p, mu_g, sd_g, a.sigma_fi, a.sigma_se, dev)
        ps = {i: np.zeros(len(trees[i]['zb']), dtype=np.float32) for i in te_ids}
        dzs = {i: np.zeros(len(trees[i]['zb']), dtype=np.float32) for i in te_ids}
        for s in range(a.seed0, a.seed0 + a.seeds):
            net = train_pset3d(gdata, a.epochs, dev, seed=s + 100 * f_k, steps_per_epoch=a.steps, bs=a.bs, se_weight=a.se_weight, upper_prob=a.upper_prob)
            for i in te_ids:
                p_i, d_i = predict_pset3d(net, trees[i], mu_p, sd_p, mu_g, sd_g, dev)
                ps[i] += p_i / a.seeds
                dzs[i] += d_i / a.seeds
            if ps_te is not None:
                for i in te_ids_all:
                    p_t, d_t = predict_pset3d(net, test_trees[i], mu_p, sd_p, mu_g, sd_g, dev)
                    ps_te[i] += p_t / n_te_models
                    dz_te[i] += d_t / n_te_models
        del gdata
        torch.cuda.empty_cache()
        oof.update(ps)
        oof_dz.update(dzs)
        print(f'[{a.tag}] {a.split} fold {f_k + 1}/{len(folds_map)} ({len(te_ids)} te) {time.time() - t0:.1f}s', flush=True)
    suf = '_grp' if a.split == 'grp' and (not a.tag.endswith('_grp')) else ''
    out_p = ROOT / 'preds' / f'oof_{a.tag}{suf}.npz'
    oof_dz_p = ROOT / 'preds' / f'oof_dz_{a.tag}{suf}.npz'
    np.savez_compressed(out_p, **{k: v.astype(np.float32) for k, v in oof.items()})
    np.savez_compressed(oof_dz_p, **{k: v.astype(np.float32) for k, v in oof_dz.items()})
    print(f'Saved {out_p} & {oof_dz_p} ({len(oof)} trees) in {time.time() - t0:.1f}s', flush=True)
    C3D.eval_solo_and_bias(oof, trees, refs)
    WA._eval_mae_and_dz(oof, oof_dz, trees, refs)
    if ps_te is not None:
        te_p = ROOT / 'preds' / f'test_heat_{a.tag}.npz'
        te_dz = ROOT / 'preds' / f'test_dz_{a.tag}.npz'
        np.savez_compressed(te_p, **{k: v.astype(np.float32) for k, v in ps_te.items()})
        np.savez_compressed(te_dz, **{k: v.astype(np.float32) for k, v in dz_te.items()})
        print(f'Saved 5-fold bagged {te_p} & {te_dz} ({len(ps_te)} trees) in {time.time() - t0:.1f}s', flush=True)


# ==========================================================================
# Stage module: whorl_no3d_v18.py (no18)
# ==========================================================================

'Phase 4A (v18): Domain-Adapted 3D Geometry Models & GeoProf GBDT for Norway (`NO`).\n\n100% pure FOR-wood weights, 0% `.laz` intensity, strictly leakage-free on BOTH `5f` & `16-plot LOPO`!\nTrains TWO 3D architectures over ALL 189 FOR-wood trees (33 NO trees @ 60% + 156 TLS FI/SE\ntrees @ 40% with on-the-fly GPU synthetic UAV degradation):\n  1. `pset3d_no`: PointSet3DAttachNet on continuous 3D point-set slabs (`cache_pset_v18`) + `geo_prof_v18`\n  2. `attach3d_no`: Cyl3DAttachNet(in_ch=11) on geodesic-pruned cylindrical tensors (`cache_cyl_v18`)\nAND extracts `no_geoprof_v18` (LightGBM + HistGB trained purely on `NO` 24-col `geo_prof_v18` + `cache_no` ray/shell tabular features).\n\nGPU upload trick: computes `(mu, sd)` strictly on the invariant 156 TLS trees (zero held-out NO leakage!)\nand uploads all 189 trees to GPU ONCE per backbone, masking held-out NO folds in sampling probs ->\n16-plot LOPO completes in minutes with zero CPU->GPU thrashing!\n\nUsage:\n  e:\\coda\\.venv\\Scripts\\python.exe src/whorl_no3d_v18.py --mode all\n'

os.environ['PYTHONWARNINGS'] = 'ignore'

torch.backends.cudnn.benchmark = False

def _no_splits(no_ids, fold_map):
    sp_5f = {f: [k for k in no_ids if fold_map[k] == f] for f in range(5)}
    plots = sorted({k.split('_')[0] for k in no_ids})
    sp_lp = {pi: [k for k in no_ids if k.split('_')[0] == pl] for pi, pl in enumerate(plots)}
    return (sp_5f, sp_lp)

def _eval_no_auc(name: str, preds: dict, trees: dict, refs: dict, no_ids: list[str]):
    ys, ps, tree_aucs = ([], [], [])
    for k in no_ids:
        zb = trees[k]['zb']
        zr = refs[k]
        m = zb <= zr[-1] + 0.05
        y = (np.min(np.abs(zb[m, None] - zr[None, :]), axis=1) <= 0.05).astype(np.int32)
        p = preds[k][m]
        ys.append(y)
        ps.append(p)
        if y.sum() > 0 and y.sum() < len(y):
            tree_aucs.append(float(roc_auc_score(y, p)))
    y_all = np.concatenate(ys)
    p_all = np.concatenate(ps)
    auc = float(roc_auc_score(y_all, p_all))
    ap = float(average_precision_score(y_all, p_all))
    print(f'  [{name:22s}] NO ROC-AUC={auc:.4f} (tree-med={np.median(tree_aucs):.4f}) | AP={ap:.4f}', flush=True)
    return (auc, ap)

def _load_all_pset_189(split: str, refs=None):
    gprof = dict(np.load(ROOT / 'preds' / f'geo_prof_v18_{split}.npz'))
    trees = {}
    for f in sorted((ROOT / 'cache_pset_v18' / split).glob('*.npz')):
        tid = f.stem
        if split == 'test' and SD.source_of(tid) != 'NO':
            continue
        d = np.load(f)
        Z = np.sort(refs.get(tid, np.zeros(0))) if refs is not None else np.zeros(0)
        trees[tid] = dict(P=d['P'], G=gprof[f'{tid}_G'].astype(np.float32), zb=d['zb'].astype(np.float32), zb2=d['zb2'].astype(np.float32), H=float(d['H']), Z=Z.astype(np.float32))
    return trees

def _load_all_cyl_189(split: str, refs=None):
    trees = {}
    for f in sorted((ROOT / 'cache_cyl_v18' / split).glob('*.npz')):
        tid = f.stem
        if split == 'test' and SD.source_of(tid) != 'NO':
            continue
        d = np.load(f)
        Z = np.sort(refs.get(tid, np.zeros(0))) if refs is not None else np.zeros(0)
        trees[tid] = dict(cyl=d['cyl'], zb=d['zb'].astype(np.float32), H=float(d['H']), Z=Z.astype(np.float32))
    return trees

@torch.no_grad()
def _batches_pset_no(gdata, is_no_dev, probs, bs, dev):
    N, Lmax, L2max = (gdata['N'], gdata['Lmax'], gdata['L2max'])
    lens, lens2 = (gdata['lens'], gdata['lens2'])
    idx = torch.multinomial(probs, bs, replacement=True)
    no_b = is_no_dev[idx]
    f = 0.85 + 0.3 * torch.rand(bs, device=dev)
    lens_f = lens[idx].float()
    max_lbl = torch.minimum(lens_f - 1.0, gdata['max_gt_idx'][idx] + 20.0)
    span = CROP / f
    max_s = torch.clamp(max_lbl - span, min=0.0)
    s0 = torch.rand(bs, device=dev) * max_s
    ar = torch.arange(CROP, device=dev, dtype=torch.float32)[None, :]
    u = s0[:, None] + ar / f[:, None]
    zb = gdata['z0'][idx][:, None] + u * gdata['binw']
    valid = ((u <= lens_f[:, None] - 1.0) & (zb <= gdata['z_max_gt'][idx][:, None] + 0.08)).float()
    u_c = torch.clamp(u, min=0.0, max=float(Lmax - 1))
    i0 = torch.minimum(u_c.long(), torch.clamp(lens[idx][:, None] - 2, min=0))
    i1 = torch.clamp(i0 + 1, max=Lmax - 1)
    w_ = u_c - i0.float()
    b_idx = idx[:, None]
    G_t = gdata['G']
    gb = G_t[b_idx, i0].bfloat16() * (1.0 - w_.bfloat16()[:, :, None]) + G_t[b_idx, i1].bfloat16() * w_.bfloat16()[:, :, None]
    P_t = gdata['Pos']
    pb = (P_t[b_idx, i0] * (1.0 - w_[:, :, None]) + P_t[b_idx, i1] * w_[:, :, None]).transpose(1, 2).clone()
    pb[:, 0, :] = torch.clamp(pb[:, 0, :], 0.0, 0.68)
    pb[:, 1, :] = torch.clamp(pb[:, 1, :] * f[:, None], 0.35, 4.0)
    pb[:, 2, :] = torch.clamp(pb[:, 2, :] * f[:, None], 0.1, 1.5)
    u2 = 0.5 * u[:, ::2]
    l2_max_i = torch.clamp(lens2[idx][:, None] - 1, min=0)
    i2 = torch.minimum(torch.clamp(torch.round(u2).long(), min=0, max=L2max - 1), l2_max_i)
    ptb = gdata['Pt'][b_idx, i2].bfloat16().clone()
    valid_p = ptb.abs().sum(dim=-1) > 1e-06
    ang = 2.0 * np.pi * torch.rand(bs, device=dev)
    ca = torch.cos(ang).bfloat16()[:, None, None]
    sa = torch.sin(ang).bfloat16()[:, None, None]
    c_old = ptb[..., 1].clone()
    s_old = ptb[..., 2].clone()
    ptb[..., 1] = c_old * ca - s_old * sa
    ptb[..., 2] = c_old * sa + s_old * ca
    drop_r = torch.rand(bs, CROP2, ptb.shape[2], device=dev)
    p_uav = 0.45 + 0.37 * torch.rand(bs, 1, 1, device=dev)
    h_frac = torch.linspace(1.0, 0.0, CROP2, device=dev)[None, :, None]
    p_drop_tls = torch.clamp(p_uav + 0.15 * h_frac, 0.25, 0.9)
    occ_ang = 2.0 * np.pi * torch.rand(bs, 1, 1, device=dev)
    proj_occ = ptb[..., 1].float() * torch.cos(occ_ang) + ptb[..., 2].float() * torch.sin(occ_ang)
    sec_drop = (proj_occ < -0.15 + 0.3 * torch.rand(bs, 1, 1, device=dev)) & (torch.rand(bs, CROP2, ptb.shape[2], device=dev) < 0.7)
    p_drop = torch.where(no_b[:, None, None], torch.full((bs, 1, 1), 0.12, device=dev), p_drop_tls)
    keep_m = (drop_r > p_drop) & valid_p & (no_b[:, None, None] | ~sec_drop)
    ptb = ptb * keep_m.unsqueeze(-1).bfloat16()
    tls_u = (~no_b).bfloat16()[:, None, None]
    if torch.rand(1, device=dev).item() < 0.85:
        ptb[..., 3] = ptb[..., 3] + 0.04 * tls_u * torch.randn_like(ptb[..., 3])
        ptb = ptb + 0.03 * torch.randn_like(ptb) * keep_m.unsqueeze(-1).bfloat16()
        gb = gb + 0.04 * torch.randn_like(gb)
    Z_sub = gdata['Z'][idx]
    diff_z = Z_sub[:, None, :] - zb[:, :, None]
    abs_diff = torch.abs(diff_z)
    dist = abs_diff * f[:, None, None] / 0.045
    y_tgt = torch.exp(-0.5 * dist ** 2).amax(dim=-1) * valid
    return (ptb, gb, pb, y_tgt, valid)

def _train_pset_no(gdata, is_no_dev, tr_mask_dev, epochs, dev, seed, steps_per_epoch, bs, no_weight=0.6):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_no = int((is_no_dev & tr_mask_dev).sum().item())
    n_tls = int((~is_no_dev & tr_mask_dev).sum().item())
    w_no = no_weight / max(n_no, 1)
    w_tls = (1.0 - no_weight) / max(n_tls, 1)
    probs = torch.where(tr_mask_dev, torch.where(is_no_dev, w_no, w_tls), torch.zeros(1, device=dev))
    net = PointSet3DAttachNet(pt_ch=12, g_ch=24, width=112, pos_ch=3).to(dev)
    ema = PointSet3DAttachNet(pt_ch=12, g_ch=24, width=112, pos_ch=3).to(dev)
    ema.load_state_dict(net.state_dict())
    ema.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0014, weight_decay=0.0003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch, eta_min=5e-05)
    for _ in range(epochs):
        net.train()
        for _ in range(steps_per_epoch):
            ptb, gb, pb, yb, vb = _batches_pset_no(gdata, is_no_dev, probs, bs, dev)
            w = (1.0 + 2.5 * (yb > 0.3).float()) * vb
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                logits, _ = net(ptb, gb, pb)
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

@torch.no_grad()
def _batches_attach_no(gdata, is_no_dev, probs, bs, dev):
    N, Lmax = (gdata['N'], gdata['Lmax'])
    lens = gdata['lens']
    idx = torch.multinomial(probs, bs, replacement=True)
    no_b = is_no_dev[idx]
    f = 0.85 + 0.3 * torch.rand(bs, device=dev)
    lens_f = lens[idx].float()
    max_lbl = torch.minimum(lens_f - 1.0, gdata['max_gt_idx'][idx] + 20.0)
    span = CROP / f
    max_s = torch.clamp(max_lbl - span, min=0.0)
    s0 = torch.rand(bs, device=dev) * max_s
    ar = torch.arange(CROP, device=dev, dtype=torch.float32)[None, :]
    u = s0[:, None] + ar / f[:, None]
    zb = gdata['z0'][idx][:, None] + u * gdata['binw']
    valid = ((u <= lens_f[:, None] - 1.0) & (zb <= gdata['z_max_gt'][idx][:, None] + 0.08)).float()
    u_c = torch.clamp(u, min=0.0, max=float(Lmax - 1))
    i0 = torch.minimum(u_c.long(), torch.clamp(lens[idx][:, None] - 2, min=0))
    i1 = torch.clamp(i0 + 1, max=Lmax - 1)
    w_ = u_c - i0.float()
    X_t = gdata['X']
    b_idx = idx[:, None]
    xb = X_t[b_idx, i0].bfloat16() * (1.0 - w_.bfloat16()[:, :, None, None, None]) + X_t[b_idx, i1].bfloat16() * w_.bfloat16()[:, :, None, None, None]
    A = xb.shape[-1]
    for bi in range(bs):
        sh = int(torch.randint(0, A, (1,), device=dev).item())
        if sh:
            xb[bi] = torch.roll(xb[bi], shifts=sh, dims=-1)
        if torch.rand(1, device=dev).item() < 0.5:
            xb[bi] = torch.flip(xb[bi], dims=(-1,))
        if not bool(no_b[bi].item()):
            k_drop = int(torch.randint(4, 11, (1,), device=dev).item())
            a0 = int(torch.randint(0, A, (1,), device=dev).item())
            az_idx = [(a0 + j) % A for j in range(k_drop)]
            xb[bi, :, :, :, az_idx] = 0.0
            xb[bi, :, :, :2, :] *= float(0.2 + 0.5 * torch.rand(1).item())
    if torch.rand(1, device=dev).item() < 0.8:
        xb = xb + 0.04 * torch.randn_like(xb)
    P_t = gdata['P']
    pb = (P_t[b_idx, i0] * (1.0 - w_[:, :, None]) + P_t[b_idx, i1] * w_[:, :, None]).transpose(1, 2).clone()
    pb[:, 0, :] = torch.clamp(pb[:, 0, :], 0.0, 0.68)
    pb[:, 1, :] = torch.clamp(pb[:, 1, :] * f[:, None], 0.35, 4.0)
    pb[:, 2, :] = torch.clamp(pb[:, 2, :] * f[:, None], 0.1, 1.5)
    Z_sub = gdata['Z'][idx]
    abs_diff = torch.abs(Z_sub[:, None, :] - zb[:, :, None])
    dist = abs_diff * f[:, None, None] / 0.045
    y_tgt = torch.exp(-0.5 * dist ** 2).amax(dim=-1) * valid
    return (xb, pb, y_tgt, valid)

def _train_attach_no(gdata, is_no_dev, tr_mask_dev, epochs, dev, seed, steps_per_epoch, bs, no_weight=0.6):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_no = int((is_no_dev & tr_mask_dev).sum().item())
    n_tls = int((~is_no_dev & tr_mask_dev).sum().item())
    w_no = no_weight / max(n_no, 1)
    w_tls = (1.0 - no_weight) / max(n_tls, 1)
    probs = torch.where(tr_mask_dev, torch.where(is_no_dev, w_no, w_tls), torch.zeros(1, device=dev))
    net = WA.Cyl3DAttachNet(in_ch=gdata['C'], width=96).to(dev)
    ema = WA.Cyl3DAttachNet(in_ch=gdata['C'], width=96).to(dev)
    ema.load_state_dict(net.state_dict())
    ema.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0014, weight_decay=0.0003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch, eta_min=5e-05)
    for _ in range(epochs):
        net.train()
        for _ in range(steps_per_epoch):
            xb, pb, yb, vb = _batches_attach_no(gdata, is_no_dev, probs, bs, dev)
            w = (1.0 + 2.5 * (yb > 0.3).float()) * vb
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                logits, _ = net(xb, pb)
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

def run_pset3d_no(refs, fold_map, dev):
    t0 = time.time()
    trees = _load_all_pset_189('train', refs)
    te_trees = _load_all_pset_189('test', None)
    all_ids = sorted(trees)
    tls_ids = [i for i in all_ids if SD.source_of(i) in ('FI', 'SE')]
    no_ids = [i for i in all_ids if SD.source_of(i) == 'NO']
    id2idx = {i: k for k, i in enumerate(all_ids)}
    is_no_dev = torch.tensor([SD.source_of(i) == 'NO' for i in all_ids], dtype=torch.bool, device=dev)
    mu_p, sd_p, mu_g, sd_g = compute_norm_stats_pset(trees, tls_ids)
    gdata = prepare_gpu_pset(trees, all_ids, mu_p, sd_p, mu_g, sd_g, 0.045, 0.045, dev)
    sp_5f, sp_lp = _no_splits(no_ids, fold_map)
    oof_5f = {}
    te_ids_all = sorted(te_trees)
    ps_te = {i: np.zeros(len(te_trees[i]['zb']), dtype=np.float64) for i in te_ids_all}
    seeds_5f = 3
    n_te_m = 5 * seeds_5f
    for fk, te_ids in sorted(sp_5f.items()):
        tr_m = torch.ones(len(all_ids), dtype=torch.bool, device=dev)
        for tid in te_ids:
            tr_m[id2idx[tid]] = False
        ps = {i: np.zeros(len(trees[i]['zb']), dtype=np.float32) for i in te_ids}
        for s in range(seeds_5f):
            net = _train_pset_no(gdata, is_no_dev, tr_m, epochs=38, dev=dev, seed=10 + 100 * fk + s, steps_per_epoch=28, bs=8)
            for i in te_ids:
                p_i, _ = predict_pset3d(net, trees[i], mu_p, sd_p, mu_g, sd_g, dev)
                ps[i] += p_i / seeds_5f
            for i in te_ids_all:
                p_t, _ = predict_pset3d(net, te_trees[i], mu_p, sd_p, mu_g, sd_g, dev)
                ps_te[i] += p_t / n_te_m
        oof_5f.update(ps)
        print(f'[pset3d_no 5f] fold {fk + 1}/5 ({len(te_ids)} NO te) {time.time() - t0:.1f}s', flush=True)
    np.savez_compressed(ROOT / 'preds' / 'oof_pset3d_no.npz', **{k: v.astype(np.float32) for k, v in oof_5f.items()})
    np.savez_compressed(ROOT / 'preds' / 'test_heat_pset3d_no.npz', **{k: v.astype(np.float32) for k, v in ps_te.items()})
    _eval_no_auc('pset3d_no 5f', oof_5f, trees, refs, no_ids)
    oof_lp = {}
    seeds_lp = 2
    for pi, te_ids in sorted(sp_lp.items()):
        tr_m = torch.ones(len(all_ids), dtype=torch.bool, device=dev)
        for tid in te_ids:
            tr_m[id2idx[tid]] = False
        ps = {i: np.zeros(len(trees[i]['zb']), dtype=np.float32) for i in te_ids}
        for s in range(seeds_lp):
            net = _train_pset_no(gdata, is_no_dev, tr_m, epochs=28, dev=dev, seed=500 + 30 * pi + s, steps_per_epoch=24, bs=8)
            for i in te_ids:
                p_i, _ = predict_pset3d(net, trees[i], mu_p, sd_p, mu_g, sd_g, dev)
                ps[i] += p_i / seeds_lp
        oof_lp.update(ps)
        if (pi + 1) % 4 == 0 or pi + 1 == len(sp_lp):
            print(f'[pset3d_no lopo] plot {pi + 1}/{len(sp_lp)} {time.time() - t0:.1f}s', flush=True)
    np.savez_compressed(ROOT / 'preds' / 'oof_pset3d_no_lopo.npz', **{k: v.astype(np.float32) for k, v in oof_lp.items()})
    _eval_no_auc('pset3d_no LOPO', oof_lp, trees, refs, no_ids)
    del gdata
    torch.cuda.empty_cache()

def run_attach3d_no(refs, fold_map, dev):
    t0 = time.time()
    trees = _load_all_cyl_189('train', refs)
    te_trees = _load_all_cyl_189('test', None)
    all_ids = sorted(trees)
    tls_ids = [i for i in all_ids if SD.source_of(i) in ('FI', 'SE')]
    no_ids = [i for i in all_ids if SD.source_of(i) == 'NO']
    id2idx = {i: k for k, i in enumerate(all_ids)}
    is_no_dev = torch.tensor([SD.source_of(i) == 'NO' for i in all_ids], dtype=torch.bool, device=dev)
    mu, sd = C3D.compute_norm_stats(trees, tls_ids)
    gdata = WA.prepare_gpu_attach(trees, all_ids, mu, sd, 0.045, 0.045, dev)
    sp_5f, sp_lp = _no_splits(no_ids, fold_map)
    oof_5f = {}
    te_ids_all = sorted(te_trees)
    ps_te = {i: np.zeros(len(te_trees[i]['zb']), dtype=np.float64) for i in te_ids_all}
    seeds_5f = 3
    n_te_m = 5 * seeds_5f
    for fk, te_ids in sorted(sp_5f.items()):
        tr_m = torch.ones(len(all_ids), dtype=torch.bool, device=dev)
        for tid in te_ids:
            tr_m[id2idx[tid]] = False
        ps = {i: np.zeros(len(trees[i]['zb']), dtype=np.float32) for i in te_ids}
        for s in range(seeds_5f):
            net = _train_attach_no(gdata, is_no_dev, tr_m, epochs=38, dev=dev, seed=20 + 100 * fk + s, steps_per_epoch=28, bs=8)
            for i in te_ids:
                p_i, _ = WA.predict_attach3d(net, trees[i], mu, sd, dev)
                ps[i] += p_i / seeds_5f
            for i in te_ids_all:
                p_t, _ = WA.predict_attach3d(net, te_trees[i], mu, sd, dev)
                ps_te[i] += p_t / n_te_m
        oof_5f.update(ps)
        print(f'[attach3d_no 5f] fold {fk + 1}/5 ({len(te_ids)} NO te) {time.time() - t0:.1f}s', flush=True)
    np.savez_compressed(ROOT / 'preds' / 'oof_attach3d_no.npz', **{k: v.astype(np.float32) for k, v in oof_5f.items()})
    np.savez_compressed(ROOT / 'preds' / 'test_heat_attach3d_no.npz', **{k: v.astype(np.float32) for k, v in ps_te.items()})
    _eval_no_auc('attach3d_no 5f', oof_5f, trees, refs, no_ids)
    oof_lp = {}
    seeds_lp = 2
    for pi, te_ids in sorted(sp_lp.items()):
        tr_m = torch.ones(len(all_ids), dtype=torch.bool, device=dev)
        for tid in te_ids:
            tr_m[id2idx[tid]] = False
        ps = {i: np.zeros(len(trees[i]['zb']), dtype=np.float32) for i in te_ids}
        for s in range(seeds_lp):
            net = _train_attach_no(gdata, is_no_dev, tr_m, epochs=28, dev=dev, seed=600 + 30 * pi + s, steps_per_epoch=24, bs=8)
            for i in te_ids:
                p_i, _ = WA.predict_attach3d(net, trees[i], mu, sd, dev)
                ps[i] += p_i / seeds_lp
        oof_lp.update(ps)
        if (pi + 1) % 4 == 0 or pi + 1 == len(sp_lp):
            print(f'[attach3d_no lopo] plot {pi + 1}/{len(sp_lp)} {time.time() - t0:.1f}s', flush=True)
    np.savez_compressed(ROOT / 'preds' / 'oof_attach3d_no_lopo.npz', **{k: v.astype(np.float32) for k, v in oof_lp.items()})
    _eval_no_auc('attach3d_no LOPO', oof_lp, trees, refs, no_ids)
    del gdata
    torch.cuda.empty_cache()

def _make_geoprof_no_feats(split: str, tid: str, gprof_d: dict):
    zb_t, X_tab = _NT().make_feats(split, tid)
    g_zb = gprof_d[f'{tid}_zb'].astype(np.float32)
    G = gprof_d[f'{tid}_G'].astype(np.float32)
    if len(g_zb) != len(zb_t) or np.max(np.abs(g_zb - zb_t)) > 0.0001:
        G = np.column_stack([np.interp(zb_t, g_zb, G[:, j]) for j in range(G.shape[1])]).astype(np.float32)
    g4 = gaussian_filter1d(G, 4.0, axis=0, mode='nearest')
    g12 = gaussian_filter1d(G, 12.0, axis=0, mode='nearest')
    lp12 = np.roll(g4, 12, axis=0)
    lp12[:12] = g4[0]
    lm12 = np.roll(g4, -12, axis=0)
    lm12[-12:] = g4[-1]
    lp25 = np.roll(g4, 25, axis=0)
    lp25[:25] = g4[0]
    lm25 = np.roll(g4, -25, axis=0)
    lm25[-25:] = g4[-1]
    F_g = np.hstack([G, g4, g4 - g12, 0.5 * (lp12 + lm12), lp12 - lm12, 0.5 * (lp25 + lm25), X_tab]).astype(np.float32)
    return (zb_t, F_g)

def run_geoprof_no_gbdt(refs, fold_map):
    t0 = time.time()
    gp_tr = dict(np.load(ROOT / 'preds' / 'geo_prof_v18_train.npz'))
    gp_te = dict(np.load(ROOT / 'preds' / 'geo_prof_v18_test.npz'))
    no_tr = sorted((k for k in fold_map if SD.source_of(k) == 'NO' and k in refs))
    no_te = sorted((p.stem for p in (ROOT / 'cache_no' / 'test').glob('*.npz')))
    tr_f = {k: _make_geoprof_no_feats('train', k, gp_tr) for k in no_tr}
    te_f = {k: _make_geoprof_no_feats('test', k, gp_te) for k in no_te}
    sp_5f, sp_lp = _no_splits(no_tr, fold_map)

    def _fit_eval(splits_dict, eval_te=False):
        oof = {}
        te_acc = {k: np.zeros(len(te_f[k][0]), dtype=np.float64) for k in no_te} if eval_te else None
        n_sp = len(splits_dict)
        for fk, ev_k in sorted(splits_dict.items()):
            ev_set = set(ev_k)
            tr_k = [k for k in no_tr if k not in ev_set]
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
            m_lgb = lgb.LGBMClassifier(n_estimators=260, learning_rate=0.025, num_leaves=15, min_child_samples=80, subsample=0.75, subsample_freq=1, colsample_bytree=0.25, reg_lambda=35.0, reg_alpha=2.5, random_state=301 + fk, n_jobs=6, verbose=-1).fit(Xtr, ytr)
            m_hgb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=80, l2_regularization=30.0, random_state=401 + fk).fit(Xtr, ytr)
            for k in ev_k:
                zb, Xk = tr_f[k]
                pr = 0.55 * m_lgb.predict_proba(Xk)[:, 1] + 0.45 * m_hgb.predict_proba(Xk)[:, 1]
                oof[k] = np.where(zb < 0.7, 0.0, pr).astype(np.float32)
            if eval_te:
                for k in no_te:
                    zb, Xk = te_f[k]
                    pr = 0.55 * m_lgb.predict_proba(Xk)[:, 1] + 0.45 * m_hgb.predict_proba(Xk)[:, 1]
                    te_acc[k] += np.where(zb < 0.7, 0.0, pr) / n_sp
        return (oof, te_acc)
    oof_5, te_5 = _fit_eval(sp_5f, eval_te=True)
    oof_l, _ = _fit_eval(sp_lp, eval_te=False)
    np.savez_compressed(ROOT / 'preds' / 'oof_no_geoprof_v18.npz', **{k: v.astype(np.float32) for k, v in oof_5.items()})
    np.savez_compressed(ROOT / 'preds' / 'oof_no_geoprof_v18_lopo.npz', **{k: v.astype(np.float32) for k, v in oof_l.items()})
    np.savez_compressed(ROOT / 'preds' / 'test_heat_no_geoprof_v18.npz', **{k: v.astype(np.float32) for k, v in te_5.items()})
    dummy_trees = {k: {'zb': tr_f[k][0]} for k in no_tr}
    _eval_no_auc('no_geoprof_v18 5f', oof_5, dummy_trees, refs, no_tr)
    _eval_no_auc('no_geoprof_v18 LOPO', oof_l, dummy_trees, refs, no_tr)
    print(f'Saved no_geoprof_v18 in {time.time() - t0:.1f}s', flush=True)

def main_no18():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['pset', 'attach', 'gbdt', 'all'], default='all')
    a = ap.parse_args()
    b = pd.read_csv(DATA / 'train' / 'branch_references.csv')
    b['TreeID'] = b['TreeID'].astype(str)
    refs = {k: g['Z'].values for k, g in b.groupby('TreeID')}
    fold_map = E.grids()['fold']
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if a.mode in ('pset', 'all'):
        run_pset3d_no(refs, fold_map, dev)
    if a.mode in ('attach', 'all'):
        run_attach3d_no(refs, fold_map, dev)
    if a.mode in ('gbdt', 'all'):
        run_geoprof_no_gbdt(refs, fold_map)

PS3 = SimpleNamespace(CROP=CROP, CROP2=CROP2, PointSet3DAttachNet=PointSet3DAttachNet, Res1D=Res1D, batches_gpu_pset=batches_gpu_pset, compute_norm_stats_pset=compute_norm_stats_pset, load_pset_trees=load_pset_trees, main=main_ps, predict_pset3d=predict_pset3d, prepare_gpu_pset=prepare_gpu_pset, train_pset3d=train_pset3d)
NO3D18 = SimpleNamespace(_batches_attach_no=_batches_attach_no, _batches_pset_no=_batches_pset_no, _eval_no_auc=_eval_no_auc, _load_all_cyl_189=_load_all_cyl_189, _load_all_pset_189=_load_all_pset_189, _make_geoprof_no_feats=_make_geoprof_no_feats, _no_splits=_no_splits, _train_attach_no=_train_attach_no, _train_pset_no=_train_pset_no, main=main_no18, run_attach3d_no=run_attach3d_no, run_geoprof_no_gbdt=run_geoprof_no_gbdt, run_pset3d_no=run_pset3d_no)

if __name__ == "__main__":
    if "--stage" not in sys.argv and ("-h" in sys.argv or "--help" in sys.argv):
        print("usage:", Path(sys.argv[0]).name, "--stage {pset,no3d18} [stage args...]")
        raise SystemExit(0)
    _ap = argparse.ArgumentParser(add_help=False)
    _ap.add_argument("--stage", choices=["pset", "no3d18"], required=True)
    _a, _rest = _ap.parse_known_args()
    sys.argv = [sys.argv[0], *_rest]
    if _a.stage == "pset":
        main_ps()
    elif _a.stage == "no3d18":
        main_no18()
