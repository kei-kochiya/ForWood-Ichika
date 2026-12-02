"""Phase 2 (v18): Continuous 3D Point-Set + Ray-Attachment Backbone (`PointSet3DAttachNet`).

100% geometric (0% intensity), 100% pure FOR-wood weights.
Reads geodesic-pruned `cache_pset_v18/{split}/{tid}.npz` (`P` shape `(L2, 64, 12)` continuous
voxel-PCA points in 10-cm overlapping slabs at 2-cm stride) + `preds/geo_prof_v18_{split}.npz`:
  - Per-slab PointNet++ / Set-Context MLP (`12 -> 48 -> 64`) over continuous `(dr, cos a, sin a, ...)`
  - 4-head masked Attention Set-Pooling + mean + max + std -> 128-ch 2-cm sequence
  - Dual-scale 2cm -> 1cm fusion with 24-col `geo_prof_v18` + `pos1d_capped`
  - Width=112 Multi-Scale Dilated ResUNet + 2-layer BiGRU + dual prob / sub-cm `dz` heads
  - GPU continuous SO(2) azimuth rotation + point dropout augmentations + top-masked BCE+Dice+dz loss

Usage:
  e:\\coda\\.venv\\Scripts\\python.exe src/whorl_pointset3d.py cv --split 5f --save-test --tag pset3d_fi --epochs 50 --seeds 3 --se-weight 0.24 --sigma-fi 0.022 --sigma-se 0.020 --upper-prob 0.25
  e:\\coda\\.venv\\Scripts\\python.exe src/whorl_pointset3d.py cv --split grp --tag pset3d_fi --epochs 50 --seeds 3 --se-weight 0.24 --sigma-fi 0.022 --sigma-se 0.020 --upper-prob 0.25
"""
import os

os.environ["PYTHONWARNINGS"] = "ignore"

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cudnn.benchmark = False

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
import evalcv as E
import stem_diam as SD
import whorl_attach3d as WA
import whorl_cyl3d as C3D

CROP = 1024
CROP2 = 512


class Res1D(nn.Module):
    def __init__(self, w: int, k: int = 5, dil: int = 1, drop: float = 0.08):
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

    def __init__(self, pt_ch: int = 12, g_ch: int = 24, width: int = 112, pos_ch: int = 3):
        super().__init__()
        self.mlp1 = nn.Sequential(
            nn.Linear(pt_ch, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, 48),
            nn.LayerNorm(48),
            nn.GELU(),
        )
        self.proj12 = nn.Linear(48, 64)
        self.mlp2 = nn.Sequential(
            nn.Linear(48 * 3, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.att_heads = nn.Sequential(
            nn.Linear(64, 24),
            nn.GELU(),
            nn.Linear(24, 4),
        )
        # (4 att heads + mean + max + std) * 64 = 448 channels at 2-cm stride
        self.post_set = nn.Sequential(
            nn.Conv1d(64 * 7, 128, 3, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
        )
        self.up2to1 = nn.ConvTranspose1d(128, 96, kernel_size=4, stride=2, padding=1)
        self.g_enc = nn.Sequential(
            nn.Conv1d(g_ch, 32, 3, padding=1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv1d(96 + 32 + pos_ch, width, 1),
            nn.GroupNorm(8, width),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            Res1D(width, 5, 1),
            Res1D(width, 5, 2),
            Res1D(width, 5, 4),
            Res1D(width, 5, 8),
        )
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

        self.out_p = nn.Sequential(
            nn.Conv1d(width, width // 2, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(width // 2, 1, 1),
        )
        self.out_dz = nn.Sequential(
            nn.Conv1d(width, width // 2, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(width // 2, 1, 1),
        )

    def forward(self, p_slab, g_prof, pos):
        # p_slab: (B, L2, K, 12), g_prof: (B, L, 24), pos: (B, 3, L)
        L = g_prof.shape[1]
        pad_mask = p_slab.abs().sum(dim=-1) > 1e-6  # (B, L2, K)
        mask_f = pad_mask.unsqueeze(-1).to(p_slab.dtype)
        cnt = mask_f.sum(dim=2, keepdim=True).clamp_min(1.0)
        has_pts = pad_mask.any(dim=2, keepdim=True).unsqueeze(-1)  # (B, L2, 1, 1)

        h1 = self.mlp1(p_slab) * mask_f
        h1_mean = h1.sum(dim=2, keepdim=True) / cnt
        h1_max = torch.where(
            has_pts,
            h1.masked_fill(~pad_mask.unsqueeze(-1), -1e4).amax(dim=2, keepdim=True),
            torch.zeros_like(h1_mean),
        )
        h1_ctx = torch.cat([h1, (h1 - h1_mean) * mask_f, h1_max.expand_as(h1) * mask_f], dim=-1)
        h2 = (self.mlp2(h1_ctx) + self.proj12(h1)) * mask_f  # (B, L2, K, 64)

        att_log = self.att_heads(h2).float().masked_fill(~pad_mask.unsqueeze(-1), -1e4)
        att_w = torch.softmax(att_log, dim=2) * pad_mask.unsqueeze(-1).float()
        h_att = torch.einsum("blkh,blkc->blhc", att_w, h2.float()).reshape(h2.shape[0], h2.shape[1], -1).to(h2.dtype)

        h2_mean = (h2.sum(dim=2) / cnt.squeeze(2)) * has_pts.squeeze(-1).to(h2.dtype)
        h2_max = torch.where(
            has_pts.squeeze(-1),
            h2.masked_fill(~pad_mask.unsqueeze(-1), -1e4).amax(dim=2),
            torch.zeros_like(h2_mean),
        )
        var2 = (((h2.float() - h2_mean.float().unsqueeze(2)) ** 2) * mask_f.float()).sum(dim=2) / cnt.squeeze(2).float()
        h2_std = (torch.sqrt(var2.clamp_min(0.0) + 1e-5) * has_pts.squeeze(-1).float()).to(h2.dtype)

        set_feat = torch.cat([h_att, h2_mean, h2_max, h2_std], dim=-1).permute(0, 2, 1).contiguous()
        s2_feat = self.post_set(set_feat)  # (B, 128, L2)

        f1 = F.gelu(self.up2to1(s2_feat))
        if f1.shape[-1] != L:
            f1 = F.interpolate(f1, size=L, mode="linear", align_corners=False)

        g1 = self.g_enc(g_prof.transpose(1, 2).contiguous())
        h = self.blocks(self.fuse(torch.cat([f1, g1, pos], dim=1)))

        d1 = self.b1(F.gelu(self.d1(h)))
        d2 = self.b2(F.gelu(self.d2(d1)))

        u2 = self.u2(d2)
        if u2.shape[-1] != d1.shape[-1]:
            u2 = F.interpolate(u2, size=d1.shape[-1], mode="linear", align_corners=False)
        u2 = self.b2u(F.gelu(self.m2(torch.cat([u2, d1], dim=1))))

        u1 = self.u1(u2)
        if u1.shape[-1] != h.shape[-1]:
            u1 = F.interpolate(u1, size=h.shape[-1], mode="linear", align_corners=False)
        h = h + self.b1u(F.gelu(self.m1(torch.cat([u1, h], dim=1))))

        g, _ = self.gru(h.transpose(1, 2))
        h = F.gelu(h + self.gn(g.transpose(1, 2)))
        logit = self.out_p(h).squeeze(1)
        dz_hat = 0.06 * torch.tanh(self.out_dz(h).squeeze(1).float())
        return logit, dz_hat


def load_pset_trees(split: str, refs=None):
    gprof = dict(np.load(ROOT / "preds" / f"geo_prof_v18_{split}.npz"))
    trees = {}
    for f in sorted((ROOT / "cache_pset_v18" / split).glob("*.npz")):
        tid = f.stem
        if SD.source_of(tid) not in ("FI", "SE"):
            continue
        d = np.load(f)
        Z = np.sort(refs.get(tid, np.zeros(0))) if refs is not None else np.zeros(0)
        trees[tid] = dict(
            P=d["P"],
            G=gprof[f"{tid}_G"].astype(np.float32),
            zb=d["zb"].astype(np.float32),
            zb2=d["zb2"].astype(np.float32),
            H=float(d["H"]),
            Z=Z.astype(np.float32),
        )
    return trees


def compute_norm_stats_pset(trees, ids):
    s1 = np.zeros(12, dtype=np.float64)
    s2 = np.zeros(12, dtype=np.float64)
    n_p = 0
    g1 = np.zeros(24, dtype=np.float64)
    g2 = np.zeros(24, dtype=np.float64)
    n_g = 0
    for tid in ids:
        P = trees[tid]["P"].astype(np.float32)
        m = np.abs(P).sum(axis=-1) > 1e-6
        if m.any():
            Pv = P[m].astype(np.float64)
            s1 += Pv.sum(axis=0)
            s2 += (Pv * Pv).sum(axis=0)
            n_p += len(Pv)
        G = trees[tid]["G"].astype(np.float64)
        g1 += G.sum(axis=0)
        g2 += (G * G).sum(axis=0)
        n_g += len(G)
    mu_p = (s1 / max(n_p, 1)).astype(np.float32)
    sd_p = np.sqrt(np.maximum(s2 / max(n_p, 1) - mu_p * mu_p, 1e-5)).astype(np.float32)
    # Keep unit-circle cos/sin (cols 1, 2) exact for continuous SO(2) rotation!
    mu_p[1:3] = 0.0
    sd_p[1:3] = 1.0
    mu_g = (g1 / max(n_g, 1)).astype(np.float32)
    sd_g = np.sqrt(np.maximum(g2 / max(n_g, 1) - mu_g * mu_g, 1e-5)).astype(np.float32)
    return mu_p, sd_p, mu_g, sd_g


def prepare_gpu_pset(trees, ids, mu_p, sd_p, mu_g, sd_g, sigma_fi, sigma_se, dev):
    N = len(ids)
    lens_np = np.array([len(trees[i]["zb"]) for i in ids], dtype=np.int64)
    lens2_np = np.array([len(trees[i]["zb2"]) for i in ids], dtype=np.int64)
    Lmax = max(int(lens_np.max()), CROP)
    L2max = max(int(lens2_np.max()), CROP2)
    _, K, C_p = trees[ids[0]]["P"].shape
    C_g = trees[ids[0]]["G"].shape[1]

    Pt_pad = np.zeros((N, L2max, K, C_p), dtype=np.float16)
    G_pad = np.zeros((N, Lmax, C_g), dtype=np.float16)
    Pos_pad = np.zeros((N, Lmax, 3), dtype=np.float32)
    z0_np = np.zeros(N, dtype=np.float32)
    zmax_gt_np = np.zeros(N, dtype=np.float32)
    max_gt_idx_np = np.zeros(N, dtype=np.float32)
    sig_np = np.zeros(N, dtype=np.float32)
    is_se_np = np.zeros(N, dtype=np.bool_)
    max_z = max((len(trees[i]["Z"]) for i in ids), default=1)
    Z_pad = np.full((N, max(max_z, 1)), 1e6, dtype=np.float32)
    binw = float(trees[ids[0]]["zb"][1] - trees[ids[0]]["zb"][0])

    for k, tid in enumerate(ids):
        t = trees[tid]
        n = len(t["zb"])
        n2 = len(t["zb2"])
        Pr = t["P"].astype(np.float32)
        m = (np.abs(Pr).sum(axis=-1, keepdims=True) > 1e-6).astype(np.float32)
        Pn = ((Pr - mu_p[None, None, :]) / sd_p[None, None, :]) * m
        Pt_pad[k, :n2] = Pn.astype(np.float16)

        G_pad[k, :n] = ((t["G"] - mu_g[None, :]) / sd_g[None, :]).astype(np.float16)
        Pos_pad[k, :n] = WA.pos1d_capped(t["zb"], t["H"]).T
        z0 = float(t["zb"][0])
        z0_np[k] = z0
        zg_m = float(t["Z"].max()) if len(t["Z"]) else float(t["zb"][-1])
        zmax_gt_np[k] = zg_m
        max_gt_idx_np[k] = float(min(n - 1, max(16, int(round((zg_m - z0) / binw)) + 8)))
        is_se = SD.source_of(tid) == "SE"
        is_se_np[k] = is_se
        sig_np[k] = sigma_se if is_se else sigma_fi
        if len(t["Z"]):
            Z_pad[k, : len(t["Z"])] = t["Z"]

    return dict(
        Pt=torch.from_numpy(Pt_pad).to(dev),
        G=torch.from_numpy(G_pad).to(dev),
        Pos=torch.from_numpy(Pos_pad).to(dev),
        lens=torch.from_numpy(lens_np).to(dev),
        lens2=torch.from_numpy(lens2_np).to(dev),
        Z=torch.from_numpy(Z_pad).to(dev),
        z0=torch.from_numpy(z0_np).to(dev),
        z_max_gt=torch.from_numpy(zmax_gt_np).to(dev),
        max_gt_idx=torch.from_numpy(max_gt_idx_np).to(dev),
        sig=torch.from_numpy(sig_np).to(dev),
        is_se=is_se_np,
        is_se_dev=torch.from_numpy(is_se_np).to(dev),
        binw=binw,
        Lmax=Lmax,
        L2max=L2max,
        N=N,
    )


@torch.no_grad()
def batches_gpu_pset(gdata, sample_probs, bs, upper_prob, dev):
    N, Lmax, L2max = gdata["N"], gdata["Lmax"], gdata["L2max"]
    lens, lens2 = gdata["lens"], gdata["lens2"]
    idx = torch.multinomial(sample_probs, bs, replacement=True)
    is_se_b = gdata["is_se_dev"][idx]

    # Zero Z-scale blur on FI (f=1.0); mild 0.78..1.16x on SE
    u_sc = torch.rand(bs, device=dev)
    f = torch.where(is_se_b, 0.78 + 0.38 * u_sc, torch.ones_like(u_sc))

    lens_f = lens[idx].float()
    max_lbl = torch.minimum(lens_f - 1.0, gdata["max_gt_idx"][idx] + 20.0)
    span = CROP / f
    max_s = torch.clamp(max_lbl - span, min=0.0)

    lo_up = torch.minimum(0.45 * gdata["max_gt_idx"][idx], max_s)
    r_pos = torch.rand(bs, device=dev)
    use_up = torch.rand(bs, device=dev) < upper_prob
    s0 = torch.where(use_up, lo_up + r_pos * (max_s - lo_up), r_pos * max_s)
    # Snap FI crop start to even 1-cm index so u[:, ::2] aligns 100% on zb2 = zb[::2]
    s0 = torch.where(is_se_b, s0, 2.0 * torch.floor(s0 * 0.5))

    ar = torch.arange(CROP, device=dev, dtype=torch.float32)[None, :]
    u = s0[:, None] + ar / f[:, None]
    zb = gdata["z0"][idx][:, None] + u * gdata["binw"]
    valid = ((u <= (lens_f[:, None] - 1.0)) & (zb <= (gdata["z_max_gt"][idx][:, None] + 0.08))).float()

    # 1-cm G_prof & Pos interpolation
    u_c = torch.clamp(u, min=0.0, max=float(Lmax - 1))
    i0 = torch.minimum(u_c.long(), torch.clamp(lens[idx][:, None] - 2, min=0))
    i1 = torch.clamp(i0 + 1, max=Lmax - 1)
    w_ = u_c - i0.float()
    b_idx = idx[:, None]
    G_t = gdata["G"]
    gb = (G_t[b_idx, i0].bfloat16() * (1.0 - w_.bfloat16()[:, :, None]) + G_t[b_idx, i1].bfloat16() * w_.bfloat16()[:, :, None])

    P_t = gdata["Pos"]
    pb = (P_t[b_idx, i0] * (1.0 - w_[:, :, None]) + P_t[b_idx, i1] * w_[:, :, None]).transpose(1, 2).clone()
    pb[:, 0, :] = torch.clamp(pb[:, 0, :], 0.0, 0.68)
    pb[:, 1, :] = torch.clamp(pb[:, 1, :] * f[:, None], 0.35, 4.0)
    pb[:, 2, :] = torch.clamp(pb[:, 2, :] * f[:, None], 0.10, 1.5)

    # 2-cm point-set slab nearest-index gathering (u2 = 0.5 * u[:, ::2])
    u2 = 0.5 * u[:, ::2]
    l2_max_i = torch.clamp(lens2[idx][:, None] - 1, min=0)
    i2 = torch.minimum(torch.clamp(torch.round(u2).long(), min=0, max=L2max - 1), l2_max_i)
    ptb = gdata["Pt"][b_idx, i2].bfloat16().clone()  # (B, 512, 64, 12)

    valid_p = ptb.abs().sum(dim=-1) > 1e-6
    # Continuous SO(2) azimuth rotation per batch item
    ang = 2.0 * np.pi * torch.rand(bs, device=dev)
    ca = torch.cos(ang).bfloat16()[:, None, None]
    sa = torch.sin(ang).bfloat16()[:, None, None]
    c_old = ptb[..., 1].clone()
    s_old = ptb[..., 2].clone()
    ptb[..., 1] = c_old * ca - s_old * sa
    ptb[..., 2] = c_old * sa + s_old * ca

    # Mild point dropout (p=0.08) & mild feature noise (except empty pads)
    keep_m = (torch.rand(bs, CROP2, ptb.shape[2], device=dev) > 0.08) & valid_p
    ptb = ptb * keep_m.unsqueeze(-1).bfloat16()
    if torch.rand(1, device=dev).item() < 0.75:
        ptb = ptb + (0.025 * torch.randn_like(ptb)) * keep_m.unsqueeze(-1).bfloat16()
        gb = gb + (0.03 * torch.randn_like(gb))

    Z_sub = gdata["Z"][idx]
    diff_z = Z_sub[:, None, :] - zb[:, :, None]
    abs_diff = torch.abs(diff_z)
    min_abs, min_idx = abs_diff.min(dim=-1)
    dz_gt = torch.gather(diff_z, 2, min_idx.unsqueeze(-1)).squeeze(-1) * f[:, None]
    dz_mask = (valid > 0.5) & (min_abs <= 0.06)

    dist = abs_diff * f[:, None, None] / gdata["sig"][idx][:, None, None]
    y_tgt = torch.exp(-0.5 * (dist ** 2)).amax(dim=-1) * valid
    return ptb, gb, pb, y_tgt, valid, dz_gt, dz_mask


def train_pset3d(gdata, epochs, dev, seed, steps_per_epoch, bs, se_weight, upper_prob=0.25):
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_se = int(gdata["is_se"].sum())
    n_fi = int((~gdata["is_se"]).sum())
    w_se = se_weight / max(n_se, 1)
    w_fi = (1.0 - se_weight) / max(n_fi, 1)
    probs = torch.tensor([w_se if s else w_fi for s in gdata["is_se"]], dtype=torch.float32, device=dev)

    net = PointSet3DAttachNet(pt_ch=12, g_ch=24, width=112, pos_ch=3).to(dev)
    ema = PointSet3DAttachNet(pt_ch=12, g_ch=24, width=112, pos_ch=3).to(dev)
    ema.load_state_dict(net.state_dict())
    ema.requires_grad_(False)

    opt = torch.optim.AdamW(net.parameters(), lr=1.6e-3, weight_decay=2e-4)
    total_steps = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=5e-5)

    for _ in range(epochs):
        net.train()
        for _ in range(steps_per_epoch):
            ptb, gb, pb, yb, vb, dz_gt, dz_mask = batches_gpu_pset(gdata, probs, bs, upper_prob=upper_prob, dev=dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, dz_hat = net(ptb, gb, pb)
                v_sum = vb.sum().clamp_min(1.0)
                loss_bce = (F.binary_cross_entropy_with_logits(logits, yb.to(logits.dtype), reduction="none") * vb).sum() / v_sum
                p_m = torch.sigmoid(logits.float()) * vb
                y_m = yb.float() * vb
                loss_dice = 1.0 - (2.0 * (p_m * y_m).sum() + 1e-4) / (p_m.sum() + y_m.sum() + 1e-4)
                loss = loss_bce + 0.15 * loss_dice
                if dz_mask.any():
                    loss_dz = F.smooth_l1_loss(dz_hat[dz_mask] / 0.06, dz_gt[dz_mask] / 0.06, beta=0.25)
                    loss = loss + 0.20 * loss_dz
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
    Pr = tree["P"].astype(np.float32)
    m = (np.abs(Pr).sum(axis=-1, keepdims=True) > 1e-6).astype(np.float32)
    Pn = ((Pr - mu_p[None, None, :]) / sd_p[None, None, :]) * m
    Gn = (tree["G"] - mu_g[None, :]) / sd_g[None, :]
    Pos = WA.pos1d_capped(tree["zb"], tree["H"])  # (3, L)

    L = len(tree["zb"])
    p_seq = torch.from_numpy(Pn).unsqueeze(0).to(dev)        # (1, L2, K, 12)
    g_seq = torch.from_numpy(Gn).unsqueeze(0).to(dev)        # (1, L, 24)
    pos_seq = torch.from_numpy(Pos).unsqueeze(0).to(dev)     # (1, 3, L)

    # 8-angle SO(2) continuous rotation TTA + mild Z-scale on 1D features -> average!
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
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        lg, dz = net(p_rot, g_in.expand(4, -1, -1).bfloat16(), pos_in.expand(4, -1, -1))
        pr = torch.sigmoid(lg)[:, :L].mean(dim=0).float().cpu().numpy()
        dz_m = dz[:, :L].mean(dim=0).float().cpu().numpy()
    return pr.astype(np.float32), dz_m.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cv"])
    ap.add_argument("--split", choices=["5f", "grp"], default="5f")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--se-weight", type=float, default=0.24)
    ap.add_argument("--sigma-fi", type=float, default=0.022)
    ap.add_argument("--sigma-se", type=float, default=0.020)
    ap.add_argument("--upper-prob", type=float, default=0.25)
    ap.add_argument("--save-test", action="store_true")
    ap.add_argument("--tag", default="pset3d_fi")
    a = ap.parse_args()

    b = pd.read_csv(DATA / "train" / "branch_references.csv")
    b["TreeID"] = b["TreeID"].astype(str)
    refs = {k: g["Z"].values for k, g in b.groupby("TreeID")}

    trees = load_pset_trees("train", refs)
    ids = sorted(trees)
    mu_p, sd_p, mu_g, sd_g = compute_norm_stats_pset(trees, ids)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (ROOT / "preds").mkdir(exist_ok=True)
    t0 = time.time()

    if a.split == "5f":
        fold = E.grids()["fold"]
        folds_map = {f: [i for i in ids if fold[i] == f] for f in range(5)}
    else:
        folds_map = C3D.paired_grp_splits(ids)

    test_trees = load_pset_trees("test") if a.save_test else None
    te_ids_all = sorted(test_trees) if test_trees is not None else []
    ps_te = {i: np.zeros(len(test_trees[i]["zb"]), dtype=np.float64) for i in te_ids_all} if test_trees is not None else None
    dz_te = {i: np.zeros(len(test_trees[i]["zb"]), dtype=np.float64) for i in te_ids_all} if test_trees is not None else None
    n_te_models = len(folds_map) * a.seeds

    oof = {}
    oof_dz = {}
    for f_k, te_ids in sorted(folds_map.items()):
        te_set = set(te_ids)
        tr_ids = [i for i in ids if i not in te_set]
        gdata = prepare_gpu_pset(trees, tr_ids, mu_p, sd_p, mu_g, sd_g, a.sigma_fi, a.sigma_se, dev)
        ps = {i: np.zeros(len(trees[i]["zb"]), dtype=np.float32) for i in te_ids}
        dzs = {i: np.zeros(len(trees[i]["zb"]), dtype=np.float32) for i in te_ids}
        for s in range(a.seed0, a.seed0 + a.seeds):
            net = train_pset3d(
                gdata, a.epochs, dev, seed=s + 100 * f_k,
                steps_per_epoch=a.steps, bs=a.bs, se_weight=a.se_weight,
                upper_prob=a.upper_prob,
            )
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
        print(f"[{a.tag}] {a.split} fold {f_k+1}/{len(folds_map)} ({len(te_ids)} te) {time.time()-t0:.1f}s", flush=True)

    suf = "_grp" if (a.split == "grp" and not a.tag.endswith("_grp")) else ""
    out_p = ROOT / "preds" / f"oof_{a.tag}{suf}.npz"
    oof_dz_p = ROOT / "preds" / f"oof_dz_{a.tag}{suf}.npz"
    np.savez_compressed(out_p, **{k: v.astype(np.float32) for k, v in oof.items()})
    np.savez_compressed(oof_dz_p, **{k: v.astype(np.float32) for k, v in oof_dz.items()})
    print(f"Saved {out_p} & {oof_dz_p} ({len(oof)} trees) in {time.time()-t0:.1f}s", flush=True)
    C3D.eval_solo_and_bias(oof, trees, refs)
    WA._eval_mae_and_dz(oof, oof_dz, trees, refs)

    if ps_te is not None:
        te_p = ROOT / "preds" / f"test_heat_{a.tag}.npz"
        te_dz = ROOT / "preds" / f"test_dz_{a.tag}.npz"
        np.savez_compressed(te_p, **{k: v.astype(np.float32) for k, v in ps_te.items()})
        np.savez_compressed(te_dz, **{k: v.astype(np.float32) for k, v in dz_te.items()})
        print(f"Saved 5-fold bagged {te_p} & {te_dz} ({len(ps_te)} trees) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
