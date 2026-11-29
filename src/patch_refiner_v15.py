"""Phase 2.2 (Refined 2B): v14-Anchored CoordSoftArgmaxLocNet + PointPatchClsNet + Residual Re-scoring.

Upgrades from Phase 2A diagnosis:
  1. Anchors directly on clean `fi_v14`/`se_v14` candidate peaks (`(beta=0, alpha=0)` reproduces v14).
  2. `CoordSoftArgmaxLocNet`: preserves FULL 5 mm (`L=65`) vertical resolution with CoordConv 2D/1D +
     scatter-max-pooled 3D bin features + 65-bin Soft-Argmax (DSNT) + sub-bin residual (`[-0.10, +0.10]`).
     Evaluates damped localization `z_ref = z + beta * dz_hat` with exact `h_v14` scores FIRST.
  3. `PointPatchClsNet` + clean `v14_c19b+mv4` LR + LGB residual re-scorable via
     `score = (1 - a) * h_v14 + a * s_res` across `FI dists=(0.06, 0.08, 0.10, 0.12)` and `SE dists=(0.04, 0.06, 0.08)`.
  4. Strict Dual-CV Gate per species (`> v14 + 5e-4` on BOTH 5f & Unseen-Group, P/R & test-count guards).

Usage:
  e:\\coda\\.venv\\Scripts\\python.exe src/patch_refiner_v15.py
"""
import os

os.environ["PYTHONWARNINGS"] = "ignore"

import itertools
import json
import sys
import time
from pathlib import Path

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

torch.backends.cudnn.benchmark = False

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
import eval_v2 as V
import evalcv as E
import final_v2 as Fv2
import patch_refiner as PR
import prep_patches as PP
import score_v2 as S
from ensemble import src_of

LABELS = str(DATA / "train" / "branch_references.csv")
FI_PLOTS = (1, 2, 3, 4, 6, 7)
SITES = ("center", "edge", "north", "road", "west")
DZ_STEP = 0.005
N_DZ = 65

V14_TAGS = [
    "v5", "d2rm", "gru1", "n1", "nrm2", "unet2",
    "se_ug1", "tls_2cm_ug1", "unet_rm1", "unet_gru_rm1", "mv2d_tls2_geo",
]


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
            out[i, :, : L - sh] = arr[i, :, sh:]
        elif sh < 0 and (-sh) < L:
            s = -sh
            out[i, :, s:] = arr[i, :, : L - s]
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
    def __init__(self, ch: int, k: int = 5):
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
        self.register_buffer("coord2d", c2)
        self.register_buffer("coord1d", dz_lin.view(1, 1, N_DZ))
        self.register_buffer("dz_offs", torch.arange(-(N_DZ // 2), (N_DZ // 2) + 1, dtype=torch.float32) * DZ_STEP)

        # 2D: keeps L=65 intact while pooling only radially
        self.net2d = nn.Sequential(
            nn.Conv2d(c2d + 2, 24, 3, padding=1, bias=False), nn.BatchNorm2d(24), nn.SiLU(),
            ResBlock2d(24),
            nn.Conv2d(24, 36, 3, stride=(1, 2), padding=1, bias=False), nn.BatchNorm2d(36), nn.SiLU(),
            nn.Conv2d(36, 48, 3, stride=(1, 2), padding=1, bias=False), nn.BatchNorm2d(48), nn.SiLU(),
            nn.AdaptiveAvgPool2d((N_DZ, 1)),
        )
        # 1D: keeps L=65 intact
        self.net1d = nn.Sequential(
            nn.Conv1d(c1d + 1, 24, 5, padding=2, bias=False), nn.BatchNorm1d(24), nn.SiLU(),
            nn.Conv1d(24, 32, 5, padding=2, bias=False), nn.BatchNorm1d(32), nn.SiLU(),
            nn.Conv1d(32, 32, 3, padding=1, bias=False), nn.BatchNorm1d(32), nn.SiLU(),
        )
        # 3D continuous -> per-point MLP -> 5mm scatter-max-pool + global max-pool
        self.p3_mlp = nn.Sequential(
            nn.Linear(c3d, 48), nn.LayerNorm(48), nn.SiLU(),
            nn.Linear(48, 48), nn.LayerNorm(48), nn.SiLU(),
        )
        self.p3_bin = nn.Linear(48, 24)
        self.p3_glob = nn.Linear(48, 24)

        self.fuse = nn.Sequential(
            nn.Conv1d(48 + 48 + 32 + n_geo, 64, 5, padding=2, bias=False), nn.BatchNorm1d(64), nn.SiLU(),
            ResBlock1d(64, 5),
            ResBlock1d(64, 5),
        )
        self.attn_head = nn.Conv1d(64, 1, 1)
        self.res_head = nn.Linear(64, 1)

    def forward(self, x2d, x3d, x1d, geo):
        B = x2d.shape[0]
        f2 = self.net2d(torch.cat([x2d, self.coord2d.expand(B, -1, -1, -1)], dim=1)).squeeze(-1)  # (B, 48, 65)
        f1 = self.net1d(torch.cat([x1d, self.coord1d.expand(B, -1, -1)], dim=1))  # (B, 32, 65)

        mask = x3d[..., 7] > 0.5  # (B, 256)
        h3 = self.p3_mlp(x3d)     # (B, 256, 48)
        m3 = mask.unsqueeze(-1).float()
        h_glob = (h3 * m3 + (1.0 - m3) * (-1e4)).amax(dim=1)
        h_glob = torch.where(mask.sum(1, keepdim=True) > 0, h_glob, torch.zeros_like(h_glob))
        f3_glob = self.p3_glob(h_glob).unsqueeze(-1).expand(-1, -1, N_DZ)  # (B, 24, 65)

        h_bin_src = self.p3_bin(h3).transpose(1, 2)  # (B, 24, 256)
        bz = torch.clamp(torch.floor((x3d[..., 2] + 0.1625) / DZ_STEP).long(), 0, N_DZ - 1)
        idx_b = bz.unsqueeze(1).expand(-1, 24, -1)
        src_masked = torch.where(mask.unsqueeze(1), h_bin_src, torch.full_like(h_bin_src, -1e4))
        f3_bin = torch.full((B, 24, N_DZ), -1e4, device=x3d.device, dtype=h_bin_src.dtype)
        f3_bin.scatter_reduce_(2, idx_b, src_masked, reduce="amax", include_self=True)
        f3_bin = torch.where(f3_bin > -1e3, f3_bin, torch.zeros_like(f3_bin))
        f3 = torch.cat([f3_bin, f3_glob], dim=1)  # (B, 48, 65)

        fg = geo.unsqueeze(-1).expand(-1, -1, N_DZ)
        ff = self.fuse(torch.cat([f2, f3, f1, fg], dim=1))
        w = torch.softmax(self.attn_head(ff).squeeze(1), dim=-1)  # (B, 65)
        dz_c = (w * self.dz_offs[None, :]).sum(dim=-1)
        att_f = (ff * w.unsqueeze(1)).sum(dim=-1)
        dz_r = 0.005 * torch.tanh(self.res_head(att_f).squeeze(-1))
        return torch.clamp(dz_c + dz_r, -0.10, 0.10)


class PointPatchClsNet(nn.Module):
    """Multi-modal whorl vs false-positive classifier at refined position `z_ref`."""

    def __init__(self, c2d=9, c1d=12, c3d=8, n_scalars=34):
        super().__init__()
        self.net2d = nn.Sequential(
            nn.Conv2d(c2d, 24, 3, padding=1, bias=False), nn.BatchNorm2d(24), nn.SiLU(),
            ResBlock2d(24),
            nn.Conv2d(24, 48, 3, stride=(2, 2), padding=1, bias=False), nn.BatchNorm2d(48), nn.SiLU(),
            ResBlock2d(48),
            nn.Conv2d(48, 64, 3, stride=(2, 2), padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(),
            nn.AdaptiveAvgPool2d((3, 2)),
        )
        self.p3_mlp = nn.Sequential(
            nn.Linear(c3d, 48), nn.LayerNorm(48), nn.SiLU(),
            nn.Linear(48, 80), nn.LayerNorm(80), nn.SiLU(),
        )
        self.net1d = nn.Sequential(
            nn.Conv1d(c1d, 24, 5, padding=2, bias=False), nn.BatchNorm1d(24), nn.SiLU(),
            nn.Conv1d(24, 32, 5, stride=2, padding=2, bias=False), nn.BatchNorm1d(32), nn.SiLU(),
            nn.AdaptiveAvgPool1d(4),
        )
        self.sc_mlp = nn.Sequential(nn.Linear(n_scalars, 64), nn.LayerNorm(64), nn.SiLU())
        in_d = 64 * 6 + 80 * 2 + 32 * 4 + 64
        self.head = nn.Sequential(
            nn.Linear(in_d, 160), nn.LayerNorm(160), nn.SiLU(), nn.Dropout(0.20),
            nn.Linear(160, 64), nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x2d, x3d, x1d, sc):
        f2 = self.net2d(x2d).flatten(1)
        mask = (x3d[..., 7:8] > 0.5).float()
        h3 = self.p3_mlp(x3d)
        denom = mask.sum(dim=1).clamp_min(1.0)
        h_mean = (h3 * mask).sum(dim=1) / denom
        h_max = torch.where(mask.sum(1) > 0, (h3 * mask + (1.0 - mask) * (-1e4)).amax(dim=1), torch.zeros_like(h_mean))
        f3 = torch.cat([h_max, h_mean], dim=1)
        f1 = self.net1d(x1d).flatten(1)
        fs = self.sc_mlp(sc)
        return self.head(torch.cat([f2, f3, f1, fs], dim=1)).squeeze(-1)


def _norm_stats_and_apply(X_tr, X_va, X_te=None, axes=(0, 2, 3)):
    mu = X_tr.astype(np.float32).mean(axis=axes, keepdims=True)
    sd = np.maximum(X_tr.astype(np.float32).std(axis=axes, keepdims=True), 1e-3)
    o_tr = ((X_tr.astype(np.float32) - mu) / sd).astype(np.float32)
    o_va = ((X_va.astype(np.float32) - mu) / sd).astype(np.float32)
    o_te = ((X_te.astype(np.float32) - mu) / sd).astype(np.float32) if X_te is not None else None
    return o_tr, o_va, o_te


@torch.no_grad()
def _aug_batch(x2, x3, x1, tgt=None, z_shift_aug=False):
    B = x3.shape[0]
    dev = x3.device
    phi = torch.rand(B, 1, device=dev) * (2.0 * np.pi)
    c, s = torch.cos(phi), torch.sin(phi)
    dx = x3[..., 0].clone()
    dy = x3[..., 1].clone()
    x3 = x3.clone()
    x3[..., 0] = c * dx - s * dy
    x3[..., 1] = s * dx + c * dy

    if z_shift_aug and tgt is not None:
        sh = torch.randint(-2, 3, (B,), device=dev)
        ok = (torch.abs(tgt - sh.float() * DZ_STEP) <= 0.098)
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
                x2n[m, :, : L - k_s] = x2[m, :, k_s:]
                x1n[m, :, : L - k_s] = x1[m, :, k_s:]
            else:
                ab = -k_s
                x2n[m, :, ab:] = x2[m, :, : L - ab]
                x1n[m, :, ab:] = x1[m, :, : L - ab]
        x2 = x2n
        x1 = x1n
        mask = x3[..., 7] > 0.5
        x3[..., 2] = torch.where(mask, x3[..., 2] - sh[:, None].float() * DZ_STEP, x3[..., 2])
        tgt = tgt - sh.float() * DZ_STEP

    x2 = x2 + 0.02 * torch.randn_like(x2)
    x1 = x1 + 0.02 * torch.randn_like(x1)
    return (x2, x3, x1, tgt) if tgt is not None else (x2, x3, x1)


def _train_loc_fold(d_tr, d_te, fold_arr, n_folds, dev, seeds=(0, 1, 2), epochs=30, bs=128):
    N = len(d_tr["z"])
    oof_dz = np.zeros(N, dtype=np.float32)
    te_dz = np.zeros(len(d_te["z"]), dtype=np.float32) if d_te is not None else None

    p2_all, p3_all, p1_all, S_all = d_tr["p2d"], d_tr["p3d"], d_tr["p1d"], d_tr["S"]
    G_all = np.column_stack([S_all[:, 18], S_all[:, 29], S_all[:, 16]]).astype(np.float32)
    if d_te is not None:
        G_te = np.column_stack([d_te["S"][:, 18], d_te["S"][:, 29], d_te["S"][:, 16]]).astype(np.float32)
    # Train only on clean real-whorl candidates: |d_gt| <= 0.10 and h_v14 >= 0.15
    loc_mask = (np.abs(d_tr["d_gt"]) <= 0.10 + 1e-6) & (d_tr["h_v14"] >= 0.15)
    d_gt = d_tr["d_gt"].astype(np.float32)
    is_se_arr = d_tr["is_se"].astype(bool)

    for f in range(n_folds):
        va_m = fold_arr == f
        tr_m = (~va_m) & loc_mask
        va_idx = np.flatnonzero(va_m)
        tr_idx = np.flatnonzero(tr_m)

        x2_tr, x2_va, x2_te = _norm_stats_and_apply(p2_all[tr_idx], p2_all[va_idx], d_te["p2d"] if d_te is not None else None, axes=(0, 2, 3))
        x1_tr, x1_va, x1_te = _norm_stats_and_apply(p1_all[tr_idx], p1_all[va_idx], d_te["p1d"] if d_te is not None else None, axes=(0, 2))

        g_mu = G_all[tr_idx].mean(axis=0, keepdims=True)
        g_sd = np.maximum(G_all[tr_idx].std(axis=0, keepdims=True), 1e-3)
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
        p_te = np.zeros(len(d_te["z"]), dtype=np.float64) if d_te is not None else None

        for sd in seeds:
            torch.manual_seed(sd + 100 * f)
            np.random.seed(sd + 100 * f)
            net = CoordSoftArgmaxLocNet(c2d=p2_all.shape[1], c1d=p1_all.shape[1]).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2.0e-3, total_steps=epochs * steps_ep, pct_start=0.12)
            for _ in range(epochs):
                net.train()
                perm = torch.randperm(len(tr_idx), device=dev)
                for st in range(0, len(tr_idx), bs):
                    bi = perm[st : st + bs]
                    xb2, xb3, xb1, yb = _aug_batch(t_x2[bi], t_x3[bi], t_x1[bi], t_y[bi], z_shift_aug=True)
                    opt.zero_grad(set_to_none=True)
                    pred = net(xb2, xb3, xb1, t_g[bi])
                    loss = (F.smooth_l1_loss(pred, yb, beta=0.008, reduction="none") * t_w[bi]).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    sched.step()
            net.eval()
            with torch.no_grad():
                for st in range(0, len(va_idx), 256):
                    p_va[st : st + 256] += net(
                        torch.from_numpy(x2_va[st : st + 256]).to(dev),
                        torch.from_numpy(x3_va[st : st + 256]).to(dev),
                        torch.from_numpy(x1_va[st : st + 256]).to(dev),
                        torch.from_numpy(g_va[st : st + 256]).to(dev),
                    ).cpu().numpy() / len(seeds)
                if d_te is not None:
                    x3_te_f = d_te["p3d"].astype(np.float32)
                    for st in range(0, len(d_te["z"]), 256):
                        p_te[st : st + 256] += net(
                            torch.from_numpy(x2_te[st : st + 256]).to(dev),
                            torch.from_numpy(x3_te_f[st : st + 256]).to(dev),
                            torch.from_numpy(x1_te[st : st + 256]).to(dev),
                            torch.from_numpy(g_te_n[st : st + 256]).to(dev),
                        ).cpu().numpy() / (len(seeds) * n_folds)
        oof_dz[va_idx] = p_va.astype(np.float32)
        if te_dz is not None:
            te_dz += p_te.astype(np.float32)
        del t_x2, t_x3, t_x1, t_g, t_y, t_w
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return oof_dz, te_dz


def _recenter_inputs(d, dz_hat):
    sh = np.round(dz_hat / DZ_STEP).astype(np.int32)
    p2r = _shift_bins_np(d["p2d"], sh)
    p1r = _shift_bins_np(d["p1d"], sh)
    p3r = d["p3d"].astype(np.float32).copy()
    m3 = p3r[..., 7] > 0.5
    p3r[..., 2] = np.where(m3, p3r[..., 2] - dz_hat[:, None], p3r[..., 2])
    Sr = np.column_stack([d["S"], dz_hat, np.abs(dz_hat)]).astype(np.float32)
    return p2r, p3r, p1r, Sr


def _train_cls_fold(d_tr, dz_tr, y_ref, d_te, dz_te, fold_arr, n_folds, dev, seeds=(0, 1, 2), epochs=26, bs=128):
    N = len(d_tr["z"])
    oof_log = np.zeros(N, dtype=np.float32)
    te_log = np.zeros(len(d_te["z"]), dtype=np.float32) if d_te is not None else None

    p2_r, p3_r, p1_r, S_r = _recenter_inputs(d_tr, dz_tr)
    if d_te is not None:
        p2_te, p3_te, p1_te, S_te = _recenter_inputs(d_te, dz_te)
    is_se_arr = d_tr["is_se"].astype(bool)

    for f in range(n_folds):
        va_idx = np.flatnonzero(fold_arr == f)
        tr_idx = np.flatnonzero(fold_arr != f)

        x2_tr, x2_va, x2_te = _norm_stats_and_apply(p2_r[tr_idx], p2_r[va_idx], p2_te if d_te is not None else None, axes=(0, 2, 3))
        x1_tr, x1_va, x1_te = _norm_stats_and_apply(p1_r[tr_idx], p1_r[va_idx], p1_te if d_te is not None else None, axes=(0, 2))
        s_mu = S_r[tr_idx].mean(axis=0, keepdims=True)
        s_sd = np.maximum(S_r[tr_idx].std(axis=0, keepdims=True), 1e-3)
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
        p_te = np.zeros(len(d_te["z"]), dtype=np.float64) if d_te is not None else None

        for sd in seeds:
            torch.manual_seed(sd + 200 * f + 50)
            np.random.seed(sd + 200 * f + 50)
            net = PointPatchClsNet(c2d=p2_r.shape[1], c1d=p1_r.shape[1], n_scalars=S_r.shape[1]).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=3e-4)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2.0e-3, total_steps=epochs * steps_ep, pct_start=0.12)
            for _ in range(epochs):
                net.train()
                perm = torch.randperm(len(tr_idx), device=dev)
                for st in range(0, len(tr_idx), bs):
                    bi = perm[st : st + bs]
                    xb2, xb3, xb1 = _aug_batch(t_x2[bi], t_x3[bi], t_x1[bi], tgt=None, z_shift_aug=False)
                    opt.zero_grad(set_to_none=True)
                    logits = net(xb2, xb3, xb1, t_s[bi])
                    loss = (F.binary_cross_entropy_with_logits(logits, t_y[bi], reduction="none") * t_w[bi]).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    sched.step()
            net.eval()
            with torch.no_grad():
                for st in range(0, len(va_idx), 256):
                    p_va[st : st + 256] += net(
                        torch.from_numpy(x2_va[st : st + 256]).to(dev),
                        torch.from_numpy(p3_r[va_idx][st : st + 256]).to(dev),
                        torch.from_numpy(x1_va[st : st + 256]).to(dev),
                        torch.from_numpy(s_va[st : st + 256]).to(dev),
                    ).cpu().numpy() / len(seeds)
                if d_te is not None:
                    for st in range(0, len(d_te["z"]), 256):
                        p_te[st : st + 256] += net(
                            torch.from_numpy(x2_te[st : st + 256]).to(dev),
                            torch.from_numpy(p3_te[st : st + 256]).to(dev),
                            torch.from_numpy(x1_te[st : st + 256]).to(dev),
                            torch.from_numpy(s_te_n[st : st + 256]).to(dev),
                        ).cpu().numpy() / (len(seeds) * n_folds)
        oof_log[va_idx] = p_va.astype(np.float32)
        if te_log is not None:
            te_log += p_te.astype(np.float32)
        del t_x2, t_x3, t_x1, t_s, t_y, t_w
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return oof_log, te_log


def _sample_cache6_wstats(zs, ks, base_split):
    """Extract shift-safe 6-sector relief stats from cache6 R maps at exact continuous z."""
    n = len(zs)
    cols = {c: np.zeros(n, dtype=np.float32) for c in ("w3_0", "opp_0", "w3_1", "opp_1", "r31_1", "w3_2", "opp_2")}
    by_k = {}
    for idx, k in enumerate(ks):
        by_k.setdefault(str(k), []).append(idx)
    c6_dir = ROOT / "cache6" / base_split
    for k, idxs in by_k.items():
        c6 = np.load(c6_dir / f"{k}.npz")
        zb = c6["zb"].astype(np.float64)
        R = c6["R"].astype(np.float32)
        w1_1, w3_1, opp_1 = PP._w6_stats(maximum_filter1d(PP._bgsub(R[:, :, 1]), 5, axis=0))
        _, w3_0, opp_0 = PP._w6_stats(maximum_filter1d(PP._bgsub(R[:, :, 0]), 5, axis=0))
        _, w3_2, opp_2 = PP._w6_stats(maximum_filter1d(PP._bgsub(R[:, :, 2]), 5, axis=0))
        r31_1 = w3_1 / (w1_1 + 0.05)
        kz = zs[idxs]
        cols["w3_0"][idxs] = np.interp(kz, zb, w3_0)
        cols["opp_0"][idxs] = np.interp(kz, zb, opp_0)
        cols["w3_1"][idxs] = np.interp(kz, zb, w3_1)
        cols["opp_1"][idxs] = np.interp(kz, zb, opp_1)
        cols["r31_1"][idxs] = np.interp(kz, zb, r31_1)
        cols["w3_2"][idxs] = np.interp(kz, zb, w3_2)
        cols["opp_2"][idxs] = np.interp(kz, zb, opp_2)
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
            hi = int(np.searchsorted(zb, z_i + 0.02 + 1e-6))
            v_max2[i] = float(h[lo:hi].max()) if hi > lo else v_at[i]
        cols[f"{nm}_at"] = v_at
        cols[f"{nm}_m2"] = v_max2
    return cols


def _load_meta_heats(mode: str, ids, zb_map):
    out = {}
    if mode == "5f":
        pairs = [
            ("mv4", "oof_mv2d_tls4_ms.npz"), ("mv3", "oof_mv2d_tls3.npz"),
            ("c3t", "oof_cyl3d_tls1.npz"), ("c3s", "oof_cyl3d_se1.npz"),
            ("fi14", "oof_fi_v14.npz"), ("se14", "oof_se_v14.npz"),
        ] + [(t, f"oof_{t}.npz") for t in V14_TAGS]
    elif mode == "grp":
        pairs = [
            ("mv4", "oof_mv2d_tls4_ms_grp.npz"), ("mv3", "oof_mv2d_tls3_grp.npz"),
            ("c3t", "oof_cyl3d_tls1_grp.npz"), ("c3s", "oof_cyl3d_se1_grp.npz"),
            ("fi14", "oof_fi_v14_grp.npz"), ("se14", "oof_se_v14_grp.npz"),
        ] + [(t, f"oof_{t}.npz") for t in V14_TAGS]
    else:
        pairs = [
            ("mv4", "test_heat_mv2d_tls4_ms.npz"), ("mv3", "test_heat_mv2d_tls3.npz"),
            ("c3t", "test_heat_cyl3d_tls1.npz"), ("c3s", "test_heat_cyl3d_se1.npz"),
            ("fi14", "test_heat_fi_v14.npz"), ("se14", "test_heat_se_v14.npz"),
        ] + [(t, f"test_heat_{t}.npz") for t in V14_TAGS]

    for nm, fn in pairs:
        raw = dict(np.load(ROOT / "preds" / fn))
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
        if all(abs(zi - kz) >= min_dist_m - 1e-6 for kz in kept_z):
            kept_z.append(zi)
            kept_s.append(float(scs[idx]))
    if not kept_z and len(zs):
        bi = int(np.argmax(scs))
        kept_z = [float(zs[bi])]
        kept_s = [float(scs[bi])]
    oz = np.argsort(kept_z)
    return np.round(np.array(kept_z)[oz], 3), np.array(kept_s)[oz]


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
                p_tab[gi, ti], r_tab[gi, ti], tab[gi, ti] = pr, rc, f1
    n_f, pks = PR.nested_pick_any(tab, gvec)
    n_p = np.empty(len(tree_ids), dtype=np.float64)
    n_r = np.empty(len(tree_ids), dtype=np.float64)
    for fi, gval in enumerate(sorted(set(gvec.tolist()))):
        m = gvec == gval
        n_p[m] = p_tab[pks[fi], m]
        n_r[m] = r_tab[pks[fi], m]
    all_bi = int(np.argmax(tab.mean(axis=1)))
    return (
        S.skill(float(n_f.mean()), comb_mean),
        float(n_f.mean()), float(n_p.mean()), float(n_r.mean()),
        [sets[i] for i in pks], sets[all_bi], n_f, n_p, n_r,
    )


def _meta_cv(X_tr, y_tr, f_tr, X_te, sample_w=None, lr_C=0.04):
    lr_oof = np.zeros(len(y_tr), dtype=np.float32)
    lgb_oof = np.zeros(len(y_tr), dtype=np.float32)
    uniq = sorted(set(f_tr.tolist()))
    lr_te = np.zeros(len(X_te), dtype=np.float64) if X_te is not None else None
    lgb_te = np.zeros(len(X_te), dtype=np.float64) if X_te is not None else None
    for f in uniq:
        tr, va = f_tr != f, f_tr == f
        sw_tr = sample_w[tr] if sample_w is not None else None
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=lr_C, max_iter=1000))
        clf.fit(X_tr[tr], y_tr[tr], logisticregression__sample_weight=sw_tr)
        lr_oof[va] = clf.predict_proba(X_tr[va])[:, 1]
        gbm = lgb.LGBMClassifier(
            n_estimators=180, learning_rate=0.03, num_leaves=10, min_child_samples=45,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.50, reg_lambda=25.0,
            random_state=42 + int(f), n_jobs=6, verbose=-1,
        )
        gbm.fit(X_tr[tr], y_tr[tr], sample_weight=sw_tr)
        lgb_oof[va] = gbm.predict_proba(X_tr[va])[:, 1]
        if X_te is not None:
            lr_te += clf.predict_proba(X_te)[:, 1] / len(uniq)
            lgb_te += gbm.predict_proba(X_te)[:, 1] / len(uniq)
    return lr_oof, lgb_oof, (lr_te.astype(np.float32) if X_te is not None else None), (lgb_te.astype(np.float32) if X_te is not None else None)


def _encode_gauss(ks_col, zs_col, sc_col, ids, zb_map, sigma=0.030):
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


def main():
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"patch_refiner_v15 (2B CoordSoftArgmax) device={dev}", flush=True)

    G = E.grids()
    g2 = G["g2"]
    refs, _, _, _, top = V.setup(LABELS, "v5")
    fi_ks = sorted(k for k in g2 if src_of(k) == "FI")
    se_ks = sorted(k for k in g2 if src_of(k) == "SE")
    tls_tr = fi_ks + se_ks
    tls_te = sorted(p.stem for p in (ROOT / "cache6" / "test").glob("*.npz") if src_of(p.stem) in ("FI", "SE"))

    zb_tr = {k: g2[k]["zb"] for k in tls_tr}
    zb_te = {k: np.load(ROOT / "cache6" / "test" / f"{k}.npz")["zb"].astype(np.float64) for k in tls_te}

    d5 = dict(np.load(ROOT / "preds" / "patches_v15_train_5f.npz"))
    dg = dict(np.load(ROOT / "preds" / "patches_v15_train_grp.npz"))
    dt = dict(np.load(ROOT / "preds" / "patches_v15_test.npz"))

    # Exact v14 baselines
    fk_fi = np.array([G["fold"][k] for k in fi_ks])
    pl_fi = np.array([FI_PLOTS.index(int(k) // 100) for k in fi_ks])
    fk_se = np.array([G["fold"][k] for k in se_ks])
    si_se = np.array([SITES.index(k.split("_")[0]) for k in se_ks])
    _, ct_fi = V.comb_table(fi_ks, refs, top)
    cb_fi5 = float(PR.nested_pick_any(ct_fi, fk_fi)[0].mean())
    cb_filo = float(PR.nested_pick_any(ct_fi, pl_fi)[0].mean())
    _, ct_se = V.comb_table(se_ks, refs, top)
    cb_se5 = float(PR.nested_pick_any(ct_se, fk_se)[0].mean())
    cb_selo = float(PR.nested_pick_any(ct_se, si_se)[0].mean())

    def _base_v14_eval(tag_oof, tag_grp, ks, g5, gg, cb5, cbg):
        h5 = dict(np.load(ROOT / "preds" / f"oof_{tag_oof}.npz"))
        hg = dict(np.load(ROOT / "preds" / f"oof_{tag_grp}.npz"))
        sets = list(itertools.product(V.THR, V.DIST))

        def _prf_nested(hm_d, gvec):
            f_t = np.empty((len(sets), len(ks)), dtype=np.float64)
            p_t = np.empty_like(f_t)
            r_t = np.empty_like(f_t)
            for gi, g in enumerate(sets):
                for ti, k in enumerate(ks):
                    pr, rc, f1 = S.tree_prf(Fv2.predict(hm_d[k], zb_tr[k], top[k], *g, 0), refs[k])
                    p_t[gi, ti], r_t[gi, ti], f_t[gi, ti] = pr, rc, f1
            nf, pks = PR.nested_pick_any(f_t, gvec)
            np_v = np.empty(len(ks), dtype=np.float64)
            nr_v = np.empty(len(ks), dtype=np.float64)
            for fi, gval in enumerate(sorted(set(gvec.tolist()))):
                m = gvec == gval
                np_v[m] = p_t[pks[fi], m]
                nr_v[m] = r_t[pks[fi], m]
            bi = int(np.argmax(f_t.mean(1)))
            return nf, np_v, nr_v, sets[bi], float(np_v.mean()), float(nr_v.mean())

        n5, p5_b, r5_b, best_all, mp5, mr5 = _prf_nested(h5, g5)
        ng, pg_b, rg_b, _, mpg, mrg = _prf_nested(hg, gg)
        return (
            S.skill(float(n5.mean()), cb5), S.skill(float(ng.mean()), cbg), best_all, h5, hg,
            (n5, p5_b, r5_b, ng, pg_b, rg_b), mp5, mr5, mpg, mrg,
        )

    b_fi5, b_filo, g_fi14, o5_fi14, og_fi14, b_fi_arrs, bf_p5, bf_r5, bf_pg, bf_rg = _base_v14_eval("fi_v14", "fi_v14_grp", fi_ks, fk_fi, pl_fi, cb_fi5, cb_filo)
    b_se5, b_selo, g_se14, o5_se14, og_se14, b_se_arrs, bs_p5, bs_r5, bs_pg, bs_rg = _base_v14_eval("se_v14", "se_v14_grp", se_ks, fk_se, si_se, cb_se5, cb_selo)
    print(f"Baselines: fi_v14 5f={b_fi5:+.4f} LOPO={b_filo:+.4f} ({g_fi14}) | se_v14 5f={b_se5:+.4f} LOSO={b_selo:+.4f} ({g_se14})", flush=True)

    # ------------------------------------------------------------------
    # Stage A: CoordSoftArgmaxLocNet
    # ------------------------------------------------------------------
    print("\n=== Stage A: CoordSoftArgmaxLocNet ===", flush=True)
    dz5_tr, dz_te = _train_loc_fold(d5, dt, d5["fold"], 5, dev, seeds=(0, 1, 2), epochs=30)
    dzg_tr, _ = _train_loc_fold(dg, None, dg["grp_fold"], 6, dev, seeds=(0, 1, 2), epochs=30)

    for nm, d, dz in (("5f", d5, dz5_tr), ("grp", dg, dzg_tr)):
        for snm, sbit in (("FI", 0), ("SE", 1)):
            m = (d["is_se"] == sbit) & (np.abs(d["d_gt"]) <= 0.10 + 1e-6) & (d["h_v14"] >= 0.15)
            mae0 = float(np.abs(d["d_gt"][m]).mean())
            mae1 = float(np.abs(d["d_gt"][m] - dz[m]).mean())
            w5_0 = float((np.abs(d["d_gt"][m]) <= 0.05).mean())
            w5_1 = float((np.abs(d["d_gt"][m] - dz[m]) <= 0.05).mean())
            print(f"  CoordLocNet {nm:3s} {snm}: MAE {mae0:.4f} -> {mae1:.4f} | <=5cm {100*w5_0:.2f}% -> {100*w5_1:.2f}%", flush=True)

    # Immediate pure-localization beta sweep with exact h_v14 scores
    best_beta = {"FI": 0.0, "SE": 0.0}
    dist_map = {"FI": (0.06, 0.08, 0.10, 0.12), "SE": (0.04, 0.06, 0.08)}
    for src, is_s, ks_s, g5, gg, cb5, cbg, b5, bg in [
        ("FI", 0, fi_ks, fk_fi, pl_fi, cb_fi5, cb_filo, b_fi5, b_filo),
        ("SE", 1, se_ks, fk_se, si_se, cb_se5, cb_selo, b_se5, b_selo),
    ]:
        print(f"\n--- Pure-Localization Damped Beta Sweep ({src}, exact h_v14 scores) ---", flush=True)
        m5 = d5["is_se"] == is_s
        mg = dg["is_se"] == is_s
        base_bal = None
        best_sc = -1e9
        for beta in (0.0, 0.20, 0.35, 0.50, 0.65, 0.80, 1.00):
            z5_b = d5["z"][m5] + beta * dz5_tr[m5]
            zg_b = dg["z"][mg] + beta * dzg_tr[mg]
            sk5, f15, p5, r5, _, all5, _, _, _ = _eval_cont_nms(z5_b, d5["h_v14"][m5], d5["k"][m5], ks_s, refs, g5, cb5, dist_map[src], V.THR)
            skg, f1g, pg, rg, _, _, _, _, _ = _eval_cont_nms(zg_b, dg["h_v14"][mg], dg["k"][mg], ks_s, refs, gg, cbg, dist_map[src], V.THR)
            print(f"  beta={beta:.2f} | 5f={sk5:+.4f} (d={sk5-b5:+.4f} P={p5:.3f} R={r5:.3f} all={all5}) | GRP={skg:+.4f} (d={skg-bg:+.4f})", flush=True)
            if beta == 0.0:
                base_bal = (sk5, skg)
            elif sk5 > max(b5, base_bal[0]) + 1e-4 and skg > max(bg, base_bal[1]) + 1e-4:
                sc = min(sk5 - base_bal[0], skg - base_bal[1]) + 0.3 * 0.5 * (sk5 + skg)
                if sc > best_sc:
                    best_sc = sc
                    best_beta[src] = beta
        print(f"-> Best {src} damping beta = {best_beta[src]:.2f}", flush=True)

    b5_vec = np.where(d5["is_se"] == 1, best_beta["SE"], best_beta["FI"]).astype(np.float32)
    bg_vec = np.where(dg["is_se"] == 1, best_beta["SE"], best_beta["FI"]).astype(np.float32)
    bt_vec = np.where(dt["is_se"] == 1, best_beta["SE"], best_beta["FI"]).astype(np.float32)
    dz5_u = dz5_tr * b5_vec
    dzg_u = dzg_tr * bg_vec
    dzt_u = dz_te * bt_vec

    def _post_target(d, dz_used):
        z_ref = d["z"] + dz_used
        y_ref = np.zeros(len(z_ref), dtype=np.uint8)
        for i in range(len(z_ref)):
            gt = refs[str(d["k"][i])]
            if np.min(np.abs(gt - float(z_ref[i]))) <= S.TOL + S.EPS:
                y_ref[i] = 1
        return z_ref.astype(np.float32), y_ref

    z5_ref, y5_ref = _post_target(d5, dz5_u)
    zg_ref, yg_ref = _post_target(dg, dzg_u)
    zt_ref = (dt["z"] + dzt_u).astype(np.float32)

    # ------------------------------------------------------------------
    # Stage B: PointPatchClsNet + Clean Low-DOF Tabular Residuals
    # ------------------------------------------------------------------
    print("\n=== Stage B: PointPatchClsNet + Clean Residual Classifiers ===", flush=True)
    cls5_tr, cls_te = _train_cls_fold(d5, dz5_u, y5_ref, dt, dzt_u, d5["fold"], 5, dev, seeds=(0, 1, 2), epochs=26)
    clsg_tr, _ = _train_cls_fold(dg, dzg_u, yg_ref, None, None, dg["grp_fold"], 6, dev, seeds=(0, 1, 2), epochs=26)

    hm5 = _load_meta_heats("5f", tls_tr, zb_tr)
    hmg = _load_meta_heats("grp", tls_tr, zb_tr)
    hmt = _load_meta_heats("test", tls_te, zb_te)

    hf5 = _sample_heat_features(z5_ref, d5["k"], zb_tr, hm5)
    hfg = _sample_heat_features(zg_ref, dg["k"], zb_tr, hmg)
    hft = _sample_heat_features(zt_ref, dt["k"], zb_te, hmt)

    w6_5 = _sample_cache6_wstats(z5_ref, d5["k"], "train")
    w6_g = _sample_cache6_wstats(zg_ref, dg["k"], "train")
    w6_t = _sample_cache6_wstats(zt_ref, dt["k"], "test")

    def _build_c19b_mv4(d, hf, w6):
        # Clean v14_c19b+mv4 features: shift-safe SE & TLS LR stack
        cols = [
            d["h_v14"],
            hf["d2rm_m2"], hf["gru1_m2"], hf["n1_m2"], hf["nrm2_m2"], hf["unet2_m2"],
            hf["se_ug1_m2"], hf["tls_2cm_ug1_m2"],
            d["S"][:, 7], d["S"][:, 10], d["S"][:, 11], d["S"][:, 16],  # sharp_v14, d_min_nb, h_rel_nb, zr_bot
            w6["w3_1"], w6["opp_1"], w6["r31_1"], w6["w3_0"], w6["opp_0"],
            d["S"][:, 19], d["S"][:, 22],  # w_in_wood, w_az_cov
            hf["mv4_m2"], hf["mv3_m2"],
        ]
        return np.column_stack(cols).astype(np.float32)

    def _build_full_tab(d, dz_used, cls_log, hf, w6):
        cols = [d["h_v14"], cls_log, dz_used, np.abs(dz_used)]
        for ci in range(d["S"].shape[1]):
            cols.append(d["S"][:, ci])
        for wn in ("w3_0", "opp_0", "w3_1", "opp_1", "r31_1", "w3_2", "opp_2"):
            cols.append(w6[wn])
        for nm in ["mv4", "mv3", "c3t", "c3s"] + V14_TAGS:
            cols.append(hf[f"{nm}_at"])
            cols.append(hf[f"{nm}_m2"])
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
    alphas = (0.0, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50)

    for src, is_s, ks_s, g5, gg, cb5, cbg, b5, bg, bp5, br5, bpg, brg, b_arrs, te_file_v14, cnt_rng in [
        ("FI", 0, fi_ks, fk_fi, pl_fi, cb_fi5, cb_filo, b_fi5, b_filo, bf_p5, bf_r5, bf_pg, bf_rg, b_fi_arrs, "test_heat_fi_v14.npz", (1380, 1520)),
        ("SE", 1, se_ks, fk_se, si_se, cb_se5, cb_selo, b_se5, b_selo, bs_p5, bs_r5, bs_pg, bs_rg, b_se_arrs, "test_heat_se_v14.npz", (600, 780)),
    ]:
        print(f"\n=== Stage C Residual Blend Dual-CV Sweep ({src}, beta={best_beta[src]:.2f}) ===", flush=True)
        m5 = d5["is_se"] == is_s
        mg = dg["is_se"] == is_s
        mt = dt["is_se"] == is_s
        te_ids_s = [k for k in tls_te if (1 if src_of(k) == "SE" else 0) == is_s]

        sw5_se = np.where(d5["is_se"] == 1, 3.0 if is_s == 1 else 0.4, 1.0).astype(np.float32)
        swg_se = np.where(dg["is_se"] == 1, 3.0 if is_s == 1 else 0.4, 1.0).astype(np.float32)

        lr5_c19, _, lrte_c19, _ = _meta_cv(X5_c19, y5_ref, d5["fold"], Xt_c19, sample_w=sw5_se, lr_C=0.04)
        lrg_c19, _, _, _ = _meta_cv(Xg_c19, yg_ref, dg["grp_fold"], None, sample_w=swg_se, lr_C=0.04)
        lr5_f, lgb5_f, lrte_f, lgbte_f = _meta_cv(X5_full, y5_ref, d5["fold"], Xt_full, sample_w=sw5_se, lr_C=0.04)
        lrg_f, lgbg_f, _, _ = _meta_cv(Xg_full, yg_ref, dg["grp_fold"], None, sample_w=swg_se, lr_C=0.04)

        cls5_p = _sigmoid(cls5_tr[m5])
        clsg_p = _sigmoid(clsg_tr[mg])
        clst_p = _sigmoid(cls_te[mt])

        res_sources = [
            ("Loc_h14_only", d5["h_v14"][m5], dg["h_v14"][mg], dt["h_v14"][mt]),
            ("ClsNet", cls5_p, clsg_p, clst_p),
            ("LR_c19b_mv4", lr5_c19[m5], lrg_c19[mg], lrte_c19[mt]),
            ("LGB_res", lgb5_f[m5], lgbg_f[mg], lgbte_f[mt]),
            ("50Cls_50LR19", 0.5 * cls5_p + 0.5 * lr5_c19[m5], 0.5 * clsg_p + 0.5 * lrg_c19[mg], 0.5 * clst_p + 0.5 * lrte_c19[mt]),
            ("LR_full", lr5_f[m5], lrg_f[mg], lrte_f[mt]),
        ]

        hv14_5 = d5["h_v14"][m5]
        hv14_g = dg["h_v14"][mg]
        hv14_t = dt["h_v14"][mt]
        k_te_s = dt["k"][mt]
        z_te_s = zt_ref[mt]

        best_c = None
        seen_a0 = False
        for rnm, r5_s, rg_s, rte_s in res_sources:
            for a in alphas:
                if a == 0.0 and seen_a0:
                    continue
                if a == 0.0:
                    seen_a0 = True
                if rnm == "Loc_h14_only" and a > 0.0:
                    continue
                s5_v = (1.0 - a) * hv14_5 + a * r5_s
                sg_v = (1.0 - a) * hv14_g + a * rg_s
                ste_v = (1.0 - a) * hv14_t + a * rte_s

                sk5, f15, p5, r5, pk5, all5, nf5, np5, nr5 = _eval_cont_nms(z5_ref[m5], s5_v, d5["k"][m5], ks_s, refs, g5, cb5, dist_map[src], V.THR)
                skg, f1g, pg, rg, pkg, allg, nfg, npg, nrg = _eval_cont_nms(zg_ref[mg], sg_v, dg["k"][mg], ks_s, refs, gg, cbg, dist_map[src], V.THR)
                thr_f, dist_f = all5
                te_cnt = 0
                for tid in te_ids_s:
                    mk = k_te_s == tid
                    pz, _ = _continuous_nms_tree(z_te_s[mk], ste_v[mk], thr_f, dist_f)
                    te_cnt += len(pz)

                pr_ok = (p5 >= bp5 - 0.015) and (r5 >= br5 - 0.015) and (pg >= bpg - 0.015) and (rg >= brg - 0.015)
                cnt_ok = cnt_rng[0] <= te_cnt <= cnt_rng[1]
                beats = (sk5 > b5 + 5e-4) and (skg > bg + 5e-4) and pr_ok and cnt_ok
                if beats or a == 0.0:
                    tag_b = "PASS" if beats else "BASE"
                    print(
                        f"  {tag_b} {rnm:14s} a={a:.2f} | 5f={sk5:+.4f} ({sk5-b5:+.4f} P={p5:.3f} R={r5:.3f} all={all5}) | "
                        f"GRP={skg:+.4f} ({skg-bg:+.4f} P={pg:.3f} R={rg:.3f}) | te={te_cnt}",
                        flush=True,
                    )
                if beats:
                    sc = min(sk5 - b5, skg - bg) + 0.4 * 0.5 * (sk5 + skg)
                    if best_c is None or sc > best_c[0]:
                        best_c = (sc, f"{rnm}_a{a:.2f}_b{best_beta[src]:.2f}", sk5, skg, f15, f1g, all5, s5_v, sg_v, ste_v, (nf5, np5, nr5, nfg, npg, nrg))

        if best_c is not None:
            _, nm_win, sk5, skg, f15, f1g, best_cfg, s5_v, sg_v, ste_v, eval_arrs = best_c
            adopted = True
            print(f"-> ADOPTED {src} v15: {nm_win} | 5f={sk5:+.4f} GRP={skg:+.4f} cfg={best_cfg}", flush=True)
            thr_f, dist_f = best_cfg
            rows = []
            for tid in te_ids_s:
                mk = k_te_s == tid
                pz, _ = _continuous_nms_tree(z_te_s[mk], ste_v[mk], thr_f, dist_f)
                rows += [(tid, round(float(z), 3), j + 1) for j, z in enumerate(pz)]
                if tid == "west_008":
                    low_c = int(np.sum((pz >= 2.8) & (pz <= 4.6)))
                    up_c = int(np.sum(pz > 16.0))
                    print(f"  [SANITY west_008]: {len(pz)} whorls min={pz.min():.3f} max={pz.max():.3f} low[2.8..4.6]={low_c} upper(>16)={up_c} Zs={np.round(pz,2).tolist()}", flush=True)

            oof_h5 = _encode_gauss(d5["k"][m5], z5_ref[m5], s5_v, ks_s, zb_tr)
            oof_hg = _encode_gauss(dg["k"][mg], zg_ref[mg], sg_v, ks_s, zb_tr)
            te_h = _encode_gauss(k_te_s, z_te_s, ste_v, te_ids_s, zb_te)
            cfg_meta = dict(thr=float(thr_f), dist_m=float(dist_f), beta=float(best_beta[src]), n_whorls=len(rows))
            ef5, ep5, er5, efg, epg, erg = eval_arrs
            eval_payload = dict(
                ids=np.array(ks_s), adopted=np.array([1]),
                f1_5f=ef5, p_5f=ep5, r_5f=er5, f1_grp=efg, p_grp=epg, r_grp=erg,
                k_5f=d5["k"][m5], z_5f=z5_ref[m5], sc_5f=s5_v,
                k_grp=dg["k"][mg], z_grp=zg_ref[mg], sc_grp=sg_v,
                thr=np.array([float(thr_f)]), dist_m=np.array([float(dist_f)]),
            )
        else:
            adopted = False
            nm_win = f"{src.lower()}_v14_fallback"
            sk5, skg = b5, bg
            print(f"-> GATE {src}: No candidate beat {src.lower()}_v14 on BOTH 5f & GRP -> preserving v14.", flush=True)
            w14 = pd.read_csv(ROOT / "preds" / "whorls_v14_pure.csv")
            w14["TreeID"] = w14["TreeID"].astype(str)
            w_s = w14[w14["TreeID"].map(src_of) == src].copy()
            rows = list(zip(w_s["TreeID"], w_s["Z"], w_s["whorl_number"]))
            oof_h5 = o5_fi14 if is_s == 0 else o5_se14
            oof_hg = og_fi14 if is_s == 0 else og_se14
            te_h = dict(np.load(ROOT / "preds" / te_file_v14))
            cfg_meta = dict(fallback="v14", beta=float(best_beta[src]), n_whorls=len(rows))
            ef5, ep5, er5, efg, epg, erg = b_arrs
            eval_payload = dict(
                ids=np.array(ks_s), adopted=np.array([0]),
                f1_5f=ef5, p_5f=ep5, r_5f=er5, f1_grp=efg, p_grp=epg, r_grp=erg,
            )

        pd.DataFrame(rows, columns=["TreeID", "Z", "whorl_number"]).to_csv(
            ROOT / "preds" / f"whorls_{src.lower()}_v15.csv", index=False
        )
        np.savez_compressed(ROOT / "preds" / f"oof_{src.lower()}_v15.npz", **{k: oof_h5[k].astype(np.float32) for k in ks_s})
        np.savez_compressed(ROOT / "preds" / f"oof_{src.lower()}_v15_grp.npz", **{k: oof_hg[k].astype(np.float32) for k in ks_s})
        np.savez_compressed(ROOT / "preds" / f"test_heat_{src.lower()}_v15.npz", **{k: te_h[k].astype(np.float32) for k in te_ids_s})
        np.savez_compressed(ROOT / "preds" / f"oof_eval_{src.lower()}_v15.npz", **eval_payload)
        results_meta[src] = dict(adopted=adopted, name=nm_win, base_5f=b5, base_grp=bg, v15_5f=sk5, v15_grp=skg, cfg=cfg_meta)

    with open(ROOT / "preds" / "v15_whorl_meta.json", "w") as f:
        json.dump(results_meta, f, indent=2)
    print(f"\nCompleted Phase 2B in {time.time()-t0:.1f}s -> preds/v15_whorl_meta.json", flush=True)


if __name__ == "__main__":
    main()
