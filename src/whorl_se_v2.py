"""Clean, non-overfitting TLS (FI + SE) multi-scale whorl detector for SE & FI.

Upgrades over whorl_se.py:
  1. Drops tree-fingerprint channels (no is_SE, H/20, log10(n_points), zb/20, zb/H) to prevent site/tree overfitting.
  2. Keeps 12 compact rotation-invariant 6-wedge multi-branch & -4 cm droop-ray channels appended to cache6 (C1d = 91, R2d = 5).
  3. Supports --downsample 2 (2-cm grid during training/inference, linearly interpolated back to 1-cm cache6 grid on save).
  4. Supports pure 1-D Res-UNet (unet), ConvNeXt-UNet+Attn (convnext_unet), and UNet+BiGRU (unet_gru) with CircConv2d + multi-branch pooling.
  5. Uses exact whorl_cnn.folds_for(all_189_ids, src) for zero-leakage evaluation on both 5-fold CV and SE Leave-One-Site-Out CV.

usage:
  python src/whorl_se_v2.py both --tag tls_2cm_ug1 --downsample 2 --arch unet_gru --epochs 80 --steps 30 --bs 24 --seeds 3 --sigma 0.030 --se-prob 0.25
  python src/whorl_se_v2.py both --tag tls_urm1    --downsample 1 --arch unet     --epochs 75 --steps 30 --bs 24 --seeds 3 --sigma 0.030 --se-prob 0.25
  python src/whorl_se_v2.py both --tag tls_cn1     --downsample 1 --arch convnext_unet --epochs 75 --steps 30 --bs 24 --seeds 3 --sigma 0.030 --se-prob 0.25
"""
import argparse, itertools, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import uniform_filter1d
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import whorl_cnn as W
import eval_v2 as V
import score_v2 as S
import final_v2 as Fv2
from ensemble import src_of

NS_R = 36
N_R2D = 5   # log1p(10 * [R0, R1, R2, ex1, ray12_droop])


def _shift_z(arr, dz):
    out = np.zeros_like(arr)
    if dz < 0:
        k = -dz
        out[k:] = arr[:-k]
        out[:k] = arr[0:1]
    elif dz > 0:
        out[:-dz] = arr[dz:]
        out[-dz:] = arr[-1:]
    else:
        out[:] = arr
    return out


def _bg_sub(M):
    """Local +/-15 cm background subtraction excluding +/-4 cm core."""
    s31 = uniform_filter1d(M, size=31, axis=0, mode="nearest")
    s9 = uniform_filter1d(M, size=9, axis=0, mode="nearest")
    bg = (31.0 * s31 - 9.0 * s9) / 22.0
    return np.maximum(M - bg, 0.0).astype(np.float32)


def _wedge6_compact(M):
    """Phase-averaged 6-wedge (60 deg) w3, opp, and w3/(w1+0.05) for M: (L, 36)."""
    L = M.shape[0]
    w3_acc = np.zeros(L, np.float32)
    opp_acc = np.zeros(L, np.float32)
    rat_acc = np.zeros(L, np.float32)
    for sh in (0, 2, 4):
        Ms = np.roll(M, sh, axis=1) if sh else M
        w = Ms.reshape(L, 6, 6).max(axis=2)
        ws = np.sort(w, axis=1)
        w1 = ws[:, -1]
        w3 = ws[:, -3]
        w3_acc += w3
        opp_acc += np.minimum(w[:, :3], w[:, 3:]).mean(axis=1)
        rat_acc += w3 / (w1 + 0.05)
    inv = 1.0 / 3.0
    return w3_acc * inv, opp_acc * inv, rat_acc * inv


def _eff_sectors(M):
    s = M.sum(axis=1, keepdims=True) + 1e-6
    p = M / s
    return (np.exp(-np.sum(p * np.log(p + 1e-9), axis=1)) / 36.0).astype(np.float32)


def build_features(d, downsample=1):
    """Build pure local 3D geometry features X1d (91 ch) and R2d (5 ch) from cache6 dict."""
    X = d["X"].astype(np.float32)          # (L, 79)
    R = d["R"].astype(np.float32)          # (L, 36, 3)
    zb_orig = d["zb"].astype(np.float32)

    R0, R1, R2 = R[:, :, 0], R[:, :, 1], R[:, :, 2]
    ex0, ex1, ex2 = _bg_sub(R0), _bg_sub(R1), _bg_sub(R2)
    ray12_droop = np.sqrt(np.maximum(R1 * _shift_z(R2, -4), 0.0)).astype(np.float32)

    w3_ex0, opp_ex0, r31_ex0 = _wedge6_compact(ex0)
    w3_ex1, opp_ex1, r31_ex1 = _wedge6_compact(ex1)
    w3_ex2, opp_ex2, _ = _wedge6_compact(ex2)
    w3_dr, opp_dr, _ = _wedge6_compact(ray12_droop)
    eff0 = _eff_sectors(ex0)
    eff1 = _eff_sectors(ex1)

    extra12 = np.column_stack([
        w3_ex0, opp_ex0, w3_ex1, opp_ex1, w3_ex2, opp_ex2, w3_dr, opp_dr,
        r31_ex0, r31_ex1, eff0, eff1,
    ]).astype(np.float32)

    X1d = np.hstack([X, extra12]).astype(np.float32)   # 79 + 12 = 91 channels
    R2d = np.stack([
        np.log1p(R0 * 10.0),
        np.log1p(R1 * 10.0),
        np.log1p(R2 * 10.0),
        np.log1p(ex1 * 10.0),
        np.log1p(ray12_droop * 10.0),
    ], axis=-1).astype(np.float32)

    if downsample > 1:
        L2 = len(zb_orig) // downsample
        n_use = L2 * downsample
        zb = zb_orig[:n_use].reshape(L2, downsample).mean(axis=1).astype(np.float32)
        X1d = X1d[:n_use].reshape(L2, downsample, X1d.shape[1]).mean(axis=1).astype(np.float32)
        R2d = R2d[:n_use].reshape(L2, downsample, NS_R, N_R2D).mean(axis=1).astype(np.float32)
    else:
        zb = zb_orig
    return zb, zb_orig, X1d, R2d


def load_tls(split, downsample=1):
    trees = {}
    for f in sorted((ROOT / "cache6" / split).glob("*.npz")):
        tid = f.stem
        if src_of(tid) not in ("FI", "SE"):
            continue
        d = np.load(f)
        zb, zb_orig, X1d, R2d = build_features(d, downsample=downsample)
        trees[tid] = dict(
            zb=zb,
            zb_orig=zb_orig,
            X1d=X1d,
            R2d=R2d,
            H=float(d["H"]),
            is_se=(src_of(tid) == "SE"),
        )
    return trees


class CircConv2d(nn.Module):
    def __init__(self, ci, co, kz, ka, dz=1):
        super().__init__()
        self.pa = ka // 2
        self.c = nn.Conv2d(ci, co, (kz, ka), padding=(dz * (kz // 2), 0), dilation=(dz, 1))
        self.n = nn.GroupNorm(4, co)

    def forward(self, x):
        if self.pa:
            x = torch.cat([x[..., -self.pa:], x, x[..., :self.pa]], dim=-1)
        return F.gelu(self.n(self.c(x)))


class Block1d(nn.Module):
    def __init__(self, w, d, drop=0.12):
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


class ConvNeXtBlock1d(nn.Module):
    def __init__(self, w, k=9, dil=1, drop=0.12):
        super().__init__()
        self.dw = nn.Conv1d(w, w, k, padding=dil * (k // 2), dilation=dil, groups=w)
        self.gn = nn.GroupNorm(8, w)
        self.pw1 = nn.Conv1d(w, 2 * w, 1)
        self.se1 = nn.Conv1d(2 * w, max(8, w // 2), 1)
        self.se2 = nn.Conv1d(max(8, w // 2), 2 * w, 1)
        self.pw2 = nn.Conv1d(2 * w, w, 1)
        self.drop = nn.Dropout1d(drop) if drop > 0 else nn.Identity()

    def forward(self, x):
        h = self.gn(self.dw(x))
        h = F.gelu(self.pw1(h))
        s = torch.sigmoid(self.se2(F.gelu(self.se1(h.mean(-1, keepdim=True)))))
        h = self.pw2(h * s)
        return x + self.drop(h)


def pool_azimuth(h2):
    """Multi-branch pooling over 36 azimuth sectors: max, mean, q75, and 6-wedge 3rd-largest."""
    B, C, L, _ = h2.shape
    p_max = h2.amax(dim=3)
    p_mean = h2.mean(dim=3)
    p_q75 = torch.kthvalue(h2, 27, dim=3).values
    w0 = h2.reshape(B, C, L, 6, 6).amax(dim=4)
    w0_3 = torch.kthvalue(w0, 4, dim=3).values
    h2s = torch.roll(h2, shifts=3, dims=3)
    w1 = h2s.reshape(B, C, L, 6, 6).amax(dim=4)
    w1_3 = torch.kthvalue(w1, 4, dim=3).values
    p_w3 = 0.5 * (w0_3 + w1_3)
    return torch.cat([p_max, p_mean, p_q75, p_w3], dim=1)


class SENetV2(nn.Module):
    def __init__(self, c1d, arch="unet", w=64, drop=0.12, dils=None):
        super().__init__()
        self.arch = arch
        self.r2d = nn.Sequential(
            CircConv2d(N_R2D, 16, 5, 3, dz=1),
            CircConv2d(16, 16, 5, 3, dz=2),
            CircConv2d(16, 16, 5, 3, dz=4),
        )
        c_in = c1d + 64
        self.inp = nn.Conv1d(c_in, w, 5, padding=2)
        if arch == "convnext_unet":
            cdils = (1, 2, 4, 8, 16, 1, 2, 4)
            self.blocks = nn.Sequential(*[ConvNeXtBlock1d(w, k=9, dil=d, drop=drop) for d in cdils])
            self.d1 = nn.Conv1d(w, w, 4, stride=2, padding=1)
            self.b1 = nn.Sequential(ConvNeXtBlock1d(w, 9, 1, drop), ConvNeXtBlock1d(w, 9, 2, drop))
            self.d2 = nn.Conv1d(w, w, 4, stride=2, padding=1)
            self.b2 = nn.Sequential(ConvNeXtBlock1d(w, 9, 1, drop), ConvNeXtBlock1d(w, 9, 2, drop), ConvNeXtBlock1d(w, 9, 4, drop))
        else:
            dils = dils or (1, 2, 4, 8, 16, 1, 2, 4)
            self.blocks = nn.Sequential(*[Block1d(w, d, drop=drop) for d in dils])
            self.d1 = nn.Conv1d(w, w, 4, stride=2, padding=1)
            self.b1 = nn.Sequential(Block1d(w, 1, drop), Block1d(w, 2, drop))
            self.d2 = nn.Conv1d(w, w, 4, stride=2, padding=1)
            self.b2 = nn.Sequential(Block1d(w, 1, drop), Block1d(w, 2, drop), Block1d(w, 4, drop))

        self.u2 = nn.ConvTranspose1d(w, w, 4, stride=2, padding=1)
        self.m2 = nn.Conv1d(2 * w, w, 3, padding=1)
        self.u1 = nn.ConvTranspose1d(w, w, 4, stride=2, padding=1)
        self.m1 = nn.Conv1d(2 * w, w, 3, padding=1)

        self.use_attn = arch == "convnext_unet"
        if self.use_attn:
            self.an1 = nn.LayerNorm(w)
            self.attn = nn.MultiheadAttention(w, num_heads=4, dropout=0.1, batch_first=True)
            self.ffn = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 2 * w), nn.GELU(), nn.Linear(2 * w, w))

        self.use_gru = arch == "unet_gru"
        if self.use_gru:
            self.gru = nn.GRU(w, w // 2, batch_first=True, bidirectional=True)
            self.gn = nn.GroupNorm(8, w)

        self.out = nn.Conv1d(w, 1, 1)

    def forward(self, x1d, r2d):
        h2 = self.r2d(r2d)
        hp = pool_azimuth(h2)
        h = self.blocks(self.inp(torch.cat([x1d, hp], dim=1)))
        s1 = self.b1(F.gelu(self.d1(h)))
        s2 = self.b2(F.gelu(self.d2(s1)))
        if self.use_attn:
            ht = s2.transpose(1, 2)
            ht_n = self.an1(ht)
            a, _ = self.attn(ht_n, ht_n, ht_n, need_weights=False)
            ht = ht + a
            ht = ht + self.ffn(ht)
            s2 = ht.transpose(1, 2)
        u2 = self.u2(s2)
        if u2.shape[-1] != s1.shape[-1]:
            u2 = F.interpolate(u2, size=s1.shape[-1], mode="linear", align_corners=False)
        u2 = F.gelu(self.m2(torch.cat([u2, s1], dim=1)))
        u1 = self.u1(u2)
        if u1.shape[-1] != h.shape[-1]:
            u1 = F.interpolate(u1, size=h.shape[-1], mode="linear", align_corners=False)
        h = h + F.gelu(self.m1(torch.cat([u1, h], dim=1)))
        if self.use_gru:
            g, _ = self.gru(h.transpose(1, 2))
            h = F.gelu(h + self.gn(g.transpose(1, 2)))
        return self.out(h).squeeze(1)


def fit_norm(trees, ids):
    all1 = np.concatenate([trees[i]["X1d"] for i in ids], axis=0)
    mu1 = all1.mean(0).astype(np.float32)
    sd1 = (all1.std(0) + 1e-6).astype(np.float32)
    r_sum = np.zeros(N_R2D, np.float64)
    r_sq = np.zeros(N_R2D, np.float64)
    n_tot = 0
    for i in ids:
        r = trees[i]["R2d"].reshape(-1, N_R2D).astype(np.float64)
        r_sum += r.sum(0)
        r_sq += (r * r).sum(0)
        n_tot += len(r)
    mu2 = (r_sum / n_tot).astype(np.float32)
    sd2 = (np.sqrt(np.maximum(r_sq / n_tot - mu2 * mu2, 1e-8)) + 1e-6).astype(np.float32)
    return mu1, sd1, mu2, sd2


def prepare_gpu(trees, ids, mu1, sd1, mu2, sd2, se_prob, dev, crop):
    N = len(ids)
    C1 = len(mu1)
    lens_np = np.array([len(trees[i]["zb"]) for i in ids], dtype=np.int64)
    Lmax = max(int(lens_np.max()), crop)
    X1_pad = np.zeros((N, Lmax, C1), np.float32)
    R2_pad = np.zeros((N, Lmax, NS_R, N_R2D), np.float16)
    z0_np = np.zeros(N, np.float32)
    is_se_np = np.array([trees[i]["is_se"] for i in ids], dtype=np.bool_)
    max_z = max(max((len(trees[i]["Z"]) for i in ids), default=1), 1)
    Z_pad = np.full((N, max_z), 1e6, np.float32)
    binw = float(trees[ids[0]]["zb"][1] - trees[ids[0]]["zb"][0])

    for k, tid in enumerate(ids):
        t = trees[tid]
        n = len(t["zb"])
        X1_pad[k, :n] = (t["X1d"] - mu1) / sd1
        R2_pad[k, :n] = ((t["R2d"] - mu2) / sd2).astype(np.float16)
        z0_np[k] = float(t["zb"][0])
        if len(t["Z"]):
            Z_pad[k, :len(t["Z"])] = t["Z"]

    n_se = int(is_se_np.sum())
    n_fi = N - n_se
    w = np.where(is_se_np, se_prob / max(n_se, 1), (1.0 - se_prob) / max(n_fi, 1))
    probs = torch.from_numpy((w / w.sum()).astype(np.float32)).to(dev)

    return dict(
        X1=torch.from_numpy(X1_pad).to(dev),
        R2=torch.from_numpy(R2_pad).to(dev),
        lens=torch.from_numpy(lens_np).to(dev),
        Z=torch.from_numpy(Z_pad).to(dev),
        z0=torch.from_numpy(z0_np).to(dev),
        is_se=torch.from_numpy(is_se_np).to(dev),
        probs=probs,
        binw=binw,
        Lmax=Lmax,
        N=N,
        C1=C1,
        crop=crop,
    )


@torch.no_grad()
def sample_batch(gd, dev, bs, sigma, fi_stretch, se_stretch):
    CROP = gd["crop"]
    Lmax = gd["Lmax"]
    lens = gd["lens"]
    idx = torch.multinomial(gd["probs"], bs, replacement=True)
    is_se = gd["is_se"][idx]

    u_rnd = torch.rand(bs, device=dev)
    f_fi = fi_stretch[0] + (fi_stretch[1] - fi_stretch[0]) * u_rnd
    f_se = se_stretch[0] + (se_stretch[1] - se_stretch[0]) * u_rnd
    f = torch.where(is_se, f_se, f_fi)

    span = CROP / f
    max_s = torch.clamp(lens[idx].float() - 1.0 - span, min=0.0)
    s0 = torch.rand(bs, device=dev) * max_s
    ar = torch.arange(CROP, device=dev, dtype=torch.float32)[None, :]
    u = s0[:, None] + ar / f[:, None]
    valid = u <= (lens[idx].float()[:, None] - 1.0)
    u_c = torch.clamp(u, min=0.0, max=float(Lmax - 1))
    i0 = torch.minimum(u_c.long(), torch.clamp(lens[idx][:, None] - 2, min=0))
    i1 = torch.clamp(i0 + 1, max=Lmax - 1)
    w_ = torch.clamp(u_c - i0.float(), 0.0, 1.0)

    idx_exp = idx[:, None]
    x1 = (gd["X1"][idx_exp, i0] * (1.0 - w_.unsqueeze(-1)) + gd["X1"][idx_exp, i1] * w_.unsqueeze(-1)) * valid.unsqueeze(-1)
    x1 = x1.permute(0, 2, 1).contiguous()

    r0 = gd["R2"][idx_exp, i0].float()
    r1 = gd["R2"][idx_exp, i1].float()
    r2 = (r0 * (1.0 - w_[:, :, None, None]) + r1 * w_[:, :, None, None]) * valid[:, :, None, None]

    # Fast torch.gather circular azimuth rotation + random mirror flip
    shift = torch.randint(0, NS_R, (bs,), device=dev)
    flip = torch.randint(0, 2, (bs,), device=dev)
    ar_s = torch.arange(NS_R, device=dev)[None, :].expand(bs, NS_R)
    ar_s = torch.where(flip[:, None] == 1, NS_R - 1 - ar_s, ar_s)
    ar_s = (ar_s - shift[:, None]) % NS_R
    g_idx = ar_s[:, None, :, None].expand(bs, CROP, NS_R, N_R2D)
    r2 = torch.gather(r2, 2, g_idx).permute(0, 3, 1, 2).contiguous()

    binw = gd["binw"]
    zc = (gd["Z"][idx] - gd["z0"][idx, None]) / binw
    jz = (zc - s0[:, None]) * f[:, None]
    yb = torch.exp(-0.5 * ((ar.unsqueeze(-1) - jz[:, None, :]) * binw / sigma) ** 2).amax(dim=2) * valid.float()

    x1 = x1 * (1.0 + 0.05 * torch.randn(bs, gd["C1"], 1, device=dev))
    return x1, r2, yb, valid.float()


def train_one(trees, ids, mu1, sd1, mu2, sd2, args, dev, seed, crop, dils):
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    gd = prepare_gpu(trees, ids, mu1, sd1, mu2, sd2, args.se_prob, dev, crop=crop)
    net = SENetV2(len(mu1), arch=args.arch, w=args.width, drop=args.dropout, dils=dils).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)
    total_steps = args.epochs * args.steps
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps)
    ema = [q.detach().clone() for q in net.parameters()] if args.ema > 0 else None
    step = 0
    use_amp = dev.type == "cuda"
    fi_st = tuple(float(x) for x in args.fi_stretch.split(","))
    se_st = tuple(float(x) for x in args.se_stretch.split(","))

    for _ in range(args.epochs):
        net.train()
        for _ in range(args.steps):
            x1, r2, yb, valid = sample_batch(gd, dev, args.bs, args.sigma, fi_st, se_st)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logit = net(x1, r2)
            w = (1.0 + 4.0 * (yb > 0.3).float()) * valid
            loss = (F.binary_cross_entropy_with_logits(logit.float(), yb, reduction="none") * w).sum() / w.sum().clamp_min(1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()
            step += 1
            if ema is not None:
                dec = min(args.ema, (1 + step) / (10 + step))
                with torch.no_grad():
                    for e_, q in zip(ema, net.parameters()):
                        e_.mul_(dec).add_(q.detach(), alpha=1.0 - dec)
    if ema is not None:
        with torch.no_grad():
            for e_, q in zip(ema, net.parameters()):
                q.copy_(e_)
    return net


@torch.no_grad()
def predict_tree(net, t, mu1, sd1, mu2, sd2, dev, tta=(0.96, 1.0, 1.04)):
    net.eval()
    X1 = (t["X1d"] - mu1) / sd1
    R2 = (t["R2d"] - mu2) / sd2
    n = len(t["zb"])
    factors = tta if tta else (1.0,)
    out = np.zeros(n, np.float64)
    for f in factors:
        if abs(f - 1.0) < 1e-6:
            X1s, R2s, m = X1, R2, n
        else:
            m = int(round((n - 1) * f)) + 1
            u = np.arange(m) / f
            i0 = np.minimum(u.astype(int), n - 2)
            w_ = u - i0
            X1s = X1[i0] * (1.0 - w_[:, None]) + X1[i0 + 1] * w_[:, None]
            R2s = R2[i0] * (1.0 - w_[:, None, None]) + R2[i0 + 1] * w_[:, None, None]
        xt = torch.from_numpy(np.ascontiguousarray(X1s.T[None]).astype(np.float32)).to(dev)
        rt = torch.from_numpy(np.ascontiguousarray(R2s.transpose(2, 0, 1)[None]).astype(np.float32)).to(dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            p0 = torch.sigmoid(net(xt, rt).float()).cpu().numpy()[0]
            p1 = torch.sigmoid(net(xt, torch.flip(rt, dims=[3])).float()).cpu().numpy()[0]
        ps = 0.5 * (p0 + p1)
        if m != n:
            ps = np.interp(np.arange(n) * f, np.arange(m), ps)
        out += ps / len(factors)
    if len(t["zb_orig"]) != n:
        out = np.interp(t["zb_orig"], t["zb"], out)
    return out.astype(np.float32)


def eval_tls(oof, labels_path):
    refs, g2, fold, _, top = V.setup(labels_path, "v5")
    sets = list(itertools.product(V.THR, V.DIST, Fv2.EXT))

    # FI 5-fold Skill
    fi_ks = sorted(k for k in oof if src_of(k) == "FI" and k in refs)
    fk_fi = np.array([fold[k] for k in fi_ks])
    _, ct_fi = V.comb_table(fi_ks, refs, top)
    cb_fi, _ = V.nested_pick(ct_fi, fk_fi)
    tab_fi = np.array([[S.tree_prf(Fv2.predict(oof[k], g2[k]["zb"], top[k], *g), refs[k])[2] for k in fi_ks] for g in sets])
    n5_fi, _ = V.nested_pick(tab_fi, fk_fi)
    print(f"  FI solo                    | Sk_5f {S.skill(n5_fi.mean(), cb_fi.mean()):+.4f} (F1 {n5_fi.mean():.4f})", flush=True)

    # SE detailed (5-fold + LOSO + AP/AUC + Short + Edge)
    se_ks = sorted(k for k in oof if src_of(k) == "SE" and k in refs)
    fk_se = np.array([fold[k] for k in se_ks])
    sites = sorted(set(k.split("_")[0] for k in se_ks))
    sid_se = np.array([sites.index(k.split("_")[0]) for k in se_ks])
    short_m = np.array([g2[k]["H"] < 13.0 for k in se_ks])
    edge_m = np.array([k.startswith("edge_") for k in se_ks])

    _, ct_se = V.comb_table(se_ks, refs, top)
    comb_5f, _ = V.nested_pick(ct_se, fk_se)
    comb_lo, _ = V.nested_pick(ct_se, sid_se)

    ys_se = np.concatenate([(np.min(np.abs(g2[k]["zb"][:, None] - refs[k][None, :]), axis=1) <= 0.05).astype(int) for k in se_ks])
    v5 = dict(np.load(ROOT / "preds/oof_v5.npz"))

    def score_h(h, name):
        ps_se = np.concatenate([h[k] for k in se_ks])
        ap = average_precision_score(ys_se, ps_se)
        auc = roc_auc_score(ys_se, ps_se)
        tab = np.array([[S.tree_prf(Fv2.predict(h[k], g2[k]["zb"], top[k], *g), refs[k])[2] for k in se_ks] for g in sets])
        n5, pk5 = V.nested_pick(tab, fk_se)
        nlo, _ = V.nested_pick(tab, sid_se)
        sk5 = S.skill(n5.mean(), comb_5f.mean())
        sklo = S.skill(nlo.mean(), comb_lo.mean())
        print(f"  {name:26s} | Sk_5f {sk5:+.4f} ({n5.mean():.4f}) | LOSO {sklo:+.4f} ({nlo.mean():.4f}) | "
              f"AP {ap:.4f} AUC {auc:.4f} | Sh {n5[short_m].mean():.4f} Ed {n5[edge_m].mean():.4f} | {[sets[i] for i in pk5]}", flush=True)
        return sk5, sklo

    score_h(oof, "SE NEW solo")
    score_h(v5, "SE v5 baseline")
    for w in (0.20, 0.35, 0.50):
        bl = {k: w * oof[k] + (1.0 - w) * v5[k] for k in se_ks}
        score_h(bl, f"SE {w:.2f}*NEW + {1-w:.2f}*v5")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cv", "fit", "both"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--arch", default="unet", choices=["unet", "convnext_unet", "unet_gru"])
    ap.add_argument("--downsample", type=int, default=1, choices=[1, 2])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=75)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--sigma", type=float, default=0.030)
    ap.add_argument("--se-prob", type=float, default=0.25)
    ap.add_argument("--fi-stretch", default="0.82,1.12")
    ap.add_argument("--se-stretch", default="0.88,1.12")
    ap.add_argument("--dropout", type=float, default=0.12)
    ap.add_argument("--wd", type=float, default=3e-4)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--tta", default="0.96,1.0,1.04")
    args = ap.parse_args()

    tta = tuple(float(x) for x in args.tta.split(",")) if args.tta else ()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    crop = 512 if args.downsample == 2 else 1024
    dils = (1, 2, 4, 8, 16, 1, 2, 4) if args.downsample == 2 else (1, 2, 4, 8, 16, 32, 1, 2, 4, 8)

    labels_path = str(W.DATA / "train/branch_references.csv")
    b = pd.read_csv(labels_path)
    b["TreeID"] = b.TreeID.astype(str)
    refs = {k: g.Z.values for k, g in b.groupby("TreeID")}
    src = dict(zip(b.TreeID, b.source))
    all_ids = sorted(f.stem for f in (ROOT / "cache2/train").glob("*.npz"))
    fold = W.folds_for(all_ids, src)

    t0 = time.time()
    trees = load_tls("train", downsample=args.downsample)
    for tid, t in trees.items():
        t["Z"] = np.sort(refs.get(tid, np.zeros(0)))
    ids = sorted(trees)
    print(f"Loaded {len(ids)} TLS trees (ds={args.downsample}, arch={args.arch}, crop={crop}), "
          f"C1d={trees[ids[0]]['X1d'].shape[1]}, R2d={trees[ids[0]]['R2d'].shape[2]} in {time.time()-t0:.1f}s on {dev}", flush=True)

    (ROOT / "preds").mkdir(exist_ok=True)
    if args.mode in ("cv", "both"):
        oof = {}
        t_cv = time.time()
        for k in range(5):
            tr = [i for i in ids if fold[i] != k]
            te = [i for i in ids if fold[i] == k]
            mu1, sd1, mu2, sd2 = fit_norm(trees, tr)
            ps = {i: np.zeros(len(trees[i]["zb_orig"]), np.float32) for i in te}
            for s in range(args.seed0, args.seed0 + args.seeds):
                net = train_one(trees, tr, mu1, sd1, mu2, sd2, args, dev, seed=s * 100 + k, crop=crop, dils=dils)
                for i in te:
                    ps[i] += predict_tree(net, trees[i], mu1, sd1, mu2, sd2, dev, tta) / args.seeds
            oof.update(ps)
            print(f"  fold {k} done ({time.time()-t_cv:.0f}s)", flush=True)
        np.savez_compressed(ROOT / "preds" / f"oof_{args.tag}.npz", **oof)
        print(f"\n=== TLS Evaluation for {args.tag} ===", flush=True)
        eval_tls(oof, labels_path)

    if args.mode in ("fit", "both"):
        test = load_tls("test", downsample=args.downsample)
        mu1, sd1, mu2, sd2 = fit_norm(trees, ids)
        ps = {i: np.zeros(len(test[i]["zb_orig"]), np.float32) for i in test}
        t_fit = time.time()
        for s in range(args.seed0, args.seed0 + args.seeds):
            net = train_one(trees, ids, mu1, sd1, mu2, sd2, args, dev, seed=1000 + s, crop=crop, dils=dils)
            for i in test:
                ps[i] += predict_tree(net, test[i], mu1, sd1, mu2, sd2, dev, tta) / args.seeds
            print(f"  fit seed {s} done ({time.time()-t_fit:.0f}s)", flush=True)
        np.savez_compressed(ROOT / "preds" / f"test_heat_{args.tag}.npz", **ps)
        print(f"Saved test_heat_{args.tag}.npz ({len(ps)} TLS test trees)", flush=True)


if __name__ == "__main__":
    main()
