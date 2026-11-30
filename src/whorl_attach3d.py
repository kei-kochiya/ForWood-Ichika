"""Phase 2 (v17): WoodSet3D-Attach 3D Branch-Ray Attachment Network (`attach3d_tm`).

100% geometric (0% intensity), 100% pure FOR-wood weights.
Reads `cache_attach3d/{split}/{tid}.npz` (`cyl` shape `(10, L, R=8, A=24)`) with:
  - Circular-azimuth 3D residual blocks over `(Z, R, A)` (`R: 8 -> 4 -> 2`)
  - WoodSet3D-style Azimuth Set-Pooling: learned softmax attention-weighted sum + mean + max + std
  - 1D Multi-Scale Dilated ResUNet + 2-layer BiGRU with upper-capped `pos1d_capped`
  - Dual output heads: whorl peak `logit` + sub-cm `dz_hat` (`[-0.06, +0.06] m`)
  - Top-masked BCE + 0.15 Masked Soft-Dice + 0.20 SmoothL1(`dz`) within +-6 cm of GT
  - FI-focused sampling (`se_weight=0.28`), zero Z-scale blur on FI (`f=1.0`), sharper targets (`sigma_fi=0.022`)

Usage:
  python src/whorl_attach3d.py cv --split 5f --save-test --tag attach3d_tm --epochs 50 --seeds 3 --se-weight 0.28 --sigma-fi 0.022 --sigma-se 0.020
  python src/whorl_attach3d.py cv --split grp --tag attach3d_tm --epochs 50 --seeds 3 --se-weight 0.28 --sigma-fi 0.022 --sigma-se 0.020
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
import whorl_cyl3d as C3D

CROP = 1024


def pos1d_capped(zb, H):
    Hm = max(float(H), 1.0)
    return np.stack(
        [
            np.minimum(zb / Hm, 0.68),
            np.clip((Hm - zb) / 10.0, 0.35, 4.0),
            np.full_like(zb, min(Hm / 25.0, 1.5)),
        ],
        axis=0,
    ).astype(np.float32)


def _circ_pad(x, pad_a: int):
    return torch.cat([x[..., -pad_a:], x, x[..., :pad_a]], dim=-1)


class Res3DCirc(nn.Module):
    def __init__(self, ch: int, gn_groups: int = 4):
        super().__init__()
        self.c1 = nn.Conv3d(ch, ch, kernel_size=(3, 3, 3), padding=(1, 1, 0))
        self.g1 = nn.GroupNorm(gn_groups, ch)
        self.c2 = nn.Conv3d(ch, ch, kernel_size=(3, 3, 3), padding=(1, 1, 0))
        self.g2 = nn.GroupNorm(gn_groups, ch)

    def forward(self, x):
        h = F.gelu(self.g1(self.c1(_circ_pad(x, 1))))
        h = self.g2(self.c2(_circ_pad(h, 1)))
        return F.gelu(x + h)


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


class Cyl3DAttachNet(nn.Module):
    """Circular-azimuth 3D structure + ray-attachment encoder with Set-Pooling & dual prob/dz heads."""

    def __init__(self, in_ch: int = 10, width: int = 96, pos_ch: int = 3):
        super().__init__()
        self.s1 = nn.Conv3d(in_ch, 24, kernel_size=(5, 3, 5), padding=(2, 1, 0))
        self.g1 = nn.GroupNorm(4, 24)
        self.r1 = Res3DCirc(24, gn_groups=4)

        self.s2 = nn.Conv3d(24, 32, kernel_size=(3, 3, 3), stride=(1, 2, 1), padding=(1, 1, 0))
        self.g2 = nn.GroupNorm(4, 32)
        self.r2 = Res3DCirc(32, gn_groups=4)

        self.s3 = nn.Conv3d(32, 48, kernel_size=(5, 3, 3), stride=(1, 2, 1), padding=(2, 1, 0))
        self.g3 = nn.GroupNorm(8, 48)
        self.r3 = Res3DCirc(48, gn_groups=8)

        # Learned azimuth attention gate for WoodSet3D set-pooling
        self.az_gate = nn.Sequential(
            nn.Conv3d(48, 16, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(16, 1, kernel_size=1),
        )

        # (att + mean + max + std) * 48 ch * R2=2 + pos_ch = 384 + 3 = 387
        self.fuse = nn.Sequential(
            nn.Conv1d(48 * 4 * 2 + pos_ch, width, 1),
            nn.GroupNorm(8, width),
            nn.GELU(),
        )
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

    def forward(self, cyl_seq, pos):
        # cyl_seq: (B, L, C, R, A) -> (B, C, L, R, A)
        x = cyl_seq.permute(0, 2, 1, 3, 4)
        x = self.r1(F.gelu(self.g1(self.s1(_circ_pad(x, 2)))))
        x = self.r2(F.gelu(self.g2(self.s2(_circ_pad(x, 1)))))
        x = self.r3(F.gelu(self.g3(self.s3(_circ_pad(x, 1)))))  # (B, 48, L, 2, 24)

        att_w = torch.softmax(self.az_gate(x).float(), dim=-1).to(x.dtype)
        x_att = (x * att_w).sum(dim=-1)
        x_mean = x.mean(dim=-1)
        x_max = x.amax(dim=-1)
        x_std = x.float().std(dim=-1, unbiased=False).to(x.dtype)

        B, C, L, R2, _ = x.shape
        agg = torch.cat(
            [
                x_att.permute(0, 1, 3, 2).reshape(B, C * R2, L),
                x_mean.permute(0, 1, 3, 2).reshape(B, C * R2, L),
                x_max.permute(0, 1, 3, 2).reshape(B, C * R2, L),
                x_std.permute(0, 1, 3, 2).reshape(B, C * R2, L),
                pos,
            ],
            dim=1,
        )
        h = self.blocks(self.fuse(agg))
        s1 = self.b1(F.gelu(self.d1(h)))
        s2 = self.b2(F.gelu(self.d2(s1)))

        u2 = self.u2(s2)
        if u2.shape[-1] != s1.shape[-1]:
            u2 = F.interpolate(u2, size=s1.shape[-1], mode="linear", align_corners=False)
        u2 = self.b2u(F.gelu(self.m2(torch.cat([u2, s1], dim=1))))

        u1 = self.u1(u2)
        if u1.shape[-1] != h.shape[-1]:
            u1 = F.interpolate(u1, size=h.shape[-1], mode="linear", align_corners=False)
        h = h + self.b1u(F.gelu(self.m1(torch.cat([u1, h], dim=1))))

        g, _ = self.gru(h.transpose(1, 2))
        h = F.gelu(h + self.gn(g.transpose(1, 2)))
        logit = self.out_p(h).squeeze(1)
        dz_hat = 0.06 * torch.tanh(self.out_dz(h).squeeze(1).float())
        return logit, dz_hat


def load_attach_trees(split: str, refs=None):
    trees = {}
    for f in sorted((ROOT / "cache_attach3d" / split).glob("*.npz")):
        tid = f.stem
        if SD.source_of(tid) not in ("FI", "SE"):
            continue
        d = np.load(f)
        Z = np.sort(refs.get(tid, np.zeros(0))) if refs is not None else np.zeros(0)
        trees[tid] = dict(cyl=d["cyl"], zb=d["zb"].astype(np.float32), H=float(d["H"]), Z=Z.astype(np.float32))
    return trees


def prepare_gpu_attach(trees, ids, mu, sd, sigma_fi, sigma_se, dev):
    N = len(ids)
    C, _, R, A = trees[ids[0]]["cyl"].shape
    lens_np = np.array([len(trees[i]["zb"]) for i in ids], dtype=np.int64)
    Lmax = max(int(lens_np.max()), CROP)
    X_pad = np.zeros((N, Lmax, C, R, A), dtype=np.float16)
    P_pad = np.zeros((N, Lmax, 3), dtype=np.float32)
    z0_np = np.zeros(N, dtype=np.float32)
    zmax_gt_np = np.zeros(N, dtype=np.float32)
    max_gt_idx_np = np.zeros(N, dtype=np.float32)
    sig_np = np.zeros(N, dtype=np.float32)
    is_se_np = np.zeros(N, dtype=np.bool_)
    max_z = max((len(trees[i]["Z"]) for i in ids), default=1)
    max_z = max(max_z, 1)
    Z_pad = np.full((N, max_z), 1e6, dtype=np.float32)
    binw = float(trees[ids[0]]["zb"][1] - trees[ids[0]]["zb"][0])
    mu_r = mu[:, None, None, None]
    sd_r = sd[:, None, None, None]

    for k, tid in enumerate(ids):
        t = trees[tid]
        n = len(t["zb"])
        normed = ((t["cyl"].astype(np.float32) - mu_r) / sd_r).astype(np.float16)
        X_pad[k, :n] = np.transpose(normed, (1, 0, 2, 3))
        P_pad[k, :n] = pos1d_capped(t["zb"], t["H"]).T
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
        X=torch.from_numpy(X_pad).to(dev),
        P=torch.from_numpy(P_pad).to(dev),
        lens=torch.from_numpy(lens_np).to(dev),
        Z=torch.from_numpy(Z_pad).to(dev),
        z0=torch.from_numpy(z0_np).to(dev),
        z_max_gt=torch.from_numpy(zmax_gt_np).to(dev),
        max_gt_idx=torch.from_numpy(max_gt_idx_np).to(dev),
        sig=torch.from_numpy(sig_np).to(dev),
        is_se=is_se_np,
        is_se_dev=torch.from_numpy(is_se_np).to(dev),
        binw=binw,
        Lmax=Lmax,
        N=N,
        C=C,
    )


@torch.no_grad()
def batches_gpu_attach(gdata, sample_probs, bs, upper_prob, dev):
    N, Lmax = gdata["N"], gdata["Lmax"]
    lens = gdata["lens"]
    idx = torch.multinomial(sample_probs, bs, replacement=True)
    is_se_b = gdata["is_se_dev"][idx]

    # Zero Z-scale blur on FI (f=1.0 exact 1cm grid); mild 0.78..1.18x on SE
    u_sc = torch.rand(bs, device=dev)
    f = torch.where(is_se_b, 0.78 + 0.40 * u_sc, torch.ones_like(u_sc))

    lens_f = lens[idx].float()
    max_lbl = torch.minimum(lens_f - 1.0, gdata["max_gt_idx"][idx] + 20.0)
    span = CROP / f
    max_s = torch.clamp(max_lbl - span, min=0.0)

    lo_up = torch.minimum(0.45 * gdata["max_gt_idx"][idx], max_s)
    r_pos = torch.rand(bs, device=dev)
    use_up = torch.rand(bs, device=dev) < upper_prob
    s0 = torch.where(use_up, lo_up + r_pos * (max_s - lo_up), r_pos * max_s)

    ar = torch.arange(CROP, device=dev, dtype=torch.float32)[None, :]
    u = s0[:, None] + ar / f[:, None]
    zb = gdata["z0"][idx][:, None] + u * gdata["binw"]
    valid = ((u <= (lens_f[:, None] - 1.0)) & (zb <= (gdata["z_max_gt"][idx][:, None] + 0.08))).float()

    u_c = torch.clamp(u, min=0.0, max=float(Lmax - 1))
    i0 = torch.minimum(u_c.long(), torch.clamp(lens[idx][:, None] - 2, min=0))
    i1 = torch.clamp(i0 + 1, max=Lmax - 1)
    w_ = u_c - i0.float()

    X_t = gdata["X"]
    b_idx = idx[:, None]
    x0 = X_t[b_idx, i0].bfloat16()
    x1 = X_t[b_idx, i1].bfloat16()
    w_bf = w_.bfloat16()[:, :, None, None, None]
    xb = x0 * (1.0 - w_bf) + x1 * w_bf

    A = xb.shape[-1]
    for bi in range(bs):
        sh = int(torch.randint(0, A, (1,), device=dev).item())
        if sh:
            xb[bi] = torch.roll(xb[bi], shifts=sh, dims=-1)
        if torch.rand(1, device=dev).item() < 0.5:
            xb[bi] = torch.flip(xb[bi], dims=(-1,))

    if torch.rand(1, device=dev).item() < 0.8:
        xb = xb + (0.04 * torch.randn_like(xb))

    P_t = gdata["P"]
    p0 = P_t[b_idx, i0]
    p1 = P_t[b_idx, i1]
    pb = (p0 * (1.0 - w_[:, :, None]) + p1 * w_[:, :, None]).transpose(1, 2).clone()
    pb[:, 0, :] = torch.clamp(pb[:, 0, :], 0.0, 0.68)
    pb[:, 1, :] = torch.clamp(pb[:, 1, :] * f[:, None], 0.35, 4.0)
    pb[:, 2, :] = torch.clamp(pb[:, 2, :] * f[:, None], 0.10, 1.5)

    Z_sub = gdata["Z"][idx]
    diff_z = Z_sub[:, None, :] - zb[:, :, None]
    abs_diff = torch.abs(diff_z)
    min_abs, min_idx = abs_diff.min(dim=-1)
    dz_gt = torch.gather(diff_z, 2, min_idx.unsqueeze(-1)).squeeze(-1) * f[:, None]
    dz_mask = (valid > 0.5) & (min_abs <= 0.06)

    dist = abs_diff * f[:, None, None] / gdata["sig"][idx][:, None, None]
    y_tgt = torch.exp(-0.5 * (dist ** 2)).amax(dim=-1) * valid
    return xb, pb, y_tgt, valid, dz_gt, dz_mask


def train_attach3d(tr_ids, gdata, epochs, dev, seed, steps_per_epoch, bs, se_weight, upper_prob=0.25):
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_se = int(gdata["is_se"].sum())
    n_fi = int((~gdata["is_se"]).sum())
    w_se = se_weight / max(n_se, 1)
    w_fi = (1.0 - se_weight) / max(n_fi, 1)
    probs = torch.tensor([w_se if s else w_fi for s in gdata["is_se"]], dtype=torch.float32, device=dev)

    net = Cyl3DAttachNet(in_ch=gdata["C"], width=96).to(dev)
    ema = Cyl3DAttachNet(in_ch=gdata["C"], width=96).to(dev)
    ema.load_state_dict(net.state_dict())
    ema.requires_grad_(False)

    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=2e-4)
    total_steps = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=5e-5)

    for _ in range(epochs):
        net.train()
        for _ in range(steps_per_epoch):
            xb, pb, yb, vb, dz_gt, dz_mask = batches_gpu_attach(gdata, probs, bs, upper_prob=upper_prob, dev=dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, dz_hat = net(xb, pb)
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
def predict_attach3d(net, tree, mu, sd, dev):
    net.eval()
    raw = tree["cyl"].astype(np.float32)
    normed = (raw - mu[:, None, None, None]) / sd[:, None, None, None]
    x_seq = torch.from_numpy(np.transpose(normed, (1, 0, 2, 3))).to(dev)
    p_seq = torch.from_numpy(pos1d_capped(tree["zb"], tree["H"])).unsqueeze(0).to(dev)
    L = x_seq.shape[0]
    acc_p = np.zeros(L, dtype=np.float64)
    acc_dz = np.zeros(L, dtype=np.float64)
    n_tta = 0

    for sf in (0.96, 1.0, 1.04):
        Ls = max(16, int(round(L * sf)))
        if Ls == L:
            xs = x_seq.unsqueeze(0)
            ps = p_seq
        else:
            C, R, A = x_seq.shape[1], x_seq.shape[2], x_seq.shape[3]
            xf = x_seq.permute(1, 2, 3, 0).reshape(1, C * R * A, L)
            xs = F.interpolate(xf, size=Ls, mode="linear", align_corners=False).reshape(1, C, R, A, Ls).permute(0, 4, 1, 2, 3)
            ps = F.interpolate(p_seq, size=Ls, mode="linear", align_corners=False).clone()
            ps[:, 1, :] = torch.clamp(ps[:, 1, :] * sf, 0.35, 4.0)
            ps[:, 2, :] = torch.clamp(ps[:, 2, :] * sf, 0.10, 1.5)

        pad = (4 - Ls % 4) % 4
        x_in = F.pad(xs, (0, 0, 0, 0, 0, 0, 0, pad)) if pad else xs
        p_in = F.pad(ps, (0, pad)) if pad else ps

        for flip_a in (False, True):
            xi = torch.flip(x_in, dims=(-1,)) if flip_a else x_in
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, dz = net(xi.bfloat16(), p_in)
                pr = torch.sigmoid(lg)[:, :Ls]
                dz_m = dz[:, :Ls] / sf
            if Ls != L:
                pr = F.interpolate(pr.unsqueeze(1), size=L, mode="linear", align_corners=False).squeeze(1)
                dz_m = F.interpolate(dz_m.unsqueeze(1), size=L, mode="linear", align_corners=False).squeeze(1)
            acc_p += pr[0].float().cpu().numpy()
            acc_dz += dz_m[0].float().cpu().numpy()
            n_tta += 1

    return (acc_p / n_tta).astype(np.float32), (acc_dz / n_tta).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cv"])
    ap.add_argument("--split", choices=["5f", "grp"], default="5f")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--se-weight", type=float, default=0.28)
    ap.add_argument("--sigma-fi", type=float, default=0.022)
    ap.add_argument("--sigma-se", type=float, default=0.020)
    ap.add_argument("--upper-prob", type=float, default=0.25)
    ap.add_argument("--save-test", action="store_true")
    ap.add_argument("--tag", default="attach3d_tm")
    a = ap.parse_args()

    b = pd.read_csv(DATA / "train" / "branch_references.csv")
    b["TreeID"] = b["TreeID"].astype(str)
    refs = {k: g["Z"].values for k, g in b.groupby("TreeID")}

    trees = load_attach_trees("train", refs)
    ids = sorted(trees)
    mu, sd = C3D.compute_norm_stats(trees, ids)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (ROOT / "preds").mkdir(exist_ok=True)
    t0 = time.time()

    if a.split == "5f":
        fold = E.grids()["fold"]
        folds_map = {f: [i for i in ids if fold[i] == f] for f in range(5)}
    else:
        folds_map = C3D.paired_grp_splits(ids)

    test_trees = load_attach_trees("test") if a.save_test else None
    te_ids_all = sorted(test_trees) if test_trees is not None else []
    ps_te = {i: np.zeros(len(test_trees[i]["zb"]), dtype=np.float64) for i in te_ids_all} if test_trees is not None else None
    dz_te = {i: np.zeros(len(test_trees[i]["zb"]), dtype=np.float64) for i in te_ids_all} if test_trees is not None else None
    n_te_models = len(folds_map) * a.seeds

    oof = {}
    oof_dz = {}
    for f_k, te_ids in sorted(folds_map.items()):
        te_set = set(te_ids)
        tr_ids = [i for i in ids if i not in te_set]
        gdata = prepare_gpu_attach(trees, tr_ids, mu, sd, a.sigma_fi, a.sigma_se, dev)
        ps = {i: np.zeros(len(trees[i]["zb"]), dtype=np.float32) for i in te_ids}
        dzs = {i: np.zeros(len(trees[i]["zb"]), dtype=np.float32) for i in te_ids}
        for s in range(a.seed0, a.seed0 + a.seeds):
            net = train_attach3d(
                tr_ids, gdata, a.epochs, dev, seed=s + 100 * f_k,
                steps_per_epoch=a.steps, bs=a.bs, se_weight=a.se_weight,
                upper_prob=a.upper_prob,
            )
            for i in te_ids:
                p_i, d_i = predict_attach3d(net, trees[i], mu, sd, dev)
                ps[i] += p_i / a.seeds
                dzs[i] += d_i / a.seeds
            if ps_te is not None:
                for i in te_ids_all:
                    p_t, d_t = predict_attach3d(net, test_trees[i], mu, sd, dev)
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
    _eval_mae_and_dz(oof, oof_dz, trees, refs)

    if ps_te is not None:
        te_p = ROOT / "preds" / f"test_heat_{a.tag}.npz"
        te_dz = ROOT / "preds" / f"test_dz_{a.tag}.npz"
        np.savez_compressed(te_p, **{k: v.astype(np.float32) for k, v in ps_te.items()})
        np.savez_compressed(te_dz, **{k: v.astype(np.float32) for k, v in dz_te.items()})
        print(f"Saved 5-fold bagged {te_p} & {te_dz} ({len(ps_te)} trees) in {time.time()-t0:.1f}s", flush=True)


def _eval_mae_and_dz(oof, oof_dz, trees, refs):
    import score_v2 as S
    import whorl_cnn as W
    from scipy.optimize import linear_sum_assignment
    for src in ("FI", "SE"):
        ks = sorted(k for k in oof if SD.source_of(k) == src and k in refs)
        best = (-1.0, 0.0, 0.25, 6)
        for thr in (0.20, 0.25, 0.30, 0.35, 0.40):
            for dist in (6, 8, 10):
                f1s, dzs_raw, dzs_ref = [], [], []
                for k in ks:
                    zb = trees[k]["zb"]
                    pz = W.peaks(oof[k], zb, thr, dist)
                    f1s.append(S.tree_prf(pz, refs[k])[2])
                    gt = np.sort(refs[k])
                    if len(pz) and len(gt):
                        D = np.abs(pz[:, None] - gt[None, :])
                        r_i, c_i = linear_sum_assignment(np.where(D <= 0.10 + 1e-9, D, 1e3))
                        dz_map = np.interp(pz, zb, oof_dz[k])
                        for ri, ci in zip(r_i, c_i):
                            if D[ri, ci] <= 0.10 + 1e-9:
                                dzs_raw.append(abs(float(pz[ri] - gt[ci])))
                                zr = float(pz[ri]) + float(np.clip(dz_map[ri], -0.025, 0.025))
                                dzs_ref.append(abs(zr - float(gt[ci])))
                mf1 = float(np.mean(f1s))
                mae_raw = float(np.mean(dzs_raw)) if dzs_raw else 0.0
                mae_ref = float(np.mean(dzs_ref)) if dzs_ref else 0.0
                if mf1 > best[0]:
                    best = (mf1, mae_raw, mae_ref, thr, dist, len(dzs_raw))
        print(f"  [{src}] F1={best[0]:.4f} (thr={best[3]} d={best[4]}) | match<=10cm(n={best[5]}): MAE raw={best[1]*1000:.2f}mm -> +dz={best[2]*1000:.2f}mm", flush=True)


if __name__ == "__main__":
    main()
