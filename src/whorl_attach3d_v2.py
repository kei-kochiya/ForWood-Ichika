"""Phase 3A (v18): Upgraded Cyl3DWoodSetNet (`attach3d_geo`).

100% geometric (0% intensity), 100% pure FOR-wood weights.
Reads geodesic-pruned `cache_cyl_v18/{split}/{tid}.npz` (`cyl` (11, L, 8, 24))
AND `preds/geo_prof_v18_{split}.npz` (`G` (L, 24)):
  - Circular-azimuth 3D residual blocks over (Z, R, A)
  - Circular Azimuth Multi-Head Self-Attention across all 24 azimuth tokens at each Z
  - 180-deg opposing star (`x_opp`) & 120-deg 3-way conifer whorl star (`x_tri`) products
  - Learned Azimuth Attention Set-Pooling + mean + max + std -> 576 ch
  - Dual-scale skip fusion with 24-col `geo_prof_v18` (32 ch) + `pos1d_capped` (3 ch)
  - Width=112 Multi-Scale Dilated ResUNet + 2-layer BiGRU + dual prob / sub-cm `dz` heads

Usage:
  e:\\coda\\.venv\\Scripts\\python.exe src/whorl_attach3d_v2.py cv --split 5f --save-test --tag attach3d_geo_fi --epochs 50 --seeds 3 --se-weight 0.25 --sigma-fi 0.022 --sigma-se 0.020 --upper-prob 0.25
  e:\\coda\\.venv\\Scripts\\python.exe src/whorl_attach3d_v2.py cv --split grp --tag attach3d_geo_fi --epochs 50 --seeds 3 --se-weight 0.25 --sigma-fi 0.022 --sigma-se 0.020 --upper-prob 0.25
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


class Cyl3DWoodSetNet(nn.Module):
    """3D circular-azimuth ResNet + Azimuth MHA + 180/120 star pooling + geo_prof fusion."""

    def __init__(self, in_ch: int = 11, g_ch: int = 24, width: int = 112, pos_ch: int = 3):
        super().__init__()
        self.s1 = nn.Conv3d(in_ch, 24, kernel_size=(5, 3, 5), padding=(2, 1, 0))
        self.g1 = nn.GroupNorm(4, 24)
        self.r1 = WA.Res3DCirc(24, gn_groups=4)

        self.s2 = nn.Conv3d(24, 32, kernel_size=(3, 3, 3), stride=(1, 2, 1), padding=(1, 1, 0))
        self.g2 = nn.GroupNorm(4, 32)
        self.r2 = WA.Res3DCirc(32, gn_groups=4)

        self.s3 = nn.Conv3d(32, 48, kernel_size=(5, 3, 3), stride=(1, 2, 1), padding=(2, 1, 0))
        self.g3 = nn.GroupNorm(8, 48)
        self.r3 = WA.Res3DCirc(48, gn_groups=8)

        # Azimuth Multi-Head Self-Attention across 24 azimuth sectors at each Z
        self.az_ln1 = nn.LayerNorm(48)
        self.az_mha = nn.MultiheadAttention(48, num_heads=4, dropout=0.05, batch_first=True)
        self.az_ln2 = nn.LayerNorm(48)

        self.az_gate = nn.Sequential(
            nn.Conv3d(48, 16, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(16, 1, kernel_size=1),
        )
        self.g_enc = nn.Sequential(
            nn.Conv1d(g_ch, 32, 3, padding=1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
        )

        # (att + mean + max + std + opp + tri) * 48 * R2(2) = 576 + g(32) + pos(3) = 611
        self.fuse = nn.Sequential(
            nn.Conv1d(48 * 6 * 2 + 32 + pos_ch, width, 1),
            nn.GroupNorm(8, width),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            WA.Res1D(width, 5, 1),
            WA.Res1D(width, 5, 2),
            WA.Res1D(width, 5, 4),
            WA.Res1D(width, 5, 8),
        )
        self.d1 = nn.Conv1d(width, width, 5, stride=2, padding=2)
        self.b1 = nn.Sequential(WA.Res1D(width, 5, 1), WA.Res1D(width, 5, 2))
        self.d2 = nn.Conv1d(width, width, 5, stride=2, padding=2)
        self.b2 = nn.Sequential(WA.Res1D(width, 5, 1), WA.Res1D(width, 5, 2))

        self.u2 = nn.ConvTranspose1d(width, width, 4, stride=2, padding=1)
        self.m2 = nn.Conv1d(2 * width, width, 3, padding=1)
        self.b2u = WA.Res1D(width, 5, 1)
        self.u1 = nn.ConvTranspose1d(width, width, 4, stride=2, padding=1)
        self.m1 = nn.Conv1d(2 * width, width, 3, padding=1)
        self.b1u = WA.Res1D(width, 5, 1)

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

    def forward(self, cyl_seq, g_prof, pos):
        # cyl_seq: (B, L, C, R=8, A=24), g_prof: (B, L, 24), pos: (B, 3, L)
        x = cyl_seq.permute(0, 2, 1, 3, 4)
        x = self.r1(F.gelu(self.g1(self.s1(WA._circ_pad(x, 2)))))
        x = self.r2(F.gelu(self.g2(self.s2(WA._circ_pad(x, 1)))))
        x = self.r3(F.gelu(self.g3(self.s3(WA._circ_pad(x, 1)))))  # (B, 48, L, 2, 24)

        B, C, L, R2, A = x.shape
        # Global 360-deg Azimuth Self-Attention modulated residually onto x
        xz = x.mean(dim=3).permute(0, 2, 3, 1).reshape(B * L, A, C)
        xzn = self.az_ln1(xz)
        att_a, _ = self.az_mha(xzn, xzn, xzn, need_weights=False)
        xz = self.az_ln2(xz + att_a)
        x = x + xz.reshape(B, L, A, C).permute(0, 3, 1, 2).unsqueeze(3)

        att_w = torch.softmax(self.az_gate(x).float(), dim=-1).to(x.dtype)
        x_att = (x * att_w).sum(dim=-1)
        x_mean = x.mean(dim=-1)
        x_max = x.amax(dim=-1)
        x_std = x.float().std(dim=-1, unbiased=False).to(x.dtype)

        # 180-deg opposing symmetry & 120-deg 3-way conifer whorl star products
        x_opp = (x * torch.roll(x, A // 2, dims=-1)).amax(dim=-1)
        x_tri = torch.minimum(
            torch.minimum(x, torch.roll(x, A // 3, dims=-1)),
            torch.roll(x, (2 * A) // 3, dims=-1),
        ).amax(dim=-1)

        g1 = self.g_enc(g_prof.transpose(1, 2).contiguous())
        agg = torch.cat(
            [
                x_att.permute(0, 1, 3, 2).reshape(B, C * R2, L),
                x_mean.permute(0, 1, 3, 2).reshape(B, C * R2, L),
                x_max.permute(0, 1, 3, 2).reshape(B, C * R2, L),
                x_std.permute(0, 1, 3, 2).reshape(B, C * R2, L),
                x_opp.permute(0, 1, 3, 2).reshape(B, C * R2, L),
                x_tri.permute(0, 1, 3, 2).reshape(B, C * R2, L),
                g1,
                pos,
            ],
            dim=1,
        )
        h = self.blocks(self.fuse(agg))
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


def load_geo_cyl_trees(split: str, refs=None):
    gprof = dict(np.load(ROOT / "preds" / f"geo_prof_v18_{split}.npz"))
    trees = {}
    for f in sorted((ROOT / "cache_cyl_v18" / split).glob("*.npz")):
        tid = f.stem
        if SD.source_of(tid) not in ("FI", "SE"):
            continue
        d = np.load(f)
        Z = np.sort(refs.get(tid, np.zeros(0))) if refs is not None else np.zeros(0)
        trees[tid] = dict(
            cyl=d["cyl"],
            G=gprof[f"{tid}_G"].astype(np.float32),
            zb=d["zb"].astype(np.float32),
            H=float(d["H"]),
            Z=Z.astype(np.float32),
        )
    return trees


def compute_norm_stats_v2(trees, ids):
    mu_c, sd_c = C3D.compute_norm_stats(trees, ids)
    cg = trees[ids[0]]["G"].shape[1]
    s1 = np.zeros(cg, dtype=np.float64)
    s2 = np.zeros(cg, dtype=np.float64)
    n = 0
    for tid in ids:
        g = trees[tid]["G"].astype(np.float64)
        s1 += g.sum(axis=0)
        s2 += (g * g).sum(axis=0)
        n += len(g)
    mu_g = (s1 / max(n, 1)).astype(np.float32)
    sd_g = np.sqrt(np.maximum(s2 / max(n, 1) - mu_g * mu_g, 1e-6)).astype(np.float32)
    return mu_c, sd_c, mu_g, sd_g


def prepare_gpu_attach_v2(trees, ids, mu_c, sd_c, mu_g, sd_g, sigma_fi, sigma_se, dev):
    gdata = WA.prepare_gpu_attach(trees, ids, mu_c, sd_c, sigma_fi, sigma_se, dev)
    N, Lmax = gdata["N"], gdata["Lmax"]
    cg = trees[ids[0]]["G"].shape[1]
    G_pad = np.zeros((N, Lmax, cg), dtype=np.float16)
    for k, tid in enumerate(ids):
        n = len(trees[tid]["zb"])
        G_pad[k, :n] = ((trees[tid]["G"] - mu_g[None, :]) / sd_g[None, :]).astype(np.float16)
    gdata["G"] = torch.from_numpy(G_pad).to(dev)
    gdata["Cg"] = cg
    return gdata


@torch.no_grad()
def batches_gpu_attach_v2(gdata, sample_probs, bs, upper_prob, dev):
    N, Lmax = gdata["N"], gdata["Lmax"]
    lens = gdata["lens"]
    idx = torch.multinomial(sample_probs, bs, replacement=True)
    is_se_b = gdata["is_se_dev"][idx]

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
    xb = X_t[b_idx, i0].bfloat16() * (1.0 - w_.bfloat16()[:, :, None, None, None]) + X_t[b_idx, i1].bfloat16() * w_.bfloat16()[:, :, None, None, None]

    A = xb.shape[-1]
    for bi in range(bs):
        sh = int(torch.randint(0, A, (1,), device=dev).item())
        if sh:
            xb[bi] = torch.roll(xb[bi], shifts=sh, dims=-1)
        if torch.rand(1, device=dev).item() < 0.5:
            xb[bi] = torch.flip(xb[bi], dims=(-1,))

    G_t = gdata["G"]
    gb = G_t[b_idx, i0].bfloat16() * (1.0 - w_.bfloat16()[:, :, None]) + G_t[b_idx, i1].bfloat16() * w_.bfloat16()[:, :, None]

    if torch.rand(1, device=dev).item() < 0.8:
        xb = xb + (0.04 * torch.randn_like(xb))
        gb = gb + (0.03 * torch.randn_like(gb))

    P_t = gdata["P"]
    pb = (P_t[b_idx, i0] * (1.0 - w_[:, :, None]) + P_t[b_idx, i1] * w_[:, :, None]).transpose(1, 2).clone()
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
    return xb, gb, pb, y_tgt, valid, dz_gt, dz_mask


def train_attach3d_v2(gdata, epochs, dev, seed, steps_per_epoch, bs, se_weight, upper_prob=0.25):
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_se = int(gdata["is_se"].sum())
    n_fi = int((~gdata["is_se"]).sum())
    w_se = se_weight / max(n_se, 1)
    w_fi = (1.0 - se_weight) / max(n_fi, 1)
    probs = torch.tensor([w_se if s else w_fi for s in gdata["is_se"]], dtype=torch.float32, device=dev)

    net = Cyl3DWoodSetNet(in_ch=gdata["C"], g_ch=gdata["Cg"], width=112).to(dev)
    ema = Cyl3DWoodSetNet(in_ch=gdata["C"], g_ch=gdata["Cg"], width=112).to(dev)
    ema.load_state_dict(net.state_dict())
    ema.requires_grad_(False)

    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch, eta_min=5e-5)

    for _ in range(epochs):
        net.train()
        for _ in range(steps_per_epoch):
            xb, gb, pb, yb, vb, dz_gt, dz_mask = batches_gpu_attach_v2(gdata, probs, bs, upper_prob=upper_prob, dev=dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, dz_hat = net(xb, gb, pb)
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
def predict_attach3d_v2(net, tree, mu_c, sd_c, mu_g, sd_g, dev):
    net.eval()
    raw = tree["cyl"].astype(np.float32)
    normed = (raw - mu_c[:, None, None, None]) / sd_c[:, None, None, None]
    x_seq = torch.from_numpy(np.transpose(normed, (1, 0, 2, 3))).to(dev)
    g_norm = ((tree["G"] - mu_g[None, :]) / sd_g[None, :]).astype(np.float32)
    g_seq = torch.from_numpy(g_norm).unsqueeze(0).to(dev)  # (1, L, Cg)
    p_seq = torch.from_numpy(WA.pos1d_capped(tree["zb"], tree["H"])).unsqueeze(0).to(dev)
    L = x_seq.shape[0]
    acc_p = np.zeros(L, dtype=np.float64)
    acc_dz = np.zeros(L, dtype=np.float64)
    n_tta = 0

    for sf in (0.96, 1.0, 1.04):
        Ls = max(16, int(round(L * sf)))
        if Ls == L:
            xs = x_seq.unsqueeze(0)
            gs = g_seq
            ps = p_seq
        else:
            C, R, A = x_seq.shape[1], x_seq.shape[2], x_seq.shape[3]
            xf = x_seq.permute(1, 2, 3, 0).reshape(1, C * R * A, L)
            xs = F.interpolate(xf, size=Ls, mode="linear", align_corners=False).reshape(1, C, R, A, Ls).permute(0, 4, 1, 2, 3)
            gs = F.interpolate(g_seq.transpose(1, 2), size=Ls, mode="linear", align_corners=False).transpose(1, 2)
            ps = F.interpolate(p_seq, size=Ls, mode="linear", align_corners=False).clone()
            ps[:, 1, :] = torch.clamp(ps[:, 1, :] * sf, 0.35, 4.0)
            ps[:, 2, :] = torch.clamp(ps[:, 2, :] * sf, 0.10, 1.5)

        pad = (4 - Ls % 4) % 4
        x_in = F.pad(xs, (0, 0, 0, 0, 0, 0, 0, pad)) if pad else xs
        g_in = F.pad(gs, (0, 0, 0, pad)) if pad else gs
        p_in = F.pad(ps, (0, pad)) if pad else ps

        xb_pair = torch.cat([x_in, torch.flip(x_in, dims=(-1,))], dim=0).bfloat16()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, dz = net(xb_pair, g_in.expand(2, -1, -1).bfloat16(), p_in.expand(2, -1, -1))
            pr = torch.sigmoid(lg)[:, :Ls].mean(dim=0, keepdim=True)
            dz_m = (dz[:, :Ls] / sf).mean(dim=0, keepdim=True)
        if Ls != L:
            pr = F.interpolate(pr.unsqueeze(1), size=L, mode="linear", align_corners=False).squeeze(1)
            dz_m = F.interpolate(dz_m.unsqueeze(1), size=L, mode="linear", align_corners=False).squeeze(1)
        acc_p += pr[0].float().cpu().numpy() * 2.0
        acc_dz += dz_m[0].float().cpu().numpy() * 2.0
        n_tta += 2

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
    ap.add_argument("--se-weight", type=float, default=0.25)
    ap.add_argument("--sigma-fi", type=float, default=0.022)
    ap.add_argument("--sigma-se", type=float, default=0.020)
    ap.add_argument("--upper-prob", type=float, default=0.25)
    ap.add_argument("--save-test", action="store_true")
    ap.add_argument("--tag", default="attach3d_geo_fi")
    a = ap.parse_args()

    b = pd.read_csv(DATA / "train" / "branch_references.csv")
    b["TreeID"] = b["TreeID"].astype(str)
    refs = {k: g["Z"].values for k, g in b.groupby("TreeID")}

    trees = load_geo_cyl_trees("train", refs)
    ids = sorted(trees)
    mu_c, sd_c, mu_g, sd_g = compute_norm_stats_v2(trees, ids)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (ROOT / "preds").mkdir(exist_ok=True)
    t0 = time.time()

    if a.split == "5f":
        fold = E.grids()["fold"]
        folds_map = {f: [i for i in ids if fold[i] == f] for f in range(5)}
    else:
        folds_map = C3D.paired_grp_splits(ids)

    test_trees = load_geo_cyl_trees("test") if a.save_test else None
    te_ids_all = sorted(test_trees) if test_trees is not None else []
    ps_te = {i: np.zeros(len(test_trees[i]["zb"]), dtype=np.float64) for i in te_ids_all} if test_trees is not None else None
    dz_te = {i: np.zeros(len(test_trees[i]["zb"]), dtype=np.float64) for i in te_ids_all} if test_trees is not None else None
    n_te_models = len(folds_map) * a.seeds

    oof = {}
    oof_dz = {}
    for f_k, te_ids in sorted(folds_map.items()):
        te_set = set(te_ids)
        tr_ids = [i for i in ids if i not in te_set]
        gdata = prepare_gpu_attach_v2(trees, tr_ids, mu_c, sd_c, mu_g, sd_g, a.sigma_fi, a.sigma_se, dev)
        ps = {i: np.zeros(len(trees[i]["zb"]), dtype=np.float32) for i in te_ids}
        dzs = {i: np.zeros(len(trees[i]["zb"]), dtype=np.float32) for i in te_ids}
        for s in range(a.seed0, a.seed0 + a.seeds):
            net = train_attach3d_v2(
                gdata, a.epochs, dev, seed=s + 100 * f_k,
                steps_per_epoch=a.steps, bs=a.bs, se_weight=a.se_weight,
                upper_prob=a.upper_prob,
            )
            for i in te_ids:
                p_i, d_i = predict_attach3d_v2(net, trees[i], mu_c, sd_c, mu_g, sd_g, dev)
                ps[i] += p_i / a.seeds
                dzs[i] += d_i / a.seeds
            if ps_te is not None:
                for i in te_ids_all:
                    p_t, d_t = predict_attach3d_v2(net, test_trees[i], mu_c, sd_c, mu_g, sd_g, dev)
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
