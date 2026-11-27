import os

os.environ["PYTHONWARNINGS"] = "ignore"

import argparse
import json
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
import eval_stem_v7 as EV7
import evalcv as E
import score_v2 as S
import stem_diam as SD
import whorl_cnn as W

CROP = 1024


class Res1D(nn.Module):
    def __init__(self, w: int, k: int = 5, dil: int = 1):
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


class Cyl3DNet(nn.Module):
    """Circular-azimuth 3D structure-tensor encoder + 1D ResUNet-BiGRU single-head peak predictor."""

    def __init__(self, in_ch: int = 7, width: int = 96):
        super().__init__()
        # Input: (B, C, L, R=8, Theta=24)
        self.c1 = nn.Conv3d(in_ch, 24, kernel_size=(5, 3, 5), padding=(2, 1, 0))
        self.g1 = nn.GroupNorm(4, 24)
        self.c2 = nn.Conv3d(24, 32, kernel_size=(3, 3, 3), stride=(1, 2, 1), padding=(1, 1, 0))
        self.g2 = nn.GroupNorm(4, 32)
        self.c3 = nn.Conv3d(32, 48, kernel_size=(5, 3, 3), stride=(1, 2, 1), padding=(2, 1, 0))
        self.g3 = nn.GroupNorm(8, 48)

        # After R=8->4->2, Azimuth (mean, max, std) per radial zone -> 2 * 3 * 48 = 288 + 3 pos = 291
        self.fuse = nn.Sequential(
            nn.Conv1d(48 * 3 * 2 + 3, width, 1),
            nn.GroupNorm(8, width),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(Res1D(width, 5, 1), Res1D(width, 5, 2), Res1D(width, 5, 4))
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

        self.gru = nn.GRU(width, width // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.gn = nn.GroupNorm(8, width)
        self.out = nn.Sequential(
            nn.Conv1d(width, width // 2, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(width // 2, 1, 1),
        )

    @staticmethod
    def _circ_pad(x, pad_a: int):
        return torch.cat([x[..., -pad_a:], x, x[..., :pad_a]], dim=-1)

    def forward(self, cyl_seq, pos):
        # cyl_seq: (B, L, C, R, A) -> (B, C, L, R, A)
        x = cyl_seq.permute(0, 2, 1, 3, 4)
        x = F.gelu(self.g1(self.c1(self._circ_pad(x, 2))))
        x = F.gelu(self.g2(self.c2(self._circ_pad(x, 1))))
        x = F.gelu(self.g3(self.c3(self._circ_pad(x, 1))))  # (B, 48, L, 2, 24)

        B, C, L, R2, A = x.shape
        x_mean = x.mean(dim=-1)
        x_max = x.amax(dim=-1)
        x_std = x.float().std(dim=-1, unbiased=False).to(x.dtype)
        # (B, C, L, 2) each -> merge (C, 2) into channel dim
        agg = torch.cat(
            [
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
        return self.out(h).squeeze(1)


def _pos1d(zb, H):
    return np.stack(
        [
            zb / max(H, 1.0),
            np.clip(H - zb, 0.0, 40.0) / 10.0,
            np.full_like(zb, H / 25.0),
        ],
        axis=0,
    ).astype(np.float32)


def load_cyl_trees(split: str, refs=None):
    trees = {}
    for f in sorted((ROOT / "cache_cyl3d" / split).glob("*.npz")):
        tid = f.stem
        if SD.source_of(tid) not in ("FI", "SE"):
            continue
        d = np.load(f)
        Z = np.sort(refs.get(tid, np.zeros(0))) if refs is not None else np.zeros(0)
        trees[tid] = dict(cyl=d["cyl"], zb=d["zb"].astype(np.float32), H=float(d["H"]), Z=Z.astype(np.float32))
    return trees


def compute_norm_stats(trees, ids):
    c = trees[ids[0]]["cyl"].shape[0]
    s1 = np.zeros(c, dtype=np.float64)
    s2 = np.zeros(c, dtype=np.float64)
    n = 0
    for tid in ids:
        arr = trees[tid]["cyl"].astype(np.float64)  # (C, L, R, A)
        s1 += arr.sum(axis=(1, 2, 3))
        s2 += (arr * arr).sum(axis=(1, 2, 3))
        n += arr.shape[1] * arr.shape[2] * arr.shape[3]
    mu = (s1 / max(n, 1)).astype(np.float32)
    sd = np.sqrt(np.maximum(s2 / max(n, 1) - mu * mu, 1e-6)).astype(np.float32)
    return mu, sd


def prepare_gpu_cyl(trees, ids, mu, sd, sigma_fi, sigma_se, dev):
    N = len(ids)
    C, _, R, A = trees[ids[0]]["cyl"].shape
    lens_np = np.array([len(trees[i]["zb"]) for i in ids], dtype=np.int64)
    Lmax = max(int(lens_np.max()), CROP)
    X_pad = np.zeros((N, Lmax, C, R, A), dtype=np.float16)
    P_pad = np.zeros((N, Lmax, 3), dtype=np.float32)
    z0_np = np.zeros(N, dtype=np.float32)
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
        normed = ((t["cyl"].astype(np.float32) - mu_r) / sd_r).astype(np.float16)  # (C, n, R, A)
        X_pad[k, :n] = np.transpose(normed, (1, 0, 2, 3))
        P_pad[k, :n] = _pos1d(t["zb"], t["H"]).T
        z0_np[k] = float(t["zb"][0])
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
        sig=torch.from_numpy(sig_np).to(dev),
        is_se=is_se_np,
        binw=binw,
        Lmax=Lmax,
        N=N,
        C=C,
    )


@torch.no_grad()
def batches_gpu_cyl(gdata, sample_probs, bs, stretch, dev):
    N, Lmax = gdata["N"], gdata["Lmax"]
    lens = gdata["lens"]
    idx = torch.multinomial(sample_probs, bs, replacement=True)

    f = 1.0 + stretch * (2.0 * torch.rand(bs, device=dev) - 1.0) if stretch > 0 else torch.ones(bs, device=dev)
    span = CROP / f
    max_s = torch.clamp(lens[idx].float() - 1.0 - span, min=0.0)
    s0 = torch.rand(bs, device=dev) * max_s
    ar = torch.arange(CROP, device=dev, dtype=torch.float32)[None, :]
    u = s0[:, None] + ar / f[:, None]
    valid = (u <= (lens[idx].float()[:, None] - 1.0)).float()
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

    # Circular azimuth roll + flip per sample (exact azimuthal equivariance)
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
    pb = (p0 * (1.0 - w_[:, :, None]) + p1 * w_[:, :, None]).transpose(1, 2)

    zb = gdata["z0"][idx][:, None] + u * gdata["binw"]
    Z_sub = gdata["Z"][idx]
    dist = torch.abs(zb[:, :, None] - Z_sub[:, None, :]) / (f[:, None, None] * gdata["sig"][idx][:, None, None])
    y_tgt = torch.exp(-0.5 * (dist ** 2)).amax(dim=-1) * valid
    return xb, pb, y_tgt, valid


def train_cyl3d(trees, tr_ids, mu, sd, epochs, dev, seed, steps_per_epoch, bs, se_weight, sigma_fi, sigma_se):
    torch.manual_seed(seed)
    np.random.seed(seed)
    gdata = prepare_gpu_cyl(trees, tr_ids, mu, sd, sigma_fi, sigma_se, dev)

    n_se = int(gdata["is_se"].sum())
    n_fi = int((~gdata["is_se"]).sum())
    w_se = se_weight / max(n_se, 1)
    w_fi = (1.0 - se_weight) / max(n_fi, 1)
    probs = torch.tensor([w_se if s else w_fi for s in gdata["is_se"]], dtype=torch.float32, device=dev)

    net = Cyl3DNet(in_ch=gdata["C"], width=96).to(dev)
    ema = Cyl3DNet(in_ch=gdata["C"], width=96).to(dev)
    ema.load_state_dict(net.state_dict())
    ema.requires_grad_(False)

    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2.5e-3, total_steps=epochs * steps_per_epoch, pct_start=0.1)

    for _ in range(epochs):
        net.train()
        for _ in range(steps_per_epoch):
            xb, pb, yb, vb = batches_gpu_cyl(gdata, probs, bs, stretch=0.08, dev=dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = net(xb, pb)
                loss = (F.binary_cross_entropy_with_logits(logits, yb.to(logits.dtype), reduction="none") * vb).sum() / vb.sum().clamp_min(1.0)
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
def predict_cyl3d(net, tree, mu, sd, dev):
    net.eval()
    raw = tree["cyl"].astype(np.float32)  # (C, L, R, A)
    normed = (raw - mu[:, None, None, None]) / sd[:, None, None, None]
    x_seq = torch.from_numpy(np.transpose(normed, (1, 0, 2, 3))).to(dev)  # (L, C, R, A)
    p_seq = torch.from_numpy(_pos1d(tree["zb"], tree["H"])).unsqueeze(0).to(dev)  # (1, 3, L)
    L = x_seq.shape[0]
    acc = np.zeros(L, dtype=np.float64)
    n_tta = 0

    for sf in (0.96, 1.0, 1.04):
        Ls = max(16, int(round(L * sf)))
        if Ls == L:
            xs = x_seq.unsqueeze(0)
            ps = p_seq
        else:
            # Interpolate (1, C*R*A, L) along height cleanly
            C, R, A = x_seq.shape[1], x_seq.shape[2], x_seq.shape[3]
            xf = x_seq.permute(1, 2, 3, 0).reshape(1, C * R * A, L)
            xs = F.interpolate(xf, size=Ls, mode="linear", align_corners=False).reshape(1, C, R, A, Ls).permute(0, 4, 1, 2, 3)
            ps = F.interpolate(p_seq, size=Ls, mode="linear", align_corners=False)

        pad = (4 - Ls % 4) % 4
        x_in = F.pad(xs, (0, 0, 0, 0, 0, 0, 0, pad)) if pad else xs
        p_in = F.pad(ps, (0, pad)) if pad else ps

        for flip_a in (False, True):
            xi = torch.flip(x_in, dims=(-1,)) if flip_a else x_in
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pr = torch.sigmoid(net(xi.bfloat16(), p_in))[:, :Ls]
            if Ls != L:
                pr = F.interpolate(pr.unsqueeze(1), size=L, mode="linear", align_corners=False).squeeze(1)
            acc += pr[0].float().cpu().numpy()
            n_tta += 1

    return (acc / n_tta).astype(np.float32)


def paired_grp_splits(ids):
    """6 paired unseen-group folds: FI 6 plots + SE 5 sites held out with ZERO leakage."""
    fi_plots = sorted({EV7.group_of(t) for t in ids if SD.source_of(t) == "FI"})
    se_sites = sorted({EV7.group_of(t) for t in ids if SD.source_of(t) == "SE"})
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
    fold = E.grids()["fold"]
    for src in ("FI", "SE"):
        ks = sorted(k for k in oof if SD.source_of(k) == src and k in refs)
        fk = np.array([fold[k] for k in ks])
        best_f1, best_td, best_pr = -1.0, None, None
        for thr in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45):
            for dist in (4, 6, 8, 10, 12, 16):
                prfs = [S.tree_prf(W.peaks(oof[k], trees[k]["zb"], thr, dist), refs[k]) for k in ks]
                mf1 = float(np.mean([p[2] for p in prfs]))
                if mf1 > best_f1:
                    best_f1 = mf1
                    best_td = (thr, dist)
                    best_pr = (float(np.mean([p[0] for p in prfs])), float(np.mean([p[1] for p in prfs])))
        # Matched Z error median
        dzs = []
        thr_b, dist_b = best_td
        for k in ks:
            pz = W.peaks(oof[k], trees[k]["zb"], thr_b, dist_b)
            gt = np.sort(refs[k])
            if len(pz) and len(gt):
                # Hungarian pairs
                D = np.abs(pz[:, None] - gt[None, :])
                from scipy.optimize import linear_sum_assignment
                C = np.where(D <= 0.05 + 1e-9, D, 1e3)
                r_i, c_i = linear_sum_assignment(C)
                for ri, ci in zip(r_i, c_i):
                    if D[ri, ci] <= 0.05 + 1e-9:
                        dzs.append(float(pz[ri] - gt[ci]))
        med_dz = float(np.median(dzs)) if dzs else np.nan
        print(
            f"  Solo {src}: F1={best_f1:.4f} (P={best_pr[0]:.3f} R={best_pr[1]:.3f}) "
            f"thr={best_td[0]} dist={best_td[1]} | matched n={len(dzs)} med_dZ={med_dz:+.4f}m",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cv", "fit"])
    ap.add_argument("--split", choices=["5f", "grp"], default="5f")
    ap.add_argument("--epochs", type=int, default=55)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--se-weight", type=float, default=0.35)
    ap.add_argument("--sigma-fi", type=float, default=0.030)
    ap.add_argument("--sigma-se", type=float, default=0.025)
    ap.add_argument("--tag", default="cyl3d_tls1")
    a = ap.parse_args()

    b = pd.read_csv(DATA / "train" / "branch_references.csv")
    b["TreeID"] = b["TreeID"].astype(str)
    refs = {k: g["Z"].values for k, g in b.groupby("TreeID")}
    src_map = dict(zip(b["TreeID"], b["source"]))

    trees = load_cyl_trees("train", refs)
    ids = sorted(trees)
    mu, sd = compute_norm_stats(trees, ids)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (ROOT / "preds").mkdir(exist_ok=True)
    t0 = time.time()

    if a.mode == "cv":
        if a.split == "5f":
            fold = E.grids()["fold"]
            folds_map = {f: [i for i in ids if fold[i] == f] for f in range(5)}
        else:
            folds_map = paired_grp_splits(ids)

        oof = {}
        for f_k, te_ids in sorted(folds_map.items()):
            te_set = set(te_ids)
            tr_ids = [i for i in ids if i not in te_set]
            ps = {i: np.zeros(len(trees[i]["zb"]), dtype=np.float32) for i in te_ids}
            for s in range(a.seed0, a.seed0 + a.seeds):
                net = train_cyl3d(
                    trees, tr_ids, mu, sd, a.epochs, dev, seed=s + 100 * f_k,
                    steps_per_epoch=a.steps, bs=a.bs, se_weight=a.se_weight,
                    sigma_fi=a.sigma_fi, sigma_se=a.sigma_se,
                )
                for i in te_ids:
                    ps[i] += predict_cyl3d(net, trees[i], mu, sd, dev) / a.seeds
            oof.update(ps)
            print(f"[{a.tag}] fold {f_k}/{len(folds_map)} ({len(te_ids)} te) {time.time()-t0:.1f}s", flush=True)

        out_p = ROOT / "preds" / f"oof_{a.tag}.npz"
        np.savez_compressed(out_p, **{k: v.astype(np.float32) for k, v in oof.items()})
        print(f"Saved {out_p} in {time.time()-t0:.1f}s", flush=True)
        eval_solo_and_bias(oof, trees, refs)
    else:
        test_trees = load_cyl_trees("test")
        tids = sorted(test_trees)
        ps = {i: np.zeros(len(test_trees[i]["zb"]), dtype=np.float32) for i in tids}
        for s in range(a.seed0, a.seed0 + a.seeds):
            net = train_cyl3d(
                trees, ids, mu, sd, a.epochs, dev, seed=s + 777,
                steps_per_epoch=a.steps, bs=a.bs, se_weight=a.se_weight,
                sigma_fi=a.sigma_fi, sigma_se=a.sigma_se,
            )
            for i in tids:
                ps[i] += predict_cyl3d(net, test_trees[i], mu, sd, dev) / a.seeds
            print(f"[{a.tag}] fit seed {s} {time.time()-t0:.1f}s", flush=True)

        out_p = ROOT / "preds" / f"test_heat_{a.tag}.npz"
        np.savez_compressed(out_p, **{k: v.astype(np.float32) for k, v in ps.items()})
        print(f"Saved {out_p} ({len(ps)} trees) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
