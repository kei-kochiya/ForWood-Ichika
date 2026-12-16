"""Multi-view TLS models `whorl_mv2d_v5`..`whorl_mv2d_v7`."""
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
from stem_extract import SD
from train_mv2d_v1_v4 import MV3


# ==========================================================================
# Stage module: whorl_mv2d_v5.py (mv5)
# ==========================================================================

'Phase 2B (v16): Top-Masked Multi-Scale MV2DNetV5 (`mv2d_tls5_tm`) with 0% intensity.\n\nFixes the SE/FI upper-crown hard shutoff root cause:\n1. Top-masked BCE loss (`valid = (u <= lens-1) & (zb <= max_gt_z + 0.08)`): preserves negative\n   supervision on bare lower stems while removing fake negative supervision above `max_gt_z`.\n2. Upper-capped positional channels (`zr <= 0.68`, `(H-z)/10 >= 0.35`) consistently at train & inference.\n3. Per-species Z-scale jitter (`SE: 0.60..1.20x`, `FI: 0.85..1.15x`) + `30%` upper-crown crop bias\n   inside `[0.45*z_max_gt, z_max_gt]` + 5-fold bagged `--save-test` export.\n\nUsage:\n  python src/whorl_mv2d_v5.py cv --split 5f --save-test --tag mv2d_tls5_tm\n  python src/whorl_mv2d_v5.py cv --split grp --tag mv2d_tls5_tm\n'

os.environ['PYTHONWARNINGS'] = 'ignore'

torch.backends.cudnn.benchmark = False

CROP_mv5 = MV3.CROP

def pos1d_capped_mv5(zb, H):
    """Upper-capped positional encoding preventing height-ratio shutoff prior."""
    Hm = max(float(H), 1.0)
    return np.stack([np.minimum(zb / Hm, 0.68), np.clip((Hm - zb) / 10.0, 0.35, 4.0), np.full_like(zb, min(Hm / 25.0, 1.5))], axis=0).astype(np.float32)

def prepare_gpu_mv5(trees, ids, mu, sd, sigma_fi, sigma_se, dev):
    N = len(ids)
    V, C, _, U = trees[ids[0]]['mv'].shape
    lens_np = np.array([len(trees[i]['zb']) for i in ids], dtype=np.int64)
    Lmax = max(int(lens_np.max()), CROP_mv5)
    MV_pad = np.zeros((N, Lmax, V, C, U), dtype=np.float16)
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
    mu_r = mu[None, :, None, None]
    sd_r = sd[None, :, None, None]
    for k, tid in enumerate(ids):
        t = trees[tid]
        n = len(t['zb'])
        normed = ((t['mv'].astype(np.float32) - mu_r) / sd_r).astype(np.float16)
        MV_pad[k, :n] = np.transpose(normed, (2, 0, 1, 3))
        P_pad[k, :n] = pos1d_capped_mv5(t['zb'], t['H']).T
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
    return dict(MV=torch.from_numpy(MV_pad).to(dev), P=torch.from_numpy(P_pad).to(dev), lens=torch.from_numpy(lens_np).to(dev), Z=torch.from_numpy(Z_pad).to(dev), z0=torch.from_numpy(z0_np).to(dev), z_max_gt=torch.from_numpy(zmax_gt_np).to(dev), max_gt_idx=torch.from_numpy(max_gt_idx_np).to(dev), sig=torch.from_numpy(sig_np).to(dev), is_se=is_se_np, is_se_dev=torch.from_numpy(is_se_np).to(dev), binw=binw, Lmax=Lmax, N=N, C=C)

@torch.no_grad()
def batches_gpu_mv5(gdata, sample_probs, bs, upper_prob, dev):
    N, Lmax = (gdata['N'], gdata['Lmax'])
    lens = gdata['lens']
    idx = torch.multinomial(sample_probs, bs, replacement=True)
    is_se_b = gdata['is_se_dev'][idx]
    u_sc = torch.rand(bs, device=dev)
    f = torch.where(is_se_b, 0.6 + 0.6 * u_sc, 0.85 + 0.3 * u_sc)
    lens_f = lens[idx].float()
    max_lbl = torch.minimum(lens_f - 1.0, gdata['max_gt_idx'][idx] + 20.0)
    span = CROP_mv5 / f
    max_s = torch.clamp(max_lbl - span, min=0.0)
    lo_up = torch.minimum(0.45 * gdata['max_gt_idx'][idx], max_s)
    r_pos = torch.rand(bs, device=dev)
    use_up = torch.rand(bs, device=dev) < upper_prob
    s0 = torch.where(use_up, lo_up + r_pos * (max_s - lo_up), r_pos * max_s)
    ar = torch.arange(CROP_mv5, device=dev, dtype=torch.float32)[None, :]
    u = s0[:, None] + ar / f[:, None]
    zb = gdata['z0'][idx][:, None] + u * gdata['binw']
    valid = ((u <= lens_f[:, None] - 1.0) & (zb <= gdata['z_max_gt'][idx][:, None] + 0.08)).float()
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
    pb[:, 0, :] = torch.clamp(pb[:, 0, :], 0.0, 0.68)
    pb[:, 1, :] = torch.clamp(pb[:, 1, :] * f[:, None], 0.35, 4.0)
    pb[:, 2, :] = torch.clamp(pb[:, 2, :] * f[:, None], 0.1, 1.5)
    Z_sub = gdata['Z'][idx]
    dist = torch.abs(zb[:, :, None] - Z_sub[:, None, :]) * f[:, None, None] / gdata['sig'][idx][:, None, None]
    y_tgt = torch.exp(-0.5 * dist ** 2).amax(dim=-1) * valid
    return (xb, pb, y_tgt, valid)

def train_mv2d_v5(trees, tr_ids, mu, sd, epochs, dev, seed, steps_per_epoch, bs, se_weight, sigma_fi, sigma_se, upper_prob=0.3, gdata=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if gdata is None:
        gdata = prepare_gpu_mv5(trees, tr_ids, mu, sd, sigma_fi, sigma_se, dev)
    n_se = int(gdata['is_se'].sum())
    n_fi = int((~gdata['is_se']).sum())
    w_se = se_weight / max(n_se, 1)
    w_fi = (1.0 - se_weight) / max(n_fi, 1)
    probs = torch.tensor([w_se if s else w_fi for s in gdata['is_se']], dtype=torch.float32, device=dev)
    net = MV3.MV2DNetV3(in_ch=gdata['C'], width=96).to(dev)
    ema = MV3.MV2DNetV3(in_ch=gdata['C'], width=96).to(dev)
    ema.load_state_dict(net.state_dict())
    ema.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.0002)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0025, total_steps=epochs * steps_per_epoch, pct_start=0.1)
    for _ in range(epochs):
        net.train()
        for _ in range(steps_per_epoch):
            xb, pb, yb, vb = batches_gpu_mv5(gdata, probs, bs, upper_prob=upper_prob, dev=dev)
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
def predict_mv2d_v5(net, tree, mu, sd, dev):
    net.eval()
    raw = tree['mv'].astype(np.float32)
    normed = (raw - mu[None, :, None, None]) / sd[None, :, None, None]
    x_seq = torch.from_numpy(np.transpose(normed, (2, 0, 1, 3))).to(dev)
    p_seq = torch.from_numpy(pos1d_capped_mv5(tree['zb'], tree['H'])).unsqueeze(0).to(dev)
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
            ps = F.interpolate(p_seq, size=Ls, mode='linear', align_corners=False).clone()
            ps[:, 1, :] = torch.clamp(ps[:, 1, :] * sf, 0.35, 4.0)
            ps[:, 2, :] = torch.clamp(ps[:, 2, :] * sf, 0.1, 1.5)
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

def main_mv5():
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
    ap.add_argument('--tag', default='mv2d_tls5_tm')
    a = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    (ROOT / 'preds').mkdir(exist_ok=True)
    t0 = time.time()
    b = pd.read_csv(DATA / 'train' / 'branch_references.csv')
    b['TreeID'] = b['TreeID'].astype(str)
    refs = {k: g['Z'].values for k, g in b.groupby('TreeID')}
    trees = MV3.load_mv_trees('train', refs)
    ids = sorted(trees)
    mu, sd = MV3.compute_norm_stats(trees, ids)
    if a.mode == 'cv':
        if a.split == '5f':
            fold = E.grids()['fold']
            folds_map = {f: [i for i in ids if fold[i] == f] for f in range(5)}
        else:
            folds_map = MV3.paired_grp_splits(ids)
        test_trees = MV3.load_mv_trees('test') if a.save_test else None
        te_ids_all = sorted(test_trees) if test_trees is not None else []
        ps_te = {i: np.zeros(len(test_trees[i]['zb']), dtype=np.float64) for i in te_ids_all} if test_trees is not None else None
        n_te_models = len(folds_map) * a.seeds
        oof = {}
        for f_k, te_ids in sorted(folds_map.items()):
            te_set = set(te_ids)
            tr_ids = [i for i in ids if i not in te_set]
            gdata = prepare_gpu_mv5(trees, tr_ids, mu, sd, a.sigma_fi, a.sigma_se, dev)
            ps = {i: np.zeros(len(trees[i]['zb']), dtype=np.float32) for i in te_ids}
            for s in range(a.seed0, a.seed0 + a.seeds):
                net = train_mv2d_v5(trees, tr_ids, mu, sd, a.epochs, dev, seed=s + 100 * f_k, steps_per_epoch=a.steps, bs=a.bs, se_weight=a.se_weight, sigma_fi=a.sigma_fi, sigma_se=a.sigma_se, upper_prob=a.upper_prob, gdata=gdata)
                for i in te_ids:
                    ps[i] += predict_mv2d_v5(net, trees[i], mu, sd, dev) / a.seeds
                if ps_te is not None:
                    for i in te_ids_all:
                        ps_te[i] += predict_mv2d_v5(net, test_trees[i], mu, sd, dev) / n_te_models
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
        test_trees = MV3.load_mv_trees('test')
        tids = sorted(test_trees)
        gdata = prepare_gpu_mv5(trees, ids, mu, sd, a.sigma_fi, a.sigma_se, dev)
        ps = {i: np.zeros(len(test_trees[i]['zb']), dtype=np.float32) for i in tids}
        for s in range(a.seed0, a.seed0 + a.seeds):
            net = train_mv2d_v5(trees, ids, mu, sd, a.epochs, dev, seed=s + 777, steps_per_epoch=a.steps, bs=a.bs, se_weight=a.se_weight, sigma_fi=a.sigma_fi, sigma_se=a.sigma_se, upper_prob=a.upper_prob, gdata=gdata)
            for i in tids:
                ps[i] += predict_mv2d_v5(net, test_trees[i], mu, sd, dev) / a.seeds
            print(f'[{a.tag}] fit seed {s} {time.time() - t0:.1f}s', flush=True)
        out_p = ROOT / 'preds' / f'test_heat_{a.tag}.npz'
        np.savez_compressed(out_p, **{k: v.astype(np.float32) for k, v in ps.items()})
        print(f'Saved {out_p} ({len(ps)} trees) in {time.time() - t0:.1f}s', flush=True)


# ==========================================================================
# Stage module: whorl_mv2d_v6.py (mv6)
# ==========================================================================

'Phase 3 (v17): FI-Specialist Bark-Attachment Multi-View 2D (`mv2d_tls6_att`).\n\n100% geometric (0% intensity), 100% pure FOR-wood weights.\nReads `cache_mv2d_v4/{split}/{tid}.npz` (`mv` shape `(6, 7, L, 48)`) with:\n  - Res2DLight trunk + symmetric `(L+R, L*R, amax, std)` pooling across U & 6 views\n  - Width=112 1D Multi-Scale Dilated ResUNet + 2-layer BiGRU with upper-capped `pos1d_capped`\n  - Dual output heads: whorl peak `logit` + sub-cm `dz_hat` (`[-0.06, +0.06] m`)\n  - Top-masked BCE + 0.15 Masked Soft-Dice + 0.20 SmoothL1(`dz`) within +-6 cm of GT\n  - FI-focused sampling (`se_weight=0.28`), zero Z-scale blur on FI (`f=1.0`), sharper targets (`sigma_fi=0.022`)\n\nUsage:\n  python src/whorl_mv2d_v6.py cv --split 5f --save-test --tag mv2d_tls6_att --epochs 50 --seeds 3 --se-weight 0.28 --sigma-fi 0.022 --sigma-se 0.020\n  python src/whorl_mv2d_v6.py cv --split grp --tag mv2d_tls6_att --epochs 50 --seeds 3 --se-weight 0.28 --sigma-fi 0.022 --sigma-se 0.020\n'

os.environ['PYTHONWARNINGS'] = 'ignore'

torch.backends.cudnn.benchmark = False

CROP_mv6 = 1024

def pos1d_capped_mv6(zb, H):
    Hm = max(float(H), 1.0)
    return np.stack([np.minimum(zb / Hm, 0.68), np.clip((Hm - zb) / 10.0, 0.35, 4.0), np.full_like(zb, min(Hm / 25.0, 1.5))], axis=0).astype(np.float32)

class Res2DLight(nn.Module):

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

class MV2DAttachNet(nn.Module):
    """7-channel Multi-View 2D attach-ray network with width=112 ResUNet-BiGRU & dual prob/dz heads."""

    def __init__(self, in_ch: int=7, width: int=112, pos_ch: int=3):
        super().__init__()
        self.s1 = nn.Sequential(Res2DLight(in_ch, 24), nn.AvgPool2d((1, 2)), Res2DLight(24, 36), nn.AvgPool2d((1, 2)), Res2DLight(36, 48))
        self.sym = nn.Conv1d(48 * 4, 112, 1)
        self.fuse = nn.Sequential(nn.Conv1d(112 * 2 + pos_ch, width, 1), nn.GroupNorm(8, width), nn.GELU())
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
        logit = self.out_p(h).squeeze(1)
        dz_hat = 0.06 * torch.tanh(self.out_dz(h).squeeze(1).float())
        return (logit, dz_hat)

def load_mv4_trees(split: str, refs=None):
    trees = {}
    for f in sorted((ROOT / 'cache_mv2d_v4' / split).glob('*.npz')):
        tid = f.stem
        if SD.source_of(tid) not in ('FI', 'SE'):
            continue
        d = np.load(f)
        Z = np.sort(refs.get(tid, np.zeros(0))) if refs is not None else np.zeros(0)
        trees[tid] = dict(mv=d['mv'], zb=d['zb'].astype(np.float32), H=float(d['H']), Z=Z.astype(np.float32))
    return trees

def prepare_gpu_mv6(trees, ids, mu, sd, sigma_fi, sigma_se, dev):
    N = len(ids)
    V, C, _, U = trees[ids[0]]['mv'].shape
    lens_np = np.array([len(trees[i]['zb']) for i in ids], dtype=np.int64)
    Lmax = max(int(lens_np.max()), CROP_mv6)
    MV_pad = np.zeros((N, Lmax, V, C, U), dtype=np.float16)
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
    mu_r = mu[None, :, None, None]
    sd_r = sd[None, :, None, None]
    for k, tid in enumerate(ids):
        t = trees[tid]
        n = len(t['zb'])
        normed = ((t['mv'].astype(np.float32) - mu_r) / sd_r).astype(np.float16)
        MV_pad[k, :n] = np.transpose(normed, (2, 0, 1, 3))
        P_pad[k, :n] = pos1d_capped_mv6(t['zb'], t['H']).T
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
    return dict(MV=torch.from_numpy(MV_pad).to(dev), P=torch.from_numpy(P_pad).to(dev), lens=torch.from_numpy(lens_np).to(dev), Z=torch.from_numpy(Z_pad).to(dev), z0=torch.from_numpy(z0_np).to(dev), z_max_gt=torch.from_numpy(zmax_gt_np).to(dev), max_gt_idx=torch.from_numpy(max_gt_idx_np).to(dev), sig=torch.from_numpy(sig_np).to(dev), is_se=is_se_np, is_se_dev=torch.from_numpy(is_se_np).to(dev), binw=binw, Lmax=Lmax, N=N, C=C)

@torch.no_grad()
def batches_gpu_mv6(gdata, sample_probs, bs, upper_prob, dev):
    N, Lmax = (gdata['N'], gdata['Lmax'])
    lens = gdata['lens']
    idx = torch.multinomial(sample_probs, bs, replacement=True)
    is_se_b = gdata['is_se_dev'][idx]
    u_sc = torch.rand(bs, device=dev)
    f = torch.where(is_se_b, 0.76 + 0.42 * u_sc, torch.ones_like(u_sc))
    lens_f = lens[idx].float()
    max_lbl = torch.minimum(lens_f - 1.0, gdata['max_gt_idx'][idx] + 20.0)
    span = CROP_mv6 / f
    max_s = torch.clamp(max_lbl - span, min=0.0)
    lo_up = torch.minimum(0.45 * gdata['max_gt_idx'][idx], max_s)
    r_pos = torch.rand(bs, device=dev)
    use_up = torch.rand(bs, device=dev) < upper_prob
    s0 = torch.where(use_up, lo_up + r_pos * (max_s - lo_up), r_pos * max_s)
    ar = torch.arange(CROP_mv6, device=dev, dtype=torch.float32)[None, :]
    u = s0[:, None] + ar / f[:, None]
    zb = gdata['z0'][idx][:, None] + u * gdata['binw']
    valid = ((u <= lens_f[:, None] - 1.0) & (zb <= gdata['z_max_gt'][idx][:, None] + 0.08)).float()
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
        perm = torch.randperm(V, device=dev)
        xb[bi] = xb[bi][:, perm]
        if torch.rand(1, device=dev).item() < 0.5:
            xb[bi] = torch.flip(xb[bi], dims=(-1,))
    if torch.rand(1, device=dev).item() < 0.8:
        xb = xb + 0.04 * torch.randn_like(xb)
    P_t = gdata['P']
    p0 = P_t[b_idx, i0]
    p1 = P_t[b_idx, i1]
    pb = (p0 * (1.0 - w_[:, :, None]) + p1 * w_[:, :, None]).transpose(1, 2).clone()
    pb[:, 0, :] = torch.clamp(pb[:, 0, :], 0.0, 0.68)
    pb[:, 1, :] = torch.clamp(pb[:, 1, :] * f[:, None], 0.35, 4.0)
    pb[:, 2, :] = torch.clamp(pb[:, 2, :] * f[:, None], 0.1, 1.5)
    Z_sub = gdata['Z'][idx]
    diff_z = Z_sub[:, None, :] - zb[:, :, None]
    abs_diff = torch.abs(diff_z)
    min_abs, min_idx = abs_diff.min(dim=-1)
    dz_gt = torch.clamp(torch.gather(diff_z, 2, min_idx.unsqueeze(-1)).squeeze(-1) * f[:, None], -0.06, 0.06)
    dz_mask = (valid > 0.5) & (min_abs * f[:, None] <= 0.06)
    dist = abs_diff * f[:, None, None] / gdata['sig'][idx][:, None, None]
    y_tgt = torch.exp(-0.5 * dist ** 2).amax(dim=-1) * valid
    return (xb, pb, y_tgt, valid, dz_gt, dz_mask)

def train_mv2d_v6(gdata, epochs, dev, seed, steps_per_epoch, bs, se_weight, upper_prob=0.25):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_se = int(gdata['is_se'].sum())
    n_fi = int((~gdata['is_se']).sum())
    w_se = se_weight / max(n_se, 1)
    w_fi = (1.0 - se_weight) / max(n_fi, 1)
    probs = torch.tensor([w_se if s else w_fi for s in gdata['is_se']], dtype=torch.float32, device=dev)
    net = MV2DAttachNet(in_ch=gdata['C'], width=112).to(dev)
    ema = MV2DAttachNet(in_ch=gdata['C'], width=112).to(dev)
    ema.load_state_dict(net.state_dict())
    ema.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.0002)
    total_steps = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.002, total_steps=total_steps, pct_start=0.1)
    for _ in range(epochs):
        net.train()
        for _ in range(steps_per_epoch):
            xb, pb, yb, vb, dz_gt, dz_mask = batches_gpu_mv6(gdata, probs, bs, upper_prob=upper_prob, dev=dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                logits, dz_hat = net(xb, pb)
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
def predict_mv2d_v6(net, tree, mu, sd, dev):
    net.eval()
    raw = tree['mv'].astype(np.float32)
    normed = (raw - mu[None, :, None, None]) / sd[None, :, None, None]
    x_seq = torch.from_numpy(np.transpose(normed, (2, 0, 1, 3))).to(dev)
    p_seq = torch.from_numpy(pos1d_capped_mv6(tree['zb'], tree['H'])).unsqueeze(0).to(dev)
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
            V, C, U = (x_seq.shape[1], x_seq.shape[2], x_seq.shape[3])
            xf = x_seq.permute(1, 2, 3, 0).reshape(1, V * C * U, L)
            xs = F.interpolate(xf, size=Ls, mode='linear', align_corners=False).reshape(1, V, C, U, Ls).permute(0, 4, 1, 2, 3)
            ps = F.interpolate(p_seq, size=Ls, mode='linear', align_corners=False).clone()
            ps[:, 1, :] = torch.clamp(ps[:, 1, :] * sf, 0.35, 4.0)
            ps[:, 2, :] = torch.clamp(ps[:, 2, :] * sf, 0.1, 1.5)
        pad = (4 - Ls % 4) % 4
        x_in = F.pad(xs, (0, 0, 0, 0, 0, 0, 0, pad)) if pad else xs
        p_in = F.pad(ps, (0, pad)) if pad else ps
        for flip_u in (False, True):
            xi = torch.flip(x_in, dims=(-1,)) if flip_u else x_in
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                lg, dz = net(xi.bfloat16(), p_in)
                pr = torch.sigmoid(lg)[:, :Ls]
                dz_m = dz[:, :Ls] / sf
            if Ls != L:
                pr = F.interpolate(pr.unsqueeze(1), size=L, mode='linear', align_corners=False).squeeze(1)
                dz_m = F.interpolate(dz_m.unsqueeze(1), size=L, mode='linear', align_corners=False).squeeze(1)
            acc_p += pr[0].float().cpu().numpy()
            acc_dz += dz_m[0].float().cpu().numpy()
            n_tta += 1
    return ((acc_p / n_tta).astype(np.float32), (acc_dz / n_tta).astype(np.float32))

def _eval_mae_and_dz(oof, oof_dz, trees, refs):
    pass
    pass
    from scipy.optimize import linear_sum_assignment
    for src in ('FI', 'SE'):
        ks = sorted((k for k in oof if SD.source_of(k) == src and k in refs))
        best = (-1.0, 0.0, 0.25, 6)
        for thr in (0.2, 0.25, 0.3, 0.35, 0.4):
            for dist in (6, 8, 10):
                f1s, dzs_raw, dzs_ref = ([], [], [])
                for k in ks:
                    zb = trees[k]['zb']
                    pz = W.peaks(oof[k], zb, thr, dist)
                    f1s.append(S.tree_prf(pz, refs[k])[2])
                    gt = np.sort(refs[k])
                    if len(pz) and len(gt):
                        D = np.abs(pz[:, None] - gt[None, :])
                        r_i, c_i = linear_sum_assignment(np.where(D <= 0.1 + 1e-09, D, 1000.0))
                        dz_map = np.interp(pz, zb, oof_dz[k])
                        for ri, ci in zip(r_i, c_i):
                            if D[ri, ci] <= 0.1 + 1e-09:
                                dzs_raw.append(abs(float(pz[ri] - gt[ci])))
                                zr = float(pz[ri]) + float(np.clip(dz_map[ri], -0.025, 0.025))
                                dzs_ref.append(abs(zr - float(gt[ci])))
                mf1 = float(np.mean(f1s))
                mae_raw = float(np.mean(dzs_raw)) if dzs_raw else 0.0
                mae_ref = float(np.mean(dzs_ref)) if dzs_ref else 0.0
                if mf1 > best[0]:
                    best = (mf1, mae_raw, mae_ref, thr, dist, len(dzs_raw))
        print(f'  [{src}] F1={best[0]:.4f} (thr={best[3]} d={best[4]}) | match<=10cm(n={best[5]}): MAE raw={best[1] * 1000:.2f}mm -> +dz={best[2] * 1000:.2f}mm', flush=True)

def main_mv6():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['cv'])
    ap.add_argument('--split', choices=['5f', 'grp'], default='5f')
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--steps', type=int, default=25)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--se-weight', type=float, default=0.28)
    ap.add_argument('--sigma-fi', type=float, default=0.022)
    ap.add_argument('--sigma-se', type=float, default=0.02)
    ap.add_argument('--upper-prob', type=float, default=0.25)
    ap.add_argument('--save-test', action='store_true')
    ap.add_argument('--tag', default='mv2d_tls6_att')
    a = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    (ROOT / 'preds').mkdir(exist_ok=True)
    t0 = time.time()
    b = pd.read_csv(DATA / 'train' / 'branch_references.csv')
    b['TreeID'] = b['TreeID'].astype(str)
    refs = {k: g['Z'].values for k, g in b.groupby('TreeID')}
    trees = load_mv4_trees('train', refs)
    ids = sorted(trees)
    mu, sd = MV3.compute_norm_stats(trees, ids)
    if a.split == '5f':
        fold = E.grids()['fold']
        folds_map = {f: [i for i in ids if fold[i] == f] for f in range(5)}
    else:
        folds_map = MV3.paired_grp_splits(ids)
    test_trees = load_mv4_trees('test') if a.save_test else None
    te_ids_all = sorted(test_trees) if test_trees is not None else []
    ps_te = {i: np.zeros(len(test_trees[i]['zb']), dtype=np.float64) for i in te_ids_all} if test_trees is not None else None
    dz_te = {i: np.zeros(len(test_trees[i]['zb']), dtype=np.float64) for i in te_ids_all} if test_trees is not None else None
    n_te_models = len(folds_map) * a.seeds
    oof = {}
    oof_dz = {}
    for f_k, te_ids in sorted(folds_map.items()):
        te_set = set(te_ids)
        tr_ids = [i for i in ids if i not in te_set]
        gdata = prepare_gpu_mv6(trees, tr_ids, mu, sd, a.sigma_fi, a.sigma_se, dev)
        ps = {i: np.zeros(len(trees[i]['zb']), dtype=np.float32) for i in te_ids}
        dzs = {i: np.zeros(len(trees[i]['zb']), dtype=np.float32) for i in te_ids}
        for s in range(a.seed0, a.seed0 + a.seeds):
            net = train_mv2d_v6(gdata, a.epochs, dev, seed=s + 100 * f_k, steps_per_epoch=a.steps, bs=a.bs, se_weight=a.se_weight, upper_prob=a.upper_prob)
            for i in te_ids:
                p_i, d_i = predict_mv2d_v6(net, trees[i], mu, sd, dev)
                ps[i] += p_i / a.seeds
                dzs[i] += d_i / a.seeds
            if ps_te is not None:
                for i in te_ids_all:
                    p_t, d_t = predict_mv2d_v6(net, test_trees[i], mu, sd, dev)
                    ps_te[i] += p_t / n_te_models
                    dz_te[i] += d_t / n_te_models
        del gdata
        torch.cuda.empty_cache()
        oof.update(ps)
        oof_dz.update(dzs)
        print(f'[{a.tag}] {a.split} fold {f_k + 1}/{len(folds_map)} ({len(te_ids)} te) {time.time() - t0:.1f}s', flush=True)
    suf = '_grp' if a.split == 'grp' and (not a.tag.endswith('_grp')) else ''
    out_p = ROOT / 'preds' / f'oof_{a.tag}{suf}.npz'
    out_dz = ROOT / 'preds' / f'oof_dz_{a.tag}{suf}.npz'
    np.savez_compressed(out_p, **{k: v.astype(np.float32) for k, v in oof.items()})
    np.savez_compressed(out_dz, **{k: v.astype(np.float32) for k, v in oof_dz.items()})
    print(f'Saved {out_p} & {out_dz} ({len(oof)} trees) in {time.time() - t0:.1f}s', flush=True)
    MV3.eval_solo_and_bias(oof, trees, refs)
    _eval_mae_and_dz(oof, oof_dz, trees, refs)
    if ps_te is not None:
        te_p = ROOT / 'preds' / f'test_heat_{a.tag}.npz'
        te_dz = ROOT / 'preds' / f'test_dz_{a.tag}.npz'
        np.savez_compressed(te_p, **{k: v.astype(np.float32) for k, v in ps_te.items()})
        np.savez_compressed(te_dz, **{k: v.astype(np.float32) for k, v in dz_te.items()})
        print(f'Saved 5-fold bagged {te_p} & {te_dz} ({len(ps_te)} trees) in {time.time() - t0:.1f}s', flush=True)


# ==========================================================================
# Stage module: whorl_mv2d_v7.py (mv7)
# ==========================================================================

'Phase 3B (v18): Clean Pure-2D Geodesic Multi-View AttachNet (`mv2d_geo`).\n\n100% geometric (0% intensity), 100% pure FOR-wood weights.\nReads geodesic-pruned `cache_mv_v18/{split}/{tid}.npz` (`mv` (6, 7, L, 48)) and\ntrains `MV2DAttachNet(in_ch=7, width=112)` directly without 1D `geo_prof` shortcutting:\n  - Res2DLight trunk + symmetric `(L+R, L*R, amax, std)` pooling across U & 6 views\n  - Width=112 Multi-Scale Dilated ResUNet + 2-layer BiGRU + dual prob / sub-cm `dz` heads\n  - Fast batched `B=2` flip TTA inside multi-scale `(0.96, 1.0, 1.04)` inference\n\nUsage:\n  e:\\coda\\.venv\\Scripts\\python.exe src/whorl_mv2d_v7.py cv --split 5f --save-test --tag mv2d_geo_fi --epochs 50 --steps 25 --bs 8 --seeds 3 --seed0 10 --se-weight 0.25 --sigma-fi 0.022 --sigma-se 0.020 --upper-prob 0.25\n  e:\\coda\\.venv\\Scripts\\python.exe src/whorl_mv2d_v7.py cv --split grp --tag mv2d_geo_fi --epochs 50 --steps 25 --bs 8 --seeds 3 --seed0 10 --se-weight 0.25 --sigma-fi 0.022 --sigma-se 0.020 --upper-prob 0.25\n'

os.environ['PYTHONWARNINGS'] = 'ignore'

torch.backends.cudnn.benchmark = False

def load_geo_mv_trees(split: str, refs=None):
    """Load geodesic-pruned multi-view tensors without 1D geo_prof shortcut."""
    trees = {}
    for f in sorted((ROOT / 'cache_mv_v18' / split).glob('*.npz')):
        tid = f.stem
        if SD.source_of(tid) not in ('FI', 'SE'):
            continue
        d = np.load(f)
        Z = np.sort(refs.get(tid, np.zeros(0))) if refs is not None else np.zeros(0)
        trees[tid] = dict(mv=d['mv'], zb=d['zb'].astype(np.float32), H=float(d['H']), Z=Z.astype(np.float32))
    return trees

@torch.no_grad()
def predict_mv2d_v7(net, tree, mu, sd, dev):
    """Batched 2x flip TTA over 3 vertical scale factors (0.96, 1.00, 1.04)."""
    net.eval()
    raw = tree['mv'].astype(np.float32)
    normed = (raw - mu[None, :, None, None]) / sd[None, :, None, None]
    x_seq = torch.from_numpy(np.transpose(normed, (2, 0, 1, 3))).to(dev)
    p_seq = torch.from_numpy(pos1d_capped_mv6(tree['zb'], tree['H'])).unsqueeze(0).to(dev)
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
            V, C, U = (x_seq.shape[1], x_seq.shape[2], x_seq.shape[3])
            xf = x_seq.permute(1, 2, 3, 0).reshape(1, V * C * U, L)
            xs = F.interpolate(xf, size=Ls, mode='linear', align_corners=False).reshape(1, V, C, U, Ls).permute(0, 4, 1, 2, 3)
            ps = F.interpolate(p_seq, size=Ls, mode='linear', align_corners=False).clone()
            ps[:, 1, :] = torch.clamp(ps[:, 1, :] * sf, 0.35, 4.0)
            ps[:, 2, :] = torch.clamp(ps[:, 2, :] * sf, 0.1, 1.5)
        pad = (4 - Ls % 4) % 4
        x_in = F.pad(xs, (0, 0, 0, 0, 0, 0, 0, pad)) if pad else xs
        p_in = F.pad(ps, (0, pad)) if pad else ps
        xb_pair = torch.cat([x_in, torch.flip(x_in, dims=(-1,))], dim=0).bfloat16()
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            lg, dz = net(xb_pair, p_in.expand(2, -1, -1))
            pr = torch.sigmoid(lg)[:, :Ls].mean(dim=0, keepdim=True)
            dz_m = (dz[:, :Ls] / sf).mean(dim=0, keepdim=True)
        if Ls != L:
            pr = F.interpolate(pr.unsqueeze(1), size=L, mode='linear', align_corners=False).squeeze(1)
            dz_m = F.interpolate(dz_m.unsqueeze(1), size=L, mode='linear', align_corners=False).squeeze(1)
        acc_p += pr[0].float().cpu().numpy() * 2.0
        acc_dz += dz_m[0].float().cpu().numpy() * 2.0
        n_tta += 2
    return ((acc_p / n_tta).astype(np.float32), (acc_dz / n_tta).astype(np.float32))

def main_mv7():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['cv'])
    ap.add_argument('--split', choices=['5f', 'grp'], default='5f')
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--steps', type=int, default=25)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--seed0', type=int, default=10)
    ap.add_argument('--se-weight', type=float, default=0.25)
    ap.add_argument('--sigma-fi', type=float, default=0.022)
    ap.add_argument('--sigma-se', type=float, default=0.02)
    ap.add_argument('--upper-prob', type=float, default=0.25)
    ap.add_argument('--save-test', action='store_true')
    ap.add_argument('--tag', default='mv2d_geo_fi')
    a = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    (ROOT / 'preds').mkdir(exist_ok=True)
    t0 = time.time()
    b = pd.read_csv(DATA / 'train' / 'branch_references.csv')
    b['TreeID'] = b['TreeID'].astype(str)
    refs = {k: g['Z'].values for k, g in b.groupby('TreeID')}
    trees = load_geo_mv_trees('train', refs)
    ids = sorted(trees)
    mu, sd = MV3.compute_norm_stats(trees, ids)
    if a.split == '5f':
        fold = E.grids()['fold']
        folds_map = {f: [i for i in ids if fold[i] == f] for f in range(5)}
    else:
        folds_map = MV3.paired_grp_splits(ids)
    test_trees = load_geo_mv_trees('test') if a.save_test else None
    te_ids_all = sorted(test_trees) if test_trees is not None else []
    ps_te = {i: np.zeros(len(test_trees[i]['zb']), dtype=np.float64) for i in te_ids_all} if test_trees is not None else None
    dz_te = {i: np.zeros(len(test_trees[i]['zb']), dtype=np.float64) for i in te_ids_all} if test_trees is not None else None
    n_te_models = len(folds_map) * a.seeds
    oof = {}
    oof_dz = {}
    for f_k, te_ids in sorted(folds_map.items()):
        te_set = set(te_ids)
        tr_ids = [i for i in ids if i not in te_set]
        gdata = prepare_gpu_mv6(trees, tr_ids, mu, sd, a.sigma_fi, a.sigma_se, dev)
        ps = {i: np.zeros(len(trees[i]['zb']), dtype=np.float32) for i in te_ids}
        dzs = {i: np.zeros(len(trees[i]['zb']), dtype=np.float32) for i in te_ids}
        for s in range(a.seed0, a.seed0 + a.seeds):
            net = train_mv2d_v6(gdata, a.epochs, dev, seed=s + 100 * f_k, steps_per_epoch=a.steps, bs=a.bs, se_weight=a.se_weight, upper_prob=a.upper_prob)
            for i in te_ids:
                p_i, d_i = predict_mv2d_v7(net, trees[i], mu, sd, dev)
                ps[i] += p_i / a.seeds
                dzs[i] += d_i / a.seeds
            if ps_te is not None:
                for i in te_ids_all:
                    p_t, d_t = predict_mv2d_v7(net, test_trees[i], mu, sd, dev)
                    ps_te[i] += p_t / n_te_models
                    dz_te[i] += d_t / n_te_models
        del gdata
        torch.cuda.empty_cache()
        oof.update(ps)
        oof_dz.update(dzs)
        print(f'[{a.tag}] {a.split} fold {f_k + 1}/{len(folds_map)} ({len(te_ids)} te) {time.time() - t0:.1f}s', flush=True)
    suf = '_grp' if a.split == 'grp' and (not a.tag.endswith('_grp')) else ''
    out_p = ROOT / 'preds' / f'oof_{a.tag}{suf}.npz'
    out_dz = ROOT / 'preds' / f'oof_dz_{a.tag}{suf}.npz'
    np.savez_compressed(out_p, **{k: v.astype(np.float32) for k, v in oof.items()})
    np.savez_compressed(out_dz, **{k: v.astype(np.float32) for k, v in oof_dz.items()})
    print(f'Saved {out_p} & {out_dz} ({len(oof)} trees) in {time.time() - t0:.1f}s', flush=True)
    MV3.eval_solo_and_bias(oof, trees, refs)
    _eval_mae_and_dz(oof, oof_dz, trees, refs)
    if ps_te is not None:
        te_p = ROOT / 'preds' / f'test_heat_{a.tag}.npz'
        te_dz = ROOT / 'preds' / f'test_dz_{a.tag}.npz'
        np.savez_compressed(te_p, **{k: v.astype(np.float32) for k, v in ps_te.items()})
        np.savez_compressed(te_dz, **{k: v.astype(np.float32) for k, v in dz_te.items()})
        print(f'Saved 5-fold bagged {te_p} & {te_dz} ({len(ps_te)} trees) in {time.time() - t0:.1f}s', flush=True)

MV5 = SimpleNamespace(CROP=CROP_mv5, batches_gpu_mv5=batches_gpu_mv5, main=main_mv5, pos1d_capped=pos1d_capped_mv5, predict_mv2d_v5=predict_mv2d_v5, prepare_gpu_mv5=prepare_gpu_mv5, train_mv2d_v5=train_mv2d_v5)
MV6 = SimpleNamespace(CROP=CROP_mv6, MV2DAttachNet=MV2DAttachNet, Res1D=Res1D, Res2DLight=Res2DLight, _eval_mae_and_dz=_eval_mae_and_dz, batches_gpu_mv6=batches_gpu_mv6, load_mv4_trees=load_mv4_trees, main=main_mv6, pos1d_capped=pos1d_capped_mv6, predict_mv2d_v6=predict_mv2d_v6, prepare_gpu_mv6=prepare_gpu_mv6, train_mv2d_v6=train_mv2d_v6)
MV7 = SimpleNamespace(load_geo_mv_trees=load_geo_mv_trees, main=main_mv7, predict_mv2d_v7=predict_mv2d_v7)

if __name__ == "__main__":
    if "--stage" not in sys.argv and ("-h" in sys.argv or "--help" in sys.argv):
        print("usage:", Path(sys.argv[0]).name, "--stage {v5,v6,v7} [stage args...]")
        raise SystemExit(0)
    _ap = argparse.ArgumentParser(add_help=False)
    _ap.add_argument("--stage", choices=["v5", "v6", "v7"], required=True)
    _a, _rest = _ap.parse_known_args()
    sys.argv = [sys.argv[0], *_rest]
    if _a.stage == "v5":
        main_mv5()
    elif _a.stage == "v6":
        main_mv6()
    elif _a.stage == "v7":
        main_mv7()
