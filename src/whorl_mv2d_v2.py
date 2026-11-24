"""Phase 2.2: GPU-Preloaded Multi-View 2D v2 (V=8 angles + Intensity/Penetration + Dual Peak/±5cm Hit Heads).

Preloads (N, 8, C, Lmax, 48) float16 tensors directly onto RTX GPU, trains MV2DNetV2 with
L*R branch symmetry, view pooling, 1D ResUNet-BiGRU, and dual heads:
  - Primary head: Gaussian peak heatmap (sigma = 3 cm)
  - Auxiliary head: exact +-5 cm hit probability (BCE on min|z - z_true| <= 0.05)

Saves preds/{oof,test_heat}_<tag>.npz AND preds/{oof,test_heat}_<tag>_hit.npz.
Usage:
  python src/whorl_mv2d_v2.py cv  --sources no  --split 5f  --epochs 55 --steps 20 --bs 8 --seeds 3 --tag mv2d_no2
  python src/whorl_mv2d_v2.py cv  --sources no  --split grp --epochs 55 --steps 20 --bs 8 --seeds 3 --tag mv2d_no2_lopo
  python src/whorl_mv2d_v2.py fit --sources no  --epochs 55 --steps 20 --bs 8 --seeds 3 --tag mv2d_no2
  python src/whorl_mv2d_v2.py cv  --sources tls --split 5f  --epochs 60 --steps 25 --bs 8 --seeds 3 --tag mv2d_tls2
  python src/whorl_mv2d_v2.py fit --sources tls --epochs 60 --steps 25 --bs 8 --seeds 3 --tag mv2d_tls2
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
import eval_stem_v7 as EV7
import stem_diam as SD
import whorl_cnn as W

SIGMA = 0.03
TOL_HIT = 0.052
CROP = 640


def source_match(tid: str, spec: str) -> bool:
    s = SD.source_of(tid)
    if spec == "all":
        return True
    if spec == "tls":
        return s in ("FI", "SE")
    return s.lower() == spec.lower()


def load_mv2d_v2(split: str, sources: str, refs=None, cache_dir: str = "cache_mv2d_v2"):
    trees = {}
    for p in sorted((ROOT / cache_dir / split).glob("*.npz")):
        tid = p.stem
        if not source_match(tid, sources):
            continue
        d = np.load(p)
        zb = d["zb"].astype(np.float32)
        H = float(d["H"])
        mv = d["mv"].astype(np.float16)
        item = dict(zb=zb, mv=mv, H=H)
        if refs is not None:
            Z = refs.get(tid, np.zeros(0, dtype=np.float32))
            item["Z"] = np.sort(Z).astype(np.float32)
        trees[tid] = item
    return trees


class Res2DLight(nn.Module):
    def __init__(self, c, k=(5, 3), d=(1, 1)):
        super().__init__()
        p0, p1 = d[0] * (k[0] // 2), d[1] * (k[1] // 2)
        self.c1 = nn.Conv2d(c, c, k, padding=(p0, p1), dilation=d)
        self.n1 = nn.GroupNorm(4, c)

    def forward(self, x):
        return F.gelu(x + self.n1(self.c1(x)))


class Res1D(nn.Module):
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

    def __init__(self, c_mv: int, w: int = 56, drop: float = 0.12):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(c_mv, 16, (5, 3), padding=(2, 1)),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            Res2DLight(16, (5, 3), (1, 1)),
        )
        self.dn1 = nn.Sequential(nn.Conv2d(16, 24, (3, 4), stride=(1, 2), padding=(1, 1)), nn.GroupNorm(4, 24), nn.GELU())
        self.s2 = Res2DLight(24, (5, 3), (2, 1))
        self.dn2 = nn.Sequential(nn.Conv2d(24, 32, (3, 4), stride=(1, 2), padding=(1, 1)), nn.GroupNorm(4, 32), nn.GELU())
        self.dn3 = nn.Sequential(nn.Conv2d(32, 32, (3, 4), stride=(1, 2), padding=(1, 1)), nn.GroupNorm(4, 32), nn.GELU())

        self.view_proj = nn.Sequential(nn.Conv1d(32 * 4, 48, 1), nn.GroupNorm(8, 48), nn.GELU())
        self.fuse = nn.Sequential(nn.Conv1d(48 * 2 + 3, w, 3, padding=1), nn.GroupNorm(8, w), nn.GELU())

        self.blocks = nn.Sequential(*[Res1D(w, d, drop) for d in (1, 2, 4, 8, 16, 1, 2, 4)])
        self.d1 = nn.Conv1d(w, w, 4, stride=2, padding=1)
        self.b1 = nn.Sequential(Res1D(w, 1, drop), Res1D(w, 2, drop))
        self.d2 = nn.Conv1d(w, w, 4, stride=2, padding=1)
        self.b2 = nn.Sequential(Res1D(w, 1, drop), Res1D(w, 2, drop), Res1D(w, 4, drop))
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
        x = self.dn3(self.dn2(x))  # (B*V, 32, L, 6)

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
            u2 = F.interpolate(u2, size=s1.shape[-1], mode="linear", align_corners=False)
        u2 = F.gelu(self.m2(torch.cat([u2, s1], dim=1)))
        u1 = self.u1(u2)
        if u1.shape[-1] != h.shape[-1]:
            u1 = F.interpolate(u1, size=h.shape[-1], mode="linear", align_corners=False)
        h = h + F.gelu(self.m1(torch.cat([u1, h], dim=1)))
        g, _ = self.gru(h.transpose(1, 2))
        h = F.gelu(h + self.gn(g.transpose(1, 2)))
        return self.out_peak(h).squeeze(1), self.out_hit(h).squeeze(1)


def compute_norm_stats(trees, ids):
    c = trees[ids[0]]["mv"].shape[1]
    s1 = np.zeros(c, dtype=np.float64)
    s2 = np.zeros(c, dtype=np.float64)
    n = 0
    for tid in ids:
        arr = trees[tid]["mv"].astype(np.float64)
        s1 += arr.sum(axis=(0, 2, 3))
        s2 += (arr * arr).sum(axis=(0, 2, 3))
        n += arr.shape[0] * arr.shape[2] * arr.shape[3]
    mu = (s1 / max(n, 1)).astype(np.float32)
    sd = np.sqrt(np.maximum(s2 / max(n, 1) - mu * mu, 1e-6)).astype(np.float32)
    return mu, sd


def _pos1d(zb, H):
    return np.stack([
        zb / max(H, 1.0),
        np.clip(H - zb, 0.0, 40.0) / 10.0,
        np.full_like(zb, H / 25.0),
    ], axis=0).astype(np.float32)


def prepare_gpu_mv2d(trees, ids, mu, sd, dev):
    N = len(ids)
    V = trees[ids[0]]["mv"].shape[0]
    C = len(mu)
    lens_np = np.array([len(trees[i]["zb"]) for i in ids], dtype=np.int64)
    Lmax = max(int(lens_np.max()), CROP)
    # Store as (N, Lmax, V, C, 48) so time-step gather MV_t[b_idx, i0] is contiguous!
    MV_pad = np.zeros((N, Lmax, V, C, 48), dtype=np.float16)
    P_pad = np.zeros((N, Lmax, 3), dtype=np.float32)
    z0_np = np.zeros(N, dtype=np.float32)
    top_np = np.zeros(N, dtype=np.float32)
    max_z = max((len(trees[i]["Z"]) for i in ids), default=1)
    max_z = max(max_z, 1)
    Z_pad = np.full((N, max_z), 1e6, dtype=np.float32)
    binw = float(trees[ids[0]]["zb"][1] - trees[ids[0]]["zb"][0])
    mu_r = mu[None, :, None, None]
    sd_r = sd[None, :, None, None]
    for k, tid in enumerate(ids):
        t = trees[tid]
        n = len(t["zb"])
        normed = ((t["mv"].astype(np.float32) - mu_r) / sd_r).astype(np.float16)  # (V, C, n, 48)
        MV_pad[k, :n] = np.transpose(normed, (2, 0, 1, 3))
        P_pad[k, :n] = _pos1d(t["zb"], t["H"]).T
        z0_np[k] = float(t["zb"][0])
        top_np[k] = float(t["Z"].max()) if len(t["Z"]) else float(t["zb"][-1])
        if len(t["Z"]):
            Z_pad[k, :len(t["Z"])] = t["Z"]
    return dict(
        MV=torch.from_numpy(MV_pad).to(dev),
        P=torch.from_numpy(P_pad).to(dev),
        lens=torch.from_numpy(lens_np).to(dev),
        Z=torch.from_numpy(Z_pad).to(dev),
        z0=torch.from_numpy(z0_np).to(dev),
        top=torch.from_numpy(top_np).to(dev),
        binw=binw, Lmax=Lmax, N=N, V=V, C=C,
    )


@torch.no_grad()
def batches_gpu_mv2d(gdata, bs, stretch, dev):
    N, V, C, Lmax = gdata["N"], gdata["V"], gdata["C"], gdata["Lmax"]
    lens = gdata["lens"]
    idx = torch.randint(0, N, (bs,), device=dev)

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
    w_ = (u_c - i0.float())

    MV_t = gdata["MV"]
    b_idx = idx[:, None]
    mv_0 = MV_t[b_idx, i0].bfloat16()  # (bs, CROP, V, C, 48) contiguous!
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

    P_t = gdata["P"]
    p_0 = P_t[b_idx, i0]
    p_1 = P_t[b_idx, i1]
    pos_b = (p_0 * (1.0 - w_[:, :, None]) + p_1 * w_[:, :, None]) * valid[:, :, None]
    pos_b = pos_b.permute(0, 2, 1).contiguous()

    binw = gdata["binw"]
    zc = (gdata["Z"][idx] - gdata["z0"][idx, None]) / binw
    jz = (zc - s0[:, None]) * f[:, None]
    jj = ar.unsqueeze(-1)
    d_bins = torch.abs(jj - jz[:, None, :]) * binw / f[:, None, None]
    d_min = d_bins.amin(dim=2)
    y_peak = torch.exp(-0.5 * (d_min / SIGMA) ** 2) * valid
    y_hit = (d_min <= TOL_HIT).float() * valid
    # Mask hit loss above annotated top (where scorer ignores predictions)
    z_world = gdata["z0"][idx, None] + u_c * binw
    hit_mask = valid * (z_world <= (gdata["top"][idx, None] + TOL_HIT)).float()

    mv_b = mv_b * (1.0 + 0.05 * torch.randn(bs, 1, C, 1, 1, device=dev, dtype=mv_b.dtype))
    return mv_b, pos_b, y_peak, y_hit, hit_mask


def train_mv2d(gdata_tr, epochs, steps, bs, dev, seed=0, width=64, ema_d=0.995):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    c_mv = gdata_tr["C"]
    net = MV2DNetV2(c_mv=c_mv, w=width, drop=0.12).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.5e-3, total_steps=epochs * steps)
    ema = [p.detach().clone() for p in net.parameters()] if ema_d > 0 else None
    use_amp = dev.type == "cuda"
    step = 0

    for _ in range(epochs):
        net.train()
        for _ in range(steps):
            mv_b, pos_b, y_pk, y_ht, h_mask = batches_gpu_mv2d(gdata_tr, bs=bs, stretch=0.08, dev=dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                l_pk, l_ht = net(mv_b, pos_b)
            w_pk = 1.0 + 4.0 * (y_pk > 0.3).float()
            loss_pk = (F.binary_cross_entropy_with_logits(l_pk.float(), y_pk, reduction="none") * w_pk).mean()
            loss_ht = (F.binary_cross_entropy_with_logits(l_ht.float(), y_ht, reduction="none") * h_mask).sum() / h_mask.sum().clamp(min=1.0)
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
def predict_mv2d(net, t, mu, sd, dev, tta=(0.96, 1.0, 1.04)):
    net.eval()
    mv0 = ((t["mv"].astype(np.float32) - mu[None, :, None, None]) / sd[None, :, None, None]).astype(np.float32)
    zb0 = t["zb"]
    H = t["H"]
    n = len(zb0)
    use_amp = dev.type == "cuda"
    out_pk = np.zeros(n, dtype=np.float64)
    out_ht = np.zeros(n, dtype=np.float64)

    for f in tta:
        if abs(f - 1.0) < 1e-6:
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

        pad = (4 - (m % 4)) % 4
        if pad:
            mv_s = np.pad(mv_s, ((0, 0), (0, 0), (0, pad), (0, 0)), mode="edge").astype(np.float32)
            p1d = _pos1d(np.pad(zb_s, (0, pad), mode="edge"), H).astype(np.float32)
        else:
            p1d = _pos1d(zb_s, H).astype(np.float32)

        x_mv = torch.from_numpy(np.ascontiguousarray(mv_s[None].astype(np.float32))).to(dev)
        x_p = torch.from_numpy(np.ascontiguousarray(p1d[None].astype(np.float32))).to(dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            lp1, lh1 = net(x_mv, x_p)
            lp2, lh2 = net(torch.flip(x_mv, dims=[-1]), x_p)
            pr_pk = 0.5 * (torch.sigmoid(lp1.float()) + torch.sigmoid(lp2.float()))
            pr_ht = 0.5 * (torch.sigmoid(lh1.float()) + torch.sigmoid(lh2.float()))
        pk_np = pr_pk.cpu().numpy()[0][:m]
        ht_np = pr_ht.cpu().numpy()[0][:m]

        if abs(f - 1.0) < 1e-6:
            out_pk += pk_np / len(tta)
            out_ht += ht_np / len(tta)
        else:
            out_pk += np.interp(np.arange(n) * f, np.arange(m), pk_np) / len(tta)
            out_ht += np.interp(np.arange(n) * f, np.arange(m), ht_np) / len(tta)

    return out_pk.astype(np.float32), out_ht.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cv", "fit"])
    ap.add_argument("--sources", default="tls", choices=["tls", "no", "all"])
    ap.add_argument("--split", default="5f", choices=["5f", "grp"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--steps", type=int, default=22)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--width", type=int, default=56)
    ap.add_argument("--tag", default="mv2d_tls2")
    ap.add_argument("--cache", default="cache_mv2d_v2")
    ap.add_argument("--labels", default=str(DATA / "train/branch_references.csv"))
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    b = pd.read_csv(a.labels)
    b["TreeID"] = b.TreeID.astype(str)
    refs = {k: g.Z.values for k, g in b.groupby("TreeID")}
    src_map = dict(zip(b.TreeID, b.source))

    trees = load_mv2d_v2("train", a.sources, refs=refs, cache_dir=a.cache)
    ids = sorted(trees)
    mu, sd = compute_norm_stats(trees, ids)
    print(f"MV2Dv2 [{a.mode}] sources={a.sources} split={a.split} n={len(ids)} C={len(mu)} dev={dev} tag={a.tag}", flush=True)

    (ROOT / "preds").mkdir(exist_ok=True)
    if a.mode == "cv":
        fold = W.folds_for(ids, src_map) if a.split == "5f" else {t: EV7.group_of(t) for t in ids}
        splits = sorted(set(fold.values()))
        oof_pk, oof_ht = {}, {}
        t0 = time.time()
        for sv in splits:
            tr = [i for i in ids if fold[i] != sv]
            te = [i for i in ids if fold[i] == sv]
            gdata_tr = prepare_gpu_mv2d(trees, tr, mu, sd, dev)
            ps_pk = {i: np.zeros(len(trees[i]["zb"]), dtype=np.float64) for i in te}
            ps_ht = {i: np.zeros(len(trees[i]["zb"]), dtype=np.float64) for i in te}
            for s in range(a.seeds):
                net = train_mv2d(gdata_tr, a.epochs, a.steps, a.bs, dev, seed=s, width=a.width)
                for i in te:
                    pk, ht = predict_mv2d(net, trees[i], mu, sd, dev)
                    ps_pk[i] += pk / a.seeds
                    ps_ht[i] += ht / a.seeds
                del net
            del gdata_tr
            torch.cuda.empty_cache()
            for i in te:
                oof_pk[i] = ps_pk[i].astype(np.float32)
                oof_ht[i] = ps_ht[i].astype(np.float32)
            print(f"  split {sv} done in {time.time()-t0:.1f}s", flush=True)

        np.savez_compressed(ROOT / "preds" / f"oof_{a.tag}.npz", **oof_pk)
        np.savez_compressed(ROOT / "preds" / f"oof_{a.tag}_hit.npz", **oof_ht)
        dists = (6, 8, 10, 12, 14)
        best = None
        for thr in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45):
            for dist in dists:
                r = W.evaluate(oof_pk, trees, thr, dist)["all"]
                if best is None or r["F1"] > best[0]["F1"]:
                    best = (r, thr, dist)
        r, thr, dist = best
        bys = W.evaluate(oof_pk, trees, thr, dist, by=lambda t: src_map[t])
        per_best = {}
        for s_nm in sorted({src_map[t] for t in ids}):
            sub_ids = [t for t in ids if src_map[t] == s_nm]
            sub_oof = {t: oof_pk[t] for t in sub_ids}
            sb = None
            for th in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45):
                for di in dists:
                    rr = W.evaluate(sub_oof, trees, th, di)["all"]
                    if sb is None or rr["F1"] > sb[0]["F1"]:
                        sb = (rr, th, di)
            per_best[s_nm] = f"F1={sb[0]['F1']:.4f}(t={sb[1]},d={sb[2]})"
        print(f"OOF {a.tag}: all F1={r['F1']:.4f} (thr={thr},dist={dist}) | by_src={ {k: round(v['F1'],4) for k, v in bys.items()} } | per_src={per_best}", flush=True)
    else:
        test = load_mv2d_v2("test", a.sources, cache_dir=a.cache)
        gdata_tr = prepare_gpu_mv2d(trees, ids, mu, sd, dev)
        ps_pk = {i: np.zeros(len(test[i]["zb"]), dtype=np.float64) for i in test}
        ps_ht = {i: np.zeros(len(test[i]["zb"]), dtype=np.float64) for i in test}
        t0 = time.time()
        for s in range(a.seeds):
            net = train_mv2d(gdata_tr, a.epochs, a.steps, a.bs, dev, seed=s, width=a.width)
            for i in test:
                pk, ht = predict_mv2d(net, test[i], mu, sd, dev)
                ps_pk[i] += pk / a.seeds
                ps_ht[i] += ht / a.seeds
            del net
        np.savez_compressed(ROOT / "preds" / f"test_heat_{a.tag}.npz", **{k: v.astype(np.float32) for k, v in ps_pk.items()})
        np.savez_compressed(ROOT / "preds" / f"test_heat_{a.tag}_hit.npz", **{k: v.astype(np.float32) for k, v in ps_ht.items()})
        print(f"Saved test_heat_{a.tag}{{,_hit}}.npz ({len(ps_pk)} trees) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
