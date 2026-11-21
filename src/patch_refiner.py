r"""Raw .laz 2D (dz, rho) branch-ray PatchLocNet (sub-cm dz) & PatchClsNet + TLS-LR + Heatmap Encoder.

Docker-safe GPU footprint: batch_size=128, bfloat16 AMP, <500 MB VRAM total.
Strictly evaluates every model/blend on:
  - 5-fold Tree-CV (W.folds_for over all 189 trees)
  - FI 6-Plot Leave-One-Plot-Out (LOPO) CV (plots 1,2,3,4,6,7)
  - SE 5-Site Leave-One-Site-Out (LOSO) CV (center, edge, north, road, west)

Usage:
  e:\coda\.venv\Scripts\python.exe src/patch_refiner.py [--seeds 3] [--bs 128]
"""
import argparse, itertools, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
import eval_v2 as V
import evalcv as E
import final_v2 as Fv2
import score_v2 as S
from ensemble import src_of

DZ_STEP = 0.0075
CROP_LEN = 41
HALF_CROP = 20
CENTER_BIN = 32
SITES = ("center", "edge", "north", "road", "west")
FI_PLOTS = (1, 2, 3, 4, 6, 7)
TLS_LR_COLS = list(range(17))   # first 17 columns of SCALAR_COLS match exact TLS-LR features


class Res2d(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.n1 = nn.GroupNorm(8, ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.n2 = nn.GroupNorm(8, ch)

    def forward(self, x):
        h = F.gelu(self.n1(self.c1(x)))
        return F.gelu(x + self.n2(self.c2(h)))


class Res1d(nn.Module):
    def __init__(self, ch, k=5, drop=0.1):
        super().__init__()
        self.c1 = nn.Conv1d(ch, ch, k, padding=k // 2)
        self.n1 = nn.GroupNorm(8, ch)
        self.c2 = nn.Conv1d(ch, ch, k, padding=k // 2)
        self.n2 = nn.GroupNorm(8, ch)
        self.drop = nn.Dropout1d(drop) if drop > 0 else nn.Identity()

    def forward(self, x):
        h = self.drop(F.gelu(self.n1(self.c1(x))))
        return F.gelu(x + self.n2(self.c2(h)))


class Backbone2d(nn.Module):
    """2-D (dz, rho) branch-ray feature extractor: (B, 6, 41, 18) -> (B, 64, 41)."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(6, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.GELU())
        self.b1 = Res2d(32)
        self.b2 = Res2d(32)
        self.b3 = Res2d(32)
        self.pool = nn.AvgPool2d((1, 2))

    def forward(self, p):
        h = self.b1(self.stem(p))          # (B, 32, 41, 18)
        h = self.pool(h)                    # (B, 32, 41, 9)
        h = self.pool(self.b2(h))           # (B, 32, 41, 4)
        h = self.b3(h)                      # (B, 32, 41, 4)
        return torch.cat([h.mean(-1), h.amax(-1)], dim=1)   # (B, 64, 41)


class PatchLocNet(nn.Module):
    """Equivariant soft-argmax 1-D sub-cm offset predictor over [-15..+15 cm]."""
    def __init__(self):
        super().__init__()
        self.bb = Backbone2d()
        self.in1d = nn.Sequential(nn.Conv1d(64 + 8 + 2, 64, 1), nn.GroupNorm(8, 64), nn.GELU())
        self.blocks = nn.Sequential(Res1d(64, 5, 0.10), Res1d(64, 5, 0.10), Res1d(64, 5, 0.10))
        self.head = nn.Conv1d(64, 1, 1)
        dz_g = (torch.arange(CROP_LEN, dtype=torch.float32) - HALF_CROP) * DZ_STEP
        self.register_buffer("dz_grid", dz_g[None, :])

    def forward(self, p, hp, sc2):
        # p: (B, 6, 41, 18), hp: (B, 8, 41), sc2: (B, 2) [r_bark_norm, is_se]
        f2 = self.bb(p)
        sc_b = sc2[:, :, None].expand(-1, -1, CROP_LEN)
        h = self.in1d(torch.cat([f2, hp, sc_b], dim=1))
        h = self.blocks(h)
        logits = self.head(h).squeeze(1)     # (B, 41)
        probs = F.softmax(logits, dim=1)
        dz_hat = (probs * self.dz_grid).sum(dim=1)
        return dz_hat, logits


class PatchClsNet(nn.Module):
    """Raw 2-D (dz, rho) branch-ray + scalar meta whorl classifier."""
    def __init__(self, n_scalars):
        super().__init__()
        self.bb = Backbone2d()
        self.in1d = nn.Sequential(nn.Conv1d(64 + 8 + 2, 64, 1), nn.GroupNorm(8, 64), nn.GELU())
        self.blocks = nn.Sequential(Res1d(64, 5, 0.15), Res1d(64, 5, 0.15))
        self.attn_w = nn.Conv1d(64, 1, 1)
        # center mean (64) + center max (64) + attn pool (64) + scalars
        self.mlp = nn.Sequential(
            nn.Linear(192 + n_scalars, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(96, 48),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(48, 1),
        )

    def forward(self, p, hp, sc2, sc_all):
        f2 = self.bb(p)
        sc_b = sc2[:, :, None].expand(-1, -1, CROP_LEN)
        h = self.blocks(self.in1d(torch.cat([f2, hp, sc_b], dim=1)))   # (B, 64, 41)
        c_band = h[:, :, 17:24]                                         # +-2.25 cm core
        c_mean = c_band.mean(-1)
        c_max = c_band.amax(-1)
        aw = F.softmax(self.attn_w(h), dim=-1)                          # (B, 1, 41)
        a_pool = (h * aw).sum(-1)
        feat = torch.cat([c_mean, c_max, a_pool, sc_all], dim=1)
        return self.mlp(feat).squeeze(1)


def _crop_batch(P_dev, H_dev, idx, shifts):
    """Vectorized crop of 41-bin windows from 65-bin buffers on GPU: shifts in integer bins."""
    # P_dev: (N, 6, 65, 18), H_dev: (N, 8, 65), idx: (B,), shifts: (B,)
    B = idx.shape[0]
    starts = (CENTER_BIN - HALF_CROP) + shifts                           # (B,)
    pos = starts[:, None] + torch.arange(CROP_LEN, device=P_dev.device)[None, :]  # (B, 41)
    p_b = P_dev[idx].float()                                            # (B, 6, 65, 18)
    h_b = H_dev[idx].float()                                            # (B, 8, 65)
    p_crop = torch.gather(p_b, 2, pos[:, None, :, None].expand(B, 6, CROP_LEN, 18))
    h_crop = torch.gather(h_b, 2, pos[:, None, :].expand(B, 8, CROP_LEN))
    return p_crop, h_crop


def train_eval_loc(P_dev, H_dev, sc2_norm, d_gt_dev, is_se_dev, tr_mask_np, te_idx_np, te_all_dev, epochs=40, bs=128, seeds=3, lr=2e-3):
    dev = P_dev.device
    tr_idx_np = np.flatnonzero(tr_mask_np)
    tr_idx_dev = torch.from_numpy(tr_idx_np).to(dev)
    te_idx_dev = torch.from_numpy(te_idx_np).to(dev)
    n_tr = len(tr_idx_np)
    steps_per_ep = max(25, (n_tr + bs - 1) // bs)

    dz_g = ((torch.arange(CROP_LEN, device=dev, dtype=torch.float32) - HALF_CROP) * DZ_STEP)[None, :]
    tta_shifts = (-4, -2, 0, 2, 4)

    def _predict_set(net, q_idx_dev):
        net.eval()
        out = torch.zeros(len(q_idx_dev), device=dev)
        with torch.no_grad():
            for st in range(0, len(q_idx_dev), 256):
                qi = q_idx_dev[st:st + 256]
                acc = torch.zeros(len(qi), device=dev)
                for sb in tta_shifts:
                    sh = torch.full((len(qi),), sb, device=dev, dtype=torch.long)
                    pc, hc = _crop_batch(P_dev, H_dev, qi, sh)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                        dz_h, _ = net(pc, hc, sc2_norm[qi])
                    acc += dz_h.float() + (sb * DZ_STEP)
                out[st:st + 256] = acc / len(tta_shifts)
        return out.cpu().numpy()

    pred_te = np.zeros(len(te_idx_np), dtype=np.float64)
    pred_tr_oof_ref = np.zeros(len(te_all_dev), dtype=np.float64)

    for s in range(seeds):
        torch.manual_seed(100 + s)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(100 + s)
        net = PatchLocNet().to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per_ep)

        for _ in range(epochs):
            net.train()
            for _ in range(steps_per_ep):
                r = torch.randint(0, n_tr, (bs,), device=dev)
                bi = tr_idx_dev[r]
                sh = torch.randint(-8, 9, (bs,), device=dev)
                delta = sh.float() * DZ_STEP
                dz_tgt = d_gt_dev[bi] - delta
                ok = (torch.abs(dz_tgt) <= 0.13).float()
                sw = torch.where(is_se_dev[bi] == 1, 2.0, 1.0) * ok
                pc, hc = _crop_batch(P_dev, H_dev, bi, sh)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    dz_h, logits = net(pc, hc, sc2_norm[bi])
                l1 = F.smooth_l1_loss(dz_h.float(), dz_tgt, beta=0.015, reduction="none")
                gt_g = torch.exp(-0.5 * ((dz_g - dz_tgt[:, None]) / 0.015) ** 2)
                gt_g = gt_g / gt_g.sum(dim=1, keepdim=True).clamp_min(1e-9)
                kl = F.kl_div(F.log_softmax(logits.float(), dim=1), gt_g, reduction="none").sum(dim=1)
                loss = ((l1 + 0.25 * kl) * sw).sum() / sw.sum().clamp_min(1.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                sched.step()

        pred_te += _predict_set(net, te_idx_dev) / seeds
        if len(te_all_dev):
            pred_tr_oof_ref += _predict_set(net, te_all_dev) / seeds
    return pred_te.astype(np.float32), pred_tr_oof_ref.astype(np.float32)


def train_eval_cls(P_dev, H_dev, sc2_norm, sc_all_norm, y_dev, is_se_dev, center_shift_dev, tr_idx_np, te_idx_np, epochs=30, bs=128, seeds=3, lr=1.5e-3):
    dev = P_dev.device
    tr_idx_dev = torch.from_numpy(tr_idx_np).to(dev)
    te_idx_dev = torch.from_numpy(te_idx_np).to(dev)
    n_tr = len(tr_idx_np)
    steps_per_ep = max(30, (n_tr + bs - 1) // bs)
    n_sc = sc_all_norm.shape[1]

    def _predict_set(net, q_idx_dev):
        net.eval()
        out = torch.zeros(len(q_idx_dev), device=dev)
        with torch.no_grad():
            for st in range(0, len(q_idx_dev), 256):
                qi = q_idx_dev[st:st + 256]
                sh = center_shift_dev[qi]
                pc, hc = _crop_batch(P_dev, H_dev, qi, sh)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    logits = net(pc, hc, sc2_norm[qi], sc_all_norm[qi])
                out[st:st + 256] = torch.sigmoid(logits.float())
        return out.cpu().numpy()

    pred_te = np.zeros(len(te_idx_np), dtype=np.float64)
    for s in range(seeds):
        torch.manual_seed(500 + s)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(500 + s)
        net = PatchClsNet(n_sc).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-3)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per_ep)

        for _ in range(epochs):
            net.train()
            for _ in range(steps_per_ep):
                r = torch.randint(0, n_tr, (bs,), device=dev)
                bi = tr_idx_dev[r]
                jitter = torch.randint(-1, 2, (bs,), device=dev)
                sh = torch.clamp(center_shift_dev[bi] + jitter, -8, 8)
                pc, hc = _crop_batch(P_dev, H_dev, bi, sh)
                sc_noisy = sc_all_norm[bi] + 0.05 * torch.randn_like(sc_all_norm[bi])
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    logits = net(pc, hc, sc2_norm[bi], sc_noisy)
                sw = torch.where(is_se_dev[bi] == 1, 2.5, 1.0)
                loss = (F.binary_cross_entropy_with_logits(logits.float(), y_dev[bi].float(), reduction="none") * sw).sum() / sw.sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                sched.step()
        pred_te += _predict_set(net, te_idx_dev) / seeds
    return pred_te.astype(np.float32)


def _norm_fit_apply(patches_np, scalars_np, tr_mask):
    p_tr = patches_np[tr_mask].astype(np.float32)
    p_mu = p_tr.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
    p_sd = (p_tr.std(axis=(0, 2, 3), keepdims=True) + 1e-6).astype(np.float32)
    s_tr = scalars_np[tr_mask].astype(np.float32)
    s_mu = s_tr.mean(axis=0, keepdims=True).astype(np.float32)
    s_sd = (s_tr.std(axis=0, keepdims=True) + 1e-6).astype(np.float32)
    return p_mu, p_sd, s_mu, s_sd


def encode_candidates_to_heatmap(zs, scores, zb, scale=1.0):
    L = len(zb)
    dz = float(zb[1] - zb[0])
    h = np.zeros(L, np.float32)
    for z, p in zip(zs, scores):
        if p <= 0.0:
            continue
        i = int(np.clip(round((float(z) - float(zb[0])) / dz), 1, L - 2))
        off = float(np.clip((float(z) - float(zb[i])) / dz, -0.45, 0.45))
        ps = float(p * scale)
        a = max(0.0, ps * (0.6 - 0.8 * off))
        c = max(0.0, ps * (0.6 + 0.8 * off))
        if ps > h[i]:
            h[i] = ps
        if a > h[i - 1]:
            h[i - 1] = a
        if c > h[i + 1]:
            h[i + 1] = c
    return h


def nested_pick_any(table, gvec):
    """Exact nested CV parameter selection across arbitrary fold/site/plot IDs."""
    uniq = sorted(set(int(x) for x in gvec))
    out = np.zeros(table.shape[1], dtype=np.float64)
    picks = []
    for u in uniq:
        tr, te = (gvec != u), (gvec == u)
        i = int(np.argmax(table[:, tr].mean(axis=1)))
        out[te] = table[i, te]
        picks.append(i)
    return out, picks


def eval_nms(zs_all, scores, ks_col, tree_ids, refs, gvec, comb_mean, dist_list_m, thr_list=None, label=""):
    if thr_list is None:
        thr_list = np.round(np.arange(0.15, 0.76, 0.05), 2)
    glist = [(float(t), float(d)) for t in thr_list for d in dist_list_m]
    tree_idx = {k: np.flatnonzero(ks_col == k) for k in tree_ids}
    tab = np.zeros((len(glist), len(tree_ids)))
    tab3 = np.zeros((len(glist), len(tree_ids)))
    for gi, (t, d) in enumerate(glist):
        for ki, k in enumerate(tree_ids):
            ti = tree_idx[k]
            zs_k = zs_all[ti]
            ps_k = scores[ti]
            m = ps_k >= t
            if not m.any():
                pz = np.array([float(zs_k[int(np.argmax(ps_k))])])
            else:
                zm, pm = zs_k[m], ps_k[m]
                ord_ = np.argsort(-pm)
                keep = []
                for idx in ord_:
                    z_i = float(zm[idx])
                    if all(abs(z_i - kz) >= d - 1e-6 for kz in keep):
                        keep.append(z_i)
                pz = np.sort(keep)
            tab[gi, ki] = S.tree_prf(pz, refs[k])[2]
            tab3[gi, ki] = S.tree_prf(pz, refs[k], tol=0.03)[2]
    n5, pk = nested_pick_any(tab, gvec)
    # Also compute F1@3cm at selected configs
    f3 = float(np.mean([tab3[pk[u], ki] for ki, k in enumerate(tree_ids) for u, ug in enumerate(sorted(set(int(x) for x in gvec))) if gvec[ki] == ug]))
    picked = [glist[i] for i in pk]
    sk = S.skill(n5.mean(), comb_mean)
    return sk, float(n5.mean()), f3, picked, n5, tab, glist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--bs", type=int, default=128)
    args = ap.parse_args()

    t_all = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PatchRefiner starting on {dev} (seeds={args.seeds}, bs={args.bs})", flush=True)

    tr_d = np.load(ROOT / "preds/tls_patches_train.npz", allow_pickle=False)
    te_d = np.load(ROOT / "preds/tls_patches_test.npz", allow_pickle=False)

    patches_tr = tr_d["patches"]        # (Ntr, 6, 65, 18) float16
    hpatch_tr = tr_d["hpatch"]          # (Ntr, 8, 65) float16
    scalars_tr = tr_d["scalars"]        # (Ntr, 21) float32
    z_tr = tr_d["z"]
    is_se_tr = tr_d["is_se"]
    fold_tr = tr_d["fold"]
    site_tr = tr_d["site"]
    plot_tr = tr_d["plot"]
    k_tr = tr_d["k"]
    d_gt_tr = tr_d["d_gt"]
    y_cls_tr = tr_d["y_cls"]
    has_loc_tr = tr_d["has_loc"]

    patches_te = te_d["patches"]
    hpatch_te = te_d["hpatch"]
    scalars_te = te_d["scalars"]
    z_te = te_d["z"]
    is_se_te = te_d["is_se"]
    k_te = te_d["k"]

    labels = str(DATA / "train/branch_references.csv")
    G = E.grids()
    g2, fold_map = G["g2"], G["fold"]
    refs, _, _, _, top = V.setup(labels, "v5")

    fi_ks = sorted(k for k in g2 if src_of(k) == "FI")
    se_ks = sorted(k for k in g2 if src_of(k) == "SE")
    fk_fi = np.array([fold_map[k] for k in fi_ks])
    pl_fi = np.array([int(k) // 100 for k in fi_ks])
    fk_se = np.array([fold_map[k] for k in se_ks])
    si_se = np.array([SITES.index(k.split("_")[0]) for k in se_ks])

    _, ct_fi = V.comb_table(fi_ks, refs, top)
    cb_fi5 = float(nested_pick_any(ct_fi, fk_fi)[0].mean())
    cb_filo = float(nested_pick_any(ct_fi, pl_fi)[0].mean())
    _, ct_se = V.comb_table(se_ks, refs, top)
    cb_se5 = float(nested_pick_any(ct_se, fk_se)[0].mean())
    cb_selo = float(nested_pick_any(ct_se, si_se)[0].mean())

    v5_oof = dict(np.load(ROOT / "preds/oof_v5.npz"))
    print(f"Comb baselines (inclusive 5cm) | FI 5f={cb_fi5:.4f} LOPO={cb_filo:.4f} | SE 5f={cb_se5:.4f} LOSO={cb_selo:.4f}", flush=True)

    # Pure v5 baselines
    for nm, ks, gv5, cb5, gvl, cbl in [
        ("FI v5 baseline", fi_ks, fk_fi, cb_fi5, pl_fi, cb_filo),
        ("SE v5 baseline", se_ks, fk_se, cb_se5, si_se, cb_selo),
    ]:
        sets = list(itertools.product(V.THR, V.DIST))
        tab = np.array([[S.tree_prf(Fv2.predict(v5_oof[k], g2[k]["zb"], top[k], *g, 0), refs[k])[2] for k in ks] for g in sets])
        n5, _ = nested_pick_any(tab, gv5)
        nl, _ = nested_pick_any(tab, gvl)
        print(f"  {nm:26s} | 5f {S.skill(n5.mean(), cb5):+.4f} ({n5.mean():.4f}) | Unseen {S.skill(nl.mean(), cbl):+.4f} ({nl.mean():.4f})", flush=True)

    # =====================================================================
    # STAGE A: PatchLocNet (sub-cm dz localization refiner)
    # =====================================================================
    print("\n=== STAGE A: Training PatchLocNet (5-fold, FI-LOPO, SE-LOSO, Full-Test) ===", flush=True)
    t_loc = time.time()
    H_tr_dev = torch.from_numpy(hpatch_tr).to(dev)
    H_te_dev = torch.from_numpy(hpatch_te).to(dev)
    d_gt_dev = torch.from_numpy(d_gt_tr).to(dev)
    is_se_dev = torch.from_numpy(is_se_tr).to(dev)
    y_dev = torch.from_numpy(y_cls_tr).to(dev)

    dz_oof5 = np.zeros(len(z_tr), dtype=np.float32)
    dz_lopo_fi = np.zeros(len(z_tr), dtype=np.float32)
    dz_loso_se = np.zeros(len(z_tr), dtype=np.float32)

    def _run_loc_split(tr_tree_mask, te_tree_mask):
        p_mu, p_sd, s_mu, s_sd = _norm_fit_apply(patches_tr, scalars_tr, tr_tree_mask)
        P_norm_tr = ((patches_tr.astype(np.float32) - p_mu) / p_sd).astype(np.float16)
        P_dev = torch.from_numpy(P_norm_tr).to(dev)
        rb_idx = 17  # r_bark
        sc2_tr = np.column_stack([
            (scalars_tr[:, rb_idx:rb_idx+1] - s_mu[:, rb_idx:rb_idx+1]) / s_sd[:, rb_idx:rb_idx+1],
            scalars_tr[:, 20:21],
        ]).astype(np.float32)
        sc2_dev = torch.from_numpy(sc2_tr).to(dev)

        fit_mask = tr_tree_mask & (has_loc_tr == 1)
        te_idx = np.flatnonzero(te_tree_mask)
        pred_te, _ = train_eval_loc(
            P_dev, H_tr_dev, sc2_dev, d_gt_dev, is_se_dev,
            fit_mask, te_idx, torch.zeros(0, device=dev, dtype=torch.long),
            epochs=40, bs=args.bs, seeds=args.seeds,
        )
        del P_dev
        torch.cuda.empty_cache()
        return pred_te

    # 1. 5-fold Tree-CV
    for f in range(5):
        dz_oof5[fold_tr == f] = _run_loc_split(fold_tr != f, fold_tr == f)
    # 2. FI LOPO CV
    for p in FI_PLOTS:
        te_m = (is_se_tr == 0) & (plot_tr == p)
        dz_lopo_fi[te_m] = _run_loc_split(~te_m, te_m)
    # 3. SE LOSO CV
    for s_i in range(len(SITES)):
        te_m = (is_se_tr == 1) & (site_tr == s_i)
        dz_loso_se[te_m] = _run_loc_split(~te_m, te_m)
    # 4. Full train -> test
    p_mu_f, p_sd_f, s_mu_f, s_sd_f = _norm_fit_apply(patches_tr, scalars_tr, np.ones(len(z_tr), bool))
    P_tr_f = torch.from_numpy(((patches_tr.astype(np.float32) - p_mu_f) / p_sd_f).astype(np.float16)).to(dev)
    P_te_f = torch.from_numpy(((patches_te.astype(np.float32) - p_mu_f) / p_sd_f).astype(np.float16)).to(dev)
    sc2_tr_f = torch.from_numpy(np.column_stack([(scalars_tr[:, 17:18] - s_mu_f[:, 17:18]) / s_sd_f[:, 17:18], scalars_tr[:, 20:21]]).astype(np.float32)).to(dev)
    sc2_te_f = torch.from_numpy(np.column_stack([(scalars_te[:, 17:18] - s_mu_f[:, 17:18]) / s_sd_f[:, 17:18], scalars_te[:, 20:21]]).astype(np.float32)).to(dev)
    # Evaluate test via train_eval_loc on merged P buffer? Simpler: run on P_tr_f then predict P_te_f directly inside a helper
    fit_m_f = (has_loc_tr == 1)
    # Concatenate tr/te on GPU once (<200 MB!) for full test prediction
    P_both = torch.cat([P_tr_f, P_te_f], dim=0)
    H_both = torch.cat([H_tr_dev, H_te_dev], dim=0)
    sc2_both = torch.cat([sc2_tr_f, sc2_te_f], dim=0)
    te_offset_idx = np.arange(len(z_tr), len(z_tr) + len(z_te))
    d_gt_both = torch.cat([d_gt_dev, torch.zeros(len(z_te), device=dev)], dim=0)
    is_se_both = torch.cat([is_se_dev, torch.zeros(len(z_te), device=dev, dtype=torch.long)], dim=0)
    dz_test, _ = train_eval_loc(
        P_both, H_both, sc2_both, d_gt_both, is_se_both,
        np.concatenate([fit_m_f, np.zeros(len(z_te), bool)]), te_offset_idx,
        torch.zeros(0, device=dev, dtype=torch.long),
        epochs=40, bs=args.bs, seeds=args.seeds,
    )
    del P_tr_f, P_te_f, P_both, H_both, sc2_both, d_gt_both, is_se_both
    torch.cuda.empty_cache()
    print(f"PatchLocNet finished all splits in {time.time() - t_loc:.1f}s (max GPU mem {torch.cuda.max_memory_allocated()/1e6:.0f} MB)", flush=True)

    # Verify PatchLocNet ALONE on v5 candidate peaks (MAE<=12cm, F1@3/5cm, Skill)
    fi_m = (is_se_tr == 0)
    se_m = (is_se_tr == 1)
    fi_loc_m = fi_m & (has_loc_tr == 1)
    se_loc_m = se_m & (has_loc_tr == 1)
    best_beta = {"FI": 0.0, "SE": 0.0}
    for src_nm, m_src, m_loc, dz5, dz_un, ks, gv5, cb5, gvl, cbl, dlist in [
        ("FI", fi_m, fi_loc_m, dz_oof5, dz_lopo_fi, fi_ks, fk_fi, cb_fi5, pl_fi, cb_filo, [0.08, 0.10, 0.12]),
        ("SE", se_m, se_loc_m, dz_oof5, dz_loso_se, se_ks, fk_se, cb_se5, si_se, cb_selo, [0.04, 0.06, 0.08]),
    ]:
        print(f"\n--- PatchLocNet Evaluation on {src_nm} (using pure v5 scores) ---", flush=True)
        best_sc = -1e9
        base_bal = None
        for beta in (0.0, 0.50, 0.75, 1.0):
            mae5 = np.mean(np.abs(d_gt_tr[m_loc] - beta * dz5[m_loc])) * 100.0
            mae_u = np.mean(np.abs(d_gt_tr[m_loc] - beta * dz_un[m_loc])) * 100.0
            r5 = eval_nms((z_tr + beta * dz5)[m_src], scalars_tr[m_src, 0], k_tr[m_src], ks, refs, gv5, cb5, dlist)
            ru = eval_nms((z_tr + beta * dz_un)[m_src], scalars_tr[m_src, 0], k_tr[m_src], ks, refs, gvl, cbl, dlist)
            print(f"  beta={beta:.2f} | MAE(<=12) 5f={mae5:.2f}cm Un={mae_u:.2f}cm | "
                  f"5f Sk {r5[0]:+.4f} F1@5={r5[1]:.4f} F1@3={r5[2]:.4f} | "
                  f"Un Sk {ru[0]:+.4f} F1@5={ru[1]:.4f} F1@3={ru[2]:.4f}", flush=True)
            bal = 0.5 * (r5[0] + ru[0])
            if beta == 0.0:
                base_bal = bal
            elif bal > best_sc and bal > base_bal + 1e-4:
                best_sc = bal
                best_beta[src_nm] = beta
        print(f"  -> Best {src_nm} PatchLocNet beta = {best_beta[src_nm]:.2f}", flush=True)

    # Print FI outlier trees beta=0 vs beta=best_beta['FI']
    if best_beta["FI"] > 0:
        b_f = best_beta["FI"]
        print("  FI outlier tree check (F1@5cm at v5 thr=0.30, dist=12cm):")
        for tid in ("301", "403", "204", "215", "430", "211", "219"):
            tm = (k_tr == tid)
            if not tm.any():
                continue
            sc = scalars_tr[tm, 0] >= 0.30
            p0 = np.sort(z_tr[tm][sc])
            p1 = np.sort((z_tr + b_f * dz_oof5)[tm][sc])
            print(f"    {tid}: base={S.tree_prf(p0, refs[tid])[2]:.3f} -> loc={S.tree_prf(p1, refs[tid])[2]:.3f}")

    # Apply chosen localization shifts per source independently!
    def _apply_beta(dz_fi, dz_se):
        sh = np.where(is_se_tr == 1, best_beta["SE"] * dz_se, best_beta["FI"] * dz_fi)
        return z_tr + sh

    z_ref5 = _apply_beta(dz_oof5, dz_oof5)
    z_ref_un = _apply_beta(dz_lopo_fi, dz_loso_se)
    z_ref_te = z_te + np.where(is_se_te == 1, best_beta["SE"] * dz_test, best_beta["FI"] * dz_test)

    cshift_5 = np.clip(np.round((z_ref5 - z_tr) / DZ_STEP).astype(np.int64), -8, 8)
    cshift_un = np.clip(np.round((z_ref_un - z_tr) / DZ_STEP).astype(np.int64), -8, 8)
    cshift_te = np.clip(np.round((z_ref_te - z_te) / DZ_STEP).astype(np.int64), -8, 8)

    # =====================================================================
    # STAGE B: PatchClsNet & Clean TLS-LR
    # =====================================================================
    print("\n=== STAGE B: Training PatchClsNet + Clean TLS-LR (5-fold, FI-LOPO, SE-LOSO, Full-Test) ===", flush=True)
    t_cls = time.time()
    n_sc_all = scalars_tr.shape[1]

    # Notice: when PatchLocNet moves z_cand -> z_ref, labels y_cls at z_ref may flip slightly! Keep ground truth eval accurate via eval_nms!
    def _run_cls_split(tr_mask, te_mask, cshift_arr):
        p_mu, p_sd, s_mu, s_sd = _norm_fit_apply(patches_tr, scalars_tr, tr_mask)
        P_dev = torch.from_numpy(((patches_tr.astype(np.float32) - p_mu) / p_sd).astype(np.float16)).to(dev)
        sc_norm = ((scalars_tr - s_mu) / s_sd).astype(np.float32)
        sc_all_dev = torch.from_numpy(sc_norm).to(dev)
        sc2_dev = torch.from_numpy(np.column_stack([sc_norm[:, 17:18], scalars_tr[:, 20:21]]).astype(np.float32)).to(dev)
        cs_dev = torch.from_numpy(cshift_arr).to(dev)
        p_cls = train_eval_cls(
            P_dev, H_tr_dev, sc2_dev, sc_all_dev, y_dev, is_se_dev, cs_dev,
            np.flatnonzero(tr_mask), np.flatnonzero(te_mask),
            epochs=30, bs=args.bs, seeds=args.seeds,
        )
        # Fit clean TLS-LR (17 features, C=0.05, sw_SE=3.0) on identical fold
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=1000))
        sw = np.where(is_se_tr[tr_mask] == 1, 3.0, 1.0)
        lr.fit(scalars_tr[tr_mask][:, TLS_LR_COLS], y_cls_tr[tr_mask], logisticregression__sample_weight=sw)
        p_lr = lr.predict_proba(scalars_tr[te_mask][:, TLS_LR_COLS])[:, 1].astype(np.float32)
        del P_dev, sc_all_dev, sc2_dev, cs_dev
        torch.cuda.empty_cache()
        return p_cls, p_lr

    cls_5, lr_5 = np.zeros(len(z_tr), np.float32), np.zeros(len(z_tr), np.float32)
    cls_lopo, lr_lopo = np.zeros(len(z_tr), np.float32), np.zeros(len(z_tr), np.float32)
    cls_loso, lr_loso = np.zeros(len(z_tr), np.float32), np.zeros(len(z_tr), np.float32)

    for f in range(5):
        m = (fold_tr == f)
        cls_5[m], lr_5[m] = _run_cls_split(~m, m, cshift_5)
    for p in FI_PLOTS:
        m = (is_se_tr == 0) & (plot_tr == p)
        cls_lopo[m], lr_lopo[m] = _run_cls_split(~m, m, cshift_un)
    for s_i in range(len(SITES)):
        m = (is_se_tr == 1) & (site_tr == s_i)
        cls_loso[m], lr_loso[m] = _run_cls_split(~m, m, cshift_un)

    # Full train -> test for PatchClsNet & TLS-LR
    p_mu_f, p_sd_f, s_mu_f, s_sd_f = _norm_fit_apply(patches_tr, scalars_tr, np.ones(len(z_tr), bool))
    P_both = torch.cat([
        torch.from_numpy(((patches_tr.astype(np.float32) - p_mu_f) / p_sd_f).astype(np.float16)).to(dev),
        torch.from_numpy(((patches_te.astype(np.float32) - p_mu_f) / p_sd_f).astype(np.float16)).to(dev),
    ], dim=0)
    H_both = torch.cat([H_tr_dev, H_te_dev], dim=0)
    sc_norm_tr = ((scalars_tr - s_mu_f) / s_sd_f).astype(np.float32)
    sc_norm_te = ((scalars_te - s_mu_f) / s_sd_f).astype(np.float32)
    sc_both = torch.cat([torch.from_numpy(sc_norm_tr).to(dev), torch.from_numpy(sc_norm_te).to(dev)], dim=0)
    sc2_both = torch.cat([
        torch.from_numpy(np.column_stack([sc_norm_tr[:, 17:18], scalars_tr[:, 20:21]]).astype(np.float32)).to(dev),
        torch.from_numpy(np.column_stack([sc_norm_te[:, 17:18], scalars_te[:, 20:21]]).astype(np.float32)).to(dev),
    ], dim=0)
    y_both = torch.cat([y_dev, torch.zeros(len(z_te), device=dev, dtype=torch.long)], dim=0)
    se_both = torch.cat([is_se_dev, torch.zeros(len(z_te), device=dev, dtype=torch.long)], dim=0)
    cs_both = torch.cat([torch.from_numpy(cshift_5).to(dev), torch.from_numpy(cshift_te).to(dev)], dim=0)

    cls_te = train_eval_cls(
        P_both, H_both, sc2_both, sc_both, y_both, se_both, cs_both,
        np.arange(len(z_tr)), np.arange(len(z_tr), len(z_tr) + len(z_te)),
        epochs=30, bs=args.bs, seeds=args.seeds,
    )
    lr_full = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=1000))
    lr_full.fit(scalars_tr[:, TLS_LR_COLS], y_cls_tr, logisticregression__sample_weight=np.where(is_se_tr == 1, 3.0, 1.0))
    lr_te = lr_full.predict_proba(scalars_te[:, TLS_LR_COLS])[:, 1].astype(np.float32)
    del P_both, H_both, sc_both, sc2_both, y_both, se_both, cs_both
    torch.cuda.empty_cache()
    print(f"PatchClsNet + TLS-LR finished in {time.time() - t_cls:.1f}s", flush=True)

    # =====================================================================
    # STAGE C: Strict Per-Source Candidate Comparison & Adoption
    # =====================================================================
    v5_te = dict(np.load(ROOT / "preds/test_heat_v5.npz"))
    test_ids_fi = sorted(p.stem for p in (ROOT / "cache2/test").glob("*.npz") if src_of(p.stem) == "FI")
    test_ids_se = sorted(p.stem for p in (ROOT / "cache2/test").glob("*.npz") if src_of(p.stem) == "SE")
    test_g2 = {k: dict(np.load(ROOT / "cache2/test" / f"{k}.npz")) for k in test_ids_fi + test_ids_se}

    def select_and_encode(src_nm, m_src, ks, gv5, cb5, gvl, cbl, dz_un, cls_un, lr_un, dlist, te_ids, base_sk5, base_sk_un):
        print(f"\n=== Strict Comparison & Adoption for {src_nm} (base W.peaks: 5f {base_sk5:+.4f}, Un {base_sk_un:+.4f}) ===", flush=True)
        z0 = z_tr[m_src]
        zr5 = z_ref5[m_src]
        zru = z_ref_un[m_src]
        zrte = z_ref_te[is_se_te == (1 if src_nm == "SE" else 0)]
        z0te = z_te[is_se_te == (1 if src_nm == "SE" else 0)]

        hv5_tr = scalars_tr[m_src, 0]
        lr5_s, lru_s = lr_5[m_src], lr_un[m_src]
        cl5_s, clu_s = cls_5[m_src], cls_un[m_src]

        m_te_src = (is_se_te == (1 if src_nm == "SE" else 0))
        hv5_te_s = scalars_te[m_te_src, 0]
        lr_te_s, cl_te_s = lr_te[m_te_src], cls_te[m_te_src]

        cands = [
            ("v5_cand (z0)",        z0,  z0,  z0te,  hv5_tr, hv5_tr, hv5_te_s),
            ("v5_cand + Loc",       zr5, zru, zrte,  hv5_tr, hv5_tr, hv5_te_s),
            ("TLS-LR (z0)",         z0,  z0,  z0te,  lr5_s,  lru_s,  lr_te_s),
            ("TLS-LR + Loc",        zr5, zru, zrte,  lr5_s,  lru_s,  lr_te_s),
            ("PatchCls (z_ref)",    zr5, zru, zrte,  cl5_s,  clu_s,  cl_te_s),
            ("0.5*LR+0.5*Cls (z0)", z0,  z0,  z0te,  0.5*lr5_s+0.5*cl5_s, 0.5*lru_s+0.5*clu_s, 0.5*lr_te_s+0.5*cl_te_s),
            ("0.5*LR+0.5*Cls+Loc",  zr5, zru, zrte,  0.5*lr5_s+0.5*cl5_s, 0.5*lru_s+0.5*clu_s, 0.5*lr_te_s+0.5*cl_te_s),
            ("0.5*v5+0.5*Cls+Loc",  zr5, zru, zrte,  0.5*hv5_tr+0.5*cl5_s, 0.5*hv5_tr+0.5*clu_s, 0.5*hv5_te_s+0.5*cl_te_s),
        ]

        best = None
        for cname, za5, zau, zate, s5, su, ste in cands:
            r5 = eval_nms(za5, s5, k_tr[m_src], ks, refs, gv5, cb5, dlist)
            ru = eval_nms(zau, su, k_tr[m_src], ks, refs, gvl, cbl, dlist)
            extra = ""
            if src_nm == "SE":
                sh_m = np.array([g2[k]["H"] < 13.0 for k in ks])
                ed_m = np.array([k.startswith("edge_") for k in ks])
                extra = f" | Sh {r5[4][sh_m].mean():.4f} Ed {r5[4][ed_m].mean():.4f}"
            print(f"  {cname:22s} | 5f {r5[0]:+.4f} ({r5[1]:.4f}) pk={r5[3][0]} | Un {ru[0]:+.4f} ({ru[1]:.4f}){extra}", flush=True)
            if r5[0] > base_sk5 + 1e-4 and ru[0] > base_sk_un + 1e-4:
                bal = 0.5 * (r5[0] + ru[0])
                if best is None or bal > best[0]:
                    best = (bal, cname, za5, zau, zate, s5, su, ste, r5)

        if best is None:
            print(f"  -> KEEPING v5 UNTOUCHED for {src_nm} (no candidate beat base on BOTH 5f and Unseen CV!)", flush=True)
            return {k: v5_oof[k].astype(np.float32) for k in ks}, {k: v5_te[k].astype(np.float32) for k in te_ids}, "v5_untouched"

        _, cname, za5, zau, zate, s5, su, ste, r5 = best
        picked_thrs = [p[0] for p in r5[3]]
        med_thr = float(np.median(picked_thrs))
        scale = 0.70 if med_thr >= 0.50 else 1.0
        print(f"  -> ADOPTED [{cname}] for {src_nm} (med_thr={med_thr:.2f} -> scale={scale:.2f})", flush=True)

        ks_col = k_tr[m_src]
        kte_col = k_te[m_te_src]
        h_oof5 = {k: encode_candidates_to_heatmap(za5[ks_col == k], s5[ks_col == k], g2[k]["zb"], scale=scale) for k in ks}
        h_oofl = {k: encode_candidates_to_heatmap(zau[ks_col == k], su[ks_col == k], g2[k]["zb"], scale=scale) for k in ks}
        h_test = {k: encode_candidates_to_heatmap(zate[kte_col == k], ste[kte_col == k], test_g2[k]["zb"], scale=scale) for k in te_ids}

        # Verify W.peaks over V.THR & V.DIST
        sets = list(itertools.product(V.THR, V.DIST))
        t5 = np.array([[S.tree_prf(Fv2.predict(h_oof5[k], g2[k]["zb"], top[k], *g, 0), refs[k])[2] for k in ks] for g in sets])
        tl = np.array([[S.tree_prf(Fv2.predict(h_oofl[k], g2[k]["zb"], top[k], *g, 0), refs[k])[2] for k in ks] for g in sets])
        w5, pk5 = nested_pick_any(t5, gv5)
        wl, pkl = nested_pick_any(tl, gvl)
        sk5, skl = S.skill(w5.mean(), cb5), S.skill(wl.mean(), cbl)
        print(f"  -> Encoded W.peaks verify: 5f {sk5:+.4f} ({w5.mean():.4f}) picks={[sets[i] for i in pk5]} | "
              f"Un {skl:+.4f} ({wl.mean():.4f}) picks={[sets[i] for i in pkl]}", flush=True)

        if not (sk5 > base_sk5 + 1e-4 and skl > base_sk_un + 1e-4):
            print(f"  -> FALLBACK to v5 for {src_nm} because W.peaks verification dropped!", flush=True)
            return {k: v5_oof[k].astype(np.float32) for k in ks}, {k: v5_te[k].astype(np.float32) for k in te_ids}, "v5_fallback"

        return h_oof5, h_test, cname

    # Compute exact v5 base W.peaks scores under inclusive 5cm
    sets = list(itertools.product(V.THR, V.DIST))
    tab_fi_v5 = np.array([[S.tree_prf(Fv2.predict(v5_oof[k], g2[k]["zb"], top[k], *g, 0), refs[k])[2] for k in fi_ks] for g in sets])
    fi_b5 = S.skill(nested_pick_any(tab_fi_v5, fk_fi)[0].mean(), cb_fi5)
    fi_bu = S.skill(nested_pick_any(tab_fi_v5, pl_fi)[0].mean(), cb_filo)

    tab_se_v5 = np.array([[S.tree_prf(Fv2.predict(v5_oof[k], g2[k]["zb"], top[k], *g, 0), refs[k])[2] for k in se_ks] for g in sets])
    se_b5 = S.skill(nested_pick_any(tab_se_v5, fk_se)[0].mean(), cb_se5)
    se_bu = S.skill(nested_pick_any(tab_se_v5, si_se)[0].mean(), cb_selo)

    fi_oof, fi_te, fi_pick = select_and_encode("FI", fi_m, fi_ks, fk_fi, cb_fi5, pl_fi, cb_filo, dz_lopo_fi, cls_lopo, lr_lopo, [0.08, 0.10, 0.12], test_ids_fi, fi_b5, fi_bu)
    se_oof, se_te, se_pick = select_and_encode("SE", se_m, se_ks, fk_se, cb_se5, si_se, cb_selo, dz_loso_se, cls_loso, lr_loso, [0.04, 0.06, 0.08], test_ids_se, se_b5, se_bu)

    np.savez_compressed(ROOT / "preds/oof_fi_v8.npz", **fi_oof)
    np.savez_compressed(ROOT / "preds/test_heat_fi_v8.npz", **fi_te)
    np.savez_compressed(ROOT / "preds/oof_se_v8.npz", **se_oof)
    np.savez_compressed(ROOT / "preds/test_heat_se_v8.npz", **se_te)
    print(f"\nSaved FI ({fi_pick}) and SE ({se_pick}) v8 heatmaps in {time.time() - t_all:.1f}s total!", flush=True)


if __name__ == "__main__":
    main()
