"""1D ResUNet StemCurveNet models consolidated from stem_nn..stem_nn_v5."""
import os
os.environ["PYTHONWARNINGS"] = "ignore"

import argparse
import sys
import time
import warnings
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d
from sklearn.ensemble import HistGradientBoostingRegressor

torch.backends.cudnn.benchmark = False

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
from stem_extract import SD, ES, EV, ES7 as EV7
from stem_helpers import S3, S7, S9, S11

warnings.filterwarnings("ignore")


# ==========================================================================
# Stage module: stem_nn.py (v1)
# ==========================================================================

'Phase 1.3: Joint 1D Monotone Neural Taper Network (PyTorch) for Stem Profile Estimation.\n\nEvaluates strictly out-of-fold under BOTH 5-fold Tree-CV and Unseen-Group CV (6-plot FI LOPO,\n5-site SE LOSO, 16-plot NO LOPO), optimizing exact competition evaluation-height MSE.\nGenerates preds/stem_nn_{train_5f,train_grp,test}.npz if run directly.\n\nUsage: python src/stem_nn.py\n'

DZ_v1 = 0.1

MAX_LEN_v1 = 352

class ResBlock1D(nn.Module):

    def __init__(self, c, d=1, drop=0.15):
        super().__init__()
        self.c1 = nn.Conv1d(c, c, 3, padding=d, dilation=d)
        self.n1 = nn.GroupNorm(8, c)
        self.c2 = nn.Conv1d(c, c, 3, padding=d, dilation=d)
        self.n2 = nn.GroupNorm(8, c)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        h = self.drop(F.gelu(self.n1(self.c1(x))))
        h = self.n2(self.c2(h))
        return F.gelu(x + h)

class StemCurveNet(nn.Module):
    """1D Residual UNet + BiGRU predicting exact non-increasing stem curves on 10-cm grid."""

    def __init__(self, c_in, w=48, drop=0.15):
        super().__init__()
        self.inp = nn.Sequential(nn.Conv1d(c_in, w, 5, padding=2), nn.GroupNorm(8, w), nn.GELU())
        self.enc1 = nn.Sequential(ResBlock1D(w, 1, drop), ResBlock1D(w, 2, drop))
        self.d1 = nn.Conv1d(w, w, 4, stride=2, padding=1)
        self.enc2 = nn.Sequential(ResBlock1D(w, 1, drop), ResBlock1D(w, 2, drop))
        self.d2 = nn.Conv1d(w, w, 4, stride=2, padding=1)
        self.bot = nn.Sequential(ResBlock1D(w, 1, drop), ResBlock1D(w, 2, drop))
        self.gru = nn.GRU(w, w // 2, batch_first=True, bidirectional=True)
        self.gn = nn.GroupNorm(8, w)
        self.u2 = nn.ConvTranspose1d(w, w, 4, stride=2, padding=1)
        self.m2 = nn.Conv1d(2 * w, w, 3, padding=1)
        self.u1 = nn.ConvTranspose1d(w, w, 4, stride=2, padding=1)
        self.m1 = nn.Conv1d(2 * w, w, 3, padding=1)
        self.dec = ResBlock1D(w, 1, drop)
        self.head_res = nn.Conv1d(w, 1, 3, padding=1)
        self.head_dec = nn.Conv1d(w, 1, 3, padding=1)
        self.head_tip = nn.Linear(w, 1)

    def forward(self, x, base_tap, mask_tree):
        """x: (B, C, L), base_tap: (B, L), mask_tree: (B, L) 1.0 for z <= H+0.5 else 0.0."""
        h0 = self.inp(x)
        s1 = self.enc1(h0)
        s2 = self.enc2(F.gelu(self.d1(s1)))
        b = self.bot(F.gelu(self.d2(s2)))
        bg, _ = self.gru(b.transpose(1, 2))
        b = b + self.gn(bg.transpose(1, 2))
        u2 = F.gelu(self.m2(torch.cat([self.u2(b), s2], dim=1)))
        u1 = F.gelu(self.m1(torch.cat([self.u1(u2), s1], dim=1)))
        h = self.dec(u1)
        res = self.head_res(h).squeeze(1) * 0.1
        d_res = base_tap + res
        raw_dec = F.softplus(self.head_dec(h).squeeze(1) - 3.5) * mask_tree * 0.05
        d_mono = torch.flip(torch.cumsum(torch.flip(raw_dec, dims=[1]), dim=1), dims=[1])
        m_sum = mask_tree.sum(dim=1, keepdim=True).clamp(min=1.0)
        h_pool = (h * mask_tree.unsqueeze(1)).sum(dim=2) / m_sum
        d_tip = F.softplus(self.head_tip(h_pool) - 3.0) * 0.02 + 0.003
        d_mono = d_mono + d_tip
        pred = 0.5 * d_res + 0.5 * d_mono
        return (torch.clamp(pred, min=0.002), d_mono)

def build_fise_tree_tensor(tid, t, cyl_d, qp_t, whorl_h, grid_z=None):
    """Build dense (MAX_LEN, C) tensor & base taper curve for one FI/SE tree."""
    if grid_z is None:
        grid_z = np.arange(0.0, MAX_LEN_v1 * DZ_v1 - 1e-06, DZ_v1)
    H = float(t['H'])
    gz = cyl_d[f'{tid}_gz']
    gf = cyl_d[f'{tid}_feats']
    ab = cyl_d[f'{tid}_taper_ab']
    pz = cyl_d[f'{tid}_pz']
    pp = cyl_d[f'{tid}_pipe_prof']
    pg = cyl_d[f'{tid}_pipe_glob']
    f_cyl = np.column_stack([np.interp(grid_z, gz, gf[:, j]) for j in range(gf.shape[1])])
    p_prof = np.column_stack([np.interp(grid_z, pz, pp[:, j]) for j in range(pp.shape[1])])
    dsr = 2.0 * np.interp(grid_z, t['sz'], t['sr'])
    srel = np.interp(grid_z, t['sz'], t['srel'])
    qz, qq = qp_t
    f_qp = np.column_stack([np.interp(grid_z, qz, qq[:, j]) for j in range(4)])
    rem = np.clip((H - grid_z) / max(0.75 * H, 0.5), 0.0, 2.0)
    tap_adapt = ab[0] * rem ** ab[1]
    tap_72 = ab[0] * rem ** 0.72
    u = np.clip(grid_z / max(H, 1.0), 0.0, 1.0)
    xk = np.clip((1.0 - np.sqrt(u)) / (1.0 - np.sqrt(0.1)), 0.0, 1.6)
    kozak = ab[2] * xk ** 0.85
    zb_w = np.arange(0.0, len(whorl_h)) * 0.01 if len(whorl_h) > int(H * 60) else np.arange(0.0, len(whorl_h)) * 0.02
    ws3 = gaussian_filter1d(whorl_h.astype(np.float32), sigma=3.0)
    ws8 = gaussian_filter1d(whorl_h.astype(np.float32), sigma=8.0)
    wh_i = np.interp(grid_z, zb_w, ws3)
    wh_s = np.interp(grid_z, zb_w, ws8)
    mask = (grid_z <= H + 0.5).astype(np.float32)
    is_se = 1.0 if SD.source_of(tid) == 'SE' else 0.0
    X = np.column_stack([f_cyl[:, :4] - tap_adapt[:, None], f_cyl[:, 9:11] - tap_adapt[:, None], f_cyl[:, 4:9], dsr - tap_adapt, srel, f_qp[:, :3] - tap_adapt[:, None], tap_adapt, tap_72 - tap_adapt, kozak - tap_adapt, p_prof[:, 0], p_prof[:, 1], p_prof[:, 2], p_prof[:, 3] / 10.0, p_prof[:, 4], wh_i, wh_s, grid_z / max(H, 1.0), np.clip(H - grid_z, 0.0, 35.0) / 10.0, np.full(MAX_LEN_v1, H / 25.0), (grid_z >= pg[4]).astype(np.float32), np.full(MAX_LEN_v1, is_se), mask]).astype(np.float32)
    return (X * mask[:, None], tap_adapt.astype(np.float32), mask)

def eval_grid_targets(zr, dr):
    """Exact scorer evaluation heights h = [0.6, 1.3, 2, 3, ...] within [zr.min, zr.max]."""
    h = np.concatenate([[0.6, 1.3], np.arange(2.0, np.floor(zr.max()) + 1e-09, 1.0)])
    h = h[(h >= zr.min() - 1e-09) & (h <= zr.max() + 1e-09)]
    d_ref = np.interp(h, zr, dr)
    return (h.astype(np.float32), d_ref.astype(np.float32))

def train_predict_split(tids_tr, tids_val, items, refs2, epochs=110, seeds=(0, 1, 2), dev='cuda'):
    """Train StemCurveNet on tids_tr and predict smoothed monotone curve on tids_val."""
    X_tr = np.stack([items[t][0] for t in tids_tr])
    mu = X_tr.mean(axis=(0, 1), keepdims=True)
    sd = np.maximum(X_tr.std(axis=(0, 1), keepdims=True), 0.001)
    X_tr_n = np.transpose((X_tr - mu) / sd, (0, 2, 1))
    B_tr = np.stack([items[t][1] for t in tids_tr])
    M_tr = np.stack([items[t][2] for t in tids_tr])
    h_idx_l, h_ref_l = ([], [])
    for t in tids_tr:
        h, d_ref = eval_grid_targets(*refs2[t])
        zr, dr = refs2[t]
        h_all = np.concatenate([h, zr])
        d_all = np.concatenate([d_ref, dr])
        idx_f = np.clip(h_all / DZ_v1, 0.0, MAX_LEN_v1 - 1.001)
        h_idx_l.append(idx_f.astype(np.float32))
        h_ref_l.append(d_all.astype(np.float32))
    X_va = np.stack([items[t][0] for t in tids_val])
    X_va_n = np.transpose((X_va - mu) / sd, (0, 2, 1))
    B_va = np.stack([items[t][1] for t in tids_val])
    M_va = np.stack([items[t][2] for t in tids_val])
    xt = torch.tensor(X_tr_n, device=dev)
    bt = torch.tensor(B_tr, device=dev)
    mt = torch.tensor(M_tr, device=dev)
    xv = torch.tensor(X_va_n, device=dev)
    bv = torch.tensor(B_va, device=dev)
    mv = torch.tensor(M_va, device=dev)
    max_p = max((len(x) for x in h_idx_l))
    p_i0 = torch.zeros((len(tids_tr), max_p), dtype=torch.long, device=dev)
    p_fr = torch.zeros((len(tids_tr), max_p), dtype=torch.float32, device=dev)
    p_tg = torch.zeros((len(tids_tr), max_p), dtype=torch.float32, device=dev)
    p_wt = torch.zeros((len(tids_tr), max_p), dtype=torch.float32, device=dev)
    for bi, (hf, df) in enumerate(zip(h_idx_l, h_ref_l)):
        np_b = len(hf)
        i0 = np.floor(hf).astype(np.int64)
        p_i0[bi, :np_b] = torch.tensor(i0, device=dev)
        p_fr[bi, :np_b] = torch.tensor(hf - i0, device=dev)
        p_tg[bi, :np_b] = torch.tensor(df, device=dev)
        nh = len(eval_grid_targets(*refs2[tids_tr[bi]])[0])
        w_arr = np.ones(np_b, dtype=np.float32)
        w_arr[:nh] = 1.5
        w_arr[nh:] = 0.5
        p_wt[bi, :np_b] = torch.tensor(w_arr, device=dev)
    preds_sum = np.zeros((len(tids_val), MAX_LEN_v1), dtype=np.float64)
    c_in = X_tr_n.shape[1]
    b_rows = torch.arange(len(tids_tr), device=dev)[:, None]
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = StemCurveNet(c_in, w=48, drop=0.18).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.02)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.0001)
        net.train()
        bs = min(32, len(tids_tr))
        n_tr = len(tids_tr)
        for ep in range(epochs):
            perm = torch.randperm(n_tr, device=dev)
            for s in range(0, n_tr, bs):
                idx = perm[s:s + bs]
                pred, d_mono = net(xt[idx], bt[idx], mt[idx])
                bi_p0 = p_i0[idx]
                bi_fr = p_fr[idx]
                p_val = (1.0 - bi_fr) * pred.gather(1, bi_p0) + bi_fr * pred.gather(1, bi_p0 + 1)
                loss_eval = ((p_val - p_tg[idx]) ** 2 * p_wt[idx]).sum() / p_wt[idx].sum().clamp(min=1.0)
                pm_val = (1.0 - bi_fr) * d_mono.gather(1, bi_p0) + bi_fr * d_mono.gather(1, bi_p0 + 1)
                loss_mono = ((pm_val - p_tg[idx]) ** 2 * p_wt[idx]).sum() / p_wt[idx].sum().clamp(min=1.0)
                d2 = pred[:, 2:] - 2.0 * pred[:, 1:-1] + pred[:, :-2]
                m2 = mt[idx, 2:] * mt[idx, 1:-1] * mt[idx, :-2]
                loss_sm = (d2 ** 2 * m2).sum() / m2.sum().clamp(min=1.0)
                loss = 0.75 * loss_eval + 0.25 * loss_mono + 2.0 * loss_sm
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            pv, _ = net(xv, bv, mv)
            preds_sum += pv.cpu().numpy()
    preds = preds_sum / len(seeds)
    grid_z = np.arange(0.0, MAX_LEN_v1 * DZ_v1 - 1e-06, DZ_v1)
    out = {}
    for i, tid in enumerate(tids_val):
        zz = ES.grid(items[tid][3], 0.5)
        D = np.interp(zz, grid_z, preds[i])
        D = ES.iso_dec(np.maximum(D, 0.005), np.ones(len(zz)))
        out[tid] = (zz, D)
    return out

def main_v1():
    t0 = time.time()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'StemCurveNet device={dev}', flush=True)
    trees = SD.load('train')
    test = SD.load('test')
    refs2, _ = ES.read_refs(ES.V2)
    w = ES.test_weights(trees, refs2, test)
    c2_tr = S3.load_c2('train')
    fise_tr = sorted([t for t in trees if SD.source_of(t) in ('FI', 'SE') and t in refs2])
    qp_tr = S3.extract_fise_qprof('train', fise_tr, c2_tr)
    cyl_tr = np.load(ROOT / 'preds' / 'stem_cyl_v2_train.npz')
    oof_w = dict(np.load(ROOT / 'preds' / 'oof_v10_pure.npz'))
    items = {}
    for tid in fise_tr:
        X, b, m = build_fise_tree_tensor(tid, trees[tid], cyl_tr, qp_tr[tid], oof_w[tid])
        items[tid] = (X, b, m, trees[tid])
    if '--save' in sys.argv:
        profs_5f = {}
        split_5f = {t: zlib.crc32(t.encode()) % 5 for t in fise_tr}
        for sv in sorted(set(split_5f.values())):
            tr = [t for t in fise_tr if split_5f[t] != sv]
            va = [t for t in fise_tr if split_5f[t] == sv]
            profs_5f.update(train_predict_split(tr, va, items, refs2, epochs=80, seeds=(0, 1), dev=dev))
        for src in ('FI', 'SE'):
            e = np.concatenate([ES.eval_points(refs2[t], profs_5f[t])[0] for t in fise_tr if SD.source_of(t) == src])
            print(f'  StemCurveNet 5f  {src}: rmse={np.sqrt(np.mean(e ** 2)):.5f} bias={np.mean(e):+.5f}', flush=True)
        profs_grp = {}
        split_grp = {t: EV7.group_of(t) for t in fise_tr}
        for sv in sorted(set(split_grp.values())):
            tr = [t for t in fise_tr if split_grp[t] != sv]
            va = [t for t in fise_tr if split_grp[t] == sv]
            profs_grp.update(train_predict_split(tr, va, items, refs2, epochs=80, seeds=(0, 1), dev=dev))
        for src in ('FI', 'SE'):
            e = np.concatenate([ES.eval_points(refs2[t], profs_grp[t])[0] for t in fise_tr if SD.source_of(t) == src])
            print(f'  StemCurveNet grp {src}: rmse={np.sqrt(np.mean(e ** 2)):.5f} bias={np.mean(e):+.5f}', flush=True)
        c2_te = S3.load_c2('test')
        fise_te = sorted([t for t in test if SD.source_of(t) in ('FI', 'SE')])
        qp_te = S3.extract_fise_qprof('test', fise_te, c2_te)
        cyl_te = np.load(ROOT / 'preds' / 'stem_cyl_v2_test.npz')
        te_w = dict(np.load(ROOT / 'preds' / 'test_heat_v10_pure.npz'))
        items_all = dict(items)
        for tid in fise_te:
            X, b, m = build_fise_tree_tensor(tid, test[tid], cyl_te, qp_te[tid], te_w[tid])
            items_all[tid] = (X, b, m, test[tid])
        profs_te = train_predict_split(fise_tr, fise_te, items_all, refs2, epochs=80, seeds=(0, 1), dev=dev)
        save_d = {}
        for tid, (zz, D) in profs_5f.items():
            save_d[f'5f_z_{tid}'] = zz.astype(np.float32)
            save_d[f'5f_d_{tid}'] = D.astype(np.float32)
        for tid, (zz, D) in profs_grp.items():
            save_d[f'grp_z_{tid}'] = zz.astype(np.float32)
            save_d[f'grp_d_{tid}'] = D.astype(np.float32)
        for tid, (zz, D) in profs_te.items():
            save_d[f'te_z_{tid}'] = zz.astype(np.float32)
            save_d[f'te_d_{tid}'] = D.astype(np.float32)
        np.savez_compressed(ROOT / 'preds' / 'stem_nn_fise.npz', **save_d)
        print(f'Saved preds/stem_nn_fise.npz in {time.time() - t0:.1f}s', flush=True)
        return
    for mode in ('5f', 'grp'):
        split_t = {t: zlib.crc32(t.encode()) % 5 if mode == '5f' else EV7.group_of(t) for t in fise_tr}
        profs = {}
        for sv in sorted(set(split_t.values())):
            tr = [t for t in fise_tr if split_t[t] != sv]
            va = [t for t in fise_tr if split_t[t] == sv]
            profs.update(train_predict_split(tr, va, items, refs2, epochs=110, seeds=(0, 1, 2), dev=dev))
        for src in ('FI', 'SE'):
            e = np.concatenate([ES.eval_points(refs2[t], profs[t])[0] for t in fise_tr if SD.source_of(t) == src])
            print(f'  StemCurveNet {mode:3s} {src}: rmse={np.sqrt(np.mean(e ** 2)):.5f} mae={np.mean(np.abs(e)):.5f} bias={np.mean(e):+.5f}', flush=True)
    print(f'Done in {time.time() - t0:.1f}s', flush=True)


# ==========================================================================
# Stage module: stem_nn_v2.py (v2)
# ==========================================================================

'Phase 1.3b: Upgraded 1D Monotone Neural Taper Network (StemCurveNet v2) fusing stem_cyl_v2,\nintensity-gated bark & relaxed upper-crown fits (stem_cyl_v3), and 3D occupied voxel CPA/volume.\n\nSaves preds/stem_nn_v2.npz (strict 5f, Unseen-Group, and full-train test predictions).\nUsage: python src/stem_nn_v2.py --save\n'

DZ_v2 = DZ_v1

MAX_LEN_v2 = MAX_LEN_v1

def build_fise_v2_tensor(tid, t, cyl2_d, cyl3_d, qp_t, whorl_h, grid_z=None):
    if grid_z is None:
        grid_z = np.arange(0.0, MAX_LEN_v2 * DZ_v2 - 1e-06, DZ_v2)
    X1, tap_adapt, mask = build_fise_tree_tensor(tid, t, cyl2_d, qp_t, whorl_h, grid_z)
    gz = cyl2_d[f'{tid}_gz']
    f3 = cyl3_d[f'{tid}_f3']
    g3 = cyl3_d[f'{tid}_g3']
    f3_i = np.column_stack([np.interp(grid_z, gz, f3[:, j]) for j in range(f3.shape[1])])
    H = float(t['H'])
    rem = np.clip((H - grid_z) / max(0.75 * H, 0.5), 0.0, 2.0)
    extra = np.column_stack([f3_i[:, 4] - tap_adapt, f3_i[:, 5] - tap_adapt, f3_i[:, 7] - tap_adapt, f3_i[:, 8] - tap_adapt, f3_i[:, 11] - tap_adapt, f3_i[:, 2] - tap_adapt, f3_i[:, 6], f3_i[:, 10], f3_i[:, 13], f3_i[:, 14], f3_i[:, 15] / 5.0, f3_i[:, 16] / 5.0, g3[1] / 5.0 * rem ** 0.72]).astype(np.float32) * mask[:, None]
    return (np.hstack([X1, extra]).astype(np.float32), tap_adapt, mask)

def main_v2():
    t0 = time.time()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'StemCurveNet v2 device={dev}', flush=True)
    trees = SD.load('train')
    test = SD.load('test')
    refs2, _ = ES.read_refs(ES.V2)
    c2_tr = S3.load_c2('train')
    fise_tr = sorted([t for t in trees if SD.source_of(t) in ('FI', 'SE') and t in refs2])
    qp_tr = S3.extract_fise_qprof('train', fise_tr, c2_tr)
    cyl2_tr = np.load(ROOT / 'preds' / 'stem_cyl_v2_train.npz')
    cyl3_tr = np.load(ROOT / 'preds' / 'stem_cyl_v3_train.npz')
    oof_w = dict(np.load(ROOT / 'preds' / 'oof_v11_pure.npz'))
    items = {}
    for tid in fise_tr:
        X, b, m = build_fise_v2_tensor(tid, trees[tid], cyl2_tr, cyl3_tr, qp_tr[tid], oof_w[tid])
        items[tid] = (X, b, m, trees[tid])
    profs_5f = {}
    split_5f = {t: zlib.crc32(t.encode()) % 5 for t in fise_tr}
    for sv in sorted(set(split_5f.values())):
        tr = [t for t in fise_tr if split_5f[t] != sv]
        va = [t for t in fise_tr if split_5f[t] == sv]
        profs_5f.update(train_predict_split(tr, va, items, refs2, epochs=95, seeds=(0, 1, 2), dev=dev))
    for src in ('FI', 'SE'):
        e = np.concatenate([ES.eval_points(refs2[t], profs_5f[t])[0] for t in fise_tr if SD.source_of(t) == src])
        print(f'  StemCurveNet-v2 5f  {src}: rmse={np.sqrt(np.mean(e ** 2)):.5f} bias={np.mean(e):+.5f}', flush=True)
    profs_grp = {}
    split_grp = {t: EV7.group_of(t) for t in fise_tr}
    for sv in sorted(set(split_grp.values())):
        tr = [t for t in fise_tr if split_grp[t] != sv]
        va = [t for t in fise_tr if split_grp[t] == sv]
        profs_grp.update(train_predict_split(tr, va, items, refs2, epochs=95, seeds=(0, 1, 2), dev=dev))
    for src in ('FI', 'SE'):
        e = np.concatenate([ES.eval_points(refs2[t], profs_grp[t])[0] for t in fise_tr if SD.source_of(t) == src])
        print(f'  StemCurveNet-v2 grp {src}: rmse={np.sqrt(np.mean(e ** 2)):.5f} bias={np.mean(e):+.5f}', flush=True)
    c2_te = S3.load_c2('test')
    fise_te = sorted([t for t in test if SD.source_of(t) in ('FI', 'SE')])
    qp_te = S3.extract_fise_qprof('test', fise_te, c2_te)
    cyl2_te = np.load(ROOT / 'preds' / 'stem_cyl_v2_test.npz')
    cyl3_te = np.load(ROOT / 'preds' / 'stem_cyl_v3_test.npz')
    te_w = dict(np.load(ROOT / 'preds' / 'test_heat_v11_pure.npz'))
    items_all = dict(items)
    for tid in fise_te:
        X, b, m = build_fise_v2_tensor(tid, test[tid], cyl2_te, cyl3_te, qp_te[tid], te_w[tid])
        items_all[tid] = (X, b, m, test[tid])
    profs_te = train_predict_split(fise_tr, fise_te, items_all, refs2, epochs=95, seeds=(0, 1, 2), dev=dev)
    save_d = {}
    for tid, (zz, D) in profs_5f.items():
        save_d[f'5f_z_{tid}'] = zz.astype(np.float32)
        save_d[f'5f_d_{tid}'] = D.astype(np.float32)
    for tid, (zz, D) in profs_grp.items():
        save_d[f'grp_z_{tid}'] = zz.astype(np.float32)
        save_d[f'grp_d_{tid}'] = D.astype(np.float32)
    for tid, (zz, D) in profs_te.items():
        save_d[f'te_z_{tid}'] = zz.astype(np.float32)
        save_d[f'te_d_{tid}'] = D.astype(np.float32)
    np.savez_compressed(ROOT / 'preds' / 'stem_nn_v2.npz', **save_d)
    print(f'Saved preds/stem_nn_v2.npz in {time.time() - t0:.1f}s', flush=True)


# ==========================================================================
# Stage module: stem_nn_v3.py (v3)
# ==========================================================================

os.environ['PYTHONWARNINGS'] = 'ignore'

torch.backends.cudnn.benchmark = False

def main_v3():
    t0 = time.time()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'StemCurveNet v3 device={dev}', flush=True)
    trees = SD.load('train')
    test = SD.load('test')
    refs2, _ = ES.read_refs(ES.V2)
    c2_tr = S3.load_c2('train')
    c2_te = S3.load_c2('test')
    fise_tr = sorted([t for t in trees if SD.source_of(t) in ('FI', 'SE') and t in refs2])
    fise_te = sorted([t for t in test if SD.source_of(t) in ('FI', 'SE')])
    qp_tr = S3.extract_fise_qprof('train', fise_tr, c2_tr)
    qp_te = S3.extract_fise_qprof('test', fise_te, c2_te)
    cyl4_tr = np.load(ROOT / 'preds' / 'stem_cyl_v4_train.npz')
    cyl4_te = np.load(ROOT / 'preds' / 'stem_cyl_v4_test.npz')
    oof_w = dict(np.load(ROOT / 'preds' / 'oof_v14_pure.npz'))
    te_w = dict(np.load(ROOT / 'preds' / 'test_heat_v14_pure.npz'))
    items_all = {}
    for tid in fise_tr:
        X, b, m = build_fise_v2_tensor(tid, trees[tid], cyl4_tr, cyl4_tr, qp_tr[tid], oof_w[tid])
        items_all[tid] = (X, b, m, trees[tid])
    for tid in fise_te:
        X, b, m = build_fise_v2_tensor(tid, test[tid], cyl4_te, cyl4_te, qp_te[tid], te_w[tid])
        items_all[tid] = (X, b, m, test[tid])
    profs_5f = {}
    te_acc = {t: [] for t in fise_te}
    split_5f = {t: zlib.crc32(t.encode()) % 5 for t in fise_tr}
    for sv in sorted(set(split_5f.values())):
        tr = [t for t in fise_tr if split_5f[t] != sv]
        va = [t for t in fise_tr if split_5f[t] == sv]
        fold_preds = train_predict_split(tr, va + fise_te, items_all, refs2, epochs=95, seeds=(0, 1, 2), dev=dev)
        for t in va:
            profs_5f[t] = fold_preds[t]
        for t in fise_te:
            te_acc[t].append(fold_preds[t][1])
    profs_te = {}
    for t in fise_te:
        zz = ES.grid(test[t], 0.5)
        D_avg = np.mean(te_acc[t], axis=0)
        profs_te[t] = (zz, ES.iso_dec(np.maximum(D_avg, 0.005), np.ones(len(zz))))
    for src in ('FI', 'SE'):
        e = np.concatenate([ES.eval_points(refs2[t], profs_5f[t])[0] for t in fise_tr if SD.source_of(t) == src])
        print(f'  StemCurveNet-v3 5f  {src}: rmse={np.sqrt(np.mean(e ** 2)):.5f} bias={np.mean(e):+.5f}', flush=True)
    profs_grp = {}
    split_grp = {t: EV7.group_of(t) for t in fise_tr}
    for sv in sorted(set(split_grp.values())):
        tr = [t for t in fise_tr if split_grp[t] != sv]
        va = [t for t in fise_tr if split_grp[t] == sv]
        profs_grp.update(train_predict_split(tr, va, items_all, refs2, epochs=95, seeds=(0, 1, 2), dev=dev))
    for src in ('FI', 'SE'):
        e = np.concatenate([ES.eval_points(refs2[t], profs_grp[t])[0] for t in fise_tr if SD.source_of(t) == src])
        print(f'  StemCurveNet-v3 grp {src}: rmse={np.sqrt(np.mean(e ** 2)):.5f} bias={np.mean(e):+.5f}', flush=True)
    save_d = {}
    for tid, (zz, D) in profs_5f.items():
        save_d[f'5f_z_{tid}'] = zz.astype(np.float32)
        save_d[f'5f_d_{tid}'] = D.astype(np.float32)
    for tid, (zz, D) in profs_grp.items():
        save_d[f'grp_z_{tid}'] = zz.astype(np.float32)
        save_d[f'grp_d_{tid}'] = D.astype(np.float32)
    for tid, (zz, D) in profs_te.items():
        save_d[f'te_z_{tid}'] = zz.astype(np.float32)
        save_d[f'te_d_{tid}'] = D.astype(np.float32)
    np.savez_compressed(ROOT / 'preds' / 'stem_nn_v3.npz', **save_d)
    print(f'Saved preds/stem_nn_v3.npz in {time.time() - t0:.1f}s', flush=True)


# ==========================================================================
# Stage module: stem_nn_v4.py (v4)
# ==========================================================================

'Phase 4.2: Dual-CV StemCurveNet-v4 (FI/SE with c5 + wood3d + v15 whorls) & StemCurveNet-NO.\n\nTrains two GPU neural stem-profile models strictly under BOTH 5-fold Tree-CV and Unseen-Group CV:\n  1. `StemCurveNet-v4` (`preds/stem_nn_v4.npz`) for FI & SE:\n     Extends `StemCurveNet-v3` with 14 `stem_cyl_v5` features (`c50_w3d`, caliper widths, sway ecc,\n     wood fraction), 4 relative caliper deltas vs prior `b`, 4 `wood3d_prof` channels, and 2 `v15`\n     whorl heatmap channels (split-matched `oof_*_v15` for 5f/test, `oof_*_v15_grp` for LOPO/LOSO).\n  2. `StemCurveNet-NO` (`preds/stem_nn_no.npz`) for UAV NO:\n     Combines `no_feats`, `no_pipe17_feats`, `no_v3_feats`, `no_dir_feats`, split-clean Stage-1\n     priors (`5f` vs `16-plot LOPO`), and `v15` NO whorl heatmap channels.\n\nUsage:\n  e:\\coda\\.venv\\Scripts\\python.exe src/stem_nn_v4.py\n'

os.environ['PYTHONWARNINGS'] = 'ignore'

torch.backends.cudnn.benchmark = False

MAX_LEN_v4 = MAX_LEN_v2

DZ_v4 = DZ_v2

GRID_Z = np.arange(0.0, MAX_LEN_v4 * DZ_v4 - 1e-06, DZ_v4, dtype=np.float64)

def _merge_v15_heats(mode: str):
    if mode == '5f':
        fi = dict(np.load(ROOT / 'preds' / 'oof_fi_v15.npz'))
        se = dict(np.load(ROOT / 'preds' / 'oof_se_v15.npz'))
    elif mode == 'grp':
        fi = dict(np.load(ROOT / 'preds' / 'oof_fi_v15_grp.npz'))
        se = dict(np.load(ROOT / 'preds' / 'oof_se_v15_grp.npz'))
    else:
        fi = dict(np.load(ROOT / 'preds' / 'test_heat_fi_v15.npz'))
        se = dict(np.load(ROOT / 'preds' / 'test_heat_se_v15.npz'))
    merged = {}
    merged.update(fi)
    merged.update(se)
    return merged

def _whorl_feats_1d_v4(wh: np.ndarray, zb_h: np.ndarray, grid_z: np.ndarray, mask: np.ndarray) -> np.ndarray:
    w_z = np.interp(grid_z, zb_h.astype(np.float64), np.asarray(wh, dtype=np.float64)) * mask
    rev_cum = np.cumsum(w_z[::-1])[::-1] * 0.05
    return np.column_stack([w_z, rev_cum]).astype(np.float32)

def build_fise_v4_tensor(tid, t, cyl4_d, cyl5_d, w3d_d, qp_t, whorl_h, zb_h):
    X2, b, mask = build_fise_v2_tensor(tid, t, cyl4_d, cyl4_d, qp_t, whorl_h, GRID_Z)
    gz5 = cyl5_d[f'{tid}_gz'].astype(np.float64)
    f5 = cyl5_d[f'{tid}_v5_f'].astype(np.float64)
    f5_g = np.column_stack([np.interp(GRID_Z, gz5, f5[:, j]) for j in range(f5.shape[1])]) * mask[:, None]
    deltas = np.column_stack([f5_g[:, 0] - b, f5_g[:, 12] - b, f5_g[:, 3] - b, f5_g[:, 4] - b]) * mask[:, None]
    w_zb = w3d_d[f'{tid}_zb'].astype(np.float64)
    w_W = w3d_d[f'{tid}_W'].astype(np.float64)
    w_sel = np.column_stack([np.interp(GRID_Z, w_zb, w_W[:, c]) for c in (0, 1, 8, 5)]) * mask[:, None]
    wf = _whorl_feats_1d_v4(whorl_h, zb_h, GRID_Z, mask) * mask[:, None]
    X = np.concatenate([X2, f5_g, deltas, w_sel, wf], axis=1).astype(np.float32)
    assert np.all(np.isfinite(X)), f'Non-finite v4 tensor on {tid}'
    return (X, b.astype(np.float32), mask.astype(np.float32))

def _fit_stage1_priors_v4(trees, test, refs2, r, tids_eval_tr, tids_eval_te):
    tids_all = sorted(trees)
    X8, y8, _, g8, _ = SD.train_rows(trees, r)
    hx_l, hy_l, hg_l = ([], [], [])
    for tid, gr in r.groupby('TreeID'):
        if tid in trees:
            hx_l.append(EV.honly_feats(trees[tid], tid, gr.Z.values))
            hy_l.append(gr.D.values)
            hg_l += [tid] * len(gr)
    Xh, yh = (np.vstack(hx_l), np.concatenate(hy_l))

    def _fit_hgb(m_tr):
        return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, random_state=0).fit(Xh[m_tr], yh[m_tr])
    fold_t = {t: zlib.crc32(t.encode()) % 5 for t in tids_all}
    f8 = np.array([fold_t[t] for t in g8])
    fh = np.array([fold_t[t] for t in hg_l])
    m8_5 = [SD.model().fit(X8[f8 != k], y8[f8 != k]) for k in range(5)]
    mh_5 = [_fit_hgb(fh != k) for k in range(5)]
    pri5 = {}
    for t in tids_eval_tr:
        f = fold_t[t]
        F8, df = SD.feats(trees[t], t, GRID_Z)
        d8 = np.maximum(df + m8_5[f].predict(F8), 0.005)
        dh = np.maximum(mh_5[f].predict(EV.honly_feats(trees[t], t, GRID_Z)), 0.005)
        pri5[t] = (d8, dh)
    prite = {}
    for t in tids_eval_te:
        F8, df = SD.feats(test[t], t, GRID_Z)
        d8 = np.mean([np.maximum(df + m.predict(F8), 0.005) for m in m8_5], axis=0)
        dh = np.mean([np.maximum(m.predict(EV.honly_feats(test[t], t, GRID_Z)), 0.005) for m in mh_5], axis=0)
        prite[t] = (d8, dh)
    grp_t = {t: EV7.group_of(t) for t in tids_all}
    g8_grp = np.array([grp_t[t] for t in g8])
    gh_grp = np.array([grp_t[t] for t in hg_l])
    prigrp = {}
    no_groups = sorted({grp_t[t] for t in tids_eval_tr})
    for g_val in no_groups:
        m8_g = SD.model().fit(X8[g8_grp != g_val], y8[g8_grp != g_val])
        mh_g = _fit_hgb(gh_grp != g_val)
        for t in tids_eval_tr:
            if grp_t[t] != g_val:
                continue
            F8, df = SD.feats(trees[t], t, GRID_Z)
            d8 = np.maximum(df + m8_g.predict(F8), 0.005)
            dh = np.maximum(mh_g.predict(EV.honly_feats(trees[t], t, GRID_Z)), 0.005)
            prigrp[t] = (d8, dh)
    return (pri5, prigrp, prite)

def build_no_tensor(tid, t, no_rich_t, c4_no, nv3_no, d8, dh, whorl_h, zb_h):
    H = float(t['H'])
    mask = (GRID_Z <= H + 0.5).astype(np.float32)
    Fs3 = S3.no_feats(t, no_rich_t, GRID_Z, d8, dh)
    F17 = S7.no_pipe17_feats(tid, t, no_rich_t, c4_no, GRID_Z, d8, dh)
    Fv3 = S9.no_v3_feats(tid, t, no_rich_t, nv3_no, GRID_Z, d8, dh)
    Fnd = S11.no_dir_feats(F17, Fv3)
    wf = _whorl_feats_1d_v4(whorl_h, zb_h, GRID_Z, mask)
    X = np.concatenate([Fs3, F17, Fv3, Fnd, wf], axis=1).astype(np.float32) * mask[:, None]
    b = ES.iso_dec(np.maximum(0.6 * d8 + 0.4 * dh, 0.005), np.ones(len(GRID_Z))).astype(np.float32)
    assert np.all(np.isfinite(X)) and np.all(np.isfinite(b)), f'Non-finite NO tensor on {tid}'
    return (X, b, mask)

def _save_nn_npz(path: Path, profs_5f, profs_grp, profs_te):
    save_d = {}
    for pfx, profs in (('5f', profs_5f), ('grp', profs_grp), ('te', profs_te)):
        for tid, (zz, D) in profs.items():
            save_d[f'{pfx}_z_{tid}'] = zz.astype(np.float32)
            save_d[f'{pfx}_d_{tid}'] = D.astype(np.float32)
    np.savez_compressed(path, **save_d)

def main_v4():
    t0 = time.time()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'stem_nn_v4 device={dev}', flush=True)
    trees = SD.load('train')
    test = SD.load('test')
    refs2, r = ES.read_refs(ES.V2)
    c2_tr = S3.load_c2('train')
    c2_te = S3.load_c2('test')
    fise_tr = sorted((t for t in trees if SD.source_of(t) in ('FI', 'SE') and t in refs2))
    fise_te = sorted((t for t in test if SD.source_of(t) in ('FI', 'SE')))
    qp_tr = S3.extract_fise_qprof('train', fise_tr, c2_tr)
    qp_te = S3.extract_fise_qprof('test', fise_te, c2_te)
    c4_tr = dict(np.load(ROOT / 'preds' / 'stem_cyl_v4_train.npz'))
    c4_te = dict(np.load(ROOT / 'preds' / 'stem_cyl_v4_test.npz'))
    c5_tr = dict(np.load(ROOT / 'preds' / 'stem_cyl_v5_train.npz'))
    c5_te = dict(np.load(ROOT / 'preds' / 'stem_cyl_v5_test.npz'))
    w3_tr = dict(np.load(ROOT / 'preds' / 'wood3d_prof_train.npz'))
    w3_te = dict(np.load(ROOT / 'preds' / 'wood3d_prof_test.npz'))
    wh5_tr = _merge_v15_heats('5f')
    whg_tr = _merge_v15_heats('grp')
    wh_te = _merge_v15_heats('test')
    items_5f = {}
    items_grp = {}
    for tid in fise_tr:
        zb_t = c2_tr[tid]['zb']
        X5, b5, m5 = build_fise_v4_tensor(tid, trees[tid], c4_tr, c5_tr, w3_tr, qp_tr[tid], wh5_tr[tid], zb_t)
        Xg, bg, mg = build_fise_v4_tensor(tid, trees[tid], c4_tr, c5_tr, w3_tr, qp_tr[tid], whg_tr[tid], zb_t)
        items_5f[tid] = (X5, b5, m5, trees[tid])
        items_grp[tid] = (Xg, bg, mg, trees[tid])
    for tid in fise_te:
        zb_t = c2_te[tid]['zb']
        Xt, bt, mt = build_fise_v4_tensor(tid, test[tid], c4_te, c5_te, w3_te, qp_te[tid], wh_te[tid], zb_t)
        items_5f[tid] = (Xt, bt, mt, test[tid])
    split_5f = {t: zlib.crc32(t.encode()) % 5 for t in fise_tr}
    profs_5f = {}
    te_acc = {t: [] for t in fise_te}
    for sv in range(5):
        tr = [t for t in fise_tr if split_5f[t] != sv]
        va = [t for t in fise_tr if split_5f[t] == sv]
        fp = train_predict_split(tr, va + fise_te, items_5f, refs2, epochs=95, seeds=(0, 1, 2), dev=dev)
        for t in va:
            profs_5f[t] = fp[t]
        for t in fise_te:
            te_acc[t].append(fp[t][1])
    profs_te = {}
    for t in fise_te:
        zz = ES.grid(test[t], 0.5)
        D_avg = np.mean(te_acc[t], axis=0)
        profs_te[t] = (zz, ES.iso_dec(np.maximum(D_avg, 0.005), np.ones(len(zz))))
    split_grp = {t: EV7.group_of(t) for t in fise_tr}
    profs_grp = {}
    for sv in sorted(set(split_grp.values())):
        tr = [t for t in fise_tr if split_grp[t] != sv]
        va = [t for t in fise_tr if split_grp[t] == sv]
        profs_grp.update(train_predict_split(tr, va, items_grp, refs2, epochs=95, seeds=(0, 1, 2), dev=dev))
    for src in ('FI', 'SE'):
        e5 = np.concatenate([ES.eval_points(refs2[t], profs_5f[t])[0] for t in fise_tr if SD.source_of(t) == src])
        eg = np.concatenate([ES.eval_points(refs2[t], profs_grp[t])[0] for t in fise_tr if SD.source_of(t) == src])
        print(f'  StemCurveNet-v4 {src} | 5f rmse={np.sqrt(np.mean(e5 ** 2)):.5f} bias={np.mean(e5):+.5f} | grp rmse={np.sqrt(np.mean(eg ** 2)):.5f} bias={np.mean(eg):+.5f}', flush=True)
    _save_nn_npz(ROOT / 'preds' / 'stem_nn_v4.npz', profs_5f, profs_grp, profs_te)
    no_tr = sorted((t for t in trees if SD.source_of(t) == 'NO' and t in refs2))
    no_te = sorted((t for t in test if SD.source_of(t) == 'NO'))
    no_d_tr = S3.extract_no_rich('train', no_tr, c2_tr)
    no_d_te = S3.extract_no_rich('test', no_te, c2_te)
    c4_no_tr = dict(np.load(ROOT / 'preds' / 'no_stem_c4_train.npz'))
    c4_no_te = dict(np.load(ROOT / 'preds' / 'no_stem_c4_test.npz'))
    for tid in no_te:
        g_arr = c4_no_te[f'{tid}_g'].copy()
        g_arr[13] = min(float(g_arr[13]), 0.2)
        c4_no_te[f'{tid}_g'] = g_arr
    nv3_tr = dict(np.load(ROOT / 'preds' / 'no_stem_v3_train.npz'))
    nv3_te = dict(np.load(ROOT / 'preds' / 'no_stem_v3_test.npz'))
    wno_tr = dict(np.load(ROOT / 'preds' / 'oof_no_v15.npz'))
    wno_te = dict(np.load(ROOT / 'preds' / 'test_heat_no_v15.npz'))
    pri5, prigrp, prite = _fit_stage1_priors_v4(trees, test, refs2, r, no_tr, no_te)
    no_items_5f, no_items_grp = ({}, {})
    for t in no_tr:
        zb_n = np.load(ROOT / 'cache_no' / 'train' / f'{t}.npz')['zb']
        no_items_5f[t] = build_no_tensor(t, trees[t], no_d_tr[t], c4_no_tr, nv3_tr, *pri5[t], wno_tr[t], zb_n) + (trees[t],)
        no_items_grp[t] = build_no_tensor(t, trees[t], no_d_tr[t], c4_no_tr, nv3_tr, *prigrp[t], wno_tr[t], zb_n) + (trees[t],)
    for t in no_te:
        zb_n = np.load(ROOT / 'cache_no' / 'test' / f'{t}.npz')['zb']
        no_items_5f[t] = build_no_tensor(t, test[t], no_d_te[t], c4_no_te, nv3_te, *prite[t], wno_te[t], zb_n) + (test[t],)
    no_sp5 = {t: zlib.crc32(t.encode()) % 5 for t in no_tr}
    no_p5 = {}
    no_te_acc = {t: [] for t in no_te}
    for sv in range(5):
        tr = [t for t in no_tr if no_sp5[t] != sv]
        va = [t for t in no_tr if no_sp5[t] == sv]
        fp = train_predict_split(tr, va + no_te, no_items_5f, refs2, epochs=90, seeds=(0, 1, 2), dev=dev)
        for t in va:
            no_p5[t] = fp[t]
        for t in no_te:
            no_te_acc[t].append(fp[t][1])
    no_pte = {}
    for t in no_te:
        zz = ES.grid(test[t], 0.5)
        D_avg = np.mean(no_te_acc[t], axis=0)
        no_pte[t] = (zz, ES.iso_dec(np.maximum(D_avg, 0.005), np.ones(len(zz))))
    no_spg = {t: EV7.group_of(t) for t in no_tr}
    no_pgrp = {}
    for sv in sorted(set(no_spg.values())):
        tr = [t for t in no_tr if no_spg[t] != sv]
        va = [t for t in no_tr if no_spg[t] == sv]
        no_pgrp.update(train_predict_split(tr, va, no_items_grp, refs2, epochs=90, seeds=(0, 1, 2), dev=dev))
    e5_no = np.concatenate([ES.eval_points(refs2[t], no_p5[t])[0] for t in no_tr])
    eg_no = np.concatenate([ES.eval_points(refs2[t], no_pgrp[t])[0] for t in no_tr])
    print(f'  StemCurveNet-NO NO  | 5f rmse={np.sqrt(np.mean(e5_no ** 2)):.5f} bias={np.mean(e5_no):+.5f} | LOPO rmse={np.sqrt(np.mean(eg_no ** 2)):.5f} bias={np.mean(eg_no):+.5f}', flush=True)
    _save_nn_npz(ROOT / 'preds' / 'stem_nn_no.npz', no_p5, no_pgrp, no_pte)
    print(f'Saved stem_nn_v4.npz and stem_nn_no.npz in {time.time() - t0:.1f}s', flush=True)


# ==========================================================================
# Stage module: stem_nn_v5.py (v5)
# ==========================================================================

'Phase 4A (v16): 0%-Intensity Scale-Invariant StemCurveNet-v5 (FI/SE) & StemCurveNet-NO-v2 (NO).\n\nKey design guarantees:\n1. Strictly 0% .laz intensity across every tensor channel (drops cyl4 f3[:, 13:15] and nv3 prof[:, 7]).\n2. Dimensionless scale-invariant representations (diameter ratios normalized by tree anchor,\n   relative height z/H & (1-z/H)^0.72, zero raw z or H in meters).\n3. Multiplicative log-ratio head `d_res = anchor * exp(0.45 * tanh(res))` blended with a normalized\n   top-down monotone taper branch `d_mono = anchor_dbh * (r_mono + d_tip_rel)`.\n4. Diameter-scale jitter training augmentation (`s ~ Uniform(0.70, 1.15)` FI/SE, `(0.75, 1.15)` NO)\n   so thinner test stems extrapolate cleanly without positive upper-crown bias.\n5. Split-matched v16_pure whorl heatmaps (`oof_v16_pure` / `_grp`, `test_heat_v16_pure`).\n\nUsage:\n  e:\\coda\\.venv\\Scripts\\python.exe src/stem_nn_v5.py\n'

os.environ['PYTHONWARNINGS'] = 'ignore'

torch.backends.cudnn.benchmark = False

DZ_v5 = DZ_v1

MAX_LEN_v5 = MAX_LEN_v1

class StemCurveNetV5(nn.Module):
    """Scale-invariant 1D ResUNet + BiGRU with multiplicative log-ratio & monotone branches."""

    def __init__(self, c_in: int, w: int=48, drop: float=0.18):
        super().__init__()
        self.inp = nn.Sequential(nn.Conv1d(c_in, w, 5, padding=2), nn.GroupNorm(8, w), nn.GELU())
        self.enc1 = nn.Sequential(ResBlock1D(w, 1, drop), ResBlock1D(w, 2, drop))
        self.d1 = nn.Conv1d(w, w, 4, stride=2, padding=1)
        self.enc2 = nn.Sequential(ResBlock1D(w, 1, drop), ResBlock1D(w, 2, drop))
        self.d2 = nn.Conv1d(w, w, 4, stride=2, padding=1)
        self.bot = nn.Sequential(ResBlock1D(w, 1, drop), ResBlock1D(w, 2, drop))
        self.gru = nn.GRU(w, w // 2, batch_first=True, bidirectional=True)
        self.gn = nn.GroupNorm(8, w)
        self.u2 = nn.ConvTranspose1d(w, w, 4, stride=2, padding=1)
        self.m2 = nn.Conv1d(2 * w, w, 3, padding=1)
        self.u1 = nn.ConvTranspose1d(w, w, 4, stride=2, padding=1)
        self.m1 = nn.Conv1d(2 * w, w, 3, padding=1)
        self.dec = ResBlock1D(w, 1, drop)
        self.head_res = nn.Conv1d(w, 1, 3, padding=1)
        self.head_dec = nn.Conv1d(w, 1, 3, padding=1)
        self.head_tip = nn.Linear(w, 1)

    def forward(self, x, anchor, anchor_dbh, mask_tree):
        """x: (B, C, L), anchor: (B, L), anchor_dbh: (B,), mask_tree: (B, L)."""
        h0 = self.inp(x)
        s1 = self.enc1(h0)
        s2 = self.enc2(F.gelu(self.d1(s1)))
        b = self.bot(F.gelu(self.d2(s2)))
        bg, _ = self.gru(b.transpose(1, 2))
        b = b + self.gn(bg.transpose(1, 2))
        u2 = F.gelu(self.m2(torch.cat([self.u2(b), s2], dim=1)))
        u1 = F.gelu(self.m1(torch.cat([self.u1(u2), s1], dim=1)))
        h = self.dec(u1)
        delta = 0.45 * torch.tanh(self.head_res(h).squeeze(1))
        d_res = anchor * torch.exp(delta)
        raw_dec = F.softplus(self.head_dec(h).squeeze(1) - 3.5) * mask_tree * 0.15
        r_mono = torch.flip(torch.cumsum(torch.flip(raw_dec, dims=[1]), dim=1), dims=[1])
        m_sum = mask_tree.sum(dim=1, keepdim=True).clamp(min=1.0)
        h_pool = (h * mask_tree.unsqueeze(1)).sum(dim=2) / m_sum
        d_tip_rel = F.softplus(self.head_tip(h_pool) - 3.5) * 0.1 + 0.01
        d_mono = anchor_dbh.unsqueeze(1) * (r_mono + d_tip_rel)
        pred = torch.clamp(0.55 * d_res + 0.45 * d_mono, min=0.002)
        return (pred, d_mono)

def _whorl_feats_1d_v5(wh: np.ndarray, zb_h: np.ndarray, grid_z: np.ndarray, mask: np.ndarray) -> np.ndarray:
    zb = zb_h.astype(np.float64)
    w_raw = np.asarray(wh, dtype=np.float64)
    if len(w_raw) != len(zb):
        zb = np.linspace(float(zb[0]), float(zb[-1]), len(w_raw))
    w_s3 = gaussian_filter1d(w_raw.astype(np.float32), sigma=3.0).astype(np.float64)
    w_s8 = gaussian_filter1d(w_raw.astype(np.float32), sigma=8.0).astype(np.float64)
    wz3 = np.interp(grid_z, zb, w_s3) * mask
    wz8 = np.interp(grid_z, zb, w_s8) * mask
    rev_cum = np.cumsum(wz3[::-1])[::-1] * 0.05
    return np.column_stack([wz3, wz8, rev_cum]).astype(np.float32)

def _ratio(d_col: np.ndarray, anchor: np.ndarray, lo: float=-1.5, hi: float=1.5) -> np.ndarray:
    return np.clip(d_col / anchor - 1.0, lo, hi).astype(np.float32)

def build_fise_v5_tensor(tid, t, cyl4_d, cyl5_d, w3d_d, qp_t, whorl_h, zb_h):
    """Build strictly 0%-intensity, multiplicatively scale-invariant FI/SE tensor."""
    H = max(float(t['H']), 1.0)
    mask = (GRID_Z <= H + 0.5).astype(np.float32)
    gz = cyl4_d[f'{tid}_gz'].astype(np.float64)
    gf = cyl4_d[f'{tid}_feats'].astype(np.float64)
    f3 = cyl4_d[f'{tid}_f3'].astype(np.float64)
    ab = cyl4_d[f'{tid}_taper_ab'].astype(np.float64)
    pz = cyl4_d[f'{tid}_pz'].astype(np.float64)
    pp = cyl4_d[f'{tid}_pipe_prof'].astype(np.float64)
    pg = cyl4_d[f'{tid}_pipe_glob'].astype(np.float64)
    g3 = cyl4_d[f'{tid}_g3'].astype(np.float64)
    gf_g = np.column_stack([np.interp(GRID_Z, gz, gf[:, j]) for j in range(gf.shape[1])])
    f3_g = np.column_stack([np.interp(GRID_Z, gz, f3[:, j]) for j in range(f3.shape[1])])
    pp_g = np.column_stack([np.interp(GRID_Z, pz, pp[:, j]) for j in range(pp.shape[1])])
    gz5 = cyl5_d[f'{tid}_gz'].astype(np.float64)
    f5 = cyl5_d[f'{tid}_v5_f'].astype(np.float64)
    f5_g = np.column_stack([np.interp(GRID_Z, gz5, f5[:, j]) for j in range(f5.shape[1])])
    dsr = 2.0 * np.interp(GRID_Z, t['sz'], t['sr'])
    srel = np.interp(GRID_Z, t['sz'], t['srel'])
    qz, qq = qp_t
    qp_g = np.column_stack([np.interp(GRID_Z, qz, qq[:, j]) for j in range(3)])
    zr = GRID_Z / H
    rem = np.clip(1.0 - zr, 0.0, 2.0)
    rem_t = np.clip((H - GRID_Z) / max(0.75 * H, 0.5), 0.0, 2.0)
    tap_adapt = ab[0] * rem_t ** ab[1]
    tap_72 = ab[0] * rem_t ** 0.72
    u = np.clip(zr, 0.0, 1.0)
    xk = np.clip((1.0 - np.sqrt(u)) / (1.0 - np.sqrt(0.1)), 0.0, 1.6)
    kozak = ab[2] * xk ** 0.85
    anchor = ES.iso_dec(np.maximum(0.5 * tap_adapt + 0.5 * gf_g[:, 9], 0.015), np.ones(MAX_LEN_v5)).astype(np.float64)
    anchor_dbh = max(float(np.interp(1.3, GRID_Z, anchor)), 0.02)
    w_zb = w3d_d[f'{tid}_zb'].astype(np.float64)
    w_W = w3d_d[f'{tid}_W'].astype(np.float64)
    w_sel = np.column_stack([np.interp(GRID_Z, w_zb, w_W[:, c]) for c in (0, 1, 5, 8)])
    wf = _whorl_feats_1d_v5(whorl_h, zb_h, GRID_Z, mask)
    cols = [*[_ratio(gf_g[:, j], anchor) for j in (0, 1, 2, 3, 9, 10)], gf_g[:, 4], gf_g[:, 5], np.clip(gf_g[:, 6] / anchor, 0.0, 2.0), np.clip(gf_g[:, 7] / anchor, 0.0, 2.0), gf_g[:, 8], *[_ratio(f3_g[:, j], anchor) for j in (4, 5, 7, 8, 11, 2)], f3_g[:, 6], f3_g[:, 10], np.clip(f3_g[:, 15] / max(float(g3[0]), 0.1), 0.0, 2.0), np.clip(f3_g[:, 16] / max(float(g3[1]), 0.1), 0.0, 2.0), *[_ratio(f5_g[:, j], anchor) for j in (0, 1, 2, 3, 4, 5, 12, 13)], f5_g[:, 6], _ratio(f5_g[:, 7], anchor), f5_g[:, 8], f5_g[:, 9], f5_g[:, 10], np.clip(f5_g[:, 11] / anchor, 0.0, 2.0), _ratio(dsr, anchor), srel, *[_ratio(qp_g[:, j], anchor) for j in range(3)], _ratio(tap_adapt, anchor), _ratio(tap_72, anchor), _ratio(kozak, anchor), pp_g[:, 0], pp_g[:, 1], pp_g[:, 2], np.clip(pp_g[:, 3] / max(float(pp_g[0, 3]), 0.1), 0.0, 2.0), pp_g[:, 4], w_sel[:, 0], w_sel[:, 1], w_sel[:, 2], w_sel[:, 3], wf[:, 0], wf[:, 1], wf[:, 2], np.clip(zr, 0.0, 1.5), np.clip(rem, 0.0, 1.0), np.clip(rem, 0.0, 1.0) ** 0.72, (GRID_Z >= pg[4]).astype(np.float32), np.full(MAX_LEN_v5, 1.0 if SD.source_of(tid) == 'SE' else 0.0, dtype=np.float32), mask]
    X = np.column_stack(cols).astype(np.float32) * mask[:, None]
    assert np.all(np.isfinite(X)), f'Non-finite v5 FI/SE tensor on {tid}'
    return (X, anchor.astype(np.float32), np.float32(anchor_dbh), mask)

def _fit_stage1_priors_v5(trees, test, r, tids_eval_tr, tids_eval_te):
    tids_all = sorted(trees)
    X8, y8, _, g8, _ = SD.train_rows(trees, r)
    hx_l, hy_l, hg_l = ([], [], [])
    for tid, gr in r.groupby('TreeID'):
        if tid in trees:
            hx_l.append(EV.honly_feats(trees[tid], tid, gr.Z.values))
            hy_l.append(gr.D.values)
            hg_l += [tid] * len(gr)
    Xh, yh = (np.vstack(hx_l), np.concatenate(hy_l))

    def _fit_hgb(m_tr):
        return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, random_state=0).fit(Xh[m_tr], yh[m_tr])
    fold_t = {t: zlib.crc32(t.encode()) % 5 for t in tids_all}
    f8 = np.array([fold_t[t] for t in g8])
    fh = np.array([fold_t[t] for t in hg_l])
    m8_5 = [SD.model().fit(X8[f8 != k], y8[f8 != k]) for k in range(5)]
    mh_5 = [_fit_hgb(fh != k) for k in range(5)]
    pri5 = {}
    for t in tids_eval_tr:
        f = fold_t[t]
        F8, df = SD.feats(trees[t], t, GRID_Z)
        d8 = np.maximum(df + m8_5[f].predict(F8), 0.005)
        dh = np.maximum(mh_5[f].predict(EV.honly_feats(trees[t], t, GRID_Z)), 0.005)
        pri5[t] = (d8, dh)
    prite = {}
    for t in tids_eval_te:
        F8, df = SD.feats(test[t], t, GRID_Z)
        d8 = np.mean([np.maximum(df + m.predict(F8), 0.005) for m in m8_5], axis=0)
        dh = np.mean([np.maximum(m.predict(EV.honly_feats(test[t], t, GRID_Z)), 0.005) for m in mh_5], axis=0)
        prite[t] = (d8, dh)
    grp_t = {t: EV7.group_of(t) for t in tids_all}
    g8_grp = np.array([grp_t[t] for t in g8])
    gh_grp = np.array([grp_t[t] for t in hg_l])
    prigrp = {}
    for g_val in sorted({grp_t[t] for t in tids_eval_tr}):
        m8_g = SD.model().fit(X8[g8_grp != g_val], y8[g8_grp != g_val])
        mh_g = _fit_hgb(gh_grp != g_val)
        for t in tids_eval_tr:
            if grp_t[t] != g_val:
                continue
            F8, df = SD.feats(trees[t], t, GRID_Z)
            d8 = np.maximum(df + m8_g.predict(F8), 0.005)
            dh = np.maximum(mh_g.predict(EV.honly_feats(trees[t], t, GRID_Z)), 0.005)
            prigrp[t] = (d8, dh)
    return (pri5, prigrp, prite)

def build_no_v2_tensor(tid, t, no_rich_t, c4_no, nv3_no, d8, dh, whorl_h, zb_h):
    """Build strictly 0%-intensity, scale-invariant UAV NO tensor (excludes nv3 prof[:, 7])."""
    H = max(float(t['H']), 1.0)
    mask = (GRID_Z <= H + 0.5).astype(np.float32)
    anchor = ES.iso_dec(np.maximum(0.6 * d8 + 0.4 * dh, 0.015), np.ones(MAX_LEN_v5)).astype(np.float64)
    anchor_dbh = max(float(np.interp(1.3, GRID_Z, anchor)), 0.02)
    zr = GRID_Z / H
    rem = np.clip(1.0 - zr, 0.0, 1.5)
    r50 = rem ** 0.5
    r72 = rem ** 0.72
    r90 = rem ** 0.9
    u = np.clip(zr, 0.0, 1.0)
    xk = np.clip((1.0 - np.sqrt(u)) / (1.0 - np.sqrt(0.1)), 0.0, 1.6)
    lq = S3.no_local_q(t, no_rich_t, GRID_Z)
    dsr = 2.0 * np.interp(GRID_Z, t['sz'], t['sr'])
    srel = np.interp(GRID_Z, t['sz'], t['srel'])
    qf = no_rich_t['glob']
    ng = c4_no[f'{tid}_g']
    nz, nf = (c4_no[f'{tid}_z'], c4_no[f'{tid}_f'])
    nf21 = np.interp(GRID_Z, nz, nf[:, 21])
    nf25 = np.interp(GRID_Z, nz, nf[:, 25])
    nf21_n = np.clip(nf21 / max(float(nf21.max()), 0.1), 0.0, 2.0)
    nf25_n = np.clip(nf25 / max(float(nf25.max()), 0.1), 0.0, 2.0)
    pz = nv3_no[f'{tid}_gz']
    pf = nv3_no[f'{tid}_prof']
    gv3 = nv3_no[f'{tid}_glob']
    pv = np.column_stack([np.interp(GRID_Z, pz, pf[:, j]) for j in range(7)])
    pv_n = np.column_stack([np.clip(pv[:, j] / max(float(pv[:, j].max()), 0.1), 0.0, 2.0) for j in range(7)])
    wf = _whorl_feats_1d_v5(whorl_h, zb_h, GRID_Z, mask)
    cols = [_ratio(d8, anchor), _ratio(dh, anchor), _ratio(dsr, anchor), srel, _ratio(lq[:, 0], anchor), _ratio(lq[:, 1], anchor), lq[:, 2], lq[:, 3], *[_ratio(float(gv3[j]) * r72, anchor) for j in (10, 11, 12)], *[_ratio(float(qf[j]) * r72, anchor) for j in (1, 8, 11, 15)], *[_ratio(float(ng[j]) * r72, anchor) for j in (7, 8, 13)], *[pv_n[:, j] for j in range(7)], nf21_n, nf25_n, np.full(MAX_LEN_v5, float(gv3[10]) / anchor_dbh - 1.0, dtype=np.float32), np.full(MAX_LEN_v5, float(gv3[11]) / anchor_dbh - 1.0, dtype=np.float32), *[np.full(MAX_LEN_v5, float(gv3[j]), dtype=np.float32) for j in range(13, 19)], wf[:, 0], wf[:, 1], wf[:, 2], np.clip(zr, 0.0, 1.5), np.clip(rem, 0.0, 1.0), r50, r72, r90, np.maximum(zr - 0.75, 0.0), np.maximum(zr - 0.85, 0.0), xk, mask]
    X = np.column_stack(cols).astype(np.float32) * mask[:, None]
    assert np.all(np.isfinite(X)), f'Non-finite NO v2 tensor on {tid}'
    return (X, anchor.astype(np.float32), np.float32(anchor_dbh), mask)

def train_predict_v5(tids_tr, tids_val, items, refs2, epochs=95, seeds=(0, 1, 2), scale_jitter=(0.7, 1.15), dev='cuda'):
    X_tr = np.stack([items[t][0] for t in tids_tr])
    mu = X_tr.mean(axis=(0, 1), keepdims=True)
    sd = np.maximum(X_tr.std(axis=(0, 1), keepdims=True), 0.001)
    X_tr_n = np.transpose((X_tr - mu) / sd, (0, 2, 1))
    A_tr = np.stack([items[t][1] for t in tids_tr])
    D_tr = np.array([items[t][2] for t in tids_tr], dtype=np.float32)
    M_tr = np.stack([items[t][3] for t in tids_tr])
    h_idx_l, h_ref_l, h_wt_l = ([], [], [])
    for t in tids_tr:
        h, d_ref = eval_grid_targets(*refs2[t])
        zr, dr = refs2[t]
        h_all = np.concatenate([h, zr])
        d_all = np.concatenate([d_ref, dr])
        w_all = np.empty(len(h_all), dtype=np.float32)
        w_all[:len(h)] = 1.5
        w_all[len(h):] = 0.5
        h_idx_l.append(np.clip(h_all / DZ_v5, 0.0, MAX_LEN_v5 - 1.001).astype(np.float32))
        h_ref_l.append(d_all.astype(np.float32))
        h_wt_l.append(w_all)
    X_va = np.stack([items[t][0] for t in tids_val])
    X_va_n = np.transpose((X_va - mu) / sd, (0, 2, 1))
    A_va = torch.tensor(np.stack([items[t][1] for t in tids_val]), device=dev)
    D_va = torch.tensor(np.array([items[t][2] for t in tids_val], dtype=np.float32), device=dev)
    M_va = torch.tensor(np.stack([items[t][3] for t in tids_val]), device=dev)
    xv = torch.tensor(X_va_n, device=dev)
    xt = torch.tensor(X_tr_n, device=dev)
    at = torch.tensor(A_tr, device=dev)
    dt = torch.tensor(D_tr, device=dev)
    mt = torch.tensor(M_tr, device=dev)
    max_p = max((len(x) for x in h_idx_l))
    n_tr = len(tids_tr)
    p_i0 = torch.zeros((n_tr, max_p), dtype=torch.long, device=dev)
    p_fr = torch.zeros((n_tr, max_p), dtype=torch.float32, device=dev)
    p_tg = torch.zeros((n_tr, max_p), dtype=torch.float32, device=dev)
    p_wt = torch.zeros((n_tr, max_p), dtype=torch.float32, device=dev)
    for bi, (hf, df, wf) in enumerate(zip(h_idx_l, h_ref_l, h_wt_l)):
        np_b = len(hf)
        i0 = np.floor(hf).astype(np.int64)
        p_i0[bi, :np_b] = torch.tensor(i0, device=dev)
        p_fr[bi, :np_b] = torch.tensor(hf - i0, device=dev)
        p_tg[bi, :np_b] = torch.tensor(df, device=dev)
        p_wt[bi, :np_b] = torch.tensor(wf, device=dev)
    preds_sum = np.zeros((len(tids_val), MAX_LEN_v5), dtype=np.float64)
    c_in = X_tr_n.shape[1]
    s_lo, s_hi = scale_jitter
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = StemCurveNetV5(c_in, w=48, drop=0.18).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.02)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.0001)
        net.train()
        bs = min(32, n_tr)
        for _ in range(epochs):
            perm = torch.randperm(n_tr, device=dev)
            for s in range(0, n_tr, bs):
                idx = perm[s:s + bs]
                s_jit = s_lo + (s_hi - s_lo) * torch.rand(len(idx), device=dev)
                x_b = xt[idx] + 0.015 * torch.randn_like(xt[idx]) * mt[idx].unsqueeze(1)
                a_b = at[idx] * s_jit.unsqueeze(1)
                d_b = dt[idx] * s_jit
                tg_b = p_tg[idx] * s_jit.unsqueeze(1)
                pred, d_mono = net(x_b, a_b, d_b, mt[idx])
                bi_p0, bi_fr, w_b = (p_i0[idx], p_fr[idx], p_wt[idx])
                w_sum = w_b.sum().clamp(min=1.0)
                p_val = (1.0 - bi_fr) * pred.gather(1, bi_p0) + bi_fr * pred.gather(1, bi_p0 + 1)
                loss_mse = ((p_val - tg_b) ** 2 * w_b).sum() / w_sum
                loss_hub = (F.smooth_l1_loss(p_val, tg_b, reduction='none', beta=0.008) * w_b).sum() / w_sum
                loss_eval = 0.7 * loss_mse + 0.3 * loss_hub
                pm_val = (1.0 - bi_fr) * d_mono.gather(1, bi_p0) + bi_fr * d_mono.gather(1, bi_p0 + 1)
                loss_mono = ((pm_val - tg_b) ** 2 * w_b).sum() / w_sum
                pred_rel = pred / d_b.unsqueeze(1).clamp(min=0.02)
                d2_rel = pred_rel[:, 2:] - 2.0 * pred_rel[:, 1:-1] + pred_rel[:, :-2]
                m2 = mt[idx, 2:] * mt[idx, 1:-1] * mt[idx, :-2]
                loss_sm = (d2_rel ** 2 * m2).sum() / m2.sum().clamp(min=1.0)
                loss = 0.75 * loss_eval + 0.25 * loss_mono + 0.12 * loss_sm
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            pv, _ = net(xv, A_va, D_va, M_va)
            preds_sum += pv.cpu().numpy()
    preds = preds_sum / len(seeds)
    out = {}
    for i, tid in enumerate(tids_val):
        zz = ES.grid(items[tid][4], 0.5)
        D = np.interp(zz, GRID_Z, preds[i])
        out[tid] = (zz, ES.iso_dec(np.maximum(D, 0.005), np.ones(len(zz))))
    return out

def main_v5():
    t0 = time.time()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'stem_nn_v5 device={dev}', flush=True)
    trees = SD.load('train')
    test = SD.load('test')
    refs2, r = ES.read_refs(ES.V2)
    c2_tr = S3.load_c2('train')
    c2_te = S3.load_c2('test')
    wh5_tr = dict(np.load(ROOT / 'preds' / 'oof_v16_pure.npz'))
    whg_tr = dict(np.load(ROOT / 'preds' / 'oof_v16_pure_grp.npz'))
    wh_te = dict(np.load(ROOT / 'preds' / 'test_heat_v16_pure.npz'))
    fise_tr = sorted((t for t in trees if SD.source_of(t) in ('FI', 'SE') and t in refs2))
    fise_te = sorted((t for t in test if SD.source_of(t) in ('FI', 'SE')))
    qp_tr = S3.extract_fise_qprof('train', fise_tr, c2_tr)
    qp_te = S3.extract_fise_qprof('test', fise_te, c2_te)
    c4_tr = dict(np.load(ROOT / 'preds' / 'stem_cyl_v4_train.npz'))
    c4_te = dict(np.load(ROOT / 'preds' / 'stem_cyl_v4_test.npz'))
    c5_tr = dict(np.load(ROOT / 'preds' / 'stem_cyl_v5_train.npz'))
    c5_te = dict(np.load(ROOT / 'preds' / 'stem_cyl_v5_test.npz'))
    w3_tr = dict(np.load(ROOT / 'preds' / 'wood3d_prof_train.npz'))
    w3_te = dict(np.load(ROOT / 'preds' / 'wood3d_prof_test.npz'))
    items_5f, items_grp = ({}, {})
    for tid in fise_tr:
        zb_t = c2_tr[tid]['zb']
        items_5f[tid] = build_fise_v5_tensor(tid, trees[tid], c4_tr, c5_tr, w3_tr, qp_tr[tid], wh5_tr[tid], zb_t) + (trees[tid],)
        items_grp[tid] = build_fise_v5_tensor(tid, trees[tid], c4_tr, c5_tr, w3_tr, qp_tr[tid], whg_tr[tid], zb_t) + (trees[tid],)
    for tid in fise_te:
        zb_t = c2_te[tid]['zb']
        items_5f[tid] = build_fise_v5_tensor(tid, test[tid], c4_te, c5_te, w3_te, qp_te[tid], wh_te[tid], zb_t) + (test[tid],)
    split_5f = {t: zlib.crc32(t.encode()) % 5 for t in fise_tr}
    profs_5f = {}
    te_acc = {t: [] for t in fise_te}
    for sv in range(5):
        tr = [t for t in fise_tr if split_5f[t] != sv]
        va = [t for t in fise_tr if split_5f[t] == sv]
        fp = train_predict_v5(tr, va + fise_te, items_5f, refs2, epochs=95, seeds=(0, 1, 2), scale_jitter=(0.7, 1.15), dev=dev)
        for t in va:
            profs_5f[t] = fp[t]
        for t in fise_te:
            te_acc[t].append(fp[t][1])
    profs_te = {}
    for t in fise_te:
        zz = ES.grid(test[t], 0.5)
        profs_te[t] = (zz, ES.iso_dec(np.maximum(np.mean(te_acc[t], axis=0), 0.005), np.ones(len(zz))))
    split_grp = {t: EV7.group_of(t) for t in fise_tr}
    profs_grp = {}
    for sv in sorted(set(split_grp.values())):
        tr = [t for t in fise_tr if split_grp[t] != sv]
        va = [t for t in fise_tr if split_grp[t] == sv]
        profs_grp.update(train_predict_v5(tr, va, items_grp, refs2, epochs=95, seeds=(0, 1, 2), scale_jitter=(0.7, 1.15), dev=dev))
    for src in ('FI', 'SE'):
        e5 = np.concatenate([ES.eval_points(refs2[t], profs_5f[t])[0] for t in fise_tr if SD.source_of(t) == src])
        eg = np.concatenate([ES.eval_points(refs2[t], profs_grp[t])[0] for t in fise_tr if SD.source_of(t) == src])
        print(f'  StemCurveNet-v5 {src} | 5f rmse={np.sqrt(np.mean(e5 ** 2)):.5f} bias={np.mean(e5):+.5f} | grp rmse={np.sqrt(np.mean(eg ** 2)):.5f} bias={np.mean(eg):+.5f}', flush=True)
    _save_nn_npz(ROOT / 'preds' / 'stem_nn_v5.npz', profs_5f, profs_grp, profs_te)
    no_tr = sorted((t for t in trees if SD.source_of(t) == 'NO' and t in refs2))
    no_te = sorted((t for t in test if SD.source_of(t) == 'NO'))
    no_d_tr = S3.extract_no_rich('train', no_tr, c2_tr)
    no_d_te = S3.extract_no_rich('test', no_te, c2_te)
    c4_no_tr = dict(np.load(ROOT / 'preds' / 'no_stem_c4_train.npz'))
    c4_no_te = dict(np.load(ROOT / 'preds' / 'no_stem_c4_test.npz'))
    for tid in no_te:
        g_arr = c4_no_te[f'{tid}_g'].copy()
        g_arr[13] = min(float(g_arr[13]), 0.2)
        c4_no_te[f'{tid}_g'] = g_arr
    nv3_tr = dict(np.load(ROOT / 'preds' / 'no_stem_v3_train.npz'))
    nv3_te = dict(np.load(ROOT / 'preds' / 'no_stem_v3_test.npz'))
    pri5, prigrp, prite = _fit_stage1_priors_v5(trees, test, r, no_tr, no_te)
    no_5f, no_grp = ({}, {})
    for t in no_tr:
        zb_n = np.load(ROOT / 'cache_no' / 'train' / f'{t}.npz')['zb']
        no_5f[t] = build_no_v2_tensor(t, trees[t], no_d_tr[t], c4_no_tr, nv3_tr, *pri5[t], wh5_tr[t], zb_n) + (trees[t],)
        no_grp[t] = build_no_v2_tensor(t, trees[t], no_d_tr[t], c4_no_tr, nv3_tr, *prigrp[t], whg_tr[t], zb_n) + (trees[t],)
    for t in no_te:
        zb_n = np.load(ROOT / 'cache_no' / 'test' / f'{t}.npz')['zb']
        no_5f[t] = build_no_v2_tensor(t, test[t], no_d_te[t], c4_no_te, nv3_te, *prite[t], wh_te[t], zb_n) + (test[t],)
    no_sp5 = {t: zlib.crc32(t.encode()) % 5 for t in no_tr}
    no_p5 = {}
    no_te_acc = {t: [] for t in no_te}
    for sv in range(5):
        tr = [t for t in no_tr if no_sp5[t] != sv]
        va = [t for t in no_tr if no_sp5[t] == sv]
        fp = train_predict_v5(tr, va + no_te, no_5f, refs2, epochs=90, seeds=(0, 1, 2), scale_jitter=(0.75, 1.15), dev=dev)
        for t in va:
            no_p5[t] = fp[t]
        for t in no_te:
            no_te_acc[t].append(fp[t][1])
    no_pte = {}
    for t in no_te:
        zz = ES.grid(test[t], 0.5)
        no_pte[t] = (zz, ES.iso_dec(np.maximum(np.mean(no_te_acc[t], axis=0), 0.005), np.ones(len(zz))))
    no_spg = {t: EV7.group_of(t) for t in no_tr}
    no_pgrp = {}
    for sv in sorted(set(no_spg.values())):
        tr = [t for t in no_tr if no_spg[t] != sv]
        va = [t for t in no_tr if no_spg[t] == sv]
        no_pgrp.update(train_predict_v5(tr, va, no_grp, refs2, epochs=90, seeds=(0, 1, 2), scale_jitter=(0.75, 1.15), dev=dev))
    e5_no = np.concatenate([ES.eval_points(refs2[t], no_p5[t])[0] for t in no_tr])
    eg_no = np.concatenate([ES.eval_points(refs2[t], no_pgrp[t])[0] for t in no_tr])
    print(f'  StemCurveNet-NO-v2 NO | 5f rmse={np.sqrt(np.mean(e5_no ** 2)):.5f} bias={np.mean(e5_no):+.5f} | LOPO rmse={np.sqrt(np.mean(eg_no ** 2)):.5f} bias={np.mean(eg_no):+.5f}', flush=True)
    _save_nn_npz(ROOT / 'preds' / 'stem_nn_no_v2.npz', no_p5, no_pgrp, no_pte)
    print(f'Saved stem_nn_v5.npz and stem_nn_no_v2.npz in {time.time() - t0:.1f}s', flush=True)

SNN = SimpleNamespace(DZ=DZ_v1, MAX_LEN=MAX_LEN_v1, ResBlock1D=ResBlock1D, StemCurveNet=StemCurveNet, build_fise_tree_tensor=build_fise_tree_tensor, eval_grid_targets=eval_grid_targets, main=main_v1, train_predict_split=train_predict_split)
SNN2 = SimpleNamespace(DZ=DZ_v2, MAX_LEN=MAX_LEN_v2, build_fise_v2_tensor=build_fise_v2_tensor, main=main_v2)
SNN3 = SimpleNamespace(main=main_v3)
SNN4 = SimpleNamespace(DZ=DZ_v4, GRID_Z=GRID_Z, MAX_LEN=MAX_LEN_v4, _fit_stage1_priors=_fit_stage1_priors_v4, _merge_v15_heats=_merge_v15_heats, _save_nn_npz=_save_nn_npz, _whorl_feats_1d=_whorl_feats_1d_v4, build_fise_v4_tensor=build_fise_v4_tensor, build_no_tensor=build_no_tensor, main=main_v4)
SNN5 = SimpleNamespace(DZ=DZ_v5, MAX_LEN=MAX_LEN_v5, StemCurveNetV5=StemCurveNetV5, _fit_stage1_priors=_fit_stage1_priors_v5, _ratio=_ratio, _whorl_feats_1d=_whorl_feats_1d_v5, build_fise_v5_tensor=build_fise_v5_tensor, build_no_v2_tensor=build_no_v2_tensor, main=main_v5, train_predict_v5=train_predict_v5)

if __name__ == "__main__":
    if "--stage" not in sys.argv and ("-h" in sys.argv or "--help" in sys.argv):
        print("usage:", Path(sys.argv[0]).name, "--stage {v1,v2,v3,v4,v5} [stage args...]")
        raise SystemExit(0)
    _ap = argparse.ArgumentParser(add_help=False)
    _ap.add_argument("--stage", choices=["v1", "v2", "v3", "v4", "v5"], required=True)
    _a, _rest = _ap.parse_known_args()
    sys.argv = [sys.argv[0], *_rest]
    if _a.stage == "v1":
        main_v1()
    elif _a.stage == "v2":
        main_v2()
    elif _a.stage == "v3":
        main_v3()
    elif _a.stage == "v4":
        main_v4()
    elif _a.stage == "v5":
        main_v5()
