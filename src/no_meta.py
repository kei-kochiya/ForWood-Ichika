"""Phase 3.1: 100% Pure FOR-wood Stage-2 Temporal Meta-Stacker for NO whorls.

Evaluates BOTH exact 5-fold Tree-CV and 16-plot LOPO CV strictly inside folds/plots
with zero leakage, sweeping pure LR / shallow LGB / tiny 1D-CNN + smooth filters.
"""
import itertools
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
import eval_no as N
import eval_v2 as V
import evalcv as E
import score_v2 as S
from ensemble import src_of

LABELS = str(DATA / "train" / "branch_references.csv")
BASE_MODELS = [
    "v4_clean", "no_pure_ug1", "no_box5_ug2", "no_pure_cn1", "no_ray_u1",
    "no_lgb5_v2", "no_lgb4_v2", "no_hgb5_v2", "no_mlp5_v2",
    "no_lgb5", "no_hgb5", "no_et5", "no_lr5",
]
Z0S = np.round(np.arange(0.8, 2.21, 0.2), 2)
SS = (0.10, 0.11, 0.12)
TAUS = np.round(np.arange(0.12, 0.35, 0.01), 2)
FILTERS = {
    "gauss3.5": lambda x: gaussian_filter1d(x, 3.5),
    "gauss4": lambda x: gaussian_filter1d(x, 4.0),
    "gauss4.5": lambda x: gaussian_filter1d(x, 4.5),
    "gauss5": lambda x: gaussian_filter1d(x, 5.0),
    "mean9": lambda x: uniform_filter1d(x, 9),
    "mean11": lambda x: uniform_filter1d(x, 11),
    "mean13": lambda x: uniform_filter1d(x, 13),
}


def _lag(arr, shift):
    out = np.roll(arr, shift, axis=0)
    if shift > 0:
        out[:shift] = arr[0]
    elif shift < 0:
        out[shift:] = arr[-1]
    return out


def build_tree_meta(split: str, tid: str, mod_dicts: dict):
    cno = np.load(ROOT / "cache_no" / split / f"{tid}.npz")
    zb = cno["zb"].astype(np.float32)
    H = max(float(cno["H"]), 1.0)
    sz4, sr4 = cno["sz4"].astype(np.float32), cno["sr4"].astype(np.float32)
    sr4_z = np.interp(zb, sz4, sr4).astype(np.float32)

    raw = np.column_stack([np.asarray(mod_dicts[m][tid], np.float32) for m in BASE_MODELS])
    nn_cols = raw[:, :5]
    tab_cols = raw[:, 5:]
    nn_avg = nn_cols.mean(1, keepdims=True)
    tab_avg = tab_cols.mean(1, keepdims=True)
    # v9 weights weighted blend track
    nn_v9 = (0.50 * raw[:, 0] + 0.35 * raw[:, 1] + 0.15 * raw[:, 2])[:, None]
    tab_v9 = (
        0.55 * (0.40 * raw[:, 5] + 0.15 * raw[:, 6] + 0.35 * raw[:, 7] + 0.10 * raw[:, 8])
        + 0.45 * (0.40 * raw[:, 9] + 0.35 * raw[:, 10] + 0.15 * raw[:, 11] + 0.10 * raw[:, 12])
    )[:, None]
    all_avg = raw.mean(1, keepdims=True)
    nn_std = nn_cols.std(1, keepdims=True)
    tab_std = tab_cols.std(1, keepdims=True)

    ctx_src = np.hstack([nn_avg, tab_avg, all_avg, nn_v9, tab_v9, raw[:, [0, 1, 5, 7]]])
    ctx_g4 = gaussian_filter1d(ctx_src, 4.0, axis=0, mode="nearest")
    ctx_m11 = uniform_filter1d(ctx_src, 11, axis=0, mode="nearest")
    ctx_g20 = gaussian_filter1d(ctx_src, 20.0, axis=0, mode="nearest")
    ctx_con = ctx_g4 - ctx_g20

    # Temporal lags at +-5, +-11, +-22, +-33, +-45 cm over smooth NN and smooth Tabular tracks
    sm_tracks = np.hstack([ctx_g4[:, :2], ctx_g4[:, 3:5]])  # nn_avg, tab_avg, nn_v9, tab_v9
    lag_feats = []
    for d in (5, 11, 22, 33, 45):
        lp = _lag(sm_tracks, d)
        lm = _lag(sm_tracks, -d)
        lag_feats.append(0.5 * (lp + lm))
        lag_feats.append(lp - lm)
    lags_mat = np.hstack(lag_feats)

    zr = (zb / H)[:, None]
    rem = (np.clip(H - zb, 0.0, 40.0) / 10.0)[:, None]
    meta_h = np.hstack([zr, rem, sr4_z[:, None] * 10.0, np.full_like(zr, H / 25.0)])

    X_tab = np.hstack([
        raw, nn_avg, tab_avg, nn_v9, tab_v9, all_avg, nn_std, tab_std,
        ctx_g4, ctx_m11, ctx_con, lags_mat, meta_h,
    ]).astype(np.float32)

    # Compact sequence tensor for pure 1D-CNN: 13 raw tracks + nn_v9 + tab_v9 + z/H + sr4
    X_seq = np.hstack([raw, nn_v9, tab_v9, zr, sr4_z[:, None] * 10.0]).astype(np.float32)
    return zb, X_tab, X_seq


class MetaCNN(nn.Module):
    def __init__(self, c_in):
        super().__init__()
        w = 24
        self.inp = nn.Conv1d(c_in, w, 5, padding=2)
        self.c1 = nn.Conv1d(w, w, 5, padding=2, dilation=1)
        self.n1 = nn.GroupNorm(4, w)
        self.d1 = nn.Dropout(0.25)
        self.c2 = nn.Conv1d(w, w, 5, padding=8, dilation=4)
        self.n2 = nn.GroupNorm(4, w)
        self.d2 = nn.Dropout(0.25)
        self.c3 = nn.Conv1d(w, w, 5, padding=24, dilation=12)
        self.n3 = nn.GroupNorm(4, w)
        self.d3 = nn.Dropout(0.25)
        self.out = nn.Conv1d(w, 1, 1)

    def forward(self, x):
        h = F.gelu(self.inp(x))
        h = h + self.d1(F.gelu(self.n1(self.c1(h))))
        h = h + self.d2(F.gelu(self.n2(self.c2(h))))
        h = h + self.d3(F.gelu(self.n3(self.c3(h))))
        return self.out(h).squeeze(1)


def fit_predict_cnn(tr_seqs, te_seqs, tr_ys, tr_ms, tr_ids, te_ids, seeds=3, epochs=45):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Xtr_all = np.vstack([tr_seqs[k] for k in tr_ids])
    mu = Xtr_all.mean(0, keepdims=True)
    sd = Xtr_all.std(0, keepdims=True) + 1e-5
    c_in = Xtr_all.shape[1]

    max_l = max(len(tr_seqs[k]) for k in tr_ids)
    # Pad lengths to multiple of 16
    L_pad = ((max_l + 15) // 16) * 16
    N_tr = len(tr_ids)
    X_pad = np.zeros((N_tr, c_in, L_pad), np.float32)
    Y_pad = np.zeros((N_tr, L_pad), np.float32)
    M_pad = np.zeros((N_tr, L_pad), np.float32)
    for i, k in enumerate(tr_ids):
        L = len(tr_seqs[k])
        X_pad[i, :, :L] = ((tr_seqs[k] - mu) / sd).T
        Y_pad[i, :L] = tr_ys[k]
        M_pad[i, :L] = tr_ms[k]

    Xt = torch.from_numpy(X_pad).to(dev)
    Yt = torch.from_numpy(Y_pad).to(dev)
    Mt = torch.from_numpy(M_pad).to(dev)

    preds = {k: np.zeros(len(te_seqs[k]), dtype=np.float64) for k in te_ids}
    for s in range(seeds):
        torch.manual_seed(700 + s)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(700 + s)
        net = MetaCNN(c_in).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        for _ in range(epochs):
            net.train()
            perm = torch.randperm(N_tr, device=dev)
            for st in range(0, N_tr, 16):
                idx = perm[st:st + 16]
                xb = Xt[idx] + 0.03 * torch.randn_like(Xt[idx])
                logits = net(xb)
                loss = (F.binary_cross_entropy_with_logits(logits, Yt[idx], reduction="none") * Mt[idx]).sum() / Mt[idx].sum().clamp_min(1.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            for k in te_ids:
                L = len(te_seqs[k])
                xk = torch.from_numpy(((te_seqs[k] - mu) / sd).T[None]).to(dev)
                pr = torch.sigmoid(net(xk)[0, :L]).cpu().numpy()
                preds[k] += pr / seeds
    return {k: v.astype(np.float32) for k, v in preds.items()}


def fit_meta_split(split_dict, tr_ids, tr_tabs, tr_seqs, tr_zb, refs, te_ids=None, te_tabs=None, te_seqs=None, te_zb=None):
    """Fit LR(C=0.005, 0.01, 0.03), shallow LGBM, and MetaCNN strictly on CV groups in split_dict (or full->te)."""
    ys, ms = {}, {}
    for k in tr_ids:
        zb = tr_zb[k]; zr = refs[k]
        dmin = np.min(np.abs(zb[:, None] - zr[None, :]), axis=1)
        ys[k] = (dmin <= S.TOL + S.EPS).astype(np.float32)
        ms[k] = ((zb >= 0.70) & (zb <= zr[-1] + S.TOL + S.EPS)).astype(np.float32)

    out_keys = te_ids if te_ids is not None else tr_ids
    res = {m: {k: np.zeros(len((te_zb or tr_zb)[k]), np.float32) for k in out_keys}
           for m in ("lr_c005", "lr_c01", "lr_c03", "lgb", "cnn")}

    if te_ids is not None:
        splits = [(tr_ids, te_ids)]
        tabs_eval, seqs_eval, zb_eval = te_tabs, te_seqs, te_zb
    else:
        uniq = sorted(set(split_dict.values()))
        splits = [([k for k in tr_ids if split_dict[k] != u], [k for k in tr_ids if split_dict[k] == u]) for u in uniq]
        tabs_eval, seqs_eval, zb_eval = tr_tabs, tr_seqs, tr_zb

    for tr_k, ev_k in splits:
        Xtr, ytr = [], []
        for k in tr_k:
            # 2-cm subsampling reduces correlated redundant rows cleanly
            sl = slice(None, None, 2)
            m = ms[k][sl] > 0.5
            Xtr.append(tr_tabs[k][sl][m])
            ytr.append(ys[k][sl][m].astype(int))
        Xtr = np.vstack(Xtr); ytr = np.concatenate(ytr)

        for nm, C_val in (("lr_c005", 0.005), ("lr_c01", 0.01), ("lr_c03", 0.03)):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=500))
            clf.fit(Xtr, ytr)
            for k in ev_k:
                pr = clf.predict_proba(tabs_eval[k])[:, 1]
                res[nm][k] = np.where(zb_eval[k] < 0.70, 0.0, pr).astype(np.float32)

        lgb_p = {k: np.zeros(len(zb_eval[k]), np.float64) for k in ev_k}
        for s in range(3):
            clf_l = lgb.LGBMClassifier(
                n_estimators=150, learning_rate=0.03, max_depth=3, num_leaves=7,
                min_child_samples=200, subsample=0.75, subsample_freq=1, colsample_bytree=0.5,
                reg_lambda=50.0, reg_alpha=5.0, random_state=300 + s, n_jobs=4, verbose=-1,
            )
            clf_l.fit(Xtr, ytr)
            for k in ev_k:
                lgb_p[k] += clf_l.predict_proba(tabs_eval[k])[:, 1] / 3.0
        for k in ev_k:
            res["lgb"][k] = np.where(zb_eval[k] < 0.70, 0.0, lgb_p[k]).astype(np.float32)

        cnn_p = fit_predict_cnn(tr_seqs, seqs_eval, ys, ms, tr_k, ev_k, seeds=3, epochs=45)
        for k in ev_k:
            res["cnn"][k] = np.where(zb_eval[k] < 0.70, 0.0, cnn_p[k]).astype(np.float32)

    return res


def eval_hd(hd, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, filt_names):
    ps = np.concatenate([hd[k] for k in no_tr])
    auc = float(roc_auc_score(ys_eval, ps))
    ap = float(average_precision_score(ys_eval, ps))
    cset = list(itertools.product(Z0S, SS, TAUS))
    out = {}
    for fnm in filt_names:
        fn = FILTERS[fnm]
        hf = {k: fn(hd[k]) for k in no_tr}
        ctab = np.array([[S.tree_prf(N.fcomb(hf[k], g2[k]["zb"], c[0], c[1], top[k], c[2]), refs[k])[2] for k in no_tr] for c in cset])
        n5, _ = V.nested_pick(ctab, fk)
        # 16-plot LOPO
        nl = np.zeros(len(no_tr), dtype=np.float64)
        for p in range(n_plots):
            tr, te = (pid != p), (pid == p)
            i = int(np.argmax(ctab[:, tr].mean(axis=1)))
            nl[te] = ctab[i, te]
        sk5 = float(S.skill(n5.mean(), cb5_mean))
        skl = float(S.skill(nl.mean(), cbl_mean))
        best_c = cset[int(np.argmax(ctab.mean(axis=1)))]
        out[fnm] = dict(sk5=sk5, skl=skl, diff=abs(sk5 - skl), best=best_c)
    return auc, ap, out


def main():
    t0 = time.time()
    G = E.grids()
    g2, fold = G["g2"], G["fold"]
    refs, _, _, _, top = V.setup(LABELS, "v5")
    no_tr = sorted(k for k in g2 if src_of(k) == "NO")
    no_te = sorted(p.stem for p in (ROOT / "cache_no" / "test").glob("*.npz"))
    fk = np.array([fold[k] for k in no_tr])
    tr_plots = sorted({k.split("_")[0] for k in no_tr})
    pid = np.array([tr_plots.index(k.split("_")[0]) for k in no_tr])
    n_plots = len(tr_plots)

    ys_eval = np.concatenate([(np.min(np.abs(g2[k]["zb"][:, None] - refs[k][None, :]), axis=1) <= S.TOL + S.EPS).astype(int) for k in no_tr])
    cset0 = list(itertools.product(N.Z0S, N.SS))
    ct0 = np.array([[S.tree_prf(S.comb(z0, s, top[k]), refs[k])[2] for k in no_tr] for z0, s in cset0])
    cb5_mean = float(V.nested_pick(ct0, fk)[0].mean())
    cbl = np.zeros(len(no_tr))
    for p in range(n_plots):
        tr, te = (pid != p), (pid == p)
        i = int(np.argmax(ct0[:, tr].mean(axis=1)))
        cbl[te] = ct0[i, te]
    cbl_mean = float(cbl.mean())

    tr_mods = {m: dict(np.load(ROOT / "preds" / f"oof_{m}.npz")) for m in BASE_MODELS}
    te_mods = {m: dict(np.load(ROOT / "preds" / f"test_heat_{m}.npz")) for m in BASE_MODELS}
    v9_oof = dict(np.load(ROOT / "preds" / "oof_v9_pure.npz"))
    v9_te = dict(np.load(ROOT / "preds" / "test_heat_v9_pure.npz"))
    pfn_oof = dict(np.load(ROOT / "preds" / "oof_no_tabpfn_stack.npz"))
    pfn_te = dict(np.load(ROOT / "preds" / "test_heat_no_tabpfn_stack.npz"))

    tr_zb, tr_tabs, tr_seqs = {}, {}, {}
    for k in no_tr:
        tr_zb[k], tr_tabs[k], tr_seqs[k] = build_tree_meta("train", k, tr_mods)
    te_zb, te_tabs, te_seqs = {}, {}, {}
    for k in no_te:
        te_zb[k], te_tabs[k], te_seqs[k] = build_tree_meta("test", k, te_mods)
    print(f"Built NO meta features: C_tab={tr_tabs[no_tr[0]].shape[1]}, C_seq={tr_seqs[no_tr[0]].shape[1]} ({time.time()-t0:.1f}s)", flush=True)

    # Evaluate exact v9_pure:gauss4 baseline first
    auc_v9, ap_v9, r_v9 = eval_hd({k: v9_oof[k] for k in no_tr}, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, ("gauss4", "mean11", "gauss4.5", "gauss5"))
    print(f"Baseline v9_pure | AUC {auc_v9:.4f} AP {ap_v9:.4f} | gauss4 5f={r_v9['gauss4']['sk5']:+.4f} LOPO={r_v9['gauss4']['skl']:+.4f} | mean11 5f={r_v9['mean11']['sk5']:+.4f} LOPO={r_v9['mean11']['skl']:+.4f} | gauss5 5f={r_v9['gauss5']['sk5']:+.4f} LOPO={r_v9['gauss5']['skl']:+.4f}", flush=True)

    sp_5f = {k: fold[k] for k in no_tr}
    sp_lp = {k: tr_plots.index(k.split("_")[0]) for k in no_tr}
    t1 = time.time()
    oof_5f = fit_meta_split(sp_5f, no_tr, tr_tabs, tr_seqs, tr_zb, refs)
    print(f"Finished 5-fold meta training ({time.time()-t1:.1f}s)", flush=True)
    t2 = time.time()
    oof_lp = fit_meta_split(sp_lp, no_tr, tr_tabs, tr_seqs, tr_zb, refs)
    print(f"Finished 16-plot LOPO meta training ({time.time()-t2:.1f}s)", flush=True)

    # Check solo meta-learners cleanly
    print("\n=== Solo Meta-Learners (strict OOF-in-5f / OOF-in-LOPO) ===", flush=True)
    for m in ("lr_c005", "lr_c01", "lr_c03", "lgb", "cnn"):
        # For true dual check: score 5f on oof_5f[m], LOPO on oof_lp[m]
        a5, ap5, r5 = eval_hd(oof_5f[m], no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, ("gauss4", "mean11"))
        al, apl, rl = eval_hd(oof_lp[m], no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, ("gauss4", "mean11"))
        print(f"  {m:10s} | 5f AUC {a5:.4f} g4={r5['gauss4']['sk5']:+.4f} m11={r5['mean11']['sk5']:+.4f} | LOPO AUC {al:.4f} g4={rl['gauss4']['skl']:+.4f} m11={rl['mean11']['skl']:+.4f}", flush=True)

    # Evaluate structured meta ensembles + v9_pure blend & filter sweep
    print("\n=== Pure Meta-Blends & Filter Sweep ===", flush=True)
    meta_specs = [
        ("meta_ens", lambda d, k: 0.40 * d["lr_c01"][k] + 0.35 * d["lgb"][k] + 0.25 * d["cnn"][k]),
        ("meta_lrc", lambda d, k: 0.55 * d["lr_c01"][k] + 0.45 * d["cnn"][k]),
        ("meta_lrl", lambda d, k: 0.55 * d["lr_c01"][k] + 0.45 * d["lgb"][k]),
    ]
    cands = []
    filt_list = ("gauss3.5", "gauss4", "gauss4.5", "gauss5", "mean9", "mean11", "mean13")
    for mname, fn_m in meta_specs:
        for w_meta in (0.30, 0.45, 0.60, 0.75, 1.00):
            hd_5f = {k: ((1.0 - w_meta) * v9_oof[k] + w_meta * fn_m(oof_5f, k)).astype(np.float32) for k in no_tr}
            hd_lp = {k: ((1.0 - w_meta) * v9_oof[k] + w_meta * fn_m(oof_lp, k)).astype(np.float32) for k in no_tr}
            a5, ap5, r5 = eval_hd(hd_5f, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, filt_list)
            al, apl, rl = eval_hd(hd_lp, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, filt_list)
            for fnm in filt_list:
                s5 = r5[fnm]["sk5"]
                sl = rl[fnm]["skl"]
                df = abs(s5 - sl)
                ok_beat = (s5 > r_v9["gauss4"]["sk5"] + 1e-4) and (sl > r_v9["gauss4"]["skl"] + 1e-4) and (df <= 0.005)
                if ok_beat:
                    cands.append((min(s5, sl), 0.5 * (s5 + sl), mname, w_meta, fnm, s5, sl, a5, al, r5[fnm]["best"]))

    cands.sort(reverse=True)
    for row in cands[:12]:
        _, _, mn, wm, fnm, s5, sl, a5, al, bc = row
        print(f"  BEAT {mn:9s} w={wm:.2f} [{fnm:8s}] | AUC {a5:.4f}/{al:.4f} | 5f {s5:+.4f} LOPO {sl:+.4f} diff={abs(s5-sl):.4f} best={bc}", flush=True)

    if not cands:
        print(">>> NO pure meta-stacker strictly beat v9_pure:gauss4 on BOTH 5f and 16-plot LOPO!", flush=True)
        return

    _, _, best_mn, best_wm, best_filt, s5, sl, _, _, _ = cands[0]
    fn_best = dict(meta_specs)[best_mn]
    # Fit full train -> test
    full_te = fit_meta_split(None, no_tr, tr_tabs, tr_seqs, tr_zb, refs, no_te, te_tabs, te_seqs, te_zb)
    oof_out = {k: ((1.0 - best_wm) * v9_oof[k] + best_wm * fn_best(oof_5f, k)).astype(np.float32) for k in no_tr}
    te_out = {k: ((1.0 - best_wm) * v9_te[k] + best_wm * fn_best(full_te, k)).astype(np.float32) for k in no_te}
    np.savez_compressed(ROOT / "preds" / "oof_no_meta_pure.npz", **oof_out)
    np.savez_compressed(ROOT / "preds" / "test_heat_no_meta_pure.npz", **te_out)
    print(f"\n>>> SAVED preds/{{oof,test_heat}}_no_meta_pure.npz ({best_mn}, w={best_wm:.2f}, filt={best_filt}: 5f={s5:+.4f}, LOPO={sl:+.4f})", flush=True)

    # Also test optional _pfn blend on top of winning no_meta_pure
    for wp in (0.10, 0.15, 0.20):
        hd_5p = {k: ((1.0 - wp) * oof_out[k] + wp * np.where(tr_zb[k] < 0.70, 0.0, pfn_oof[k])).astype(np.float32) for k in no_tr}
        hd_lp_base = {k: ((1.0 - best_wm) * v9_oof[k] + best_wm * fn_best(oof_lp, k)).astype(np.float32) for k in no_tr}
        hd_lpp = {k: ((1.0 - wp) * hd_lp_base[k] + wp * np.where(tr_zb[k] < 0.70, 0.0, pfn_oof[k])).astype(np.float32) for k in no_tr}
        _, _, r5p = eval_hd(hd_5p, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, (best_filt, "mean11", "gauss4"))
        _, _, rlp = eval_hd(hd_lpp, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, (best_filt, "mean11", "gauss4"))
        for fchk in (best_filt, "mean11", "gauss4"):
            print(f"  + PFN wp={wp:.2f} [{fchk:8s}] | 5f={r5p[fchk]['sk5']:+.4f} LOPO={rlp[fchk]['skl']:+.4f}", flush=True)


if __name__ == "__main__":
    main()
