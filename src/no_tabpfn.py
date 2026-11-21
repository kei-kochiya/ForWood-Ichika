"""TabPFN 3.5 NO whorl models:
  1. no_tabpfn1: Direct TabPFN-3.5 classifier on compact cache_no v2 + ray-continuity features (2-phase bagged 8-cm stride).
  2. no_tabpfn_stack: 2nd-stage temporal TabPFN-3.5 meta-stacker over diverse OOF heatmaps + multi-scale temporal lags.

Run with Python 3.14 (where tabpfn 10.2.0 + CUDA torch 2.14 are installed):
  C:\\Users\\Admin\\AppData\\Local\\Programs\\Python\\Python314\\python.exe src/no_tabpfn.py
"""
import gc
import itertools
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from sklearn.metrics import average_precision_score, roc_auc_score
from tabpfn import TabPFNClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
sys.modules.setdefault("laspy", type(sys)("laspy"))
sys.modules.setdefault("lightgbm", type(sys)("lightgbm"))
import eval_no as N
import eval_v2 as V
import final_v2 as F
import no_tabular as NT
import score_v2 as S
from ensemble import src_of

MODEL_P = next(Path(r"C:\Users\Admin\.cache\huggingface\hub\models--Prior-Labs--tabpfn_3_5").rglob("*.safetensors"))


def compact_no_feats(split: str, tid: str):
    """~100 highest-signal physics features from cache_no v2 + ray continuity + periodic spacing (fits <6 GB VRAM cleanly)."""
    d = np.load(ROOT / "cache_no" / split / f"{tid}.npz")
    zb = d["zb"].astype(np.float32)
    X = d["X"].astype(np.float32)           # (nb, 145)
    Ray = NT.extract_ray_feats(d["R"])      # (nb, 75): 25 base + 25 smooth + 25 contrast
    # Select the highest-signal compact subset:
    # - Last 31 cols of X: upper-crown radial quantiles (10), first/multi-return contrasts (10), meta/intensity/class ratios (11)
    # - 18 R azimuth summary cols (top1, top3, active frac across the 6 bands: indices 78..114 step 2 -> 18 cols)
    # - 25 Ray smoothed + 25 Ray contrast (50 cols) -> total = 99 features!
    R_sum = X[:, 78:114:2]                  # 18 cols
    U_base = X[:, -31:]                     # 31 cols
    U_s4 = gaussian_filter1d(U_base, 4.0, axis=0, mode="nearest")
    R_s4 = Ray[:, 25:50]                    # 25 cols
    R_con = Ray[:, 50:75]                   # 25 cols
    # Periodic echo (+-45cm) on top-5 Ray base channels (strongest ray per pair)
    top_r = Ray[:, [0, 5, 10, 15, 20]]
    top_rs = gaussian_filter1d(top_r, 4.0, axis=0, mode="nearest")
    echo45 = 0.5 * (np.roll(top_rs, 45, axis=0) + np.roll(top_rs, -45, axis=0))
    F_all = np.hstack([R_sum, U_s4, R_s4, R_con, echo45]).astype(np.float32)  # 104 features
    return zb, F_all


def fit_predict_bagged(tr_map, te_map, refs, tr_ids, te_ids, stride=8, offsets=(0, 4), n_est=8, seed0=0):
    """Fit TabPFN-3.5 across phase-shifted strided sub-grids (~9k rows/fit), predict at 2-cm stride & interp to 1-cm."""
    preds = {k: np.zeros(len(te_map[k][0]), dtype=np.float64) for k in te_ids}
    # Prepare test matrix at 2-cm stride once
    te_slices, te_Xs = {}, []
    for k in te_ids:
        zb, X = te_map[k]
        sl = slice(None, None, 2)
        te_slices[k] = (zb, zb[sl], len(zb[sl]))
        te_Xs.append(X[sl])
    X_te_all = np.vstack(te_Xs)

    for b_idx, off in enumerate(offsets):
        Xtr, ytr = [], []
        for k in tr_ids:
            zb, X = tr_map[k]; zr = refs[k]
            sl = slice(off, None, stride)
            zbs = zb[sl]
            dmin = np.min(np.abs(zbs[:, None] - zr[None, :]), axis=1)
            m = zbs <= (zr[-1] + 0.05)
            Xtr.append(X[sl][m]); ytr.append((dmin[m] <= 0.05).astype(int))
        Xtr = np.vstack(Xtr); ytr = np.concatenate(ytr)
        clf = TabPFNClassifier(
            model_path=MODEL_P,
            device="cuda",
            n_estimators=n_est,
            fit_mode="fit_with_cache",
            kv_cache_precision="fp8",
            memory_saving_mode=True,
            random_state=seed0 + b_idx,
            ignore_pretraining_limits=True,
        )
        clf.fit(Xtr, ytr)
        # Predict in chunks of 512 rows to stay well under 12 GB VRAM (zero WDDM spill)
        pr_chunks = []
        for i in range(0, len(X_te_all), 512):
            pr_chunks.append(clf.predict_proba(X_te_all[i:i + 512])[:, 1])
        pr_all = np.concatenate(pr_chunks)
        del clf
        gc.collect()
        torch.cuda.empty_cache()
        cur = 0
        for k in te_ids:
            zb, zbs, ln = te_slices[k]
            pr_k = pr_all[cur:cur + ln]; cur += ln
            preds[k] += np.interp(zb, zbs, pr_k) / len(offsets)
    return {k: v.astype(np.float32) for k, v in preds.items()}


def main():
    t0 = time.time()
    labels = str(DATA / "train/branch_references.csv")
    refs, g2, fold, heat_v5, top = V.setup(labels, "v5")
    ks = sorted(k for k in heat_v5 if src_of(k) == "NO" and k in refs)
    fk = np.array([fold[k] for k in ks])
    te_ids = sorted(p.stem for p in (ROOT / "cache_no/test").glob("*.npz"))

    plots = sorted({re.match(r"(plot\d+)_", k).group(1) for k in ks})
    p_fold = {p: i % 5 for i, p in enumerate(plots)}
    fk_plot = np.array([p_fold[re.match(r"(plot\d+)_", k).group(1)] for k in ks])

    cset = list(itertools.product(N.Z0S, N.SS, N.TAUS))
    hm5 = {k: maximum_filter1d(heat_v5[k], 11) for k in ks}
    ctab5 = np.array([[S.tree_prf(N.fcomb(hm5[k], g2[k]["zb"], c[0], c[1], top[k], c[2]), refs[k])[2] for k in ks] for c in cset])
    plain = np.array([c[2] == 0 for c in cset])
    comb_f, _ = V.nested_pick(np.where(plain[:, None], ctab5, -1), fk)
    fc5, _ = V.nested_pick(ctab5, fk)
    sk5 = S.skill(fc5.mean(), comb_f.mean())

    comb_fp, _ = V.nested_pick(np.where(plain[:, None], ctab5, -1), fk_plot)
    fc5_p, _ = V.nested_pick(ctab5, fk_plot)
    sk5_p = S.skill(fc5_p.mean(), comb_fp.mean())

    def ev(hd, label):
        ys, ps = [], []
        for k in ks:
            zb = g2[k]["zb"]; zr = refs[k]
            m = (zb >= 0.6) & (zb <= zr[-1] + 0.05)
            dmin = np.min(np.abs(zb[m, None] - zr[None, :]), axis=1)
            ys.append((dmin <= 0.05).astype(int)); ps.append(hd[k][m])
        auc = roc_auc_score(np.concatenate(ys), np.concatenate(ps))
        ap_ = average_precision_score(np.concatenate(ys), np.concatenate(ps))
        hm = {k: maximum_filter1d(hd[k], 11) for k in ks}
        ctab = np.array([[S.tree_prf(N.fcomb(hm[k], g2[k]["zb"], c[0], c[1], top[k], c[2]), refs[k])[2] for k in ks] for c in cset])
        psets = list(itertools.product(V.THR, V.DIST))
        ptab = np.array([[S.tree_prf(F.predict(hd[k], g2[k]["zb"], top[k], g[0], g[1], 0), refs[k])[2] for k in ks] for g in psets])
        fc, _ = V.nested_pick(ctab, fk)
        pk, _ = V.nested_pick(ptab, fk)
        fcp, _ = V.nested_pick(ctab, fk_plot)
        sk = S.skill(fc.mean(), comb_f.mean()); skp = S.skill(fcp.mean(), comb_fp.mean())
        rng = np.random.default_rng(0)
        b_d = [S.skill(fc[idx].mean(), comb_f[idx].mean()) - S.skill(fc5[idx].mean(), comb_f[idx].mean()) for idx in [rng.integers(0, len(ks), len(ks)) for _ in range(2000)]]
        print(f"{label:32s} | AUC={auc:.4f} AP={ap_:.4f} | pk={S.skill(pk.mean(),comb_f.mean()):+.4f} | Tree={sk:+.4f} (d={sk-sk5:+.4f} [{np.percentile(b_d,2.5):+.4f},{np.percentile(b_d,97.5):+.4f}]) | Plot={skp:+.4f} (d={skp-sk5_p:+.4f})", flush=True)

    # --- 1. Direct TabPFN-3.5 on compact cache_no v2 features ---
    tr_f = {k: compact_no_feats("train", k) for k in ks}
    te_f = {k: compact_no_feats("test", k) for k in te_ids}
    print(f"Prepared compact TabPFN features: C={tr_f[ks[0]][1].shape[1]} ({time.time()-t0:.1f}s)", flush=True)

    oof_pfn1 = {}
    for kf in range(5):
        tf = time.time()
        tr_k = [k for k in ks if fold[k] != kf]
        te_k = [k for k in ks if fold[k] == kf]
        oof_pfn1.update(fit_predict_bagged(tr_f, tr_f, refs, tr_k, te_k, stride=18, offsets=(0, 6, 12), n_est=4, seed0=100 * kf))
        print(f"  no_tabpfn1 fold {kf} done ({time.time()-tf:.1f}s)", flush=True)
    te_pfn1 = fit_predict_bagged(tr_f, te_f, refs, ks, te_ids, stride=18, offsets=(0, 6, 12), n_est=4, seed0=900)
    np.savez_compressed(ROOT / "preds/oof_no_tabpfn1.npz", **oof_pfn1)
    np.savez_compressed(ROOT / "preds/test_heat_no_tabpfn1.npz", **te_pfn1)
    ev(oof_pfn1, "only_no_tabpfn1")

    # --- 2. Check blending no_tabpfn1 with our best v5 + ug1 + tab12 ---
    ms = {"v5": heat_v5, "no_tabpfn1": oof_pfn1}
    ts_m = {"v5": dict(np.load(ROOT / "preds/test_heat_v5.npz")), "no_tabpfn1": te_pfn1}
    for m in ["no_pure_ug1", "no_box5_ug2", "no_lgb5", "no_hgb5", "no_lr5", "no_lgb5_v2", "no_lgb4_v2", "no_hgb5_v2", "no_mlp5_v2"]:
        ms[m] = dict(np.load(ROOT / "preds" / f"oof_{m}.npz"))
        ts_m[m] = dict(np.load(ROOT / "preds" / f"test_heat_{m}.npz"))

    tab_v2 = {k: 0.45 * ms["no_lgb5_v2"][k] + 0.15 * ms["no_lgb4_v2"][k] + 0.40 * ms["no_hgb5_v2"][k] for k in ks}
    tab12 = {k: 0.55 * tab_v2[k] + 0.35 * (0.5 * ms["no_lgb5"][k] + 0.5 * ms["no_hgb5"][k]) + 0.10 * ms["no_lr5"][k] for k in ks}
    for wp in (0.15, 0.25, 0.35):
        hd = {k: (1 - wp) * (0.25 * ms["v5"][k] + 0.20 * ms["no_pure_ug1"][k] + 0.55 * tab12[k]) + wp * oof_pfn1[k] for k in ks}
        ev(hd, f"b1 + {wp:.2f}*no_tabpfn1")

    # --- 3. 2nd-stage Temporal TabPFN-3.5 Meta-Stacker ---
    src_list = ["v5", "no_pure_ug1", "no_box5_ug2", "no_lgb5_v2", "no_hgb5_v2", "no_lgb5", "no_lr5", "no_mlp5_v2", "no_tabpfn1"]
    def make_stack(d_map, split, ids_use):
        out = {}
        for k in ids_use:
            dno = np.load(ROOT / "cache_no" / split / f"{k}.npz")
            zb = dno["zb"].astype(np.float32); H = float(dno["H"]); np_log = float(np.log10(max(int(dno["n_points"]), 1)))
            cols = []
            for m in src_list:
                p = np.clip(d_map[m][k].astype(np.float32), 1e-4, 1.0 - 1e-4)
                lp = np.log(p / (1.0 - p))
                cols += [lp, gaussian_filter1d(lp, 3.0), gaussian_filter1d(lp, 8.0), maximum_filter1d(lp, 11), lp - gaussian_filter1d(lp, 20.0)]
            ml = np.mean([np.log(np.clip(d_map[m][k], 1e-4, 1-1e-4) / (1 - np.clip(d_map[m][k], 1e-4, 1-1e-4))) for m in src_list], 0)
            ml_s = gaussian_filter1d(ml, 4.0)
            cols += [
                0.5 * (np.roll(ml_s, 48) + np.roll(ml_s, -48)),
                0.5 * (np.roll(ml_s, 20) + np.roll(ml_s, -20)),
                zb / max(H, 1.0),
                np.clip(H - zb, 0.0, 40.0) / 10.0,
                np.full(len(zb), H / 30.0, dtype=np.float32),
                np.full(len(zb), np_log / 6.0, dtype=np.float32),
            ]
            out[k] = (zb, np.column_stack(cols).astype(np.float32))
        return out

    st_tr = make_stack(ms, "train", ks)
    st_te = make_stack(ts_m, "test", te_ids)
    print(f"\nRunning 2nd-stage TabPFN-3.5 Temporal Stacker (C={st_tr[ks[0]][1].shape[1]})...", flush=True)
    oof_st = {}
    for kf in range(5):
        tf = time.time()
        tr_k = [k for k in ks if fold[k] != kf]
        te_k = [k for k in ks if fold[k] == kf]
        oof_st.update(fit_predict_bagged(st_tr, st_tr, refs, tr_k, te_k, stride=16, offsets=(0, 8), n_est=4, seed0=500 + 10 * kf))
        print(f"  stack fold {kf} done ({time.time()-tf:.1f}s)", flush=True)
    te_st = fit_predict_bagged(st_tr, st_te, refs, ks, te_ids, stride=16, offsets=(0, 5, 10), n_est=4, seed0=950)
    np.savez_compressed(ROOT / "preds/oof_no_tabpfn_stack.npz", **oof_st)
    np.savez_compressed(ROOT / "preds/test_heat_no_tabpfn_stack.npz", **te_st)
    ev(oof_st, "only_no_tabpfn_stack")
    for ws in (0.3, 0.5, 0.7):
        b_lin = {k: 0.20*ms["v5"][k] + 0.15*ms["no_pure_ug1"][k] + 0.45*tab12[k] + 0.20*oof_pfn1[k] for k in ks}
        ev({k: (1 - ws) * b_lin[k] + ws * oof_st[k] for k in ks}, f"lin + {ws:.1f}*tabpfn_stack")


if __name__ == "__main__":
    main()
