r"""Stage-2 TLS-pooled candidate-peak reranker & sub-bin-exact heatmap encoder for SE.

Usage:
  1. e:\coda\.venv\Scripts\python.exe src/se_rerank.py prepare
  2. C:\Users\Admin\AppData\Local\Programs\Python\Python314\python.exe src/se_tabpfn.py
  3. e:\coda\.venv\Scripts\python.exe src/se_rerank.py finalize
"""
import argparse, itertools, sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import find_peaks
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import eval_v2 as V
import evalcv as E
import final_v2 as Fv2
import score_v2 as S
import whorl_cnn as W
from ensemble import load_grid, src_of

LABELS = str(ROOT / "data/ST_WhorlDetection_StemEstimation/train/branch_references.csv")
SITES = ("center", "edge", "north", "road", "west")


def _w6_stats(M):
    """Rotation-invariant phase-averaged 6-wedge (60 deg) w1, w3, and opposite symmetry."""
    L = M.shape[0]
    w1 = np.zeros(L, np.float32)
    w3 = np.zeros(L, np.float32)
    opp = np.zeros(L, np.float32)
    for sh in (0, 2, 4):
        Ms = np.roll(M, sh, axis=1) if sh else M
        w = Ms.reshape(L, 6, 6).max(axis=2)
        ws = np.sort(w, axis=1)
        w1 += ws[:, -1]
        w3 += ws[:, -3]
        opp += np.minimum(w[:, :3], w[:, 3:]).mean(axis=1)
    inv = 1.0 / 3.0
    return w1 * inv, w3 * inv, opp * inv


def _bgsub(M):
    s31 = uniform_filter1d(M, 31, axis=0, mode="nearest")
    s9 = uniform_filter1d(M, 9, axis=0, mode="nearest")
    return np.maximum(M - (31.0 * s31 - 9.0 * s9) / 22.0, 0.0).astype(np.float32)


def _load_heats_tls(tags, split, grids_2cm, grids_1cm=None):
    pfx = "oof" if split == "train" else "test_heat"
    out = {}
    for t in tags:
        d = dict(np.load(ROOT / "preds" / f"{pfx}_{t}.npz"))
        aligned = {}
        for k in sorted(grids_2cm):
            if src_of(k) not in ("FI", "SE"):
                continue
            zb2 = grids_2cm[k]["zb"]
            v = np.asarray(d[k], np.float32)
            if len(v) == len(zb2):
                aligned[k] = v
            else:
                if grids_1cm is not None:
                    zb1 = grids_1cm[k]["zb"]
                else:
                    zb1 = np.load(ROOT / "cache" / split / f"{k}.npz")["zb"]
                aligned[k] = np.interp(zb2, zb1, v).astype(np.float32)
        out[t] = aligned
    return out


def _subbin_z(h, zb, pk):
    dz = float(zb[1] - zb[0])
    out = np.empty(len(pk), np.float64)
    for j, i in enumerate(pk):
        if 0 < i < len(h) - 1:
            a, b, c = float(h[i - 1]), float(h[i]), float(h[i + 1])
            den = a - 2.0 * b + c
            off = 0.5 * (a - c) / den if abs(den) > 1e-9 else 0.0
            out[j] = float(zb[i]) + float(np.clip(off, -0.45, 0.45)) * dz
        else:
            out[j] = float(zb[i])
    return out


def extract_candidates(split, tls_ids, grids_2cm, hs, refs=None, fold=None, w_cn=0.0):
    rows = []
    for k in tls_ids:
        c6 = np.load(ROOT / "cache6" / split / f"{k}.npz")
        zb = c6["zb"].astype(np.float32)
        H = float(c6["H"])
        R = c6["R"].astype(np.float32)
        if w_cn > 0:
            h_cand = (0.80 - w_cn) * hs["v5"][k] + 0.10 * hs["n1"][k] + 0.10 * hs["tls_2cm_ug1"][k] + w_cn * hs["cn_rm1"][k]
        else:
            h_cand = 0.80 * hs["v5"][k] + 0.10 * hs["n1"][k] + 0.10 * hs["tls_2cm_ug1"][k]

        w1_1, w3_1, opp_1 = _w6_stats(maximum_filter1d(_bgsub(R[:, :, 1]), 5, axis=0))
        w1_0, w3_0, opp_0 = _w6_stats(maximum_filter1d(_bgsub(R[:, :, 0]), 5, axis=0))

        pk, _ = find_peaks(h_cand, height=0.10, distance=5)
        if len(pk) == 0:
            pk = np.array([int(np.argmax(h_cand))], dtype=np.int64)
        pzs = _subbin_z(h_cand, zb, pk)

        gt = refs[k] if refs is not None else None
        is_se = (src_of(k) == "SE")
        sid = SITES.index(k.split("_")[0]) if is_se else -1
        fl = int(fold[k]) if fold is not None else -1

        for j, i in enumerate(pk):
            z = float(pzs[j])
            y = int(np.min(np.abs(gt - z)) <= 0.05) if gt is not None else -1
            dp = z - float(pzs[j - 1]) if j > 0 else 1.0
            dn = float(pzs[j + 1]) - z if j < len(pzs) - 1 else 1.0
            hp = float(h_cand[pk[j - 1]]) if j > 0 else 0.0
            hn = float(h_cand[pk[j + 1]]) if j < len(pzs) - 1 else 0.0
            lo5, hi5 = max(0, i - 5), min(len(h_cand), i + 6)
            lo2, hi2 = max(0, i - 2), min(len(h_cand), i + 3)
            row = {
                "k": k, "is_se": int(is_se), "fold": fl, "sid": sid,
                "z": z, "bin": int(i), "y": y,
                "h_cand": float(h_cand[i]),
                "h_v5": float(hs["v5"][k][lo2:hi2].max()),
                "d2rm": float(hs["d2rm"][k][lo2:hi2].max()),
                "gru1": float(hs["gru1"][k][lo2:hi2].max()),
                "n1": float(hs["n1"][k][lo2:hi2].max()),
                "nrm2": float(hs["nrm2"][k][lo2:hi2].max()),
                "unet2": float(hs["unet2"][k][lo2:hi2].max()),
                "se_ug1": float(hs["se_ug1"][k][lo2:hi2].max()),
                "tls_2cm_ug1": float(hs["tls_2cm_ug1"][k][lo2:hi2].max()),
                "cn_rm1": float(hs["cn_rm1"][k][lo2:hi2].max()),
                "sharp5": float(h_cand[i] - h_cand[lo5:hi5].mean()),
                "d_min_nb": float(min(dp, dn)),
                "h_rel_nb": float(h_cand[i] - max(hp if dp < 0.12 else 0.0, hn if dn < 0.12 else 0.0)),
                "zr": float(z / max(H, 1.0)),
                "w3_1": float(w3_1[i]), "opp_1": float(opp_1[i]),
                "r31_1": float(w3_1[i] / (w1_1[i] + 0.05)),
                "w3_0": float(w3_0[i]), "opp_0": float(opp_0[i]),
            }
            rows.append(row)
    return pd.DataFrame(rows)


def nms_tree_eval(df_se, sc, se_ks, refs, gvec, comb_mean, grids_2cm):
    """Exact greedy-NMS evaluation on (thr, dist_cm) matching V.DIST spacing."""
    thrs = np.round(np.arange(0.15, 0.76, 0.05), 2)
    dists = [0.04, 0.06, 0.08, 0.10]
    glist = [(float(t), d) for t in thrs for d in dists]
    short_m = np.array([grids_2cm[k]["H"] < 13.0 for k in se_ks])
    edge_m = np.array([k.startswith("edge_") for k in se_ks])
    ks_col = df_se["k"].values
    z_col = df_se["z"].values

    tab = np.zeros((len(glist), len(se_ks)))
    tree_idx = {k: np.flatnonzero(ks_col == k) for k in se_ks}
    for gi, (t, d) in enumerate(glist):
        for ki, k in enumerate(se_ks):
            ti = tree_idx[k]
            zs_all = z_col[ti]
            ps_all = sc[ti]
            m = ps_all >= t
            if not m.any():
                pz = np.array([float(zs_all[int(np.argmax(ps_all))])])
            else:
                zs, ps = zs_all[m], ps_all[m]
                ord_ = np.argsort(-ps)
                keep = []
                for idx in ord_:
                    z_i = float(zs[idx])
                    if all(abs(z_i - kz) >= d - 1e-6 for kz in keep):
                        keep.append(z_i)
                pz = np.sort(keep)
            tab[gi, ki] = S.tree_prf(pz, refs[k])[2]
    nested, picks = V.nested_pick(tab, gvec)
    picked = [glist[i] for i in picks]
    return S.skill(nested.mean(), comb_mean), float(nested.mean()), float(nested[short_m].mean()), float(nested[edge_m].mean()), picked, tab, glist


def encode_candidates_to_heatmap(zs, scores, zb, scale=1.0):
    """Encode candidate (z, score) pairs into 1-cm heatmap with exact parabolic sub-bin z recovery under W.peaks."""
    L = len(zb)
    dz = float(zb[1] - zb[0])
    h = np.zeros(L, np.float32)
    for z, p in zip(zs, scores):
        if p <= 0.0:
            continue
        i = int(np.clip(round((float(z) - float(zb[0])) / dz), 1, L - 2))
        off = float(np.clip((float(z) - float(zb[i])) / dz, -0.45, 0.45))
        ps = float(p * scale)
        # Parabolic formula in W.peaks: 0.5*(a-c)/(a-2*b+c) == +off when a=p*(0.6-0.8*off), c=p*(0.6+0.8*off)
        a = max(0.0, ps * (0.6 - 0.8 * off))
        c = max(0.0, ps * (0.6 + 0.8 * off))
        if ps > h[i]:
            h[i] = ps
        if a > h[i - 1]:
            h[i - 1] = a
        if c > h[i + 1]:
            h[i + 1] = c
    return h


def fit_lr_oof(df, se_ks, C=0.05, sw_se=3.0, fcols=None):
    se_m = (df["is_se"].values == 1)
    X_all = df[fcols].values
    y_all = df["y"].values
    oof5 = np.zeros(se_m.sum(), np.float64)
    ooflo = np.zeros(se_m.sum(), np.float64)
    folds = df["fold"].values
    sids = df["sid"].values
    se_folds = folds[se_m]
    se_sids = sids[se_m]

    for f in range(5):
        tr = (folds != f)
        te = (se_folds == f)
        sw = np.where(df["is_se"].values[tr] == 1, sw_se, 1.0)
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))
        lr.fit(X_all[tr], y_all[tr], logisticregression__sample_weight=sw)
        oof5[te] = lr.predict_proba(X_all[se_m][te])[:, 1]

    for s_i in range(len(SITES)):
        tr = (sids != s_i)
        te = (se_sids == s_i)
        sw = np.where(df["is_se"].values[tr] == 1, sw_se, 1.0)
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))
        lr.fit(X_all[tr], y_all[tr], logisticregression__sample_weight=sw)
        ooflo[te] = lr.predict_proba(X_all[se_m][te])[:, 1]

    lr_full = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))
    sw_full = np.where(df["is_se"].values == 1, sw_se, 1.0)
    lr_full.fit(X_all, y_all, logisticregression__sample_weight=sw_full)
    return oof5, ooflo, lr_full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prepare", "finalize"])
    args = ap.parse_args()

    G = E.grids()
    g1, g2, fold = G["g1"], G["g2"], G["fold"]
    refs, _, _, _, top = V.setup(LABELS, "v5")
    tls_tr = sorted(k for k in g2 if src_of(k) in ("FI", "SE"))
    se_ks = [k for k in tls_tr if src_of(k) == "SE"]
    fk_se = np.array([fold[k] for k in se_ks])
    sid_se = np.array([SITES.index(k.split("_")[0]) for k in se_ks])

    _, ct = V.comb_table(se_ks, refs, top)
    cb5, _ = V.nested_pick(ct, fk_se)
    cblo, _ = V.nested_pick(ct, sid_se)

    tags = ["v5", "d2rm", "gru1", "n1", "nrm2", "unet2", "se_ug1", "tls_2cm_ug1", "cn_rm1"]

    if args.mode == "prepare":
        hs_tr = _load_heats_tls(tags, "train", g2, grids_1cm=g1)
        test_ids = sorted(p.stem for p in (ROOT / "cache2/test").glob("*.npz") if src_of(p.stem) in ("FI", "SE"))
        test_g2 = {k: dict(np.load(ROOT / "cache2/test" / f"{k}.npz")) for k in test_ids}
        hs_te = _load_heats_tls(tags, "test", test_g2)

        fcols_nocn = ["h_v5", "d2rm", "gru1", "n1", "nrm2", "unet2", "se_ug1", "tls_2cm_ug1",
                      "sharp5", "d_min_nb", "h_rel_nb", "zr", "w3_1", "opp_1", "r31_1", "w3_0", "opp_0"]
        fcols_wcn = ["h_v5", "d2rm", "gru1", "n1", "nrm2", "unet2", "se_ug1", "tls_2cm_ug1", "cn_rm1",
                     "sharp5", "d_min_nb", "h_rel_nb", "zr", "w3_1", "opp_1", "r31_1", "w3_0", "opp_0"]

        # Evaluate pure v5 baseline first
        sets = list(itertools.product(V.THR, V.DIST))
        tab_v5 = np.array([[S.tree_prf(Fv2.predict(hs_tr["v5"][k], g2[k]["zb"], top[k], *g, 0), refs[k])[2] for k in se_ks] for g in sets])
        n5_v5, _ = V.nested_pick(tab_v5, fk_se)
        nlo_v5, _ = V.nested_pick(tab_v5, sid_se)
        short_m = np.array([g2[k]["H"] < 13.0 for k in se_ks])
        edge_m = np.array([k.startswith("edge_") for k in se_ks])
        print(f"Baseline v5 (W.peaks)        | 5f {S.skill(n5_v5.mean(), cb5.mean()):+.4f} ({n5_v5.mean():.4f}) Sh {n5_v5[short_m].mean():.4f} Ed {n5_v5[edge_m].mean():.4f} | "
              f"LOSO {S.skill(nlo_v5.mean(), cblo.mean()):+.4f} ({nlo_v5.mean():.4f}) Sh {nlo_v5[short_m].mean():.4f} Ed {nlo_v5[edge_m].mean():.4f}")

        best_cfg = None
        for w_cn in (0.0, 0.05):
            df_tr = extract_candidates("train", tls_tr, g2, hs_tr, refs=refs, fold=fold, w_cn=w_cn)
            se_df = df_tr[df_tr["is_se"] == 1].reset_index(drop=True)
            for fname, fcols in [("nocn(17)", fcols_nocn), ("wcn(18)", fcols_wcn)]:
                if w_cn > 0 and fname == "nocn(17)":
                    continue
                for C, sw in [(0.05, 3.0), (0.02, 2.0)]:
                    oof5, ooflo, lr_full = fit_lr_oof(df_tr, se_ks, C=C, sw_se=sw, fcols=fcols)
                    r5 = nms_tree_eval(se_df, oof5, se_ks, refs, fk_se, cb5.mean(), g2)
                    rlo = nms_tree_eval(se_df, ooflo, se_ks, refs, sid_se, cblo.mean(), g2)
                    label = f"wcn={w_cn:.2f} {fname} C={C} sw={sw:.0f}"
                    print(f"  {label:30s} | 5f {r5[0]:+.4f} ({r5[1]:.4f}) Sh {r5[2]:.4f} Ed {r5[3]:.4f} | "
                          f"LOSO {rlo[0]:+.4f} ({rlo[1]:.4f}) Sh {rlo[2]:.4f} Ed {rlo[3]:.4f}", flush=True)
                    bal = 0.5 * (r5[0] + rlo[0])
                    if best_cfg is None or bal > best_cfg[0]:
                        best_cfg = (bal, label, w_cn, fcols, C, sw, df_tr, oof5, ooflo, lr_full)

        _, best_label, w_cn, fcols, C, sw, df_tr, se_lr5, se_lrlo, lr_full = best_cfg
        print(f"\nSelected best LR config for TabPFN & finalization: {best_label}", flush=True)
        df_te = extract_candidates("test", test_ids, test_g2, hs_te, w_cn=w_cn)
        se_lr_te = lr_full.predict_proba(df_te[df_te["is_se"] == 1][fcols].values)[:, 1]

        np.savez_compressed(
            ROOT / "preds/se_cand_tables.npz",
            X_tr=df_tr[fcols].values.astype(np.float32),
            y_tr=df_tr["y"].values.astype(np.int64),
            is_se_tr=df_tr["is_se"].values.astype(np.int64),
            fold_tr=df_tr["fold"].values.astype(np.int64),
            sid_tr=df_tr["sid"].values.astype(np.int64),
            k_tr=df_tr["k"].values,
            z_tr=df_tr["z"].values.astype(np.float64),
            h_v5_tr=df_tr["h_v5"].values.astype(np.float32),
            X_te=df_te[fcols].values.astype(np.float32),
            is_se_te=df_te["is_se"].values.astype(np.int64),
            k_te=df_te["k"].values,
            z_te=df_te["z"].values.astype(np.float64),
            h_v5_te=df_te["h_v5"].values.astype(np.float32),
            se_lr5=se_lr5.astype(np.float32),
            se_lrlo=se_lrlo.astype(np.float32),
            se_lr_te=se_lr_te.astype(np.float32),
            fcols=np.array(fcols),
            best_label=np.array([best_label]),
        )
        print(f"Saved preds/se_cand_tables.npz (TR={len(df_tr)} [SE={(df_tr['is_se']==1).sum()}], TE={len(df_te)} [SE={(df_te['is_se']==1).sum()}], C={len(fcols)})", flush=True)

    else:
        tab_cand = np.load(ROOT / "preds/se_cand_tables.npz", allow_pickle=True)
        pfn = np.load(ROOT / "preds/se_tabpfn_preds.npz", allow_pickle=False)
        se_m_tr = (tab_cand["is_se_tr"] == 1)
        se_m_te = (tab_cand["is_se_te"] == 1)

        df_se = pd.DataFrame({
            "k": tab_cand["k_tr"][se_m_tr],
            "z": tab_cand["z_tr"][se_m_tr],
            "fold": tab_cand["fold_tr"][se_m_tr],
            "sid": tab_cand["sid_tr"][se_m_tr],
        })
        lr5, lrlo, lr_te = tab_cand["se_lr5"], tab_cand["se_lrlo"], tab_cand["se_lr_te"]
        pfn5, pfnlo, pfn_te = pfn["oof_5f"], pfn["oof_loso"], pfn["pred_test"]

        cands = {
            "pure_lr": (lr5, lrlo, lr_te),
            "pfn_solo": (pfn5, pfnlo, pfn_te),
            "blend_70lr_30pfn": (0.7 * lr5 + 0.3 * pfn5, 0.7 * lrlo + 0.3 * pfnlo, 0.7 * lr_te + 0.3 * pfn_te),
            "blend_50lr_50pfn": (0.5 * lr5 + 0.5 * pfn5, 0.5 * lrlo + 0.5 * pfnlo, 0.5 * lr_te + 0.5 * pfn_te),
        }

        print("=== Candidate Reranker NMS Comparison (5-fold & LOSO) ===", flush=True)
        nms_res = {}
        for nm, (s5, slo, _) in cands.items():
            r5 = nms_tree_eval(df_se, s5, se_ks, refs, fk_se, cb5.mean(), g2)
            rlo = nms_tree_eval(df_se, slo, se_ks, refs, sid_se, cblo.mean(), g2)
            nms_res[nm] = (r5, rlo)
            print(f"  {nm:20s} | 5f {r5[0]:+.4f} ({r5[1]:.4f}) Sh {r5[2]:.4f} Ed {r5[3]:.4f} picks={r5[4]} | "
                  f"LOSO {rlo[0]:+.4f} ({rlo[1]:.4f}) Sh {rlo[2]:.4f} Ed {rlo[3]:.4f}", flush=True)

        # Pick pure winner (= pure_lr), and check if any pfn variant strictly beats pure_lr on BOTH 5f AND LOSO!
        pure_5f, pure_lo = nms_res["pure_lr"][0][0], nms_res["pure_lr"][1][0]
        pfn_choice = None
        best_pfn_bal = -1e9
        for nm in ("blend_70lr_30pfn", "blend_50lr_50pfn", "pfn_solo"):
            s5, slo = nms_res[nm][0][0], nms_res[nm][1][0]
            if s5 > pure_5f + 1e-6 and slo > pure_lo + 1e-6:
                bal = 0.5 * (s5 + slo)
                if bal > best_pfn_bal:
                    best_pfn_bal = bal
                    pfn_choice = nm

        print(f"\nTabPFN strict dual improvement check: selected = {pfn_choice or 'NONE (reuse pure_lr for SE)'}", flush=True)

        # Load test grids and base v5 heatmaps for SE
        test_ids = sorted(p.stem for p in (ROOT / "cache2/test").glob("*.npz") if src_of(p.stem) == "SE")
        test_g2 = {k: dict(np.load(ROOT / "cache2/test" / f"{k}.npz")) for k in test_ids}
        v5_oof = dict(np.load(ROOT / "preds/oof_v5.npz"))
        v5_te = dict(np.load(ROOT / "preds/test_heat_v5.npz"))

        def encode_and_verify(nm, s5, slo, ste):
            # Calibrate amplitude into V.THR (0.05..0.60) if median picked thr >= 0.50
            picked_thrs = [p[0] for p in nms_res[nm][0][4]]
            med_thr = float(np.median(picked_thrs))
            scale = 0.70 if med_thr >= 0.50 else 1.0
            print(f"\nEncoding [{nm}] (med NMS thr={med_thr:.2f} -> scale={scale:.2f})...", flush=True)

            # Build 5-fold OOF encoded heatmap & test encoded heatmap
            h_oof = {}
            for k in se_ks:
                m = (df_se["k"].values == k)
                h_oof[k] = encode_candidates_to_heatmap(df_se["z"].values[m], s5[m], g2[k]["zb"], scale=scale)
            h_te = {}
            k_te_se = tab_cand["k_te"][se_m_te]
            z_te_se = tab_cand["z_te"][se_m_te]
            for k in test_ids:
                m = (k_te_se == k)
                h_te[k] = encode_candidates_to_heatmap(z_te_se[m], ste[m], test_g2[k]["zb"], scale=scale)

            # Build LOSO encoded heatmap solely for LOSO verification
            h_lo = {}
            for k in se_ks:
                m = (df_se["k"].values == k)
                h_lo[k] = encode_candidates_to_heatmap(df_se["z"].values[m], slo[m], g2[k]["zb"], scale=scale)

            # Assert W.peaks at matching (thr*scale, 6) matches greedy NMS (thr, 0.06) closely!
            ref_thr = picked_thrs[0]
            nms_vals = [S.tree_prf(np.sort([z for z, sc in zip(df_se["z"].values[df_se["k"].values == k], s5[df_se["k"].values == k]) if sc >= ref_thr]), refs[k])[2]
                        for k in se_ks]
            # Use full greedy NMS at (ref_thr, 0.06) vs W.peaks(round(ref_thr*scale,2), 6)
            glist_n = nms_res[nm][0][6]
            tab_n = nms_res[nm][0][5]
            i_06 = glist_n.index((round(ref_thr, 2), 0.06))
            f1_nms_06 = float(tab_n[i_06].mean())
            f1_wp_06 = float(np.mean([S.tree_prf(Fv2.predict(h_oof[k], g2[k]["zb"], top[k], ref_thr * scale, 6, 0), refs[k])[2] for k in se_ks]))
            diff = abs(f1_wp_06 - f1_nms_06)
            print(f"  Encoding verification at thr={ref_thr:.2f}->scaled {ref_thr*scale:.3f}, dist=6: "
                  f"greedy_NMS={f1_nms_06:.4f} vs W.peaks={f1_wp_06:.4f} (diff={diff:.4f})", flush=True)
            assert diff <= 0.005, f"Encoding mismatch too large: {diff:.4f}"

            # Evaluate pure encoded & hybrids with v5 under exact W.peaks (V.THR, V.DIST)!
            sets = list(itertools.product(V.THR, V.DIST))
            best_alpha, best_h_oof, best_h_te, best_sc = None, None, None, -1e9
            for alpha in (1.0, 0.85, 0.70, 0.50):
                hc_5 = {k: (alpha * h_oof[k] + (1.0 - alpha) * v5_oof[k]).astype(np.float32) for k in se_ks}
                hc_lo = {k: (alpha * h_lo[k] + (1.0 - alpha) * v5_oof[k]).astype(np.float32) for k in se_ks}
                t5 = np.array([[S.tree_prf(Fv2.predict(hc_5[k], g2[k]["zb"], top[k], *g, 0), refs[k])[2] for k in se_ks] for g in sets])
                tlo = np.array([[S.tree_prf(Fv2.predict(hc_lo[k], g2[k]["zb"], top[k], *g, 0), refs[k])[2] for k in se_ks] for g in sets])
                n5, pk5 = V.nested_pick(t5, fk_se)
                nlo, _ = V.nested_pick(tlo, sid_se)
                sk5, sklo = S.skill(n5.mean(), cb5.mean()), S.skill(nlo.mean(), cblo.mean())
                short_m = np.array([g2[k]["H"] < 13.0 for k in se_ks]); edge_m = np.array([k.startswith("edge_") for k in se_ks])
                print(f"  W.peaks alpha={alpha:.2f} | 5f {sk5:+.4f} ({n5.mean():.4f}) Sh {n5[short_m].mean():.4f} Ed {n5[edge_m].mean():.4f} | "
                      f"LOSO {sklo:+.4f} ({nlo.mean():.4f}) | picks={[sets[i] for i in pk5]}", flush=True)
                bal = 0.5 * (sk5 + sklo)
                if alpha == 1.0 or bal > best_sc + 1e-4:
                    best_sc = bal
                    best_alpha = alpha
                    best_h_oof = hc_5
                    best_h_te = {k: (alpha * h_te[k] + (1.0 - alpha) * v5_te[k]).astype(np.float32) for k in test_ids}
            print(f"  -> Selected alpha={best_alpha:.2f} for [{nm}]", flush=True)
            return best_h_oof, best_h_te

        se_oof_pure, se_te_pure = encode_and_verify("pure_lr", *cands["pure_lr"])
        np.savez_compressed(ROOT / "preds/oof_se_v7_pure.npz", **se_oof_pure)
        np.savez_compressed(ROOT / "preds/test_heat_se_v7_pure.npz", **se_te_pure)
        print("Saved preds/{oof,test_heat}_se_v7_pure.npz", flush=True)

        if pfn_choice is not None:
            se_oof_pfn, se_te_pfn = encode_and_verify(pfn_choice, *cands[pfn_choice])
            np.savez_compressed(ROOT / "preds/oof_se_v7_pfn.npz", **se_oof_pfn)
            np.savez_compressed(ROOT / "preds/test_heat_se_v7_pfn.npz", **se_te_pfn)
            print(f"Saved preds/{{oof,test_heat}}_se_v7_pfn.npz (using {pfn_choice})", flush=True)
        else:
            np.savez_compressed(ROOT / "preds/oof_se_v7_pfn.npz", **se_oof_pure)
            np.savez_compressed(ROOT / "preds/test_heat_se_v7_pfn.npz", **se_te_pure)
            print("Saved preds/{oof,test_heat}_se_v7_pfn.npz (copied pure_lr for SE)", flush=True)


if __name__ == "__main__":
    main()
