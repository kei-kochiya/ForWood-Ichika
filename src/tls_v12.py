"""Phase 3 (FI & SE): Clean 1-cm TLS Whorl Upgrades fusing MV2DNetV2 (mv2d_tls2: 8-view + intensity + hit head)
with mv2d_tls1, unet_gru_rc1, v5, and wood-intensity candidate features under Strict Dual-CV (5-fold + LOPO/LOSO).

Respects ALL proven invariants:
  - FI: Enforces dist=12 stability + d=10/14 smoothness across 5-fold AND 6-plot LOPO.
  - SE: z >= 0.35 m, strictly pure 1-cm candidate positions, alpha=1.0 encoding,
        unanimous 5/5 folds at dist=6, strictly beating oof_se_v11 on BOTH 5-fold AND 5-site LOSO.
"""
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
from scipy.signal import find_peaks
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
import eval_v2 as V
import evalcv as E
import patch_refiner as PR
import tls_v10 as T10
from ensemble import src_of

LABELS = str(DATA / "train" / "branch_references.csv")
SITES = T10.SITES
FI_PLOTS = T10.FI_PLOTS


def _mv2_wood_profile(split: str, tid: str):
    """Extract 1D intensity & wood-branch profiles from cache_mv2d_v2 (mean across 8 views)."""
    d = np.load(ROOT / "cache_mv2d_v2" / split / f"{tid}.npz")
    mv = d["mv"].astype(np.float32)  # (8, 6, L, 48)
    # ch4: mean_I_norm(|v|<0.35); ch5: log1p(C_wood_br)
    # inner collar |u| < 0.35m -> bins around center 24 (bins 11..36 cover +-0.38m)
    i_in = mv[:, 4, :, 12:36].mean(axis=(0, 2))
    w_br = mv[:, 5, :, 10:38].max(axis=(0, 2))
    return i_in.astype(np.float32), w_br.astype(np.float32), float(d["H"])


def build_df_v12(split_nm, ids, zb_m, hs_m, prop_m, wood_cache, fold_m=None, ref_m=None):
    df = T10.extract_cand_table(split_nm, ids, zb_m, hs_m, prop_m, fold_m, ref_m)
    mv1_v, mv2_v, mv2h_v, rc_v, i_in_v, w_br_v, h_tree_v = [], [], [], [], [], [], []
    for k in ids:
        hp = prop_m[k]
        is_se = 1 if src_of(k) == "SE" else 0
        pk_all, _ = find_peaks(hp, height=0.10, distance=5 if is_se else 8)
        pzs_all = T10._subbin_z(hp, zb_m[k], pk_all)
        pk = pk_all[pzs_all >= 0.35]
        if len(pk) == 0:
            vb = np.flatnonzero(zb_m[k] >= 0.35)
            pk = np.array([int(vb[np.argmax(hp[vb])]) if len(vb) else int(np.argmax(hp))], dtype=np.int64)
        mv1k = hs_m["mv2d_tls1"][k]
        mv2k = hs_m["mv2d_tls2"][k]
        mv2hk = hs_m["mv2d_tls2_hit"][k]
        rck = hs_m["unet_gru_rc1"][k]
        iin, wbr, Hk = wood_cache[k]
        for i in pk:
            lo2, hi2 = max(0, i - 2), min(len(mv1k), i + 3)
            mv1_v.append(float(mv1k[lo2:hi2].max()))
            mv2_v.append(float(mv2k[lo2:hi2].max()))
            mv2h_v.append(float(mv2hk[lo2:hi2].max()))
            rc_v.append(float(rck[lo2:hi2].max()))
            i_in_v.append(float(iin[lo2:hi2].mean()))
            w_br_v.append(float(wbr[lo2:hi2].max()))
            h_tree_v.append(Hk / 25.0)
    df["mv2d1"] = mv1_v
    df["mv2d2"] = mv2_v
    df["mv2d2_hit"] = mv2h_v
    df["rc1"] = rc_v
    df["wood_i"] = i_in_v
    df["wood_br"] = w_br_v
    df["H_n"] = h_tree_v
    return df


def main():
    t0 = time.time()
    G = E.grids()
    g2, fold = G["g2"], G["fold"]
    refs, _, _, _, top = V.setup(LABELS, "v5")
    fi_ks = sorted(k for k in g2 if src_of(k) == "FI")
    se_ks = sorted(k for k in g2 if src_of(k) == "SE")
    tls_tr = fi_ks + se_ks

    fk_fi = np.array([fold[k] for k in fi_ks])
    pl_fi = np.array([FI_PLOTS.index(int(k) // 100) for k in fi_ks])
    fk_se = np.array([fold[k] for k in se_ks])
    si_se = np.array([SITES.index(k.split("_")[0]) for k in se_ks])

    _, ct_fi = V.comb_table(fi_ks, refs, top)
    cb_fi5 = float(PR.nested_pick_any(ct_fi, fk_fi)[0].mean())
    cb_fil = float(PR.nested_pick_any(ct_fi, pl_fi)[0].mean())
    _, ct_se = V.comb_table(se_ks, refs, top)
    cb_se5 = float(PR.nested_pick_any(ct_se, fk_se)[0].mean())
    cb_sel = float(PR.nested_pick_any(ct_se, si_se)[0].mean())

    tags = [
        "v5", "d2rm", "gru1", "n1", "nrm2", "unet2", "unet_attn1",
        "se_ug1", "tls_2cm_ug1", "cn_rm1", "unet_rm1", "unet_gru_rm1",
        "mv2d_tls1", "unet_gru_rc1", "mv2d_tls2", "mv2d_tls2_hit",
    ]
    zb_tr = {k: g2[k]["zb"] for k in tls_tr}
    hs_tr = T10._load_aligned_heats(tags, "train", zb_tr)

    tls_te = sorted(p.stem for p in (ROOT / "cache2/test").glob("*.npz") if src_of(p.stem) in ("FI", "SE"))
    fi_te_ids = [k for k in tls_te if src_of(k) == "FI"]
    se_te_ids = [k for k in tls_te if src_of(k) == "SE"]
    zb_te = {k: np.load(ROOT / "cache2/test" / f"{k}.npz")["zb"] for k in tls_te}
    hs_te = T10._load_aligned_heats(tags, "test", zb_te)

    wood_tr = {k: _mv2_wood_profile("train", k) for k in tls_tr}
    wood_te = {k: _mv2_wood_profile("test", k) for k in tls_te}

    # ------------------------------------------------------------------
    # PART 1: FI (v11_pure baseline vs mv2d_tls2 fusion + height-aware Stage-2)
    # ------------------------------------------------------------------
    fi_v11_oof = dict(np.load(ROOT / "preds" / "oof_fi_v11.npz"))
    fi_v11_te = dict(np.load(ROOT / "preds" / "test_heat_fi_v11.npz"))
    fi_b5, _, fi_pk5 = T10.eval_wpeaks(fi_v11_oof, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5, fixed_dist=12)
    fi_bl, _, fi_pkl = T10.eval_wpeaks(fi_v11_oof, fi_ks, zb_tr, refs, top, pl_fi, cb_fil, fixed_dist=12)
    print(f"=== FI Upgrades (v11_pure base d=12: 5f={fi_b5:+.4f} LOPO={fi_bl:+.4f}) ===", flush=True)

    best_fi = (0.5 * (fi_b5 + fi_bl), "fi_v11_untouched", {k: fi_v11_oof[k] for k in fi_ks}, {k: fi_v11_te[k] for k in fi_te_ids}, fi_b5, fi_bl, fi_pk5)

    for w_5 in (0.28, 0.34, 0.38):
        for w_m1 in (0.18, 0.25, 0.32):
            for w_m2 in (0.20, 0.28, 0.36):
                for w_rc in (0.08, 0.12):
                    tot = w_5 + w_m1 + w_m2 + w_rc
                    if abs(tot - 1.0) > 1e-4:
                        continue
                    hc = {
                        k: (w_5 * hs_tr["v5"][k] + w_m1 * hs_tr["mv2d_tls1"][k] + w_m2 * hs_tr["mv2d_tls2"][k] + w_rc * hs_tr["unet_gru_rc1"][k]).astype(np.float32)
                        for k in fi_ks
                    }
                    s5, _, pk5 = T10.eval_wpeaks(hc, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5, fixed_dist=12)
                    sl, _, pkl = T10.eval_wpeaks(hc, fi_ks, zb_tr, refs, top, pl_fi, cb_fil, fixed_dist=12)
                    s10, _, _ = T10.eval_wpeaks(hc, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5, fixed_dist=10)
                    s14, _, _ = T10.eval_wpeaks(hc, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5, fixed_dist=14)
                    if s5 > fi_b5 + 0.0008 and sl > fi_bl + 0.0008 and min(s10, s14) > fi_b5 - 0.002:
                        sc = 0.5 * (s5 + sl)
                        print(f"  FI BLEND w5={w_5:.2f} m1={w_m1:.2f} m2={w_m2:.2f} rc={w_rc:.2f} | d12: 5f={s5:+.4f} LOPO={sl:+.4f} pk={pk5[0]} | d10={s10:+.4f} d14={s14:+.4f}", flush=True)
                        if sc > best_fi[0]:
                            ht = {
                                k: (w_5 * hs_te["v5"][k] + w_m1 * hs_te["mv2d_tls1"][k] + w_m2 * hs_te["mv2d_tls2"][k] + w_rc * hs_te["unet_gru_rc1"][k]).astype(np.float32)
                                for k in fi_te_ids
                            }
                            best_fi = (sc, f"fi_blend_{w_5:.2f}_{w_m1:.2f}_{w_m2:.2f}_{w_rc:.2f}", hc, ht, s5, sl, pk5)

    # Also test gentle Stage-2 FI candidate reranker blended onto best_fi 1-cm proposer
    fi_prop_tr = {k: best_fi[2][k] for k in fi_ks}
    fi_prop_te = {k: best_fi[3][k] for k in fi_te_ids}
    # Build full tls prop using best_fi on FI and v5 on SE
    tls_prop_tr = {k: (fi_prop_tr[k] if src_of(k) == "FI" else hs_tr["v5"][k]) for k in tls_tr}
    tls_prop_te = {k: (fi_prop_te[k] if src_of(k) == "FI" else hs_te["v5"][k]) for k in tls_te}
    df_fi_tr = build_df_v12("train", tls_tr, zb_tr, hs_tr, tls_prop_tr, wood_tr, fold, refs)
    df_fi_te = build_df_v12("test", tls_te, zb_te, hs_te, tls_prop_te, wood_te)
    m_fi_tr = df_fi_tr["is_se"].values == 0
    m_fi_te = df_fi_te["is_se"].values == 0
    fi_fcols = [
        "h_prop", "v5", "mv2d1", "mv2d2", "mv2d2_hit", "rc1",
        "d2rm", "gru1", "n1", "nrm2", "unet2", "se_ug1",
        "sharp5", "d_min_nb", "h_rel_nb", "zr", "H_n", "w3_1", "opp_1", "r31_1", "wood_i", "wood_br",
    ]
    for C_val in (0.05, 0.15):
        s5_fi = np.zeros(len(df_fi_tr), np.float32)
        sl_fi = np.zeros(len(df_fi_tr), np.float32)
        for f in range(5):
            m = df_fi_tr["fold"].values == f
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
            clf.fit(df_fi_tr.loc[~m, fi_fcols], df_fi_tr.loc[~m, "y"])
            s5_fi[m] = clf.predict_proba(df_fi_tr.loc[m, fi_fcols])[:, 1]
        for pl in range(len(FI_PLOTS)):
            m = (df_fi_tr["is_se"].values == 0) & (df_fi_tr["pl"].values == pl)
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
            clf.fit(df_fi_tr.loc[~m, fi_fcols], df_fi_tr.loc[~m, "y"])
            sl_fi[m] = clf.predict_proba(df_fi_tr.loc[m, fi_fcols])[:, 1]
        h5_lr = T10.encode_df(df_fi_tr[m_fi_tr], s5_fi[m_fi_tr], fi_ks, zb_tr, 1.0)
        hl_lr = T10.encode_df(df_fi_tr[m_fi_tr], sl_fi[m_fi_tr], fi_ks, zb_tr, 1.0)
        for alpha_r in (0.20, 0.35, 0.50, 1.0):
            hc5 = {k: ((1.0 - alpha_r) * fi_prop_tr[k] + alpha_r * h5_lr[k]).astype(np.float32) for k in fi_ks}
            hcl = {k: ((1.0 - alpha_r) * fi_prop_tr[k] + alpha_r * hl_lr[k]).astype(np.float32) for k in fi_ks}
            s5, _, pk5 = T10.eval_wpeaks(hc5, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5, fixed_dist=12)
            sl, _, pkl = T10.eval_wpeaks(hcl, fi_ks, zb_tr, refs, top, pl_fi, cb_fil, fixed_dist=12)
            s10, _, _ = T10.eval_wpeaks(hc5, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5, fixed_dist=10)
            s14, _, _ = T10.eval_wpeaks(hc5, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5, fixed_dist=14)
            print(f"  FI Rerank C={C_val:.2f} a={alpha_r:.2f} | d12: 5f={s5:+.4f} LOPO={sl:+.4f} | d10={s10:+.4f} d14={s14:+.4f}", flush=True)
            if 0.5 * (s5 + sl) > best_fi[0] + 0.0005 and s5 > best_fi[4] + 0.0003 and sl > best_fi[5] + 0.0003 and min(s10, s14) > fi_b5:
                clf_f = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
                clf_f.fit(df_fi_tr[fi_fcols], df_fi_tr["y"])
                ste = clf_f.predict_proba(df_fi_te[fi_fcols])[:, 1].astype(np.float32)
                ht_lr = T10.encode_df(df_fi_te[m_fi_te], ste[m_fi_te], fi_te_ids, zb_te, 1.0)
                ht = {k: ((1.0 - alpha_r) * fi_prop_te[k] + alpha_r * ht_lr[k]).astype(np.float32) for k in fi_te_ids}
                best_fi = (0.5 * (s5 + sl), f"fi_rerank_C{C_val}_a{alpha_r}", hc5, ht, s5, sl, pk5)

    print(f"-> SELECTED FI: {best_fi[1]} (5f={best_fi[4]:+.4f}, LOPO={best_fi[5]:+.4f}, pk={best_fi[6]})", flush=True)
    np.savez_compressed(ROOT / "preds" / "oof_fi_v12.npz", **{k: best_fi[2][k].astype(np.float32) for k in fi_ks})
    np.savez_compressed(ROOT / "preds" / "test_heat_fi_v12.npz", **{k: best_fi[3][k].astype(np.float32) for k in fi_te_ids})

    # ------------------------------------------------------------------
    # PART 2: SE (v11_pure baseline + upgraded mv2d_tls2 proposer + intensity TLS-LR/LGB)
    # ------------------------------------------------------------------
    se_v11_oof = dict(np.load(ROOT / "preds" / "oof_se_v11.npz"))
    se_v11_te = dict(np.load(ROOT / "preds" / "test_heat_se_v11.npz"))
    se_b5, _, se_pk5 = T10.eval_wpeaks(se_v11_oof, se_ks, zb_tr, refs, top, fk_se, cb_se5, fixed_dist=6)
    se_bl, _, se_pkl = T10.eval_wpeaks(se_v11_oof, se_ks, zb_tr, refs, top, si_se, cb_sel, fixed_dist=6)
    print(f"\n=== SE Upgrades (v11_pure d=6: 5f={se_b5:+.4f} LOSO={se_bl:+.4f}) ===", flush=True)

    best_se = (0.5 * (se_b5 + se_bl), "se_v11_untouched", {k: se_v11_oof[k] for k in se_ks}, {k: se_v11_te[k] for k in se_te_ids}, se_b5, se_bl)
    fcols17 = [
        "h_prop", "d2rm", "gru1", "n1", "nrm2", "unet2", "se_ug1", "tls_2cm_ug1",
        "sharp5", "d_min_nb", "h_rel_nb", "zr", "w3_1", "opp_1", "r31_1", "w3_0", "opp_0",
    ]
    fcols_v12_m = fcols17 + ["mv2d2", "mv2d2_hit"]
    fcols_v12_w = fcols17 + ["mv2d2", "mv2d2_hit", "wood_i", "wood_br"]
    fcols_v12_all = fcols17 + ["mv2d1", "mv2d2", "mv2d2_hit", "rc1", "wood_i", "wood_br"]

    prop_specs = [
        ("0.80v5+0.12m1+0.08rc",
         {k: (0.80 * hs_tr["v5"][k] + 0.12 * hs_tr["mv2d_tls1"][k] + 0.08 * hs_tr["unet_gru_rc1"][k]).astype(np.float32) for k in tls_tr},
         {k: (0.80 * hs_te["v5"][k] + 0.12 * hs_te["mv2d_tls1"][k] + 0.08 * hs_te["unet_gru_rc1"][k]).astype(np.float32) for k in tls_te}),
        ("0.74v5+0.10m1+0.10m2+0.06rc",
         {k: (0.74 * hs_tr["v5"][k] + 0.10 * hs_tr["mv2d_tls1"][k] + 0.10 * hs_tr["mv2d_tls2"][k] + 0.06 * hs_tr["unet_gru_rc1"][k]).astype(np.float32) for k in tls_tr},
         {k: (0.74 * hs_te["v5"][k] + 0.10 * hs_te["mv2d_tls1"][k] + 0.10 * hs_te["mv2d_tls2"][k] + 0.06 * hs_te["unet_gru_rc1"][k]).astype(np.float32) for k in tls_te}),
        ("0.68v5+0.10m1+0.16m2+0.06rc",
         {k: (0.68 * hs_tr["v5"][k] + 0.10 * hs_tr["mv2d_tls1"][k] + 0.16 * hs_tr["mv2d_tls2"][k] + 0.06 * hs_tr["unet_gru_rc1"][k]).astype(np.float32) for k in tls_tr},
         {k: (0.68 * hs_te["v5"][k] + 0.10 * hs_te["mv2d_tls1"][k] + 0.16 * hs_te["mv2d_tls2"][k] + 0.06 * hs_te["unet_gru_rc1"][k]).astype(np.float32) for k in tls_te}),
        ("0.72v5+0.20m2+0.08rc",
         {k: (0.72 * hs_tr["v5"][k] + 0.20 * hs_tr["mv2d_tls2"][k] + 0.08 * hs_tr["unet_gru_rc1"][k]).astype(np.float32) for k in tls_tr},
         {k: (0.72 * hs_te["v5"][k] + 0.20 * hs_te["mv2d_tls2"][k] + 0.08 * hs_te["unet_gru_rc1"][k]).astype(np.float32) for k in tls_te}),
    ]

    for pnm, ptr, pte in prop_specs:
        dtr = build_df_v12("train", tls_tr, zb_tr, hs_tr, ptr, wood_tr, fold, refs)
        m_se_tr = dtr["is_se"].values == 1
        dte = None
        for fnm, fcols in (
            ("cols17", fcols17),
            ("cols19_m2", fcols_v12_m),
            ("cols21_m2w", fcols_v12_w),
            ("cols23_all", fcols_v12_all),
        ):
            for C_val in (0.05, 0.10, 0.15):
                for sw_se in (2.5, 3.0):
                    sw_all = np.where(m_se_tr, sw_se, 1.0)
                    s5_sc = np.zeros(len(dtr), np.float32)
                    sl_sc = np.zeros(len(dtr), np.float32)
                    for f in range(5):
                        m = dtr["fold"].values == f
                        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
                        clf.fit(dtr.loc[~m, fcols], dtr.loc[~m, "y"], logisticregression__sample_weight=sw_all[~m])
                        s5_sc[m] = clf.predict_proba(dtr.loc[m, fcols])[:, 1]
                    for si in range(len(SITES)):
                        m = m_se_tr & (dtr["sid"].values == si)
                        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
                        clf.fit(dtr.loc[~m, fcols], dtr.loc[~m, "y"], logisticregression__sample_weight=sw_all[~m])
                        sl_sc[m] = clf.predict_proba(dtr.loc[m, fcols])[:, 1]

                    h5 = T10.encode_df(dtr[m_se_tr], s5_sc[m_se_tr], se_ks, zb_tr, 1.0)
                    hl = T10.encode_df(dtr[m_se_tr], sl_sc[m_se_tr], se_ks, zb_tr, 1.0)
                    sk5, _, pk5_ = T10.eval_wpeaks(h5, se_ks, zb_tr, refs, top, fk_se, cb_se5)
                    skl, _, pkl_ = T10.eval_wpeaks(hl, se_ks, zb_tr, refs, top, si_se, cb_sel)
                    d6_unanimous = all(p[1] == 6 for p in pk5_)
                    if d6_unanimous and sk5 > se_b5 + 0.0005 and skl > se_bl + 0.0005:
                        print(f"  SE BEAT {pnm:27s} {fnm:10s} C={C_val:.2f} sw={sw_se:.1f} | 5f={sk5:+.4f} LOSO={skl:+.4f} (d=6)", flush=True)
                        sc = 0.5 * (sk5 + skl)
                        if sc > best_se[0]:
                            if dte is None:
                                dte = build_df_v12("test", tls_te, zb_te, hs_te, pte, wood_te)
                            m_se_te = dte["is_se"].values == 1
                            clf_f = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
                            clf_f.fit(dtr[fcols], dtr["y"], logisticregression__sample_weight=sw_all)
                            ste = clf_f.predict_proba(dte[fcols])[:, 1].astype(np.float32)
                            ht = T10.encode_df(dte[m_se_te], ste[m_se_te], se_te_ids, zb_te, 1.0)
                            best_se = (sc, f"{pnm}_{fnm}_C{C_val}_sw{sw_se}", h5, ht, sk5, skl)

    print(f"-> SELECTED SE: {best_se[1]} (5f={best_se[4]:+.4f}, LOSO={best_se[5]:+.4f})", flush=True)
    np.savez_compressed(ROOT / "preds" / "oof_se_v12.npz", **{k: best_se[2][k].astype(np.float32) for k in se_ks})
    np.savez_compressed(ROOT / "preds" / "test_heat_se_v12.npz", **{k: best_se[3][k].astype(np.float32) for k in se_te_ids})
    print(f"Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
