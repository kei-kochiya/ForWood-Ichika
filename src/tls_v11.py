"""Phase 3.2 (FI & SE): Clean 1-cm TLS Whorl Upgrades fusing Multi-View 2D (mv2d_tls1)
and Re-Centered Relief (unet_gru_rc1) under Strict Dual-CV (5-fold + LOPO/LOSO).

Respects ALL proven invariants:
  - FI: Enforces dist=12 stability (no fragile dist=6/8 jump), evaluated on 5-fold AND 6-plot LOPO.
  - SE: z >= 0.35 m, strictly pure 1-cm candidate positions, alpha=1.0 encoding,
        unanimous 5/5 folds at dist=6, strictly beating se_v8 on BOTH 5-fold AND 5-site LOSO.
"""
import itertools
import sys
import time
from pathlib import Path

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
import final_v2 as Fv2
import patch_refiner as PR
import score_v2 as S
import tls_v10 as T10
from ensemble import src_of

LABELS = str(DATA / "train" / "branch_references.csv")
SITES = T10.SITES
FI_PLOTS = T10.FI_PLOTS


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
        "mv2d_tls1", "unet_gru_rc1",
    ]
    zb_tr = {k: g2[k]["zb"] for k in tls_tr}
    hs_tr = T10._load_aligned_heats(tags, "train", zb_tr)

    tls_te = sorted(p.stem for p in (ROOT / "cache2/test").glob("*.npz") if src_of(p.stem) in ("FI", "SE"))
    fi_te_ids = [k for k in tls_te if src_of(k) == "FI"]
    se_te_ids = [k for k in tls_te if src_of(k) == "SE"]
    zb_te = {k: np.load(ROOT / "cache2/test" / f"{k}.npz")["zb"] for k in tls_te}
    hs_te = T10._load_aligned_heats(tags, "test", zb_te)

    # ------------------------------------------------------------------
    # PART 1: FI (v5 + mv2d_tls1 + unet_gru_rc1, strictly locked dist=12)
    # ------------------------------------------------------------------
    fi_b5, _, fi_pk5 = T10.eval_wpeaks(hs_tr["v5"], fi_ks, zb_tr, refs, top, fk_fi, cb_fi5, fixed_dist=12)
    fi_bl, _, fi_pkl = T10.eval_wpeaks(hs_tr["v5"], fi_ks, zb_tr, refs, top, pl_fi, cb_fil, fixed_dist=12)
    print(f"=== FI Upgrades (v5 base d=12: 5f={fi_b5:+.4f} LOPO={fi_bl:+.4f}) ===", flush=True)

    best_fi = (0.5 * (fi_b5 + fi_bl), "v5_untouched", hs_tr["v5"], hs_te["v5"], fi_b5, fi_bl, fi_pk5)
    for w_mv in (0.25, 0.35, 0.40, 0.45, 0.50):
        for p_mv in (1.0, 1.4):
            for w_rc in (0.0, 0.08, 0.12, 0.16):
                w_5 = 1.0 - w_mv - w_rc
                if w_5 < 0.35:
                    continue
                hc = {
                    k: (w_5 * hs_tr["v5"][k] + w_mv * (hs_tr["mv2d_tls1"][k] ** p_mv) + w_rc * hs_tr["unet_gru_rc1"][k]).astype(np.float32)
                    for k in fi_ks
                }
                s5, _, pk5 = T10.eval_wpeaks(hc, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5, fixed_dist=12)
                sl, _, pkl = T10.eval_wpeaks(hc, fi_ks, zb_tr, refs, top, pl_fi, cb_fil, fixed_dist=12)
                # Also check d=10 & d=14 so we pick a rock-solid smooth optimum (not fragile threshold)
                s10, _, _ = T10.eval_wpeaks(hc, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5, fixed_dist=10)
                s14, _, _ = T10.eval_wpeaks(hc, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5, fixed_dist=14)
                if s5 > fi_b5 + 0.002 and sl > fi_bl + 0.002 and min(s10, s14) > fi_b5 + 0.002:
                    sc = 0.5 * (s5 + sl)
                    print(f"  FI wmv={w_mv:.2f}(p={p_mv}) wrc={w_rc:.2f} | d12: 5f={s5:+.4f} LOPO={sl:+.4f} pk={pk5[0]} | d10={s10:+.4f} d14={s14:+.4f}", flush=True)
                    if sc > best_fi[0]:
                        ht = {
                            k: (w_5 * hs_te["v5"][k] + w_mv * (hs_te["mv2d_tls1"][k] ** p_mv) + w_rc * hs_te["unet_gru_rc1"][k]).astype(np.float32)
                            for k in fi_te_ids
                        }
                        best_fi = (sc, f"fi_v5_mv{w_mv:.2f}p{p_mv}_rc{w_rc:.2f}", hc, ht, s5, sl, pk5)

    print(f"-> SELECTED FI: {best_fi[1]} (5f={best_fi[4]:+.4f}, LOPO={best_fi[5]:+.4f}, pk={best_fi[6]})", flush=True)
    np.savez_compressed(ROOT / "preds" / "oof_fi_v11.npz", **{k: best_fi[2][k].astype(np.float32) for k in fi_ks})
    np.savez_compressed(ROOT / "preds" / "test_heat_fi_v11.npz", **{k: best_fi[3][k].astype(np.float32) for k in fi_te_ids})

    # ------------------------------------------------------------------
    # PART 2: SE (se_v8 baseline + pure 1-cm mv2d/rc1 proposer & TLS-LR)
    # ------------------------------------------------------------------
    se_v8_oof = dict(np.load(ROOT / "preds" / "oof_se_v8.npz"))
    se_v8_te = dict(np.load(ROOT / "preds" / "test_heat_se_v8.npz"))
    se_b5, _, se_pk5 = T10.eval_wpeaks(se_v8_oof, se_ks, zb_tr, refs, top, fk_se, cb_se5, fixed_dist=6)
    se_bl, _, se_pkl = T10.eval_wpeaks(se_v8_oof, se_ks, zb_tr, refs, top, si_se, cb_sel, fixed_dist=6)
    print(f"\n=== SE Upgrades (se_v8 d=6: 5f={se_b5:+.4f} LOSO={se_bl:+.4f}) ===", flush=True)

    best_se = (0.5 * (se_b5 + se_bl), "se_v8_untouched", {k: se_v8_oof[k] for k in se_ks}, {k: se_v8_te[k] for k in se_te_ids}, se_b5, se_bl)
    fcols17 = [
        "h_prop", "d2rm", "gru1", "n1", "nrm2", "unet2", "se_ug1", "tls_2cm_ug1",
        "sharp5", "d_min_nb", "h_rel_nb", "zr", "w3_1", "opp_1", "r31_1", "w3_0", "opp_0",
    ]

    def build_df_with_extra(split_nm, ids, zb_m, hs_m, prop_m, fold_m=None, ref_m=None):
        df = T10.extract_cand_table(split_nm, ids, zb_m, hs_m, prop_m, fold_m, ref_m)
        mv_v, rc_v = [], []
        for k in ids:
            hp = prop_m[k]
            is_se = 1 if src_of(k) == "SE" else 0
            pk_all, _ = find_peaks(hp, height=0.10, distance=5 if is_se else 8)
            pzs_all = T10._subbin_z(hp, zb_m[k], pk_all)
            pk = pk_all[pzs_all >= 0.35]
            if len(pk) == 0:
                vb = np.flatnonzero(zb_m[k] >= 0.35)
                pk = np.array([int(vb[np.argmax(hp[vb])]) if len(vb) else int(np.argmax(hp))], dtype=np.int64)
            mvk = hs_m["mv2d_tls1"][k]
            rck = hs_m["unet_gru_rc1"][k]
            for i in pk:
                lo2, hi2 = max(0, i - 2), min(len(mvk), i + 3)
                mv_v.append(float(mvk[lo2:hi2].max()))
                rc_v.append(float(rck[lo2:hi2].max()))
        df["mv2d"] = mv_v
        df["rc1"] = rc_v
        return df

    prop_specs = [
        ("v5_prop", hs_tr["v5"], hs_te["v5"]),
        ("0.85v5+0.15mv", {k: (0.85 * hs_tr["v5"][k] + 0.15 * hs_tr["mv2d_tls1"][k]).astype(np.float32) for k in tls_tr},
                          {k: (0.85 * hs_te["v5"][k] + 0.15 * hs_te["mv2d_tls1"][k]).astype(np.float32) for k in tls_te}),
        ("0.80v5+0.20mv", {k: (0.80 * hs_tr["v5"][k] + 0.20 * hs_tr["mv2d_tls1"][k]).astype(np.float32) for k in tls_tr},
                          {k: (0.80 * hs_te["v5"][k] + 0.20 * hs_te["mv2d_tls1"][k]).astype(np.float32) for k in tls_te}),
        ("0.80v5+0.12mv+0.08rc", {k: (0.80 * hs_tr["v5"][k] + 0.12 * hs_tr["mv2d_tls1"][k] + 0.08 * hs_tr["unet_gru_rc1"][k]).astype(np.float32) for k in tls_tr},
                                 {k: (0.80 * hs_te["v5"][k] + 0.12 * hs_te["mv2d_tls1"][k] + 0.08 * hs_te["unet_gru_rc1"][k]).astype(np.float32) for k in tls_te}),
    ]

    for pnm, ptr, pte in prop_specs:
        dtr = build_df_with_extra("train", tls_tr, zb_tr, hs_tr, ptr, fold, refs)
        m_se_tr = dtr["is_se"].values == 1
        dte = None
        for fnm, fcols in (
            ("cols17", fcols17),
            ("cols18_mv", fcols17 + ["mv2d"]),
            ("cols19_mvrc", fcols17 + ["mv2d", "rc1"]),
        ):
            for C_val in (0.05, 0.10):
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
                    d6_5, _, _ = T10.eval_wpeaks(h5, se_ks, zb_tr, refs, top, fk_se, cb_se5, fixed_dist=6)
                    d6_l, _, _ = T10.eval_wpeaks(hl, se_ks, zb_tr, refs, top, si_se, cb_sel, fixed_dist=6)
                    d6_unanimous = all(p[1] == 6 for p in pk5_)
                    if d6_unanimous and sk5 > se_b5 + 0.001 and skl > se_bl + 0.001:
                        print(f"  SE BEAT {pnm:20s} {fnm:11s} C={C_val:.2f} sw={sw_se:.1f} | 5f={sk5:+.4f} LOSO={skl:+.4f} (unanimous d=6)", flush=True)
                        sc = 0.5 * (sk5 + skl)
                        if sc > best_se[0]:
                            if dte is None:
                                dte = build_df_with_extra("test", tls_te, zb_te, hs_te, pte)
                            m_se_te = dte["is_se"].values == 1
                            clf_f = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
                            clf_f.fit(dtr[fcols], dtr["y"], logisticregression__sample_weight=sw_all)
                            ste = clf_f.predict_proba(dte[fcols])[:, 1].astype(np.float32)
                            ht = T10.encode_df(dte[m_se_te], ste[m_se_te], se_te_ids, zb_te, 1.0)
                            best_se = (sc, f"{pnm}_{fnm}_C{C_val}_sw{sw_se}", h5, ht, sk5, skl)

    print(f"-> SELECTED SE: {best_se[1]} (5f={best_se[4]:+.4f}, LOSO={best_se[5]:+.4f})", flush=True)
    np.savez_compressed(ROOT / "preds" / "oof_se_v11.npz", **{k: best_se[2][k].astype(np.float32) for k in se_ks})
    np.savez_compressed(ROOT / "preds" / "test_heat_se_v11.npz", **{k: best_se[3][k].astype(np.float32) for k in se_te_ids})
    print(f"Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
