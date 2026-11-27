import os

os.environ["PYTHONWARNINGS"] = "ignore"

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


def _mask_low_z(h_map, zb_map, z_min: float):
    return {
        k: np.where(zb_map[k] < z_min, 0.0, h_map[k]).astype(np.float32)
        for k in h_map
    }


def _prf_counts(h_map, ids, zb_map, refs, top, thr: float, dist: int):
    """Return unclipped and clipped (TP, FP, FN, P_unclip, P_clip, n_pred)."""
    tp_u = fp_u = fn_u = 0
    tp_c = fp_c = fn_c = 0
    n_pred = 0
    for k in ids:
        pz = Fv2.predict(h_map[k], zb_map[k], top[k], thr, dist, 0)
        gt = np.sort(refs[k])
        n_pred += len(pz)
        if len(gt) == 0:
            fp_u += len(pz)
            fp_c += len(pz)
            continue
        tpu = S.tp_count(pz, gt)
        tp_u += tpu
        fp_u += len(pz) - tpu
        fn_u += len(gt) - tpu

        pz_c = pz[pz <= gt[-1] + S.TOL + S.EPS]
        tpc = S.tp_count(pz_c, gt)
        tp_c += tpc
        fp_c += len(pz_c) - tpc
        fn_c += len(gt) - tpc
    pu = tp_u / max(tp_u + fp_u, 1)
    pc = tp_c / max(tp_c + fp_c, 1)
    return dict(
        tp_u=tp_u, fp_u=fp_u, fn_u=fn_u, p_u=pu,
        tp_c=tp_c, fp_c=fp_c, fn_c=fn_c, p_c=pc, n_pred=n_pred,
    )


def _best_global_setting(h_map, ids, zb_map, refs, top, fixed_dist=None):
    dists = (fixed_dist,) if fixed_dist is not None else V.DIST
    sets = list(itertools.product(V.THR, dists))
    tab = np.array([
        [S.tree_prf(Fv2.predict(h_map[k], zb_map[k], top[k], *g, 0), refs[k])[2] for k in ids]
        for g in sets
    ])
    i_best = int(np.argmax(tab.mean(1)))
    return sets[i_best], float(tab[i_best].mean())


def _extract_cand_df_v14(split_nm, ids, zb_m, hs_m, prop_m, wood_d, fold_m=None, refs=None):
    df = T10.extract_cand_table(split_nm, ids, zb_m, hs_m, prop_m, fold_m, refs)
    cols_extra = {
        "mv2d": [], "rc1": [], "mv2g": [], "c3t": [], "c3s": [], "mv3": [],
        "c3t_sh": [], "c3s_sh": [], "mv3_sh": [],
        "w_in_wood": [], "w_mid_wood": [], "w_out_wood": [],
        "w_in_lin": [], "w_mid_lin": [], "w_in_sph": [],
        "w_in_rad": [], "w_in_pitch": [],
        "w_az_cov": [], "w_wood_std": [], "w_wood_rel": [], "w_vox_rel": [],
    }
    for k in ids:
        hp = prop_m[k]
        is_se = 1 if src_of(k) == "SE" else 0
        pk_all, _ = find_peaks(hp, height=0.10, distance=5 if is_se else 8)
        pzs_all = T10._subbin_z(hp, zb_m[k], pk_all)
        pk = pk_all[pzs_all >= 0.35]
        if len(pk) == 0:
            vb = np.flatnonzero(zb_m[k] >= 0.35)
            pk = np.array([int(vb[np.argmax(hp[vb])]) if len(vb) else int(np.argmax(hp))], dtype=np.int64)

        zb_k = zb_m[k]
        w_zb = wood_d[f"{k}_zb"]
        W_mat = wood_d[f"{k}_W"]
        if len(w_zb) != len(zb_k) or np.max(np.abs(w_zb - zb_k)) > 1e-4:
            W_al = np.column_stack([np.interp(zb_k, w_zb, W_mat[:, j]) for j in range(W_mat.shape[1])])
        else:
            W_al = W_mat

        h_mv = hs_m["mv2d_tls1"][k]
        h_rc = hs_m["unet_gru_rc1"][k]
        h_g2 = hs_m["mv2d_tls2_geo"][k]
        h_c3t = hs_m["cyl3d_tls1"][k]
        h_c3s = hs_m["cyl3d_se1"][k]
        h_mv3 = hs_m["mv2d_tls3"][k]

        for i in pk:
            lo2, hi2 = max(0, i - 2), min(len(zb_k), i + 3)
            lo3, hi3 = max(0, i - 3), min(len(zb_k), i + 4)
            lo12, hi12 = max(0, i - 12), min(len(zb_k), i + 13)
            cols_extra["mv2d"].append(float(h_mv[lo2:hi2].max()))
            cols_extra["rc1"].append(float(h_rc[lo2:hi2].max()))
            cols_extra["mv2g"].append(float(h_g2[lo2:hi2].max()))
            c3t_v = float(h_c3t[lo2:hi2].max())
            c3s_v = float(h_c3s[lo2:hi2].max())
            mv3_v = float(h_mv3[lo2:hi2].max())
            cols_extra["c3t"].append(c3t_v)
            cols_extra["c3s"].append(c3s_v)
            cols_extra["mv3"].append(mv3_v)
            cols_extra["c3t_sh"].append(c3t_v - float(h_c3t[lo12:hi12].mean()))
            cols_extra["c3s_sh"].append(c3s_v - float(h_c3s[lo12:hi12].mean()))
            cols_extra["mv3_sh"].append(mv3_v - float(h_mv3[lo12:hi12].mean()))

            w_win = W_al[lo3:hi3]
            cols_extra["w_in_wood"].append(float(w_win[:, 0].max()))
            cols_extra["w_mid_wood"].append(float(w_win[:, 1].max()))
            cols_extra["w_out_wood"].append(float(w_win[:, 2].max()))
            cols_extra["w_in_lin"].append(float(w_win[:, 3].max()))
            cols_extra["w_mid_lin"].append(float(w_win[:, 4].max()))
            cols_extra["w_in_sph"].append(float(w_win[:, 5].mean()))
            cols_extra["w_in_rad"].append(float(w_win[:, 6].max()))
            cols_extra["w_in_pitch"].append(float(w_win[:, 7].max()))
            cols_extra["w_az_cov"].append(float(w_win[:, 8].max()))
            cols_extra["w_wood_std"].append(float(w_win[:, 9].max()))
            cols_extra["w_wood_rel"].append(float(w_win[:, 10].max()))
            cols_extra["w_vox_rel"].append(float(w_win[:, 11].max()))

    for k_c, vals in cols_extra.items():
        assert len(vals) == len(df), f"Candidate mismatch on {k_c}: {len(vals)} != {len(df)}"
        df[k_c] = vals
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

    base_tags = [
        "v5", "d2rm", "gru1", "n1", "nrm2", "unet2", "unet_attn1",
        "se_ug1", "tls_2cm_ug1", "cn_rm1", "unet_rm1", "unet_gru_rm1",
        "mv2d_tls1", "unet_gru_rc1", "mv2d_tls2_geo",
    ]
    zb_tr = {k: g2[k]["zb"] for k in tls_tr}
    hs_base_tr = T10._load_aligned_heats(base_tags, "train", zb_tr)

    tls_te = sorted(p.stem for p in (ROOT / "cache2/test").glob("*.npz") if src_of(p.stem) in ("FI", "SE"))
    fi_te_ids = [k for k in tls_te if src_of(k) == "FI"]
    se_te_ids = [k for k in tls_te if src_of(k) == "SE"]
    zb_te = {k: np.load(ROOT / "cache2/test" / f"{k}.npz")["zb"] for k in tls_te}
    hs_base_te = T10._load_aligned_heats(base_tags, "test", zb_te)

    # Load 5f vs grp vs test predictions for our new pure-geo + 3D models (zero group leakage!)
    new_tags = ("cyl3d_tls1", "cyl3d_se1", "mv2d_tls3")
    hs_5f = dict(hs_base_tr)
    hs_grp = dict(hs_base_tr)
    hs_te = dict(hs_base_te)
    for tg in new_tags:
        hs_5f[tg] = T10._load_aligned_heats([tg], "train", zb_tr)[tg]
        hs_grp[tg] = T10._load_aligned_heats([f"{tg}_grp"], "train", zb_tr)[f"{tg}_grp"]
        hs_te[tg] = T10._load_aligned_heats([tg], "test", zb_te)[tg]

    zb_fi_tr = {k: zb_tr[k] for k in fi_ks}
    zb_se_tr = {k: zb_tr[k] for k in se_ks}
    zb_fi_te = {k: zb_te[k] for k in fi_te_ids}
    zb_se_te = {k: zb_te[k] for k in se_te_ids}
    fi_v11_tr = T10._load_aligned_heats(["fi_v11"], "train", zb_fi_tr)["fi_v11"]
    fi_v11_te = T10._load_aligned_heats(["fi_v11"], "test", zb_fi_te)["fi_v11"]
    se_v11_tr = T10._load_aligned_heats(["se_v11"], "train", zb_se_tr)["se_v11"]
    se_v11_te = T10._load_aligned_heats(["se_v11"], "test", zb_se_te)["se_v11"]

    hs_5f["fi_v11"] = fi_v11_tr
    hs_grp["fi_v11"] = fi_v11_tr
    hs_te["fi_v11"] = fi_v11_te

    wood_tr = dict(np.load(ROOT / "preds" / "wood3d_prof_train.npz"))
    wood_te = dict(np.load(ROOT / "preds" / "wood3d_prof_test.npz"))

    # ==================================================================
    # PART 1: FI Precision-Guarded Dual-CV Selection (Z < 0.50 m masked)
    # ==================================================================
    b5_d12, _, _ = T10.eval_wpeaks(fi_v11_tr, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5, fixed_dist=12)
    bL_d12, _, _ = T10.eval_wpeaks(fi_v11_tr, fi_ks, zb_tr, refs, top, pl_fi, cb_fil, fixed_dist=12)
    b5_fr, _, _ = T10.eval_wpeaks(fi_v11_tr, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5)
    bL_fr, _, _ = T10.eval_wpeaks(fi_v11_tr, fi_ks, zb_tr, refs, top, pl_fi, cb_fil)
    g_v11, _ = _best_global_setting(fi_v11_tr, fi_ks, zb_tr, refs, top)
    cnt_v11 = _prf_counts(fi_v11_tr, fi_ks, zb_tr, refs, top, *g_v11)
    te_cnt_v11 = sum(len(Fv2.predict(fi_v11_te[k], zb_te[k], float(zb_te[k][-1]), *g_v11, 0)) for k in fi_te_ids)
    print(
        f"=== FI Baseline fi_v11 ===\n"
        f"  d12: 5f={b5_d12:+.4f} LOPO={bL_d12:+.4f} | free: 5f={b5_fr:+.4f} LOPO={bL_fr:+.4f} | "
        f"g={g_v11} P_u={cnt_v11['p_u']:.4f} P_c={cnt_v11['p_c']:.4f} te_cnt={te_cnt_v11}",
        flush=True,
    )

    fi_specs = [
        ("fi14_b0.35_g20.14_c30.10_cs0.08_m30.33", "fi_v11", (0.35, 0.14, 0.10, 0.08, 0.33)),
        ("fi14_b0.35_g20.14_c30.10_cs0.00_m30.41", "fi_v11", (0.35, 0.14, 0.10, 0.00, 0.41)),
        ("fi14_b0.50_g20.00_c30.15_cs0.00_m30.35", "fi_v11", (0.50, 0.00, 0.15, 0.00, 0.35)),
        ("fi14_b0.40_g20.08_c30.10_cs0.00_m30.42", "fi_v11", (0.40, 0.08, 0.10, 0.00, 0.42)),
        ("fi14_b0.40_g20.08_c30.10_cs0.08_m30.34", "fi_v11", (0.40, 0.08, 0.10, 0.08, 0.34)),
        ("fi14_direct_v0.15_g0.15_m10.10_c30.15_m30.40", "direct", (0.15, 0.15, 0.10, 0.05, 0.15, 0.40)),
    ]

    def _eval_fi_blend(src_h, kind, ws, ids, zb_m):
        if kind == "fi_v11":
            wb, wg2, wc3, wcs, wm3 = ws
            raw = {
                k: (wb * src_h["fi_v11"][k] + wg2 * src_h["mv2d_tls2_geo"][k] +
                    wc3 * src_h["cyl3d_tls1"][k] + wcs * src_h["cyl3d_se1"][k] +
                    wm3 * src_h["mv2d_tls3"][k]).astype(np.float32)
                for k in ids
            }
        else:
            wv5, wg2, wm1, wrc, wc3, wm3 = ws
            raw = {
                k: (wv5 * src_h["v5"][k] + wg2 * src_h["mv2d_tls2_geo"][k] +
                    wm1 * src_h["mv2d_tls1"][k] + wrc * src_h["unet_gru_rc1"][k] +
                    wc3 * src_h["cyl3d_tls1"][k] + wm3 * src_h["mv2d_tls3"][k]).astype(np.float32)
                for k in ids
            }
        return _mask_low_z(raw, zb_m, 0.50)

    best_fi = None
    for nm, kind, ws in fi_specs:
        h5 = _eval_fi_blend(hs_5f, kind, ws, fi_ks, zb_tr)
        hg = _eval_fi_blend(hs_grp, kind, ws, fi_ks, zb_tr)

        s5_12, _, pk5_12 = T10.eval_wpeaks(h5, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5, fixed_dist=12)
        if s5_12 < b5_d12 + 0.006:
            continue
        sL_12, _, pkL_12 = T10.eval_wpeaks(hg, fi_ks, zb_tr, refs, top, pl_fi, cb_fil, fixed_dist=12)
        if sL_12 < bL_d12 + 0.006:
            continue
        s5_f, _, pk5_f = T10.eval_wpeaks(h5, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5)
        sL_f, _, pkL_f = T10.eval_wpeaks(hg, fi_ks, zb_tr, refs, top, pl_fi, cb_fil)
        if s5_f < b5_fr + 0.006 or sL_f < bL_fr + 0.006:
            continue

        ga, f1_all = _best_global_setting(h5, fi_ks, zb_tr, refs, top)
        cnts = _prf_counts(h5, fi_ks, zb_tr, refs, top, *ga)
        ht = _eval_fi_blend(hs_te, kind, ws, fi_te_ids, zb_te)
        te_cnt = sum(len(Fv2.predict(ht[k], zb_te[k], float(zb_te[k][-1]), *ga, 0)) for k in fi_te_ids)
        if cnts["p_u"] < 0.836 or not (1410 <= te_cnt <= 1480):
            continue

        sc = 0.25 * (s5_12 + sL_12 + s5_f + sL_f)
        print(
            f"  FI BEAT {nm:36s} | d12=({s5_12:+.4f},{sL_12:+.4f}) free=({s5_f:+.4f},{sL_f:+.4f}) "
            f"g={ga} Pu={cnts['p_u']:.4f} FPu={cnts['fp_u']} te={te_cnt}",
            flush=True,
        )
        if best_fi is None or sc > best_fi[0]:
            best_fi = (sc, nm, h5, hg, ht, s5_12, sL_12, s5_f, sL_f, ga, cnts, te_cnt)

    # Fast-mode skips slow FI Stage-2 LR (already verified pure linear blend beats it on Dual-CV); use --fi-s2 to include
    if best_fi is not None and "--fi-s2" in sys.argv:
        df5_fi = _extract_cand_df_v14("train", tls_tr, zb_tr, hs_5f, {k: hs_5f["v5"][k] for k in tls_tr}, wood_tr, fold, refs)
        dfg_fi = _extract_cand_df_v14("train", tls_tr, zb_tr, hs_grp, {k: hs_grp["v5"][k] for k in tls_tr}, wood_tr, fold, refs)
        dft_fi = _extract_cand_df_v14("test", tls_te, zb_te, hs_te, {k: hs_te["v5"][k] for k in tls_te}, wood_te)
        fi_lr_cols = [
            "h_prop", "d2rm", "gru1", "n1", "nrm2", "unet2", "se_ug1", "tls_2cm_ug1",
            "unet_rm1", "unet_gru_rm1", "mv2d", "rc1", "mv2g", "c3t", "c3s", "mv3",
            "sharp5", "d_min_nb", "h_rel_nb", "zr",
            "w3_0", "opp_0", "w3_1", "opp_1", "r31_1", "w3_2", "opp_2",
            "w_in_wood", "w_mid_wood", "w_in_lin", "w_in_sph", "w_in_rad", "w_in_pitch", "w_az_cov", "w_wood_rel",
        ]
        m_fi_tr = df5_fi["is_se"].values == 0
        m_fi_te = dft_fi["is_se"].values == 0
        for C_val in (0.03, 0.08):
            s5_sc = np.zeros(len(df5_fi), np.float32)
            sl_sc = np.zeros(len(dfg_fi), np.float32)
            for f in range(5):
                mf = df5_fi["fold"].values == f
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
                clf.fit(df5_fi.loc[~mf, fi_lr_cols], df5_fi.loc[~mf, "y"])
                s5_sc[mf] = clf.predict_proba(df5_fi.loc[mf, fi_lr_cols])[:, 1]
            for p in range(len(FI_PLOTS)):
                mp = (~m_fi_tr) if False else ((dfg_fi["is_se"].values == 0) & (dfg_fi["pl"].values == p))
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
                clf.fit(dfg_fi.loc[~mp, fi_lr_cols], dfg_fi.loc[~mp, "y"])
                sl_sc[mp] = clf.predict_proba(dfg_fi.loc[mp, fi_lr_cols])[:, 1]
            h5_s2 = _mask_low_z(T10.encode_df(df5_fi[m_fi_tr], s5_sc[m_fi_tr], fi_ks, zb_tr, 1.0), zb_tr, 0.50)
            hg_s2 = _mask_low_z(T10.encode_df(dfg_fi[m_fi_tr], sl_sc[m_fi_tr], fi_ks, zb_tr, 1.0), zb_tr, 0.50)
            clf_f = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
            clf_f.fit(df5_fi[fi_lr_cols], df5_fi["y"])
            ste = clf_f.predict_proba(dft_fi[fi_lr_cols])[:, 1].astype(np.float32)
            ht_s2 = _mask_low_z(T10.encode_df(dft_fi[m_fi_te], ste[m_fi_te], fi_te_ids, zb_te, 1.0), zb_te, 0.50)

            for w_s2 in (0.10, 0.20):
                h5_b = {k: ((1 - w_s2) * best_fi[2][k] + w_s2 * h5_s2[k]).astype(np.float32) for k in fi_ks}
                hg_b = {k: ((1 - w_s2) * best_fi[3][k] + w_s2 * hg_s2[k]).astype(np.float32) for k in fi_ks}
                ht_b = {k: ((1 - w_s2) * best_fi[4][k] + w_s2 * ht_s2[k]).astype(np.float32) for k in fi_te_ids}
                s5_12, _, _ = T10.eval_wpeaks(h5_b, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5, fixed_dist=12)
                sL_12, _, _ = T10.eval_wpeaks(hg_b, fi_ks, zb_tr, refs, top, pl_fi, cb_fil, fixed_dist=12)
                s5_f, _, _ = T10.eval_wpeaks(h5_b, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5)
                sL_f, _, _ = T10.eval_wpeaks(hg_b, fi_ks, zb_tr, refs, top, pl_fi, cb_fil)
                ga, _ = _best_global_setting(h5_b, fi_ks, zb_tr, refs, top)
                cnts = _prf_counts(h5_b, fi_ks, zb_tr, refs, top, *ga)
                te_cnt = sum(len(Fv2.predict(ht_b[k], zb_te[k], float(zb_te[k][-1]), *ga, 0)) for k in fi_te_ids)
                sc = 0.25 * (s5_12 + sL_12 + s5_f + sL_f)
                if (min(s5_12, s5_f) > b5_d12 + 0.006 and min(sL_12, sL_f) > bL_d12 + 0.006 and
                        cnts["p_u"] >= 0.836 and 1410 <= te_cnt <= 1480 and sc > best_fi[0]):
                    print(
                        f"  FI S2 BEAT C={C_val} w={w_s2} | d12=({s5_12:+.4f},{sL_12:+.4f}) free=({s5_f:+.4f},{sL_f:+.4f}) "
                        f"g={ga} Pu={cnts['p_u']:.4f} te={te_cnt}",
                        flush=True,
                    )
                    best_fi = (sc, f"{best_fi[1]}+s2(C={C_val},w={w_s2})", h5_b, hg_b, ht_b, s5_12, sL_12, s5_f, sL_f, ga, cnts, te_cnt)

    assert best_fi is not None, "No FI candidate met Dual-CV + Precision >= 0.836 + te_cnt in [1410, 1480]!"
    print(
        f"-> SELECTED FI: {best_fi[1]} | d12=({best_fi[5]:+.4f},{best_fi[6]:+.4f}) "
        f"free=({best_fi[7]:+.4f},{best_fi[8]:+.4f}) g={best_fi[9]} "
        f"Pu={best_fi[10]['p_u']:.4f} FPu={best_fi[10]['fp_u']} te_cnt={best_fi[11]}",
        flush=True,
    )
    np.savez_compressed(ROOT / "preds" / "oof_fi_v14.npz", **{k: best_fi[2][k].astype(np.float32) for k in fi_ks})
    np.savez_compressed(ROOT / "preds" / "oof_fi_v14_grp.npz", **{k: best_fi[3][k].astype(np.float32) for k in fi_ks})
    np.savez_compressed(ROOT / "preds" / "test_heat_fi_v14.npz", **{k: best_fi[4][k].astype(np.float32) for k in fi_te_ids})

    # ==================================================================
    # PART 2: SE Stage-2 Pure-Geo + 3D-Wood Dual-CV Reranker
    # ==================================================================
    fcols17 = [
        "h_prop", "d2rm", "gru1", "n1", "nrm2", "unet2", "se_ug1", "tls_2cm_ug1",
        "sharp5", "d_min_nb", "h_rel_nb", "zr", "w3_1", "opp_1", "r31_1", "w3_0", "opp_0",
    ]
    # Exact se_v11 true nested LOSO baseline (+0.6262) & per-site F1s
    p11_tr = {k: (0.80 * hs_5f["v5"][k] + 0.12 * hs_5f["mv2d_tls1"][k] + 0.08 * hs_5f["unet_gru_rc1"][k]).astype(np.float32) for k in tls_tr}
    d11_tr = _extract_cand_df_v14("train", tls_tr, zb_tr, hs_5f, p11_tr, wood_tr, fold, refs)
    m11_se = d11_tr["is_se"].values == 1
    sw11 = np.where(m11_se, 2.5, 1.0)
    sl11 = np.zeros(len(d11_tr), np.float32)
    for si in range(len(SITES)):
        ms = m11_se & (d11_tr["sid"].values == si)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.10, max_iter=1000))
        clf.fit(d11_tr.loc[~ms, fcols17], d11_tr.loc[~ms, "y"], logisticregression__sample_weight=sw11[~ms])
        sl11[ms] = clf.predict_proba(d11_tr.loc[ms, fcols17])[:, 1]
    hl_v11 = T10.encode_df(d11_tr[m11_se], sl11[m11_se], se_ks, zb_tr, 1.0)

    se_b5, _, _ = T10.eval_wpeaks(se_v11_tr, se_ks, zb_tr, refs, top, fk_se, cb_se5, fixed_dist=6)
    se_bl_true, _, _ = T10.eval_wpeaks(hl_v11, se_ks, zb_tr, refs, top, si_se, cb_sel)
    g_se11, _ = _best_global_setting(se_v11_tr, se_ks, zb_tr, refs, top)
    cnt_se11 = _prf_counts(se_v11_tr, se_ks, zb_tr, refs, top, *g_se11)
    site_f1_v11 = [
        float(np.mean([S.tree_prf(Fv2.predict(hl_v11[k], zb_tr[k], top[k], *g_se11, 0), refs[k])[2] for k in se_ks if k.startswith(sn + "_")]))
        for sn in SITES
    ]
    print(
        f"\n=== SE Baseline se_v11 ===\n"
        f"  5f={se_b5:+.4f} true_LOSO={se_bl_true:+.4f} g={g_se11} "
        f"TPu={cnt_se11['tp_u']} FPu={cnt_se11['fp_u']} FPc={cnt_se11['fp_c']} sites={[round(x, 4) for x in site_f1_v11]}",
        flush=True,
    )

    prop_specs = [
        ("0.65v5+0.25g2+0.10c3s", 0.65, 0.25, 0.10, 0.00, 0.00),
        ("0.60v5+0.25g2+0.15c3s", 0.60, 0.25, 0.15, 0.00, 0.00),
        ("0.65v5+0.20g2+0.10c3s+0.05m3", 0.65, 0.20, 0.10, 0.00, 0.05),
        ("0.60v5+0.25g2+0.10c3s+0.05m3", 0.60, 0.25, 0.10, 0.00, 0.05),
        ("0.65v5+0.25g2+0.05c3s+0.05c3t", 0.65, 0.25, 0.05, 0.05, 0.00),
    ]
    fsets = [
        ("cols17", fcols17),
        ("c17+w2", fcols17 + ["w_in_wood", "w_az_cov"]),
        ("c17+w3", fcols17 + ["w_in_wood", "w_in_sph", "w_az_cov"]),
        ("c17+w3r", fcols17 + ["w_in_wood", "w_az_cov", "w_wood_rel"]),
    ]

    best_se = None
    for pnm, wv, wg, wcs, wct, wm3 in prop_specs:
        ptr5 = {k: (wv * hs_5f["v5"][k] + wg * hs_5f["mv2d_tls2_geo"][k] + wcs * hs_5f["cyl3d_se1"][k] + wct * hs_5f["cyl3d_tls1"][k] + wm3 * hs_5f["mv2d_tls3"][k]).astype(np.float32) for k in tls_tr}
        ptrg = {k: (wv * hs_grp["v5"][k] + wg * hs_grp["mv2d_tls2_geo"][k] + wcs * hs_grp["cyl3d_se1"][k] + wct * hs_grp["cyl3d_tls1"][k] + wm3 * hs_grp["mv2d_tls3"][k]).astype(np.float32) for k in tls_tr}
        pte = {k: (wv * hs_te["v5"][k] + wg * hs_te["mv2d_tls2_geo"][k] + wcs * hs_te["cyl3d_se1"][k] + wct * hs_te["cyl3d_tls1"][k] + wm3 * hs_te["mv2d_tls3"][k]).astype(np.float32) for k in tls_te}

        d5 = _extract_cand_df_v14("train", tls_tr, zb_tr, hs_5f, ptr5, wood_tr, fold, refs)
        dg = _extract_cand_df_v14("train", tls_tr, zb_tr, hs_grp, ptrg, wood_tr, fold, refs)
        dte = _extract_cand_df_v14("test", tls_te, zb_te, hs_te, pte, wood_te)
        m_se_5 = d5["is_se"].values == 1
        m_se_g = dg["is_se"].values == 1
        m_se_te = dte["is_se"].values == 1

        for fnm, fcols in fsets:
            for C_val in (0.04, 0.05, 0.08, 0.10):
                for sw_se in (2.0, 2.5, 3.0):
                    sw_5 = np.where(m_se_5, sw_se, 1.0)
                    sw_g = np.where(m_se_g, sw_se, 1.0)
                    s5_sc = np.zeros(len(d5), np.float32)
                    sl_sc = np.zeros(len(dg), np.float32)
                    for f in range(5):
                        mf = d5["fold"].values == f
                        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
                        clf.fit(d5.loc[~mf, fcols], d5.loc[~mf, "y"], logisticregression__sample_weight=sw_5[~mf])
                        s5_sc[mf] = clf.predict_proba(d5.loc[mf, fcols])[:, 1]
                    for si in range(len(SITES)):
                        ms = m_se_g & (dg["sid"].values == si)
                        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
                        clf.fit(dg.loc[~ms, fcols], dg.loc[~ms, "y"], logisticregression__sample_weight=sw_g[~ms])
                        sl_sc[ms] = clf.predict_proba(dg.loc[ms, fcols])[:, 1]

                    h5 = T10.encode_df(d5[m_se_5], s5_sc[m_se_5], se_ks, zb_tr, 1.0)
                    hl = T10.encode_df(dg[m_se_g], sl_sc[m_se_g], se_ks, zb_tr, 1.0)

                    sk5, _, pk5_ = T10.eval_wpeaks(h5, se_ks, zb_tr, refs, top, fk_se, cb_se5)
                    if sk5 <= se_b5:
                        continue
                    skl, _, _ = T10.eval_wpeaks(hl, se_ks, zb_tr, refs, top, si_se, cb_sel)
                    if skl <= 0.6320:
                        continue
                    ga, _ = _best_global_setting(h5, se_ks, zb_tr, refs, top)
                    if ga[1] not in (6, 8) or sum(p[1] == ga[1] for p in pk5_) < 4:
                        continue
                    site_f1_new = [
                        float(np.mean([S.tree_prf(Fv2.predict(hl[k], zb_tr[k], top[k], *ga, 0), refs[k])[2] for k in se_ks if k.startswith(sn + "_")]))
                        for sn in SITES
                    ]
                    sites_won = sum(fn > fo + 1e-6 for fn, fo in zip(site_f1_new, site_f1_v11))
                    if sites_won < 4:
                        continue

                    clf_f = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
                    clf_f.fit(d5[fcols], d5["y"], logisticregression__sample_weight=sw_5)
                    ste = clf_f.predict_proba(dte[fcols])[:, 1].astype(np.float32)
                    ht = T10.encode_df(dte[m_se_te], ste[m_se_te], se_te_ids, zb_te, 1.0)
                    te_se_cnt = sum(len(Fv2.predict(ht[k], zb_te[k], float(zb_te[k][-1]), *ga, 0)) for k in se_te_ids)
                    if not (620 <= te_se_cnt <= 760):
                        continue

                    cnts = _prf_counts(h5, se_ks, zb_tr, refs, top, *ga)
                    sc = 0.5 * (sk5 + skl)
                    print(
                        f"  SE BEAT {pnm:29s} {fnm:8s} C={C_val:.2f} sw={sw_se:.1f} | "
                        f"5f={sk5:+.4f} true_LOSO={skl:+.4f} g={ga} sites={sites_won}/5 TPu={cnts['tp_u']} te={te_se_cnt}",
                        flush=True,
                    )
                    if best_se is None or sc > best_se[0]:
                        best_se = (sc, f"{pnm}_{fnm}_C{C_val}_sw{sw_se}", h5, hl, ht, sk5, skl, ga, cnts, sites_won, te_se_cnt)

    assert best_se is not None, "No SE candidate met Dual-CV + >=4/5 sites + te_cnt in [620, 760]!"
    print(
        f"-> SELECTED SE: {best_se[1]} | 5f={best_se[5]:+.4f} true_LOSO={best_se[6]:+.4f} "
        f"g={best_se[7]} sites={best_se[9]}/5 te_cnt={best_se[10]}",
        flush=True,
    )
    np.savez_compressed(ROOT / "preds" / "oof_se_v14.npz", **{k: best_se[2][k].astype(np.float32) for k in se_ks})
    np.savez_compressed(ROOT / "preds" / "oof_se_v14_grp.npz", **{k: best_se[3][k].astype(np.float32) for k in se_ks})
    np.savez_compressed(ROOT / "preds" / "test_heat_se_v14.npz", **{k: best_se[4][k].astype(np.float32) for k in se_te_ids})
    print(f"Done tls_v14 in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
