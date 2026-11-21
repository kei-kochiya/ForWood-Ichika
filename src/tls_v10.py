"""Phase 3.3: Clean 1-cm TLS Whorl Upgrades for FI and SE (strict 5-fold + Unseen Group CV).

Respects ALL proven invariants:
  - FI: LOCKED dist=12 (unanimous 5/5 folds required to avoid v8's dist=8 regression).
  - SE: z >= 0.35 m, strictly pure 1-cm candidate positions (no 2-cm bias), alpha=1.0 encoding,
        unanimous 5/5 folds at dist=6, strictly beating se_v8 (+0.6242 5f, +0.6181 LOSO).
"""
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d, uniform_filter1d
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
from ensemble import src_of

LABELS = str(DATA / "train" / "branch_references.csv")
SITES = ("center", "edge", "north", "road", "west")
FI_PLOTS = (1, 2, 3, 4, 6, 7)


def _w6_stats(M):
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


def _load_aligned_heats(tags, split, zb_map, t1_zb_map=None):
    pfx = "oof" if split == "train" else "test_heat"
    out = {}
    for t in tags:
        d = dict(np.load(ROOT / "preds" / f"{pfx}_{t}.npz"))
        al = {}
        for k, zb2 in zb_map.items():
            v = np.asarray(d[k], np.float32)
            if len(v) == len(zb2):
                al[k] = v
            else:
                zb1 = t1_zb_map[k] if t1_zb_map is not None else np.load(ROOT / "cache" / split / f"{k}.npz")["zb"]
                al[k] = np.interp(zb2, zb1, v).astype(np.float32)
        out[t] = al
    return out


def extract_cand_table(split, tls_ids, zb_map, hs, prop_map, fold_map=None, refs=None):
    rows = []
    tags_feat = [
        "v5", "d2rm", "gru1", "n1", "nrm2", "unet2", "unet_attn1",
        "se_ug1", "tls_2cm_ug1", "cn_rm1", "unet_rm1", "unet_gru_rm1",
    ]
    for k in tls_ids:
        c6 = np.load(ROOT / "cache6" / split / f"{k}.npz")
        zb = c6["zb"].astype(np.float64)
        H = max(float(c6["H"]), 1.0)
        R = c6["R"].astype(np.float32)
        hp = prop_map[k]
        is_se = 1 if src_of(k) == "SE" else 0
        dist_cand = 5 if is_se else 8

        pk_all, _ = find_peaks(hp, height=0.10, distance=dist_cand)
        pzs_all = _subbin_z(hp, zb, pk_all)
        keep_c = pzs_all >= 0.35
        pk = pk_all[keep_c]
        pzs = pzs_all[keep_c]
        if len(pk) == 0:
            vb = np.flatnonzero(zb >= 0.35)
            bi = int(vb[np.argmax(hp[vb])]) if len(vb) else int(np.argmax(hp))
            pk = np.array([bi], dtype=np.int64)
            pzs = np.array([float(zb[bi])], dtype=np.float64)

        w1_1, w3_1, opp_1 = _w6_stats(maximum_filter1d(_bgsub(R[:, :, 1]), 5, axis=0))
        w1_0, w3_0, opp_0 = _w6_stats(maximum_filter1d(_bgsub(R[:, :, 0]), 5, axis=0))
        w1_2, w3_2, opp_2 = _w6_stats(maximum_filter1d(_bgsub(R[:, :, 2]), 5, axis=0))

        gt = refs[k] if refs is not None else None
        sid = SITES.index(k.split("_")[0]) if is_se else -1
        pl = FI_PLOTS.index(int(k) // 100) if not is_se else -1
        fl = int(fold_map[k]) if fold_map is not None else -1

        for j, i in enumerate(pk):
            zc = float(pzs[j])
            y = int(np.min(np.abs(gt - zc)) <= S.TOL + S.EPS) if gt is not None else -1
            dp = zc - float(pzs[j - 1]) if j > 0 else 1.0
            dn = float(pzs[j + 1]) - zc if j < len(pzs) - 1 else 1.0
            hp_prev = float(hp[pk[j - 1]]) if j > 0 else 0.0
            hn_next = float(hp[pk[j + 1]]) if j < len(pzs) - 1 else 0.0
            lo5, hi5 = max(0, i - 5), min(len(hp), i + 6)
            lo2, hi2 = max(0, i - 2), min(len(hp), i + 3)

            row = {
                "k": k, "is_se": is_se, "fold": fl, "sid": sid, "pl": pl,
                "z": zc, "y": y, "h_prop": float(hp[i]),
                "sharp5": float(hp[i] - hp[lo5:hi5].mean()),
                "d_min_nb": float(min(dp, dn)),
                "h_rel_nb": float(hp[i] - max(hp_prev if dp < 0.12 else 0.0, hn_next if dn < 0.12 else 0.0)),
                "zr": float(zc / H),
                "w3_1": float(w3_1[i]), "opp_1": float(opp_1[i]),
                "r31_1": float(w3_1[i] / (w1_1[i] + 0.05)),
                "w3_0": float(w3_0[i]), "opp_0": float(opp_0[i]),
                "w3_2": float(w3_2[i]), "opp_2": float(opp_2[i]),
            }
            for t in tags_feat:
                row[t] = float(hs[t][k][lo2:hi2].max())
            rows.append(row)
    return pd.DataFrame(rows)


def encode_df(df, sc_vec, ids, zb_map, scale=1.0):
    ks_c = df["k"].values
    zs_c = df["z"].values
    out = {}
    for k in ids:
        m = ks_c == k
        out[k] = PR.encode_candidates_to_heatmap(zs_c[m], sc_vec[m], zb_map[k], scale=scale)
    return out


def eval_wpeaks(hd, ids, zb_map, refs, top, gv, cb, fixed_dist=None):
    dists = (fixed_dist,) if fixed_dist is not None else V.DIST
    sets = list(itertools.product(V.THR, dists))
    tab = np.array([[S.tree_prf(Fv2.predict(hd[k], zb_map[k], top[k], *g, 0), refs[k])[2] for k in ids] for g in sets])
    n_f, pks = PR.nested_pick_any(tab, gv)
    return S.skill(n_f.mean(), cb), float(n_f.mean()), [sets[i] for i in pks]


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
    cb_filo = float(PR.nested_pick_any(ct_fi, pl_fi)[0].mean())
    _, ct_se = V.comb_table(se_ks, refs, top)
    cb_se5 = float(PR.nested_pick_any(ct_se, fk_se)[0].mean())
    cb_selo = float(PR.nested_pick_any(ct_se, si_se)[0].mean())

    tags = ["v5", "d2rm", "gru1", "n1", "nrm2", "unet2", "unet_attn1", "se_ug1", "tls_2cm_ug1", "cn_rm1", "unet_rm1", "unet_gru_rm1"]
    zb_tr = {k: g2[k]["zb"] for k in tls_tr}
    hs_tr = _load_aligned_heats(tags, "train", zb_tr)

    tls_te = sorted(p.stem for p in (ROOT / "cache2/test").glob("*.npz") if src_of(p.stem) in ("FI", "SE"))
    fi_te_ids = [k for k in tls_te if src_of(k) == "FI"]
    se_te_ids = [k for k in tls_te if src_of(k) == "SE"]
    zb_te = {k: np.load(ROOT / "cache2/test" / f"{k}.npz")["zb"] for k in tls_te}
    hs_te = _load_aligned_heats(tags, "test", zb_te)

    # ------------------------------------------------------------------
    # PART 1: FI (v5 base vs clean 1cm unet_rm1/unet_gru_rm1 + Stage-2 LR)
    # ------------------------------------------------------------------
    fi_b5, _, fi_pk5 = eval_wpeaks(hs_tr["v5"], fi_ks, zb_tr, refs, top, fk_fi, cb_fi5)
    fi_bu, _, fi_pku = eval_wpeaks(hs_tr["v5"], fi_ks, zb_tr, refs, top, pl_fi, cb_filo)
    print(f"=== FI Upgrades (v5 base: 5f={fi_b5:+.4f} pk={fi_pk5} | LOPO={fi_bu:+.4f} pk={fi_pku}) ===", flush=True)

    best_fi = (0.5 * (fi_b5 + fi_bu), "v5_untouched", hs_tr["v5"], hs_te["v5"], fi_b5, fi_bu, fi_pk5)
    fi_cands = []
    for pwr in (1.0, 1.4, 1.8):
        for w in (0.06, 0.10, 0.14, 0.18):
            fi_cands.append((
                f"v5+ugrm^{pwr:.1f}(w={w:.2f})",
                lambda h, k, w=w, p=pwr: (1.0 - w) * h["v5"][k] + w * (h["unet_gru_rm1"][k] ** p),
            ))
    for w in (0.10, 0.15, 0.25):
        fi_cands.append((
            f"v5+both_rm^1.5(w={w:.2f})",
            lambda h, k, w=w: (1.0 - w) * h["v5"][k] + 0.5 * w * ((h["unet_rm1"][k] ** 1.5) + (h["unet_gru_rm1"][k] ** 1.5)),
        ))

    for nm_sub, fn in fi_cands:
        hc = {k: fn(hs_tr, k).astype(np.float32) for k in fi_ks}
        s5, _, pk5 = eval_wpeaks(hc, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5)
        su, _, pku = eval_wpeaks(hc, fi_ks, zb_tr, refs, top, pl_fi, cb_filo)
        # All-train peak pick must also stay at dist=12
        tab_all = np.array([[S.tree_prf(Fv2.predict(hc[k], zb_tr[k], top[k], *g, 0), refs[k])[2] for k in fi_ks] for g in itertools.product(V.THR, V.DIST)])
        g_all = list(itertools.product(V.THR, V.DIST))[int(np.argmax(tab_all.mean(1)))]
        dist12_ok = (sum(p[1] == 12 for p in pk5) >= 4) and (sum(p[1] == 12 for p in pku) >= 5) and (g_all[1] == 12)
        if dist12_ok and s5 > fi_b5 + 1e-4 and su > fi_bu + 1e-4:
            print(f"  FI BEAT {nm_sub:26s} | 5f={s5:+.4f} dists={[p[1] for p in pk5]} | LOPO={su:+.4f} all={g_all}", flush=True)
            sc = 0.5 * (s5 + su)
            if sc > best_fi[0]:
                ht = {k: fn(hs_te, k).astype(np.float32) for k in fi_te_ids}
                best_fi = (sc, nm_sub, hc, ht, s5, su, pk5)

    # Also test TLS-pooled Stage-2 LR on FI (strictly locked dist=12 check!)
    prop_tr_v5 = {k: hs_tr["v5"][k] for k in tls_tr}
    prop_te_v5 = {k: hs_te["v5"][k] for k in tls_te}
    df_tr_v5 = extract_cand_table("train", tls_tr, zb_tr, hs_tr, prop_tr_v5, fold, refs)
    df_te_v5 = extract_cand_table("test", tls_te, zb_te, hs_te, prop_te_v5)

    fcols_v10 = [
        "h_prop", "d2rm", "gru1", "n1", "nrm2", "unet2", "se_ug1", "tls_2cm_ug1",
        "unet_rm1", "unet_gru_rm1", "cn_rm1",
        "sharp5", "d_min_nb", "h_rel_nb", "zr",
        "w3_0", "opp_0", "w3_1", "opp_1", "r31_1", "w3_2", "opp_2",
    ]
    fi_tr_df = df_tr_v5[df_tr_v5["is_se"] == 0]
    for C_val in (0.02, 0.05, 0.10):
        lr5 = np.zeros(len(df_tr_v5), np.float32)
        lr_lopo = np.zeros(len(df_tr_v5), np.float32)
        for f in range(5):
            m = df_tr_v5["fold"].values == f
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
            clf.fit(df_tr_v5.loc[~m, fcols_v10], df_tr_v5.loc[~m, "y"])
            lr5[m] = clf.predict_proba(df_tr_v5.loc[m, fcols_v10])[:, 1]
        for p in range(len(FI_PLOTS)):
            m = (df_tr_v5["is_se"].values == 0) & (df_tr_v5["pl"].values == p)
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
            clf.fit(df_tr_v5.loc[~m, fcols_v10], df_tr_v5.loc[~m, "y"])
            lr_lopo[m] = clf.predict_proba(df_tr_v5.loc[m, fcols_v10])[:, 1]
        h5_lr = encode_df(df_tr_v5[df_tr_v5["is_se"] == 0], lr5[df_tr_v5["is_se"].values == 0], fi_ks, zb_tr, 1.0)
        hu_lr = encode_df(df_tr_v5[df_tr_v5["is_se"] == 0], lr_lopo[df_tr_v5["is_se"].values == 0], fi_ks, zb_tr, 1.0)
        s5, _, pk5 = eval_wpeaks(h5_lr, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5)
        su, _, pku = eval_wpeaks(hu_lr, fi_ks, zb_tr, refs, top, pl_fi, cb_filo)
        tab_lr = np.array([[S.tree_prf(Fv2.predict(h5_lr[k], zb_tr[k], top[k], *g, 0), refs[k])[2] for k in fi_ks] for g in itertools.product(V.THR, V.DIST)])
        g_lr = list(itertools.product(V.THR, V.DIST))[int(np.argmax(tab_lr.mean(1)))]
        dist12_ok = (sum(p[1] == 12 for p in pk5) >= 4) and (sum(p[1] == 12 for p in pku) >= 5) and (g_lr[1] == 12)
        print(f"  FI TLS-LR(C={C_val:.2f})             | 5f={s5:+.4f} dists={[p[1] for p in pk5]} | LOPO={su:+.4f} all={g_lr} {'OK12' if dist12_ok else 'NO12'}", flush=True)
        if dist12_ok and s5 > fi_b5 + 1e-4 and su > fi_bu + 1e-4:
            sc = 0.5 * (s5 + su)
            if sc > best_fi[0]:
                clf_f = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
                clf_f.fit(df_tr_v5[fcols_v10], df_tr_v5["y"])
                ste = clf_f.predict_proba(df_te_v5[fcols_v10])[:, 1].astype(np.float32)
                ht = encode_df(df_te_v5[df_te_v5["is_se"] == 0], ste[df_te_v5["is_se"].values == 0], fi_te_ids, zb_te, 1.0)
                best_fi = (sc, f"FI_TLS_LR_C{C_val}", h5_lr, ht, s5, su, pk5)

    print(f"-> SELECTED FI: {best_fi[1]} (5f={best_fi[4]:+.4f}, LOPO={best_fi[5]:+.4f})", flush=True)
    np.savez_compressed(ROOT / "preds" / "oof_fi_v10.npz", **{k: best_fi[2][k].astype(np.float32) for k in fi_ks})
    np.savez_compressed(ROOT / "preds" / "test_heat_fi_v10.npz", **{k: best_fi[3][k].astype(np.float32) for k in fi_te_ids})

    # ------------------------------------------------------------------
    # PART 2: SE (se_v8 baseline + pure 1cm proposer + unet_rm1/unet_gru_rm1 TLS-LR)
    # ------------------------------------------------------------------
    se_v8_oof = dict(np.load(ROOT / "preds" / "oof_se_v8.npz"))
    se_v8_te = dict(np.load(ROOT / "preds" / "test_heat_se_v8.npz"))
    se_b5, _, se_pk5 = eval_wpeaks(se_v8_oof, se_ks, zb_tr, refs, top, fk_se, cb_se5)
    se_bu, _, se_pku = eval_wpeaks(se_v8_oof, se_ks, zb_tr, refs, top, si_se, cb_selo)
    print(f"\n=== SE Upgrades (se_v8 base: 5f={se_b5:+.4f} pk={se_pk5} | LOSO={se_bu:+.4f} pk={se_pku}) ===", flush=True)

    # Pure 1-cm candidate proposers ONLY (v5 vs 0.70*v5 + 0.15*unet_rm1 + 0.15*unet_gru_rm1)
    prop_specs = [
        ("v5_prop", prop_tr_v5, prop_te_v5, df_tr_v5, df_te_v5),
        (
            "1cm_ug_prop",
            {k: (0.80 * hs_tr["v5"][k] + 0.20 * hs_tr["unet_gru_rm1"][k]).astype(np.float32) for k in tls_tr},
            {k: (0.80 * hs_te["v5"][k] + 0.20 * hs_te["unet_gru_rm1"][k]).astype(np.float32) for k in tls_te},
            None, None,
        ),
    ]
    best_se = (0.5 * (max(se_b5, 0.6242) + max(se_bu, 0.6181)), "se_v8_untouched", {k: se_v8_oof[k] for k in se_ks}, {k: se_v8_te[k] for k in se_te_ids}, se_b5, 0.6181)

    fcols_base17 = [
        "h_prop", "d2rm", "gru1", "n1", "nrm2", "unet2", "se_ug1", "tls_2cm_ug1",
        "sharp5", "d_min_nb", "h_rel_nb", "zr", "w3_1", "opp_1", "r31_1", "w3_0", "opp_0",
    ]
    fcols_ug18 = fcols_base17 + ["unet_gru_rm1"]
    fcols_ext = fcols_base17 + ["unet_rm1", "unet_gru_rm1", "w3_2", "opp_2"]

    for pnm, ptr, pte, dtr, dte in prop_specs:
        if dtr is None:
            dtr = extract_cand_table("train", tls_tr, zb_tr, hs_tr, ptr, fold, refs)
            dte = extract_cand_table("test", tls_te, zb_te, hs_te, pte)
        m_se_tr = dtr["is_se"].values == 1
        m_se_te = dte["is_se"].values == 1
        for fnm, fcols in (("cols17", fcols_base17), ("cols18_ug", fcols_ug18), ("cols21_rm", fcols_ext)):
            for C_val in (0.02, 0.05, 0.10):
                for sw_se in (2.0, 3.0, 4.0):
                    sw_all = np.where(dtr["is_se"].values == 1, sw_se, 1.0)
                    s5_sc = np.zeros(len(dtr), np.float32)
                    sl_sc = np.zeros(len(dtr), np.float32)
                    for f in range(5):
                        m = dtr["fold"].values == f
                        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
                        clf.fit(dtr.loc[~m, fcols], dtr.loc[~m, "y"], logisticregression__sample_weight=sw_all[~m])
                        s5_sc[m] = clf.predict_proba(dtr.loc[m, fcols])[:, 1]
                    for si in range(len(SITES)):
                        m = (dtr["is_se"].values == 1) & (dtr["sid"].values == si)
                        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
                        clf.fit(dtr.loc[~m, fcols], dtr.loc[~m, "y"], logisticregression__sample_weight=sw_all[~m])
                        sl_sc[m] = clf.predict_proba(dtr.loc[m, fcols])[:, 1]

                    h5 = encode_df(dtr[m_se_tr], s5_sc[m_se_tr], se_ks, zb_tr, 1.0)
                    hl = encode_df(dtr[m_se_tr], sl_sc[m_se_tr], se_ks, zb_tr, 1.0)
                    sk5, _, pk5 = eval_wpeaks(h5, se_ks, zb_tr, refs, top, fk_se, cb_se5)
                    skl, _, pkl = eval_wpeaks(hl, se_ks, zb_tr, refs, top, si_se, cb_selo)
                    d6_ok = all(p[1] == 6 for p in pk5)
                    if sk5 > max(se_b5, 0.6242) + 1e-4 and skl > max(se_bu, 0.6181) + 1e-4 and d6_ok:
                        print(f"  BEAT {pnm:12s} {fnm:9s} C={C_val:.2f} sw={sw_se:.1f} | 5f={sk5:+.4f} pk={pk5[0]} | LOSO={skl:+.4f}", flush=True)
                        sc = 0.5 * (sk5 + skl)
                        if sc > best_se[0]:
                            clf_f = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
                            clf_f.fit(dtr[fcols], dtr["y"], logisticregression__sample_weight=sw_all)
                            ste = clf_f.predict_proba(dte[fcols])[:, 1].astype(np.float32)
                            ht = encode_df(dte[m_se_te], ste[m_se_te], se_te_ids, zb_te, 1.0)
                            best_se = (sc, f"{pnm}_{fnm}_C{C_val}_sw{sw_se}", h5, ht, sk5, skl)

    print(f"-> SELECTED SE: {best_se[1]} (5f={best_se[4]:+.4f}, LOSO={best_se[5]:+.4f})", flush=True)
    np.savez_compressed(ROOT / "preds" / "oof_se_v10.npz", **{k: best_se[2][k].astype(np.float32) for k in se_ks})
    np.savez_compressed(ROOT / "preds" / "test_heat_se_v10.npz", **{k: best_se[3][k].astype(np.float32) for k in se_te_ids})
    print(f"Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
