"""Phase 3 (NO): 100% Pure FOR-wood UAV Whorl Upgrade & Dual-CV Gate vs v10_pure:gauss4.

Tests strictly nested on BOTH 5-fold Tree-CV AND 16-plot LOPO CV:
1. Pure heatmap blends adding LOPO-clean `mv2d_no1`, `meta_LGB_v11`, and CPU-refitted `no_lgb5_v2`/`no_hgb5_v2`
   (NO pretrained/TabPFN weights, NO non-LOPO models in LOPO evaluation).
2. Low-DOF decoder upgrades over `fcomb`:
   - Finer comb spacing grid (0.09..0.16 m) & smoothing (`gauss3..gauss6`)
   - Peak-snapped `fcomb` (nudging kept teeth by +-snap_max toward local hm argmax within +-4 cm)
   - Height-adaptive threshold `tau(z/H) = clip(tau0 + slope_tau * (z/H - 0.5), 0.02, 0.90)`
   with strict Adoption Gate requiring >= +0.003 Skill gain on BOTH 5f & LOPO + positive bootstrap.

Usage:
  e:\\coda\\.venv\\Scripts\\python.exe src/no_v15.py
"""
import os

os.environ["PYTHONWARNINGS"] = "ignore"

import itertools
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
import build_no_v11 as BN11
import eval_no as N
import eval_v2 as V
import evalcv as E
import no_meta as NM
import no_tabular as NT
import no_v10 as N10
import score_v2 as S
from ensemble import src_of

LABELS = str(DATA / "train" / "branch_references.csv")
SMOOTHERS = {
    "gauss3": lambda x: gaussian_filter1d(x, 3.0),
    "gauss4": lambda x: gaussian_filter1d(x, 4.0),
    "gauss5": lambda x: gaussian_filter1d(x, 5.0),
    "gauss6": lambda x: gaussian_filter1d(x, 6.0),
}


def snap_adap_fcomb(hm_filt, hm_snap, zb, z0, s, top, tau0, slope_tau=0.0, snap_max=0.0):
    """Adaptive-threshold and optionally peak-snapped comb decoder."""
    t = S.comb(z0, s, top)
    if len(t) == 0:
        return t
    dz = float(zb[1] - zb[0])
    L = len(zb)
    H = max(float(top), 1.0)
    idx = np.clip(np.round((t - float(zb[0])) / dz).astype(int), 0, L - 1)
    if slope_tau != 0.0:
        tau_vec = np.clip(tau0 + slope_tau * (t / H - 0.5), 0.02, 0.90)
    else:
        tau_vec = tau0
    kept = t[hm_filt[idx] >= tau_vec]
    if snap_max <= 0.0 or len(kept) == 0:
        return kept

    half_bins = max(1, int(round(0.04 / dz)))
    out = np.empty_like(kept)
    for j, tz in enumerate(kept):
        ci = int(np.clip(round((tz - float(zb[0])) / dz), 0, L - 1))
        lo = max(0, ci - half_bins)
        hi = min(L, ci + half_bins + 1)
        bi = lo + int(np.argmax(hm_snap[lo:hi]))
        z_pk = float(zb[bi])
        out[j] = tz + float(np.clip(z_pk - tz, -snap_max, snap_max))
    return np.sort(out)


def _fit_v2_tab_split(split_map, no_tr, tr_f, refs, te_ids=None, te_f=None):
    """Exact leakage-free CPU fit for `no_lgb5_v2` + `no_hgb5_v2` across any CV map or full->test."""
    out_keys = te_ids if te_ids is not None else no_tr
    out = {k: np.zeros(len((te_f or tr_f)[k][0]), np.float32) for k in out_keys}
    if te_ids is not None:
        splits = [(no_tr, te_ids)]
        ev_d = te_f
    else:
        uniq = sorted(set(split_map.values()))
        splits = [([k for k in no_tr if split_map[k] != u], [k for k in no_tr if split_map[k] == u]) for u in uniq]
        ev_d = tr_f

    for tr_k, ev_k in splits:
        Xtr, ytr = [], []
        for k in tr_k:
            zb, X = tr_f[k]
            zr = refs[k]
            sl = slice(None, None, 2)
            zbs = zb[sl]
            dmin = np.min(np.abs(zbs[:, None] - zr[None, :]), axis=1)
            m = zbs <= (zr[-1] + 0.05)
            Xtr.append(X[sl][m])
            ytr.append((dmin[m] <= 0.05).astype(np.float32))
        Xtr = np.vstack(Xtr)
        ytr = np.concatenate(ytr)

        lgb_c = lgb.LGBMClassifier(
            n_estimators=260, learning_rate=0.025, num_leaves=15, min_child_samples=80,
            subsample=0.75, subsample_freq=1, colsample_bytree=0.30, reg_lambda=30.0, reg_alpha=2.0,
            random_state=101, n_jobs=6, verbose=-1,
        ).fit(Xtr, ytr)
        hgb_c = HistGradientBoostingClassifier(
            max_iter=220, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=80,
            l2_regularization=25.0, random_state=201,
        ).fit(Xtr, ytr)
        for k in ev_k:
            zb, Xk = ev_d[k]
            pr = 0.55 * lgb_c.predict_proba(Xk)[:, 1] + 0.45 * hgb_c.predict_proba(Xk)[:, 1]
            out[k] = np.where(zb < 0.70, 0.0, pr).astype(np.float32)
    return out


def _eval_decoder(hd5, hdl, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, filt_nm,
                  z0s, ss, taus, slopes=(0.0,), snaps=(0.0,)):
    sfn = SMOOTHERS[filt_nm]
    hf5 = {k: sfn(hd5[k]) for k in no_tr}
    hfl = {k: sfn(hdl[k]) for k in no_tr}
    combos = list(itertools.product(z0s, ss, taus, slopes, snaps))

    def _run_table(hm_d):
        tab = np.empty((len(combos), len(no_tr)), dtype=np.float64)
        for ci, (z0, s, tau0, sl, sn) in enumerate(combos):
            for ki, k in enumerate(no_tr):
                pr = snap_adap_fcomb(hm_d[k], hm_d[k], g2[k]["zb"], z0, s, top[k], tau0, slope_tau=sl, snap_max=sn)
                tab[ci, ki] = S.tree_prf(pr, refs[k])[2]
        return tab

    tab5 = _run_table(hf5)
    tabl = tab5 if (hdl is hd5) else _run_table(hfl)

    # Nested 5-fold
    n5 = np.zeros(len(no_tr), dtype=np.float64)
    p5_idx = []
    for f in range(5):
        tr, te = (fk != f), (fk == f)
        bi = int(np.argmax(tab5[:, tr].mean(axis=1)))
        n5[te] = tab5[bi, te]
        p5_idx.append(bi)

    # Nested 16-plot LOPO
    nl = np.zeros(len(no_tr), dtype=np.float64)
    pl_idx = []
    for p in range(n_plots):
        tr, te = (pid != p), (pid == p)
        bi = int(np.argmax(tabl[:, tr].mean(axis=1)))
        nl[te] = tabl[bi, te]
        pl_idx.append(bi)

    sk5 = S.skill(float(n5.mean()), cb5_mean)
    skl = S.skill(float(nl.mean()), cbl_mean)
    best_all = combos[int(np.argmax(tab5.mean(axis=1)))]
    return sk5, skl, n5, nl, best_all, [combos[i] for i in p5_idx], [combos[i] for i in pl_idx]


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

    # Comb baselines (exact inclusive 5 cm rule)
    cset0 = list(itertools.product(N.Z0S, N.SS))
    ct0 = np.array([[S.tree_prf(S.comb(z0, s, top[k]), refs[k])[2] for k in no_tr] for z0, s in cset0])
    cb5_mean = float(V.nested_pick(ct0, fk)[0].mean())
    cbl = np.zeros(len(no_tr))
    for p in range(n_plots):
        tr, te = (pid != p), (pid == p)
        cbl[te] = ct0[int(np.argmax(ct0[:, tr].mean(axis=1))), te]
    cbl_mean = float(cbl.mean())
    print(f"NO comb baselines: 5f={cb5_mean:.4f}, 16-plot LOPO={cbl_mean:.4f}", flush=True)

    # Reconstruct exact leakage-free v10_pure (base) & v11 components
    v9_oof = dict(np.load(ROOT / "preds" / "oof_v9_pure.npz"))
    v9_te = dict(np.load(ROOT / "preds" / "test_heat_v9_pure.npz"))
    urm_oof = dict(np.load(ROOT / "preds" / "oof_unet_rm1.npz"))
    urm_te = dict(np.load(ROOT / "preds" / "test_heat_unet_rm1.npz"))
    ugrm_oof = dict(np.load(ROOT / "preds" / "oof_unet_gru_rm1.npz"))
    ugrm_te = dict(np.load(ROOT / "preds" / "test_heat_unet_gru_rm1.npz"))

    tr_mods = {m: dict(np.load(ROOT / "preds" / f"oof_{m}.npz")) for m in NM.BASE_MODELS}
    te_mods = {m: dict(np.load(ROOT / "preds" / f"test_heat_{m}.npz")) for m in NM.BASE_MODELS}

    sp_5f = {k: fold[k] for k in no_tr}
    sp_lp = {k: tr_plots.index(k.split("_")[0]) for k in no_tr}

    tr_zb_10, tabs_10 = {}, {}
    for k in no_tr:
        tr_zb_10[k], tabs_10[k], _ = NM.build_tree_meta("train", k, tr_mods)
    m10_5 = N10.fit_meta_lgb_cpu(sp_5f, no_tr, tabs_10, tr_zb_10, refs)
    m10_l = N10.fit_meta_lgb_cpu(sp_lp, no_tr, tabs_10, tr_zb_10, refs)
    v10_5f = {k: (0.80 * v9_oof[k] + 0.05 * np.where(tr_zb_10[k] < 0.70, 0.0, urm_oof[k]) + 0.15 * m10_5[k]).astype(np.float32) for k in no_tr}
    v10_lopo = {k: (0.80 * v9_oof[k] + 0.05 * np.where(tr_zb_10[k] < 0.70, 0.0, urm_oof[k]) + 0.15 * m10_l[k]).astype(np.float32) for k in no_tr}
    v10_te = dict(np.load(ROOT / "preds" / "test_heat_no_v10_pure.npz"))

    mv_5f = dict(np.load(ROOT / "preds" / "oof_mv2d_no1.npz"))
    mv_lp = dict(np.load(ROOT / "preds" / "oof_mv2d_no1_lopo.npz"))
    mv_te = dict(np.load(ROOT / "preds" / "test_heat_mv2d_no1.npz"))

    tr_zb, tabs_5f = BN11.build_tabs_v11(no_tr, "train", tr_mods, mv_5f, urm_oof, ugrm_oof)
    _, tabs_lp = BN11.build_tabs_v11(no_tr, "train", tr_mods, mv_lp, urm_oof, ugrm_oof)
    te_zb, tabs_te = BN11.build_tabs_v11(no_te, "test", te_mods, mv_te, urm_te, ugrm_te)

    m11_5 = N10.fit_meta_lgb_cpu(sp_5f, no_tr, tabs_5f, tr_zb, refs)
    m11_l = N10.fit_meta_lgb_cpu(sp_lp, no_tr, tabs_lp, tr_zb, refs)
    m11_te = N10.fit_meta_lgb_cpu(None, no_tr, tabs_5f, tr_zb, refs, no_te, tabs_te, te_zb)

    # Calibrate mv2d_no1 inside folds
    mv_cal_5, mv_cal_l = {}, {}
    for sp_map, mv_src, v_ref, dest in ((sp_5f, mv_5f, v10_5f, mv_cal_5), (sp_lp, mv_lp, v10_lopo, mv_cal_l)):
        for sv in sorted(set(sp_map.values())):
            tr_k = [k for k in no_tr if sp_map[k] != sv]
            ev_k = [k for k in no_tr if sp_map[k] == sv]
            x_v = np.concatenate([mv_src[k][tr_zb[k] >= 0.70] for k in tr_k])
            y_v = np.concatenate([v_ref[k][tr_zb[k] >= 0.70] for k in tr_k])
            sl_c, ic_c = np.polyfit(x_v, y_v, 1)
            for k in ev_k:
                dest[k] = np.where(tr_zb[k] < 0.70, 0.0, np.clip(sl_c * mv_src[k] + ic_c, 0.0, 1.0)).astype(np.float32)
    x_all = np.concatenate([mv_5f[k][tr_zb[k] >= 0.70] for k in no_tr])
    y_all = np.concatenate([v10_5f[k][tr_zb[k] >= 0.70] for k in no_tr])
    sl_f, ic_f = np.polyfit(x_all, y_all, 1)
    mv_cal_te = {k: np.where(te_zb[k] < 0.70, 0.0, np.clip(sl_f * mv_te[k] + ic_f, 0.0, 1.0)).astype(np.float32) for k in no_te}

    # Refit pure NO v2 tabular (lgb5_v2 + hgb5_v2) cleanly inside BOTH 5f AND 16-plot LOPO
    tr_f_v2 = {k: NT.make_feats("train", k) for k in no_tr}
    te_f_v2 = {k: NT.make_feats("test", k) for k in no_te}
    t2_5 = _fit_v2_tab_split(sp_5f, no_tr, tr_f_v2, refs)
    t2_l = _fit_v2_tab_split(sp_lp, no_tr, tr_f_v2, refs)
    t2_te = _fit_v2_tab_split(None, no_tr, tr_f_v2, refs, no_te, te_f_v2)
    print(f"Prepared leakage-free 5f & 16-plot LOPO NO tracks ({time.time()-t0:.1f}s)", flush=True)

    # Baseline exact match: v10_pure:gauss4 on exact (N.Z0S, N.SS, NM.TAUS)
    b_sk5, b_skl, b_n5, b_nl, b_all, _, _ = _eval_decoder(
        v10_5f, v10_lopo, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean,
        "gauss4", NM.Z0S, NM.SS, NM.TAUS, slopes=(0.0,), snaps=(0.0,),
    )
    auc_base = float(roc_auc_score(ys_eval, np.concatenate([v10_5f[k] for k in no_tr])))
    print(f"BASE v10_pure [gauss4] | AUC={auc_base:.4f} | 5f={b_sk5:+.4f} LOPO={b_skl:+.4f} best={b_all}", flush=True)

    # Heatmap candidates (100% pure + leakage-free in both 5f and LOPO)
    heat_cands = [
        ("v10_pure", v10_5f, v10_lopo, v10_te),
        (
            "0.88v10+0.04mv+0.08m11",
            {k: (0.88 * v10_5f[k] + 0.04 * mv_cal_5[k] + 0.08 * m11_5[k]).astype(np.float32) for k in no_tr},
            {k: (0.88 * v10_lopo[k] + 0.04 * mv_cal_l[k] + 0.08 * m11_l[k]).astype(np.float32) for k in no_tr},
            {k: (0.88 * v10_te[k] + 0.04 * mv_cal_te[k] + 0.08 * m11_te[k]).astype(np.float32) for k in no_te},
        ),
        (
            "0.85v10+0.15tab2",
            {k: (0.85 * v10_5f[k] + 0.15 * t2_5[k]).astype(np.float32) for k in no_tr},
            {k: (0.85 * v10_lopo[k] + 0.15 * t2_l[k]).astype(np.float32) for k in no_tr},
            {k: (0.85 * v10_te[k] + 0.15 * t2_te[k]).astype(np.float32) for k in no_te},
        ),
        (
            "0.80v10+0.05mv+0.07m11+0.08tab2",
            {k: (0.80 * v10_5f[k] + 0.05 * mv_cal_5[k] + 0.07 * m11_5[k] + 0.08 * t2_5[k]).astype(np.float32) for k in no_tr},
            {k: (0.80 * v10_lopo[k] + 0.05 * mv_cal_l[k] + 0.07 * m11_l[k] + 0.08 * t2_l[k]).astype(np.float32) for k in no_tr},
            {k: (0.80 * v10_te[k] + 0.05 * mv_cal_te[k] + 0.07 * m11_te[k] + 0.08 * t2_te[k]).astype(np.float32) for k in no_te},
        ),
    ]

    ss_ext = (0.09, 0.10, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16)
    decoder_modes = [
        ("std_fcomb", NM.SS, (0.0,), (0.0,)),
        ("fine_ss", ss_ext, (0.0,), (0.0,)),
        ("snap_fcomb", NM.SS, (0.0,), (0.0, 0.02, 0.03, 0.04)),
        ("adap_fcomb", NM.SS, (-0.06, -0.03, 0.0, 0.03, 0.06), (0.0,)),
    ]

    winners = []
    rng = np.random.default_rng(0)
    b_idx = [rng.integers(0, len(no_tr), len(no_tr)) for _ in range(2000)]

    for hnm, h5, hl, hte in heat_cands:
        auc_h = float(roc_auc_score(ys_eval, np.concatenate([h5[k] for k in no_tr])))
        for fnm in ("gauss3", "gauss4", "gauss5", "gauss6"):
            for dnm, ss_g, sl_g, sn_g in decoder_modes:
                sk5, skl, n5, nl, bcfg, _, _ = _eval_decoder(
                    h5, hl, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean,
                    fnm, NM.Z0S, ss_g, NM.TAUS, slopes=sl_g, snaps=sn_g,
                )
                d5_boot = [S.skill(float(n5[i].mean()), cb5_mean) - S.skill(float(b_n5[i].mean()), cb5_mean) for i in b_idx]
                dl_boot = [S.skill(float(nl[i].mean()), cbl_mean) - S.skill(float(b_nl[i].mean()), cbl_mean) for i in b_idx]
                m5 = float(np.mean(d5_boot))
                ml = float(np.mean(dl_boot))
                passes = (sk5 >= b_sk5 + 0.003) and (skl >= b_skl + 0.003) and (m5 > 0.0) and (ml > 0.0)
                tag_str = "PASS" if passes else "    "
                print(
                    f"  {tag_str} {hnm:30s} [{fnm:6s}|{dnm:10s}] AUC={auc_h:.4f} | "
                    f"5f={sk5:+.4f} (d={sk5-b_sk5:+.4f}) LOPO={skl:+.4f} (d={skl-b_skl:+.4f}) best={bcfg}",
                    flush=True,
                )
                if passes:
                    winners.append((min(sk5, skl) + 0.3 * 0.5 * (sk5 + skl), sk5, skl, hnm, h5, hte, fnm, dnm, bcfg))

    if winners:
        winners.sort(reverse=True, key=lambda x: x[0])
        _, sk5, skl, hnm, h5_win, hte_win, fnm, dnm, bcfg = winners[0]
        adopted = True
        print(f"\n>>> ADOPTED NO v15: {hnm} [{fnm}|{dnm}] 5f={sk5:+.4f} LOPO={skl:+.4f} cfg={bcfg}", flush=True)
        z0, s, tau0, sl, sn = bcfg
        sfn = SMOOTHERS[fnm]
        rows = []
        for k in no_te:
            cno = np.load(ROOT / "cache_no" / "test" / f"{k}.npz")
            zb = cno["zb"].astype(np.float32)
            tp = float(zb[-1])
            hm_f = sfn(hte_win[k])
            z = snap_adap_fcomb(hm_f, hm_f, zb, z0, s, tp, tau0, slope_tau=sl, snap_max=sn)
            if len(z) == 0:
                z = np.array([float(zb[int(np.argmax(hm_f))])])
            rows += [(k, round(float(v), 4), j + 1) for j, v in enumerate(np.sort(z))]
        oof_save = h5_win
        te_save = hte_win
        meta = dict(
            adopted=True, base_5f=b_sk5, base_lopo=b_skl,
            v15_5f=sk5, v15_lopo=skl, heatmap=hnm, filter=fnm, decoder=dnm,
            cfg=dict(start=float(z0), spacing=float(s), tau=float(tau0), slope=float(sl), snap=float(sn)),
            te_count=len(rows),
        )
    else:
        adopted = False
        print("\n>>> NO GATE: No candidate beat v10_pure:gauss4 by >= +0.003 on BOTH 5f & LOPO -> preserving exact v10_pure:gauss4 (701 whorls).", flush=True)
        w14 = pd.read_csv(ROOT / "preds" / "whorls_v14_pure.csv")
        w_no = w14[w14["TreeID"].map(src_of) == "NO"].copy()
        rows = list(zip(w_no["TreeID"], w_no["Z"], w_no["whorl_number"]))
        oof_no11 = dict(np.load(ROOT / "preds" / "oof_no_v11_pure.npz"))
        te_no11 = dict(np.load(ROOT / "preds" / "test_heat_no_v11_pure.npz"))
        oof_save = {k: oof_no11[k].astype(np.float32) for k in no_tr}
        te_save = {k: te_no11[k].astype(np.float32) for k in no_te}
        meta = dict(
            adopted=False, base_5f=b_sk5, base_lopo=b_skl,
            v15_5f=b_sk5, v15_lopo=b_skl, heatmap="v10_pure", filter="gauss4", decoder="std_fcomb",
            cfg=dict(start=1.4, spacing=0.11, tau=0.20, slope=0.0, snap=0.0),
            te_count=len(rows),
        )

    pd.DataFrame(rows, columns=["TreeID", "Z", "whorl_number"]).to_csv(ROOT / "preds" / "whorls_no_v15.csv", index=False)
    np.savez_compressed(ROOT / "preds" / "oof_no_v15.npz", **oof_save)
    np.savez_compressed(ROOT / "preds" / "test_heat_no_v15.npz", **te_save)
    with open(ROOT / "preds" / "v15_no_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved preds/whorls_no_v15.csv ({len(rows)} rows, adopted={adopted}) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
