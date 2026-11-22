"""Phase 3.2 (NO): Upgrade 100% pure NO ensemble with Multi-View 2D side-projection detector (mv2d_no1)
and expanded Meta-LGB (adding mv2d_no1 + unet_rm1 + unet_gru_rm1 context), strictly gated on BOTH
5-fold Tree-CV and 16-plot LOPO CV against v10_pure.

Usage: python src/build_no_v11.py
"""
import itertools
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
import eval_no as N
import eval_v2 as V
import evalcv as E
import no_meta as NM
import no_v10 as N10
import score_v2 as S
from ensemble import src_of

LABELS = str(DATA / "train" / "branch_references.csv")


def _extra_cols(h):
    h = np.asarray(h, np.float32)
    g4 = gaussian_filter1d(h, 4.0, mode="nearest")
    m11 = uniform_filter1d(h, 11, mode="nearest")
    g20 = gaussian_filter1d(h, 20.0, mode="nearest")
    mx11 = maximum_filter1d(h, 11, mode="nearest")
    lp = np.roll(g4, 11); lp[:11] = g4[0]
    lm = np.roll(g4, -11); lm[-11:] = g4[-1]
    return np.column_stack([h, g4, m11, g4 - g20, mx11, 0.5 * (lp + lm), lp - lm]).astype(np.float32)


def build_tabs_v11(ids, split: str, tr_mods: dict, mv_map: dict, urm_map: dict, ugrm_map: dict):
    zbs, tabs = {}, {}
    for k in ids:
        zb, xt, _ = NM.build_tree_meta(split, k, tr_mods)
        zbs[k] = zb
        ex = np.hstack([_extra_cols(mv_map[k]), _extra_cols(urm_map[k]), _extra_cols(ugrm_map[k])])
        tabs[k] = np.hstack([xt, ex]).astype(np.float32)
    return zbs, tabs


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
        cbl[te] = ct0[int(np.argmax(ct0[:, tr].mean(axis=1))), te]
    cbl_mean = float(cbl.mean())

    # Reconstruct EXACT leakage-free v10_pure 5f & 16-plot LOPO baselines (matching build_no_v10.py!)
    v9_oof = dict(np.load(ROOT / "preds" / "oof_v9_pure.npz"))
    v9_te = dict(np.load(ROOT / "preds" / "test_heat_v9_pure.npz"))
    urm_oof = dict(np.load(ROOT / "preds" / "oof_unet_rm1.npz"))
    urm_te = dict(np.load(ROOT / "preds" / "test_heat_unet_rm1.npz"))
    ugrm_oof = dict(np.load(ROOT / "preds" / "oof_unet_gru_rm1.npz"))
    ugrm_te = dict(np.load(ROOT / "preds" / "test_heat_unet_gru_rm1.npz"))

    tr_mods = {m: dict(np.load(ROOT / "preds" / f"oof_{m}.npz")) for m in NM.BASE_MODELS}
    te_mods = {m: dict(np.load(ROOT / "preds" / f"test_heat_{m}.npz")) for m in NM.BASE_MODELS}

    tr_zb_10, tabs_10 = {}, {}
    for k in no_tr:
        tr_zb_10[k], tabs_10[k], _ = NM.build_tree_meta("train", k, tr_mods)
    sp_5f = {k: fold[k] for k in no_tr}
    sp_lp = {k: tr_plots.index(k.split("_")[0]) for k in no_tr}
    m10_5 = N10.fit_meta_lgb_cpu(sp_5f, no_tr, tabs_10, tr_zb_10, refs)
    m10_l = N10.fit_meta_lgb_cpu(sp_lp, no_tr, tabs_10, tr_zb_10, refs)
    v10_5f = {k: (0.80 * v9_oof[k] + 0.05 * np.where(tr_zb_10[k] < 0.70, 0.0, urm_oof[k]) + 0.15 * m10_5[k]).astype(np.float32) for k in no_tr}
    v10_lopo = {k: (0.80 * v9_oof[k] + 0.05 * np.where(tr_zb_10[k] < 0.70, 0.0, urm_oof[k]) + 0.15 * m10_l[k]).astype(np.float32) for k in no_tr}
    v10_oof = dict(np.load(ROOT / "preds" / "oof_no_v10_pure.npz"))
    v10_te = dict(np.load(ROOT / "preds" / "test_heat_no_v10_pure.npz"))

    mv_5f = dict(np.load(ROOT / "preds" / "oof_mv2d_no1.npz"))
    mv_lp = dict(np.load(ROOT / "preds" / "oof_mv2d_no1_lopo.npz"))
    mv_te = dict(np.load(ROOT / "preds" / "test_heat_mv2d_no1.npz"))

    # Note: strictly zero leakage -> 5f uses mv_5f, LOPO uses mv_lp!
    tr_zb, tabs_5f = build_tabs_v11(no_tr, "train", tr_mods, mv_5f, urm_oof, ugrm_oof)
    _, tabs_lp = build_tabs_v11(no_tr, "train", tr_mods, mv_lp, urm_oof, ugrm_oof)
    te_zb, tabs_te = build_tabs_v11(no_te, "test", te_mods, mv_te, urm_te, ugrm_te)

    m11_5 = N10.fit_meta_lgb_cpu(sp_5f, no_tr, tabs_5f, tr_zb, refs)
    m11_l = N10.fit_meta_lgb_cpu(sp_lp, no_tr, tabs_lp, tr_zb, refs)

    mv_cal_5, mv_cal_l = {}, {}
    for sp_map, mv_src, v_ref, dest in ((sp_5f, mv_5f, v10_5f, mv_cal_5), (sp_lp, mv_lp, v10_lopo, mv_cal_l)):
        for sv in sorted(set(sp_map.values())):
            tr_k = [k for k in no_tr if sp_map[k] != sv]
            ev_k = [k for k in no_tr if sp_map[k] == sv]
            x_v = np.concatenate([mv_src[k][tr_zb[k] >= 0.70] for k in tr_k])
            y_v = np.concatenate([v_ref[k][tr_zb[k] >= 0.70] for k in tr_k])
            sl_c, ic_c = np.polyfit(x_v, y_v, 1)
            for k in ev_k:
                dest[k] = np.clip(sl_c * mv_src[k] + ic_c, 0.0, 1.0).astype(np.float32)
    x_all = np.concatenate([mv_5f[k][tr_zb[k] >= 0.70] for k in no_tr])
    y_all = np.concatenate([v10_5f[k][tr_zb[k] >= 0.70] for k in no_tr])
    sl_f, ic_f = np.polyfit(x_all, y_all, 1)
    mv_cal_te = {k: np.clip(sl_f * mv_te[k] + ic_f, 0.0, 1.0).astype(np.float32) for k in no_te}

    a_b5, _, r_b5 = NM.eval_hd(v10_5f, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, ("gauss4",))
    a_bl, _, r_bl = NM.eval_hd(v10_lopo, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, ("gauss4",))
    b5 = r_b5["gauss4"]["sk5"]
    bl = r_bl["gauss4"]["skl"]
    print(f"Leakage-free v10_pure [gauss4] | AUC={a_b5:.4f} | 5f={b5:+.4f} LOPO={bl:+.4f}", flush=True)

    a_m, _, rm_5 = NM.eval_hd(m11_5, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, ("gauss4",))
    _, _, rm_l = NM.eval_hd(m11_l, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, ("gauss4",))
    print(f"Solo meta_v11_LGB     [gauss4] | AUC={a_m:.4f} | 5f={rm_5['gauss4']['sk5']:+.4f} LOPO={rm_l['gauss4']['skl']:+.4f}", flush=True)

    cands = []
    filts = ("gauss3.5", "gauss4", "gauss4.5", "mean11")
    for w_mv in (0.0, 0.02, 0.04, 0.06):
        for w_lgb in (0.0, 0.03, 0.06, 0.10, 0.14):
            if w_mv == 0.0 and w_lgb == 0.0:
                continue
            w_b = 1.0 - w_mv - w_lgb
            hd5 = {k: (w_b * v10_5f[k] + w_mv * np.where(tr_zb[k] < 0.70, 0.0, mv_cal_5[k]) + w_lgb * m11_5[k]).astype(np.float32) for k in no_tr}
            hdl = {k: (w_b * v10_lopo[k] + w_mv * np.where(tr_zb[k] < 0.70, 0.0, mv_cal_l[k]) + w_lgb * m11_l[k]).astype(np.float32) for k in no_tr}
            a5, _, r5 = NM.eval_hd(hd5, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, filts)
            al, _, rl = NM.eval_hd(hdl, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, filts)
            for fnm in filts:
                s5 = r5[fnm]["sk5"]; sl = rl[fnm]["skl"]; df = abs(s5 - sl)
                if s5 > b5 + 1e-4 and sl > bl + 1e-4 and df <= 0.005 and a5 >= a_b5 - 1e-4:
                    sc = min(s5, sl) + 0.3 * 0.5 * (s5 + sl)
                    cands.append((sc, s5, sl, df, w_mv, w_lgb, fnm, a5, al, r5[fnm]["best"], hd5))

    cands.sort(reverse=True, key=lambda x: x[0])
    print("\n=== Top-12 NO v11 Candidates (strict 5f + 16-plot LOPO) ===", flush=True)
    for row in cands[:12]:
        _, s5, sl, df, wmv, wlg, fnm, a5, al, bc, _ = row
        print(f"  wmv={wmv:.2f} wlgb={wlg:.2f} [{fnm:8s}] | AUC {a5:.4f}/{al:.4f} | 5f {s5:+.4f} LOPO {sl:+.4f} diff={df:.4f} best={bc}", flush=True)

    if not cands:
        print("No candidate beat v10_pure:gauss4 cleanly -> keeping v10_pure copy for NO.", flush=True)
        oof_pure = {k: v10_oof[k].astype(np.float32) for k in no_tr}
        te_pure = {k: v10_te[k].astype(np.float32) for k in no_te}
        best_filt = "gauss4"
    else:
        _, s5, sl, df, wmv, wlg, best_filt, a5, al, _, oof_pure = cands[0]
        wb = 1.0 - wmv - wlg
        te_m11 = N10.fit_meta_lgb_cpu(None, no_tr, tabs_5f, tr_zb, refs, no_te, tabs_te, te_zb)
        te_pure = {
            k: (wb * v10_te[k] + wmv * np.where(te_zb[k] < 0.70, 0.0, mv_cal_te[k]) + wlg * te_m11[k]).astype(np.float32)
            for k in no_te
        }
        print(f"\n>>> WINNING NO v11: wmv={wmv:.2f} wlgb={wlg:.2f} filt={best_filt} | AUC {a5:.4f} | 5f={s5:+.4f} LOPO={sl:+.4f}", flush=True)

    np.savez_compressed(ROOT / "preds" / "oof_no_v11_pure.npz", **oof_pure)
    np.savez_compressed(ROOT / "preds" / "test_heat_no_v11_pure.npz", **te_pure)
    print(f"Saved preds/{{oof,test_heat}}_no_v11_pure.npz (best_filt={best_filt}) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
