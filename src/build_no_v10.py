"""Step 2 of Final Execution: Select & save winning 100% pure FOR-wood NO ensemble -> preds/{oof,test_heat}_no_v10_pure.npz.

Evaluates blends of v9_pure + unet_rm1 + unet_gru_rm1 + CPU 3-seed meta_LGB strictly inside
5-fold Tree-CV and 16-plot LOPO CV, plus checks optional +0.15*no_tabpfn_stack for _pfn.
"""
import itertools
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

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

    v9_oof = dict(np.load(ROOT / "preds" / "oof_v9_pure.npz"))
    v9_te = dict(np.load(ROOT / "preds" / "test_heat_v9_pure.npz"))
    urm_oof = dict(np.load(ROOT / "preds" / "oof_unet_rm1.npz"))
    urm_te = dict(np.load(ROOT / "preds" / "test_heat_unet_rm1.npz"))
    ugrm_oof = dict(np.load(ROOT / "preds" / "oof_unet_gru_rm1.npz"))
    ugrm_te = dict(np.load(ROOT / "preds" / "test_heat_unet_gru_rm1.npz"))

    tr_mods = {m: dict(np.load(ROOT / "preds" / f"oof_{m}.npz")) for m in NM.BASE_MODELS}
    te_mods = {m: dict(np.load(ROOT / "preds" / f"test_heat_{m}.npz")) for m in NM.BASE_MODELS}
    tr_zb, tr_tabs = {}, {}
    for k in no_tr:
        tr_zb[k], tr_tabs[k], _ = NM.build_tree_meta("train", k, tr_mods)
    te_zb, te_tabs = {}, {}
    for k in no_te:
        te_zb[k], te_tabs[k], _ = NM.build_tree_meta("test", k, te_mods)

    sp_5f = {k: fold[k] for k in no_tr}
    sp_lp = {k: tr_plots.index(k.split("_")[0]) for k in no_tr}
    m5 = N10.fit_meta_lgb_cpu(sp_5f, no_tr, tr_tabs, tr_zb, refs)
    ml = N10.fit_meta_lgb_cpu(sp_lp, no_tr, tr_tabs, tr_zb, refs)

    a_b, _, r_b = NM.eval_hd({k: v9_oof[k] for k in no_tr}, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, ("gauss4",))
    b5 = r_b["gauss4"]["sk5"]
    bl = r_b["gauss4"]["skl"]
    print(f"Baseline v9_pure [gauss4] | AUC={a_b:.4f} | 5f={b5:+.4f} LOPO={bl:+.4f}", flush=True)

    cands = []
    filts = ("gauss3.5", "gauss4", "mean11")
    for wu in (0.0, 0.04, 0.05, 0.08):
        for wg in (0.0, 0.04, 0.06, 0.08):
            for wm in (0.0, 0.10, 0.15, 0.20):
                if wu + wg > 0.14 or (wu == 0.0 and wg == 0.0 and wm == 0.0):
                    continue
                wb = 1.0 - wu - wg - wm
                hd5 = {k: (wb * v9_oof[k] + wu * np.where(tr_zb[k] < 0.70, 0.0, urm_oof[k]) + wg * np.where(tr_zb[k] < 0.70, 0.0, ugrm_oof[k]) + wm * m5[k]).astype(np.float32) for k in no_tr}
                hdl = {k: (wb * v9_oof[k] + wu * np.where(tr_zb[k] < 0.70, 0.0, urm_oof[k]) + wg * np.where(tr_zb[k] < 0.70, 0.0, ugrm_oof[k]) + wm * ml[k]).astype(np.float32) for k in no_tr}
                a5, _, r5 = NM.eval_hd(hd5, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, filts)
                al, _, rl = NM.eval_hd(hdl, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, filts)
                for fnm in filts:
                    s5 = r5[fnm]["sk5"]; sl = rl[fnm]["skl"]; df = abs(s5 - sl)
                    if s5 > b5 + 1e-4 and sl > bl + 1e-4 and df <= 0.005 and a5 >= a_b - 1e-4:
                        sc = min(s5, sl) + 0.3 * 0.5 * (s5 + sl)
                        cands.append((sc, s5, sl, df, wu, wg, wm, fnm, a5, al, r5[fnm]["best"], hd5, hdl))

    cands.sort(reverse=True, key=lambda x: x[0])
    print("\n=== Top-12 NO Pure Candidates (strict 5f + 16-plot LOPO) ===", flush=True)
    for row in cands[:12]:
        _, s5, sl, df, wu, wg, wm, fnm, a5, al, bc, _, _ = row
        print(f"  wu={wu:.2f} wg={wg:.2f} wm={wm:.2f} [{fnm:8s}] | AUC {a5:.4f}/{al:.4f} | 5f {s5:+.4f} LOPO {sl:+.4f} diff={df:.4f} best={bc}", flush=True)

    if not cands:
        print("No candidate beat v9_pure:gauss4 cleanly -> saving v9_pure copy for NO.", flush=True)
        oof_pure = {k: v9_oof[k].astype(np.float32) for k in no_tr}
        te_pure = {k: v9_te[k].astype(np.float32) for k in no_te}
        best_filt = "gauss4"
    else:
        _, s5, sl, df, wu, wg, wm, best_filt, a5, al, _, oof_pure, hdl_best = cands[0]
        wb = 1.0 - wu - wg - wm
        te_meta = N10.fit_meta_lgb_cpu(None, no_tr, tr_tabs, tr_zb, refs, no_te, te_tabs, te_zb)
        te_pure = {
            k: (wb * v9_te[k] + wu * np.where(te_zb[k] < 0.70, 0.0, urm_te[k]) + wg * np.where(te_zb[k] < 0.70, 0.0, ugrm_te[k]) + wm * te_meta[k]).astype(np.float32)
            for k in no_te
        }
        print(f"\n>>> WINNING NO PURE: wu={wu:.2f} wg={wg:.2f} wm={wm:.2f} filt={best_filt} | AUC {a5:.4f} | 5f={s5:+.4f} LOPO={sl:+.4f}", flush=True)

        # Optional _pfn check on top of winning pure NO
        pfn_oof = dict(np.load(ROOT / "preds" / "oof_no_tabpfn_stack.npz"))
        pfn_te = dict(np.load(ROOT / "preds" / "test_heat_no_tabpfn_stack.npz"))
        for wp in (0.10, 0.15):
            hd5p = {k: ((1.0 - wp) * oof_pure[k] + wp * np.where(tr_zb[k] < 0.70, 0.0, pfn_oof[k])).astype(np.float32) for k in no_tr}
            hdlp = {k: ((1.0 - wp) * hdl_best[k] + wp * np.where(tr_zb[k] < 0.70, 0.0, pfn_oof[k])).astype(np.float32) for k in no_tr}
            ap, _, r5p = NM.eval_hd(hd5p, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, (best_filt, "gauss4", "mean11"))
            _, _, rlp = NM.eval_hd(hdlp, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys_eval, (best_filt, "gauss4", "mean11"))
            for fnm in (best_filt, "gauss4", "mean11"):
                print(f"  +PFN wp={wp:.2f} [{fnm:8s}] | AUC={ap:.4f} | 5f={r5p[fnm]['sk5']:+.4f} LOPO={rlp[fnm]['skl']:+.4f}", flush=True)

    np.savez_compressed(ROOT / "preds" / "oof_no_v10_pure.npz", **oof_pure)
    np.savez_compressed(ROOT / "preds" / "test_heat_no_v10_pure.npz", **te_pure)
    print(f"Saved preds/{{oof,test_heat}}_no_v10_pure.npz (best_filt={best_filt}) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
