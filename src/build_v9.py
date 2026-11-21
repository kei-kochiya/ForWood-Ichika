"""Evaluate new dedicated NO models (no_pure_cn1, no_ray_u1) + smooth filters (gauss4/mean11/mean9)
strictly on 5-fold CV and 16-plot LOPO CV, then merge winning NO with FI (v5) & SE (se_v8) -> v9_{pure,pfn}.
"""
import itertools, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import eval_no as N
import eval_v2 as V
import evalcv as E
import score_v2 as S
from ensemble import src_of

LABELS = str(ROOT / "data/ST_WhorlDetection_StemEstimation/train/branch_references.csv")
Z0S = np.round(np.arange(0.8, 2.21, 0.2), 2)
SS = (0.10, 0.11, 0.12)
TAUS = np.round(np.arange(0.14, 0.31, 0.01), 2)
FILTERS = {
    "gauss4": lambda x: gaussian_filter1d(x, 4.0),
    "mean11": lambda x: uniform_filter1d(x, 11),
    "mean9": lambda x: uniform_filter1d(x, 9),
    "max11": lambda x: maximum_filter1d(x, 11),
}


def lopo_pick(tab, pid, n_plots):
    out = np.zeros(tab.shape[1], dtype=np.float64)
    picks = []
    for p in range(n_plots):
        tr, te = (pid != p), (pid == p)
        i = int(np.argmax(tab[:, tr].mean(axis=1)))
        out[te] = tab[i, te]
        picks.append(i)
    return out, picks


def eval_no_candidate(hd, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys, filt_names=("gauss4", "mean11", "mean9")):
    ps = np.concatenate([hd[k] for k in no_tr])
    auc = float(roc_auc_score(ys, ps))
    ap = float(average_precision_score(ys, ps))
    cset = list(itertools.product(Z0S, SS, TAUS))

    res = {}
    for fnm in filt_names:
        fn = FILTERS[fnm]
        hf = {k: fn(hd[k]) for k in no_tr}
        ctab = np.array([[S.tree_prf(N.fcomb(hf[k], g2[k]["zb"], c[0], c[1], top[k], c[2]), refs[k])[2] for k in no_tr] for c in cset])
        n5, _ = V.nested_pick(ctab, fk)
        nl, _ = lopo_pick(ctab, pid, n_plots)
        sk5 = float(S.skill(n5.mean(), cb5_mean))
        skl = float(S.skill(nl.mean(), cbl_mean))
        best_c = cset[int(np.argmax(ctab.mean(axis=1)))]
        nP = float(np.mean([len(N.fcomb(hf[k], g2[k]["zb"], best_c[0], best_c[1], top[k], best_c[2])) for k in no_tr]))
        res[fnm] = dict(sk5=sk5, f1_5=float(n5.mean()), skl=skl, f1_l=float(nl.mean()), best=best_c, nP=nP, diff=abs(sk5 - skl))
    return auc, ap, res


def main():
    t0 = time.time()
    G = E.grids()
    g2, fold = G["g2"], G["fold"]
    refs, _, _, _, top = V.setup(LABELS, "v5")
    no_tr = sorted(k for k in g2 if src_of(k) == "NO")
    fk = np.array([fold[k] for k in no_tr])
    tr_plots = sorted(set(k.split("_")[0] for k in no_tr))
    pid = np.array([tr_plots.index(k.split("_")[0]) for k in no_tr])
    n_plots = len(tr_plots)
    ys = np.concatenate([(np.min(np.abs(g2[k]["zb"][:, None] - refs[k][None, :]), axis=1) <= S.TOL + S.EPS).astype(int) for k in no_tr])

    # Comb baselines (exact plain comb over N.Z0S x N.SS)
    cset0 = list(itertools.product(N.Z0S, N.SS))
    ct0 = np.array([[S.tree_prf(S.comb(z0, s, top[k]), refs[k])[2] for k in no_tr] for z0, s in cset0])
    cb5_mean = float(V.nested_pick(ct0, fk)[0].mean())
    cbl_mean = float(lopo_pick(ct0, pid, n_plots)[0].mean())

    model_tags = [
        "v4_clean", "no_pure_ug1", "no_box5_ug2", "no_pure_cn1", "no_ray_u1",
        "no_lgb5_v2", "no_lgb4_v2", "no_hgb5_v2", "no_mlp5_v2",
        "no_lgb5", "no_hgb5", "no_et5", "no_lr5",
        "no_tabpfn_stack", "v8b_pure", "v6_pfn",
    ]
    tr_m = {t: dict(np.load(ROOT / "preds" / f"oof_{t}.npz")) for t in model_tags}

    print(f"=== 1. Solo Check of New NO Models (plain comb F1: 5f={cb5_mean:.4f}, LOPO={cbl_mean:.4f}) ===", flush=True)
    for t in ("no_pure_ug1", "no_box5_ug2", "no_pure_cn1", "no_ray_u1"):
        hd = {k: np.where(g2[k]["zb"] < 0.70, 0.0, tr_m[t][k]).astype(np.float32) for k in no_tr}
        auc, ap, res = eval_no_candidate(hd, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys, filt_names=("gauss4", "mean11"))
        print(f"  {t:14s} | AUC {auc:.4f} AP {ap:.4f} | gauss4: 5f {res['gauss4']['sk5']:+.4f} LOPO {res['gauss4']['skl']:+.4f} | mean11: 5f {res['mean11']['sk5']:+.4f} LOPO {res['mean11']['skl']:+.4f}", flush=True)

    # Neural sub-ensembles & full pure / pfn blends
    def make_nn(m_dict, ids, zb_map, kind):
        out = {}
        for k in ids:
            if kind == "nn_base":
                v = 0.50 * m_dict["v4_clean"][k] + 0.35 * m_dict["no_pure_ug1"][k] + 0.15 * m_dict["no_box5_ug2"][k]
            elif kind == "nn_cn":
                v = 0.40 * m_dict["v4_clean"][k] + 0.25 * m_dict["no_pure_ug1"][k] + 0.10 * m_dict["no_box5_ug2"][k] + 0.25 * m_dict["no_pure_cn1"][k]
            elif kind == "nn_ray":
                v = 0.40 * m_dict["v4_clean"][k] + 0.25 * m_dict["no_pure_ug1"][k] + 0.10 * m_dict["no_box5_ug2"][k] + 0.25 * m_dict["no_ray_u1"][k]
            else:  # nn_all5
                v = 0.35 * m_dict["v4_clean"][k] + 0.20 * m_dict["no_pure_ug1"][k] + 0.10 * m_dict["no_box5_ug2"][k] + 0.175 * m_dict["no_pure_cn1"][k] + 0.175 * m_dict["no_ray_u1"][k]
            out[k] = np.where(zb_map[k] < 0.70, 0.0, v).astype(np.float32)
        return out

    def make_tab(m_dict, ids, zb_map):
        out = {}
        for k in ids:
            tv2 = 0.40 * m_dict["no_lgb5_v2"][k] + 0.15 * m_dict["no_lgb4_v2"][k] + 0.35 * m_dict["no_hgb5_v2"][k] + 0.10 * m_dict["no_mlp5_v2"][k]
            t1 = 0.40 * m_dict["no_lgb5"][k] + 0.35 * m_dict["no_hgb5"][k] + 0.15 * m_dict["no_et5"][k] + 0.10 * m_dict["no_lr5"][k]
            out[k] = np.where(zb_map[k] < 0.70, 0.0, 0.55 * tv2 + 0.45 * t1).astype(np.float32)
        return out

    zb_tr = {k: g2[k]["zb"] for k in no_tr}
    tab_tr = make_tab(tr_m, no_tr, zb_tr)

    print("\n=== 2. Neural Sub-Ensembles on NO ===", flush=True)
    best_nn_kind, best_nn_sc = None, -1e9
    for kind in ("nn_base", "nn_cn", "nn_ray", "nn_all5"):
        hd = make_nn(tr_m, no_tr, zb_tr, kind)
        auc, ap, res = eval_no_candidate(hd, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys, filt_names=("gauss4", "mean11"))
        sc = max(0.5 * (res[f]["sk5"] + res[f]["skl"]) for f in ("gauss4", "mean11")) + 0.15 * auc
        print(f"  {kind:10s} | AUC {auc:.4f} AP {ap:.4f} | gauss4: 5f {res['gauss4']['sk5']:+.4f} LOPO {res['gauss4']['skl']:+.4f} | mean11: 5f {res['mean11']['sk5']:+.4f} LOPO {res['mean11']['skl']:+.4f}", flush=True)
        if sc > best_nn_sc:
            best_nn_sc = sc
            best_nn_kind = kind
    print(f"  -> Selected neural group: {best_nn_kind} (vs nn_base evaluated alongside)", flush=True)

    print("\n=== 3. Full Pure & PFN Candidate Comparison (5-fold & 16-Plot LOPO) ===", flush=True)
    # Baseline v8b_pure (max11 + smooth filters)
    hd_v8 = {k: tr_m["v8b_pure"][k].astype(np.float32) for k in no_tr}
    a8, ap8, r8 = eval_no_candidate(hd_v8, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys, filt_names=("max11", "gauss4", "mean11"))
    print(f"  v8b_pure(base)      | AUC {a8:.4f} AP {ap8:.4f} | max11 : 5f {r8['max11']['sk5']:+.4f} LOPO {r8['max11']['skl']:+.4f}", flush=True)

    nn_cands = [best_nn_kind] if best_nn_kind == "nn_base" else ["nn_base", best_nn_kind]
    pure_picks, pfn_picks = [], []
    for nk in nn_cands:
        nn_tr = make_nn(tr_m, no_tr, zb_tr, nk)
        for w_nn in (0.40, 0.45, 0.50):
            hd_pure = {k: (w_nn * nn_tr[k] + (1.0 - w_nn) * tab_tr[k]).astype(np.float32) for k in no_tr}
            auc, ap, res = eval_no_candidate(hd_pure, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys)
            for fnm in ("gauss4", "mean11", "mean9"):
                r = res[fnm]
                cons_ok = r["diff"] <= 0.005
                tag_str = f"PURE {nk} w={w_nn:.2f} [{fnm}]"
                print(f"  {tag_str:34s} | AUC {auc:.4f} AP {ap:.4f} | 5f {r['sk5']:+.4f} ({r['f1_5']:.4f}) LOPO {r['skl']:+.4f} ({r['f1_l']:.4f}) diff={r['diff']:.4f} {'OK' if cons_ok else 'GAP'} best={r['best']} nP={r['nP']:.1f}", flush=True)
                score_key = (1 if cons_ok else 0, min(r["sk5"], r["skl"]), 0.5 * (r["sk5"] + r["skl"]))
                pure_picks.append((score_key, nk, w_nn, fnm, auc, ap, r))

            for w_pfn in (0.15, 0.20):
                hd_pfn = {k: ((1.0 - w_pfn) * hd_pure[k] + w_pfn * np.where(zb_tr[k] < 0.70, 0.0, tr_m["no_tabpfn_stack"][k])).astype(np.float32) for k in no_tr}
                auc_p, ap_p, res_p = eval_no_candidate(hd_pfn, no_tr, g2, refs, top, fk, pid, n_plots, cb5_mean, cbl_mean, ys)
                for fnm in ("gauss4", "mean11", "mean9"):
                    r = res_p[fnm]
                    cons_ok = r["diff"] <= 0.005
                    tag_str = f"PFN  {nk} w={w_nn:.2f}/{w_pfn:.2f} [{fnm}]"
                    print(f"  {tag_str:34s} | AUC {auc_p:.4f} AP {ap_p:.4f} | 5f {r['sk5']:+.4f} ({r['f1_5']:.4f}) LOPO {r['skl']:+.4f} ({r['f1_l']:.4f}) diff={r['diff']:.4f} {'OK' if cons_ok else 'GAP'} best={r['best']} nP={r['nP']:.1f}", flush=True)
                    score_key = (1 if cons_ok else 0, min(r["sk5"], r["skl"]), 0.5 * (r["sk5"] + r["skl"]))
                    pfn_picks.append((score_key, nk, w_nn, w_pfn, fnm, auc_p, ap_p, r))

    pure_picks.sort(key=lambda x: x[0], reverse=True)
    pfn_picks.sort(key=lambda x: x[0], reverse=True)
    _, pk_nk, pk_wnn, pk_filt, pk_auc, pk_ap, pk_r = pure_picks[0]
    _, pf_nk, pf_wnn, pf_wpfn, pf_filt, pf_auc, pf_ap, pf_r = pfn_picks[0]

    print(f"\n>>> WINNING v9_pure NO: {pk_nk} w_nn={pk_wnn:.2f} filt={pk_filt} | 5f {pk_r['sk5']:+.4f} LOPO {pk_r['skl']:+.4f} (AUC {pk_auc:.4f}, AP {pk_ap:.4f})", flush=True)
    print(f">>> WINNING v9_pfn  NO: {pf_nk} w_nn={pf_wnn:.2f} w_pfn={pf_wpfn:.2f} filt={pf_filt} | 5f {pf_r['sk5']:+.4f} LOPO {pf_r['skl']:+.4f} (AUC {pf_auc:.4f}, AP {pf_ap:.4f})", flush=True)

    # Assert strict improvement over v8b_pure max11 (+0.1343 / +0.1308)
    assert pk_r["sk5"] > 0.1343 and pk_r["skl"] > 0.1308, f"v9_pure did not beat v8b_pure cleanly: {pk_r}"
    assert pf_r["sk5"] > 0.1343 and pf_r["skl"] > 0.1308, f"v9_pfn did not beat v8b_pure cleanly: {pf_r}"

    # Build both train OOF and test_heat preserving exact FI (v5) and SE (se_v8) from v8b_pure!
    for split in ("train", "test"):
        pfx = "oof" if split == "train" else "test_heat"
        c2_dir = ROOT / "cache2" / split
        base_v8b = dict(np.load(ROOT / "preds" / f"{pfx}_v8b_pure.npz"))
        m_sp = {t: dict(np.load(ROOT / "preds" / f"{pfx}_{t}.npz")) for t in model_tags if t not in ("v8b_pure", "v6_pfn")}
        no_ids = sorted(k for k in base_v8b if src_of(k) == "NO")
        zb_sp = {k: np.load(c2_dir / f"{k}.npz")["zb"] for k in no_ids}

        tab_sp = make_tab(m_sp, no_ids, zb_sp)
        nn_pure_sp = make_nn(m_sp, no_ids, zb_sp, pk_nk)
        nn_pfn_sp = make_nn(m_sp, no_ids, zb_sp, pf_nk)

        out_pure, out_pfn = {}, {}
        for k in sorted(base_v8b):
            if src_of(k) != "NO":
                h_keep = np.asarray(base_v8b[k], np.float32)
                out_pure[k] = h_keep
                out_pfn[k] = h_keep
            else:
                hp = (pk_wnn * nn_pure_sp[k] + (1.0 - pk_wnn) * tab_sp[k]).astype(np.float32)
                out_pure[k] = np.where(zb_sp[k] < 0.70, 0.0, hp).astype(np.float32)

                hp_base = (pf_wnn * nn_pfn_sp[k] + (1.0 - pf_wnn) * tab_sp[k]).astype(np.float32)
                hpf = ((1.0 - pf_wpfn) * hp_base + pf_wpfn * np.where(zb_sp[k] < 0.70, 0.0, m_sp["no_tabpfn_stack"][k])).astype(np.float32)
                out_pfn[k] = np.where(zb_sp[k] < 0.70, 0.0, hpf).astype(np.float32)

        np.savez_compressed(ROOT / "preds" / f"{pfx}_v9_pure.npz", **out_pure)
        np.savez_compressed(ROOT / "preds" / f"{pfx}_v9_pfn.npz", **out_pfn)
        print(f"Saved {pfx}_v9_pure.npz and {pfx}_v9_pfn.npz ({len(out_pure)} trees)", flush=True)

    print(f"Done in {time.time() - t0:.1f}s | best_pure_filt={pk_filt} | best_pfn_filt={pf_filt}", flush=True)


if __name__ == "__main__":
    main()
