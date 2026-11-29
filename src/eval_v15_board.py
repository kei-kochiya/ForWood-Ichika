"""Phase 5.2: Board-Style Dual-CV Comparison & 2000-Rep Paired Bootstrap (v15_pure vs v11_pure & v14_pure).

Reads exact continuous-`z_ref` nested per-tree arrays from `preds/oof_eval_{fi,se}_v15.npz` (so NO
1-cm quantization loss occurs) and exact NO `fcomb` / `v15` arrays, reporting both 5-fold Tree-CV
and Unseen-Group (FI LOPO / SE LOSO / 16-plot NO LOPO) Skill with 95% bootstrap CIs.

Usage:
  e:\\coda\\.venv\\Scripts\\python.exe src/eval_v15_board.py
"""
import os

os.environ["PYTHONWARNINGS"] = "ignore"

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
import eval_no as EN
import eval_v2 as V
import evalcv as E
import final_v2 as Fv2
import no_meta as NM
import no_v15 as NV15
import patch_refiner as PR
import score_v2 as S
from ensemble import src_of

LABELS = str(DATA / "train" / "branch_references.csv")
FI_PLOTS = (1, 2, 3, 4, 6, 7)
SITES = ("center", "edge", "north", "road", "west")


def _nested_prf_hm(hm_d, ks, zb_map, top, refs, gvec):
    sets = list(itertools.product(V.THR, V.DIST))
    ft = np.empty((len(sets), len(ks)), dtype=np.float64)
    pt = np.empty_like(ft)
    rt = np.empty_like(ft)
    for gi, g in enumerate(sets):
        for ti, k in enumerate(ks):
            p, r, f1 = S.tree_prf(Fv2.predict(hm_d[k], zb_map[k], top[k], *g, 0), refs[k])
            pt[gi, ti], rt[gi, ti], ft[gi, ti] = p, r, f1
    nf, pks = PR.nested_pick_any(ft, gvec)
    npv = np.empty(len(ks), dtype=np.float64)
    nrv = np.empty(len(ks), dtype=np.float64)
    for fi, gval in enumerate(sorted(set(gvec.tolist()))):
        m = gvec == gval
        npv[m] = pt[pks[fi], m]
        nrv[m] = rt[pks[fi], m]
    return nf, npv, nrv


def _eval_no_fcomb(hm_oof_d, ks, g2, refs, top, gvec, filt_nm, z0s, ss, taus, slopes=(0.0,), snaps=(0.0,)):
    sfn = NV15.SMOOTHERS.get(filt_nm, lambda x: gaussian_filter1d(x, 4.0))
    hf = {k: sfn(hm_oof_d[k]) for k in ks}
    combos = list(itertools.product(z0s, ss, taus, slopes, snaps))
    ft = np.empty((len(combos), len(ks)), dtype=np.float64)
    pt = np.empty_like(ft)
    rt = np.empty_like(ft)
    for ci, (z0, s, tau0, sl, sn) in enumerate(combos):
        for ki, k in enumerate(ks):
            pr = NV15.snap_adap_fcomb(hf[k], hf[k], g2[k]["zb"], z0, s, top[k], tau0, slope_tau=sl, snap_max=sn)
            p, r, f1 = S.tree_prf(pr, refs[k])
            pt[ci, ki], rt[ci, ki], ft[ci, ki] = p, r, f1
    nf, pks = PR.nested_pick_any(ft, gvec)
    npv = np.empty(len(ks), dtype=np.float64)
    nrv = np.empty(len(ks), dtype=np.float64)
    for fi, gval in enumerate(sorted(set(gvec.tolist()))):
        m = gvec == gval
        npv[m] = pt[pks[fi], m]
        nrv[m] = rt[pks[fi], m]
    return nf, npv, nrv


def main():
    G = E.grids()
    g2, fold = G["g2"], G["fold"]
    refs, _, _, _, top = V.setup(LABELS, "v5")

    fi_ks = sorted(k for k in g2 if src_of(k) == "FI")
    se_ks = sorted(k for k in g2 if src_of(k) == "SE")
    no_ks = sorted(k for k in g2 if src_of(k) == "NO")
    zb_map = {k: g2[k]["zb"] for k in g2}

    fk_fi = np.array([fold[k] for k in fi_ks])
    pl_fi = np.array([FI_PLOTS.index(int(k) // 100) for k in fi_ks])
    fk_se = np.array([fold[k] for k in se_ks])
    si_se = np.array([SITES.index(k.split("_")[0]) for k in se_ks])
    fk_no = np.array([fold[k] for k in no_ks])
    no_plots = sorted({k.split("_")[0] for k in no_ks})
    pl_no = np.array([no_plots.index(k.split("_")[0]) for k in no_ks])

    # Comb per-tree arrays for exact bootstrap denominator
    def _comb_per_tree(ks, gvec, z0s, ss):
        combos = list(itertools.product(z0s, ss))
        ct = np.array([[S.tree_prf(S.comb(z0, s, top[k]), refs[k])[2] for k in ks] for z0, s in combos])
        cf, _ = PR.nested_pick_any(ct, gvec)
        return cf

    cb = {
        ("FI", "5f"): _comb_per_tree(fi_ks, fk_fi, V.Z0S, V.SS),
        ("FI", "grp"): _comb_per_tree(fi_ks, pl_fi, V.Z0S, V.SS),
        ("SE", "5f"): _comb_per_tree(se_ks, fk_se, V.Z0S, V.SS),
        ("SE", "grp"): _comb_per_tree(se_ks, si_se, V.Z0S, V.SS),
        ("NO", "5f"): _comb_per_tree(no_ks, fk_no, EN.Z0S, EN.SS),
        ("NO", "grp"): _comb_per_tree(no_ks, pl_no, EN.Z0S, EN.SS),
    }

    # Baselines: v11_pure & v14_pure
    o_fi10 = dict(np.load(ROOT / "preds" / "oof_fi_v10.npz"))
    o_se8 = dict(np.load(ROOT / "preds" / "oof_se_v8.npz"))
    o_fi14 = dict(np.load(ROOT / "preds" / "oof_fi_v14.npz"))
    o_fi14_g = dict(np.load(ROOT / "preds" / "oof_fi_v14_grp.npz"))
    o_se14 = dict(np.load(ROOT / "preds" / "oof_se_v14.npz"))
    o_se14_g = dict(np.load(ROOT / "preds" / "oof_se_v14_grp.npz"))
    o_no10 = dict(np.load(ROOT / "preds" / "oof_no_v10_pure.npz"))

    # Exact v15 arrays
    ev_fi = np.load(ROOT / "preds" / "oof_eval_fi_v15.npz")
    ev_se = np.load(ROOT / "preds" / "oof_eval_se_v15.npz")
    assert list(ev_fi["ids"].astype(str)) == fi_ks and list(ev_se["ids"].astype(str)) == se_ks

    no_meta = json.loads((ROOT / "preds" / "v15_no_meta.json").read_text())
    o_no15 = dict(np.load(ROOT / "preds" / "oof_no_v15.npz"))

    no10_5 = _eval_no_fcomb(o_no10, no_ks, g2, refs, top, fk_no, "gauss4", NM.Z0S, NM.SS, NM.TAUS)
    no10_g = _eval_no_fcomb(o_no10, no_ks, g2, refs, top, pl_no, "gauss4", NM.Z0S, NM.SS, NM.TAUS)
    if no_meta.get("adopted", False):
        dnm = no_meta["decoder"]
        ss_u = (0.09, 0.10, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16) if dnm == "fine_ss" else NM.SS
        sl_u = (-0.06, -0.03, 0.0, 0.03, 0.06) if dnm == "adap_fcomb" else (0.0,)
        sn_u = (0.0, 0.02, 0.03, 0.04) if dnm == "snap_fcomb" else (0.0,)
        no15_5 = _eval_no_fcomb(o_no15, no_ks, g2, refs, top, fk_no, no_meta["filter"], NM.Z0S, ss_u, NM.TAUS, sl_u, sn_u)
        no15_g = _eval_no_fcomb(o_no15, no_ks, g2, refs, top, pl_no, no_meta["filter"], NM.Z0S, ss_u, NM.TAUS, sl_u, sn_u)
    else:
        no15_5, no15_g = no10_5, no10_g

    v11 = {
        ("FI", "5f"): _nested_prf_hm(o_fi10, fi_ks, zb_map, top, refs, fk_fi),
        ("FI", "grp"): _nested_prf_hm(o_fi10, fi_ks, zb_map, top, refs, pl_fi),
        ("SE", "5f"): _nested_prf_hm(o_se8, se_ks, zb_map, top, refs, fk_se),
        ("SE", "grp"): _nested_prf_hm(o_se8, se_ks, zb_map, top, refs, si_se),
        ("NO", "5f"): no10_5,
        ("NO", "grp"): no10_g,
    }
    v14 = {
        ("FI", "5f"): _nested_prf_hm(o_fi14, fi_ks, zb_map, top, refs, fk_fi),
        ("FI", "grp"): _nested_prf_hm(o_fi14_g, fi_ks, zb_map, top, refs, pl_fi),
        ("SE", "5f"): _nested_prf_hm(o_se14, se_ks, zb_map, top, refs, fk_se),
        ("SE", "grp"): _nested_prf_hm(o_se14_g, se_ks, zb_map, top, refs, si_se),
        ("NO", "5f"): no10_5,
        ("NO", "grp"): no10_g,
    }
    v15 = {
        ("FI", "5f"): (ev_fi["f1_5f"], ev_fi["p_5f"], ev_fi["r_5f"]),
        ("FI", "grp"): (ev_fi["f1_grp"], ev_fi["p_grp"], ev_fi["r_grp"]),
        ("SE", "5f"): (ev_se["f1_5f"], ev_se["p_5f"], ev_se["r_5f"]),
        ("SE", "grp"): (ev_se["f1_grp"], ev_se["p_grp"], ev_se["r_grp"]),
        ("NO", "5f"): no15_5,
        ("NO", "grp"): no15_g,
    }

    for sp in ("5f", "grp"):
        print(f"\n=== Whorl Board Comparison ({sp}) ===", flush=True)
        for nm_m, m_d in (("v11_pure", v11), ("v14_pure", v14), ("v15_pure", v15)):
            sk_s = {s: S.skill(float(m_d[(s, sp)][0].mean()), float(cb[(s, sp)].mean())) for s in ("FI", "SE", "NO")}
            board = float(np.mean([sk_s[s] for s in ("FI", "SE", "NO")]))
            p_mean = float(np.mean([m_d[(s, sp)][1].mean() for s in ("FI", "SE", "NO")]))
            r_mean = float(np.mean([m_d[(s, sp)][2].mean() for s in ("FI", "SE", "NO")]))
            print(
                f"  {nm_m:10s}: Board={board:+.4f} | FI={sk_s['FI']:+.4f} (P={m_d[('FI',sp)][1].mean():.3f},R={m_d[('FI',sp)][2].mean():.3f}) "
                f"| SE={sk_s['SE']:+.4f} (P={m_d[('SE',sp)][1].mean():.3f},R={m_d[('SE',sp)][2].mean():.3f}) "
                f"| NO={sk_s['NO']:+.4f} | src_avg P={p_mean:.3f} R={r_mean:.3f}",
                flush=True,
            )

    # 2000-rep Stratified Paired Bootstrap CIs
    rng = np.random.default_rng(12345)
    n_rep = 2000
    idx_fi = [rng.integers(0, len(fi_ks), len(fi_ks)) for _ in range(n_rep)]
    idx_se = [rng.integers(0, len(se_ks), len(se_ks)) for _ in range(n_rep)]
    idx_no = [rng.integers(0, len(no_ks), len(no_ks)) for _ in range(n_rep)]

    summary_json = {}
    for sp in ("5f", "grp"):
        summary_json[sp] = {}
        print(f"\n=== 2000-Rep Paired Bootstrap ({sp}) ===", flush=True)
        for base_nm, b_d in (("v11_pure", v11), ("v14_pure", v14)):
            d_fi, d_se, d_no, d_bd = [], [], [], []
            for ii_f, ii_s, ii_n in zip(idx_fi, idx_se, idx_no):
                dfi = S.skill(float(v15[("FI", sp)][0][ii_f].mean()), float(cb[("FI", sp)][ii_f].mean())) - S.skill(float(b_d[("FI", sp)][0][ii_f].mean()), float(cb[("FI", sp)][ii_f].mean()))
                dse = S.skill(float(v15[("SE", sp)][0][ii_s].mean()), float(cb[("SE", sp)][ii_s].mean())) - S.skill(float(b_d[("SE", sp)][0][ii_s].mean()), float(cb[("SE", sp)][ii_s].mean()))
                dno = S.skill(float(v15[("NO", sp)][0][ii_n].mean()), float(cb[("NO", sp)][ii_n].mean())) - S.skill(float(b_d[("NO", sp)][0][ii_n].mean()), float(cb[("NO", sp)][ii_n].mean()))
                d_fi.append(dfi); d_se.append(dse); d_no.append(dno); d_bd.append((dfi + dse + dno) / 3.0)
            for tag_s, arr in (("FI", d_fi), ("SE", d_se), ("NO", d_no), ("Board", d_bd)):
                a = np.asarray(arr)
                print(
                    f"  vs {base_nm:8s} [{tag_s:5s}]: mean={a.mean():+.4f} 95%CI=[{np.percentile(a,2.5):+.4f}, {np.percentile(a,97.5):+.4f}] P(>0)={float((a>0).mean()):.3f}",
                    flush=True,
                )
            summary_json[sp][f"vs_{base_nm}"] = {
                "Board_mean": float(np.mean(d_bd)),
                "Board_P_gt0": float((np.asarray(d_bd) > 0).mean()),
                "FI_mean": float(np.mean(d_fi)),
                "SE_mean": float(np.mean(d_se)),
                "NO_mean": float(np.mean(d_no)),
            }

    with open(ROOT / "preds" / "v15_board_eval.json", "w") as f:
        json.dump(summary_json, f, indent=2)


if __name__ == "__main__":
    main()
