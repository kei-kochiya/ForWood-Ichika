"""Unified Pure FOR-wood (`v18_pure` + `stem_v15`) Rebuild, Board Evaluation & Audit CLI.

Reproduces the canonical 100% pure FOR-wood pipeline (zero external/pretrained weights,
0% `.laz` intensity across all `v16`–`v18` modules):
  - `--mode stage2`: Rebuilds all `v15`–`v18` Stage-2 predictors, whorl/stem assemblies,
    and `submissions/sub_v18_pure.zip` from pre-Stage-2 feature/OOF caches.
  - `--mode full`: Prints or executes the complete raw-`.laz` -> `sub_v18_pure.zip`
    end-to-end training/build schedule (`--print-full-order`, `--from-step`, `--keep-temp-caches`).
  - `--mode eval_audit`: Runs `eval_v18` Dual-CV board bootstrap (`eval_board`) and/or
    pre-submission audit (`audit_v18`) without retraining.
  - `--build-only <v6|v8b|v9|v10|v11|v14|v15|v16|v17|v18>`: Runs an individual assembly step.
"""
import os

os.environ["PYTHONWARNINGS"] = "ignore"

import argparse
import itertools
import json
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import laspy
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
PREDS = ROOT / "preds"
LABELS = str(DATA / "train" / "branch_references.csv")
sys.path.insert(0, str(ROOT / "src"))

FI_PLOTS = (1, 2, 3, 4, 6, 7)
SITES = ("center", "edge", "north", "road", "west")
V9_Z0S = np.round(np.arange(0.8, 2.21, 0.2), 2)
V9_SS = (0.10, 0.11, 0.12)
V9_TAUS = np.round(np.arange(0.14, 0.31, 0.01), 2)
V9_FILTERS = {
    "gauss4": lambda x: gaussian_filter1d(x, 4.0),
    "mean11": lambda x: uniform_filter1d(x, 11),
    "mean9": lambda x: uniform_filter1d(x, 9),
    "max11": lambda x: maximum_filter1d(x, 11),
}


def _src_of():
    from core import src_of
    return src_of


# ---------------------------------------------------------------------------
# Heatmap Merge & Canonical Submission Assembly Builders (--build-only)
# ---------------------------------------------------------------------------

def build_v6():
    """Merge pure NO ensemble (`no_pure_ug1` + v1/v2 tabular) with `v5` FI/SE -> `v6_pure`."""
    PREDS.mkdir(parents=True, exist_ok=True)
    src_of = _src_of()
    tabs = ["no_pure_ug1", "no_lgb5", "no_hgb5", "no_lr5", "no_lgb5_v2", "no_lgb4_v2", "no_hgb5_v2"]
    for split in ("train", "test"):
        pfx = "oof" if split == "train" else "test_heat"
        v5 = dict(np.load(PREDS / f"{pfx}_v5.npz"))
        c2_dir = ROOT / "cache2" / split
        no_ms = {m: dict(np.load(PREDS / f"{pfx}_{m}.npz")) for m in tabs}
        out_pure = {}
        for k, hv5 in v5.items():
            if src_of(k) != "NO":
                out_pure[k] = np.asarray(hv5, np.float32)
                continue
            zb = np.load(c2_dir / f"{k}.npz")["zb"]
            tv2 = 0.45 * no_ms["no_lgb5_v2"][k] + 0.15 * no_ms["no_lgb4_v2"][k] + 0.40 * no_ms["no_hgb5_v2"][k]
            t12 = 0.55 * tv2 + 0.35 * (0.5 * no_ms["no_lgb5"][k] + 0.5 * no_ms["no_hgb5"][k]) + 0.10 * no_ms["no_lr5"][k]
            b1 = 0.25 * hv5 + 0.20 * no_ms["no_pure_ug1"][k] + 0.55 * t12
            out_pure[k] = np.where(zb < 0.70, 0.0, b1).astype(np.float32)
        np.savez_compressed(PREDS / f"{pfx}_v6_pure.npz", **out_pure)
        print(f"Saved {pfx}_v6_pure.npz ({len(out_pure)} trees)", flush=True)


def build_v8b():
    """Combine `v5` (FI), `se_v8` (SE), and `v6_pure` (NO) -> `v8b_pure`."""
    PREDS.mkdir(parents=True, exist_ok=True)
    _merge_src_split("v8b_pure", "v5", "se_v8", "v6_pure", check_zb=True, use_all_keys_from_fi=True)


def _lopo_pick(tab: np.ndarray, pid: np.ndarray, n_plots: int):
    out = np.zeros(tab.shape[1], dtype=np.float64)
    picks = []
    for p in range(n_plots):
        tr, te = (pid != p), (pid == p)
        i = int(np.argmax(tab[:, tr].mean(axis=1)))
        out[te] = tab[i, te]
        picks.append(i)
    return out, picks


def build_v9():
    """Select pure NO neural+tabular blend under 5f + 16-plot LOPO -> `{oof,test_heat}_v9_pure.npz`."""
    from core import E, EN as N, S, V, src_of

    PREDS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    G = E.grids()
    g2, fold = G["g2"], G["fold"]
    refs, _, _, _, top = V.setup(LABELS, "v5")
    no_tr = sorted(k for k in g2 if src_of(k) == "NO")
    fk = np.array([fold[k] for k in no_tr])
    tr_plots = sorted({k.split("_")[0] for k in no_tr})
    pid = np.array([tr_plots.index(k.split("_")[0]) for k in no_tr])
    n_plots = len(tr_plots)
    ys = np.concatenate([(np.min(np.abs(g2[k]["zb"][:, None] - refs[k][None, :]), axis=1) <= S.TOL + S.EPS).astype(int) for k in no_tr])

    cset0 = list(itertools.product(N.Z0S, N.SS))
    ct0 = np.array([[S.tree_prf(S.comb(z0, s, top[k]), refs[k])[2] for k in no_tr] for z0, s in cset0])
    cb5_mean = float(V.nested_pick(ct0, fk)[0].mean())
    cbl_mean = float(_lopo_pick(ct0, pid, n_plots)[0].mean())

    def _eval_cand(hd, filt_names=("gauss4", "mean11", "mean9")):
        ps = np.concatenate([hd[k] for k in no_tr])
        auc = float(roc_auc_score(ys, ps))
        ap = float(average_precision_score(ys, ps))
        cset = list(itertools.product(V9_Z0S, V9_SS, V9_TAUS))
        res = {}
        for fnm in filt_names:
            fn = V9_FILTERS[fnm]
            hf = {k: fn(hd[k]) for k in no_tr}
            ctab = np.array([[S.tree_prf(N.fcomb(hf[k], g2[k]["zb"], c[0], c[1], top[k], c[2]), refs[k])[2] for k in no_tr] for c in cset])
            n5, _ = V.nested_pick(ctab, fk)
            nl, _ = _lopo_pick(ctab, pid, n_plots)
            sk5, skl = float(S.skill(n5.mean(), cb5_mean)), float(S.skill(nl.mean(), cbl_mean))
            best_c = cset[int(np.argmax(ctab.mean(axis=1)))]
            nP = float(np.mean([len(N.fcomb(hf[k], g2[k]["zb"], best_c[0], best_c[1], top[k], best_c[2])) for k in no_tr]))
            res[fnm] = dict(sk5=sk5, f1_5=float(n5.mean()), skl=skl, f1_l=float(nl.mean()), best=best_c, nP=nP, diff=abs(sk5 - skl))
        return auc, ap, res

    def _make_nn(m_dict, ids, zb_map, kind):
        out = {}
        for k in ids:
            if kind == "nn_base":
                v = 0.50 * m_dict["v4_clean"][k] + 0.35 * m_dict["no_pure_ug1"][k] + 0.15 * m_dict["no_box5_ug2"][k]
            elif kind == "nn_cn":
                v = 0.40 * m_dict["v4_clean"][k] + 0.25 * m_dict["no_pure_ug1"][k] + 0.10 * m_dict["no_box5_ug2"][k] + 0.25 * m_dict["no_pure_cn1"][k]
            elif kind == "nn_ray":
                v = 0.40 * m_dict["v4_clean"][k] + 0.25 * m_dict["no_pure_ug1"][k] + 0.10 * m_dict["no_box5_ug2"][k] + 0.25 * m_dict["no_ray_u1"][k]
            else:
                v = 0.35 * m_dict["v4_clean"][k] + 0.20 * m_dict["no_pure_ug1"][k] + 0.10 * m_dict["no_box5_ug2"][k] + 0.175 * m_dict["no_pure_cn1"][k] + 0.175 * m_dict["no_ray_u1"][k]
            out[k] = np.where(zb_map[k] < 0.70, 0.0, v).astype(np.float32)
        return out

    def _make_tab(m_dict, ids, zb_map):
        out = {}
        for k in ids:
            tv2 = 0.40 * m_dict["no_lgb5_v2"][k] + 0.15 * m_dict["no_lgb4_v2"][k] + 0.35 * m_dict["no_hgb5_v2"][k] + 0.10 * m_dict["no_mlp5_v2"][k]
            t1 = 0.40 * m_dict["no_lgb5"][k] + 0.35 * m_dict["no_hgb5"][k] + 0.15 * m_dict["no_et5"][k] + 0.10 * m_dict["no_lr5"][k]
            out[k] = np.where(zb_map[k] < 0.70, 0.0, 0.55 * tv2 + 0.45 * t1).astype(np.float32)
        return out

    model_tags = [
        "v4_clean", "no_pure_ug1", "no_box5_ug2", "no_pure_cn1", "no_ray_u1",
        "no_lgb5_v2", "no_lgb4_v2", "no_hgb5_v2", "no_mlp5_v2",
        "no_lgb5", "no_hgb5", "no_et5", "no_lr5", "v8b_pure",
    ]
    tr_m = {t: dict(np.load(PREDS / f"oof_{t}.npz")) for t in model_tags}
    zb_tr = {k: g2[k]["zb"] for k in no_tr}
    tab_tr = _make_tab(tr_m, no_tr, zb_tr)

    best_nn_kind, best_nn_sc = None, -1e9
    for kind in ("nn_base", "nn_cn", "nn_ray", "nn_all5"):
        hd = _make_nn(tr_m, no_tr, zb_tr, kind)
        auc, ap, res = _eval_cand(hd, ("gauss4", "mean11"))
        sc = max(0.5 * (res[f]["sk5"] + res[f]["skl"]) for f in ("gauss4", "mean11")) + 0.15 * auc
        print(f"  {kind:10s} | AUC {auc:.4f} AP {ap:.4f} | g4 5f={res['gauss4']['sk5']:+.4f} LOPO={res['gauss4']['skl']:+.4f}", flush=True)
        if sc > best_nn_sc:
            best_nn_sc, best_nn_kind = sc, kind

    pure_picks = []
    for nk in ([best_nn_kind] if best_nn_kind == "nn_base" else ["nn_base", best_nn_kind]):
        nn_tr = _make_nn(tr_m, no_tr, zb_tr, nk)
        for w_nn in (0.40, 0.45, 0.50):
            hd_pure = {k: (w_nn * nn_tr[k] + (1.0 - w_nn) * tab_tr[k]).astype(np.float32) for k in no_tr}
            auc, ap, res = _eval_cand(hd_pure)
            for fnm in ("gauss4", "mean11", "mean9"):
                r = res[fnm]
                cons_ok = r["diff"] <= 0.005
                score_key = (1 if cons_ok else 0, min(r["sk5"], r["skl"]), 0.5 * (r["sk5"] + r["skl"]))
                pure_picks.append((score_key, nk, w_nn, fnm, auc, ap, r))

    pure_picks.sort(key=lambda x: x[0], reverse=True)
    _, pk_nk, pk_wnn, pk_filt, pk_auc, pk_ap, pk_r = pure_picks[0]
    print(f">>> WINNING v9_pure NO: {pk_nk} w_nn={pk_wnn:.2f} filt={pk_filt} | 5f {pk_r['sk5']:+.4f} LOPO {pk_r['skl']:+.4f} (AUC {pk_auc:.4f}, AP {pk_ap:.4f})", flush=True)
    if not (pk_r["sk5"] > 0.1343 and pk_r["skl"] > 0.1308):
        print(f"[WARN] v9_pure NO did not exceed legacy reference (+0.1343 / +0.1308): {pk_r}", flush=True)

    load_tags = [t for t in model_tags if t != "v8b_pure"]
    for split in ("train", "test"):
        pfx = "oof" if split == "train" else "test_heat"
        c2_dir = ROOT / "cache2" / split
        base_v8b = dict(np.load(PREDS / f"{pfx}_v8b_pure.npz"))
        m_sp = {t: dict(np.load(PREDS / f"{pfx}_{t}.npz")) for t in load_tags}
        no_ids = sorted(k for k in base_v8b if src_of(k) == "NO")
        zb_sp = {k: np.load(c2_dir / f"{k}.npz")["zb"] for k in no_ids}
        tab_sp = _make_tab(m_sp, no_ids, zb_sp)
        nn_sp = _make_nn(m_sp, no_ids, zb_sp, pk_nk)
        out_pure = {}
        for k in sorted(base_v8b):
            if src_of(k) != "NO":
                out_pure[k] = np.asarray(base_v8b[k], np.float32)
            else:
                hp = (pk_wnn * nn_sp[k] + (1.0 - pk_wnn) * tab_sp[k]).astype(np.float32)
                out_pure[k] = np.where(zb_sp[k] < 0.70, 0.0, hp).astype(np.float32)
        np.savez_compressed(PREDS / f"{pfx}_v9_pure.npz", **out_pure)
        print(f"Saved {pfx}_v9_pure.npz ({len(out_pure)} trees)", flush=True)
    print(f"build_v9 done in {time.time() - t0:.1f}s | best_pure_filt={pk_filt}", flush=True)


def _merge_src_split(out_tag: str, fi_tag: str, se_tag: str, no_tag: str, check_zb: bool = True, use_all_keys_from_fi: bool = False):
    PREDS.mkdir(parents=True, exist_ok=True)
    src_of = _src_of()
    for split in ("train", "test"):
        pfx = "oof" if split == "train" else "test_heat"
        fi = dict(np.load(PREDS / f"{pfx}_{fi_tag}.npz"))
        se = dict(np.load(PREDS / f"{pfx}_{se_tag}.npz"))
        no = dict(np.load(PREDS / f"{pfx}_{no_tag}.npz"))
        keys = sorted(fi) if use_all_keys_from_fi else sorted(list(fi) + list(se) + list(no))
        c2_dir = ROOT / "cache2" / split
        out = {}
        for k in keys:
            s = src_of(k)
            h = np.asarray((fi if s == "FI" else se if s == "SE" else no)[k], np.float32)
            if check_zb:
                zb = np.load(c2_dir / f"{k}.npz")["zb"]
                assert len(h) == len(zb), f"Length mismatch on {k}: {len(h)} vs {len(zb)}"
            assert not np.any(np.isnan(h)), f"NaN detected on {k}"
            out[k] = h
        out_p = PREDS / f"{pfx}_{out_tag}.npz"
        np.savez_compressed(out_p, **out)
        print(f"Saved {out_p} ({len(out)} trees)", flush=True)


def build_v10():
    _merge_src_split("v10_pure", "fi_v10", "se_v10", "no_v10_pure", check_zb=True)


def build_v11():
    _merge_src_split("v11_pure", "fi_v11", "se_v11", "no_v11_pure", check_zb=True)


def build_v14():
    _merge_src_split("v14_pure", "fi_v14", "se_v14", "no_v11_pure", check_zb=False)


def _merge_npz(out_path: Path, paths: list[Path], expected_n: int):
    merged = {}
    for p in paths:
        d = np.load(p)
        for k in d.files:
            v = np.asarray(d[k], dtype=np.float32)
            assert np.all(np.isfinite(v)), f"Non-finite values in {p.name}/{k}"
            merged[k] = v
    assert len(merged) == expected_n, f"{out_path.name}: got {len(merged)} trees, expected {expected_n}"
    np.savez_compressed(out_path, **merged)
    print(f"Saved {out_path} ({len(merged)} trees)", flush=True)


def _assemble_canonical(tag: str, fi_v: str, se_v: str, no_v: str, no_grp_tag: str = "", meta_files: tuple[str, ...] = ()):
    PREDS.mkdir(parents=True, exist_ok=True)
    src_of = _src_of()
    test_ids = sorted(p.stem for p in (DATA / "test" / "laz").glob("*.laz"))
    assert len(test_ids) == 64, f"Expected 64 test laz files, found {len(test_ids)}"

    parts = []
    for p in (PREDS / f"whorls_fi_{fi_v}.csv", PREDS / f"whorls_se_{se_v}.csv", PREDS / f"whorls_no_{no_v}.csv"):
        df = pd.read_csv(p)
        df["TreeID"] = df["TreeID"].astype(str)
        parts.append(df)
    all_df = pd.concat(parts, ignore_index=True)
    all_df = all_df.sort_values(["TreeID", "Z"], kind="mergesort").reset_index(drop=True)
    all_df["whorl_number"] = all_df.groupby("TreeID").cumcount() + 1

    got_ids = set(all_df["TreeID"].unique())
    missing = set(test_ids) - got_ids
    assert not missing, f"Missing test trees in whorls_{tag}.csv: {missing}"
    assert not all_df.isna().any().any(), f"NaNs found in whorls_{tag}.csv"

    out_csv = PREDS / f"whorls_{tag}.csv"
    all_df[["TreeID", "Z", "whorl_number"]].to_csv(out_csv, index=False)
    all_df["src"] = all_df["TreeID"].map(src_of)
    counts = {s: int((all_df["src"] == s).sum()) for s in ("FI", "SE", "NO")}
    print(f"Saved {out_csv} ({len(all_df)} whorls across {len(got_ids)}/64 trees | FI={counts['FI']} SE={counts['SE']} NO={counts['NO']})", flush=True)

    no_g = no_grp_tag or f"no_{no_v}"
    _merge_npz(PREDS / f"oof_{tag}.npz", [PREDS / f"oof_fi_{fi_v}.npz", PREDS / f"oof_se_{se_v}.npz", PREDS / f"oof_no_{no_v}.npz"], 189)
    _merge_npz(PREDS / f"oof_{tag}_grp.npz", [PREDS / f"oof_fi_{fi_v}_grp.npz", PREDS / f"oof_se_{se_v}_grp.npz", PREDS / f"oof_{no_g}.npz"], 189)
    _merge_npz(PREDS / f"test_heat_{tag}.npz", [PREDS / f"test_heat_fi_{fi_v}.npz", PREDS / f"test_heat_se_{se_v}.npz", PREDS / f"test_heat_no_{no_v}.npz"], 64)

    for nm in meta_files:
        mp = PREDS / nm
        if mp.exists():
            print(f"{nm}: {json.loads(mp.read_text())}", flush=True)


def build_v15():
    _assemble_canonical("v15_pure", "v15", "v15", "v15", "no_v15", ("v15_whorl_meta.json", "v15_no_meta.json"))


def build_v16():
    _assemble_canonical("v16_pure", "v16", "v16", "v15", "no_v15", ("v16_whorl_meta.json",))


def build_v17():
    _assemble_canonical("v17_pure", "v17", "v17", "v15", "no_v15", ("v17_whorl_meta.json",))


def build_v18():
    _assemble_canonical("v18_pure", "v18", "v18", "v18", "no_v18_lopo", ("v18_whorl_meta.json", "no_v18_meta.json"))


BUILDERS = {
    "v6": build_v6, "v8b": build_v8b, "v9": build_v9,
    "v10": build_v10, "v11": build_v11, "v14": build_v14,
    "v15": build_v15, "v16": build_v16, "v17": build_v17, "v18": build_v18,
}


# ---------------------------------------------------------------------------
# Dual-CV Board Evaluation & 2000-Rep Paired Bootstrap (v18_pure)
# ---------------------------------------------------------------------------

def _nested_prf_hm(hm_d, ks, zb_map, top, refs, gvec):
    from core import F2 as Fv2, S, V
    from tls_refiner import PR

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
        npv[m], nrv[m] = pt[pks[fi], m], rt[pks[fi], m]
    return nf, npv, nrv


def _eval_no_fcomb(hm_oof_d, ks, g2, refs, top, gvec, filt_nm, z0s, ss, taus):
    from core import S
    from no_v15_v18 import N15 as NV15
    from tls_refiner import PR

    sfn = NV15.SMOOTHERS.get(filt_nm, lambda x: gaussian_filter1d(x, 4.0))
    hf = {k: sfn(hm_oof_d[k]) for k in ks}
    combos = list(itertools.product(z0s, ss, taus))
    ft = np.empty((len(combos), len(ks)), dtype=np.float64)
    pt = np.empty_like(ft)
    rt = np.empty_like(ft)
    for ci, (z0, s, tau0) in enumerate(combos):
        for ki, k in enumerate(ks):
            pr = NV15.snap_adap_fcomb(hf[k], hf[k], g2[k]["zb"], z0, s, top[k], tau0, slope_tau=0.0, snap_max=0.0)
            p, r, f1 = S.tree_prf(pr, refs[k])
            pt[ci, ki], rt[ci, ki], ft[ci, ki] = p, r, f1
    nf, pks = PR.nested_pick_any(ft, gvec)
    npv = np.empty(len(ks), dtype=np.float64)
    nrv = np.empty(len(ks), dtype=np.float64)
    for fi, gval in enumerate(sorted(set(gvec.tolist()))):
        m = gvec == gval
        npv[m], nrv[m] = pt[pks[fi], m], rt[pks[fi], m]
    return nf, npv, nrv


def eval_board():
    """Run Board-style Dual-CV comparison & 2000-rep paired bootstrap (`preds/v18_board_eval.json`)."""
    from core import E, EN, S, V, src_of
    from no_legacy_base import NM
    from tls_refiner import PR

    PREDS.mkdir(parents=True, exist_ok=True)
    G = E.grids()
    g2, fold = G["g2"], G["fold"]
    b = pd.read_csv(LABELS)
    b["TreeID"] = b["TreeID"].astype(str)
    refs = {k: np.sort(g.Z.values) for k, g in b.groupby("TreeID")}
    top = {k: float(g2[k]["zb"][-1]) for k in g2}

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

    def _comb_per_tree(ks, gvec, z0s, ss):
        combos = list(itertools.product(z0s, ss))
        ct = np.array([[S.tree_prf(S.comb(z0, s, top[k]), refs[k])[2] for k in ks] for z0, s in combos])
        return PR.nested_pick_any(ct, gvec)[0]

    cb = {
        ("FI", "5f"): _comb_per_tree(fi_ks, fk_fi, V.Z0S, V.SS),
        ("FI", "grp"): _comb_per_tree(fi_ks, pl_fi, V.Z0S, V.SS),
        ("SE", "5f"): _comb_per_tree(se_ks, fk_se, V.Z0S, V.SS),
        ("SE", "grp"): _comb_per_tree(se_ks, si_se, V.Z0S, V.SS),
        ("NO", "5f"): _comb_per_tree(no_ks, fk_no, EN.Z0S, EN.SS),
        ("NO", "grp"): _comb_per_tree(no_ks, pl_no, EN.Z0S, EN.SS),
    }

    o_no10 = dict(np.load(PREDS / "oof_no_v10_pure.npz"))
    no10_5 = _eval_no_fcomb(o_no10, no_ks, g2, refs, top, fk_no, "gauss4", NM.Z0S, NM.SS, NM.TAUS)
    no10_g = _eval_no_fcomb(o_no10, no_ks, g2, refs, top, pl_no, "gauss4", NM.Z0S, NM.SS, NM.TAUS)

    def _has(*names):
        return all((PREDS / nm).exists() for nm in names)

    rows_d = {}
    if _has("oof_fi_v10.npz", "oof_se_v8.npz"):
        o_fi10 = dict(np.load(PREDS / "oof_fi_v10.npz"))
        o_se8 = dict(np.load(PREDS / "oof_se_v8.npz"))
        rows_d["v11_pure"] = {
            ("FI", "5f"): _nested_prf_hm(o_fi10, fi_ks, zb_map, top, refs, fk_fi),
            ("FI", "grp"): _nested_prf_hm(o_fi10, fi_ks, zb_map, top, refs, pl_fi),
            ("SE", "5f"): _nested_prf_hm(o_se8, se_ks, zb_map, top, refs, fk_se),
            ("SE", "grp"): _nested_prf_hm(o_se8, se_ks, zb_map, top, refs, si_se),
            ("NO", "5f"): no10_5, ("NO", "grp"): no10_g,
        }
    else:
        print("[SKIP] eval row v11_pure (missing oof_fi_v10 / oof_se_v8)", flush=True)

    if _has("oof_fi_v14.npz", "oof_fi_v14_grp.npz", "oof_se_v14.npz", "oof_se_v14_grp.npz"):
        o_fi14, o_fi14_g = dict(np.load(PREDS / "oof_fi_v14.npz")), dict(np.load(PREDS / "oof_fi_v14_grp.npz"))
        o_se14, o_se14_g = dict(np.load(PREDS / "oof_se_v14.npz")), dict(np.load(PREDS / "oof_se_v14_grp.npz"))
        rows_d["v14_pure"] = {
            ("FI", "5f"): _nested_prf_hm(o_fi14, fi_ks, zb_map, top, refs, fk_fi),
            ("FI", "grp"): _nested_prf_hm(o_fi14_g, fi_ks, zb_map, top, refs, pl_fi),
            ("SE", "5f"): _nested_prf_hm(o_se14, se_ks, zb_map, top, refs, fk_se),
            ("SE", "grp"): _nested_prf_hm(o_se14_g, se_ks, zb_map, top, refs, si_se),
            ("NO", "5f"): no10_5, ("NO", "grp"): no10_g,
        }
    else:
        print("[SKIP] eval row v14_pure (missing oof_{fi,se}_v14*)", flush=True)

    for nm_v, f_fi, f_se in (
        ("v15_pure", "oof_eval_fi_v15.npz", "oof_eval_se_v15.npz"),
        ("v16_pure", "oof_eval_fi_v16.npz", "oof_eval_se_v16.npz"),
        ("v17_pure", "oof_eval_fi_v17.npz", "oof_eval_se_v17.npz"),
    ):
        if _has(f_fi, f_se):
            ef, es = np.load(PREDS / f_fi), np.load(PREDS / f_se)
            rows_d[nm_v] = {
                ("FI", "5f"): (ef["f1_5f"], ef["p_5f"], ef["r_5f"]),
                ("FI", "grp"): (ef["f1_grp"], ef["p_grp"], ef["r_grp"]),
                ("SE", "5f"): (es["f1_5f"], es["p_5f"], es["r_5f"]),
                ("SE", "grp"): (es["f1_grp"], es["p_grp"], es["r_grp"]),
                ("NO", "5f"): no10_5, ("NO", "grp"): no10_g,
            }
        else:
            print(f"[SKIP] eval row {nm_v} (missing {f_fi} / {f_se})", flush=True)

    if "v16_pure" in rows_d and "v17_pure" in rows_d:
        rows_d["v17_ext"] = {
            ("FI", "5f"): rows_d["v17_pure"][("FI", "5f")], ("FI", "grp"): rows_d["v17_pure"][("FI", "grp")],
            ("SE", "5f"): rows_d["v16_pure"][("SE", "5f")], ("SE", "grp"): rows_d["v16_pure"][("SE", "grp")],
            ("NO", "5f"): no10_5, ("NO", "grp"): no10_g,
        }
    else:
        print("[SKIP] eval row v17_ext (requires both v16_pure & v17_pure)", flush=True)

    ev_fi18 = np.load(PREDS / "oof_eval_fi_v18.npz")
    ev_se18 = np.load(PREDS / "oof_eval_se_v18.npz")
    ev_no18 = np.load(PREDS / "oof_eval_no_v18.npz")
    v18 = {
        ("FI", "5f"): (ev_fi18["f1_5f"], ev_fi18["p_5f"], ev_fi18["r_5f"]),
        ("FI", "grp"): (ev_fi18["f1_grp"], ev_fi18["p_grp"], ev_fi18["r_grp"]),
        ("SE", "5f"): (ev_se18["f1_5f"], ev_se18["p_5f"], ev_se18["r_5f"]),
        ("SE", "grp"): (ev_se18["f1_grp"], ev_se18["p_grp"], ev_se18["r_grp"]),
        ("NO", "5f"): (ev_no18["f1_5f"], ev_no18["p_5f"], ev_no18["r_5f"]) if int(ev_no18["adopted"][0]) else no10_5,
        ("NO", "grp"): (ev_no18["f1_grp"], ev_no18["p_grp"], ev_no18["r_grp"]) if int(ev_no18["adopted"][0]) else no10_g,
    }
    rows_d["v18_pure"] = v18

    order = [nm for nm in ("v11_pure", "v14_pure", "v15_pure", "v16_pure", "v17_pure", "v17_ext", "v18_pure") if nm in rows_d]
    summary_json = {"metrics": {}}
    for sp in ("5f", "grp"):
        summary_json["metrics"][sp] = {}
        print(f"\n=== Whorl Board Comparison ({sp}) ===", flush=True)
        for nm_m in order:
            m_d = rows_d[nm_m]
            sk_s = {s: S.skill(float(m_d[(s, sp)][0].mean()), float(cb[(s, sp)].mean())) for s in ("FI", "SE", "NO")}
            board = float(np.mean([sk_s[s] for s in ("FI", "SE", "NO")]))
            p_mean = float(np.mean([m_d[(s, sp)][1].mean() for s in ("FI", "SE", "NO")]))
            r_mean = float(np.mean([m_d[(s, sp)][2].mean() for s in ("FI", "SE", "NO")]))
            print(
                f"  {nm_m:10s}: Board={board:+.4f} | FI={sk_s['FI']:+.4f} (P={m_d[('FI',sp)][1].mean():.3f},R={m_d[('FI',sp)][2].mean():.3f}) "
                f"| SE={sk_s['SE']:+.4f} (P={m_d[('SE',sp)][1].mean():.3f},R={m_d[('SE',sp)][2].mean():.3f}) "
                f"| NO={sk_s['NO']:+.4f} (P={m_d[('NO',sp)][1].mean():.3f},R={m_d[('NO',sp)][2].mean():.3f})",
                flush=True,
            )
            summary_json["metrics"][sp][nm_m] = dict(Board=board, FI=sk_s["FI"], SE=sk_s["SE"], NO=sk_s["NO"], P_avg=p_mean, R_avg=r_mean)

    rng = np.random.default_rng(12345)
    n_rep = 2000
    idx_fi = [rng.integers(0, len(fi_ks), len(fi_ks)) for _ in range(n_rep)]
    idx_se = [rng.integers(0, len(se_ks), len(se_ks)) for _ in range(n_rep)]
    idx_no = [rng.integers(0, len(no_ks), len(no_ks)) for _ in range(n_rep)]

    for sp in ("5f", "grp"):
        summary_json[sp] = {}
        print(f"\n=== 2000-Rep Paired Bootstrap ({sp}: v18_pure - baseline) ===", flush=True)
        for base_nm in ("v17_pure", "v17_ext", "v16_pure", "v14_pure", "v11_pure"):
            if base_nm not in rows_d:
                continue
            b_d = rows_d[base_nm]
            d_fi, d_se, d_no, d_bd = [], [], [], []
            for ii_f, ii_s, ii_n in zip(idx_fi, idx_se, idx_no):
                dfi = S.skill(float(v18[("FI", sp)][0][ii_f].mean()), float(cb[("FI", sp)][ii_f].mean())) - S.skill(float(b_d[("FI", sp)][0][ii_f].mean()), float(cb[("FI", sp)][ii_f].mean()))
                dse = S.skill(float(v18[("SE", sp)][0][ii_s].mean()), float(cb[("SE", sp)][ii_s].mean())) - S.skill(float(b_d[("SE", sp)][0][ii_s].mean()), float(cb[("SE", sp)][ii_s].mean()))
                dno = S.skill(float(v18[("NO", sp)][0][ii_n].mean()), float(cb[("NO", sp)][ii_n].mean())) - S.skill(float(b_d[("NO", sp)][0][ii_n].mean()), float(cb[("NO", sp)][ii_n].mean()))
                d_fi.append(dfi); d_se.append(dse); d_no.append(dno); d_bd.append((dfi + dse + dno) / 3.0)
            for tag_s, arr in (("FI", d_fi), ("SE", d_se), ("NO", d_no), ("Board", d_bd)):
                a = np.asarray(arr)
                print(f"  vs {base_nm:8s} [{tag_s:5s}]: mean={a.mean():+.4f} 95%CI=[{np.percentile(a,2.5):+.4f}, {np.percentile(a,97.5):+.4f}] P(>0)={float((a>0).mean()):.3f}", flush=True)
            summary_json[sp][f"vs_{base_nm}"] = {
                "Board_mean": float(np.mean(d_bd)),
                "Board_ci95": [float(np.percentile(d_bd, 2.5)), float(np.percentile(d_bd, 97.5))],
                "Board_P_gt0": float((np.asarray(d_bd) > 0).mean()),
                "FI_mean": float(np.mean(d_fi)), "FI_P_gt0": float((np.asarray(d_fi) > 0).mean()),
                "SE_mean": float(np.mean(d_se)), "SE_P_gt0": float((np.asarray(d_se) > 0).mean()),
                "NO_mean": float(np.mean(d_no)), "NO_P_gt0": float((np.asarray(d_no) > 0).mean()),
            }

    out_json = PREDS / "v18_board_eval.json"
    out_json.write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json}", flush=True)


# ---------------------------------------------------------------------------
# Pre-Submission Audit (sub_v18_pure.zip + 64/64 LAZ + 0% v16-v18 Intensity)
# ---------------------------------------------------------------------------

def audit_v18(keep_temp_caches: bool = False):
    """Verify submission schema, 64/64 LAZ Z-bounds/monotonicity, watch trees, 0% intensity, and disk size."""
    from core import src_of, verify_zip

    zip18 = ROOT / "submissions" / "sub_v18_pure.zip"
    verify_zip(zip18)

    def _read_zip(zp: Path):
        with zipfile.ZipFile(zp, "r") as zf:
            w = pd.read_csv(zf.open("branch_references.csv"))
            s = pd.read_csv(zf.open("stem_references.csv"))
        w["TreeID"] = w["TreeID"].astype(str)
        s["TreeID"] = s["TreeID"].astype(str)
        return w, s

    w18, s18 = _read_zip(zip18)
    zip17 = ROOT / "submissions" / "sub_v17_pure.zip"
    zip17e = ROOT / "submissions" / "sub_v17_ext.zip"
    w17 = _read_zip(zip17)[0] if zip17.exists() else None
    w17e = _read_zip(zip17e)[0] if zip17e.exists() else None

    laz_files = sorted((DATA / "test" / "laz").glob("*.laz"))
    assert len(laz_files) == 64, f"Expected 64 test laz files, found {len(laz_files)}"
    for lf in laz_files:
        tid = lf.stem
        las = laspy.read(str(lf))
        z_las = np.asarray(las.z, dtype=np.float64)
        z_min, z_max = float(z_las.min()), float(z_las.max())
        sg = s18[s18["TreeID"] == tid].sort_values("Z")
        zz = sg["Z"].values.astype(np.float64)
        dd = sg["D"].values.astype(np.float64)
        assert zz.min() <= min(-2.0, z_min) + 1e-6, f"{tid}: stem Z min {zz.min()} > {min(-2.0, z_min)}"
        assert zz.max() >= z_max - 1e-6, f"{tid}: stem Z max {zz.max()} < {z_max}"
        assert np.all(np.isfinite(dd)) and np.all(dd > 0) and np.all(np.diff(dd) <= 1e-6), f"{tid}: invalid stem curve"
        wz = w18[w18["TreeID"] == tid]["Z"].values.astype(np.float64)
        assert len(wz) >= 1 and np.all(wz >= 0.0) and np.all(wz <= z_max + 0.10), f"{tid}: out-of-range whorl Z"
    print("64/64 LAZ Z-bound & monotonic stem audit PASSED!", flush=True)

    for tag, df in [(t, d) for t, d in (("v17_pure", w17), ("v17_ext", w17e), ("v18_pure", w18)) if d is not None]:
        c = {s: int((df["TreeID"].map(src_of) == s).sum()) for s in ("FI", "SE", "NO")}
        print(f"  {tag:10s}: total={len(df):4d} | FI={c['FI']:4d} SE={c['SE']:3d} NO={c['NO']:3d}", flush=True)

    watch = ("226", "228", "223", "230", "317", "626", "west_008", "edge_006", "plot23_tree10", "plot21_tree2", "plot11_tree16")
    print("\n=== Watch-Tree Check (v18_pure) ===", flush=True)
    for tid in watch:
        z18 = np.sort(w18[w18["TreeID"] == tid]["Z"].values)
        z17 = np.sort(w17[w17["TreeID"] == tid]["Z"].values) if w17 is not None else None
        z17e = np.sort(w17e[w17e["TreeID"] == tid]["Z"].values) if w17e is not None else None
        cnt_s = f"{len(z17)}/{len(z17e)}->{len(z18)}" if (z17 is not None and z17e is not None) else f"{len(z18)}"
        ex = ""
        if tid == "west_008":
            ex = f" | >16m: {int((z18 > 16).sum())}"
        elif tid == "edge_006":
            ex = f" | >8.8m: {int((z18 > 8.8).sum())}"
        elif tid.startswith("plot"):
            ex = f" | top5m: {int((z18 > z18.max() - 5).sum())}"
        print(f"  {tid:15s}: n={cnt_s:11s}{ex} | tail18={np.round(z18[-5:], 3).tolist()}", flush=True)

    pat = re.compile(r"las\.inten" + r"sity|inten" + r"sity\[")
    v16_18_mods = (
        "prep_geo_v18.py", "train_pset3d.py", "train_attach3d.py", "train_mv2d_v5_v7.py",
        "train_whorl_1d_tls.py", "train_cyl3d.py", "no_v15_v18.py", "tls_v16_v17.py",
        "tls_v18.py", "stem_v12_v13.py", "stem_v14_v15.py", "prep_mv_cyl.py", "rebuild.py",
    )
    bad_int = []
    for fn in v16_18_mods:
        p = ROOT / "src" / fn
        if p.exists():
            for i, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                if pat.search(line) and not line.strip().startswith("#"):
                    bad_int.append(f"{fn}:{i}: {line.strip()}")
    assert not bad_int, f"Intensity access detected in v16-v18 module(s): {bad_int}"
    print(f"0% .laz intensity code audit PASSED across all {len(v16_18_mods)} v16-v18 modules!", flush=True)

    if not keep_temp_caches:
        for tmp in ("cache_pset_v18", "cache_cyl_v18", "cache_mv_v18"):
            assert not (ROOT / tmp).exists(), f"Temporary cache {tmp} still exists!"
        for leg in ("cache_mv2d", "cache_mv2d_geo", "cache_mv2d_v3", "cache_mv2d_v4", "cache_cyl3d", "cache_attach3d"):
            if (ROOT / leg).exists():
                print(f"[WARN] Legacy temporary cache {leg} still exists on disk", flush=True)

    tot_gb = sum(f.stat().st_size for f in ROOT.rglob("*") if f.is_file()) / (1024 ** 3)
    print(f"Workspace disk usage: {tot_gb:.3f} GB (< 11.5 GB)", flush=True)
    assert tot_gb < 11.5, f"Workspace exceeds 11.5 GB: {tot_gb:.3f} GB"

    if (ROOT / ".git").exists():
        tracked_subs = subprocess.check_output(["git", "ls-files", "submissions"], cwd=ROOT, text=True).strip()
        assert not tracked_subs, f"Tracked submission files found in git: {tracked_subs}"
        print("git ls-files submissions is empty: PASSED!", flush=True)


# ---------------------------------------------------------------------------
# Stage-2 Runner & Full Raw-to-Zip End-to-End Schedule
# ---------------------------------------------------------------------------

def run_stage2(eval_flag: bool, audit_flag: bool, keep_temp: bool):
    """Run all v15-v18 Stage-2 meta-models, assemblies, stem models, and packaging in order."""
    import core
    import no_v15_v18
    import stem_v12_v13
    import stem_v14_v15
    import tls_v16_v17
    import tls_v18

    t0 = time.time()
    sys.argv = [sys.argv[0]]
    steps = [
        ("no_v15", no_v15_v18.main_v15),
        ("build_v15", build_v15),
        ("stem_v12", lambda: stem_v12_v13.main_v12("v12", "v15_pure")),
        ("tls_v16", tls_v16_v17.main_v16),
        ("build_v16", build_v16),
        ("stem_v13", lambda: stem_v12_v13.main_v13("v13", "v16_pure")),
        ("tls_v17", tls_v16_v17.main_v17),
        ("build_v17", build_v17),
        ("stem_v14", lambda: stem_v14_v15.main_v14("v14", "v17_pure")),
        ("no_v18", no_v15_v18.main_v18),
        ("tls_v18", tls_v18.main),
        ("build_v18", build_v18),
        ("stem_v15", lambda: stem_v14_v15.main_v15("v15", "v18_pure")),
        ("package_v18", lambda: core.package_submission("v18_pure", "v15", "sub_v18_pure")),
    ]
    for idx, (nm, fn) in enumerate(steps, 1):
        ts = time.time()
        print(f"\n>>> [Stage-2 {idx}/{len(steps)}] {nm}", flush=True)
        fn()
        print(f"<<< [Stage-2 {idx}/{len(steps)}] {nm} finished in {time.time() - ts:.1f}s", flush=True)

    if eval_flag:
        print("\n>>> [Stage-2 Eval] eval_board", flush=True)
        eval_board()
    if audit_flag:
        print("\n>>> [Stage-2 Audit] audit_v18", flush=True)
        audit_v18(keep_temp_caches=keep_temp)
    print(f"\n=== Stage-2 COMPLETE in {time.time() - t0:.1f}s ===", flush=True)


def _cnn1d_steps(pfx: str, extra: list[str]) -> list[tuple[str, str, list[str]]]:
    return [
        (f"{pfx}_cv", "cmd", ["src/train_whorl_1d_base.py", "--stage", "cnn", "cv", *extra]),
        (f"{pfx}_fit", "cmd", ["src/train_whorl_1d_base.py", "--stage", "cnn", "fit", *extra]),
    ]


def _dual_cv_pair(name: str, mod: str, stage: str, tag: str, base_args: list[str], extra_5f: list[str] = (), extra_grp: list[str] = ()) -> list[tuple[str, str, list[str]]]:
    return [
        (f"{name}_5f", "cmd", [f"src/{mod}.py", "--stage", stage, "cv", "--split", "5f", "--save-test", "--tag", tag, *base_args, *extra_5f]),
        (f"{name}_grp", "cmd", [f"src/{mod}.py", "--stage", stage, "cv", "--split", "grp", "--tag", tag, *base_args, *extra_grp]),
    ]


FULL_STEPS: list[tuple[str, str, object]] = [
    # --- Base Caches & Stem Trackers ---
    ("prep_cache1", "cmd", ["src/prep_caches.py", "--stage", "prep1", "all"]),
    ("prep_cache2", "cmd", ["src/prep_caches.py", "--stage", "prep2", "all"]),
    ("prep_cache6", "cmd", ["src/prep_caches.py", "--stage", "prep6", "all"]),
    ("prep_no", "cmd", ["src/prep_caches.py", "--stage", "no", "all"]),
    ("extract_sec1", "cmd", ["src/stem_extract.py", "--stage", "sec1", "all"]),
    ("extract_sec2", "cmd", ["src/stem_extract.py", "--stage", "sec2", "all"]),
    ("extract_no_c4", "cmd", ["src/stem_extract.py", "--stage", "c4", "all"]),
    ("extract_no_v3", "cmd", ["src/stem_extract.py", "--stage", "no3", "all"]),
    ("stem_tracker_v2", "cmd", ["src/stem_trackers.py", "--stage", "v2", "all"]),
    ("prep_rc6", "cmd", ["src/prep_caches.py", "--stage", "rc6", "all"]),
    ("stem_tracker_v3", "cmd", ["src/stem_trackers.py", "--stage", "v3", "all"]),
    ("extract_sway", "cmd", ["src/stem_extract.py", "--stage", "sway", "all"]),

    # --- v4_clean & v5 Base 1D Whorl Ensemble ---
    *_cnn1d_steps("n1", ["--cache", "cache", "--arch", "cnn", "--epochs", "100", "--seeds", "3", "--tag", "n1"]),
    *_cnn1d_steps("gru1", ["--cache", "cache", "--arch", "gru", "--epochs", "100", "--seeds", "3", "--tta", "0.96,1.0,1.04", "--tag", "gru1"]),
    *_cnn1d_steps("n2", ["--cache", "cache6", "--arch", "cnn", "--epochs", "100", "--seeds", "3", "--tag", "n2"]),
    *_cnn1d_steps("nrm2", ["--cache", "cache6", "--rmap", "--az-rot", "--arch", "cnn", "--epochs", "100", "--seeds", "3", "--tag", "nrm2"]),
    *_cnn1d_steps("d2rm", ["--cache", "cache6", "--rmap", "--az-rot", "--arch", "cnn", "--dropout", "0.2", "--epochs", "100", "--seeds", "3", "--tag", "d2rm"]),
    *_cnn1d_steps("unet2", ["--cache", "cache6", "--rmap", "--az-rot", "--arch", "unet", "--epochs", "100", "--seeds", "3", "--tag", "unet2"]),
    *_cnn1d_steps("unet_attn1", ["--cache", "cache6", "--rmap", "--az-rot", "--arch", "unet_attn", "--epochs", "70", "--seeds", "3", "--tag", "unet_attn1"]),
    ("blend_v4_clean", "cmd", ["src/core.py", "--stage", "blend", "--fi", "n2+nrm2+gru1+d2rm+unet2", "--se", "nrm2+gru1+d2rm+unet2", "--no", "nrm2+gru1+d2rm+unet2", "--out-tag", "v4_clean", "--fit-test"]),
    ("blend_v5", "cmd", ["src/core.py", "--stage", "blend", "--fi", "0.18*n2+0.18*nrm2+0.18*gru1+0.18*d2rm+0.18*unet2+0.10*unet_attn1^1.8", "--se", "nrm2+gru1+d2rm+unet2", "--no", "0.18*n2+0.18*nrm2+0.18*gru1+0.18*d2rm+0.18*unet2+0.10*unet_attn1^1.8", "--out-tag", "v5", "--fit-test"]),

    # --- v6-v10 NO Tabular/Neural + SE/TLS Patch Refiner ---
    ("no_tabular", "cmd", ["src/no_legacy_base.py", "--stage", "tabular", "all"]),
    ("no_pure_ug1", "cmd", ["src/train_whorl_1d_base.py", "--stage", "no", "both", "--tag", "no_pure_ug1", "--arch", "unet_gru", "--use-c6", "--epochs", "60", "--seeds", "3"]),
    ("no_box5_ug2", "cmd", ["src/train_whorl_1d_base.py", "--stage", "no", "both", "--tag", "no_box5_ug2", "--arch", "unet_gru", "--use-c6", "--target", "box5", "--epochs", "60", "--seeds", "3"]),
    ("no_pure_cn1", "cmd", ["src/train_whorl_1d_base.py", "--stage", "no", "both", "--tag", "no_pure_cn1", "--arch", "convnext_unet", "--use-c6", "--epochs", "60", "--seeds", "3"]),
    ("no_ray_u1", "cmd", ["src/train_whorl_1d_base.py", "--stage", "no", "both", "--tag", "no_ray_u1", "--arch", "unet", "--use-c6", "--use-ray", "--epochs", "60", "--seeds", "3"]),
    ("build_v6", "build", "v6"),
    ("se_ug1", "cmd", ["src/train_whorl_1d_se.py", "--stage", "v1", "both", "--tag", "se_ug1", "--arch", "unet_gru", "--seeds", "3", "--epochs", "70"]),
    ("tls_2cm_ug1", "cmd", ["src/train_whorl_1d_se.py", "--stage", "v2", "both", "--tag", "tls_2cm_ug1", "--downsample", "2", "--arch", "unet_gru", "--epochs", "80", "--steps", "30", "--bs", "24", "--seeds", "3", "--sigma", "0.030", "--se-prob", "0.25"]),
    ("prep_patches_v10", "cmd", ["src/tls_patches.py", "--stage", "v10"]),
    ("patch_refiner_v10", "cmd", ["src/tls_refiner.py", "--stage", "v10"]),
    ("rm_patches_v10", "rm", ["preds/tls_patches_train.npz", "preds/tls_patches_test.npz"]),
    ("build_v8b", "build", "v8b"),
    ("build_v9", "build", "v9"),
    *_cnn1d_steps("cn_rm1", ["--cache", "cache6", "--rmap", "--az-rot", "--arch", "convnext_unet", "--stretch", "0.08", "--ema", "0.995", "--dropout", "0.1", "--wd", "3e-4", "--epochs", "65", "--steps", "30", "--bs", "20", "--seeds", "3", "--tta", "0.96,1.0,1.04", "--tag", "cn_rm1"]),
    *_cnn1d_steps("unet_rm1", ["--cache", "cache6", "--rmap", "--az-rot", "--arch", "unet", "--stretch", "0.08", "--ema", "0.995", "--dropout", "0.1", "--wd", "3e-4", "--epochs", "70", "--steps", "30", "--bs", "20", "--seeds", "3", "--tta", "0.96,1.0,1.04", "--tag", "unet_rm1"]),
    *_cnn1d_steps("unet_gru_rm1", ["--cache", "cache6", "--rmap", "--az-rot", "--arch", "unet_gru", "--stretch", "0.08", "--ema", "0.995", "--dropout", "0.1", "--wd", "3e-4", "--epochs", "65", "--steps", "30", "--bs", "20", "--seeds", "3", "--tta", "0.96,1.0,1.04", "--tag", "unet_gru_rm1"]),
    ("no_meta", "cmd", ["src/no_legacy_base.py", "--stage", "meta"]),
    ("build_no_v10", "cmd", ["src/no_legacy_base.py", "--stage", "bv10"]),
    ("tls_v10", "cmd", ["src/tls_v10_v14.py", "--stage", "v10"]),
    ("build_v10", "build", "v10"),

    # --- v11-v14 MV2D / Cyl3D / Stem v11 ---
    ("prep_mv1", "cmd", ["src/prep_mv_cyl.py", "--stage", "mv1", "all"]),
    ("mv2d_no1_5f", "cmd", ["src/train_mv2d_v1_v4.py", "--stage", "v1", "cv", "--sources", "no", "--split", "5f", "--epochs", "50", "--steps", "20", "--bs", "8", "--seeds", "2", "--tag", "mv2d_no1"]),
    ("mv2d_no1_lopo", "cmd", ["src/train_mv2d_v1_v4.py", "--stage", "v1", "cv", "--sources", "no", "--split", "grp", "--epochs", "50", "--steps", "20", "--bs", "8", "--seeds", "2", "--tag", "mv2d_no1_lopo"]),
    ("mv2d_no1_fit", "cmd", ["src/train_mv2d_v1_v4.py", "--stage", "v1", "fit", "--sources", "no", "--epochs", "50", "--steps", "20", "--bs", "8", "--seeds", "2", "--tag", "mv2d_no1"]),
    ("mv2d_tls1_cv", "cmd", ["src/train_mv2d_v1_v4.py", "--stage", "v1", "cv", "--sources", "tls", "--split", "5f", "--epochs", "55", "--steps", "22", "--bs", "8", "--seeds", "2", "--tag", "mv2d_tls1"]),
    ("mv2d_tls1_fit", "cmd", ["src/train_mv2d_v1_v4.py", "--stage", "v1", "fit", "--sources", "tls", "--epochs", "55", "--steps", "22", "--bs", "8", "--seeds", "2", "--tag", "mv2d_tls1"]),
    ("rm_cache_mv2d", "rm", ["cache_mv2d"]),
    *_cnn1d_steps("unet_gru_rc1", ["--cache", "cache6_rc", "--rmap", "--az-rot", "--arch", "unet_gru", "--stretch", "0.08", "--ema", "0.995", "--dropout", "0.1", "--wd", "3e-4", "--epochs", "65", "--steps", "30", "--bs", "20", "--seeds", "3", "--tta", "0.96,1.0,1.04", "--tag", "unet_gru_rc1"]),
    ("build_no_v11", "cmd", ["src/no_legacy_base.py", "--stage", "bv11"]),
    ("tls_v11", "cmd", ["src/tls_v10_v14.py", "--stage", "v11"]),
    ("build_v11", "build", "v11"),
    ("prep_mv2g", "cmd", ["src/prep_mv_cyl.py", "--stage", "mv2g", "all"]),
    ("mv2d_tls2_geo_cv", "cmd", ["src/train_mv2d_v1_v4.py", "--stage", "v2", "cv", "--cache", "cache_mv2d_geo", "--sources", "tls", "--split", "5f", "--epochs", "60", "--steps", "25", "--bs", "8", "--seeds", "3", "--tag", "mv2d_tls2_geo"]),
    ("mv2d_tls2_geo_fit", "cmd", ["src/train_mv2d_v1_v4.py", "--stage", "v2", "fit", "--cache", "cache_mv2d_geo", "--sources", "tls", "--epochs", "60", "--steps", "25", "--bs", "8", "--seeds", "3", "--tag", "mv2d_tls2_geo"]),
    ("rm_cache_mv2d_geo", "rm", ["cache_mv2d_geo"]),
    ("stem_tracker_v4", "cmd", ["src/stem_trackers.py", "--stage", "v4", "all"]),
    ("prep_cyl3d_v14", "cmd", ["src/prep_mv_cyl.py", "--stage", "cyl3d", "all"]),
    ("cyl3d_tls1_5f", "cmd", ["src/train_cyl3d.py", "--stage", "v1", "cv", "--split", "5f", "--epochs", "55", "--steps", "25", "--bs", "8", "--seeds", "3", "--se-weight", "0.35", "--sigma-fi", "0.030", "--sigma-se", "0.025", "--tag", "cyl3d_tls1"]),
    ("cyl3d_tls1_grp", "cmd", ["src/train_cyl3d.py", "--stage", "v1", "cv", "--split", "grp", "--epochs", "55", "--steps", "25", "--bs", "8", "--seeds", "3", "--se-weight", "0.35", "--sigma-fi", "0.030", "--sigma-se", "0.025", "--tag", "cyl3d_tls1"]),
    ("cyl3d_tls1_fit", "cmd", ["src/train_cyl3d.py", "--stage", "v1", "fit", "--epochs", "55", "--steps", "25", "--bs", "8", "--seeds", "3", "--se-weight", "0.35", "--sigma-fi", "0.030", "--sigma-se", "0.025", "--tag", "cyl3d_tls1"]),
    ("cyl3d_se1_5f", "cmd", ["src/train_cyl3d.py", "--stage", "v1", "cv", "--split", "5f", "--epochs", "55", "--steps", "25", "--bs", "8", "--seeds", "3", "--se-weight", "0.70", "--sigma-fi", "0.030", "--sigma-se", "0.022", "--tag", "cyl3d_se1"]),
    ("cyl3d_se1_grp", "cmd", ["src/train_cyl3d.py", "--stage", "v1", "cv", "--split", "grp", "--epochs", "55", "--steps", "25", "--bs", "8", "--seeds", "3", "--se-weight", "0.70", "--sigma-fi", "0.030", "--sigma-se", "0.022", "--tag", "cyl3d_se1"]),
    ("cyl3d_se1_fit", "cmd", ["src/train_cyl3d.py", "--stage", "v1", "fit", "--epochs", "55", "--steps", "25", "--bs", "8", "--seeds", "3", "--se-weight", "0.70", "--sigma-fi", "0.030", "--sigma-se", "0.022", "--tag", "cyl3d_se1"]),
    ("rm_cache_cyl3d_v14", "rm", ["cache_cyl3d"]),
    ("prep_mv3_v14", "cmd", ["src/prep_mv_cyl.py", "--stage", "mv3", "all"]),
    ("mv2d_tls3_5f", "cmd", ["src/train_mv2d_v1_v4.py", "--stage", "v3", "cv", "--split", "5f", "--tag", "mv2d_tls3"]),
    ("mv2d_tls3_fit", "cmd", ["src/train_mv2d_v1_v4.py", "--stage", "v3", "fit", "--tag", "mv2d_tls3"]),
    ("mv2d_tls3_grp", "cmd", ["src/train_mv2d_v1_v4.py", "--stage", "v3", "cv", "--split", "grp", "--tag", "mv2d_tls3"]),
    ("tls_v14", "cmd", ["src/tls_v10_v14.py", "--stage", "v14"]),
    ("build_v14", "build", "v14"),
    ("final_v14", "cmd", ["src/core.py", "--stage", "final", "v14_pure", "data/ST_WhorlDetection_StemEstimation/train/branch_references.csv", "v14_pure", "--no-rule", "auto", "--no-filt", "gauss4"]),
    ("stem_nn_v1", "cmd", ["src/stem_nn_all.py", "--stage", "v1", "--save"]),
    ("stem_nn_v2", "cmd", ["src/stem_nn_all.py", "--stage", "v2"]),
    ("stem_nn_v3", "cmd", ["src/stem_nn_all.py", "--stage", "v3"]),
    ("stem_v11", "cmd", ["src/stem_helpers.py", "--stage", "v11", "v11", "v14_pure"]),

    # --- v15 Multi-Scale MV2DNetV4 & Continuous NMS Patch Refiner ---
    *_dual_cv_pair("mv2d_tls4_ms", "train_mv2d_v1_v4", "v4", "mv2d_tls4_ms", []),
    ("rm_cache_mv2d_v3_v15", "rm", ["cache_mv2d_v3"]),
    ("no_v15", "cmd", ["src/no_v15_v18.py", "--stage", "v15"]),
    ("prep_patches_v15", "cmd", ["src/tls_patches.py", "--stage", "v15"]),
    ("patch_refiner_v15", "cmd", ["src/tls_refiner.py", "--stage", "v15"]),
    ("rm_patches_v15", "rm", ["preds/patches_v15_train_5f.npz", "preds/patches_v15_train_grp.npz", "preds/patches_v15_test.npz"]),
    ("build_v15", "build", "v15"),
    ("stem_tracker_v5", "cmd", ["src/stem_trackers.py", "--stage", "v5", "all"]),
    ("stem_nn_v4", "cmd", ["src/stem_nn_all.py", "--stage", "v4"]),
    ("stem_v12", "cmd", ["src/stem_v12_v13.py", "--stage", "v12", "v12", "v15_pure"]),

    # --- v16 Centerline Audit/Refresh + Top-Masked 1D/2D/3D + stem_v13 ---
    ("audit_centerline_v16", "cmd", ["src/prep_caches.py", "--stage", "audit16"]),
    ("refresh_shifted_v16", "cmd", ["src/prep_caches.py", "--stage", "refresh16"]),
    *_dual_cv_pair("cnn1d_tls_tm", "train_whorl_1d_tls", "v16", "cnn1d_tls_tm", []),
    ("prep_mv3_v16", "cmd", ["src/prep_mv_cyl.py", "--stage", "mv3", "all"]),
    *_dual_cv_pair("mv2d_tls5_tm", "train_mv2d_v5_v7", "v5", "mv2d_tls5_tm", []),
    ("rm_cache_mv2d_v3_v16", "rm", ["cache_mv2d_v3"]),
    ("prep_cyl3d_v16", "cmd", ["src/prep_mv_cyl.py", "--stage", "cyl3d", "all"]),
    *_dual_cv_pair("cyl3d_tls2_tm", "train_cyl3d", "v2", "cyl3d_tls2_tm", []),
    ("rm_cache_cyl3d_v16", "rm", ["cache_cyl3d"]),
    ("tls_v16", "cmd", ["src/tls_v16_v17.py", "--stage", "v16"]),
    ("build_v16", "build", "v16"),
    ("stem_nn_v5", "cmd", ["src/stem_nn_all.py", "--stage", "v5"]),
    ("stem_v13", "cmd", ["src/stem_v12_v13.py", "--stage", "v13", "v13", "v16_pure"]),

    # --- v17 3D Branch-Ray Bark-Attachment + stem_v14 ---
    ("prep_attach3d", "cmd", ["src/prep_mv_cyl.py", "--stage", "attach3d", "all"]),
    *_dual_cv_pair("attach3d_tm", "train_attach3d", "v1", "attach3d_tm", ["--epochs", "50", "--seeds", "3", "--se-weight", "0.28", "--sigma-fi", "0.022", "--sigma-se", "0.020"]),
    ("rm_cache_attach3d", "rm", ["cache_attach3d"]),
    ("prep_mv4", "cmd", ["src/prep_mv_cyl.py", "--stage", "mv4", "all"]),
    *_dual_cv_pair("mv2d_tls6_att", "train_mv2d_v5_v7", "v6", "mv2d_tls6_att", ["--epochs", "50", "--seeds", "3", "--se-weight", "0.28", "--sigma-fi", "0.022", "--sigma-se", "0.020"]),
    ("rm_cache_mv2d_v4", "rm", ["cache_mv2d_v4"]),
    *_dual_cv_pair("cnn1d_att_tm", "train_whorl_1d_tls", "v17", "cnn1d_att_tm", ["--epochs", "50", "--se-weight", "0.30", "--sigma-fi", "0.022", "--sigma-se", "0.020"]),
    ("tls_v17", "cmd", ["src/tls_v16_v17.py", "--stage", "v17"]),
    ("build_v17", "build", "v17"),
    ("stem_v14", "cmd", ["src/stem_v14_v15.py", "--stage", "v14", "v14", "v17_pure"]),

    # --- v18 Geodesic 3D/2D/1D Whorls, Stage-2 Fusion & stem_v15 ---
    ("prep_geo_v18", "cmd", ["src/prep_geo_v18.py"]),
    *_dual_cv_pair("pset3d_fi", "train_pset3d", "pset", "pset3d_fi", ["--epochs", "50", "--seeds", "3", "--se-weight", "0.24", "--sigma-fi", "0.022", "--sigma-se", "0.020", "--upper-prob", "0.25"]),
    *_dual_cv_pair("pset3d_se", "train_pset3d", "pset", "pset3d_se", ["--epochs", "50", "--seeds", "3", "--se-weight", "0.65", "--sigma-fi", "0.020", "--sigma-se", "0.020", "--upper-prob", "0.35"]),
    *_dual_cv_pair("attach3d_geo_fi", "train_attach3d", "v2", "attach3d_geo_fi", ["--epochs", "50", "--seeds", "3", "--se-weight", "0.25", "--sigma-fi", "0.022", "--sigma-se", "0.020", "--upper-prob", "0.25"]),
    *_dual_cv_pair("attach3d_geo_se", "train_attach3d", "v2", "attach3d_geo_se", ["--epochs", "50", "--seeds", "3", "--se-weight", "0.65", "--sigma-fi", "0.020", "--sigma-se", "0.020", "--upper-prob", "0.35"]),
    *_dual_cv_pair("mv2d_geo_fi", "train_mv2d_v5_v7", "v7", "mv2d_geo_fi", ["--epochs", "50", "--steps", "25", "--bs", "8", "--seeds", "3", "--seed0", "10", "--se-weight", "0.25", "--sigma-fi", "0.022", "--sigma-se", "0.020", "--upper-prob", "0.25"]),
    *_dual_cv_pair("mv2d_geo_se", "train_mv2d_v5_v7", "v7", "mv2d_geo_se", ["--epochs", "50", "--steps", "25", "--bs", "8", "--seeds", "3", "--seed0", "10", "--se-weight", "0.65", "--sigma-fi", "0.020", "--sigma-se", "0.020", "--upper-prob", "0.35"]),
    *_dual_cv_pair("cnn1d_geo_v18", "train_whorl_1d_tls", "v18", "cnn1d_geo_v18", ["--epochs", "50"]),
    ("whorl_no3d_v18", "cmd", ["src/train_pset3d.py", "--stage", "no3d18", "--mode", "all"]),
    ("rm_v18_temp_caches", "rm", ["cache_pset_v18", "cache_cyl_v18", "cache_mv_v18"]),
    ("no_v18", "cmd", ["src/no_v15_v18.py", "--stage", "v18"]),
    ("tls_v18", "cmd", ["src/tls_v18.py"]),
    ("build_v18", "build", "v18"),
    ("stem_v15", "cmd", ["src/stem_v14_v15.py", "--stage", "v15", "v15", "v18_pure"]),
    ("package_v18", "cmd", ["src/core.py", "--stage", "package", "v18_pure", "v15", "sub_v18_pure"]),
]


def _step_desc(kind: str, payload) -> str:
    if kind == "cmd":
        return "python " + " ".join(payload)
    if kind == "build":
        return f"python src/rebuild.py --build-only {payload}"
    if kind == "rm":
        return "cleanup temp: " + ", ".join(payload)
    return str(payload)


def print_full_order():
    for idx, (nm, kind, payload) in enumerate(FULL_STEPS, 1):
        print(f"{idx:3d}. {nm:24s} | {_step_desc(kind, payload)}")


def run_full(from_step: str | None, keep_temp: bool, eval_flag: bool, audit_flag: bool):
    start_idx = 0
    if from_step is not None:
        if from_step.isdigit():
            start_idx = int(from_step) - 1
            if not (0 <= start_idx < len(FULL_STEPS)):
                raise SystemExit(f"--from-step {from_step} out of range 1..{len(FULL_STEPS)}")
        else:
            names = [s[0] for s in FULL_STEPS]
            if from_step not in names:
                raise SystemExit(f"Unknown --from-step {from_step!r}; run --print-full-order to inspect names")
            start_idx = names.index(from_step)

    t0 = time.time()
    for idx, (nm, kind, payload) in enumerate(FULL_STEPS[start_idx:], start_idx + 1):
        ts = time.time()
        print(f"\n=== [{idx}/{len(FULL_STEPS)}] {nm}: {_step_desc(kind, payload)} ===", flush=True)
        if kind == "cmd":
            subprocess.run([sys.executable, *payload], cwd=ROOT, check=True)
        elif kind == "build":
            subprocess.run([sys.executable, "src/rebuild.py", "--build-only", payload], cwd=ROOT, check=True)
        elif kind == "rm":
            if keep_temp:
                print(f"  [KEEP] --keep-temp-caches set; skipping cleanup of {payload}", flush=True)
            else:
                for rel in payload:
                    p = ROOT / rel
                    if p.is_dir():
                        shutil.rmtree(p)
                        print(f"  Removed dir {rel}", flush=True)
                    elif p.is_file():
                        p.unlink()
                        print(f"  Removed file {rel}", flush=True)
        print(f"--- [{idx}/{len(FULL_STEPS)}] {nm} done in {time.time() - ts:.1f}s ---", flush=True)

    if eval_flag:
        eval_board()
    if audit_flag:
        audit_v18(keep_temp_caches=keep_temp)
    print(f"\n=== FULL REBUILD COMPLETE in {time.time() - t0:.1f}s ===", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Unified Pure FOR-wood v18_pure + stem_v15 Rebuild CLI")
    ap.add_argument("--mode", choices=["stage2", "full", "eval_audit"], default="stage2")
    ap.add_argument("--build-only", choices=sorted(BUILDERS), default=None, help="Run a single v6..v18 assembly builder")
    ap.add_argument("--from-step", default=None, help="1-based index or step name inside FULL_STEPS")
    ap.add_argument("--print-full-order", action="store_true", help="Print all ordered full-rebuild steps and exit")
    ap.add_argument("--keep-temp-caches", action="store_true", help="Retain temporary multi-GB 2D/3D/patch caches")
    ap.add_argument("--eval", action="store_true", help="Run Dual-CV Board evaluation & 2000-rep bootstrap")
    ap.add_argument("--audit", action="store_true", help="Run 64/64 LAZ, Z-bound, intensity, and disk audit")
    args = ap.parse_args()

    if args.print_full_order:
        print_full_order()
        return
    if args.build_only is not None:
        BUILDERS[args.build_only]()
        return
    if args.mode == "stage2":
        run_stage2(args.eval, args.audit, args.keep_temp_caches)
    elif args.mode == "full":
        run_full(args.from_step, args.keep_temp_caches, args.eval, args.audit)
    elif args.mode == "eval_audit":
        do_eval, do_audit = args.eval, args.audit
        if not do_eval and not do_audit:
            do_eval = do_audit = True
        if do_eval:
            eval_board()
        if do_audit:
            audit_v18(keep_temp_caches=args.keep_temp_caches)


if __name__ == "__main__":
    main()
