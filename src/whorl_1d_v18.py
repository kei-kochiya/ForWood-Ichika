"""Phase 3C (v18): Top-Masked 0%-Intensity 1D Deep Ensemble with Geodesic-Pruned & LCB Profiles (`cnn1d_geo_v18`).

Loads pure 100% geometric features on 1-cm grid for TLS trees (`FI` & `SE`):
- `cache2` geometry (`0..58`, zero intensity col 59, zero raw pos cols 60..61) + `[stem_r*10, rel, log10(n_points)/7]`
- `cache6` 36-sector relief pooled channels (`65..78`, 14 cols)
- `cache6_rc` re-centered stem geometry + relief (`0..58` + `65..78`, 73 cols)
- `wood3d_prof` 2.5 cm PCA wood/linear/radial/pitch profiles (`12` cols)
- `geo_prof_v18` geodesic-pruned 3D branch-ray bark-attachment + crown-base LCB (`cum_opp_up`, `z_rel_lcb`, `opp_ratio_max`)
  + pruning/detour (`pruned_frac_z`, `mean_detour_z`) + `upper_norm_wood` (`24` cols)

Trains 2 diverse backbones (`UNetAttn1D` + `UNetBiGRU1D`, 3 seeds each = 6 models) with
top-masked BCE + 0.15 Masked Soft-Dice loss, zero Z-scale blur on FI, balanced `se_weight=0.38`.

Usage:
  e:\\coda\\.venv\\Scripts\\python.exe src/whorl_1d_v18.py cv --split 5f --save-test --tag cnn1d_geo_v18 --epochs 50
  e:\\coda\\.venv\\Scripts\\python.exe src/whorl_1d_v18.py cv --split grp --tag cnn1d_geo_v18 --epochs 50
"""
import os

os.environ["PYTHONWARNINGS"] = "ignore"

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

torch.backends.cudnn.benchmark = False

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
import evalcv as E
import stem_diam as SD
import whorl_1d_v16 as W16
import whorl_1d_v17 as W17
import whorl_mv2d_v3 as MV3


def load_1d_geo_trees(split: str, refs=None):
    w3d = dict(np.load(ROOT / "preds" / f"wood3d_prof_{split}.npz"))
    gprof = dict(np.load(ROOT / "preds" / f"geo_prof_v18_{split}.npz"))
    trees = {}
    geo_c2_idx = list(range(59)) + [62, 63, 64]
    for f in sorted((ROOT / "cache6" / split).glob("*.npz")):
        tid = f.stem
        if SD.source_of(tid) not in ("FI", "SE"):
            continue
        d6 = np.load(f)
        d6r = np.load(ROOT / "cache6_rc" / split / f"{tid}.npz")
        zb = d6["zb"].astype(np.float32)
        X6 = d6["X"].astype(np.float32)
        X6r = d6r["X"].astype(np.float32)
        W_al = W17._align_prof(zb, w3d[f"{tid}_zb"], w3d[f"{tid}_W"].astype(np.float32))
        G_al = W17._align_prof(zb, gprof[f"{tid}_zb"], gprof[f"{tid}_G"].astype(np.float32))
        X_geo = np.hstack([X6[:, geo_c2_idx], X6[:, 65:], X6r[:, :59], X6r[:, 65:], W_al, G_al]).astype(np.float32)
        Z = np.sort(refs.get(tid, np.zeros(0))) if refs is not None else np.zeros(0)
        trees[tid] = dict(X=X_geo, zb=zb, H=float(d6["H"]), Z=Z.astype(np.float32))
    return trees


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cv"])
    ap.add_argument("--split", choices=["5f", "grp"], default="5f")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--se-weight", type=float, default=0.38)
    ap.add_argument("--sigma-fi", type=float, default=0.022)
    ap.add_argument("--sigma-se", type=float, default=0.020)
    ap.add_argument("--upper-prob", type=float, default=0.28)
    ap.add_argument("--save-test", action="store_true")
    ap.add_argument("--tag", default="cnn1d_geo_v18")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (ROOT / "preds").mkdir(exist_ok=True)
    t0 = time.time()

    b = pd.read_csv(DATA / "train" / "branch_references.csv")
    b["TreeID"] = b["TreeID"].astype(str)
    refs = {k: g["Z"].values for k, g in b.groupby("TreeID")}

    trees = load_1d_geo_trees("train", refs)
    ids = sorted(trees)
    mu, sd = W16.compute_norm_stats(trees, ids)
    models_spec = [("attn", 0), ("attn", 1), ("attn", 2), ("gru", 3), ("gru", 4), ("gru", 5)]

    folds_map = (
        {f: [i for i in ids if E.grids()["fold"][i] == f] for f in range(5)}
        if a.split == "5f"
        else MV3.paired_grp_splits(ids)
    )
    test_trees = load_1d_geo_trees("test") if a.save_test else None
    te_ids_all = sorted(test_trees) if test_trees is not None else []
    ps_te = {i: np.zeros(len(test_trees[i]["zb"]), dtype=np.float64) for i in te_ids_all} if test_trees is not None else None
    n_te_models = len(folds_map) * len(models_spec)

    oof = {}
    for f_k, te_ids in sorted(folds_map.items()):
        te_set = set(te_ids)
        tr_ids = [i for i in ids if i not in te_set]
        gdata = W16.prepare_gpu_1d(trees, tr_ids, mu, sd, a.sigma_fi, a.sigma_se, dev)
        ps = {i: np.zeros(len(trees[i]["zb"]), dtype=np.float32) for i in te_ids}
        for arch, s in models_spec:
            net = W17.train_1d_v17(
                arch, gdata, a.epochs, dev, seed=s + 100 * f_k,
                steps_per_epoch=a.steps, bs=a.bs, se_weight=a.se_weight,
                upper_prob=a.upper_prob,
            )
            for i in te_ids:
                ps[i] += W16.predict_1d(net, trees[i], mu, sd, dev) / len(models_spec)
            if ps_te is not None:
                for i in te_ids_all:
                    ps_te[i] += W16.predict_1d(net, test_trees[i], mu, sd, dev) / n_te_models
        del gdata
        torch.cuda.empty_cache()
        oof.update(ps)
        print(f"[{a.tag}] {a.split} fold {f_k+1}/{len(folds_map)} ({len(te_ids)} te) {time.time()-t0:.1f}s", flush=True)

    out_name = f"oof_{a.tag}_grp.npz" if (a.split == "grp" and not a.tag.endswith("_grp")) else f"oof_{a.tag}.npz"
    out_p = ROOT / "preds" / out_name
    np.savez_compressed(out_p, **{k: v.astype(np.float32) for k, v in oof.items()})
    print(f"Saved {out_p} ({len(oof)} trees) in {time.time()-t0:.1f}s", flush=True)
    MV3.eval_solo_and_bias(oof, trees, refs)

    if ps_te is not None:
        te_p = ROOT / "preds" / f"test_heat_{a.tag}.npz"
        np.savez_compressed(te_p, **{k: v.astype(np.float32) for k, v in ps_te.items()})
        print(f"Saved 5-fold bagged {te_p} ({len(ps_te)} trees) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
