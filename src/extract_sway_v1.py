"""Extract wind-sway / multi-scan elliptical cross-section debiasing features for FI & SE
(preds/stem_sway_{train,test}.npz).

Reuses C^2 smooth centerlines (zg, cx, cy) and c50 on gz from preds/stem_cyl_v2_{train,test}.npz.
Usage: python src/extract_sway_v1.py [train|test|all]
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import laspy
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
import eval_stem as ES
import stem_diam as SD


def _one_tree(args):
    split, tid, zg, cx_s, cy_s, gz, c50 = args
    las = laspy.read(str(DATA / split / "laz" / f"{tid}.laz"))
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)

    dx_all = x - np.interp(z, zg, cx_s)
    dy_all = y - np.interp(z, zg, cy_s)
    rad_all = np.hypot(dx_all, dy_all)

    ng = len(gz)
    out = np.zeros((ng, 11), dtype=np.float32)
    # Sort z once for fast binary-search slab lookup
    order = np.argsort(z)
    zs = z[order]
    dxs = dx_all[order]
    dys = dy_all[order]
    rs = rad_all[order]

    w_iso = np.ones(ng, dtype=np.float64)
    for i, zh in enumerate(gz):
        c50_i = float(c50[i])
        lo = int(np.searchsorted(zs, zh - 0.20, side="left"))
        hi = int(np.searchsorted(zs, zh + 0.20, side="right"))
        r_sl = rs[lo:hi]
        ms = r_sl < max(0.22, 0.75 * c50_i)
        if int(ms.sum()) < 16:
            out[i] = (c50_i, c50_i, 1.0, c50_i, c50_i, c50_i, 0.015, c50_i, c50_i, c50_i, c50_i)
            w_iso[i] = 0.05
            continue
        pts = np.column_stack([dxs[lo:hi][ms], dys[lo:hi][ms]])
        rr = r_sl[ms]
        pts0 = pts - pts.mean(axis=0)
        cov = np.cov(pts0.T)
        ev, evec = np.linalg.eigh(cov)
        d_min = float(2.0 * np.sqrt(2.0 * max(float(ev[0]), 1e-8)))
        d_maj = float(2.0 * np.sqrt(2.0 * max(float(ev[1]), 1e-8)))
        ecc = min(d_maj / max(d_min, 1e-4), 5.0)
        proj = pts0 @ evec
        sp_min = float(np.percentile(proj[:, 0], 95) - np.percentile(proj[:, 0], 5))
        sp_min90 = float(np.percentile(proj[:, 0], 90) - np.percentile(proj[:, 0], 10))
        sp_maj = float(np.percentile(proj[:, 1], 95) - np.percentile(proj[:, 1], 5))
        r_iqr = float(np.percentile(rr, 75) - np.percentile(rr, 25))
        r_2p20 = float(2.0 * np.percentile(rr, 20))
        r_2p30 = float(2.0 * np.percentile(rr, 30))
        d_desway = min(c50_i, sp_min) if (ecc > 1.25 and sp_min > 0.03) else c50_i
        out[i] = (d_min, d_maj, ecc, sp_min, sp_min90, sp_maj, r_iqr, r_2p20, r_2p30, d_desway, d_desway)
        w_iso[i] = min(float(len(rr)) / 50.0, 2.0)

    out[:, 10] = ES.iso_dec(out[:, 9].astype(np.float64), w_iso).astype(np.float32)
    return tid, gz.astype(np.float32), out


def build_split(mode: str):
    t0 = time.time()
    cyl = np.load(ROOT / "preds" / f"stem_cyl_v2_{mode}.npz")
    tids = sorted(p.stem for p in (DATA / mode / "laz").glob("*.laz") if SD.source_of(p.stem) in ("FI", "SE"))
    tasks = [
        (mode, tid, cyl[f"{tid}_zg"], cyl[f"{tid}_cx"], cyl[f"{tid}_cy"], cyl[f"{tid}_gz"], cyl[f"{tid}_feats"][:, 0])
        for tid in tids
    ]
    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    save_d = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for tid, gz, arr in ex.map(_one_tree, tasks, chunksize=4):
            save_d[f"{tid}_gz"] = gz
            save_d[f"{tid}_sway"] = arr
    out_p = ROOT / "preds" / f"stem_sway_{mode}.npz"
    np.savez_compressed(out_p, **save_d)
    print(f"Saved {out_p} ({len(tids)} trees) in {time.time()-t0:.1f}s", flush=True)

    if mode == "train":
        refs, _ = ES.read_refs(ES.V2)
        hi_c50, hi_des, hi_env = [], [], []
        p2_c50, p2_des = [], []
        for tid in tids:
            if SD.source_of(tid) != "FI" or tid not in refs:
                continue
            zr, dr = refs[tid]
            H = float(SD.load("train")[tid]["H"])
            gz = save_d[f"{tid}_gz"]
            sw = save_d[f"{tid}_sway"]
            c50 = np.interp(zr, gz, cyl[f"{tid}_feats"][:, 0])
            des = np.interp(zr, gz, sw[:, 9])
            env = np.interp(zr, gz, sw[:, 10])
            mh = zr >= 0.55 * H
            if mh.any():
                hi_c50.append(c50[mh] - dr[mh])
                hi_des.append(des[mh] - dr[mh])
                hi_env.append(env[mh] - dr[mh])
            if tid in ("214", "201", "218"):
                p2_c50.append(float(np.sqrt(np.mean((c50 - dr) ** 2))))
                p2_des.append(float(np.sqrt(np.mean((env - dr) ** 2))))
        r_c = float(np.sqrt(np.mean(np.concatenate(hi_c50) ** 2)))
        r_d = float(np.sqrt(np.mean(np.concatenate(hi_des) ** 2)))
        r_e = float(np.sqrt(np.mean(np.concatenate(hi_env) ** 2)))
        print(f"  Train FI >=0.55H raw RMSE: c50={r_c:.4f} -> d_desway={r_d:.4f} -> env_sway={r_e:.4f}", flush=True)
        print(f"  Plot 2 outliers (214,201,218) raw c50 vs env_sway RMSE: {[round(x,4) for x in p2_c50]} -> {[round(x,4) for x in p2_des]}", flush=True)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("train", "all"):
        build_split("train")
    if mode in ("test", "all"):
        build_split("test")


if __name__ == "__main__":
    main()
