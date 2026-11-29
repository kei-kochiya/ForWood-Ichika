"""Dry-run audit of upgraded center- & top-aware `stem.fit_stem_multi` across all TLS train (156) & test (57) trees.

Compares new low-stem center (sx, sy) at z=1.3m against existing `cache2/<split>/<tid>.npz`, checks train GT
diameter & XY regressions against `stem_references.csv`, and writes `preds/v16_shifted_ids.json`.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import laspy
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
import eval_stem as ES
import stem_diam as SD
from stem import fit_stem_multi


def _audit_one(args):
    split, tid = args
    d2 = np.load(ROOT / "cache2" / split / f"{tid}.npz")
    las = laspy.read(str(DATA / split / "laz" / f"{tid}.laz"))
    P = np.vstack([las.x, las.y, las.z]).astype(np.float64).T
    st = fit_stem_multi(P)

    bx = 0.5 * float(P[:, 0].min() + P[:, 0].max())
    by = 0.5 * float(P[:, 1].min() + P[:, 1].max())
    sz_o, sx_o, sy_o, sr_o = d2["sz"], d2["sx"], d2["sy"], d2["sr"]
    ci_o = int(np.argmin(np.abs(sz_o - 1.3)))
    ox, oy = float(sx_o[ci_o]), float(sy_o[ci_o])

    if not np.isfinite(st["r"]).any():
        return dict(split=split, tid=tid, ok=False, shift=999.0, ox=ox, oy=oy, nx=ox, ny=oy)

    sz_n, sx_n, sy_n, sr_n = st["z"], st["x"], st["y"], st["r"]
    ci_n = int(np.argmin(np.abs(sz_n - 1.3)))
    nx, ny = float(sx_n[ci_n]), float(sy_n[ci_n])
    shift = float(np.hypot(nx - ox, ny - oy))
    d_ctr_old = float(np.hypot(ox - bx, oy - by))
    d_ctr_new = float(np.hypot(nx - bx, ny - by))
    col_old = P[np.hypot(P[:, 0] - ox, P[:, 1] - oy) < 1.0, 2]
    col_new = P[np.hypot(P[:, 0] - nx, P[:, 1] - ny) < 1.0, 2]
    zmax_old = float(np.percentile(col_old, 99.5)) if len(col_old) >= 20 else 0.0
    zmax_new = float(np.percentile(col_new, 99.5)) if len(col_new) >= 20 else 0.0
    return dict(
        split=split, tid=tid, ok=True, shift=shift,
        ox=ox, oy=oy, nx=nx, ny=ny, bx=bx, by=by,
        d_ctr_old=d_ctr_old, d_ctr_new=d_ctr_new,
        zmax_old=zmax_old, zmax_new=zmax_new,
        d13_old=2.0 * float(sr_o[ci_o]), d13_new=2.0 * float(sr_n[ci_n]),
        nrel=int(st["reliable"].sum()),
        sz_n=sz_n, sx_n=sx_n, sy_n=sy_n, sr_n=sr_n,
    )


def main():
    t0 = time.time()
    refs, df_r = ES.read_refs(ES.V2)
    df_r = df_r.copy()
    df_r["TreeID"] = df_r["TreeID"].astype(str)

    jobs = []
    for sp in ("train", "test"):
        tids = sorted(p.stem for p in (DATA / sp / "laz").glob("*.laz") if SD.source_of(p.stem) in ("FI", "SE"))
        jobs.extend([(sp, t) for t in tids])

    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    rows = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for r in ex.map(_audit_one, jobs, chunksize=2):
            rows.append(r)

    shifted = []
    for sp in ("train", "test"):
        sp_rows = [r for r in rows if r["split"] == sp]
        sh = [r for r in sp_rows if r["shift"] > 0.20 or not r["ok"]]
        print(f"\n=== Dry-Run Centerline Audit ({sp}: {len(sp_rows)} TLS trees) | shifted(>0.20m)={len(sh)} ===")
        for r in sh:
            print(
                f"  {r['tid']:12s}: ok={r['ok']} shift={r['shift']:.3f}m | "
                f"old=({r['ox']:.2f},{r['oy']:.2f}) d_ctr={r['d_ctr_old']:.2f} zmax={r['zmax_old']:.2f} D13={r['d13_old']:.3f} -> "
                f"new=({r['nx']:.2f},{r['ny']:.2f}) d_ctr={r['d_ctr_new']:.2f} zmax={r['zmax_new']:.2f} D13={r['d13_new']:.3f} nrel={r['nrel']}"
            )
            shifted.append(dict(split=sp, tid=r["tid"], shift=r["shift"], old=[r["ox"], r["oy"]], new=[r["nx"], r["ny"]]))

        if sp == "train":
            # Compare 2*sr RMSE and XY error against GT on ALL 156 train TLS trees
            e_old, e_new, xy_old, xy_new = [], [], [], []
            for r in sp_rows:
                tid = r["tid"]
                if tid not in refs or not r["ok"]:
                    continue
                d2 = np.load(ROOT / "cache2" / "train" / f"{tid}.npz")
                zr, dr = refs[tid]
                e_old.append(2.0 * np.interp(zr, d2["sz"], d2["sr"]) - dr)
                e_new.append(2.0 * np.interp(zr, r["sz_n"], r["sr_n"]) - dr)
                g = df_r[df_r["TreeID"] == tid]
                if len(g):
                    zg_r = g["Z"].values
                    xy_old.append(np.hypot(np.interp(zg_r, d2["sz"], d2["sx"]) - g["X"].values, np.interp(zg_r, d2["sz"], d2["sy"]) - g["Y"].values))
                    xy_new.append(np.hypot(np.interp(zg_r, r["sz_n"], r["sx_n"]) - g["X"].values, np.interp(zg_r, r["sz_n"], r["sy_n"]) - g["Y"].values))
            ro = float(np.sqrt(np.mean(np.concatenate(e_old) ** 2)))
            rn = float(np.sqrt(np.mean(np.concatenate(e_new) ** 2)))
            xmo = float(np.median(np.concatenate(xy_old)))
            xmn = float(np.median(np.concatenate(xy_new)))
            print(f"  Train GT check: D rmse old={ro:.5f} -> new={rn:.5f} | XY med old={xmo:.4f} -> new={xmn:.4f}")

    out_p = ROOT / "preds" / "v16_shifted_ids.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(dict(shifted=shifted), f, indent=2)
    print(f"\nSaved {out_p} ({len(shifted)} shifted trees) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
