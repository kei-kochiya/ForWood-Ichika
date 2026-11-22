"""Phase 2.3: Re-Centered 1-cm Branch Relief Cache (cache6_rc/) for FI and SE trees.

Recomputes BOTH prep2 radial/angular features AND prep6 36-sector relief map R
strictly centered on the smooth jump-free 3D centerline and unbiased env_cyl radius
from stem_tracker_v2.py (fixing FI Plot-2 and leaning-tree axis jumps!).

Usage: python src/prep_rc6.py [train|test|all]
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
import prep2 as P2
import prep6 as P6
import stem_diam as SD


def build_one(args):
    split, tid, zg, cx, cy, gz, d_env = args
    d_old = dict(np.load(ROOT / "cache2" / split / f"{tid}.npz"))
    H = float(d_old["H"])
    zb_old = d_old["zb"].astype(np.float32)

    las = laspy.read(str(DATA / split / "laz" / f"{tid}.laz"))
    P = np.vstack([las.x, las.y, las.z]).T
    inten = np.asarray(las.intensity, dtype=np.float64)

    # Smooth centerline & unbiased bark radius mapped onto exact 5-cm spacing
    sz = zg.astype(np.float64)
    rr = 0.5 * np.interp(sz, gz.astype(np.float64), d_env.astype(np.float64))
    st_rc = dict(
        z=sz,
        ax=cx.astype(np.float64),
        ay=cy.astype(np.float64),
        r=rr,
        reliable=np.ones(len(sz), dtype=bool),
        H=H,
    )
    zb_new, X2 = P2.features(P, st_rc, intensity=inten)
    # Match cache2 zb length exactly (in case minor endpoint differs by 1 bin)
    if len(X2) != len(zb_old):
        X2_fix = np.column_stack([np.interp(zb_old, zb_new, X2[:, j]) for j in range(X2.shape[1])]).astype(np.float32)
    else:
        X2_fix = X2

    d_rc = dict(
        zb=zb_old,
        sz=sz,
        sx=cx.astype(np.float64),
        sy=cy.astype(np.float64),
        sr=rr,
        srel=np.ones(len(sz), dtype=bool),
        H=H,
        n_points=int(len(P)),
        z_crown=d_old["z_crown"],
    )
    F6, R6 = P6.relief(P, d_rc)
    X_full = np.hstack([X2_fix, F6]).astype(np.float32)

    out = ROOT / "cache6_rc" / split / f"{tid}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        zb=zb_old,
        X=X_full,
        R=R6.astype(np.float16),
        H=np.float64(H),
        n_points=np.int64(len(P)),
        z_crown=d_old["z_crown"],
    )
    return tid, int(out.stat().st_size)


def build_split(mode: str):
    t0 = time.time()
    cyl = np.load(ROOT / "preds" / f"stem_cyl_v2_{mode}.npz")
    tids = sorted(p.stem for p in (DATA / mode / "laz").glob("*.laz") if SD.source_of(p.stem) in ("FI", "SE"))
    tasks = [
        (mode, tid, cyl[f"{tid}_zg"], cyl[f"{tid}_cx"], cyl[f"{tid}_cy"], cyl[f"{tid}_gz"], cyl[f"{tid}_feats"][:, 9])
        for tid in tids
    ]
    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    tot_b = 0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for _, sz in ex.map(build_one, tasks, chunksize=2):
            tot_b += sz
    print(f"Built cache6_rc/{mode}: {len(tids)} trees, {tot_b / (1024*1024):.1f} MB in {time.time()-t0:.1f}s", flush=True)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("train", "all"):
        build_split("train")
    if mode in ("test", "all"):
        build_split("test")


if __name__ == "__main__":
    main()
