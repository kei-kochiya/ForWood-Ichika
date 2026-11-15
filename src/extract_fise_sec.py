"""Build 16-azimuth-sector bark radii features for FI and SE trees (preds/fise_sec_{train,test}.npz)."""
import sys
import time
from pathlib import Path

import laspy
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import stem_diam as SD
import stem_v3 as S3


def extract_sec(mode, tids, trees_d, c2_d):
    out_p = ROOT / "preds" / f"fise_sec_{mode}.npz"
    if out_p.exists():
        return dict(np.load(out_p))
    t0 = time.time()
    res = {}
    laz_dir = ROOT / "data" / "ST_WhorlDetection_StemEstimation" / mode / "laz"
    for tid in tids:
        las = laspy.read(str(laz_dir / f"{tid}.laz"))
        t = trees_d[tid]
        d2 = c2_d[tid]
        x = np.asarray(las.x, np.float64)
        y = np.asarray(las.y, np.float64)
        z = np.asarray(las.z, np.float64)
        cx0 = np.interp(z, d2["sz"], d2["sx"])
        cy0 = np.interp(z, d2["sz"], d2["sy"])
        rad = np.hypot(x - cx0, y - cy0)
        ang = np.arctan2(y - cy0, x - cx0)
        keep = rad < 0.35
        z = z[keep]
        rad = rad[keep]
        ang = ang[keep]
        gz = np.arange(0.3, float(t["H"]) + 0.51, 0.25)
        feats = np.zeros((len(gz), 6), dtype=np.float32)
        bins_all = ((ang + np.pi) / (2 * np.pi) * 16).astype(np.int32) % 16
        order = np.argsort(z)
        zs = z[order]
        rs = rad[order]
        bs = bins_all[order]
        lo = np.searchsorted(zs, gz - 0.25)
        hi = np.searchsorted(zs, gz + 0.25)
        for i, (a, b) in enumerate(zip(lo, hi)):
            d_fb = 2.0 * float(np.interp(gz[i], t["sz"], t["sr"]))
            if b - a < 16:
                feats[i] = [d_fb, d_fb, d_fb, d_fb, 0.0, 0.1]
                continue
            r_m = rs[a:b]
            b_m = bs[a:b]
            s15, s25, s50, cln, iqrs = [], [], [], [], []
            for s in range(16):
                ms = b_m == s
                if ms.sum() >= 3:
                    p15, p25, p50, p75 = np.percentile(r_m[ms], [15, 25, 50, 75])
                    s15.append(2 * p15)
                    s25.append(2 * p25)
                    s50.append(2 * p50)
                    iq = p75 - p15
                    iqrs.append(iq)
                    if iq < 0.05:
                        cln.append(2 * p25)
            q15 = float(np.median(s15)) if s15 else d_fb
            q25 = float(np.median(s25)) if s25 else d_fb
            q50 = float(np.median(s50)) if s50 else d_fb
            dc = float(np.median(cln)) if len(cln) >= 3 else q25
            feats[i] = [q15, q25, q50, dc, float(len(cln)) / 16.0, float(np.median(iqrs)) if iqrs else 0.1]
        res[f"{tid}_z"] = gz.astype(np.float32)
        res[f"{tid}_f"] = feats
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, **res)
    print(f"Saved {out_p} ({len(tids)} trees) in {time.time() - t0:.1f}s", flush=True)
    return res


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("train", "all"):
        trees = SD.load("train")
        c2_tr = S3.load_c2("train")
        fise_tr = sorted([t for t in trees if SD.source_of(t) in ("FI", "SE")])
        extract_sec("train", fise_tr, trees, c2_tr)
    if mode in ("test", "all"):
        test = SD.load("test")
        c2_te = S3.load_c2("test")
        fise_te = sorted([t for t in test if SD.source_of(t) in ("FI", "SE")])
        extract_sec("test", fise_te, test, c2_te)


if __name__ == "__main__":
    main()
