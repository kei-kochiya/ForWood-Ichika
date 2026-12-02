"""Phase 7 (v18): Exhaustive Pre-Submission Audit (`sub_v18_pure.zip` vs `v17_pure` & `v17_ext`).

Verifies:
  1. `branch_references.csv` & `stem_references.csv` schema, 64/64 trees, zero NaNs/Infs.
  2. Exact 64/64 `.laz` stem Z-bounds (`min <= min(-2, z_laz_min)` and `max >= z_laz_max`),
     strictly positive & monotonically non-increasing `D(Z)`.
  3. Per-source whorl counts & watch-tree comparison vs `sub_v17_pure.zip` and `sub_v17_ext.zip`.
  4. Zero `.laz` intensity access across all `v18` scripts & workspace disk `< 11.5 GB`.

Usage:
  e:\\coda\\.venv\\Scripts\\python.exe src/audit_v18.py
"""
import os

os.environ["PYTHONWARNINGS"] = "ignore"

import re
import sys
import zipfile
from pathlib import Path

import laspy
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
import verify_sub as VS
from ensemble import src_of


def main():
    zip18 = ROOT / "submissions" / "sub_v18_pure.zip"
    zip17 = ROOT / "submissions" / "sub_v17_pure.zip"
    zip17e = ROOT / "submissions" / "sub_v17_ext.zip"

    VS.verify_zip(zip18)

    def _read_zip(zp):
        with zipfile.ZipFile(zp, "r") as zf:
            w = pd.read_csv(zf.open("branch_references.csv"))
            s = pd.read_csv(zf.open("stem_references.csv"))
        w["TreeID"] = w["TreeID"].astype(str)
        s["TreeID"] = s["TreeID"].astype(str)
        return w, s

    w18, s18 = _read_zip(zip18)
    w17, s17 = _read_zip(zip17)
    w17e, _ = _read_zip(zip17e)

    # 64/64 LAZ stem boundary & monotonicity audit
    laz_files = sorted((DATA / "test" / "laz").glob("*.laz"))
    assert len(laz_files) == 64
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

        wg = w18[w18["TreeID"] == tid]
        wz = wg["Z"].values.astype(np.float64)
        assert len(wz) >= 1 and np.all(wz >= 0.0) and np.all(wz <= z_max + 0.10), f"{tid}: out-of-range whorl Z"
    print("64/64 LAZ Z-bound & monotonic stem audit PASSED!", flush=True)

    for tag, df in (("v17_pure", w17), ("v17_ext", w17e), ("v18_pure", w18)):
        df_s = df["TreeID"].map(src_of)
        c = {s: int((df_s == s).sum()) for s in ("FI", "SE", "NO")}
        print(f"  {tag:10s}: total={len(df):4d} | FI={c['FI']:4d} SE={c['SE']:3d} NO={c['NO']:3d}", flush=True)

    watch = ("226", "228", "223", "230", "317", "626", "west_008", "edge_006", "plot23_tree10", "plot21_tree2", "plot11_tree16")
    print("\n=== Watch-Tree Diff (v17_pure / v17_ext -> v18_pure) ===", flush=True)
    for tid in watch:
        z17 = np.sort(w17[w17["TreeID"] == tid]["Z"].values)
        z17e = np.sort(w17e[w17e["TreeID"] == tid]["Z"].values)
        z18 = np.sort(w18[w18["TreeID"] == tid]["Z"].values)
        ex = ""
        if tid == "west_008":
            ex = f" | >16m: {int((z17>16).sum())}/{int((z17e>16).sum())}->{int((z18>16).sum())}"
        elif tid == "edge_006":
            ex = f" | >8.8m: {int((z17>8.8).sum())}/{int((z17e>8.8).sum())}->{int((z18>8.8).sum())}"
        elif tid.startswith("plot"):
            ex = f" | top5m: {int((z17>z17.max()-5).sum())}->{int((z18>z18.max()-5).sum())}"
        print(f"  {tid:15s}: n={len(z17):3d}/{len(z17e):3d}->{len(z18):3d}{ex} | tail18={np.round(z18[-5:], 3).tolist()}", flush=True)

    # Zero intensity audit on all v18 source files
    v18_srcs = [
        "prep_geo_v18.py", "whorl_pointset3d.py", "whorl_attach3d_v2.py",
        "whorl_mv2d_v7.py", "whorl_1d_v18.py", "whorl_no3d_v18.py",
        "no_v18.py", "tls_v18.py", "build_v18.py",
    ]
    bad_int = []
    for fn in v18_srcs:
        p = ROOT / "src" / fn
        if p.exists():
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for i, line in enumerate(txt.splitlines(), 1):
                if re.search(r"las\.intensity|intensity\[", line) and not line.strip().startswith("#"):
                    bad_int.append(f"{fn}:{i}: {line.strip()}")
    assert not bad_int, f"Intensity access detected: {bad_int}"
    print("0% .laz intensity code audit PASSED across all v18 scripts!", flush=True)

    for tmp in ("cache_pset_v18", "cache_cyl_v18", "cache_mv_v18"):
        assert not (ROOT / tmp).exists(), f"Temporary cache {tmp} still exists!"
    tot_gb = sum(f.stat().st_size for f in ROOT.rglob("*") if f.is_file()) / (1024 ** 3)
    print(f"Workspace disk usage: {tot_gb:.3f} GB (< 11.5 GB)", flush=True)
    assert tot_gb < 11.5


if __name__ == "__main__":
    main()
