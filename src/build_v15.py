"""Phase 2.3 / 5.1: Assemble Canonical v15_pure Whorl Detections and Merged Heatmaps.

Merges species-specific gated outputs (`whorls_{fi,se,no}_v15.csv`, preserving continuous
`0.001 m` Z on FI/SE and `0.0001 m` Z on NO) into `preds/whorls_v15_pure.csv`, and builds
split-aligned merged heatmap archives:
  - `preds/oof_v15_pure.npz`      (189 train trees, 5f OOF)
  - `preds/oof_v15_pure_grp.npz`  (189 train trees, Unseen-Group OOF)
  - `preds/test_heat_v15_pure.npz` (64 test trees)

Usage:
  e:\\coda\\.venv\\Scripts\\python.exe src/build_v15.py
"""
import os

os.environ["PYTHONWARNINGS"] = "ignore"

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
from ensemble import src_of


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


def main():
    test_ids = sorted(p.stem for p in (DATA / "test" / "laz").glob("*.laz"))
    assert len(test_ids) == 64, f"Expected 64 test laz files, found {len(test_ids)}"

    parts = []
    for src in ("fi", "se", "no"):
        p = ROOT / "preds" / f"whorls_{src}_v15.csv"
        df = pd.read_csv(p)
        df["TreeID"] = df["TreeID"].astype(str)
        parts.append(df)
    all_df = pd.concat(parts, ignore_index=True)

    # Sort monotonically by TreeID -> Z and reassign sequential whorl_number
    all_df = all_df.sort_values(["TreeID", "Z"], kind="mergesort").reset_index(drop=True)
    all_df["whorl_number"] = all_df.groupby("TreeID").cumcount() + 1

    got_ids = set(all_df["TreeID"].unique())
    missing = set(test_ids) - got_ids
    assert not missing, f"Missing test trees in whorls_v15_pure.csv: {missing}"
    assert not all_df.isna().any().any(), "NaNs found in whorls_v15_pure.csv"

    out_csv = ROOT / "preds" / "whorls_v15_pure.csv"
    all_df[["TreeID", "Z", "whorl_number"]].to_csv(out_csv, index=False)

    all_df["src"] = all_df["TreeID"].map(src_of)
    counts = {s: int((all_df["src"] == s).sum()) for s in ("FI", "SE", "NO")}
    print(f"Saved {out_csv} ({len(all_df)} whorls across {len(got_ids)}/64 trees | FI={counts['FI']} SE={counts['SE']} NO={counts['NO']})", flush=True)

    _merge_npz(
        ROOT / "preds" / "oof_v15_pure.npz",
        [ROOT / "preds" / "oof_fi_v15.npz", ROOT / "preds" / "oof_se_v15.npz", ROOT / "preds" / "oof_no_v15.npz"],
        expected_n=189,
    )
    _merge_npz(
        ROOT / "preds" / "oof_v15_pure_grp.npz",
        [ROOT / "preds" / "oof_fi_v15_grp.npz", ROOT / "preds" / "oof_se_v15_grp.npz", ROOT / "preds" / "oof_no_v15.npz"],
        expected_n=189,
    )
    _merge_npz(
        ROOT / "preds" / "test_heat_v15_pure.npz",
        [ROOT / "preds" / "test_heat_fi_v15.npz", ROOT / "preds" / "test_heat_se_v15.npz", ROOT / "preds" / "test_heat_no_v15.npz"],
        expected_n=64,
    )

    for nm in ("v15_whorl_meta.json", "v15_no_meta.json"):
        mp = ROOT / "preds" / nm
        if mp.exists():
            print(f"{nm}: {json.loads(mp.read_text())}", flush=True)


if __name__ == "__main__":
    main()
