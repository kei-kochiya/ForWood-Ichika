"""Phase 4C (v17): Assemble Canonical v17_pure Whorl Detections and Merged Heatmaps.

Merges species-specific outputs (`whorls_{fi,se}_v17.csv` and preserved verified
`whorls_no_v15.csv` from `v10_pure:gauss4`) into `preds/whorls_v17_pure.csv`, plus:
  - `preds/oof_v17_pure.npz`       (189 train trees, 5f OOF)
  - `preds/oof_v17_pure_grp.npz`   (189 train trees, Unseen-Group OOF)
  - `preds/test_heat_v17_pure.npz` (64 test trees)

Usage:
  e:\\coda\\.venv\\Scripts\\python.exe src/build_v17.py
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

    parts = [
        pd.read_csv(ROOT / "preds" / "whorls_fi_v17.csv"),
        pd.read_csv(ROOT / "preds" / "whorls_se_v17.csv"),
        pd.read_csv(ROOT / "preds" / "whorls_no_v15.csv"),
    ]
    for df in parts:
        df["TreeID"] = df["TreeID"].astype(str)
    all_df = pd.concat(parts, ignore_index=True)

    all_df = all_df.sort_values(["TreeID", "Z"], kind="mergesort").reset_index(drop=True)
    all_df["whorl_number"] = all_df.groupby("TreeID").cumcount() + 1

    got_ids = set(all_df["TreeID"].unique())
    missing = set(test_ids) - got_ids
    assert not missing, f"Missing test trees in whorls_v17_pure.csv: {missing}"
    assert not all_df.isna().any().any(), "NaNs found in whorls_v17_pure.csv"

    out_csv = ROOT / "preds" / "whorls_v17_pure.csv"
    all_df[["TreeID", "Z", "whorl_number"]].to_csv(out_csv, index=False)

    all_df["src"] = all_df["TreeID"].map(src_of)
    counts = {s: int((all_df["src"] == s).sum()) for s in ("FI", "SE", "NO")}
    print(
        f"Saved {out_csv} ({len(all_df)} whorls across {len(got_ids)}/64 trees | "
        f"FI={counts['FI']} SE={counts['SE']} NO={counts['NO']})",
        flush=True,
    )

    _merge_npz(
        ROOT / "preds" / "oof_v17_pure.npz",
        [ROOT / "preds" / "oof_fi_v17.npz", ROOT / "preds" / "oof_se_v17.npz", ROOT / "preds" / "oof_no_v15.npz"],
        expected_n=189,
    )
    _merge_npz(
        ROOT / "preds" / "oof_v17_pure_grp.npz",
        [ROOT / "preds" / "oof_fi_v17_grp.npz", ROOT / "preds" / "oof_se_v17_grp.npz", ROOT / "preds" / "oof_no_v15.npz"],
        expected_n=189,
    )
    _merge_npz(
        ROOT / "preds" / "test_heat_v17_pure.npz",
        [ROOT / "preds" / "test_heat_fi_v17.npz", ROOT / "preds" / "test_heat_se_v17.npz", ROOT / "preds" / "test_heat_no_v15.npz"],
        expected_n=64,
    )

    mp = ROOT / "preds" / "v17_whorl_meta.json"
    if mp.exists():
        print(f"v17_whorl_meta.json: {json.loads(mp.read_text())}", flush=True)


if __name__ == "__main__":
    main()
