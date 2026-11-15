"""Verify final submission CSVs and zip archive schema against test dataset requirements."""
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def verify_zip(zip_path: Path):
    test_ids = sorted(p.stem for p in (ROOT / "data/ST_WhorlDetection_StemEstimation/test/laz").glob("*.laz"))
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        print("ZIP contents:", names)
        assert "branch_references.csv" in names, "Missing branch_references.csv"
        assert "stem_references.csv" in names, "Missing stem_references.csv"
        with zf.open("branch_references.csv") as f:
            w = pd.read_csv(f)
        with zf.open("stem_references.csv") as f:
            s = pd.read_csv(f)

    w["TreeID"] = w["TreeID"].astype(str)
    s["TreeID"] = s["TreeID"].astype(str)
    assert list(w.columns) == ["TreeID", "Z", "whorl_number"], f"Bad whorl cols: {w.columns}"
    assert list(s.columns) == ["TreeID", "Z", "D"], f"Bad stem cols: {s.columns}"
    assert not w.isna().any().any(), "NaNs in whorl_detections.csv"
    assert not s.isna().any().any(), "NaNs in stem_profiles.csv"
    w_ids = set(w["TreeID"].unique())
    s_ids = set(s["TreeID"].unique())
    missing_w = set(test_ids) - w_ids
    missing_s = set(test_ids) - s_ids
    print(f"Whorls: {len(w)} rows across {len(w_ids)}/{len(test_ids)} trees (missing {len(missing_w)})")
    print(f"Stem:   {len(s)} rows across {len(s_ids)}/{len(test_ids)} trees (missing {len(missing_s)})")
    assert not missing_s, f"Missing stem trees: {missing_s}"
    for tid, g in w.groupby("TreeID"):
        z = g["Z"].values
        assert np.all(np.diff(z) >= 0), f"Non-sorted Z in {tid}"
        assert list(g["whorl_number"]) == list(range(1, len(g) + 1)), f"Bad whorl_number in {tid}"
    for tid, g in s.groupby("TreeID"):
        d = g["D"].values
        assert np.all(np.isfinite(d)) and np.all(d > 0) and np.all(d < 2.0), f"Invalid D in {tid}"
    print("ALL SUBMISSION SCHEMA CHECKS PASSED!")


if __name__ == "__main__":
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "submissions/sub_v2_hybrid_0439.zip"
    verify_zip(p)
