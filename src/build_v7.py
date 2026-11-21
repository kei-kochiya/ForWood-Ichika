"""Merge v5 FI, v6 NO, and v7 SE into preds/{oof,test_heat}_v7_{pure,pfn}.npz."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ensemble import src_of


def build_split(split: str):
    pfx = "oof" if split == "train" else "test_heat"
    v6_pure = dict(np.load(ROOT / "preds" / f"{pfx}_v6_pure.npz"))
    v6_pfn = dict(np.load(ROOT / "preds" / f"{pfx}_v6_pfn.npz"))
    se_pure = dict(np.load(ROOT / "preds" / f"{pfx}_se_v7_pure.npz"))
    se_pfn = dict(np.load(ROOT / "preds" / f"{pfx}_se_v7_pfn.npz"))

    out_pure, out_pfn = {}, {}
    for k in v6_pure:
        if src_of(k) == "SE":
            out_pure[k] = np.asarray(se_pure[k], np.float32)
            out_pfn[k] = np.asarray(se_pfn[k], np.float32)
        else:
            out_pure[k] = np.asarray(v6_pure[k], np.float32)
            out_pfn[k] = np.asarray(v6_pfn[k], np.float32)

    np.savez_compressed(ROOT / "preds" / f"{pfx}_v7_pure.npz", **out_pure)
    np.savez_compressed(ROOT / "preds" / f"{pfx}_v7_pfn.npz", **out_pfn)
    print(f"Saved {pfx}_v7_pure.npz and {pfx}_v7_pfn.npz ({len(out_pure)} trees)", flush=True)


def main():
    build_split("train")
    build_split("test")


if __name__ == "__main__":
    main()
