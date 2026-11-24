"""Merge intensity-free Dual-CV-verified FI (v13), SE (v13), and NO (v10/v11 pure) heatmaps -> preds/{oof,test_heat}_v13_pure.npz."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ensemble import src_of


def build_split(split: str):
    pfx = "oof" if split == "train" else "test_heat"
    c2_dir = ROOT / "cache2" / split
    fi = dict(np.load(ROOT / "preds" / f"{pfx}_fi_v13.npz"))
    se = dict(np.load(ROOT / "preds" / f"{pfx}_se_v13.npz"))
    no = dict(np.load(ROOT / "preds" / f"{pfx}_no_v11_pure.npz"))

    all_ids = sorted(list(fi) + list(se) + list(no))
    out = {}
    for k in all_ids:
        zb = np.load(c2_dir / f"{k}.npz")["zb"]
        s = src_of(k)
        if s == "FI":
            h = np.asarray(fi[k], np.float32)
        elif s == "SE":
            h = np.asarray(se[k], np.float32)
        else:
            h = np.asarray(no[k], np.float32)
        assert len(h) == len(zb), f"Length mismatch on {k}: {len(h)} vs {len(zb)}"
        assert not np.any(np.isnan(h)), f"NaN detected on {k}"
        out[k] = h

    out_p = ROOT / "preds" / f"{pfx}_v13_pure.npz"
    np.savez_compressed(out_p, **out)
    print(f"Saved {out_p} ({len(out)} trees)", flush=True)


def main():
    build_split("train")
    build_split("test")


if __name__ == "__main__":
    main()
