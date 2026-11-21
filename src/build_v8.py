"""Merge upgraded FI (0.80*v5 + 0.10*se_ug1 + 0.10*cn_rm1), SE (clean 3-bug-fix TLS-LR), and NO (v6) -> v8."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ensemble import src_of


def build_split(split: str):
    pfx = "oof" if split == "train" else "test_heat"
    c2_dir = ROOT / "cache2" / split
    v5 = dict(np.load(ROOT / "preds" / f"{pfx}_v5.npz"))
    se_ug1 = dict(np.load(ROOT / "preds" / f"{pfx}_se_ug1.npz"))
    cn_rm1 = dict(np.load(ROOT / "preds" / f"{pfx}_cn_rm1.npz"))
    v6_pure = dict(np.load(ROOT / "preds" / f"{pfx}_v6_pure.npz"))
    v6_pfn = dict(np.load(ROOT / "preds" / f"{pfx}_v6_pfn.npz"))
    se_v8 = dict(np.load(ROOT / "preds" / f"{pfx}_se_v8.npz"))

    out_pure, out_pfn = {}, {}
    for k in sorted(v6_pure):
        zb = np.load(c2_dir / f"{k}.npz")["zb"]
        s = src_of(k)
        if s == "FI":
            h = (0.80 * v5[k] + 0.10 * se_ug1[k] + 0.10 * cn_rm1[k]).astype(np.float32)
            assert len(h) == len(zb), f"Length mismatch on FI {k}: {len(h)} vs {len(zb)}"
            out_pure[k] = h
            out_pfn[k] = h
        elif s == "SE":
            h = np.asarray(se_v8[k], np.float32)
            assert len(h) == len(zb), f"Length mismatch on SE {k}: {len(h)} vs {len(zb)}"
            out_pure[k] = h
            out_pfn[k] = h
        else:
            out_pure[k] = np.asarray(v6_pure[k], np.float32)
            out_pfn[k] = np.asarray(v6_pfn[k], np.float32)
            assert len(out_pure[k]) == len(zb) and len(out_pfn[k]) == len(zb)

    np.savez_compressed(ROOT / "preds" / f"{pfx}_v8_pure.npz", **out_pure)
    np.savez_compressed(ROOT / "preds" / f"{pfx}_v8_pfn.npz", **out_pfn)
    print(f"Saved {pfx}_v8_pure.npz and {pfx}_v8_pfn.npz ({len(out_pure)} trees)", flush=True)


def main():
    build_split("train")
    build_split("test")


if __name__ == "__main__":
    main()
