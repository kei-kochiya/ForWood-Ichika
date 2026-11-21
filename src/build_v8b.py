"""Merge pure v5 FI (live 0.717) + se_v8 SE (live 0.573) + v6_pure NO (live 0.082) -> v8b_pure."""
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
    se_v8 = dict(np.load(ROOT / "preds" / f"{pfx}_se_v8.npz"))
    v6_pure = dict(np.load(ROOT / "preds" / f"{pfx}_v6_pure.npz"))

    out = {}
    for k in sorted(v5):
        zb = np.load(c2_dir / f"{k}.npz")["zb"]
        s = src_of(k)
        if s == "FI":
            h = np.asarray(v5[k], np.float32)
        elif s == "SE":
            h = np.asarray(se_v8[k], np.float32)
        else:
            h = np.asarray(v6_pure[k], np.float32)
        assert len(h) == len(zb), f"Length mismatch on {k}: {len(h)} vs {len(zb)}"
        out[k] = h

    np.savez_compressed(ROOT / "preds" / f"{pfx}_v8b_pure.npz", **out)
    print(f"Saved {pfx}_v8b_pure.npz ({len(out)} trees)", flush=True)


def main():
    build_split("train")
    build_split("test")


if __name__ == "__main__":
    main()
