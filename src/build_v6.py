"""Merge upgraded NO specialist ensembles (v6_pure and v6_pfn) with v5's FI and SE heatmaps.

Produces preds/{oof,test_heat}_{v6_pure,v6_pfn}.npz on the exact 1-cm cache2 grid.
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ensemble import src_of


def build_split(split: str):
    pfx = "oof" if split == "train" else "test_heat"
    v5 = dict(np.load(ROOT / "preds" / f"{pfx}_v5.npz"))
    c2_dir = ROOT / "cache2" / split
    no_ms = {}
    for m in ["no_pure_ug1", "no_lgb5", "no_hgb5", "no_lr5", "no_lgb5_v2", "no_lgb4_v2", "no_hgb5_v2", "no_tabpfn_stack"]:
        no_ms[m] = dict(np.load(ROOT / "preds" / f"{pfx}_{m}.npz"))

    out_pure, out_pfn = {}, {}
    for k, hv5 in v5.items():
        if src_of(k) != "NO":
            out_pure[k] = hv5.astype(np.float32)
            out_pfn[k] = hv5.astype(np.float32)
            continue
        zb = np.load(c2_dir / f"{k}.npz")["zb"]
        tv2 = 0.45 * no_ms["no_lgb5_v2"][k] + 0.15 * no_ms["no_lgb4_v2"][k] + 0.40 * no_ms["no_hgb5_v2"][k]
        t12 = 0.55 * tv2 + 0.35 * (0.5 * no_ms["no_lgb5"][k] + 0.5 * no_ms["no_hgb5"][k]) + 0.10 * no_ms["no_lr5"][k]
        b1 = 0.25 * hv5 + 0.20 * no_ms["no_pure_ug1"][k] + 0.55 * t12
        bp = 0.85 * b1 + 0.15 * no_ms["no_tabpfn_stack"][k]
        # Zero ground-level bins (< 0.70 m; all NO GT whorls have Zmin >= 0.85 m)
        out_pure[k] = np.where(zb < 0.70, 0.0, b1).astype(np.float32)
        out_pfn[k] = np.where(zb < 0.70, 0.0, bp).astype(np.float32)

    np.savez_compressed(ROOT / "preds" / f"{pfx}_v6_pure.npz", **out_pure)
    np.savez_compressed(ROOT / "preds" / f"{pfx}_v6_pfn.npz", **out_pfn)
    print(f"Saved {pfx}_v6_pure.npz and {pfx}_v6_pfn.npz ({len(out_pure)} trees)", flush=True)


def main():
    build_split("train")
    build_split("test")


if __name__ == "__main__":
    main()
