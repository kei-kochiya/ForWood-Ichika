"""Build combined oof_v14_pure.npz and test_heat_v14_pure.npz from fi_v14, se_v14, and no_v11_pure."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def main():
    fi_oof = dict(np.load(ROOT / "preds" / "oof_fi_v14.npz"))
    se_oof = dict(np.load(ROOT / "preds" / "oof_se_v14.npz"))
    no_oof = dict(np.load(ROOT / "preds" / "oof_no_v11_pure.npz"))

    oof = {}
    oof.update({k: v.astype(np.float32) for k, v in fi_oof.items()})
    oof.update({k: v.astype(np.float32) for k, v in se_oof.items()})
    oof.update({k: v.astype(np.float32) for k, v in no_oof.items()})
    np.savez_compressed(ROOT / "preds" / "oof_v14_pure.npz", **oof)

    fi_te = dict(np.load(ROOT / "preds" / "test_heat_fi_v14.npz"))
    se_te = dict(np.load(ROOT / "preds" / "test_heat_se_v14.npz"))
    no_te = dict(np.load(ROOT / "preds" / "test_heat_no_v11_pure.npz"))

    te = {}
    te.update({k: v.astype(np.float32) for k, v in fi_te.items()})
    te.update({k: v.astype(np.float32) for k, v in se_te.items()})
    te.update({k: v.astype(np.float32) for k, v in no_te.items()})
    np.savez_compressed(ROOT / "preds" / "test_heat_v14_pure.npz", **te)

    print(
        f"Built v14_pure: OOF={len(oof)} (FI={len(fi_oof)}, SE={len(se_oof)}, NO={len(no_oof)}) | "
        f"TEST={len(te)} (FI={len(fi_te)}, SE={len(se_te)}, NO={len(no_te)})",
        flush=True,
    )


if __name__ == "__main__":
    main()
