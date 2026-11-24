"""Phase 1.3b: Upgraded 1D Monotone Neural Taper Network (StemCurveNet v2) fusing stem_cyl_v2,
intensity-gated bark & relaxed upper-crown fits (stem_cyl_v3), and 3D occupied voxel CPA/volume.

Saves preds/stem_nn_v2.npz (strict 5f, Unseen-Group, and full-train test predictions).
Usage: python src/stem_nn_v2.py --save
"""
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import eval_stem as ES
import eval_stem_v7 as EV7
import stem_diam as SD
import stem_nn as SNN
import stem_v3 as S3


DZ = SNN.DZ
MAX_LEN = SNN.MAX_LEN


def build_fise_v2_tensor(tid, t, cyl2_d, cyl3_d, qp_t, whorl_h, grid_z=None):
    if grid_z is None:
        grid_z = np.arange(0.0, MAX_LEN * DZ - 1e-6, DZ)
    X1, tap_adapt, mask = SNN.build_fise_tree_tensor(tid, t, cyl2_d, qp_t, whorl_h, grid_z)
    gz = cyl2_d[f"{tid}_gz"]
    f3 = cyl3_d[f"{tid}_f3"]  # 17 cols
    g3 = cyl3_d[f"{tid}_g3"]  # 4 cols: [sqrt_vox25, sqrt_cpa25, il_p25, il_p50]
    f3_i = np.column_stack([np.interp(grid_z, gz, f3[:, j]) for j in range(f3.shape[1])])
    H = float(t["H"])
    rem = np.clip((H - grid_z) / max(0.75 * H, 0.5), 0.0, 2.0)

    extra = np.column_stack([
        f3_i[:, 4] - tap_adapt,     # c50_wood diff
        f3_i[:, 5] - tap_adapt,     # c35_wood diff
        f3_i[:, 7] - tap_adapt,     # env_wood diff
        f3_i[:, 8] - tap_adapt,     # c50_rel diff
        f3_i[:, 11] - tap_adapt,    # env_rel diff
        f3_i[:, 2] - tap_adapt,     # cmed_sc diff
        f3_i[:, 6],                 # wood_frac
        f3_i[:, 10],                # az_rel
        f3_i[:, 13],                # i_bark_norm
        f3_i[:, 14],                # i_out_diff
        f3_i[:, 15] / 5.0,          # sqrt_vox25 above z
        f3_i[:, 16] / 5.0,          # sqrt_cpa25 above z
        (g3[1] / 5.0) * (rem ** 0.72),
    ]).astype(np.float32) * mask[:, None]
    return np.hstack([X1, extra]).astype(np.float32), tap_adapt, mask


def main():
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"StemCurveNet v2 device={dev}", flush=True)
    trees = SD.load("train")
    test = SD.load("test")
    refs2, _ = ES.read_refs(ES.V2)
    c2_tr = S3.load_c2("train")
    fise_tr = sorted([t for t in trees if SD.source_of(t) in ("FI", "SE") and t in refs2])
    qp_tr = S3.extract_fise_qprof("train", fise_tr, c2_tr)
    cyl2_tr = np.load(ROOT / "preds" / "stem_cyl_v2_train.npz")
    cyl3_tr = np.load(ROOT / "preds" / "stem_cyl_v3_train.npz")
    oof_w = dict(np.load(ROOT / "preds" / "oof_v11_pure.npz"))

    items = {}
    for tid in fise_tr:
        X, b, m = build_fise_v2_tensor(tid, trees[tid], cyl2_tr, cyl3_tr, qp_tr[tid], oof_w[tid])
        items[tid] = (X, b, m, trees[tid])

    profs_5f = {}
    split_5f = {t: zlib.crc32(t.encode()) % 5 for t in fise_tr}
    for sv in sorted(set(split_5f.values())):
        tr = [t for t in fise_tr if split_5f[t] != sv]
        va = [t for t in fise_tr if split_5f[t] == sv]
        profs_5f.update(SNN.train_predict_split(tr, va, items, refs2, epochs=95, seeds=(0, 1, 2), dev=dev))
    for src in ("FI", "SE"):
        e = np.concatenate([ES.eval_points(refs2[t], profs_5f[t])[0] for t in fise_tr if SD.source_of(t) == src])
        print(f"  StemCurveNet-v2 5f  {src}: rmse={np.sqrt(np.mean(e**2)):.5f} bias={np.mean(e):+.5f}", flush=True)

    profs_grp = {}
    split_grp = {t: EV7.group_of(t) for t in fise_tr}
    for sv in sorted(set(split_grp.values())):
        tr = [t for t in fise_tr if split_grp[t] != sv]
        va = [t for t in fise_tr if split_grp[t] == sv]
        profs_grp.update(SNN.train_predict_split(tr, va, items, refs2, epochs=95, seeds=(0, 1, 2), dev=dev))
    for src in ("FI", "SE"):
        e = np.concatenate([ES.eval_points(refs2[t], profs_grp[t])[0] for t in fise_tr if SD.source_of(t) == src])
        print(f"  StemCurveNet-v2 grp {src}: rmse={np.sqrt(np.mean(e**2)):.5f} bias={np.mean(e):+.5f}", flush=True)

    c2_te = S3.load_c2("test")
    fise_te = sorted([t for t in test if SD.source_of(t) in ("FI", "SE")])
    qp_te = S3.extract_fise_qprof("test", fise_te, c2_te)
    cyl2_te = np.load(ROOT / "preds" / "stem_cyl_v2_test.npz")
    cyl3_te = np.load(ROOT / "preds" / "stem_cyl_v3_test.npz")
    te_w = dict(np.load(ROOT / "preds" / "test_heat_v11_pure.npz"))
    items_all = dict(items)
    for tid in fise_te:
        X, b, m = build_fise_v2_tensor(tid, test[tid], cyl2_te, cyl3_te, qp_te[tid], te_w[tid])
        items_all[tid] = (X, b, m, test[tid])
    profs_te = SNN.train_predict_split(fise_tr, fise_te, items_all, refs2, epochs=95, seeds=(0, 1, 2), dev=dev)

    save_d = {}
    for tid, (zz, D) in profs_5f.items():
        save_d[f"5f_z_{tid}"] = zz.astype(np.float32)
        save_d[f"5f_d_{tid}"] = D.astype(np.float32)
    for tid, (zz, D) in profs_grp.items():
        save_d[f"grp_z_{tid}"] = zz.astype(np.float32)
        save_d[f"grp_d_{tid}"] = D.astype(np.float32)
    for tid, (zz, D) in profs_te.items():
        save_d[f"te_z_{tid}"] = zz.astype(np.float32)
        save_d[f"te_d_{tid}"] = D.astype(np.float32)
    np.savez_compressed(ROOT / "preds" / "stem_nn_v2.npz", **save_d)
    print(f"Saved preds/stem_nn_v2.npz in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
