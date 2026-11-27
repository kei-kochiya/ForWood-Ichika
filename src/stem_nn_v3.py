import os

os.environ["PYTHONWARNINGS"] = "ignore"

import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

torch.backends.cudnn.benchmark = False

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import eval_stem as ES
import eval_stem_v7 as EV7
import stem_diam as SD
import stem_nn as SNN
import stem_nn_v2 as SNN2
import stem_v3 as S3


def main():
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"StemCurveNet v3 device={dev}", flush=True)
    trees = SD.load("train")
    test = SD.load("test")
    refs2, _ = ES.read_refs(ES.V2)
    c2_tr = S3.load_c2("train")
    c2_te = S3.load_c2("test")

    fise_tr = sorted([t for t in trees if SD.source_of(t) in ("FI", "SE") and t in refs2])
    fise_te = sorted([t for t in test if SD.source_of(t) in ("FI", "SE")])
    qp_tr = S3.extract_fise_qprof("train", fise_tr, c2_tr)
    qp_te = S3.extract_fise_qprof("test", fise_te, c2_te)

    cyl4_tr = np.load(ROOT / "preds" / "stem_cyl_v4_train.npz")
    cyl4_te = np.load(ROOT / "preds" / "stem_cyl_v4_test.npz")
    oof_w = dict(np.load(ROOT / "preds" / "oof_v14_pure.npz"))
    te_w = dict(np.load(ROOT / "preds" / "test_heat_v14_pure.npz"))

    items_all = {}
    for tid in fise_tr:
        X, b, m = SNN2.build_fise_v2_tensor(tid, trees[tid], cyl4_tr, cyl4_tr, qp_tr[tid], oof_w[tid])
        items_all[tid] = (X, b, m, trees[tid])
    for tid in fise_te:
        X, b, m = SNN2.build_fise_v2_tensor(tid, test[tid], cyl4_te, cyl4_te, qp_te[tid], te_w[tid])
        items_all[tid] = (X, b, m, test[tid])

    # 1. 5-fold CV + 5-fold bagged test predictions (matches 5f OOF distribution 1-to-1)
    profs_5f = {}
    te_acc = {t: [] for t in fise_te}
    split_5f = {t: zlib.crc32(t.encode()) % 5 for t in fise_tr}
    for sv in sorted(set(split_5f.values())):
        tr = [t for t in fise_tr if split_5f[t] != sv]
        va = [t for t in fise_tr if split_5f[t] == sv]
        fold_preds = SNN.train_predict_split(tr, va + fise_te, items_all, refs2, epochs=95, seeds=(0, 1, 2), dev=dev)
        for t in va:
            profs_5f[t] = fold_preds[t]
        for t in fise_te:
            te_acc[t].append(fold_preds[t][1])

    profs_te = {}
    for t in fise_te:
        zz = ES.grid(test[t], 0.5)
        D_avg = np.mean(te_acc[t], axis=0)
        profs_te[t] = (zz, ES.iso_dec(np.maximum(D_avg, 0.005), np.ones(len(zz))))

    for src in ("FI", "SE"):
        e = np.concatenate([ES.eval_points(refs2[t], profs_5f[t])[0] for t in fise_tr if SD.source_of(t) == src])
        print(f"  StemCurveNet-v3 5f  {src}: rmse={np.sqrt(np.mean(e**2)):.5f} bias={np.mean(e):+.5f}", flush=True)

    # 2. Unseen-Group LOPO/LOSO CV
    profs_grp = {}
    split_grp = {t: EV7.group_of(t) for t in fise_tr}
    for sv in sorted(set(split_grp.values())):
        tr = [t for t in fise_tr if split_grp[t] != sv]
        va = [t for t in fise_tr if split_grp[t] == sv]
        profs_grp.update(SNN.train_predict_split(tr, va, items_all, refs2, epochs=95, seeds=(0, 1, 2), dev=dev))

    for src in ("FI", "SE"):
        e = np.concatenate([ES.eval_points(refs2[t], profs_grp[t])[0] for t in fise_tr if SD.source_of(t) == src])
        print(f"  StemCurveNet-v3 grp {src}: rmse={np.sqrt(np.mean(e**2)):.5f} bias={np.mean(e):+.5f}", flush=True)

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
    np.savez_compressed(ROOT / "preds" / "stem_nn_v3.npz", **save_d)
    print(f"Saved preds/stem_nn_v3.npz in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
