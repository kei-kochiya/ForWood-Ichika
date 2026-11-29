"""Phase 4.2: Dual-CV StemCurveNet-v4 (FI/SE with c5 + wood3d + v15 whorls) & StemCurveNet-NO.

Trains two GPU neural stem-profile models strictly under BOTH 5-fold Tree-CV and Unseen-Group CV:
  1. `StemCurveNet-v4` (`preds/stem_nn_v4.npz`) for FI & SE:
     Extends `StemCurveNet-v3` with 14 `stem_cyl_v5` features (`c50_w3d`, caliper widths, sway ecc,
     wood fraction), 4 relative caliper deltas vs prior `b`, 4 `wood3d_prof` channels, and 2 `v15`
     whorl heatmap channels (split-matched `oof_*_v15` for 5f/test, `oof_*_v15_grp` for LOPO/LOSO).
  2. `StemCurveNet-NO` (`preds/stem_nn_no.npz`) for UAV NO:
     Combines `no_feats`, `no_pipe17_feats`, `no_v3_feats`, `no_dir_feats`, split-clean Stage-1
     priors (`5f` vs `16-plot LOPO`), and `v15` NO whorl heatmap channels.

Usage:
  e:\\coda\\.venv\\Scripts\\python.exe src/stem_nn_v4.py
"""
import os

os.environ["PYTHONWARNINGS"] = "ignore"

import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

torch.backends.cudnn.benchmark = False

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import eval_stem as ES
import eval_stem_v7 as EV7
import eval_stem_var as EV
import stem_diam as SD
import stem_nn as SNN
import stem_nn_v2 as SNN2
import stem_v11 as S11
import stem_v3 as S3
import stem_v7 as S7
import stem_v9 as S9

MAX_LEN = SNN2.MAX_LEN
DZ = SNN2.DZ
GRID_Z = np.arange(0.0, MAX_LEN * DZ - 1e-6, DZ, dtype=np.float64)


def _merge_v15_heats(mode: str):
    if mode == "5f":
        fi = dict(np.load(ROOT / "preds" / "oof_fi_v15.npz"))
        se = dict(np.load(ROOT / "preds" / "oof_se_v15.npz"))
    elif mode == "grp":
        fi = dict(np.load(ROOT / "preds" / "oof_fi_v15_grp.npz"))
        se = dict(np.load(ROOT / "preds" / "oof_se_v15_grp.npz"))
    else:
        fi = dict(np.load(ROOT / "preds" / "test_heat_fi_v15.npz"))
        se = dict(np.load(ROOT / "preds" / "test_heat_se_v15.npz"))
    merged = {}
    merged.update(fi)
    merged.update(se)
    return merged


def _whorl_feats_1d(wh: np.ndarray, zb_h: np.ndarray, grid_z: np.ndarray, mask: np.ndarray) -> np.ndarray:
    w_z = np.interp(grid_z, zb_h.astype(np.float64), np.asarray(wh, dtype=np.float64)) * mask
    # Cumulative whorl energy from tree top down (correlates with branching cumsum & taper steps)
    rev_cum = np.cumsum(w_z[::-1])[::-1] * 0.05
    return np.column_stack([w_z, rev_cum]).astype(np.float32)


def build_fise_v4_tensor(tid, t, cyl4_d, cyl5_d, w3d_d, qp_t, whorl_h, zb_h):
    X2, b, mask = SNN2.build_fise_v2_tensor(tid, t, cyl4_d, cyl4_d, qp_t, whorl_h, GRID_Z)

    gz5 = cyl5_d[f"{tid}_gz"].astype(np.float64)
    f5 = cyl5_d[f"{tid}_v5_f"].astype(np.float64)
    f5_g = np.column_stack([np.interp(GRID_Z, gz5, f5[:, j]) for j in range(f5.shape[1])]) * mask[:, None]

    # Relative bark-caliper & w3d deltas anchored to prior baseline `b`
    deltas = np.column_stack([
        f5_g[:, 0] - b,    # c50_w3d - b
        f5_g[:, 12] - b,   # env_w3d - b
        f5_g[:, 3] - b,    # d_cal_min - b
        f5_g[:, 4] - b,    # d_cal_p15 - b
    ]) * mask[:, None]

    w_zb = w3d_d[f"{tid}_zb"].astype(np.float64)
    w_W = w3d_d[f"{tid}_W"].astype(np.float64)
    w_sel = np.column_stack([np.interp(GRID_Z, w_zb, w_W[:, c]) for c in (0, 1, 8, 5)]) * mask[:, None]

    wf = _whorl_feats_1d(whorl_h, zb_h, GRID_Z, mask) * mask[:, None]
    X = np.concatenate([X2, f5_g, deltas, w_sel, wf], axis=1).astype(np.float32)
    assert np.all(np.isfinite(X)), f"Non-finite v4 tensor on {tid}"
    return X, b.astype(np.float32), mask.astype(np.float32)


def _fit_stage1_priors(trees, test, refs2, r, tids_eval_tr, tids_eval_te):
    tids_all = sorted(trees)
    X8, y8, _, g8, _ = SD.train_rows(trees, r)
    hx_l, hy_l, hg_l = [], [], []
    for tid, gr in r.groupby("TreeID"):
        if tid in trees:
            hx_l.append(EV.honly_feats(trees[tid], tid, gr.Z.values))
            hy_l.append(gr.D.values)
            hg_l += [tid] * len(gr)
    Xh, yh = np.vstack(hx_l), np.concatenate(hy_l)

    def _fit_hgb(m_tr):
        return HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
            min_samples_leaf=20, l2_regularization=1.0, random_state=0,
        ).fit(Xh[m_tr], yh[m_tr])

    # 1. 5-fold Stage-1 + 5-fold bagged test priors
    fold_t = {t: zlib.crc32(t.encode()) % 5 for t in tids_all}
    f8 = np.array([fold_t[t] for t in g8])
    fh = np.array([fold_t[t] for t in hg_l])
    m8_5 = [SD.model().fit(X8[f8 != k], y8[f8 != k]) for k in range(5)]
    mh_5 = [_fit_hgb(fh != k) for k in range(5)]

    pri5 = {}
    for t in tids_eval_tr:
        f = fold_t[t]
        F8, df = SD.feats(trees[t], t, GRID_Z)
        d8 = np.maximum(df + m8_5[f].predict(F8), 0.005)
        dh = np.maximum(mh_5[f].predict(EV.honly_feats(trees[t], t, GRID_Z)), 0.005)
        pri5[t] = (d8, dh)

    prite = {}
    for t in tids_eval_te:
        F8, df = SD.feats(test[t], t, GRID_Z)
        d8 = np.mean([np.maximum(df + m.predict(F8), 0.005) for m in m8_5], axis=0)
        dh = np.mean([np.maximum(m.predict(EV.honly_feats(test[t], t, GRID_Z)), 0.005) for m in mh_5], axis=0)
        prite[t] = (d8, dh)

    # 2. Group-LOPO Stage-1 priors (strictly holds out each NO plot)
    grp_t = {t: EV7.group_of(t) for t in tids_all}
    g8_grp = np.array([grp_t[t] for t in g8])
    gh_grp = np.array([grp_t[t] for t in hg_l])
    prigrp = {}
    no_groups = sorted({grp_t[t] for t in tids_eval_tr})
    for g_val in no_groups:
        m8_g = SD.model().fit(X8[g8_grp != g_val], y8[g8_grp != g_val])
        mh_g = _fit_hgb(gh_grp != g_val)
        for t in tids_eval_tr:
            if grp_t[t] != g_val:
                continue
            F8, df = SD.feats(trees[t], t, GRID_Z)
            d8 = np.maximum(df + m8_g.predict(F8), 0.005)
            dh = np.maximum(mh_g.predict(EV.honly_feats(trees[t], t, GRID_Z)), 0.005)
            prigrp[t] = (d8, dh)

    return pri5, prigrp, prite


def build_no_tensor(tid, t, no_rich_t, c4_no, nv3_no, d8, dh, whorl_h, zb_h):
    H = float(t["H"])
    mask = (GRID_Z <= H + 0.50).astype(np.float32)
    Fs3 = S3.no_feats(t, no_rich_t, GRID_Z, d8, dh)
    F17 = S7.no_pipe17_feats(tid, t, no_rich_t, c4_no, GRID_Z, d8, dh)
    Fv3 = S9.no_v3_feats(tid, t, no_rich_t, nv3_no, GRID_Z, d8, dh)
    Fnd = S11.no_dir_feats(F17, Fv3)
    wf = _whorl_feats_1d(whorl_h, zb_h, GRID_Z, mask)
    X = np.concatenate([Fs3, F17, Fv3, Fnd, wf], axis=1).astype(np.float32) * mask[:, None]
    b = ES.iso_dec(np.maximum(0.6 * d8 + 0.4 * dh, 0.005), np.ones(len(GRID_Z))).astype(np.float32)
    assert np.all(np.isfinite(X)) and np.all(np.isfinite(b)), f"Non-finite NO tensor on {tid}"
    return X, b, mask


def _save_nn_npz(path: Path, profs_5f, profs_grp, profs_te):
    save_d = {}
    for pfx, profs in (("5f", profs_5f), ("grp", profs_grp), ("te", profs_te)):
        for tid, (zz, D) in profs.items():
            save_d[f"{pfx}_z_{tid}"] = zz.astype(np.float32)
            save_d[f"{pfx}_d_{tid}"] = D.astype(np.float32)
    np.savez_compressed(path, **save_d)


def main():
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"stem_nn_v4 device={dev}", flush=True)

    trees = SD.load("train")
    test = SD.load("test")
    refs2, r = ES.read_refs(ES.V2)
    c2_tr = S3.load_c2("train")
    c2_te = S3.load_c2("test")

    # ------------------------------------------------------------------
    # PART 1: StemCurveNet-v4 (FI & SE)
    # ------------------------------------------------------------------
    fise_tr = sorted(t for t in trees if SD.source_of(t) in ("FI", "SE") and t in refs2)
    fise_te = sorted(t for t in test if SD.source_of(t) in ("FI", "SE"))
    qp_tr = S3.extract_fise_qprof("train", fise_tr, c2_tr)
    qp_te = S3.extract_fise_qprof("test", fise_te, c2_te)

    c4_tr = dict(np.load(ROOT / "preds" / "stem_cyl_v4_train.npz"))
    c4_te = dict(np.load(ROOT / "preds" / "stem_cyl_v4_test.npz"))
    c5_tr = dict(np.load(ROOT / "preds" / "stem_cyl_v5_train.npz"))
    c5_te = dict(np.load(ROOT / "preds" / "stem_cyl_v5_test.npz"))
    w3_tr = dict(np.load(ROOT / "preds" / "wood3d_prof_train.npz"))
    w3_te = dict(np.load(ROOT / "preds" / "wood3d_prof_test.npz"))
    wh5_tr = _merge_v15_heats("5f")
    whg_tr = _merge_v15_heats("grp")
    wh_te = _merge_v15_heats("test")

    items_5f = {}
    items_grp = {}
    for tid in fise_tr:
        zb_t = c2_tr[tid]["zb"]
        X5, b5, m5 = build_fise_v4_tensor(tid, trees[tid], c4_tr, c5_tr, w3_tr, qp_tr[tid], wh5_tr[tid], zb_t)
        Xg, bg, mg = build_fise_v4_tensor(tid, trees[tid], c4_tr, c5_tr, w3_tr, qp_tr[tid], whg_tr[tid], zb_t)
        items_5f[tid] = (X5, b5, m5, trees[tid])
        items_grp[tid] = (Xg, bg, mg, trees[tid])
    for tid in fise_te:
        zb_t = c2_te[tid]["zb"]
        Xt, bt, mt = build_fise_v4_tensor(tid, test[tid], c4_te, c5_te, w3_te, qp_te[tid], wh_te[tid], zb_t)
        items_5f[tid] = (Xt, bt, mt, test[tid])

    split_5f = {t: zlib.crc32(t.encode()) % 5 for t in fise_tr}
    profs_5f = {}
    te_acc = {t: [] for t in fise_te}
    for sv in range(5):
        tr = [t for t in fise_tr if split_5f[t] != sv]
        va = [t for t in fise_tr if split_5f[t] == sv]
        fp = SNN.train_predict_split(tr, va + fise_te, items_5f, refs2, epochs=95, seeds=(0, 1, 2), dev=dev)
        for t in va:
            profs_5f[t] = fp[t]
        for t in fise_te:
            te_acc[t].append(fp[t][1])

    profs_te = {}
    for t in fise_te:
        zz = ES.grid(test[t], 0.5)
        D_avg = np.mean(te_acc[t], axis=0)
        profs_te[t] = (zz, ES.iso_dec(np.maximum(D_avg, 0.005), np.ones(len(zz))))

    split_grp = {t: EV7.group_of(t) for t in fise_tr}
    profs_grp = {}
    for sv in sorted(set(split_grp.values())):
        tr = [t for t in fise_tr if split_grp[t] != sv]
        va = [t for t in fise_tr if split_grp[t] == sv]
        profs_grp.update(SNN.train_predict_split(tr, va, items_grp, refs2, epochs=95, seeds=(0, 1, 2), dev=dev))

    for src in ("FI", "SE"):
        e5 = np.concatenate([ES.eval_points(refs2[t], profs_5f[t])[0] for t in fise_tr if SD.source_of(t) == src])
        eg = np.concatenate([ES.eval_points(refs2[t], profs_grp[t])[0] for t in fise_tr if SD.source_of(t) == src])
        print(
            f"  StemCurveNet-v4 {src} | 5f rmse={np.sqrt(np.mean(e5**2)):.5f} bias={np.mean(e5):+.5f} | "
            f"grp rmse={np.sqrt(np.mean(eg**2)):.5f} bias={np.mean(eg):+.5f}",
            flush=True,
        )
    _save_nn_npz(ROOT / "preds" / "stem_nn_v4.npz", profs_5f, profs_grp, profs_te)

    # ------------------------------------------------------------------
    # PART 2: StemCurveNet-NO (UAV NO)
    # ------------------------------------------------------------------
    no_tr = sorted(t for t in trees if SD.source_of(t) == "NO" and t in refs2)
    no_te = sorted(t for t in test if SD.source_of(t) == "NO")
    no_d_tr = S3.extract_no_rich("train", no_tr, c2_tr)
    no_d_te = S3.extract_no_rich("test", no_te, c2_te)
    c4_no_tr = dict(np.load(ROOT / "preds" / "no_stem_c4_train.npz"))
    c4_no_te = dict(np.load(ROOT / "preds" / "no_stem_c4_test.npz"))
    for tid in no_te:
        g_arr = c4_no_te[f"{tid}_g"].copy()
        g_arr[13] = min(float(g_arr[13]), 0.20)
        c4_no_te[f"{tid}_g"] = g_arr
    nv3_tr = dict(np.load(ROOT / "preds" / "no_stem_v3_train.npz"))
    nv3_te = dict(np.load(ROOT / "preds" / "no_stem_v3_test.npz"))
    wno_tr = dict(np.load(ROOT / "preds" / "oof_no_v15.npz"))
    wno_te = dict(np.load(ROOT / "preds" / "test_heat_no_v15.npz"))

    pri5, prigrp, prite = _fit_stage1_priors(trees, test, refs2, r, no_tr, no_te)
    no_items_5f, no_items_grp = {}, {}
    for t in no_tr:
        zb_n = np.load(ROOT / "cache_no" / "train" / f"{t}.npz")["zb"]
        no_items_5f[t] = build_no_tensor(t, trees[t], no_d_tr[t], c4_no_tr, nv3_tr, *pri5[t], wno_tr[t], zb_n) + (trees[t],)
        no_items_grp[t] = build_no_tensor(t, trees[t], no_d_tr[t], c4_no_tr, nv3_tr, *prigrp[t], wno_tr[t], zb_n) + (trees[t],)
    for t in no_te:
        zb_n = np.load(ROOT / "cache_no" / "test" / f"{t}.npz")["zb"]
        no_items_5f[t] = build_no_tensor(t, test[t], no_d_te[t], c4_no_te, nv3_te, *prite[t], wno_te[t], zb_n) + (test[t],)

    no_sp5 = {t: zlib.crc32(t.encode()) % 5 for t in no_tr}
    no_p5 = {}
    no_te_acc = {t: [] for t in no_te}
    for sv in range(5):
        tr = [t for t in no_tr if no_sp5[t] != sv]
        va = [t for t in no_tr if no_sp5[t] == sv]
        fp = SNN.train_predict_split(tr, va + no_te, no_items_5f, refs2, epochs=90, seeds=(0, 1, 2), dev=dev)
        for t in va:
            no_p5[t] = fp[t]
        for t in no_te:
            no_te_acc[t].append(fp[t][1])

    no_pte = {}
    for t in no_te:
        zz = ES.grid(test[t], 0.5)
        D_avg = np.mean(no_te_acc[t], axis=0)
        no_pte[t] = (zz, ES.iso_dec(np.maximum(D_avg, 0.005), np.ones(len(zz))))

    no_spg = {t: EV7.group_of(t) for t in no_tr}
    no_pgrp = {}
    for sv in sorted(set(no_spg.values())):
        tr = [t for t in no_tr if no_spg[t] != sv]
        va = [t for t in no_tr if no_spg[t] == sv]
        no_pgrp.update(SNN.train_predict_split(tr, va, no_items_grp, refs2, epochs=90, seeds=(0, 1, 2), dev=dev))

    e5_no = np.concatenate([ES.eval_points(refs2[t], no_p5[t])[0] for t in no_tr])
    eg_no = np.concatenate([ES.eval_points(refs2[t], no_pgrp[t])[0] for t in no_tr])
    print(
        f"  StemCurveNet-NO NO  | 5f rmse={np.sqrt(np.mean(e5_no**2)):.5f} bias={np.mean(e5_no):+.5f} | "
        f"LOPO rmse={np.sqrt(np.mean(eg_no**2)):.5f} bias={np.mean(eg_no):+.5f}",
        flush=True,
    )
    _save_nn_npz(ROOT / "preds" / "stem_nn_no.npz", no_p5, no_pgrp, no_pte)
    print(f"Saved stem_nn_v4.npz and stem_nn_no.npz in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
