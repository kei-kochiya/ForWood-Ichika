"""Dual-CV evaluator & diagnostics for Stem Profile Estimation (5-fold Tree-CV + Unseen-Group LOPO/LOSO).

Unseen-group definition:
  - FI: 6-plot LOPO by first digit of TreeID ('1','2','3','4','6','7')
  - SE: 5-site LOSO by prefix ('center','edge','north','road','west')
  - NO: 16-plot LOPO by plot prefix ('plotN')

Ensures ZERO leakage even in Stage-1 base profiles (p8 from stem_diam, ph from honly) by fitting them inside
the respective split (5-fold or unseen-group).
"""
import sys
import zlib
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import eval_stem as ES
import eval_stem_var as EV
import stem_diam as SD
import stem_v3 as S3
import stem_v4 as S4
import stem_v6 as S6


def group_of(tid: str) -> str:
    s = SD.source_of(tid)
    if s == "FI":
        return f"FI_{tid[0]}"
    return f"{s}_{tid.split('_')[0]}"


def split_base_profiles(trees, r, mode: str, top_pad: float = 0.5):
    """Compute Stage-1 p8 & ph strictly out-of-fold or out-of-group ('5f' or 'grp')."""
    X8, y8, _, g8, _ = SD.train_rows(trees, r)
    Xh, yh, gh = [], [], []
    for tid, gr in r.groupby("TreeID"):
        if tid in trees:
            Xh.append(EV.honly_feats(trees[tid], tid, gr.Z.values))
            yh.append(gr.D.values)
            gh += [tid] * len(gr)
    Xh = np.vstack(Xh)
    yh = np.concatenate(yh)
    gh = np.array(gh)
    tids = sorted(set(g8))

    if mode == "5f":
        key_fn = lambda t: zlib.crc32(t.encode()) % 5
    elif mode == "grp":
        key_fn = group_of
    else:
        raise ValueError(mode)

    split_t = {t: key_fn(t) for t in tids}
    sp8 = np.array([split_t[t] for t in g8])
    sph = np.array([split_t[t] for t in gh])
    p8, ph = {}, {}
    for sv in sorted(set(split_t.values())):
        m8 = sp8 != sv
        mh = sph != sv
        mod8 = SD.model().fit(X8[m8], y8[m8])
        modh = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, random_state=0
        ).fit(Xh[mh], yh[mh])
        for tid in (t for t in tids if split_t[t] == sv):
            zz = ES.grid(trees[tid], top_pad)
            F8, dfit = SD.feats(trees[tid], tid, zz)
            p8[tid] = (zz, np.maximum(dfit + mod8.predict(F8), 0.005))
            ph[tid] = (zz, np.maximum(modh.predict(EV.honly_feats(trees[tid], tid, zz)), 0.005))
    return p8, ph


def report_diagnostics(name: str, profs_5f, profs_grp, refs2, trees, w):
    e5 = ES.errors(refs2, profs_5f)
    eg = ES.errors(refs2, profs_grp)
    print(f"  {name:18s} 5-fold: {ES.fmt(ES.summary(e5, w))}", flush=True)
    print(f"  {name:18s} Group : {ES.fmt(ES.summary(eg, w))}", flush=True)

    # FI z/H band RMSE + per-source worst trees (5-fold & Group)
    bands = [(0.0, 0.25), (0.25, 0.55), (0.55, 0.80), (0.80, 1.20)]
    for tag, profs in (("5f", profs_5f), ("Grp", profs_grp)):
        b_errs = {b: [] for b in bands}
        fi_sq = []
        for tid in sorted(refs2):
            if SD.source_of(tid) != "FI" or tid not in profs:
                continue
            zr, dr = refs2[tid]
            H = float(trees[tid]["H"])
            h = np.concatenate([[0.6, 1.3], np.arange(2.0, np.floor(zr.max()) + 1e-9, 1.0)])
            h = h[(h >= zr.min() - 1e-9) & (h <= zr.max() + 1e-9)]
            d_ref = np.interp(h, zr, dr)
            d_pred = np.interp(h, *profs[tid])
            err = d_pred - d_ref
            fi_sq.append((float(np.mean(err ** 2)), float(np.sqrt(np.mean(err ** 2))), tid, len(h), H))
            rel = h / H
            for b in bands:
                m = (rel >= b[0]) & (rel < b[1])
                if m.any():
                    b_errs[b].append(err[m])
        b_str = " | ".join(
            f"[{b[0]:.2f},{b[1]:.2f}) {np.sqrt(np.mean(np.concatenate(b_errs[b])**2)):.4f}"
            for b in bands if b_errs[b]
        )
        print(f"    FI z/H ({tag}): {b_str}", flush=True)
        if tag == "5f":
            fi_sq.sort(reverse=True)
            print("    Top-10 worst FI trees (5f):", ", ".join(f"{t}({r:.4f},H={H:.1f})" for _, r, t, _, H in fi_sq[:10]), flush=True)

    sse = sorted(((float(np.sum(v ** 2)), t, SD.source_of(t), len(v), float(np.sqrt(np.mean(v ** 2)))) for t, v in e5.items()), reverse=True)
    tot = sum(x[0] for x in sse)
    print("    Top-10 overall SE share (5f):", ", ".join(f"{t}[{s}]({sq/tot:.1%},rmse={rm:.4f})" for sq, t, s, _, rm in sse[:10]), flush=True)
    for src_check in ("SE", "NO"):
        sub = [x for x in sse if x[2] == src_check]
        print(f"    Top-5 worst {src_check} (5f):", ", ".join(f"{t}(rmse={rm:.4f},n={n})" for _, t, _, n, rm in sub[:5]), flush=True)


def run_v6_diag():
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    trees = SD.load("train"); test = SD.load("test")
    c2_tr = S3.load_c2("train")
    refs2, r = ES.read_refs(ES.V2)
    w = ES.test_weights(trees, refs2, test)
    fise_tr = sorted([t for t in trees if SD.source_of(t) in ("FI", "SE")])
    no_tr = sorted([t for t in trees if SD.source_of(t) == "NO"])
    qp_tr = S3.extract_fise_qprof("train", fise_tr, c2_tr)
    c6_tr = S4.load_c6_rings("train", fise_tr)
    sec_tr = dict(np.load(ROOT / "preds" / "fise_sec_train.npz"))
    oof_w = dict(np.load(ROOT / "preds" / "oof_v5.npz"))
    no_rich_tr = S3.extract_no_rich("train", no_tr, c2_tr)

    out_split = {}
    for mode in ("5f", "grp"):
        p8, ph = split_base_profiles(trees, r, mode)
        tids = sorted(set(r.TreeID) & set(trees))
        if mode == "5f":
            split_t = {t: zlib.crc32(t.encode()) % 5 for t in tids}
        else:
            split_t = {t: group_of(t) for t in tids}

        rows_X, rows_y, rows_g, rows_s = [], [], [], []
        for tid in fise_tr:
            if tid not in refs2:
                continue
            zr, dr = refs2[tid]
            F, d0 = S6.fise_feats_v6(tid, trees[tid], c2_tr[tid], qp_tr[tid], zr, p8[tid], oof_w[tid], c6_tr[tid], sec_tr)
            rows_X.append(F); rows_y.append(dr - d0); rows_g += [tid] * len(zr); rows_s += [SD.source_of(tid)] * len(zr)
        X_fs = np.vstack(rows_X); y_fs = np.concatenate(rows_y); g_fs = np.array(rows_g); src_fs = np.array(rows_s)
        sp_fs = np.array([split_t[t] for t in g_fs])

        X_no, y_no, g_no = [], [], []
        for tid in no_tr:
            zr, dr = refs2[tid]
            d8 = np.interp(zr, *p8[tid]); dh = np.interp(zr, *ph[tid])
            X_no.append(S3.no_feats(trees[tid], no_rich_tr[tid], zr, d8, dh))
            y_no.append(dr - (0.6 * d8 + 0.4 * dh))
            g_no += [tid] * len(zr)
        X_no = np.vstack(X_no); y_no = np.concatenate(y_no); g_no = np.array(g_no)
        sp_no = np.array([split_t[t] for t in g_no])

        profs = {}
        # FI/SE splits
        fise_splits = sorted({split_t[t] for t in fise_tr})
        for sv in fise_splits:
            j_m, f_m, se_m = S6.fit_fise_models(X_fs, y_fs, src_fs, sp_fs != sv)
            for tid in [t for t in fise_tr if split_t[t] == sv]:
                zz = ES.grid(trees[tid], 0.5)
                Ft, d0t = S6.fise_feats_v6(tid, trees[tid], c2_tr[tid], qp_tr[tid], zz, p8[tid], oof_w[tid], c6_tr[tid], sec_tr)
                profs[tid] = (zz, S6.predict_fi_se(SD.source_of(tid), Ft, d0t, j_m, f_m, se_m))

        # NO splits
        no_splits = sorted({split_t[t] for t in no_tr})
        for sv in no_splits:
            mn = (sp_no != sv)
            no_reg = make_pipeline(StandardScaler(), Ridge(alpha=2.0)).fit(X_no[mn], y_no[mn])
            for tid in [t for t in no_tr if split_t[t] == sv]:
                zz = p8[tid][0]; d8 = p8[tid][1]; dh = np.interp(zz, *ph[tid])
                Ft = S3.no_feats(trees[tid], no_rich_tr[tid], zz, d8, dh)
                D = np.maximum(0.6 * d8 + 0.4 * dh + no_reg.predict(Ft), 0.005)
                profs[tid] = (zz, ES.iso_dec(D, np.ones(len(zz))))

        out_split[mode] = profs

    print("=== stem_v6 Dual-CV Diagnostic (strict Stage-1 & Stage-2 split) ===", flush=True)
    report_diagnostics("stem_v6", out_split["5f"], out_split["grp"], refs2, trees, w)


if __name__ == "__main__":
    run_v6_diag()
