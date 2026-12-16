"""Active Dual-CV stem feature & model helpers consolidated from stem_v3..stem_v11 (including stem_v11 CLI)."""
import os
os.environ["PYTHONWARNINGS"] = "ignore"

import argparse
import sys
import time
import warnings
import zlib
from pathlib import Path
from types import SimpleNamespace

import laspy
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
from stem_extract import SD, ES, EV, ES7 as EV7

warnings.filterwarnings("ignore")


# --- From stem_v3.py ---

def load_c2(split):
    return {f.stem: dict(np.load(f)) for f in sorted((ROOT / "cache2" / split).glob("*.npz"))}

def extract_fise_qprof(split, tids, c2_dict):
    cache_path = ROOT / "preds" / f"fise_qprof_{split}.npz"
    if cache_path.exists():
        d = np.load(cache_path)
        if all(f"{t}_z" in d and f"{t}_q" in d for t in tids):
            return {t: (d[f"{t}_z"], d[f"{t}_q"]) for t in tids}
    out = {}
    save_dict = {}
    for tid in tids:
        d2 = c2_dict[tid]; H = float(d2["H"])
        f = laspy.read(str(DATA / split / "laz" / f"{tid}.laz"))
        P = np.vstack([f.x, f.y, f.z]).T; z = P[:, 2]
        ax = np.interp(z, d2["sz"], d2["sx"]); ay = np.interp(z, d2["sz"], d2["sy"])
        rad = np.hypot(P[:, 0] - ax, P[:, 1] - ay)
        m = rad < 0.35
        zm, rm = z[m], rad[m]
        grid_z = np.arange(0.3, H + 0.6, 0.2)
        qs = np.zeros((len(grid_z), 5), dtype=np.float32)
        for i, zi in enumerate(grid_z):
            w = np.abs(zm - zi) < 0.25
            if w.sum() >= 15:
                qs[i, :4] = 2 * np.percentile(rm[w], [10, 25, 50, 75])
                qs[i, 4] = float((rm[w] < 0.25).sum()) / 100.0
            else:
                qs[i, :4] = 2 * float(np.interp(zi, d2["sz"], d2["sr"]))
        out[tid] = (grid_z.astype(np.float32), qs)
        save_dict[f"{tid}_z"] = out[tid][0]
        save_dict[f"{tid}_q"] = out[tid][1]
    (ROOT / "preds").mkdir(exist_ok=True)
    np.savez_compressed(cache_path, **save_dict)
    return out

def extract_no_rich(split, tids, c2_dict):
    cache_path = ROOT / "preds" / f"no_rich_{split}.npz"
    if cache_path.exists():
        d = np.load(cache_path)
        if all(f"{t}_g" in d and f"{t}_z" in d for t in tids):
            return {
                t: dict(glob=d[f"{t}_g"], z=d[f"{t}_z"], rad=d[f"{t}_r"], cls=d[f"{t}_c"], rn=d[f"{t}_n"])
                for t in tids
            }
    out = {}
    save_dict = {}
    for tid in tids:
        d2 = c2_dict[tid]; sz, sx, sy, sr = d2["sz"], d2["sx"], d2["sy"], d2["sr"]
        f = laspy.read(str(DATA / split / "laz" / f"{tid}.laz"))
        P = np.vstack([f.x, f.y, f.z]).T; z = P[:, 2]
        cls = np.asarray(f.classification, dtype=np.uint8)
        rn = np.asarray(f.return_number, dtype=np.uint8)
        ax = np.interp(z, sz, sx); ay = np.interp(z, sz, sy)
        rad = np.hypot(P[:, 0] - ax, P[:, 1] - ay)
        m_low = (z >= 1.0) & (z <= 6.0) & (rad < 0.30)
        q_low = 2 * np.percentile(rad[m_low], [5, 10, 20, 35]) if m_low.sum() >= 20 else np.full(4, 2 * float(np.interp(1.3, sz, sr)))
        f_in = [float((rad[m_low] < rr).mean()) for rr in (0.12, 0.16, 0.20)] if m_low.sum() >= 20 else [0.3, 0.5, 0.7]
        m_c4 = (z >= 1.0) & (z <= 10.0) & (rad < 0.30) & (cls == 4)
        q_c4 = 2 * np.percentile(rad[m_c4], [10, 25, 50]) if m_c4.sum() >= 15 else q_low[:3]
        m_r2 = (z >= 1.0) & (z <= 10.0) & (rad < 0.30) & (rn >= 2)
        q_r2 = 2 * np.percentile(rad[m_r2], [10, 25, 50]) if m_r2.sum() >= 15 else q_low[:3]
        m_mid = (z >= 6.0) & (z <= 14.0) & (rad < 0.26) & ((cls == 4) | (rn >= 2))
        q_mid = 2 * np.percentile(rad[m_mid], [15, 30, 50]) if m_mid.sum() >= 15 else q_c4 * 0.8
        glob = np.concatenate([q_low, f_in, q_c4, q_r2, q_mid]).astype(np.float32)
        keep = rad < 0.32
        out[tid] = dict(glob=glob, z=z[keep].astype(np.float32), rad=rad[keep].astype(np.float32), cls=cls[keep], rn=rn[keep])
        save_dict[f"{tid}_g"] = glob
        save_dict[f"{tid}_z"] = out[tid]["z"]
        save_dict[f"{tid}_r"] = out[tid]["rad"]
        save_dict[f"{tid}_c"] = out[tid]["cls"]
        save_dict[f"{tid}_n"] = out[tid]["rn"]
    (ROOT / "preds").mkdir(exist_ok=True)
    np.savez_compressed(cache_path, **save_dict)
    return out

def fi_se_feats(tid, t, d2, qp, z):
    F0, dfit = SD.feats(t, tid, z)
    sz, sr = t["sz"], t["sr"].copy()
    up = sz >= 1.0
    if up.any():
        sr[up] = ES.iso_dec(sr[up], np.ones(up.sum()))
    dfit_iso = 2 * np.interp(z, sz, sr)
    dbh_iso = 2 * float(np.interp(1.3, sz, sr))
    Xs = uniform_filter1d(d2["X"][:, :20], 61, axis=0, mode="nearest")
    idx = np.clip(np.searchsorted(d2["zb"], z), 0, len(d2["zb"]) - 1)
    gz, qs = qp
    qloc = np.column_stack([np.interp(z, gz, qs[:, j]) for j in range(5)])
    return np.column_stack([F0, dfit_iso, dfit - dfit_iso, np.full(len(z), dbh_iso), Xs[idx], qloc, qloc[:, :3] - dfit_iso[:, None]]), dfit_iso

def no_local_q(t, d_no, zz):
    z, rad, cls, rn = d_no["z"], d_no["rad"], d_no["cls"], d_no["rn"]
    out = np.zeros((len(zz), 4), dtype=np.float64)
    mask_stem = (rad < 0.28) & ((cls == 4) | (rn >= 2))
    zs, rs = z[mask_stem], rad[mask_stem]
    mask_all = rad < 0.28
    za, ra = z[mask_all], rad[mask_all]
    H = float(t["H"])
    for i, zi in enumerate(zz):
        ms = np.abs(zs - zi) < 1.0
        ma = np.abs(za - zi) < 1.0
        if ms.sum() >= 8:
            out[i, :2] = 2 * np.percentile(rs[ms], [15, 35])
        elif ma.sum() >= 8:
            out[i, :2] = 2 * np.percentile(ra[ma], [10, 25])
        else:
            out[i, :2] = d_no["glob"][:2] * np.clip(1.0 - zi / H, 0.05, 1.0) ** 0.8
        out[i, 2] = float(ms.sum()) / 100.0
        out[i, 3] = float((ra[ma] < 0.15).mean()) if ma.sum() >= 5 else 0.3
    return out

def no_feats(t, d_no, zz, d8, dh):
    H = float(t["H"])
    dbh_fit = 2 * float(np.interp(1.3, t["sz"], t["sr"]))
    qf = d_no["glob"]
    taper = np.clip(1.0 - zz / H, 0, None) ** 0.8
    taper2 = np.clip(1.0 - zz / H, 0, None) ** 0.5
    lq = no_local_q(t, d_no, zz)
    return np.column_stack([
        d8, dh, zz / H, np.full(len(zz), H), np.full(len(zz), dbh_fit) * taper,
        qf * taper[:, None], qf[:4] * taper2[:, None], np.full((len(zz), len(qf)), qf), lq
    ])

# --- From stem_v4.py ---

def load_c6_rings(mode, tids):
    return {k: np.load(ROOT / "cache6" / mode / f"{k}.npz")["R"] for k in tids}

def fise_feats_v4(tid, t, c2, qd, zz, p8_k, hm, R):
    Fb, d0 = fi_se_feats(tid, t, c2, qd, zz)
    H = float(t["H"])
    zb8, dp8 = p8_k
    anc = [float(np.interp(p * H, zb8, dp8)) for p in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7)]
    a20 = max(anc[3], 0.02)
    a10 = max(anc[1], 0.02)
    a50 = anc[7]
    qz, qq = qd[0], qd[1]
    q20 = float(np.interp(0.2 * H, qz, qq[:, 1]))
    q50 = float(np.interp(0.5 * H, qz, qq[:, 1]))
    anch = np.column_stack([
        *[np.full(len(zz), a) for a in anc],
        d0 / a20,
        d0 / a10,
        d0 / max(a50, 0.01),
        np.full(len(zz), (anc[6] - anc[1]) / max(0.3 * H, 1.0)),
        np.full(len(zz), (anc[8] - anc[3]) / max(0.4 * H, 1.0)),
        np.full(len(zz), anc[7] / a20),
        np.full(len(zz), H / a20),
        np.full(len(zz), q20 / a20),
        np.full(len(zz), q50 / max(a50, 0.01)),
    ])
    wzb = c2["zb"]
    wh = np.interp(wzb, np.linspace(wzb[0], wzb[-1], len(hm)), hm) if len(hm) != len(wzb) else hm
    peaks = wzb[wh > 0.25]
    zc_w = float(peaks[0]) if len(peaks) else float(c2["z_crown"])
    tot_w = float(wh.sum()) + 1e-4
    cw_abv = np.array([float(wh[wzb >= zi].sum()) / tot_w for zi in zz])
    h_loc = np.array([float(wh[np.abs(wzb - zi) <= 0.15].max()) if np.any(np.abs(wzb - zi) <= 0.15) else 0.0 for zi in zz])
    h_w50 = np.array([float(wh[np.abs(wzb - zi) <= 0.50].mean()) if np.any(np.abs(wzb - zi) <= 0.50) else 0.0 for zi in zz])
    abv_cr = np.clip((zz - zc_w) / max(H - zc_w, 1.0), -1.0, 1.5)

    sz = t["sz"]
    sd2 = 2.0 * t["sr"]
    sh = np.interp(sz, wzb, wh)
    wc = 1.0 / (1.0 + 4.0 * sh)
    sr_c, sr_q20, sr_med = [], [], []
    for zi in zz:
        m = np.abs(sz - zi) < 0.8
        if m.any():
            sr_c.append(float(np.sum(sd2[m] * wc[m]) / max(np.sum(wc[m]), 1e-4)))
            sr_q20.append(float(np.percentile(sd2[m], 20)))
            sr_med.append(float(np.median(sd2[m])))
        else:
            v = float(np.interp(zi, sz, sd2))
            sr_c.append(v); sr_q20.append(v); sr_med.append(v)
    sr_c = np.array(sr_c); sr_q20 = np.array(sr_q20); sr_med = np.array(sr_med)

    r_in = R[:, :, 0].sum(1)
    r_out = R[:, :, 1:].sum((1, 2))
    r_act = (R[:, :, 0] > 0).sum(1).astype(np.float32)
    z0_r, bw_r = float(wzb[0]), float(wzb[1] - wzb[0])
    rl = np.clip(np.round((zz - 0.3 - z0_r) / bw_r).astype(int), 0, len(wzb) - 1)
    rh = np.clip(np.round((zz + 0.3 - z0_r) / bw_r).astype(int) + 1, 1, len(wzb))
    clut = np.array([[r_act[a:b].mean(), r_out[a:b].mean() / (r_in[a:b].mean() + 1.0)] for a, b in zip(rl, rh)])
    pipe = np.column_stack([
        cw_abv, h_loc, h_w50, abv_cr, np.full(len(zz), zc_w / H),
        sr_c - d0, sr_q20 - d0, sr_med - d0, sr_c - sr_med, clut,
    ])
    return np.hstack([Fb, anch, pipe]), d0

def iso_blend_fise(d0t, Ft, models, weights):
    zz_dummy = np.ones(len(d0t))
    out = np.zeros(len(d0t), dtype=np.float64)
    for m, w_ in zip(models, weights):
        pred = np.maximum(d0t + m.predict(Ft), 0.005)
        out += w_ * ES.iso_dec(pred, zz_dummy)
    return out

# --- From stem_v5.py ---

def fise_feats_v5(tid, t, c2, qd, zz, p8_k, hm, R, sec_d):
    Fv4, d0 = fise_feats_v4(tid, t, c2, qd, zz, p8_k, hm, R)
    sz = sec_d[f"{tid}_z"]
    sf = sec_d[f"{tid}_f"]
    cols = np.column_stack([np.interp(zz, sz, sf[:, j]) for j in range(sf.shape[1])])
    extra = np.column_stack([
        cols[:, 0] - d0,
        cols[:, 1] - d0,
        cols[:, 2] - d0,
        cols[:, 3] - d0,
        cols[:, 3] - cols[:, 1],
        cols[:, 2] - cols[:, 0],
        cols[:, 4],
        cols[:, 5],
    ])
    return np.hstack([Fv4, extra]), d0

# --- From stem_v6.py ---

def fise_feats_v6(tid, t, c2, qd, zz, p8_k, hm, R, sec_d):
    """Extend v5 features with anchored allometric taper curves, monotone clean-sector envelope, and clean-window stats."""
    Fv5, d0 = fise_feats_v5(tid, t, c2, qd, zz, p8_k, hm, R, sec_d)
    H = float(t["H"])
    sz = sec_d[f"{tid}_z"]
    sf = sec_d[f"{tid}_f"]
    cmed, cfrac, q25_s = sf[:, 3], sf[:, 4], sf[:, 1]

    rel_sz = sz / max(H, 1.0)
    m_low = (rel_sz >= 0.12) & (rel_sz <= 0.52)
    zb8, dp8 = p8_k
    d20_p = float(np.interp(0.20 * H, zb8, dp8))
    if m_low.sum() >= 3:
        w_l = np.maximum(cfrac[m_low], 0.05)
        y_l = cmed[m_low]
        x_base = np.clip((H - sz[m_low]) / max(0.75 * H, 0.5), 0.02, 2.0)
        b60 = x_base ** 0.60
        a60 = float(np.sum(w_l * b60 * y_l) / max(np.sum(w_l * b60 * b60), 1e-6))
        b72 = x_base ** 0.72
        a72 = float(np.sum(w_l * b72 * y_l) / max(np.sum(w_l * b72 * b72), 1e-6))
        b90 = x_base ** 0.90
        a90 = float(np.sum(w_l * b90 * y_l) / max(np.sum(w_l * b90 * b90), 1e-6))
    else:
        a60 = d20_p * ((0.75 / 0.80) ** 0.60)
        a72 = d20_p * ((0.75 / 0.80) ** 0.72)
        a90 = d20_p * ((0.75 / 0.80) ** 0.90)

    rem = np.clip((H - zz) / max(0.75 * H, 0.5), 0.0, 2.0)
    taper60 = a60 * (rem ** 0.60)
    taper72 = a72 * (rem ** 0.72)
    taper90 = a90 * (rem ** 0.90)

    # Monotonic downward envelope on clean-sector median starting above butt swell (0.15H)
    cmed_env = cmed.copy()
    idx15 = int(np.searchsorted(sz, 0.15 * H))
    if idx15 < len(cmed_env):
        c_sm = np.convolve(np.pad(cmed_env, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
        cmed_env[idx15:] = np.minimum.accumulate(c_sm[idx15:])
    env_z = np.interp(zz, sz, cmed_env)

    loc_min6, loc_wmed6, loc_min12 = [], [], []
    for zi in zz:
        m6 = np.abs(sz - zi) <= 0.65
        m12 = np.abs(sz - zi) <= 1.25
        if m6.any():
            loc_min6.append(float(np.min(cmed[m6])))
            loc_wmed6.append(float(np.min(q25_s[m6])))
        else:
            loc_min6.append(float(np.interp(zi, sz, cmed)))
            loc_wmed6.append(float(np.interp(zi, sz, q25_s)))
        loc_min12.append(float(np.min(cmed[m12])) if m12.any() else loc_min6[-1])
    loc_min6 = np.array(loc_min6)
    loc_wmed6 = np.array(loc_wmed6)
    loc_min12 = np.array(loc_min12)

    cmed_up = np.interp(zz + 0.5, sz, cmed)
    cmed_dn = np.interp(np.maximum(zz - 0.5, 0.0), sz, cmed)
    cmed_cur = np.interp(zz, sz, cmed)

    extra6 = np.column_stack([
        taper72 - d0,
        taper90 - d0,
        loc_min6 - d0,
        loc_wmed6 - d0,
        loc_min12 - d0,
        cmed_cur - 0.5 * (cmed_up + cmed_dn),
        cmed_up - cmed_dn,
        np.full(len(zz), a72),
        taper60 - d0,
        env_z - d0,
        env_z - taper72,
    ])
    return np.hstack([Fv5, extra6]), d0

def fit_fise_models(X_fs, y_fs, src_fs, mask_j):
    mj = mask_j
    mf = mask_j & (src_fs == "FI")
    ms = mask_j & (src_fs == "SE")

    j1 = HistGradientBoostingRegressor(max_iter=260, learning_rate=0.025, max_leaf_nodes=14, min_samples_leaf=25, l2_regularization=6.0, random_state=0).fit(X_fs[mj], y_fs[mj])
    j2 = lgb.LGBMRegressor(n_estimators=260, learning_rate=0.025, num_leaves=14, min_child_samples=25, reg_lambda=6.0, subsample=0.8, colsample_bytree=0.7, random_state=1, verbose=-1, n_jobs=4).fit(X_fs[mj], y_fs[mj])
    j3 = ExtraTreesRegressor(n_estimators=250, min_samples_leaf=8, max_features=0.6, random_state=2, n_jobs=-1).fit(X_fs[mj], y_fs[mj])
    jr = make_pipeline(StandardScaler(), Ridge(alpha=500.0)).fit(X_fs[mj], y_fs[mj])

    f1 = HistGradientBoostingRegressor(max_iter=240, learning_rate=0.025, max_leaf_nodes=12, min_samples_leaf=25, l2_regularization=6.0, random_state=0).fit(X_fs[mf], y_fs[mf])
    f2 = lgb.LGBMRegressor(n_estimators=240, learning_rate=0.025, num_leaves=12, min_child_samples=25, reg_lambda=6.0, subsample=0.8, colsample_bytree=0.7, random_state=1, verbose=-1, n_jobs=4).fit(X_fs[mf], y_fs[mf])
    f3 = ExtraTreesRegressor(n_estimators=250, min_samples_leaf=8, max_features=0.6, random_state=2, n_jobs=-1).fit(X_fs[mf], y_fs[mf])
    fr = make_pipeline(StandardScaler(), Ridge(alpha=300.0)).fit(X_fs[mf], y_fs[mf])

    se1 = make_pipeline(StandardScaler(), Ridge(alpha=200.0)).fit(X_fs[ms, :15], y_fs[ms])
    se2 = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X_fs[ms, :15], y_fs[ms])
    se3 = HistGradientBoostingRegressor(max_iter=100, learning_rate=0.03, max_leaf_nodes=6, min_samples_leaf=25, l2_regularization=10.0, random_state=0).fit(X_fs[ms, :15], y_fs[ms])
    se_r = make_pipeline(StandardScaler(), Ridge(alpha=300.0)).fit(X_fs[ms], y_fs[ms])
    return (j1, j2, j3, jr), (f1, f2, f3, fr), (se1, se2, se3, se_r)

def predict_fi_se(src, Ft, d0t, j_m, f_m, se_m):
    j1, j2, j3, jr = j_m
    f1, f2, f3, fr = f_m
    se1, se2, se3, se_r = se_m
    if src == "FI":
        dj = iso_blend_fise(d0t, Ft, (j1, j2, j3), (0.4, 0.4, 0.2))
        df = iso_blend_fise(d0t, Ft, (f1, f2, f3), (0.4, 0.4, 0.2))
        dr = iso_blend_fise(d0t, Ft, (jr, fr), (0.5, 0.5))
        return 0.60 * (0.5 * dj + 0.5 * df) + 0.40 * dr
    d_s3 = iso_blend_fise(d0t, Ft[:, :15], (se1, se2, se3), (0.4, 0.4, 0.2))
    d_et = iso_blend_fise(d0t, Ft, (j3,), (1.0,))
    d_sr = iso_blend_fise(d0t, Ft, (jr, se_r), (0.5, 0.5))
    return 0.75 * (0.5 * d_s3 + 0.5 * d_et) + 0.25 * d_sr

# --- From stem_v7.py ---

def fise_feats_v7(tid, t, c2, qd, zz, p8_k, hm, R, sec_d, sec2_d):
    """Extend v6 features with re-centered IRLS circle & adaptive 2-param taper (returns X, d0, tap_adapt)."""
    Fv6, d0 = fise_feats_v6(tid, t, c2, qd, zz, p8_k, hm, R, sec_d)
    H = float(t["H"])
    s2z = sec2_d[f"{tid}_z"]
    s2f = sec2_d[f"{tid}_f"]
    q10_rc, q25_rc, cmed_rc, cfrac_rc, d_circ, c_res, c_sh, az_cov, in_d = [s2f[:, j] for j in range(9)]

    idx15 = int(np.searchsorted(s2z, 0.15 * H))
    cmed_env, dcirc_env = cmed_rc.copy(), d_circ.copy()
    if idx15 < len(cmed_env):
        cm_sm = np.convolve(np.pad(cmed_env, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
        dc_sm = np.convolve(np.pad(dcirc_env, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
        cmed_env[idx15:] = np.minimum.accumulate(cm_sm[idx15:])
        dcirc_env[idx15:] = np.minimum.accumulate(dc_sm[idx15:])

    rel_sz = s2z / max(H, 1.0)
    m_fit = (rel_sz >= 0.12) & (rel_sz <= 0.72) & (cmed_rc > 0.015) & (d_circ > 0.015) & (c_res < 0.045)
    rem_s = np.clip((H - s2z) / max(0.75 * H, 0.5), 0.02, 1.8)
    if m_fit.sum() >= 5:
        w_f = np.maximum(cfrac_rc[m_fit], 0.05) / (c_res[m_fit] + 0.015)
        u_f = np.log(rem_s[m_fit])
        y_f = np.log(0.5 * (cmed_rc[m_fit] + d_circ[m_fit]))
        lam_b = 2.0 * float(np.mean(w_f))
        sw, su, sy = float(np.sum(w_f)), float(np.sum(w_f * u_f)), float(np.sum(w_f * y_f))
        suu, suy = float(np.sum(w_f * u_f * u_f)) + lam_b, float(np.sum(w_f * u_f * y_f)) + lam_b * 0.72
        det = sw * suu - su * su
        if abs(det) > 1e-8:
            b_tree = float(np.clip((sw * suy - su * sy) / det, 0.45, 1.05))
            a_adapt = float(np.clip(np.exp((sy - b_tree * su) / sw), 0.02, 0.70))
        else:
            b_tree, a_adapt = 0.72, float(np.exp(sy / max(sw, 1e-6)))
    else:
        b_tree, a_adapt = 0.72, float(np.interp(0.20 * H, s2z, cmed_rc)) * ((0.75 / 0.80) ** 0.72)

    rem_z = np.clip((H - zz) / max(0.75 * H, 0.5), 0.0, 2.0)
    tap_adapt = a_adapt * (rem_z ** b_tree)

    m_low = (rel_sz >= 0.12) & (rel_sz <= 0.52)
    if m_low.sum() >= 3:
        wl = np.maximum(cfrac_rc[m_low], 0.05) * (0.3 + az_cov[m_low])
        b72 = rem_s[m_low] ** 0.72
        a72_rc = float(np.sum(wl * b72 * cmed_rc[m_low]) / max(np.sum(wl * b72 * b72), 1e-6))
    else:
        a72_rc = a_adapt
    tap72_rc = a72_rc * (rem_z ** 0.72)

    loc_rc6, loc_dc6, loc_rc12 = [], [], []
    for zi in zz:
        m6 = np.abs(s2z - zi) <= 0.65
        m12 = np.abs(s2z - zi) <= 1.25
        loc_rc6.append(float(np.min(cmed_rc[m6])) if m6.any() else float(np.interp(zi, s2z, cmed_rc)))
        loc_dc6.append(float(np.min(d_circ[m6])) if m6.any() else float(np.interp(zi, s2z, d_circ)))
        loc_rc12.append(float(np.min(cmed_rc[m12])) if m12.any() else loc_rc6[-1])

    q10_i, q25_i, cm_i, cf_i, dc_i, cr_i, sh_i, az_i, in_i = [np.interp(zz, s2z, s2f[:, j]) for j in range(9)]
    env_rc_i = np.interp(zz, s2z, cmed_env)
    env_dc_i = np.interp(zz, s2z, dcirc_env)

    extra7 = np.column_stack([
        dc_i - d0, cm_i - d0, q10_i - d0, q25_i - d0, in_i - d0,
        dc_i - cm_i, cr_i, sh_i, az_i, cf_i,
        env_rc_i - d0, env_dc_i - d0,
        np.array(loc_rc6) - d0, np.array(loc_dc6) - d0, np.array(loc_rc12) - d0,
        tap_adapt - d0, tap72_rc - d0, env_rc_i - tap_adapt,
        np.full(len(zz), b_tree), np.full(len(zz), a_adapt),
    ])
    return np.hstack([Fv6, extra7]), d0, tap_adapt

def no_pipe17_feats(tid, t, no_rich_t, no_c4, zz, d8, dh):
    """Compact 17-col feature set fusing key S3 stem anchors and Shinozaki Pipe-Model crown proxies."""
    ng = no_c4[f"{tid}_g"]
    nz, nf = no_c4[f"{tid}_z"], no_c4[f"{tid}_f"]
    qf = no_rich_t["glob"]
    H = float(t["H"])
    rem = np.clip(1.0 - zz / max(H, 1.0), 0.0, None)
    r72 = rem ** 0.72
    r50 = rem ** 0.50
    lq = no_local_q(t, no_rich_t, zz)
    return np.column_stack([
        d8, dh, zz / max(H, 1.0), np.full(len(zz), H),
        qf[1] * r72, qf[8] * r72, qf[11] * r72, qf[15] * r72,
        qf[1] * r50, qf[8] * r50, lq[:, 0], lq[:, 1],
        ng[8] * r72, ng[7] * r72, ng[13] * r72,
        np.interp(zz, nz, nf[:, 21]),  # sqrt(cum_vol_above_z)
        np.interp(zz, nz, nf[:, 25]),  # sqrt(fol_above_frac_z)
    ])

def _fit_fi_block(X, y, mask, nl, a_r):
    Xm, ym = X[mask], y[mask]
    jh = [HistGradientBoostingRegressor(max_iter=260, learning_rate=0.025, max_leaf_nodes=nl, min_samples_leaf=25, l2_regularization=6.0, random_state=s).fit(Xm, ym) for s in (0, 1, 2)]
    jl = [lgb.LGBMRegressor(n_estimators=260, learning_rate=0.025, num_leaves=nl, min_child_samples=25, reg_lambda=6.0, subsample=0.8, colsample_bytree=0.7, random_state=10 + s, verbose=-1, n_jobs=4).fit(Xm, ym) for s in (0, 1, 2)]
    jet = ExtraTreesRegressor(n_estimators=300, min_samples_leaf=8, max_features=0.6, random_state=2, n_jobs=-1).fit(Xm, ym)
    jr = make_pipeline(StandardScaler(), Ridge(alpha=a_r)).fit(Xm, ym)
    return jh, jl, jet, jr

def _pred_fi_block(d_base, Ft, blk):
    jh, jl, jet, jr = blk
    t1 = sum(iso_blend_fise(d_base, Ft, [m], [1.0]) for m in jh) / len(jh)
    t2 = sum(iso_blend_fise(d_base, Ft, [m], [1.0]) for m in jl) / len(jl)
    t3 = iso_blend_fise(d_base, Ft, [jet], [1.0])
    tr = iso_blend_fise(d_base, Ft, [jr], [1.0])
    return 0.4 * t1 + 0.4 * t2 + 0.2 * t3, tr

def fit_fise_v7(X_fs, y0_fs, yt_fs, src_fs, mj):
    mf = mj & (src_fs == "FI")
    ms = mj & (src_fs == "SE")
    j0 = _fit_fi_block(X_fs, y0_fs, mj, 14, 500.0)
    f0 = _fit_fi_block(X_fs, y0_fs, mf, 12, 300.0)
    jt = _fit_fi_block(X_fs, yt_fs, mj, 14, 500.0)
    ft = _fit_fi_block(X_fs, yt_fs, mf, 12, 300.0)

    # SE keeps exact clean v6 92-col models
    se1 = make_pipeline(StandardScaler(), Ridge(alpha=200.0)).fit(X_fs[ms, :15], y0_fs[ms])
    se2 = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X_fs[ms, :15], y0_fs[ms])
    se3 = HistGradientBoostingRegressor(max_iter=100, learning_rate=0.03, max_leaf_nodes=6, min_samples_leaf=25, l2_regularization=10.0, random_state=0).fit(X_fs[ms, :15], y0_fs[ms])
    jet92 = ExtraTreesRegressor(n_estimators=250, min_samples_leaf=8, max_features=0.6, random_state=2, n_jobs=-1).fit(X_fs[mj, :92], y0_fs[mj])
    jr92 = make_pipeline(StandardScaler(), Ridge(alpha=500.0)).fit(X_fs[mj, :92], y0_fs[mj])
    se_r92 = make_pipeline(StandardScaler(), Ridge(alpha=300.0)).fit(X_fs[ms, :92], y0_fs[ms])
    return j0, f0, jt, ft, (se1, se2, se3, jet92, jr92, se_r92)

def predict_fi_se_v7(src, Ft, d0t, tapt, mods, wf_r=0.35, wt_tap=0.50):
    j0, f0, jt, ft, (se1, se2, se3, jet92, jr92, se_r92) = mods
    if src == "FI":
        dj_t, dj_r = _pred_fi_block(d0t, Ft, j0)
        df_t, df_r = _pred_fi_block(d0t, Ft, f0)
        dt_jt, dt_jr = _pred_fi_block(tapt, Ft, jt)
        dt_ft, dt_fr = _pred_fi_block(tapt, Ft, ft)
        p0 = (1.0 - wf_r) * (0.5 * dj_t + 0.5 * df_t) + wf_r * (0.5 * dj_r + 0.5 * df_r)
        pt = (1.0 - wf_r) * (0.5 * dt_jt + 0.5 * dt_ft) + wf_r * (0.5 * dt_jr + 0.5 * dt_fr)
        return (1.0 - wt_tap) * p0 + wt_tap * pt
    d_s3 = iso_blend_fise(d0t, Ft[:, :15], (se1, se2, se3), (0.4, 0.4, 0.2))
    d_et = iso_blend_fise(d0t, Ft[:, :92], (jet92,), (1.0,))
    d_sr = iso_blend_fise(d0t, Ft[:, :92], (jr92, se_r92), (0.5, 0.5))
    return 0.75 * (0.5 * d_s3 + 0.5 * d_et) + 0.25 * d_sr

def fit_no_v7(Xs3, X17, y_no, mask):
    m_s3 = make_pipeline(StandardScaler(), Ridge(alpha=0.5)).fit(Xs3[mask], y_no[mask])
    m_17 = make_pipeline(StandardScaler(), Ridge(alpha=2.0)).fit(X17[mask], y_no[mask])
    return m_s3, m_17

def predict_no_v7(d0, Fs3, F17, mods, w_p=0.45):
    m_s3, m_17 = mods
    d_s3 = ES.iso_dec(np.maximum(d0 + m_s3.predict(Fs3), 0.005), np.ones(len(d0)))
    d_17 = ES.iso_dec(np.maximum(d0 + m_17.predict(F17), 0.005), np.ones(len(d0)))
    return (1.0 - w_p) * d_s3 + w_p * d_17

# --- From stem_v8.py ---

def fise_feats_v8(tid, t, c2, qp, zz, p8_k, hm, R, sec_d, sec2_d, cyl_d):
    """Extend v7 features with stem_cyl_v2 (unbiased bark/circle, Pipe-Model crown, Kozak taper)."""
    F7, d0, tap7 = fise_feats_v7(tid, t, c2, qp, zz, p8_k, hm, R, sec_d, sec2_d)
    H = float(t["H"])
    gz = cyl_d[f"{tid}_gz"]
    gf = cyl_d[f"{tid}_feats"]
    ab = cyl_d[f"{tid}_taper_ab"]
    pz = cyl_d[f"{tid}_pz"]
    pp = cyl_d[f"{tid}_pipe_prof"]
    pg = cyl_d[f"{tid}_pipe_glob"]

    c50, brkM, sec50, c35, az_b, b_fr, c_res, c_sh, tilt_r, env_c, env_35 = [
        np.interp(zz, gz, gf[:, j]) for j in range(11)
    ]
    rem_z = np.clip((H - zz) / max(0.75 * H, 0.5), 0.0, 2.0)
    tap_cyl = ab[0] * (rem_z ** ab[1])
    tap_cyl72 = ab[2] * (rem_z ** 0.72)
    u = np.clip(zz / max(H, 1.0), 0.0, 1.0)
    xk = np.clip((1.0 - np.sqrt(u)) / (1.0 - np.sqrt(0.10)), 0.0, 1.5)
    kozak = ab[2] * (xk ** 0.85)

    lm6_35, lm12_35, lm6_50 = [], [], []
    gf3, gf0 = gf[:, 3], gf[:, 0]
    for zi in zz:
        m6 = np.abs(gz - zi) <= 0.65
        m12 = np.abs(gz - zi) <= 1.25
        lm6_35.append(float(np.min(gf3[m6])) if m6.any() else float(np.interp(zi, gz, gf3)))
        lm6_50.append(float(np.min(gf0[m6])) if m6.any() else float(np.interp(zi, gz, gf0)))
        lm12_35.append(float(np.min(gf3[m12])) if m12.any() else lm6_35[-1])

    p_cols = [np.interp(zz, pz, pp[:, j]) for j in range(5)]
    extra8 = np.column_stack([
        c50 - d0, brkM - d0, sec50 - d0, c35 - d0, env_c - d0, env_35 - d0,
        c50 - tap_cyl, c35 - tap_cyl, env_c - tap_cyl, env_35 - tap_cyl,
        np.array(lm6_35) - d0, np.array(lm6_50) - d0, np.array(lm12_35) - d0,
        tap_cyl - d0, tap_cyl72 - d0, kozak - d0,
        az_b, b_fr, c_res, c_sh, tilt_r,
        np.full(len(zz), ab[0]), np.full(len(zz), ab[1]),
        p_cols[0], p_cols[1], p_cols[2], p_cols[3], p_cols[4],
        np.full(len(zz), pg[1]), np.full(len(zz), pg[2]), np.full(len(zz), pg[5]),
        (zz >= pg[4]).astype(np.float64),
    ])
    return np.hstack([F7, extra8]), d0, tap7, tap_cyl, env_c

def fit_fise_v8(X_fs, y0_fs, ytc_fs, ye_fs, src_fs, mj):
    mf = mj & (src_fs == "FI")
    ms = mj & (src_fs == "SE")
    j0 = _fit_fi_block(X_fs, y0_fs, mj, 14, 500.0)
    f0 = _fit_fi_block(X_fs, y0_fs, mf, 12, 300.0)
    jtc = _fit_fi_block(X_fs, ytc_fs, mj, 14, 500.0)
    ftc = _fit_fi_block(X_fs, ytc_fs, mf, 12, 300.0)
    je = _fit_fi_block(X_fs, ye_fs, mj, 12, 500.0)
    fe = _fit_fi_block(X_fs, ye_fs, mf, 10, 300.0)

    # SE preserves exact clean v6 92-col models
    se_mods = fit_fise_models(X_fs[:, :92], y0_fs, src_fs, mj)
    return j0, f0, jtc, ftc, je, fe, se_mods

def predict_fi_se_v8(src, Ft, d0t, tct, ect, mods):
    j0, f0, jtc, ftc, je, fe, se_mods = mods
    if src == "FI":
        dj_t, dj_r = _pred_fi_block(d0t, Ft, j0)
        df_t, df_r = _pred_fi_block(d0t, Ft, f0)
        dt_jt, dt_jr = _pred_fi_block(tct, Ft, jtc)
        dt_ft, dt_fr = _pred_fi_block(tct, Ft, ftc)
        de_jt, de_jr = _pred_fi_block(ect, Ft, je)
        de_ft, de_fr = _pred_fi_block(ect, Ft, fe)
        p0 = 0.65 * (0.5 * dj_t + 0.5 * df_t) + 0.35 * (0.5 * dj_r + 0.5 * df_r)
        pt = 0.65 * (0.5 * dt_jt + 0.5 * dt_ft) + 0.35 * (0.5 * dt_jr + 0.5 * dt_fr)
        pe = 0.65 * (0.5 * de_jt + 0.5 * de_ft) + 0.35 * (0.5 * de_jr + 0.5 * de_fr)
        return 0.35 * p0 + 0.35 * pt + 0.30 * pe
    return predict_fi_se("SE", Ft[:, :92], d0t, *se_mods)

def full_test_grid_and_extend(tid, t, pred_fn):
    """Predict on [0.3..z_hi] via pred_fn(zz_core), then guarantee full [z_lo..z_hi] laz coverage."""
    las = laspy.read(str(DATA / "test" / "laz" / f"{tid}.laz"))
    z_pts = np.asarray(las.z, dtype=np.float64)
    z_laz_min, z_laz_max = float(z_pts.min()), float(z_pts.max())
    H = float(t["H"])

    z_lo = min(0.0, float(np.floor(z_laz_min * 10.0) / 10.0))
    z_hi = max(H + 1.0, float(np.ceil(z_laz_max * 10.0) / 10.0) + 0.5)

    zz_core = np.unique(np.round(np.concatenate([[0.6, 1.3, 2.0], np.arange(0.3, z_hi + 1e-6, 0.1)]), 3))
    D_core = np.maximum(pred_fn(zz_core), 0.001)
    D_core = ES.iso_dec(D_core, np.ones(len(zz_core)))

    if z_lo < 0.3 - 1e-6:
        zz_low = np.unique(np.round(np.arange(z_lo, 0.3 - 1e-6, 0.1), 3))
        D_low = np.full(len(zz_low), float(D_core[0]), dtype=np.float64)
        zz = np.concatenate([zz_low, zz_core])
        D = np.concatenate([D_low, D_core])
    else:
        zz, D = zz_core, D_core
    D = ES.iso_dec(np.maximum(D, 0.001), np.ones(len(zz)))
    return zz, D

# --- From stem_v9.py ---

def fise_feats_v9(tid, t, c2, qp, zz, p8_k, hm, R, sec_d, sec2_d, cyl2_d, cyl3_d):
    F8, d0, tap7, tapc, envc = fise_feats_v8(tid, t, c2, qp, zz, p8_k, hm, R, sec_d, sec2_d, cyl2_d)
    H = float(t["H"])
    gz = cyl2_d[f"{tid}_gz"]
    f3 = cyl3_d[f"{tid}_f3"]
    g3 = cyl3_d[f"{tid}_g3"]
    f3i = np.column_stack([np.interp(zz, gz, f3[:, j]) for j in range(f3.shape[1])])
    rem = np.clip(1.0 - zz / max(H, 1.0), 0.0, None)
    r72 = rem ** 0.72
    extra9 = np.column_stack([
        f3i[:, 0] - d0, f3i[:, 1] - d0, f3i[:, 2] - d0, f3i[:, 3],
        f3i[:, 4] - d0, f3i[:, 5] - d0, f3i[:, 6], f3i[:, 7] - d0,
        f3i[:, 8] - d0, f3i[:, 9] - d0, f3i[:, 10], f3i[:, 11] - d0,
        f3i[:, 12] - d0, f3i[:, 13], f3i[:, 14], f3i[:, 15], f3i[:, 16],
        np.full(len(zz), g3[0]) * r72,
        np.full(len(zz), g3[1]) * r72,
    ])
    return np.hstack([F8, extra9]), d0, tapc, envc

def no_v3_feats(tid, t, no_rich_t, no_v3_d, zz, d8, dh):
    H = float(t["H"])
    g = no_v3_d[f"{tid}_glob"]
    pz = no_v3_d[f"{tid}_gz"]
    pf = no_v3_d[f"{tid}_prof"]
    pv = np.column_stack([np.interp(zz, pz, pf[:, j]) for j in range(pf.shape[1])])
    rem = np.clip(1.0 - zz / max(H, 1.0), 0.0, None)
    r72 = rem ** 0.72
    r50 = rem ** 0.50
    r90 = rem ** 0.90
    lq = no_local_q(t, no_rich_t, zz)[:, :2]
    return np.column_stack([
        d8, dh, zz / max(H, 1.0), np.full(len(zz), H),
        pv[:, 0], pv[:, 1], pv[:, 2], pv[:, 3], pv[:, 6], pv[:, 7],
        pv[:, 0] * r50, pv[:, 1] * r72,
        np.full(len(zz), g[1]) * r72, np.full(len(zz), g[1]) * r50, np.full(len(zz), g[1]) * r90,
        np.full(len(zz), g[2]) * r72, np.full(len(zz), g[3]) * r72, np.full(len(zz), g[4]) * r72,
        np.full(len(zz), g[9]) * r72, np.full(len(zz), g[10]) * r72, np.full(len(zz), g[11]) * r72,
        np.full(len(zz), g[13]) * r72, np.full(len(zz), g[18]), np.full(len(zz), g[16]),
        lq,
    ])

def fit_no_v9(Xs3, X17, Xv3, y_no, mask):
    mods_v7 = fit_no_v7(Xs3, X17, y_no, mask)
    m_r3 = make_pipeline(StandardScaler(), Ridge(alpha=3.0)).fit(Xv3[mask], y_no[mask])
    m_r10 = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(Xv3[mask], y_no[mask])
    return mods_v7, m_r3, m_r10

def predict_no_v9(d0, Fs3, F17, Fv3, mods9, w_v7=0.55):
    mods_v7, m_r3, m_r10 = mods9
    dv7 = predict_no_v7(d0, Fs3, F17, mods_v7, w_p=0.45)
    dr3 = ES.iso_dec(np.maximum(d0 + m_r3.predict(Fv3), 0.005), np.ones(len(d0)))
    dr10 = ES.iso_dec(np.maximum(d0 + m_r10.predict(Fv3), 0.005), np.ones(len(d0)))
    return w_v7 * dv7 + (1.0 - w_v7) * (0.5 * dr3 + 0.5 * dr10)

# --- From stem_v10.py ---

def fise_feats_v10(tid, t, c2, qp, zz, p8_k, hm, R, sec_d, sec2_d, cyl2_d, cyl3_d, sway_d):
    F9, d0, tapc, envc = fise_feats_v9(tid, t, c2, qp, zz, p8_k, hm, R, sec_d, sec2_d, cyl2_d, cyl3_d)
    H = max(float(t["H"]), 1.0)
    gz = sway_d[f"{tid}_gz"]
    sw = sway_d[f"{tid}_sway"]
    c50 = np.interp(zz, cyl2_d[f"{tid}_gz"], cyl2_d[f"{tid}_feats"][:, 0])
    si = np.column_stack([np.interp(zz, gz, sw[:, j]) for j in range(sw.shape[1])])
    # cols: d_min, d_maj, ecc, sp_min, sp_min90, sp_maj, r_iqr, r_2p20, r_2p30, d_desway, env_sway
    sw_feats = np.column_stack([
        si[:, 0] - d0,
        si[:, 3] - d0,
        si[:, 4] - d0,
        si[:, 9] - d0,
        si[:, 10] - d0,
        si[:, 2],
        si[:, 6],
        si[:, 7] - d0,
        si[:, 8] - d0,
        si[:, 9] - c50,
        zz / H,
    ])
    return np.hstack([F9, sw_feats]), d0, tapc, envc

def fit_fise_v10(X_fs, y0_fs, ytc_fs, ye_fs, src_fs, mj, mods8):
    hg_abs = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=220, learning_rate=0.025,
        max_leaf_nodes=12, min_samples_leaf=25, l2_regularization=6.0, random_state=0,
    ).fit(X_fs[mj, :144], ytc_fs[mj])
    lg_hub = lgb.LGBMRegressor(
        objective="huber", alpha=0.012, n_estimators=240, learning_rate=0.025,
        num_leaves=12, min_child_samples=25, reg_lambda=6.0, subsample=0.8,
        colsample_bytree=0.7, random_state=3, verbose=-1, n_jobs=4,
    ).fit(X_fs[mj, :144], ytc_fs[mj])

    ms = mj & (src_fs == "SE")
    mf = mj & (src_fs == "FI")
    se_r = make_pipeline(StandardScaler(), Ridge(alpha=150.0)).fit(X_fs[ms, 144:163], y0_fs[ms])
    se_a = make_pipeline(StandardScaler(), Ridge(alpha=350.0)).fit(X_fs[ms, :163], y0_fs[ms])

    sw_fi_r = make_pipeline(StandardScaler(), Ridge(alpha=200.0)).fit(X_fs[mf, 163:], y0_fs[mf])
    sw_fi_l = lgb.LGBMRegressor(
        objective="huber", alpha=0.012, max_depth=3, num_leaves=6,
        n_estimators=160, learning_rate=0.025, min_child_samples=40, reg_lambda=15.0,
        subsample=0.8, random_state=7, verbose=-1, n_jobs=4,
    ).fit(X_fs[mf, 163:], y0_fs[mf])
    sw_se_r = make_pipeline(StandardScaler(), Ridge(alpha=250.0)).fit(X_fs[ms, 163:], y0_fs[ms])
    return mods8, hg_abs, lg_hub, se_r, se_a, sw_fi_r, sw_fi_l, sw_se_r

def predict_fi_se_v10_parts(src, Ft, d0t, tct, ect, mods10):
    mods8, hg_abs, lg_hub, se_r, se_a, sw_fi_r, sw_fi_l, sw_se_r = mods10
    d8_ = predict_fi_se_v8(src, Ft[:, :144], d0t, tct, ect, mods8)
    n = len(d0t)
    if src == "FI":
        da = ES.iso_dec(np.maximum(tct + hg_abs.predict(Ft[:, :144]), 0.005), np.ones(n))
        dl = ES.iso_dec(np.maximum(tct + lg_hub.predict(Ft[:, :144]), 0.005), np.ones(n))
        d_v9 = 0.80 * d8_ + 0.10 * da + 0.10 * dl
        d_sw = 0.5 * (
            ES.iso_dec(np.maximum(d0t + sw_fi_r.predict(Ft[:, 163:]), 0.005), np.ones(n))
            + ES.iso_dec(np.maximum(d0t + sw_fi_l.predict(Ft[:, 163:]), 0.005), np.ones(n))
        )
        return d_v9, d_sw
    dr1 = ES.iso_dec(np.maximum(d0t + se_r.predict(Ft[:, 144:163]), 0.005), np.ones(n))
    dr2 = ES.iso_dec(np.maximum(d0t + se_a.predict(Ft[:, :163]), 0.005), np.ones(n))
    d_v9 = 0.70 * d8_ + 0.15 * dr1 + 0.15 * dr2
    d_sw = ES.iso_dec(np.maximum(d0t + sw_se_r.predict(Ft[:, 163:]), 0.005), np.ones(n))
    return d_v9, d_sw

# --- From stem_v11.py ---

KEEP_SE_90 = [i for i in range(92) if i not in (60, 61)]

KEEP_SE_161 = [i for i in range(163) if i not in (60, 61)]

def _iso(x):
    return ES.iso_dec(np.maximum(x, 0.005), np.ones(len(x)))

def _interp_nn(zz, key_prefix, tid, n_kind, nn1_d, nn2_d, nn3_d):
    if n_kind == "nn1":
        return np.interp(zz, nn1_d[f"{key_prefix}_z_{tid}"], nn1_d[f"{key_prefix}_d_{tid}"])
    if n_kind == "nn2":
        return np.interp(zz, nn2_d[f"{key_prefix}_z_{tid}"], nn2_d[f"{key_prefix}_d_{tid}"])
    if n_kind == "nn3":
        return np.interp(zz, nn3_d[f"{key_prefix}_z_{tid}"], nn3_d[f"{key_prefix}_d_{tid}"])
    if n_kind == "avg23":
        return 0.5 * (
            np.interp(zz, nn2_d[f"{key_prefix}_z_{tid}"], nn2_d[f"{key_prefix}_d_{tid}"])
            + np.interp(zz, nn3_d[f"{key_prefix}_z_{tid}"], nn3_d[f"{key_prefix}_d_{tid}"])
        )
    if n_kind == "avg13":
        return 0.5 * (
            np.interp(zz, nn1_d[f"{key_prefix}_z_{tid}"], nn1_d[f"{key_prefix}_d_{tid}"])
            + np.interp(zz, nn3_d[f"{key_prefix}_z_{tid}"], nn3_d[f"{key_prefix}_d_{tid}"])
        )
    if n_kind == "avg123":
        return (
            0.3 * np.interp(zz, nn1_d[f"{key_prefix}_z_{tid}"], nn1_d[f"{key_prefix}_d_{tid}"])
            + 0.3 * np.interp(zz, nn2_d[f"{key_prefix}_z_{tid}"], nn2_d[f"{key_prefix}_d_{tid}"])
            + 0.4 * np.interp(zz, nn3_d[f"{key_prefix}_z_{tid}"], nn3_d[f"{key_prefix}_d_{tid}"])
        )
    raise ValueError(f"Unknown nn kind: {n_kind}")

def fit_fise_v11(X_fs, y0_fs, ytc_fs, ye_fs, src_fs, mj):
    """Fit FI & shift-hardened SE Stage-2 models on `cyl4` + pure-geo features."""
    mf = mj & (src_fs == "FI")
    ms = mj & (src_fs == "SE")

    # FI blocks on 144 cols (now backed by cyl4 tap_cyl & env_c)
    X144 = X_fs[:, :144]
    j0 = _fit_fi_block(X144, y0_fs, mj, 14, 500.0)
    f0 = _fit_fi_block(X144, y0_fs, mf, 12, 300.0)
    jtc = _fit_fi_block(X144, ytc_fs, mj, 14, 500.0)
    ftc = _fit_fi_block(X144, ytc_fs, mf, 12, 300.0)
    je = _fit_fi_block(X144, ye_fs, mj, 12, 500.0)
    fe = _fit_fi_block(X144, ye_fs, mf, 10, 300.0)

    # Expanded FI L1/Huber GBMs on all 163 pure-geo + cyl4 f3/g3 cols
    hg_abs = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=220, learning_rate=0.025,
        max_leaf_nodes=12, min_samples_leaf=25, l2_regularization=6.0, random_state=0,
    ).fit(X_fs[mj, :163], ytc_fs[mj])
    lg_hub = lgb.LGBMRegressor(
        objective="huber", alpha=0.012, n_estimators=240, learning_rate=0.025,
        num_leaves=12, min_child_samples=25, reg_lambda=6.0, subsample=0.8,
        colsample_bytree=0.7, random_state=3, verbose=-1, n_jobs=4,
    ).fit(X_fs[mj, :163], ytc_fs[mj])
    lg_hub_e = lgb.LGBMRegressor(
        objective="huber", alpha=0.012, n_estimators=240, learning_rate=0.025,
        num_leaves=12, min_child_samples=25, reg_lambda=6.0, subsample=0.8,
        colsample_bytree=0.7, random_state=4, verbose=-1, n_jobs=4,
    ).fit(X_fs[mj, :163], ye_fs[mj])

    # Shift-hardened SE base (SE-only fit, bit-for-bit identical to S6 SE) + dedicated pure-cyl4 env_c branch
    se1 = make_pipeline(StandardScaler(), Ridge(alpha=200.0)).fit(X_fs[ms, :15], y0_fs[ms])
    se2 = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X_fs[ms, :15], y0_fs[ms])
    se3 = HistGradientBoostingRegressor(
        max_iter=100, learning_rate=0.03, max_leaf_nodes=6,
        min_samples_leaf=25, l2_regularization=10.0, random_state=0,
    ).fit(X_fs[ms, :15], y0_fs[ms])
    jet90 = ExtraTreesRegressor(
        n_estimators=250, min_samples_leaf=8, max_features=0.6, random_state=2, n_jobs=-1,
    ).fit(X_fs[mj][:, KEEP_SE_90], y0_fs[mj])
    jr90 = make_pipeline(StandardScaler(), Ridge(alpha=500.0)).fit(X_fs[mj][:, KEEP_SE_90], y0_fs[mj])
    se_r90 = make_pipeline(StandardScaler(), Ridge(alpha=300.0)).fit(X_fs[ms][:, KEEP_SE_90], y0_fs[ms])
    se_mods_clean = (se1, se2, se3, jet90, jr90, se_r90)
    se_r = make_pipeline(StandardScaler(), Ridge(alpha=150.0)).fit(X_fs[ms, 144:163], y0_fs[ms])
    se_a = make_pipeline(StandardScaler(), Ridge(alpha=350.0)).fit(X_fs[ms][:, KEEP_SE_161], y0_fs[ms])

    X_c4 = X_fs[:, 112:163]
    se_c4_r1 = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X_c4[ms], ye_fs[ms])
    se_c4_r2 = make_pipeline(StandardScaler(), Ridge(alpha=300.0)).fit(X_c4[ms], ye_fs[ms])
    se_c4_hg = HistGradientBoostingRegressor(
        max_iter=100, learning_rate=0.03, max_leaf_nodes=6,
        min_samples_leaf=25, l2_regularization=15.0, random_state=0,
    ).fit(X_c4[ms], ye_fs[ms])

    # Sway residual heads
    sw_fi_r = make_pipeline(StandardScaler(), Ridge(alpha=200.0)).fit(X_fs[mf, 163:], y0_fs[mf])
    sw_fi_l = lgb.LGBMRegressor(
        objective="huber", alpha=0.012, max_depth=3, num_leaves=6,
        n_estimators=160, learning_rate=0.025, min_child_samples=40, reg_lambda=15.0,
        subsample=0.8, random_state=7, verbose=-1, n_jobs=4,
    ).fit(X_fs[mf, 163:], y0_fs[mf])
    sw_se_r = make_pipeline(StandardScaler(), Ridge(alpha=250.0)).fit(X_fs[ms, 163:], y0_fs[ms])

    return (
        (j0, f0, jtc, ftc, je, fe, hg_abs, lg_hub, lg_hub_e),
        (se_mods_clean, se_r, se_a, se_c4_r1, se_c4_r2, se_c4_hg),
        (sw_fi_r, sw_fi_l, sw_se_r),
    )

def predict_fi_se_v11_parts(src, Ft, d0t, tct, ect, mods11):
    """Return `(d_main, d_c4_or_None, d_sway)` for one tree."""
    fi_blk, se_blk, sw_blk = mods11
    sw_fi_r, sw_fi_l, sw_se_r = sw_blk
    if src == "FI":
        j0, f0, jtc, ftc, je, fe, hg_abs, lg_hub, lg_hub_e = fi_blk
        Ft144 = Ft[:, :144]
        dj_t, dj_r = _pred_fi_block(d0t, Ft144, j0)
        df_t, df_r = _pred_fi_block(d0t, Ft144, f0)
        dt_jt, dt_jr = _pred_fi_block(tct, Ft144, jtc)
        dt_ft, dt_fr = _pred_fi_block(tct, Ft144, ftc)
        de_jt, de_jr = _pred_fi_block(ect, Ft144, je)
        de_ft, de_fr = _pred_fi_block(ect, Ft144, fe)
        p0 = 0.65 * (0.5 * dj_t + 0.5 * df_t) + 0.35 * (0.5 * dj_r + 0.5 * df_r)
        pt = 0.65 * (0.5 * dt_jt + 0.5 * dt_ft) + 0.35 * (0.5 * dt_jr + 0.5 * dt_fr)
        pe = 0.65 * (0.5 * de_jt + 0.5 * de_ft) + 0.35 * (0.5 * de_jr + 0.5 * de_fr)
        d8_fi = 0.35 * p0 + 0.35 * pt + 0.30 * pe
        da = _iso(tct + hg_abs.predict(Ft[:, :163]))
        dl = _iso(tct + lg_hub.predict(Ft[:, :163]))
        dle = _iso(ect + lg_hub_e.predict(Ft[:, :163]))
        d_main = 0.76 * d8_fi + 0.08 * da + 0.08 * dl + 0.08 * dle
        d_sw = 0.5 * (_iso(d0t + sw_fi_r.predict(Ft[:, 163:])) + _iso(d0t + sw_fi_l.predict(Ft[:, 163:])))
        return d_main, None, d_sw

    se_mods_clean, se_r, se_a, se_c4_r1, se_c4_r2, se_c4_hg = se_blk
    se1, se2, se3, jet90, jr90, se_r90 = se_mods_clean
    Ft90 = Ft[:, KEEP_SE_90]
    d_s3 = iso_blend_fise(d0t, Ft[:, :15], (se1, se2, se3), (0.4, 0.4, 0.2))
    d_et = iso_blend_fise(d0t, Ft90, (jet90,), (1.0,))
    d_sr = iso_blend_fise(d0t, Ft90, (jr90, se_r90), (0.5, 0.5))
    d_se_v6 = 0.75 * (0.5 * d_s3 + 0.5 * d_et) + 0.25 * d_sr
    dr1 = _iso(d0t + se_r.predict(Ft[:, 144:163]))
    dr2 = _iso(d0t + se_a.predict(Ft[:, KEEP_SE_161]))
    d_se_base = 0.70 * d_se_v6 + 0.15 * dr1 + 0.15 * dr2

    Ft_c4 = Ft[:, 112:163]
    d_se_c4 = (
        0.40 * _iso(ect + se_c4_r1.predict(Ft_c4))
        + 0.40 * _iso(ect + se_c4_r2.predict(Ft_c4))
        + 0.20 * _iso(ect + se_c4_hg.predict(Ft_c4))
    )
    d_sw = _iso(d0t + sw_se_r.predict(Ft[:, 163:]))
    return d_se_base, d_se_c4, d_sw

def predict_fi_c2(Ft144, d0t, tct, ect, mods_c2):
    """Exact 144-col cyl2 FI predictor from v10 (`mods8`, `hg_abs`, `lg_hub`)."""
    mods8, hg_abs, lg_hub = mods_c2
    d8_ = predict_fi_se_v8("FI", Ft144, d0t, tct, ect, mods8)
    return 0.80 * d8_ + 0.10 * _iso(tct + hg_abs.predict(Ft144)) + 0.10 * _iso(tct + lg_hub.predict(Ft144))

def no_dir_feats(F17, Fv3):
    """36-col NO feature set excluding `d8` (`m8_f`) dependency."""
    return np.hstack([F17[:, 1:], Fv3[:, 4:-2]])

def fit_no_dir(X_nodir, y_nodir, mask):
    return tuple(
        make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(X_nodir[mask], y_nodir[mask])
        for a in (5.0, 20.0, 60.0)
    )

def predict_no_dir(dh, F_nodir, mods_nodir):
    return np.mean([_iso(dh + m.predict(F_nodir)) for m in mods_nodir], axis=0)

def full_test_grid_and_extend_v11(tid, t, pred_fn):
    """Predict safely on `[0.3 .. H+0.5]`, then flat-extend stump `<= -2.0` and tip `>= laz_zmax`."""
    las = laspy.read(str(DATA / "test" / "laz" / f"{tid}.laz"))
    z_pts = np.asarray(las.z, dtype=np.float64)
    z_laz_min, z_laz_max = float(z_pts.min()), float(z_pts.max())
    H = float(t["H"])

    z_lo = min(-2.0, float(np.floor(z_laz_min * 10.0) / 10.0) - 0.5)
    z_hi = max(H + 1.0, float(np.ceil(z_laz_max * 10.0) / 10.0) + 0.5)

    zz_core = np.unique(np.round(np.concatenate([[0.6, 1.3, 2.0], np.arange(0.3, z_hi + 1e-6, 0.1)]), 3))
    zz_in = zz_core[zz_core <= H + 0.5 + 1e-6]
    D_in = ES.iso_dec(np.maximum(pred_fn(zz_in), 0.001), np.ones(len(zz_in)))

    zz_low = np.unique(np.round(np.arange(z_lo, 0.3 - 1e-6, 0.1), 3))
    D_low = np.full(len(zz_low), float(D_in[0]), dtype=np.float64)

    zz_hi_part = zz_core[zz_core > zz_in[-1] + 1e-6]
    D_hi = np.full(len(zz_hi_part), float(D_in[-1]), dtype=np.float64)

    zz = np.concatenate([zz_low, zz_in, zz_hi_part])
    D = ES.iso_dec(np.maximum(np.concatenate([D_low, D_in, D_hi]), 0.001), np.ones(len(zz)))
    return zz, D, z_laz_min, z_laz_max

def _run_v8_v10_baselines(trees, fise_tr, no_tr_tids, c2_tr, qp_tr, c6_tr, sec_tr, sec2_tr,
                          cyl2_tr, cyl3_tr, sway_tr, oof_w, no_tr, c4_tr, nv3_tr, base_oofs,
                          refs2, w, nn1_d, nn2_d, t0):
    """Compute exact Dual-CV `stem_v8` and `stem_v10` baselines on the current whorl cache."""
    v8_oofs, v10_tab_oofs, v10_sw_oofs = {}, {}, {}
    mods10_c2_folds = {}
    for mode in ("5f", "grp"):
        p8, ph = base_oofs[mode]
        split_t = {t: (zlib.crc32(t.encode()) % 5 if mode == "5f" else EV7.group_of(t)) for t in trees}

        rows_X, rows_y0, rows_ytc, rows_ye, rows_g, rows_s = [], [], [], [], [], []
        for tid in fise_tr:
            zr, dr = refs2[tid]
            F, d0, tapc, envc = fise_feats_v10(
                tid, trees[tid], c2_tr[tid], qp_tr[tid], zr, p8[tid], oof_w[tid],
                c6_tr[tid], sec_tr, sec2_tr, cyl2_tr, cyl3_tr, sway_tr,
            )
            rows_X.append(F); rows_y0.append(dr - d0); rows_ytc.append(dr - tapc); rows_ye.append(dr - envc)
            rows_g += [tid] * len(zr); rows_s += [SD.source_of(tid)] * len(zr)
        X_fs = np.vstack(rows_X)
        y0_fs, ytc_fs, ye_fs = map(np.concatenate, (rows_y0, rows_ytc, rows_ye))
        src_fs = np.array(rows_s)
        sp_fs = np.array([split_t[t] for t in rows_g])

        Xs3_l, X17_l, Xv3_l, y_no_l, g_no_l = [], [], [], [], []
        for tid in no_tr_tids:
            zr, dr = refs2[tid]
            d8 = np.interp(zr, *p8[tid]); dh = np.interp(zr, *ph[tid])
            Xs3_l.append(no_feats(trees[tid], no_tr[tid], zr, d8, dh))
            X17_l.append(no_pipe17_feats(tid, trees[tid], no_tr[tid], c4_tr, zr, d8, dh))
            Xv3_l.append(no_v3_feats(tid, trees[tid], no_tr[tid], nv3_tr, zr, d8, dh))
            y_no_l.append(dr - (0.6 * d8 + 0.4 * dh))
            g_no_l += [tid] * len(zr)
        Xs3, X17, Xv3 = map(np.vstack, (Xs3_l, X17_l, Xv3_l))
        y_no = np.concatenate(y_no_l)
        sp_no = np.array([split_t[t] for t in g_no_l])

        p_v8, p_v9, p_sw = {}, {}, {}
        for sv in sorted({split_t[t] for t in fise_tr}):
            mj = (sp_fs != sv)
            mods8 = fit_fise_v8(X_fs[:, :144], y0_fs, ytc_fs, ye_fs, src_fs, mj)
            mods10 = fit_fise_v10(X_fs, y0_fs, ytc_fs, ye_fs, src_fs, mj, mods8)
            if mode == "5f":
                mods10_c2_folds[sv] = (mods8, mods10[1], mods10[2])
            for tid in [t for t in fise_tr if split_t[t] == sv]:
                zz = ES.grid(trees[tid], 0.5)
                Ft, d0t, tct, ect = fise_feats_v10(
                    tid, trees[tid], c2_tr[tid], qp_tr[tid], zz, p8[tid], oof_w[tid],
                    c6_tr[tid], sec_tr, sec2_tr, cyl2_tr, cyl3_tr, sway_tr,
                )
                s = SD.source_of(tid)
                d8_p = predict_fi_se_v8(s, Ft[:, :144], d0t, tct, ect, mods8)
                if s == "SE":
                    dnn1 = np.interp(zz, nn1_d[f"{mode}_z_{tid}"], nn1_d[f"{mode}_d_{tid}"])
                    d8_p = ES.iso_dec(0.88 * d8_p + 0.12 * dnn1, np.ones(len(zz)))
                p_v8[tid] = (zz, d8_p)
                dv9, dsw = predict_fi_se_v10_parts(s, Ft, d0t, tct, ect, mods10)
                p_v9[tid] = (zz, dv9)
                p_sw[tid] = (zz, dsw)

        for sv in sorted({split_t[t] for t in no_tr_tids}):
            mn = (sp_no != sv)
            mods_no9 = fit_no_v9(Xs3, X17, Xv3, y_no, mn)
            mods_no7 = mods_no9[0]
            for tid in [t for t in no_tr_tids if split_t[t] == sv]:
                zz = p8[tid][0]; d8 = p8[tid][1]; dh = np.interp(zz, *ph[tid]); d0n = 0.6 * d8 + 0.4 * dh
                Fs3 = no_feats(trees[tid], no_tr[tid], zz, d8, dh)
                F17 = no_pipe17_feats(tid, trees[tid], no_tr[tid], c4_tr, zz, d8, dh)
                Fv3 = no_v3_feats(tid, trees[tid], no_tr[tid], nv3_tr, zz, d8, dh)
                p_v8[tid] = (zz, predict_no_v7(d0n, Fs3, F17, mods_no7, w_p=0.45))
                d_no9 = predict_no_v9(d0n, Fs3, F17, Fv3, mods_no9, w_v7=0.55)
                p_v9[tid] = (zz, d_no9)
                p_sw[tid] = (zz, d_no9)

        v8_oofs[mode] = p_v8
        v10_tab_oofs[mode] = p_v9
        v10_sw_oofs[mode] = p_sw
        print(f"Baseline v8/v10 {mode} pass done ({time.time()-t0:.1f}s)", flush=True)

    # Exact v10 Dual-CV sweeps (w_sway, then nn_picks)
    w_sway10 = {}
    for src in ("FI", "SE"):
        b5 = ES.summary(ES.errors(refs2, v10_tab_oofs["5f"]), w)[f"rmse_{src}"]
        bg = ES.summary(ES.errors(refs2, v10_tab_oofs["grp"]), w)[f"rmse_{src}"]
        best_sc, best_w = 0.5 * (b5 + bg), 0.0
        for ws in (0.05, 0.10, 0.15, 0.20):
            p5 = {t: (v10_tab_oofs["5f"][t][0], (1 - ws) * v10_tab_oofs["5f"][t][1] + ws * v10_sw_oofs["5f"][t][1] if SD.source_of(t) == src else v10_tab_oofs["5f"][t][1]) for t in v10_tab_oofs["5f"]}
            pg = {t: (v10_tab_oofs["grp"][t][0], (1 - ws) * v10_tab_oofs["grp"][t][1] + ws * v10_sw_oofs["grp"][t][1] if SD.source_of(t) == src else v10_tab_oofs["grp"][t][1]) for t in v10_tab_oofs["grp"]}
            s5 = ES.summary(ES.errors(refs2, p5), w)[f"rmse_{src}"]
            sg = ES.summary(ES.errors(refs2, pg), w)[f"rmse_{src}"]
            if s5 < b5 - 2e-6 and sg < bg - 2e-6 and 0.5 * (s5 + sg) < best_sc:
                best_sc, best_w = 0.5 * (s5 + sg), ws
        w_sway10[src] = best_w

    v10_sw = {
        md: {t: (zz, (1 - w_sway10[SD.source_of(t)]) * dt + w_sway10[SD.source_of(t)] * v10_sw_oofs[md][t][1] if SD.source_of(t) in w_sway10 and w_sway10[SD.source_of(t)] > 0 else dt)
             for t, (zz, dt) in v10_tab_oofs[md].items()}
        for md in ("5f", "grp")
    }

    nn_picks10 = {}
    for src in ("FI", "SE"):
        b5 = ES.summary(ES.errors(refs2, v10_sw["5f"]), w)[f"rmse_{src}"]
        bg = ES.summary(ES.errors(refs2, v10_sw["grp"]), w)[f"rmse_{src}"]
        best_sc, best_cfg = 0.5 * (b5 + bg), ("nn2", 0.0)
        for nk in ("nn1", "nn2", "avg"):
            for wn in (0.04, 0.08, 0.12):
                def _get(md, t):
                    zz = v10_sw[md][t][0]
                    if nk == "nn1":
                        return np.interp(zz, nn1_d[f"{md}_z_{t}"], nn1_d[f"{md}_d_{t}"])
                    if nk == "nn2":
                        return np.interp(zz, nn2_d[f"{md}_z_{t}"], nn2_d[f"{md}_d_{t}"])
                    return 0.5 * (np.interp(zz, nn1_d[f"{md}_z_{t}"], nn1_d[f"{md}_d_{t}"]) + np.interp(zz, nn2_d[f"{md}_z_{t}"], nn2_d[f"{md}_d_{t}"]))
                p5 = {t: (v10_sw["5f"][t][0], (1 - wn) * v10_sw["5f"][t][1] + wn * _get("5f", t) if SD.source_of(t) == src else v10_sw["5f"][t][1]) for t in v10_sw["5f"]}
                pg = {t: (v10_sw["grp"][t][0], (1 - wn) * v10_sw["grp"][t][1] + wn * _get("grp", t) if SD.source_of(t) == src else v10_sw["grp"][t][1]) for t in v10_sw["grp"]}
                s5 = ES.summary(ES.errors(refs2, p5), w)[f"rmse_{src}"]
                sg = ES.summary(ES.errors(refs2, pg), w)[f"rmse_{src}"]
                if s5 < b5 - 1e-6 and sg <= bg and 0.5 * (s5 + sg) < best_sc:
                    best_sc, best_cfg = 0.5 * (s5 + sg), (nk, wn)
        nn_picks10[src] = best_cfg

    v10_oofs = {}
    for md in ("5f", "grp"):
        p_out = {}
        for tid, (zz, dt) in v10_sw[md].items():
            s = SD.source_of(tid)
            if s in nn_picks10 and nn_picks10[s][1] > 0.0:
                nk, wn = nn_picks10[s]
                kind = "avg12" if nk == "avg" else nk
                if kind == "avg12":
                    dnn = 0.5 * (np.interp(zz, nn1_d[f"{md}_z_{tid}"], nn1_d[f"{md}_d_{tid}"]) + np.interp(zz, nn2_d[f"{md}_z_{tid}"], nn2_d[f"{md}_d_{tid}"]))
                else:
                    src_d = nn1_d if kind == "nn1" else nn2_d
                    dnn = np.interp(zz, src_d[f"{md}_z_{tid}"], src_d[f"{md}_d_{tid}"])
                p_out[tid] = (zz, _iso((1 - wn) * dt + wn * dnn))
            else:
                p_out[tid] = (zz, ES.iso_dec(np.maximum(dt, 0.005), np.ones(len(zz))))
        v10_oofs[md] = p_out
    print(f"Baseline stem_v10 config: w_sway={w_sway10}, nn_picks={nn_picks10}", flush=True)
    return v8_oofs, v10_oofs, v10_tab_oofs, mods10_c2_folds

def _extend_rows_view(oo):
    """Extend OOF grid downward to Z=-2.0 for mode='rows' evaluation."""
    out = {}
    for md in ("5f", "grp"):
        d_cov = {}
        for tid, (zz, dd) in oo[md].items():
            if zz[0] > -2.0:
                zl = np.arange(-2.0, zz[0] - 1e-6, 0.1)
                d_cov[tid] = (np.concatenate([zl, zz]), np.concatenate([np.full(len(zl), dd[0]), dd]))
            else:
                d_cov[tid] = (zz, dd)
        out[md] = d_cov
    return out

def main_v11(tag_arg=None, wtag_arg=None):
    t0 = time.time()
    tag = tag_arg or (sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "v11")
    wtag = wtag_arg or (sys.argv[2] if len(sys.argv) > 2 and not sys.argv[1].startswith("-") else "v14_pure")

    trees = SD.load("train")
    test = SD.load("test")
    c2_tr = load_c2("train")
    c2_te = load_c2("test")
    refs2, r = ES.read_refs(ES.V2)
    w = ES.test_weights(trees, refs2, test)

    tids_tr = sorted(set(r.TreeID) & set(trees))
    fise_tr = sorted([t for t in tids_tr if SD.source_of(t) in ("FI", "SE") and t in refs2])
    fise_te = sorted([t for t in test if SD.source_of(t) in ("FI", "SE")])
    no_tr_tids = sorted([t for t in tids_tr if SD.source_of(t) == "NO" and t in refs2])
    no_te_tids = sorted([t for t in test if SD.source_of(t) == "NO"])

    qp_tr = extract_fise_qprof("train", fise_tr, c2_tr)
    qp_te = extract_fise_qprof("test", fise_te, c2_te)
    c6_tr = load_c6_rings("train", fise_tr)
    c6_te = load_c6_rings("test", fise_te)

    load_d = lambda p: dict(np.load(p, allow_pickle=True))
    sec_tr = load_d(ROOT / "preds" / "fise_sec_train.npz")
    sec_te = load_d(ROOT / "preds" / "fise_sec_test.npz")
    sec2_tr = load_d(ROOT / "preds" / "fise_sec_v2_train.npz")
    sec2_te = load_d(ROOT / "preds" / "fise_sec_v2_test.npz")
    cyl2_tr = load_d(ROOT / "preds" / "stem_cyl_v2_train.npz")
    cyl2_te = load_d(ROOT / "preds" / "stem_cyl_v2_test.npz")
    cyl3_tr = load_d(ROOT / "preds" / "stem_cyl_v3_train.npz")
    cyl4_tr = load_d(ROOT / "preds" / "stem_cyl_v4_train.npz")
    cyl4_te = load_d(ROOT / "preds" / "stem_cyl_v4_test.npz")
    sway_tr = load_d(ROOT / "preds" / "stem_sway_train.npz")
    sway_te = load_d(ROOT / "preds" / "stem_sway_test.npz")
    oof_w = load_d(ROOT / "preds" / f"oof_{wtag}.npz")
    test_w = load_d(ROOT / "preds" / f"test_heat_{wtag}.npz")

    nn1_d = load_d(ROOT / "preds" / "stem_nn_fise.npz")
    nn2_d = load_d(ROOT / "preds" / "stem_nn_v2.npz")
    nn3_d = load_d(ROOT / "preds" / "stem_nn_v3.npz")

    no_tr = extract_no_rich("train", no_tr_tids, c2_tr)
    no_te = extract_no_rich("test", no_te_tids, c2_te)
    c4_tr = load_d(ROOT / "preds" / "no_stem_c4_train.npz")
    c4_te = load_d(ROOT / "preds" / "no_stem_c4_test.npz")
    nv3_tr = load_d(ROOT / "preds" / "no_stem_v3_train.npz")
    nv3_te = load_d(ROOT / "preds" / "no_stem_v3_test.npz")

    c4_te_safe = dict(c4_te)
    for tid in no_te_tids:
        g_arr = c4_te_safe[f"{tid}_g"].copy()
        g_arr[13] = min(float(g_arr[13]), 0.20)
        c4_te_safe[f"{tid}_g"] = g_arr

    base_oofs = {md: EV7.split_base_profiles(trees, r, md) for md in ("5f", "grp")}

    # 1. Exact v8 & v10 CV baselines on current whorl cache (+ cyl2 FI fold models)
    v8_oofs, v10_oofs, v10_tab_oofs, mods10_c2_folds = _run_v8_v10_baselines(
        trees, fise_tr, no_tr_tids, c2_tr, qp_tr, c6_tr, sec_tr, sec2_tr,
        cyl2_tr, cyl3_tr, sway_tr, oof_w, no_tr, c4_tr, nv3_tr, base_oofs,
        refs2, w, nn1_d, nn2_d, t0,
    )

    # 2. stem_v11 Dual-CV pass on cyl4 + shift-hardened SE + direct NO branch; store 5f fold models
    v11_parts = {}  # mode -> dict[tid -> (zz, d_main, d_se_c4, d_sway)]
    no_parts = {}   # mode -> dict[tid -> (zz, d_no9, d_nodir)]
    mods11_folds, mods_no9_folds, mods_nodir_folds = {}, {}, {}

    for mode in ("5f", "grp"):
        p8, ph = base_oofs[mode]
        split_t = {t: (zlib.crc32(t.encode()) % 5 if mode == "5f" else EV7.group_of(t)) for t in trees}

        rows_X, rows_y0, rows_ytc, rows_ye, rows_g, rows_s = [], [], [], [], [], []
        for tid in fise_tr:
            zr, dr = refs2[tid]
            F, d0, tapc, envc = fise_feats_v10(
                tid, trees[tid], c2_tr[tid], qp_tr[tid], zr, p8[tid], oof_w[tid],
                c6_tr[tid], sec_tr, sec2_tr, cyl4_tr, cyl4_tr, sway_tr,
            )
            rows_X.append(F); rows_y0.append(dr - d0); rows_ytc.append(dr - tapc); rows_ye.append(dr - envc)
            rows_g += [tid] * len(zr); rows_s += [SD.source_of(tid)] * len(zr)
        X_fs = np.vstack(rows_X)
        y0_fs, ytc_fs, ye_fs = map(np.concatenate, (rows_y0, rows_ytc, rows_ye))
        src_fs = np.array(rows_s)
        sp_fs = np.array([split_t[t] for t in rows_g])

        Xs3_l, X17_l, Xv3_l, Xnd_l, y_no_l, y_nd_l, g_no_l = [], [], [], [], [], [], []
        for tid in no_tr_tids:
            zr, dr = refs2[tid]
            d8 = np.interp(zr, *p8[tid]); dh = np.interp(zr, *ph[tid])
            Fs3 = no_feats(trees[tid], no_tr[tid], zr, d8, dh)
            F17 = no_pipe17_feats(tid, trees[tid], no_tr[tid], c4_tr, zr, d8, dh)
            Fv3 = no_v3_feats(tid, trees[tid], no_tr[tid], nv3_tr, zr, d8, dh)
            Xs3_l.append(Fs3); X17_l.append(F17); Xv3_l.append(Fv3)
            Xnd_l.append(no_dir_feats(F17, Fv3))
            y_no_l.append(dr - (0.6 * d8 + 0.4 * dh))
            y_nd_l.append(dr - dh)
            g_no_l += [tid] * len(zr)
        Xs3, X17, Xv3, X_nodir = map(np.vstack, (Xs3_l, X17_l, Xv3_l, Xnd_l))
        y_no, y_nodir = np.concatenate(y_no_l), np.concatenate(y_nd_l)
        sp_no = np.array([split_t[t] for t in g_no_l])

        p_fise, p_no = {}, {}
        for sv in sorted({split_t[t] for t in fise_tr}):
            mj = (sp_fs != sv)
            mods11 = fit_fise_v11(X_fs, y0_fs, ytc_fs, ye_fs, src_fs, mj)
            if mode == "5f":
                mods11_folds[sv] = mods11
            for tid in [t for t in fise_tr if split_t[t] == sv]:
                zz = ES.grid(trees[tid], 0.5)
                Ft, d0t, tct, ect = fise_feats_v10(
                    tid, trees[tid], c2_tr[tid], qp_tr[tid], zz, p8[tid], oof_w[tid],
                    c6_tr[tid], sec_tr, sec2_tr, cyl4_tr, cyl4_tr, sway_tr,
                )
                dm, dc4, dsw = predict_fi_se_v11_parts(SD.source_of(tid), Ft, d0t, tct, ect, mods11)
                p_fise[tid] = (zz, dm, dc4, dsw)

        for sv in sorted({split_t[t] for t in no_tr_tids}):
            mn = (sp_no != sv)
            mods_no9 = fit_no_v9(Xs3, X17, Xv3, y_no, mn)
            mods_nodir = fit_no_dir(X_nodir, y_nodir, mn)
            if mode == "5f":
                mods_no9_folds[sv] = mods_no9
                mods_nodir_folds[sv] = mods_nodir
            for tid in [t for t in no_tr_tids if split_t[t] == sv]:
                zz = p8[tid][0]; d8 = p8[tid][1]; dh = np.interp(zz, *ph[tid]); d0n = 0.6 * d8 + 0.4 * dh
                Fs3 = no_feats(trees[tid], no_tr[tid], zz, d8, dh)
                F17 = no_pipe17_feats(tid, trees[tid], no_tr[tid], c4_tr, zz, d8, dh)
                Fv3 = no_v3_feats(tid, trees[tid], no_tr[tid], nv3_tr, zz, d8, dh)
                Fnd = no_dir_feats(F17, Fv3)
                d_no9 = predict_no_v9(d0n, Fs3, F17, Fv3, mods_no9, w_v7=0.55)
                d_dir = predict_no_dir(dh, Fnd, mods_nodir)
                p_no[tid] = (zz, d_no9, d_dir)

        v11_parts[mode] = p_fise
        no_parts[mode] = p_no
        print(f"Stem v11 {mode} tabular pass done ({time.time()-t0:.1f}s)", flush=True)

    # Assembly helper combining cyl2+cyl4 FI, cyl4 SE, wind-sway, StemCurveNet, and NO branches
    def _assemble(mode, w_c4_fi=0.0, w_c4_se=0.0, w_sway=None, nn_picks=None, w_dir=0.0):
        w_sway = w_sway or {"FI": 0.0, "SE": 0.0}
        nn_picks = nn_picks or {"FI": ("nn3", 0.0), "SE": ("nn3", 0.0)}
        out = {}
        for tid, (zz, dm, dc4, dsw) in v11_parts[mode].items():
            s = SD.source_of(tid)
            if s == "FI":
                d_c2 = v10_tab_oofs[mode][tid][1]
                dt = (1.0 - w_c4_fi) * d_c2 + w_c4_fi * dm
            else:
                dt = dm if w_c4_se == 0.0 else (1.0 - w_c4_se) * dm + w_c4_se * dc4
            ws = w_sway.get(s, 0.0)
            if ws > 0.0:
                dt = (1.0 - ws) * dt + ws * dsw
            nk, wn = nn_picks[s]
            if wn > 0.0:
                dnn = _interp_nn(zz, mode, tid, nk, nn1_d, nn2_d, nn3_d)
                dt = ES.iso_dec((1.0 - wn) * dt + wn * dnn, np.ones(len(zz)))
            else:
                dt = ES.iso_dec(np.maximum(dt, 0.005), np.ones(len(zz)))
            out[tid] = (zz, dt)
        for tid, (zz, d9, ddir) in no_parts[mode].items():
            dt = (1.0 - w_dir) * d9 + w_dir * ddir if w_dir > 0.0 else d9
            out[tid] = (zz, ES.iso_dec(np.maximum(dt, 0.005), np.ones(len(zz))))
        return out

    # Sweep A_FI: cyl2 vs cyl4 FI ensemble weight w_c4_fi
    print("\n=== Sweep A_FI: FI cyl2+cyl4 Complementary Ensemble Dual-CV Sweep ===", flush=True)
    b5_fi = ES.summary(ES.errors(refs2, _assemble("5f", w_c4_fi=0.0)), w)["rmse_FI"]
    bg_fi = ES.summary(ES.errors(refs2, _assemble("grp", w_c4_fi=0.0)), w)["rmse_FI"]
    best_sc_fi, w_c4_fi = 0.5 * (b5_fi + bg_fi), 0.0
    print(f"  FI w_c4=0.00: 5f={b5_fi:.5f} | grp={bg_fi:.5f}", flush=True)
    for wc4f in (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 1.00):
        s5 = ES.summary(ES.errors(refs2, _assemble("5f", w_c4_fi=wc4f)), w)["rmse_FI"]
        sg = ES.summary(ES.errors(refs2, _assemble("grp", w_c4_fi=wc4f)), w)["rmse_FI"]
        print(f"  FI w_c4={wc4f:.2f}: 5f={s5:.5f} (base {b5_fi:.5f}) | grp={sg:.5f} (base {bg_fi:.5f})", flush=True)
        if s5 < b5_fi - 2e-6 and sg < bg_fi - 2e-6 and 0.5 * (s5 + sg) < best_sc_fi:
            best_sc_fi, w_c4_fi = 0.5 * (s5 + sg), wc4f
    print(f"  -> SELECTED FI w_c4_fi={w_c4_fi:.2f}", flush=True)

    # Sweep A_SE: SE dedicated cyl4 branch weight w_c4_se
    print("\n=== Sweep A_SE: SE cyl4 env_c Branch Dual-CV Sweep ===", flush=True)
    b5_se = ES.summary(ES.errors(refs2, _assemble("5f", w_c4_fi=w_c4_fi)), w)["rmse_SE"]
    bg_se = ES.summary(ES.errors(refs2, _assemble("grp", w_c4_fi=w_c4_fi)), w)["rmse_SE"]
    best_sc_c4, w_c4_se = 0.5 * (b5_se + bg_se), 0.0
    print(f"  SE w_c4=0.00: 5f={b5_se:.5f} | grp={bg_se:.5f}", flush=True)
    for wc4 in (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75):
        s5 = ES.summary(ES.errors(refs2, _assemble("5f", w_c4_fi=w_c4_fi, w_c4_se=wc4)), w)["rmse_SE"]
        sg = ES.summary(ES.errors(refs2, _assemble("grp", w_c4_fi=w_c4_fi, w_c4_se=wc4)), w)["rmse_SE"]
        print(f"  SE w_c4={wc4:.2f}: 5f={s5:.5f} (base {b5_se:.5f}) | grp={sg:.5f} (base {bg_se:.5f})", flush=True)
        if s5 < b5_se - 2e-6 and sg < bg_se - 2e-6 and 0.5 * (s5 + sg) < best_sc_c4:
            best_sc_c4, w_c4_se = 0.5 * (s5 + sg), wc4
    print(f"  -> SELECTED SE w_c4_se={w_c4_se:.2f}", flush=True)

    # Sweep B: FI & SE Sway residual Dual-CV
    print("\n=== Sweep B: Wind-Sway Debiasing Dual-CV Sweep (FI & SE) ===", flush=True)
    w_sway = {"FI": 0.0, "SE": 0.0}
    for src in ("FI", "SE"):
        b5 = ES.summary(ES.errors(refs2, _assemble("5f", w_c4_fi=w_c4_fi, w_c4_se=w_c4_se)), w)[f"rmse_{src}"]
        bg = ES.summary(ES.errors(refs2, _assemble("grp", w_c4_fi=w_c4_fi, w_c4_se=w_c4_se)), w)[f"rmse_{src}"]
        best_sc, best_ws = 0.5 * (b5 + bg), 0.0
        for ws in (0.05, 0.10, 0.15, 0.20):
            cand_w = {src: ws}
            s5 = ES.summary(ES.errors(refs2, _assemble("5f", w_c4_fi=w_c4_fi, w_c4_se=w_c4_se, w_sway=cand_w)), w)[f"rmse_{src}"]
            sg = ES.summary(ES.errors(refs2, _assemble("grp", w_c4_fi=w_c4_fi, w_c4_se=w_c4_se, w_sway=cand_w)), w)[f"rmse_{src}"]
            print(f"  {src} w_sway={ws:.2f}: 5f={s5:.5f} (base {b5:.5f}) | grp={sg:.5f} (base {bg:.5f})", flush=True)
            if s5 < b5 - 2e-6 and sg < bg - 2e-6 and 0.5 * (s5 + sg) < best_sc:
                best_sc, best_ws = 0.5 * (s5 + sg), ws
        w_sway[src] = best_ws
        print(f"  -> SELECTED {src} w_sway={best_ws:.2f}", flush=True)

    # Sweep C: FI & SE StemCurveNet Dual-CV blend
    print("\n=== Sweep C: StemCurveNet Dual-CV Blend Sweep (FI & SE) ===", flush=True)
    nn_picks = {"FI": ("nn3", 0.0), "SE": ("nn3", 0.0)}
    sweep_space = {
        "FI": (("nn1", "nn2", "nn3", "avg23", "avg13", "avg123"), (0.04, 0.08, 0.12, 0.16)),
        "SE": (("nn3", "avg23", "avg13"), (0.04, 0.08, 0.12)),
    }
    for src in ("FI", "SE"):
        b5 = ES.summary(ES.errors(refs2, _assemble("5f", w_c4_fi=w_c4_fi, w_c4_se=w_c4_se, w_sway=w_sway)), w)[f"rmse_{src}"]
        bg = ES.summary(ES.errors(refs2, _assemble("grp", w_c4_fi=w_c4_fi, w_c4_se=w_c4_se, w_sway=w_sway)), w)[f"rmse_{src}"]
        best_sc, best_cfg = 0.5 * (b5 + bg), ("nn3", 0.0)
        kinds, wns = sweep_space[src]
        for nk in kinds:
            for wn in wns:
                cand_nn = {"FI": ("nn3", 0.0), "SE": ("nn3", 0.0)}
                cand_nn[src] = (nk, wn)
                s5 = ES.summary(ES.errors(refs2, _assemble("5f", w_c4_fi=w_c4_fi, w_c4_se=w_c4_se, w_sway=w_sway, nn_picks=cand_nn)), w)[f"rmse_{src}"]
                sg = ES.summary(ES.errors(refs2, _assemble("grp", w_c4_fi=w_c4_fi, w_c4_se=w_c4_se, w_sway=w_sway, nn_picks=cand_nn)), w)[f"rmse_{src}"]
                if s5 < b5 - 1e-6 and sg <= bg and 0.5 * (s5 + sg) < best_sc:
                    best_sc, best_cfg = 0.5 * (s5 + sg), (nk, wn)
                print(f"  {src} [{nk:6s}] wn={wn:.2f}: 5f={s5:.5f} (base {b5:.5f}) | grp={sg:.5f} (base {bg:.5f})", flush=True)
        nn_picks[src] = best_cfg
        print(f"  -> SELECTED {src} nn={best_cfg}", flush=True)

    # Sweep D: NO direct taper predictor blend w_dir
    print("\n=== Sweep D: NO Direct Taper Dual-CV Sweep ===", flush=True)
    o0_5 = _assemble("5f", w_c4_fi, w_c4_se, w_sway, nn_picks, 0.0)
    o0_g = _assemble("grp", w_c4_fi, w_c4_se, w_sway, nn_picks, 0.0)
    b5_no = ES.summary(ES.errors(refs2, o0_5), w)["rmse_NO"]
    bg_no = ES.summary(ES.errors(refs2, o0_g), w)["rmse_NO"]
    r0 = _extend_rows_view({"5f": o0_5, "grp": o0_g})
    br5_no = ES.summary(ES.errors(refs2, r0["5f"], mode="rows"), w)["rmse_NO"]
    brg_no = ES.summary(ES.errors(refs2, r0["grp"], mode="rows"), w)["rmse_NO"]
    best_sc_no, w_dir = 0.5 * (b5_no + bg_no), 0.0
    print(f"  NO w_dir=0.00: interp(5f={b5_no:.5f}, grp={bg_no:.5f}) | rows(5f={br5_no:.5f}, grp={brg_no:.5f})", flush=True)
    for wd in (0.15, 0.25, 0.35, 0.50, 0.75, 1.00):
        o_5 = _assemble("5f", w_c4_fi, w_c4_se, w_sway, nn_picks, wd)
        o_g = _assemble("grp", w_c4_fi, w_c4_se, w_sway, nn_picks, wd)
        s5 = ES.summary(ES.errors(refs2, o_5), w)["rmse_NO"]
        sg = ES.summary(ES.errors(refs2, o_g), w)["rmse_NO"]
        rr = _extend_rows_view({"5f": o_5, "grp": o_g})
        r5 = ES.summary(ES.errors(refs2, rr["5f"], mode="rows"), w)["rmse_NO"]
        rg = ES.summary(ES.errors(refs2, rr["grp"], mode="rows"), w)["rmse_NO"]
        print(f"  NO w_dir={wd:.2f}: interp(5f={s5:.5f}, grp={sg:.5f}) | rows(5f={r5:.5f}, grp={rg:.5f})", flush=True)
        if s5 < b5_no - 1e-6 and sg < bg_no - 1e-6 and r5 <= br5_no + 1e-6 and rg <= brg_no + 1e-6:
            if 0.5 * (s5 + sg) < best_sc_no:
                best_sc_no, w_dir = 0.5 * (s5 + sg), wd
    print(f"  -> SELECTED NO w_dir={w_dir:.2f}", flush=True)

    v11_oofs = {md: _assemble(md, w_c4_fi, w_c4_se, w_sway, nn_picks, w_dir) for md in ("5f", "grp")}

    # 3. Full Diagnostics & Bootstrap CIs
    print("\n=== Stem Dual-CV Comparison (mode='interp': stem_v8 vs stem_v10 vs stem_v11) ===", flush=True)
    EV7.report_diagnostics("stem_v8", v8_oofs["5f"], v8_oofs["grp"], refs2, trees, w)
    EV7.report_diagnostics("stem_v10", v10_oofs["5f"], v10_oofs["grp"], refs2, trees, w)
    EV7.report_diagnostics("stem_v11", v11_oofs["5f"], v11_oofs["grp"], refs2, trees, w)

    print("\n=== Stem Dual-CV Comparison (mode='rows', Zmin=-2.0 on v10/v11) ===", flush=True)
    for nm, oo, ext in (("stem_v8", v8_oofs, False), ("stem_v10", v10_oofs, True), ("stem_v11", v11_oofs, True)):
        oo_cov = _extend_rows_view(oo) if ext else oo
        s5r = ES.summary(ES.errors(refs2, oo_cov["5f"], mode="rows"), w)
        sgr = ES.summary(ES.errors(refs2, oo_cov["grp"], mode="rows"), w)
        print(f"  {nm:8s} rows 5f : rmse={s5r['rmse']:.5f} FI={s5r['rmse_FI']:.5f} SE={s5r['rmse_SE']:.5f} NO={s5r['rmse_NO']:.5f} mix={s5r['rmse_testmix']:.5f}", flush=True)
        print(f"  {nm:8s} rows grp: rmse={sgr['rmse']:.5f} FI={sgr['rmse_FI']:.5f} SE={sgr['rmse_SE']:.5f} NO={sgr['rmse_NO']:.5f} mix={sgr['rmse_testmix']:.5f}", flush=True)

    print("\n=== Paired Stratified Bootstrap 95% CIs (2000 reps) ===", flush=True)
    for ref_nm, ref_oo in (("v8", v8_oofs), ("v10", v10_oofs)):
        for md_nm, md_key in (("5-fold", "5f"), ("Group", "grp")):
            er = ES.errors(refs2, ref_oo[md_key])
            e11 = ES.errors(refs2, v11_oofs[md_key])
            bi = ES.boot_idx(er, n_boot=2000) if "n_boot" in ES.boot_idx.__code__.co_varnames else ES.boot_idx(er)
            sr = ES.summary(er, w); s11 = ES.summary(e11, w)
            for key in ("rmse", "rmse_testmix", "rmse_FI", "rmse_SE", "rmse_NO"):
                d = [ES.summary(e11, w, i)[key] - ES.summary(er, w, i)[key] for i in bi]
                print(f"  {md_nm:6s} v11-{ref_nm:3s} d_{key:12s}: {s11[key]-sr[key]:+.5f} [95% {np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]", flush=True)

    for md in ("5f", "grp"):
        s8 = ES.summary(ES.errors(refs2, v8_oofs[md]), w)
        s10 = ES.summary(ES.errors(refs2, v10_oofs[md]), w)
        s11 = ES.summary(ES.errors(refs2, v11_oofs[md]), w)
        for base_nm, sb in (("stem_v8", s8), ("stem_v10", s10)):
            assert s11["rmse"] < sb["rmse"], f"{md} rmse did not beat {base_nm}: {s11['rmse']:.5f} vs {sb['rmse']:.5f}"
            assert s11["rmse_testmix"] < sb["rmse_testmix"], f"{md} rmse_testmix did not beat {base_nm}: {s11['rmse_testmix']:.5f} vs {sb['rmse_testmix']:.5f}"
        assert s11["rmse_FI"] <= s10["rmse_FI"], f"{md} rmse_FI regressed vs stem_v10: {s11['rmse_FI']:.5f} vs {s10['rmse_FI']:.5f}"
        assert s11["rmse_SE"] < s10["rmse_SE"] - 0.0001, f"{md} rmse_SE did not gain >0.1mm vs stem_v10: {s11['rmse_SE']:.5f} vs {s10['rmse_SE']:.5f}"
        assert s11["rmse_NO"] <= s10["rmse_NO"] + 1e-6, f"{md} rmse_NO regressed vs stem_v10: {s11['rmse_NO']:.5f} vs {s10['rmse_NO']:.5f}"

    # 4. Fit exact 5-fold Stage-1 models (`m8_folds`, `mh_folds`) for 5-fold bagged test inference
    fold_t = {t: zlib.crc32(t.encode()) % 5 for t in sorted(trees)}
    X8_raw, y8_raw, _, g8_raw, _ = SD.train_rows(trees, r)
    f8_raw = np.array([fold_t[t] for t in g8_raw])
    m8_folds = [SD.model().fit(X8_raw[f8_raw != k], y8_raw[f8_raw != k]) for k in range(5)]

    hx_l, hy_l, hg_l = [], [], []
    for tid, gr in r.groupby("TreeID"):
        if tid in trees:
            hx_l.append(EV.honly_feats(trees[tid], tid, gr.Z.values))
            hy_l.append(gr.D.values)
            hg_l += [tid] * len(gr)
    Xh_raw, yh_raw = np.vstack(hx_l), np.concatenate(hy_l)
    fh_raw = np.array([fold_t[t] for t in hg_l])
    mh_folds = [
        HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
            min_samples_leaf=20, l2_regularization=1.0, random_state=0,
        ).fit(Xh_raw[fh_raw != k], yh_raw[fh_raw != k])
        for k in range(5)
    ]

    # Quick exactness check vs EV7 base_oofs['5f']
    p8_5f = base_oofs["5f"][0]
    m8_diff = max(
        np.max(np.abs(p8_5f[t][1] - np.maximum(SD.feats(trees[t], t, p8_5f[t][0])[1] + m8_folds[fold_t[t]].predict(SD.feats(trees[t], t, p8_5f[t][0])[0]), 0.005)))
        for t in tids_tr
    )
    print(f"\n5-fold Stage-1 reproduction max diff vs EV7: {m8_diff:.2e}", flush=True)

    # 5. Bagged Test Inference & Safe Tip/Stump Coverage
    rows = []
    te_profs = {}
    for tid in sorted(test):
        t = test[tid]
        s = SD.source_of(tid)

        def _pred(zz):
            F8, dfit = SD.feats(t, tid, zz)
            d8 = np.mean([np.maximum(dfit + m.predict(F8), 0.001) for m in m8_folds], axis=0)
            if s in ("FI", "SE"):
                Ft, d0t, tct, ect = fise_feats_v10(
                    tid, t, c2_te[tid], qp_te[tid], zz, (zz, d8), test_w[tid],
                    c6_te[tid], sec_te, sec2_te, cyl4_te, cyl4_te, sway_te,
                )
                mains, c4s, sws = [], [], []
                for sv in range(5):
                    dm, dc4, dsw = predict_fi_se_v11_parts(s, Ft, d0t, tct, ect, mods11_folds[sv])
                    mains.append(dm); c4s.append(dc4); sws.append(dsw)
                d_main = np.mean(mains, axis=0)
                d_sw = np.mean(sws, axis=0)
                if s == "FI":
                    if w_c4_fi < 1.0 - 1e-9:
                        Ft_c2, d0t_2, _, tct_c2, ect_c2 = fise_feats_v8(
                            tid, t, c2_te[tid], qp_te[tid], zz, (zz, d8), test_w[tid],
                            c6_te[tid], sec_te, sec2_te, cyl2_te,
                        )
                        d_c2 = np.mean(
                            [predict_fi_c2(Ft_c2, d0t_2, tct_c2, ect_c2, mods10_c2_folds[sv]) for sv in range(5)],
                            axis=0,
                        )
                        dt = (1.0 - w_c4_fi) * d_c2 + w_c4_fi * d_main
                    else:
                        dt = d_main
                else:
                    dt = d_main if w_c4_se == 0.0 else (1.0 - w_c4_se) * d_main + w_c4_se * np.mean(c4s, axis=0)
                ws = w_sway[s]
                if ws > 0.0:
                    dt = (1.0 - ws) * dt + ws * d_sw
                nk, wn = nn_picks[s]
                if wn > 0.0:
                    dnn = _interp_nn(zz, "te", tid, nk, nn1_d, nn2_d, nn3_d)
                    dt = (1.0 - wn) * dt + wn * dnn
                return dt
            Fh = EV.honly_feats(t, tid, zz)
            dh = np.mean([np.maximum(m.predict(Fh), 0.001) for m in mh_folds], axis=0)
            d0n = 0.6 * d8 + 0.4 * dh
            Fs3 = no_feats(t, no_te[tid], zz, d8, dh)
            F17 = no_pipe17_feats(tid, t, no_te[tid], c4_te_safe, zz, d8, dh)
            Fv3 = no_v3_feats(tid, t, no_te[tid], nv3_te, zz, d8, dh)
            Fnd = no_dir_feats(F17, Fv3)
            d_no9 = np.mean([predict_no_v9(d0n, Fs3, F17, Fv3, mods_no9_folds[sv], w_v7=0.55) for sv in range(5)], axis=0)
            if w_dir > 0.0:
                d_dir = np.mean([predict_no_dir(dh, Fnd, mods_nodir_folds[sv]) for sv in range(5)], axis=0)
                return (1.0 - w_dir) * d_no9 + w_dir * d_dir
            return d_no9

        zz, D, z_laz_min, z_laz_max = full_test_grid_and_extend_v11(tid, t, _pred)
        assert zz.min() <= -2.0 + 1e-6 and zz.min() <= z_laz_min + 1e-6, f"Missing low Z on {tid}: zmin={zz.min()} laz={z_laz_min}"
        assert zz.max() >= z_laz_max - 1e-6, f"Missing high Z on {tid}: zmax={zz.max()} laz={z_laz_max}"
        assert np.all(np.isfinite(D)) and np.all(D > 0) and np.all(np.diff(D) <= 1e-6), f"Invalid stem profile on {tid}"
        te_profs[tid] = (zz, D)
        rows += [(tid, float(a), round(float(b), 5)) for a, b in zip(zz, D)]

    # 6. Train-vs-Test alignment sanity check against cyl4 env (z <= H)
    print("\n=== Train-vs-Test Alignment vs cyl4 env_c (z <= H) ===", flush=True)
    for src in ("FI", "SE"):
        tr_diffs = []
        for t in fise_tr:
            if SD.source_of(t) != src:
                continue
            zz, dd = v11_oofs["5f"][t]
            m = zz <= float(trees[t]["H"])
            tr_diffs.append(np.mean(dd[m] - np.interp(zz[m], cyl4_tr[f"{t}_gz"], cyl4_tr[f"{t}_feats"][:, 9])))
        te_diffs = []
        for t in fise_te:
            if SD.source_of(t) != src:
                continue
            zz, dd = te_profs[t]
            m = (zz >= 0.3) & (zz <= float(test[t]["H"]))
            te_diffs.append(np.mean(dd[m] - np.interp(zz[m], cyl4_te[f"{t}_gz"], cyl4_te[f"{t}_feats"][:, 9])))
        drift = float(np.mean(te_diffs) - np.mean(tr_diffs))
        print(f"  {src}: tr5f_mean(v11-c4env)={np.mean(tr_diffs):+.5f} | te_mean(v11-c4env)={np.mean(te_diffs):+.5f} | drift={drift:+.5f}", flush=True)
        assert abs(drift) < 0.003, f"{src} train-vs-test drift vs c4env exceeds 3.0mm: {drift:+.5f}"

    out_csv = ROOT / "preds" / f"stem_{tag}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out = pd.DataFrame(rows, columns=["TreeID", "Z", "D"])
    df_out.to_csv(out_csv, index=False)

    # Per-source test output summary
    df_out["src"] = df_out["TreeID"].map(SD.source_of)
    for src in ("FI", "SE", "NO"):
        sub = df_out[df_out["src"] == src]
        print(f"  test {src}: {sub['TreeID'].nunique()} trees, {len(sub)} rows, D=[{sub['D'].min():.4f}, med={sub['D'].median():.4f}, {sub['D'].max():.4f}]", flush=True)

    print(
        f"\nWrote {out_csv} ({len(df_out)} rows, {df_out['TreeID'].nunique()}/64 trees, "
        f"w_c4_fi={w_c4_fi}, w_c4_se={w_c4_se}, w_sway={w_sway}, nn_picks={nn_picks}, w_dir={w_dir}) in {time.time()-t0:.1f}s",
        flush=True,
    )

_NS = SimpleNamespace(**{k: v for k, v in globals().items() if not k.startswith("__")})
S3 = S4 = S5 = S6 = S7 = S8 = S9 = S10 = S11 = _NS

if __name__ == "__main__":
    if "--stage" not in sys.argv and ("-h" in sys.argv or "--help" in sys.argv):
        print("usage:", Path(sys.argv[0]).name, "--stage {v11} [stage args...]")
        raise SystemExit(0)
    _ap = argparse.ArgumentParser(add_help=False)
    _ap.add_argument("--stage", choices=["v11"], required=True)
    _a, _rest = _ap.parse_known_args()
    sys.argv = [sys.argv[0], *_rest]
    if _a.stage == "v11":
        main_v11()
