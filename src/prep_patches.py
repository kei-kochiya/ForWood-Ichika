"""Extract high-resolution raw .laz 2D (dz, rho) branch-ray patches + aligned 1D heatmaps + TLS-LR scalars.

100% CPU multiprocessing (~15-25s total for all 156 TLS train + 57 TLS test trees).
Zero GPU usage during extraction so Docker workloads are unaffected.

Usage:
  e:\\coda\\.venv\\Scripts\\python.exe src/prep_patches.py [--workers 4]
"""
import argparse, os, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
import evalcv as E
import prep6 as P6
import score_v2 as S
import whorl_cnn as W
from ensemble import src_of

SITES = ("center", "edge", "north", "road", "west")
HEAT_TAGS = ("v5", "d2rm", "gru1", "n1", "nrm2", "unet2", "se_ug1", "tls_2cm_ug1")
SCALAR_COLS = [
    "h_v5", "d2rm", "gru1", "n1", "nrm2", "unet2", "se_ug1", "tls_2cm_ug1",
    "sharp5", "d_min_nb", "h_rel_nb", "zr",
    "w3_1", "opp_1", "r31_1", "w3_0", "opp_0",
    "r_bark", "H", "rem_rel", "is_se",
]

N_DZ = 65
DZ_STEP = 0.0075
DZ_HALF = 0.5 * N_DZ * DZ_STEP   # 0.24375 m
DZ_GRID = (np.arange(N_DZ, dtype=np.float64) - 32.0) * DZ_STEP
RHO_EDGES = np.array(
    [-0.03, -0.01, 0.00, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.10,
     0.13, 0.16, 0.20, 0.25, 0.30, 0.38, 0.48, 0.60, 0.80],
    dtype=np.float64,
)
N_RHO = len(RHO_EDGES) - 1       # 18
NS = 36
SZ = 0.05


def _w6_stats(M):
    L = M.shape[0]
    w1 = np.zeros(L, np.float32)
    w3 = np.zeros(L, np.float32)
    opp = np.zeros(L, np.float32)
    for sh in (0, 2, 4):
        Ms = np.roll(M, sh, axis=1) if sh else M
        w = Ms.reshape(L, 6, 6).max(axis=2)
        ws = np.sort(w, axis=1)
        w1 += ws[:, -1]
        w3 += ws[:, -3]
        opp += np.minimum(w[:, :3], w[:, 3:]).mean(axis=1)
    inv = 1.0 / 3.0
    return w1 * inv, w3 * inv, opp * inv


def _bgsub(M):
    s31 = uniform_filter1d(M, 31, axis=0, mode="nearest")
    s9 = uniform_filter1d(M, 9, axis=0, mode="nearest")
    return np.maximum(M - (31.0 * s31 - 9.0 * s9) / 22.0, 0.0).astype(np.float32)


def _subbin_z(h, zb, pk):
    dz = float(zb[1] - zb[0])
    out = np.empty(len(pk), np.float64)
    for j, i in enumerate(pk):
        if 0 < i < len(h) - 1:
            a, b, c = float(h[i - 1]), float(h[i]), float(h[i + 1])
            den = a - 2.0 * b + c
            off = 0.5 * (a - c) / den if abs(den) > 1e-9 else 0.0
            out[j] = float(zb[i]) + float(np.clip(off, -0.45, 0.45)) * dz
        else:
            out[j] = float(zb[i])
    return out


def _safe_surface(ci, sec, rho, nzc):
    m = np.abs(rho) < 0.05
    g = pd.DataFrame({"c": ci[m], "s": sec[m], "r": rho[m]}).groupby(["c", "s"]).r.median()
    M = np.full((nzc, NS), np.nan)
    M[g.index.get_level_values(0), g.index.get_level_values(1)] = g.values
    Srf = pd.DataFrame(M).rolling(9, center=True, min_periods=2).median().values
    row = np.zeros(nzc, dtype=np.float64)
    has_fin = np.isfinite(Srf).any(axis=1)
    if has_fin.any():
        row[has_fin] = np.nanmedian(Srf[has_fin], axis=1)
    return np.where(np.isfinite(Srf), Srf, row[:, None])


def _process_tree(job):
    split, tid, heats_tree, fold_id, gt = job
    import laspy

    c6 = np.load(ROOT / "cache6" / split / f"{tid}.npz")
    zb = c6["zb"].astype(np.float64)
    H = float(c6["H"])
    R = c6["R"].astype(np.float32)
    h_v5 = heats_tree["v5"]
    is_se = 1 if src_of(tid) == "SE" else 0
    dist_cand = 5 if is_se else 8

    # Candidate extraction strictly at >= 0.35 m from pure v5 1-cm grid
    pk_all, _ = find_peaks(h_v5, height=0.10, distance=dist_cand)
    pzs_all = _subbin_z(h_v5, zb, pk_all)
    keep_c = pzs_all >= 0.35
    pk = pk_all[keep_c]
    pzs = pzs_all[keep_c]
    if len(pk) == 0:
        valid_b = np.flatnonzero(zb >= 0.35)
        bi = int(valid_b[np.argmax(h_v5[valid_b])]) if len(valid_b) else int(np.argmax(h_v5))
        pk = np.array([bi], dtype=np.int64)
        pzs = np.array([float(zb[bi])], dtype=np.float64)

    w1_1, w3_1, opp_1 = _w6_stats(maximum_filter1d(_bgsub(R[:, :, 1]), 5, axis=0))
    w1_0, w3_0, opp_0 = _w6_stats(maximum_filter1d(_bgsub(R[:, :, 0]), 5, axis=0))

    # Read raw .laz points & compute bark-surface residual e
    las = laspy.read(str(DATA / split / "laz" / f"{tid}.laz"))
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)

    ax = np.interp(z, c6["sz"], c6["sx"])
    ay = np.interp(z, c6["sz"], c6["sy"])
    sr = np.interp(z, c6["sz"], c6["sr"])
    dx, dy = x - ax, y - ay
    rho = np.hypot(dx, dy) - sr
    sec = ((np.arctan2(dy, dx) + np.pi) / (2.0 * np.pi) * NS).astype(np.int32) % NS
    nzc = int(np.ceil((zb[-1] + 0.01) / SZ)) + 1

    ks = (rho > -0.08) & (rho < 0.35)
    ci_s = np.clip((z[ks] / SZ).astype(np.int32), 0, nzc - 1)
    Srf = _safe_surface(ci_s, sec[ks], rho[ks], nzc)

    mp = (rho >= -0.05) & (rho < 0.85)
    zm = z[mp]
    rm = rho[mp]
    sm = sec[mp]
    u = np.clip(zm / SZ - 0.5, 0.0, nzc - 1.0)
    i0 = np.minimum(u.astype(np.int32), nzc - 2)
    w = u - i0
    em = rm - ((1.0 - w) * Srf[i0, sm] + w * Srf[i0 + 1, sm])

    ok = (em >= -0.03) & (em < 0.80)
    zo = zm[ok]
    eo = em[ok]
    so = sm[ok]
    ord_z = np.argsort(zo)
    zo, eo, so = zo[ord_z], eo[ord_z], so[ord_z]
    ro_bin = np.clip(np.searchsorted(RHO_EDGES, eo, side="right") - 1, 0, N_RHO - 1)

    nc = len(pk)
    patches = np.zeros((nc, 6, N_DZ, N_RHO), dtype=np.float16)
    hpatch = np.zeros((nc, len(HEAT_TAGS), N_DZ), dtype=np.float16)
    scalars = np.zeros((nc, len(SCALAR_COLS)), dtype=np.float32)
    d_gt = np.zeros(nc, dtype=np.float32)
    y_cls = np.zeros(nc, dtype=np.int64)
    has_loc = np.zeros(nc, dtype=np.int64)

    w0_all = (so // 6).astype(np.int32)
    w1_all = (((so + 3) % NS) // 6).astype(np.int32)
    stack_h = np.stack([heats_tree[t] for t in HEAT_TAGS], axis=0)   # (8, L)

    for j, i in enumerate(pk):
        zc = float(pzs[j])
        dp = zc - float(pzs[j - 1]) if j > 0 else 1.0
        dn = float(pzs[j + 1]) - zc if j < nc - 1 else 1.0
        hp = float(h_v5[pk[j - 1]]) if j > 0 else 0.0
        hn = float(h_v5[pk[j + 1]]) if j < nc - 1 else 0.0
        lo5, hi5 = max(0, i - 5), min(len(h_v5), i + 6)
        lo2, hi2 = max(0, i - 2), min(len(h_v5), i + 3)
        r_b = float(np.interp(zc, c6["sz"], c6["sr"]))

        scalars[j] = [
            float(h_v5[i]),
            float(heats_tree["d2rm"][lo2:hi2].max()),
            float(heats_tree["gru1"][lo2:hi2].max()),
            float(heats_tree["n1"][lo2:hi2].max()),
            float(heats_tree["nrm2"][lo2:hi2].max()),
            float(heats_tree["unet2"][lo2:hi2].max()),
            float(heats_tree["se_ug1"][lo2:hi2].max()),
            float(heats_tree["tls_2cm_ug1"][lo2:hi2].max()),
            float(h_v5[i] - h_v5[lo5:hi5].mean()),
            float(min(dp, dn)),
            float(h_v5[i] - max(hp if dp < 0.12 else 0.0, hn if dn < 0.12 else 0.0)),
            float(zc / max(H, 1.0)),
            float(w3_1[i]),
            float(opp_1[i]),
            float(w3_1[i] / (w1_1[i] + 0.05)),
            float(w3_0[i]),
            float(opp_0[i]),
            r_b,
            H,
            float((H - zc) / max(H, 1.0)),
            float(is_se),
        ]

        # Aligned 1-D heatmap patches (8, 65)
        zg = zc + DZ_GRID
        u_h = (zg - float(zb[0])) / 0.01
        hi0 = np.clip(np.floor(u_h).astype(np.int32), 0, len(zb) - 2)
        wh = u_h - hi0
        out_b = (u_h < 0.0) | (u_h > len(zb) - 1.0)
        hp_j = stack_h[:, hi0] * (1.0 - wh) + stack_h[:, hi0 + 1] * wh
        hp_j[:, out_b] = 0.0
        hpatch[j] = hp_j.astype(np.float16)

        # Raw .laz 2-D (dz, rho) wedge patch (6, 65, 18)
        a_i = int(np.searchsorted(zo, zc - DZ_HALF, side="left"))
        b_i = int(np.searchsorted(zo, zc + DZ_HALF, side="left"))
        if b_i > a_i:
            zb_bin = np.floor((zo[a_i:b_i] - (zc - DZ_HALF)) / DZ_STEP).astype(np.int32)
            valid = (zb_bin >= 0) & (zb_bin < N_DZ)
            zb_bin = zb_bin[valid]
            rb = ro_bin[a_i:b_i][valid]
            W0 = np.zeros((N_DZ, N_RHO, 6), dtype=np.float32)
            W1 = np.zeros((N_DZ, N_RHO, 6), dtype=np.float32)
            np.add.at(W0, (zb_bin, rb, w0_all[a_i:b_i][valid]), 1.0)
            np.add.at(W1, (zb_bin, rb, w1_all[a_i:b_i][valid]), 1.0)

            tot = W0.sum(axis=-1)
            ch0 = np.log1p(tot)
            ch1 = tot / (tot.mean(axis=0, keepdims=True) + 0.5)
            ch2 = 0.5 * ((W0 > 0).mean(axis=-1) + (W1 > 0).mean(axis=-1))
            Ws0 = np.sort(W0, axis=-1)
            Ws1 = np.sort(W1, axis=-1)
            ch3 = 0.5 * (np.log1p(Ws0[:, :, -1]) + np.log1p(Ws1[:, :, -1]))
            ch4 = 0.5 * (np.log1p(Ws0[:, :, -3]) + np.log1p(Ws1[:, :, -3]))
            ch5 = 0.5 * (
                np.log1p(np.minimum(W0[:, :, :3], W0[:, :, 3:]).mean(axis=-1))
                + np.log1p(np.minimum(W1[:, :, :3], W1[:, :, 3:]).mean(axis=-1))
            )
            patches[j] = np.stack([ch0, ch1, ch2, ch3, ch4, ch5], axis=0).astype(np.float16)

        if gt is not None and len(gt) > 0:
            diffs = gt - zc
            gj = int(np.argmin(np.abs(diffs)))
            dg = float(diffs[gj])
            d_gt[j] = dg
            y_cls[j] = 1 if abs(dg) <= S.TOL + S.EPS else 0
            has_loc[j] = 1 if abs(dg) <= 0.12 else 0

    site_id = SITES.index(tid.split("_")[0]) if is_se else -1
    plot_id = int(tid) // 100 if not is_se else -1

    return dict(
        tid=tid, nc=nc,
        patches=patches, hpatch=hpatch, scalars=scalars,
        z=pzs.astype(np.float64),
        is_se=np.full(nc, is_se, np.int64),
        fold=np.full(nc, fold_id, np.int64),
        site=np.full(nc, site_id, np.int64),
        plot=np.full(nc, plot_id, np.int64),
        k_arr=np.array([tid] * nc),
        d_gt=d_gt, y_cls=y_cls, has_loc=has_loc,
    )


def build_split(split, fold_map, refs, workers=4):
    t0 = time.time()
    c2_dir = ROOT / "cache2" / split
    tls_ids = sorted(p.stem for p in c2_dir.glob("*.npz") if src_of(p.stem) in ("FI", "SE"))
    pfx = "oof" if split == "train" else "test_heat"

    # Load and align 8 heatmaps onto exact 1-cm cache2 grid per tree
    loaded = {t: dict(np.load(ROOT / "preds" / f"{pfx}_{t}.npz")) for t in HEAT_TAGS}
    jobs = []
    for k in tls_ids:
        zb2 = np.load(c2_dir / f"{k}.npz")["zb"]
        heats_k = {}
        zb1 = None
        for t in HEAT_TAGS:
            v = np.asarray(loaded[t][k], np.float32)
            if len(v) == len(zb2):
                heats_k[t] = v
            else:
                if zb1 is None:
                    zb1 = np.load(ROOT / "cache" / split / f"{k}.npz")["zb"]
                heats_k[t] = np.interp(zb2, zb1, v).astype(np.float32)
        jobs.append((split, k, heats_k, int(fold_map.get(k, -1)), refs.get(k) if refs else None))

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with Pool(workers) as pool:
        res = list(pool.map(_process_tree, jobs))

    out = dict(
        patches=np.concatenate([r["patches"] for r in res], axis=0),
        hpatch=np.concatenate([r["hpatch"] for r in res], axis=0),
        scalars=np.concatenate([r["scalars"] for r in res], axis=0),
        z=np.concatenate([r["z"] for r in res], axis=0),
        is_se=np.concatenate([r["is_se"] for r in res], axis=0),
        fold=np.concatenate([r["fold"] for r in res], axis=0),
        site=np.concatenate([r["site"] for r in res], axis=0),
        plot=np.concatenate([r["plot"] for r in res], axis=0),
        k=np.concatenate([r["k_arr"] for r in res], axis=0).astype(str),
        d_gt=np.concatenate([r["d_gt"] for r in res], axis=0),
        y_cls=np.concatenate([r["y_cls"] for r in res], axis=0),
        has_loc=np.concatenate([r["has_loc"] for r in res], axis=0),
        scalar_cols=np.array(SCALAR_COLS),
        heat_tags=np.array(HEAT_TAGS),
    )
    assert not np.isnan(out["patches"]).any(), "NaN in patches!"
    assert not np.isnan(out["hpatch"]).any(), "NaN in hpatch!"
    assert not np.isnan(out["scalars"]).any(), "NaN in scalars!"

    out_p = ROOT / "preds" / f"tls_patches_{split}.npz"
    np.savez_compressed(out_p, **out)
    print(
        f"[{split}] saved {out_p.name} in {time.time() - t0:.1f}s | "
        f"N={len(out['z'])} (FI={(out['is_se']==0).sum()}, SE={(out['is_se']==1).sum()}) | "
        f"patches={out['patches'].shape} hpatch={out['hpatch'].shape} scalars={out['scalars'].shape} | "
        f"y_cls+={out['y_cls'].sum()} has_loc={out['has_loc'].sum()}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    labels = DATA / "train/branch_references.csv"
    b = pd.read_csv(labels)
    b["TreeID"] = b.TreeID.astype(str)
    refs = {k: np.sort(g.Z.values.astype(np.float64)) for k, g in b.groupby("TreeID")}
    src = dict(zip(b.TreeID, b.source))
    all_ids = sorted(p.stem for p in (ROOT / "cache2/train").glob("*.npz"))
    fold_map = W.folds_for(all_ids, src)

    build_split("train", fold_map, refs, workers=args.workers)
    build_split("test", {}, None, workers=args.workers)


if __name__ == "__main__":
    main()
