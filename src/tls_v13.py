"""Phase 2 (v13_pure): Lock Verified Intensity-Free 8-View FI & SE Whorls.

- FI: Clean 1-cm heatmap blend 0.26*v5 + 0.18*mv2d_tls1 + 0.48*mv2d_tls2_geo + 0.08*unet_gru_rc1
      (zero intensity drift, zero Stage-2 reranking, high-precision thr=0.40, dist=8).
      Strictly beats fi_v11 on ALL 4 Dual-CV metrics (d12 5f/LOPO & free 5f/LOPO).
- SE: Preserves exact verified pure-geometry se_v11 (+0.6360 5f / +0.6282 LOSO, unanimous dist=6, 0.581 live).
"""
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ST_WhorlDetection_StemEstimation"
sys.path.insert(0, str(ROOT / "src"))
import eval_v2 as V
import evalcv as E
import final_v2 as Fv2
import patch_refiner as PR
import score_v2 as S
import tls_v10 as T10
from ensemble import src_of

LABELS = str(DATA / "train" / "branch_references.csv")
SITES = T10.SITES
FI_PLOTS = T10.FI_PLOTS


def _final_fi_pick(hc, fi_ks, zb_tr, refs, top):
    res = {
        (t, d): float(np.mean([S.tree_prf(Fv2.predict(hc[k], zb_tr[k], top[k], t, d, 0), refs[k])[2] for k in fi_ks]))
        for t in V.THR
        for d in V.DIST
    }
    bg = max(res, key=res.get)
    return bg, res[bg]


def main():
    t0 = time.time()
    G = E.grids()
    g2, fold = G["g2"], G["fold"]
    refs, _, _, _, top = V.setup(LABELS, "v5")
    fi_ks = sorted(k for k in g2 if src_of(k) == "FI")
    se_ks = sorted(k for k in g2 if src_of(k) == "SE")
    tls_tr = fi_ks + se_ks

    fk_fi = np.array([fold[k] for k in fi_ks])
    pl_fi = np.array([FI_PLOTS.index(int(k) // 100) for k in fi_ks])
    fk_se = np.array([fold[k] for k in se_ks])
    si_se = np.array([SITES.index(k.split("_")[0]) for k in se_ks])

    _, ct_fi = V.comb_table(fi_ks, refs, top)
    cb_fi5 = float(PR.nested_pick_any(ct_fi, fk_fi)[0].mean())
    cb_fil = float(PR.nested_pick_any(ct_fi, pl_fi)[0].mean())
    _, ct_se = V.comb_table(se_ks, refs, top)
    cb_se5 = float(PR.nested_pick_any(ct_se, fk_se)[0].mean())
    cb_sel = float(PR.nested_pick_any(ct_se, si_se)[0].mean())

    tags = ["v5", "mv2d_tls1", "unet_gru_rc1", "mv2d_tls2_geo"]
    zb_tr = {k: g2[k]["zb"] for k in tls_tr}
    hs_tr = T10._load_aligned_heats(tags, "train", zb_tr)

    tls_te = sorted(p.stem for p in (ROOT / "cache2/test").glob("*.npz") if src_of(p.stem) in ("FI", "SE"))
    fi_te_ids = [k for k in tls_te if src_of(k) == "FI"]
    se_te_ids = [k for k in tls_te if src_of(k) == "SE"]
    zb_te = {k: np.load(ROOT / "cache2/test" / f"{k}.npz")["zb"] for k in tls_te}
    hs_te = T10._load_aligned_heats(tags, "test", zb_te)

    # 1. FI
    fi_v11_oof = dict(np.load(ROOT / "preds" / "oof_fi_v11.npz"))
    b_d12_5, _, _ = T10.eval_wpeaks(fi_v11_oof, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5, fixed_dist=12)
    b_d12_l, _, _ = T10.eval_wpeaks(fi_v11_oof, fi_ks, zb_tr, refs, top, pl_fi, cb_fil, fixed_dist=12)
    b_any_5, _, _ = T10.eval_wpeaks(fi_v11_oof, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5)
    b_any_l, _, _ = T10.eval_wpeaks(fi_v11_oof, fi_ks, zb_tr, refs, top, pl_fi, cb_fil)

    w5, wm1, wm2, wrc = 0.26, 0.18, 0.48, 0.08
    hc_fi = {
        k: (w5 * hs_tr["v5"][k] + wm1 * hs_tr["mv2d_tls1"][k] + wm2 * hs_tr["mv2d_tls2_geo"][k] + wrc * hs_tr["unet_gru_rc1"][k]).astype(np.float32)
        for k in fi_ks
    }
    ht_fi = {
        k: (w5 * hs_te["v5"][k] + wm1 * hs_te["mv2d_tls1"][k] + wm2 * hs_te["mv2d_tls2_geo"][k] + wrc * hs_te["unet_gru_rc1"][k]).astype(np.float32)
        for k in fi_te_ids
    }
    s5_12, _, _ = T10.eval_wpeaks(hc_fi, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5, fixed_dist=12)
    sl_12, _, _ = T10.eval_wpeaks(hc_fi, fi_ks, zb_tr, refs, top, pl_fi, cb_fil, fixed_dist=12)
    s5_any, _, _ = T10.eval_wpeaks(hc_fi, fi_ks, zb_tr, refs, top, fk_fi, cb_fi5)
    sl_any, _, _ = T10.eval_wpeaks(hc_fi, fi_ks, zb_tr, refs, top, pl_fi, cb_fil)
    bg, f1_full = _final_fi_pick(hc_fi, fi_ks, zb_tr, refs, top)

    print(f"FI v11 base : d12=({b_d12_5:+.4f}, {b_d12_l:+.4f}) | free=({b_any_5:+.4f}, {b_any_l:+.4f})", flush=True)
    print(f"FI v13 geo  : d12=({s5_12:+.4f}, {sl_12:+.4f}) | free=({s5_any:+.4f}, {sl_any:+.4f}) | final={bg} F1={f1_full:.5f}", flush=True)
    assert s5_12 > b_d12_5 and sl_12 > b_d12_l and s5_any > b_any_5 and sl_any > b_any_l, "FI v13 did not beat v11 on all 4 Dual-CV metrics"
    assert abs(float(bg[0]) - 0.40) < 1e-6 and int(bg[1]) == 8, f"Unexpected FI final pick: {bg}"

    np.savez_compressed(ROOT / "preds" / "oof_fi_v13.npz", **hc_fi)
    np.savez_compressed(ROOT / "preds" / "test_heat_fi_v13.npz", **ht_fi)

    # 2. SE (exact verified se_v11 preserved)
    se_v11_oof = dict(np.load(ROOT / "preds" / "oof_se_v11.npz"))
    se_v11_te = dict(np.load(ROOT / "preds" / "test_heat_se_v11.npz"))
    se_b5, _, _ = T10.eval_wpeaks(se_v11_oof, se_ks, zb_tr, refs, top, fk_se, cb_se5, fixed_dist=6)
    se_bl, _, _ = T10.eval_wpeaks(se_v11_oof, se_ks, zb_tr, refs, top, si_se, cb_sel, fixed_dist=6)
    print(f"SE v13 (=v11): 5f={se_b5:+.4f} LOSO={se_bl:+.4f}", flush=True)

    np.savez_compressed(ROOT / "preds" / "oof_se_v13.npz", **{k: np.asarray(se_v11_oof[k], np.float32) for k in se_ks})
    np.savez_compressed(ROOT / "preds" / "test_heat_se_v13.npz", **{k: np.asarray(se_v11_te[k], np.float32) for k in se_te_ids})
    print(f"Saved preds/{{oof,test_heat}}_{{fi,se}}_v13.npz in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
