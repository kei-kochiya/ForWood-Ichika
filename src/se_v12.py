"""Lock the verified Dual-CV SE whorl upgrade (`80v5+12m1+8rc` + `wood_br`, C=0.08, sw=2.2) -> preds/{oof,test_heat}_se_v12.npz."""
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import eval_v2 as V
import evalcv as E
import patch_refiner as PR
import tls_v10 as T10
import tls_v12 as T12
from ensemble import src_of


def main():
    t0 = time.time()
    G = E.grids()
    g2, fold = G["g2"], G["fold"]
    refs, _, _, _, top = V.setup(T12.LABELS, "v5")
    fi_ks = sorted(k for k in g2 if src_of(k) == "FI")
    se_ks = sorted(k for k in g2 if src_of(k) == "SE")
    tls_tr = fi_ks + se_ks
    fk_se = np.array([fold[k] for k in se_ks])
    si_se = np.array([T12.SITES.index(k.split("_")[0]) for k in se_ks])
    _, ct_se = V.comb_table(se_ks, refs, top)
    cb_se5 = float(PR.nested_pick_any(ct_se, fk_se)[0].mean())
    cb_sel = float(PR.nested_pick_any(ct_se, si_se)[0].mean())

    tags = [
        "v5", "d2rm", "gru1", "n1", "nrm2", "unet2", "unet_attn1",
        "se_ug1", "tls_2cm_ug1", "cn_rm1", "unet_rm1", "unet_gru_rm1",
        "mv2d_tls1", "unet_gru_rc1", "mv2d_tls2", "mv2d_tls2_hit",
    ]
    zb_tr = {k: g2[k]["zb"] for k in tls_tr}
    hs_tr = T10._load_aligned_heats(tags, "train", zb_tr)

    tls_te = sorted(p.stem for p in (ROOT / "cache2/test").glob("*.npz") if src_of(p.stem) in ("FI", "SE"))
    se_te_ids = [k for k in tls_te if src_of(k) == "SE"]
    zb_te = {k: np.load(ROOT / "cache2/test" / f"{k}.npz")["zb"] for k in tls_te}
    hs_te = T10._load_aligned_heats(tags, "test", zb_te)

    wood_tr = {k: T12._mv2_wood_profile("train", k) for k in tls_tr}
    wood_te = {k: T12._mv2_wood_profile("test", k) for k in tls_te}

    se_v11_oof = dict(np.load(ROOT / "preds" / "oof_se_v11.npz"))
    b5, _, _ = T10.eval_wpeaks(se_v11_oof, se_ks, zb_tr, refs, top, fk_se, cb_se5, fixed_dist=6)
    bl, _, _ = T10.eval_wpeaks(se_v11_oof, se_ks, zb_tr, refs, top, si_se, cb_sel, fixed_dist=6)
    print(f"Baseline se_v11 (d=6): 5f={b5:+.4f} LOSO={bl:+.4f}", flush=True)

    ptr = {k: (0.80 * hs_tr["v5"][k] + 0.12 * hs_tr["mv2d_tls1"][k] + 0.08 * hs_tr["unet_gru_rc1"][k]).astype(np.float32) for k in tls_tr}
    pte = {k: (0.80 * hs_te["v5"][k] + 0.12 * hs_te["mv2d_tls1"][k] + 0.08 * hs_te["unet_gru_rc1"][k]).astype(np.float32) for k in tls_te}

    dtr = T12.build_df_v12("train", tls_tr, zb_tr, hs_tr, ptr, wood_tr, fold, refs)
    dte = T12.build_df_v12("test", tls_te, zb_te, hs_te, pte, wood_te)

    fcols = [
        "h_prop", "d2rm", "gru1", "n1", "nrm2", "unet2", "se_ug1", "tls_2cm_ug1",
        "sharp5", "d_min_nb", "h_rel_nb", "zr", "w3_1", "opp_1", "r31_1", "w3_0", "opp_0",
        "wood_br",
    ]
    C_val, sw_se = 0.08, 2.2
    m_se_tr = dtr["is_se"].values == 1
    m_se_te = dte["is_se"].values == 1
    sw = np.where(m_se_tr, sw_se, 1.0)

    s5, sl = np.zeros(len(dtr), np.float32), np.zeros(len(dtr), np.float32)
    for f in range(5):
        m = dtr["fold"].values == f
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
        clf.fit(dtr.loc[~m, fcols], dtr.loc[~m, "y"], logisticregression__sample_weight=sw[~m])
        s5[m] = clf.predict_proba(dtr.loc[m, fcols])[:, 1]
    for si in range(len(T12.SITES)):
        m = m_se_tr & (dtr["sid"].values == si)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
        clf.fit(dtr.loc[~m, fcols], dtr.loc[~m, "y"], logisticregression__sample_weight=sw[~m])
        sl[m] = clf.predict_proba(dtr.loc[m, fcols])[:, 1]

    h5 = T10.encode_df(dtr[m_se_tr], s5[m_se_tr], se_ks, zb_tr, 1.0)
    hl = T10.encode_df(dtr[m_se_tr], sl[m_se_tr], se_ks, zb_tr, 1.0)
    sk5, _, pk5 = T10.eval_wpeaks(h5, se_ks, zb_tr, refs, top, fk_se, cb_se5)
    skl, _, pkl = T10.eval_wpeaks(hl, se_ks, zb_tr, refs, top, si_se, cb_sel)
    print(f"SE v12 (80v5+12m1+8rc + wood_br, C=0.08, sw=2.2): 5f={sk5:+.4f} LOSO={skl:+.4f} pk5={pk5} pkl={pkl}", flush=True)

    assert all(p[1] == 6 for p in pk5), f"Non-unanimous dist=6 on 5f: {pk5}"
    assert sk5 > b5 + 1e-4 and skl > bl + 1e-4, f"SE v12 did not strictly beat v11_pure on both CV splits: {sk5} vs {b5}, {skl} vs {bl}"

    clf_f = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
    clf_f.fit(dtr[fcols], dtr["y"], logisticregression__sample_weight=sw)
    ste = clf_f.predict_proba(dte[fcols])[:, 1].astype(np.float32)
    ht = T10.encode_df(dte[m_se_te], ste[m_se_te], se_te_ids, zb_te, 1.0)

    np.savez_compressed(ROOT / "preds" / "oof_se_v12.npz", **{k: h5[k].astype(np.float32) for k in se_ks})
    np.savez_compressed(ROOT / "preds" / "test_heat_se_v12.npz", **{k: ht[k].astype(np.float32) for k in se_te_ids})
    print(f"Saved preds/{{oof,test_heat}}_se_v12.npz in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
