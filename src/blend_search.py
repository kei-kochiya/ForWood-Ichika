"""Fast nested-CV per-source heatmap blend evaluator & composite exporter."""
import argparse
import itertools
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import eval_no as N
import eval_v2 as V
import evalcv as E
import final_v2 as F
import score_v2 as S

SRCS = ("FI", "SE", "NO")
src_of = V.src_of


def get_comb_cache(labels, ids):
    cache_p = ROOT / "preds" / "comb_cache_v2.pkl"
    if cache_p.exists():
        with open(cache_p, "rb") as f:
            return pickle.load(f)
    b = pd.read_csv(labels); b["TreeID"] = b.TreeID.astype(str)
    refs = {k: np.sort(g.Z.values) for k, g in b.groupby("TreeID")}
    G = E.grids(); g2 = G["g2"]; fold = G["fold"]
    top = {k: float(g2[k]["zb"][-1]) for k in ids}
    cache = {}
    for s in SRCS:
        ks = sorted(k for k in ids if src_of(k) == s and k in refs)
        fk = np.array([fold[k] for k in ks])
        f1 = lambda fn: np.array([S.tree_prf(fn(k), refs[k])[2] for k in ks])
        if s == "NO":
            cset = [c for c in itertools.product(N.Z0S, N.SS, (0.0,))]
            ctab = np.array([f1(lambda k, c=c: S.comb(c[0], c[1], top[k])) for c in cset])
            comb, _ = V.nested_pick(ctab, fk)
        else:
            _, ct = V.comb_table(ks, refs, top); comb, _ = V.nested_pick(ct, fk)
        cache[s] = (ks, fk, comb, refs, top, g2)
    cache_p.parent.mkdir(exist_ok=True)
    with open(cache_p, "wb") as f:
        pickle.dump(cache, f)
    return cache


def load_all_heats(tags, mode="train", g2=None, g1=None, test_grids=None):
    out = {}
    for t in tags:
        p = ROOT / "preds" / (f"oof_{t}.npz" if mode == "train" else f"test_heat_{t}.npz")
        if not p.exists():
            continue
        d = dict(np.load(p))
        aligned = {}
        if mode == "train":
            for k, v in d.items():
                zb2 = g2[k]["zb"]
                aligned[k] = np.asarray(v, np.float32) if len(v) == len(zb2) else np.interp(zb2, g1[k]["zb"], v).astype(np.float32)
        else:
            for k, v in d.items():
                zb2 = test_grids[k]["zb"]
                if len(v) == len(zb2):
                    aligned[k] = np.asarray(v, np.float32)
                else:
                    zb1 = np.load(ROOT / "cache" / "test" / f"{k}.npz")["zb"]
                    aligned[k] = np.interp(zb2, zb1, v).astype(np.float32)
        out[t] = aligned
    return out


def eval_per_source(comb_cache, heat_dict, name="", use_fcomb=True):
    skills = {}
    f1s = {}
    for s in SRCS:
        ks, fk, comb, refs, top, g2 = comb_cache[s]
        f1 = lambda fn: np.array([S.tree_prf(fn(k), refs[k])[2] for k in ks])
        psets = list(itertools.product(V.THR, V.DIST))
        ptab = np.array([f1(lambda k, g=g: F.predict(heat_dict[k], g2[k]["zb"], top[k], g[0], g[1], 0)) for g in psets])
        if s == "NO" and use_fcomb:
            hm = {k: maximum_filter1d(heat_dict[k], 11) for k in ks}
            cset = list(itertools.product(N.Z0S, N.SS, N.TAUS))
            ctab = np.array([f1(lambda k, c=c: N.fcomb(hm[k], g2[k]["zb"], c[0], c[1], top[k], c[2])) for c in cset])
            new, _ = V.nested_pick(np.vstack([ctab, ptab]), fk)
        else:
            new, _ = V.nested_pick(ptab, fk)
        skills[s] = S.skill(new.mean(), comb.mean())
        f1s[s] = float(new.mean())
    board = float(np.mean(list(skills.values())))
    print(f"{name:34s} | FI {skills['FI']:+.4f} ({f1s['FI']:.4f})  SE {skills['SE']:+.4f} ({f1s['SE']:.4f})  NO {skills['NO']:+.4f} ({f1s['NO']:.4f}) | board {board:+.4f}", flush=True)
    return skills, board


def smooth_rerank_blend(base_dict, rerank_dict, ids, alpha=0.35):
    kern = ((-2, 0.35), (-1, 0.70), (0, 1.0), (1, 0.70), (2, 0.35))
    out = {}
    for k in ids:
        base = base_dict[k]
        rr = rerank_dict[k]
        L = len(base)
        nz = np.flatnonzero(rr > 0)
        bump = np.zeros(L, dtype=np.float32)
        for c in nz:
            p = float(rr[c])
            for off, w_ in kern:
                j = int(c) + off
                if 0 <= j < L:
                    bump[j] = max(bump[j], p * w_)
        out[k] = (1.0 - alpha) * base + alpha * bump
    return out


def _parse_term(term):
    w = 1.0
    p = 1.0
    t = term.strip()
    if "*" in t:
        w_s, t = t.split("*", 1)
        w = float(w_s)
    if "^" in t:
        t, p_s = t.split("^", 1)
        p = float(p_s)
    return t.strip(), w, p


def eval_spec(comb_cache, heats, rr_dict, ids, spec):
    """Evaluate a spec like 'd2rm+unet2' or '0.18*n2+0.10*unet_attn1^1.8'."""
    alpha = 0.0
    if "@rr:" in spec:
        mstr, astr = spec.split("@rr:")
        alpha = float(astr)
    else:
        mstr = spec
    terms = [_parse_term(tok) for tok in mstr.split("+") if _parse_term(tok)[0] in heats]
    wsum = sum(w for _, w, _ in terms)
    hd = {k: sum(w * (heats[m][k] ** p if p != 1.0 else heats[m][k]) for m, w, p in terms) / wsum for k in ids}
    if alpha > 0 and rr_dict is not None:
        hd = smooth_rerank_blend(hd, rr_dict, ids, alpha=alpha)
    return hd


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="n1,n2,nrm1,nrm2,gru1,d2rm,unet2,unet_fast1,cn_v1,cn_bal,unet_attn1")
    ap.add_argument("--rerank", default="")
    ap.add_argument("--fi", default="")
    ap.add_argument("--se", default="")
    ap.add_argument("--no", default="")
    ap.add_argument("--out-tag", default="")
    ap.add_argument("--fit-test", action="store_true")
    ap.add_argument("--labels", default=str(ROOT / "data/ST_WhorlDetection_StemEstimation/train/branch_references.csv"))
    a = ap.parse_args()

    G = E.grids(); g1, g2 = G["g1"], G["g2"]
    b = pd.read_csv(a.labels); b["TreeID"] = b.TreeID.astype(str)
    refs = {k: np.sort(g.Z.values) for k, g in b.groupby("TreeID")}
    ids = sorted(k for k in g2 if k in refs)
    comb_cache = get_comb_cache(a.labels, ids)
    print(f"Loaded comb_cache in {time.time() - t0:.1f}s", flush=True)

    tags = [t.strip() for t in a.tags.split(",") if t.strip()]
    heats = load_all_heats(tags, "train", g2=g2, g1=g1)
    avail = list(heats.keys())
    print("Available OOFs:", avail, flush=True)

    rr_dict = None
    if a.rerank:
        p = ROOT / "preds" / f"{a.rerank}.npz"
        if p.exists():
            rr_dict = {k: np.asarray(v, np.float32) for k, v in dict(np.load(p)).items()}

    if a.fi and a.se and a.no:
        src_specs = {"FI": a.fi, "SE": a.se, "NO": a.no}
        hd_comp = {}
        for s, sp in src_specs.items():
            sub_ids = [k for k in ids if src_of(k) == s]
            hd_comp.update(eval_spec(comb_cache, heats, rr_dict, sub_ids, sp))
        eval_per_source(comb_cache, hd_comp, name=f"COMP({a.fi}|{a.se}|{a.no})", use_fcomb=True)
        if a.out_tag:
            np.savez_compressed(ROOT / "preds" / f"oof_{a.out_tag}.npz", **hd_comp)
            print("Saved", ROOT / "preds" / f"oof_{a.out_tag}.npz", flush=True)
            if a.fit_test:
                test_ids = sorted(p.stem for p in (ROOT / "cache2" / "test").glob("*.npz"))
                test_grids = {k: dict(np.load(ROOT / "cache2" / "test" / f"{k}.npz")) for k in test_ids}
                heats_te = load_all_heats(tags, "test", test_grids=test_grids)
                rr_te = None
                if a.rerank:
                    te_name = a.rerank.replace("oof_", "test_heat_")
                    tp = ROOT / "preds" / f"{te_name}.npz"
                    if tp.exists():
                        rr_te = {k: np.asarray(v, np.float32) for k, v in dict(np.load(tp)).items()}
                hd_te = {}
                for s, sp in src_specs.items():
                    sub_ids = [k for k in test_ids if src_of(k) == s]
                    hd_te.update(eval_spec(comb_cache, heats_te, rr_te, sub_ids, sp))
                np.savez_compressed(ROOT / "preds" / f"test_heat_{a.out_tag}.npz", **hd_te)
                print("Saved", ROOT / "preds" / f"test_heat_{a.out_tag}.npz", flush=True)
        return

    candidates = [
        ("base6", ["n1", "n2", "nrm2", "nrm1", "gru1", "d2rm"]),
        ("core4", ["nrm2", "gru1", "d2rm", "unet2"]),
        ("gru1+d2rm+unet2", ["gru1", "d2rm", "unet2"]),
        ("nrm2+d2rm+unet2", ["nrm2", "d2rm", "unet2"]),
        ("d2rm+unet2", ["d2rm", "unet2"]),
        ("n2+core4", ["n2", "nrm2", "gru1", "d2rm", "unet2"]),
        ("core4+uf1", ["nrm2", "gru1", "d2rm", "unet2", "unet_fast1"]),
        ("best_1cm", ["n2", "nrm2", "d2rm", "unet2"]),
    ]
    for extra in ("cn_v1", "cn_bal", "unet_c8b"):
        if extra in heats:
            candidates.append((f"core4+{extra}", ["nrm2", "gru1", "d2rm", "unet2", extra]))
            candidates.append((f"only_{extra}", [extra]))
            candidates.append((f"d2rm+unet2+{extra}", ["d2rm", "unet2", extra]))
    if "cn_v1" in heats and "unet_c8b" in heats:
        candidates.append(("core4+cn_v1+unet_c8b", ["nrm2", "gru1", "d2rm", "unet2", "cn_v1", "unet_c8b"]))
        candidates.append(("core3+cn_v1+unet_c8b", ["nrm2", "d2rm", "unet2", "cn_v1", "unet_c8b"]))
        candidates.append(("1cm_all+gru1", ["n2", "nrm2", "gru1", "d2rm", "unet2", "cn_v1", "unet_c8b"]))
    if "cn_v1" in heats and "cn_bal" in heats:
        candidates.append(("core4+cn_v1+cn_bal", ["nrm2", "gru1", "d2rm", "unet2", "cn_v1", "cn_bal"]))

    for cname, mlist in candidates:
        mlist = [m for m in mlist if m in heats]
        if not mlist:
            continue
        hd = {k: np.mean([heats[m][k] for m in mlist], axis=0) for k in ids}
        eval_per_source(comb_cache, hd, name=cname, use_fcomb=True)
        if rr_dict is not None and len(mlist) >= 3:
            for alpha in (0.30, 0.45):
                bhd = smooth_rerank_blend(hd, rr_dict, ids, alpha=alpha)
                eval_per_source(comb_cache, bhd, name=f"{cname}+rr_{alpha:.2f}", use_fcomb=True)


if __name__ == "__main__":
    main()
