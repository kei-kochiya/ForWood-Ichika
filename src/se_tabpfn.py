"""Bagged TabPFN-3.5 candidate-peak reranker for SE (pooled over 131 FI + 25 SE TLS trees).

Runs under Python 3.14 (where tabpfn 10.2.0 + CUDA torch 2.14 are installed):
  C:\\Users\\Admin\\AppData\\Local\\Programs\\Python\\Python314\\python.exe src/se_tabpfn.py
"""
import gc, time
from pathlib import Path

import numpy as np
import torch
from tabpfn import TabPFNClassifier

ROOT = Path(__file__).resolve().parents[1]
MODEL_P = next(Path(r"C:\Users\Admin\.cache\huggingface\hub\models--Prior-Labs--tabpfn_3_5").rglob("*.safetensors"))


def fit_bagged_tabpfn(X_tr, y_tr, is_se_tr, X_q, n_bags=3, n_fi=2000, n_est=4, seed0=0):
    se_idx = np.flatnonzero(is_se_tr == 1)
    fi_idx = np.flatnonzero(is_se_tr == 0)
    rng = np.random.default_rng(seed0)
    pred = np.zeros(len(X_q), np.float64)

    for b in range(n_bags):
        if len(fi_idx) > n_fi:
            fi_sub = rng.choice(fi_idx, size=n_fi, replace=False)
        else:
            fi_sub = fi_idx
        tr_idx = np.concatenate([se_idx, fi_sub])
        rng.shuffle(tr_idx)
        clf = TabPFNClassifier(
            model_path=MODEL_P,
            device="cuda",
            n_estimators=n_est,
            fit_mode="fit_with_cache",
            kv_cache_precision="fp8",
            memory_saving_mode=True,
            random_state=seed0 + b,
            ignore_pretraining_limits=True,
        )
        clf.fit(X_tr[tr_idx], y_tr[tr_idx])
        chunks = []
        for i in range(0, len(X_q), 512):
            chunks.append(clf.predict_proba(X_q[i:i + 512])[:, 1])
        pred += np.concatenate(chunks) / n_bags
        del clf
        gc.collect()
        torch.cuda.empty_cache()
    return pred.astype(np.float32)


def main():
    t0 = time.time()
    d = np.load(ROOT / "preds/se_cand_tables.npz", allow_pickle=False)
    X_tr, y_tr = d["X_tr"], d["y_tr"]
    is_se_tr = d["is_se_tr"]
    fold_tr, sid_tr = d["fold_tr"], d["sid_tr"]
    X_te, is_se_te = d["X_te"], d["is_se_te"]

    se_m_tr = (is_se_tr == 1)
    se_m_te = (is_se_te == 1)
    X_se_tr = X_tr[se_m_tr]
    se_fold = fold_tr[se_m_tr]
    se_sid = sid_tr[se_m_tr]
    X_se_te = X_te[se_m_te]

    oof_5f = np.zeros(se_m_tr.sum(), np.float32)
    for f in range(5):
        m_tr = (fold_tr != f)
        m_q = (se_fold == f)
        oof_5f[m_q] = fit_bagged_tabpfn(X_tr[m_tr], y_tr[m_tr], is_se_tr[m_tr], X_se_tr[m_q], n_bags=3, n_fi=2000, n_est=4, seed0=100 + f)
    print(f"5-fold TabPFN done in {time.time() - t0:.1f}s (max mem {torch.cuda.max_memory_allocated()/1e6:.0f} MB)", flush=True)

    t1 = time.time()
    oof_loso = np.zeros(se_m_tr.sum(), np.float32)
    for s in range(5):
        m_tr = (sid_tr != s)
        m_q = (se_sid == s)
        oof_loso[m_q] = fit_bagged_tabpfn(X_tr[m_tr], y_tr[m_tr], is_se_tr[m_tr], X_se_tr[m_q], n_bags=3, n_fi=2000, n_est=4, seed0=200 + s)
    print(f"LOSO TabPFN done in {time.time() - t1:.1f}s", flush=True)

    t2 = time.time()
    pred_test = fit_bagged_tabpfn(X_tr, y_tr, is_se_tr, X_se_te, n_bags=4, n_fi=2000, n_est=4, seed0=300)
    print(f"Test TabPFN done in {time.time() - t2:.1f}s (SE test candidates={len(pred_test)})", flush=True)

    np.savez_compressed(ROOT / "preds/se_tabpfn_preds.npz", oof_5f=oof_5f, oof_loso=oof_loso, pred_test=pred_test)
    print("Saved preds/se_tabpfn_preds.npz", flush=True)


if __name__ == "__main__":
    main()
