# Agent Handoff — FOR-wood Whorl Detection & Stem Profile Estimation (`v10_pure`)

**Date:** 2026-11-22  
**Workspace:** `e:\coda` (Windows, PowerShell)  
**Python env:** `e:\coda\.venv\Scripts\python.exe`  
**Private GitHub Repo:** `https://github.com/kei-kochiya/for-wood-v5` (branch `main`)

---

## 1. Competition & Submission Status

* **Live `#1` Baseline on Codabench (`ID 1062991`, `NOMaximizer` = `submissions/sub_v9_pure.zip`, 100% pure FOR-wood weights):**
  * Board Skill `0.464` (`#1`), `FI 0.717` (`#1`), `NO 0.103` (`#1`), `SE 0.573` (`#1`), Precision `0.760` (`#1`), Recall `0.824` (`#1`), MAE `0.016` (tied `#1`), Stem RMSE `0.014` (`0.001` behind `#2`'s `0.013`).
* **New Verified Upgrade Ready to Submit (`submissions/sub_v10_pure.zip`, `90,743` bytes, 100% pure FOR-wood weights):**
  * **Passed `src/verify_sub.py` + integrity checks:** `2,816` whorls (`FI 1456 [minZ=0.3860], SE 659 [minZ=0.4141], NO 701 [minZ=1.4000]`) and `14,468` `stem_v7` rows (`64/64` trees, `0` NaNs, `max_stem_step_inc = 0.0`).
  * Strictly improves BOTH **Stem Profile (`stem_v7`)** across `FI` + `NO` + `rmse_testmix` on dual CV (`5-fold` AND `LOPO/LOSO`) AND **`NO` Whorl Detection (`v10_pure`)** on dual CV (`5-fold` AND `16-plot LOPO`).

---

## 2. Exact `v10_pure` Upgrades & Dual-CV Verification

### A. Stem Profile Estimation (`stem_v7`: `src/stem_v7.py`, `src/extract_fise_sec_v2.py`, `src/extract_no_stem.py`)
* **`FI` (`~75%` of test stem rows):** Added per-slice regularized Huber IRLS Kasa circle re-centering (`src/extract_fise_sec_v2.py`, `preds/fise_sec_v2_{train,test}.npz`), re-centered `16`-sector clean quantiles, monotone downward envelopes, and Bayesian-shrunk 2-parameter adaptive taper `d(z) = a * rem^b` (`b` shrunk toward `0.72`), predicted by a dual-target (`dr - d0` & `dr - tap_adapt`, blended `0.50/0.50`) multi-seed L2 `HistGBR + LGBM + ExtraTrees + Ridge` ensemble.
  * Upper-crown `FI` error (`[0.55, 0.80)`): `0.0142 -> 0.0132` (`5f`), `0.0149 -> 0.0139` (`6-plot LOPO`).
* **`SE` (`~12%` of test stem rows):** Cleanly preserves `92`-col `v6` pipeline (`5f 0.0056 | LOSO 0.0059`), verified strictly better than `tap_adapt` / `v7et`.
* **`NO` (`~13%` of test stem rows):** Combines low-shrinkage `S3.no_feats(45 cols) Ridge(alpha=0.5)` (`0.55` weight) with compact Shinozaki Pipe-Model `c17 Ridge(alpha=2.0)` (`0.45` weight, using `class 5` outer crown radii `cr75, cr90`, `c4_frac`, `sqrt(cum_vol_above_z)`, `sqrt(fol_above_frac_z)` from `src/extract_no_stem.py`), plus `ES.iso_dec`.

| Split | Version | Overall RMSE | MAE | FI | SE | NO | `rmse_testmix` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **5-fold Tree-CV** | `stem_v6` | `0.0111` | `0.0074` | `0.0095` | `0.0056` | `0.0161` | `0.0104` |
| **5-fold Tree-CV** | **`stem_v7`** | **`0.0102`** | **`0.0069`** | **`0.0091`** | `0.0056` | **`0.0141`** | **`0.0097`** |
| **Unseen-Group CV** | `stem_v6` | `0.0107` | `0.0072` | `0.0100` | `0.0059` | `0.0138` | `0.0103` |
| **Unseen-Group CV** | **`stem_v7`** | **`0.0102`** | **`0.0068`** | **`0.0094`** | `0.0059` | **`0.0131`** | **`0.0098`** |

* **Paired 2000-rep bootstrap deltas (`stem_v7 - stem_v6`):**
  * **5-fold:** `d_rmse = -0.00091 [-0.00139, -0.00043]`, `d_rmse_testmix = -0.00075 [-0.00115, -0.00033]`
  * **Group (`LOPO/LOSO`):** `d_rmse = -0.00055 [-0.00093, -0.00015]`, `d_rmse_testmix = -0.00053 [-0.00087, -0.00017]`

### B. Whorl Detection (`v10_pure`: `src/build_no_v10.py`, `src/tls_v10.py`, `src/build_v10.py`)
* Trained clean `1 cm` `cache6` diversity models `unet_rm1` (`cv_unet_rm1.json`: `F1 0.6840`, solo `FI 0.8101`, `SE 0.7562`, `NO 0.2630`) and `unet_gru_rm1` (`cv_unet_gru_rm1.json`: `F1 0.6822`, solo `FI 0.8048`, `SE 0.7808`, `NO 0.2483`).
* **`FI` & `SE` (`src/tls_v10.py`):** Strict dual-CV validation retained `FI = v5` (`+0.7091` 5f / `+0.7100` 6-plot LOPO, `thr=0.30, dist=12`, `oof_tree_F1 = 0.82470`) and `SE = se_v8` (`+0.6242` 5f / `+0.6181` 5-site LOSO, `thr=0.35, dist=6`, `oof_tree_F1 = 0.82116`).
* **`NO` (`src/build_no_v10.py`):** `0.80*v9_pure + 0.05*unet_rm1 + 0.15*meta_LGB` (`gauss4`, `fcomb(start=1.4, spacing=0.11, tau=0.20)`, `train_tree_F1 = 0.45792`) improved BOTH 5-fold (`+0.1475 -> +0.1502`), 16-plot LOPO (`+0.1482 -> +0.1484`), and ROC-AUC (`0.7105 -> 0.7113`), using 100% pure FOR-wood weights (adding `no_tabpfn_stack` hurt dual CV and was rejected).
* **Exact `src/compare_board.py` vs `v8b_pure` (inclusive `5 cm`, 2000-rep bootstrap CI):**
  * `v8b_pure`: `FI +0.7091 SE +0.6242 NO +0.1343 | board +0.4892`
  * `v9_pure:gauss4`: `FI +0.7091 SE +0.6242 NO +0.1475 | board +0.4936 | d +0.0044 [-0.0015, +0.0096]`
  * **`v10_pure:gauss4`**: **`FI +0.7091 SE +0.6242 NO +0.1502 | board +0.4945 | d +0.0053 [-0.0003, +0.0106]`**

---

## 3. Reproduction Commands (PowerShell)

```powershell
# 1. Extract stem v7 & NO caches (already saved in preds/)
e:\coda\.venv\Scripts\python.exe e:\coda\src\extract_no_stem.py all
e:\coda\.venv\Scripts\python.exe e:\coda\src\extract_fise_sec_v2.py all

# 2. Train new 1-cm cache6 UNet / UNet-GRU models
e:\coda\.venv\Scripts\python.exe e:\coda\src\whorl_cnn.py cv  --cache cache6 --rmap --az-rot --arch unet --stretch 0.08 --ema 0.995 --dropout 0.1 --wd 3e-4 --epochs 70 --steps 30 --bs 20 --seeds 3 --tta 0.96,1.0,1.04 --tag unet_rm1
e:\coda\.venv\Scripts\python.exe e:\coda\src\whorl_cnn.py fit --cache cache6 --rmap --az-rot --arch unet --stretch 0.08 --ema 0.995 --dropout 0.1 --wd 3e-4 --epochs 70 --steps 30 --bs 20 --seeds 3 --tta 0.96,1.0,1.04 --tag unet_rm1
e:\coda\.venv\Scripts\python.exe e:\coda\src\whorl_cnn.py cv  --cache cache6 --rmap --az-rot --arch unet_gru --stretch 0.08 --ema 0.995 --dropout 0.1 --wd 3e-4 --epochs 65 --steps 30 --bs 20 --seeds 3 --tta 0.96,1.0,1.04 --tag unet_gru_rm1
e:\coda\.venv\Scripts\python.exe e:\coda\src\whorl_cnn.py fit --cache cache6 --rmap --az-rot --arch unet_gru --stretch 0.08 --ema 0.995 --dropout 0.1 --wd 3e-4 --epochs 65 --steps 30 --bs 20 --seeds 3 --tta 0.96,1.0,1.04 --tag unet_gru_rm1

# 3. Select NO/FI/SE, build v10_pure whorls, build stem_v7, verify & package
e:\coda\.venv\Scripts\python.exe e:\coda\src\build_no_v10.py
e:\coda\.venv\Scripts\python.exe e:\coda\src\tls_v10.py
e:\coda\.venv\Scripts\python.exe e:\coda\src\build_v10.py
e:\coda\.venv\Scripts\python.exe e:\coda\src\compare_board.py e:\coda\data\ST_WhorlDetection_StemEstimation\train\branch_references.csv v8b_pure v9_pure:gauss4 v10_pure:gauss4
e:\coda\.venv\Scripts\python.exe e:\coda\src\final_v2.py v10_pure e:\coda\data\ST_WhorlDetection_StemEstimation\train\branch_references.csv v10_pure --no-rule auto --no-filt gauss4
e:\coda\.venv\Scripts\python.exe e:\coda\src\stem_v7.py v7 v9_pure
e:\coda\.venv\Scripts\python.exe e:\coda\src\package.py v10_pure v7 sub_v10_pure
e:\coda\.venv\Scripts\python.exe e:\coda\src\verify_sub.py e:\coda\submissions\sub_v10_pure.zip
```
