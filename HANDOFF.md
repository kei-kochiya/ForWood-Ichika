# Agent Handoff — FOR-wood Whorl Detection & Stem Profile Estimation (`v12_pure`)

**Date:** 2026-11-24  
**Workspace:** `e:\coda` (Windows, PowerShell, `5.590 GB` on disk)  
**Python env:** `e:\coda\.venv\Scripts\python.exe`  
**Private GitHub Repo:** `https://github.com/kei-kochiya/for-wood-v5` (branch `main`)

---

## 1. Competition & Submission Status

* **New Candidate Submission Ready (`submissions/sub_v12_pure.zip`, `93,829` bytes, 100% pure FOR-wood weights):**
  * **Dual-CV Whorls (`src/compare_board.py`, inclusive `5 cm`):** **`FI +0.7385 | SE +0.6369 | NO +0.1502 | board +0.5085`** — paired 2000-rep bootstrap gain vs live `#1` `v11_pure:gauss4` (`+0.5046`): **`d = +0.0040 [+0.0013, +0.0068]`**.
  * **Dual-CV Stem (`src/stem_v9.py` vs `stem_v8`):**
    * **5-fold Tree-CV:** `rmse 0.0099 -> 0.0095` (`d = -0.00048 [-0.00102, +0.00002]`), `NO 0.0141 -> 0.0126`, `FI 0.0086`, `SE 0.0055`, **`rmse_testmix 0.0094 -> 0.0090` (`d = -0.00034 [-0.00072, +0.00000]`)**.
    * **Unseen-Group CV (`LOPO/LOSO`):** `rmse 0.0098 -> 0.0093` (`d = -0.00052 [-0.00089, -0.00019]`), `NO 0.0131 -> 0.0115`, `FI 0.0089`, `SE 0.0058 -> 0.0057`, **`rmse_testmix 0.0094 -> 0.0090` (`d = -0.00037 [-0.00063, -0.00014]`)**.
  * **`submissions/sub_v12_pure.zip` Integrity Verification:**
    * Passed `src/verify_sub.py`: `2,855` whorls (`FI 1477 [Z=1.431..24.239], SE 677 [Z=0.350..19.648], NO 701 [Z=1.400..32.090]`; deltas vs `v11_pure`: `FI +21, SE +6, NO +0`) and `15,284` `stem_v9` rows (`FI 11507 [D=0.0136..0.4694], SE 1873 [D=0.0091..0.3373], NO 1904 [D=0.0050..0.3675]`, `64/64` trees, `0` NaNs, `max_inc = 0.000000`, `0/64` test `.laz` points outside submitted `[Z.min(), Z.max()]`).
* **Current Live `#1` Submission on Codabench (`ID 1064074`, `SEMaximizer` = `submissions/sub_v11_pure.zip`, `2026-11-22 17:57`, 100% pure FOR-wood weights):**
  * **#1 Board Skill:** **`0.469`** (`+0.011` ahead of `#2` competitor `0.458`), `Skill FI 0.720`, `Skill NO 0.106`, `Skill SE 0.581`, `Precision 0.760`, `Recall 0.826`, `Whorl MAE 0.016`, `Stem RMSE 0.014`.

---

## 2. Exact `v12_pure` Upgrades & Dual-CV Verification

### A. Stem Profile Estimation (`stem_v9`: `src/extract_no_stem_v3.py`, `src/stem_tracker_v3.py`, `src/stem_nn_v2.py`, `src/stem_v9.py`)
* **Density-Invariant `0.25m`/`0.40m` 3D Occupied Voxel Pipe-Model & 2D Crown Projection Area for `NO` (`src/extract_no_stem_v3.py` -> `preds/no_stem_v3_{train,test}.npz`):**
  * Replaces raw return-density features (sensitive to plot-to-plot UAV scan density) with binary `0.25 m` / `0.40 m` occupied 2D CPA & 3D voxel Pipe-Model profiles plus multi-return / class-4 lower-stem and crown intensity geometry (`sqrt_cpa25` achieved `r = 0.9437` with `d13_ref`).
  * `0.55*stem_v7 + 0.45*(0.5*Ridge(alpha=3) + 0.5*Ridge(alpha=10))` slashes `NO` stem RMSE across both CV splits (`5f: 0.0141 -> 0.0126`, `16-plot LOPO: 0.0131 -> 0.0115`) while preserving the outlier-safe `c4_frac <= 0.20` cap protecting test tree `plot11_tree21`.
* **Intensity-Gated Bark & Relaxed Upper-Crown Fits + `StemCurveNet v2` for `FI` & `SE` (`src/stem_tracker_v3.py`, `src/stem_nn_v2.py`):**
  * `stem_tracker_v3.py` reuses `stem_cyl_v2` `C^2` smooth centerlines and adds intensity-gated `is_bark` fits, smooth-centerline 16-sector quantiles, relaxed upper-crown fits, and `0.25 m` 3D occupied voxel/CPA Pipe-Model features (`preds/stem_cyl_v3_{train,test}.npz`).
  * `stem_nn_v2.py` trains `StemCurveNet v2` (`5f`, `Group`, and `full` test in `preds/stem_nn_v2.npz`) using `stem_cyl_v3` features.
  * `stem_v9.py` adds L1 (`HistGradientBoostingRegressor(loss='absolute_error')`) + Huber (`LGBMRegressor(objective='huber', alpha=0.012)`) residuals on `FI` (`0.80*v8 + 0.10*hg_abs + 0.10*lg_hub`) + Dual-CV verified `w_nn=0.04` (`nn2`), and adds `Ridge(150)` / `Ridge(350)` on `stem_cyl_v3` wood-intensity & 3D CPA features on `SE` (`0.70*v8 + 0.15*r1 + 0.15*r2`) + Dual-CV verified `w_nn=0.12` (`nn1`).

| Split | Version | Overall RMSE | MAE | FI | SE | NO | `rmse_testmix` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **5-fold Tree-CV** | `stem_v8` | `0.0099` | `0.0068` | `0.0086` | `0.0055` | `0.0141` | `0.0094` |
| **5-fold Tree-CV** | **`stem_v9`** | **`0.0095`** | **`0.0065`** | **`0.0086`** (`0.00856`) | **`0.0055`** (`0.00554`) | **`0.0126`** | **`0.0090`** |
| **Unseen-Group CV** | `stem_v8` | `0.0098` | `0.0067` | `0.0089` | `0.0058` | `0.0131` | `0.0094` |
| **Unseen-Group CV** | **`stem_v9`** | **`0.0093`** | **`0.0064`** | **`0.0089`** (`0.00887`) | **`0.0057`** (`0.00574`) | **`0.0115`** | **`0.0090`** |

* **Paired 2000-rep bootstrap deltas (`stem_v9 - stem_v8`):**
  * **5-fold:** `d_rmse = -0.00048 [-0.00102, +0.00002]`, `d_rmse_testmix = -0.00034 [-0.00072, +0.00000]`
  * **Group (`LOPO/LOSO`):** `d_rmse = -0.00052 [-0.00089, -0.00019]`, `d_rmse_testmix = -0.00037 [-0.00063, -0.00014]`

### B. Whorl Detection (`v12_pure`: `src/prep_mv2d_v2.py`, `src/whorl_mv2d_v2.py`, `src/tls_v12.py`, `src/se_v12.py`, `src/build_v12.py`)
* **Multi-View 2D v2 (`MV2DNetV2` in `src/whorl_mv2d_v2.py` on `V=8` views + wood-intensity + dual Peak/`±5cm` Hit heads):**
  * Doubles view resolution to `8` vertical planes (`0°, 22.5°, ..., 157.5°`), adds normalized `.laz` `intensity` and intensity-weighted branch channels (`mean_I_norm`, `log1p(C_wood_br)`) on `FI/SE` and multi-return (`rn>=2`) penetration on `NO`, plus an auxiliary `±5 cm` hit probability head (`preds/{oof,test_heat}_mv2d_{tls2,no2}{,_hit}.npz`).
  * **`mv2d_tls2` (`FI+SE`):** Solo `FI OOF F1 = 0.8247` (`+0.0072` over `mv2d_tls1`'s `0.8175`), `SE OOF F1 = 0.7884` (`+0.0047` over `mv2d_tls1`'s `0.7837`).
  * **`mv2d_no2` (`NO`):** Solo `NO 5f F1 = 0.3275` (`+0.0079` over `mv2d_no1`'s `0.3196`).
* **Per-Source Dual-CV Selection:**
  * **`FI` (`src/tls_v12.py` -> `preds/{oof,test_heat}_fi_v12.npz`):** `0.34*v5 + 0.18*mv2d_tls1 + 0.36*mv2d_tls2 + 0.12*unet_gru_rc1` fused via height-aware Stage-2 candidate reranker (`fi_rerank_C0.05_a0.5` with `mv2d1, mv2d2, mv2d2_hit, rc1, wood_i, wood_br, H_n, zr`). Locked `dist=12`: `5f +0.7287 -> +0.7380` (`+0.0093`), `6-plot LOPO +0.7295 -> +0.7397` (`+0.0102`), `d10=+0.7385`, `d14=+0.7377`; `final_v2.py` `oof_tree_F1 = 0.8424` (`thr=0.35`, `dist=4` ties `dist=8` with `0` test pairs `< 8 cm`).
  * **`SE` (`src/se_v12.py` -> `preds/{oof,test_heat}_se_v12.npz`):** Pure `1-cm` proposer `0.80*v5 + 0.12*mv2d_tls1 + 0.08*unet_gru_rc1` -> Stage-2 `fcols17 + wood_br` TLS-LR (`C=0.08, sw=2.2`, unanimous `5/5` folds and `5/5` LOSO sites at `dist=6`, `z >= 0.35 m`, `alpha=1.0`): `5f +0.6360 -> +0.6369`, `5-site LOSO +0.6282 -> +0.6288`, `oof_tree_F1 = 0.8272`.
  * **`NO` (`preds/{oof,test_heat}_no_v11_pure.npz`):** Retains verified `v10_pure:gauss4` (`5f +0.1502`, `16-plot LOPO +0.1484`, `train_tree_F1 = 0.4579`) after `mv2d_no2` blends, `Expected-F1 DP` (`+0.0928`), `Adapt fcomb`, and `H-aware tau(H)` (`+0.1423`) did not beat `v10_pure:gauss4` on Dual-CV.
* **Exact `src/compare_board.py` vs `v11_pure:gauss4` (inclusive `5 cm`, 2000-rep bootstrap CI):**
  * `v11_pure:gauss4`: `FI +0.7275 SE +0.6360 NO +0.1502 | board +0.5046`
  * **`v12_pure:gauss4`**: **`FI +0.7385 SE +0.6369 NO +0.1502 | board +0.5085 | d +0.0040 [+0.0013, +0.0068]`**

---

## 3. Reproduction Commands (PowerShell)

```powershell
# 1. Extract stem_v9 physics caches + 8-view intensity multi-view 2D cache
e:\coda\.venv\Scripts\python.exe e:\coda\src\extract_no_stem_v3.py all
e:\coda\.venv\Scripts\python.exe e:\coda\src\stem_tracker_v3.py all
e:\coda\.venv\Scripts\python.exe e:\coda\src\prep_mv2d_v2.py all

# 2. GPU training: MV2DNetV2 (FI+SE & NO) and StemCurveNet v2
e:\coda\.venv\Scripts\python.exe e:\coda\src\whorl_mv2d_v2.py cv  --sources tls --split 5f --epochs 60 --steps 25 --bs 8 --seeds 3 --tag mv2d_tls2
e:\coda\.venv\Scripts\python.exe e:\coda\src\whorl_mv2d_v2.py fit --sources tls --epochs 60 --steps 25 --bs 8 --seeds 3 --tag mv2d_tls2
e:\coda\.venv\Scripts\python.exe e:\coda\src\whorl_mv2d_v2.py cv  --sources no  --split 5f --epochs 55 --steps 20 --bs 8 --seeds 3 --tag mv2d_no2
e:\coda\.venv\Scripts\python.exe e:\coda\src\whorl_mv2d_v2.py fit --sources no  --epochs 55 --steps 20 --bs 8 --seeds 3 --tag mv2d_no2
e:\coda\.venv\Scripts\python.exe e:\coda\src\stem_nn_v2.py --save

# 3. Select FI/SE, build v12_pure whorls, build stem_v9, verify & package
e:\coda\.venv\Scripts\python.exe -W ignore e:\coda\src\tls_v12.py
e:\coda\.venv\Scripts\python.exe -W ignore e:\coda\src\se_v12.py
e:\coda\.venv\Scripts\python.exe -W ignore e:\coda\src\build_v12.py
e:\coda\.venv\Scripts\python.exe -W ignore e:\coda\src\compare_board.py data\ST_WhorlDetection_StemEstimation\train\branch_references.csv v11_pure:gauss4 v12_pure:gauss4
e:\coda\.venv\Scripts\python.exe -W ignore e:\coda\src\final_v2.py v12_pure data\ST_WhorlDetection_StemEstimation\train\branch_references.csv v12_pure --no-rule auto --no-filt gauss4
e:\coda\.venv\Scripts\python.exe -W ignore e:\coda\src\stem_v9.py v9 v12_pure
e:\coda\.venv\Scripts\python.exe -W ignore e:\coda\src\package.py v12_pure v9 sub_v12_pure
e:\coda\.venv\Scripts\python.exe -W ignore e:\coda\src\verify_sub.py submissions\sub_v12_pure.zip
```
