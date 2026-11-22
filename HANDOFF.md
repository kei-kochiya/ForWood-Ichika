# Agent Handoff — FOR-wood Whorl Detection & Stem Profile Estimation (`v11_pure`)

**Date:** 2026-11-22  
**Workspace:** `e:\coda` (Windows, PowerShell)  
**Python env:** `e:\coda\.venv\Scripts\python.exe`  
**Private GitHub Repo:** `https://github.com/kei-kochiya/for-wood-v5` (branch `main`)

---

## 1. Competition & Submission Status

* **Live `#1` Submission on Codabench (`ID 1064074`, `SEMaximizer` = `submissions/sub_v11_pure.zip`, `2026-11-22 17:57`, 100% pure FOR-wood weights):**
  * **#1 Board Skill:** **`0.469`** (`+0.004` over previous `#1` `v10_pure` `0.465`; **`+0.011`** ahead of `#2` competitor `0.458`)
  * **Skill FI:** **`0.720`** (`#1`, `+0.003` over `v10_pure` `0.717`) | **Skill NO:** **`0.106`** (held `#1`, `+0.010` over `#2` `0.096`) | **Skill SE:** **`0.581`** (`#1`, **`+0.008`** over `v10_pure` `0.573`)
  * **Precision / Recall:** `0.760` / **`0.826`** (`+0.004` recall over `0.822`) | **Whorl MAE:** `0.016` (tied `#1`) | **Stem RMSE:** **`0.014`** (unchanged live vs `v4`–`v7`; current board best Stem RMSE is `0.011`).
* **Previous `#1` (`ID 1063426`, `NOMaximizer` = `submissions/sub_v10_pure.zip`):** `0.465` (`FI 0.717 | NO 0.106 | SE 0.573 | P 0.761 | R 0.822 | MAE 0.016 | RMSE 0.014`).
* **`submissions/sub_v11_pure.zip` Verification Summary (`93,384` bytes):**
  * Passed `src/verify_sub.py` + full integrity checks: `2,828` whorls (`FI 1456 [minZ=1.4294], SE 671 [minZ=0.3505], NO 701 [minZ=1.4000]`) and `15,284` `stem_v8` rows (`64/64` trees, `0` NaNs, `max_stem_step_inc = 0.000000`, `0/64` test `.laz` points outside `[Z.min(), Z.max()]`).
  * Strictly improved `compare_board.py` board skill `+0.4945 -> +0.5046` (`d = +0.0100 [95% boot +0.0029, +0.0174]`) and dual-CV (`5-fold` + `LOPO/LOSO`) `FI`/`SE` whorls and `FI`/`SE`/`rmse_testmix` stem RMSE.

---

## 2. Exact `v11_pure` Upgrades & Dual-CV Verification

### A. Stem Profile Estimation (`stem_v8`: `src/stem_tracker_v2.py`, `src/stem_nn.py`, `src/stem_v8.py`)
* **Physics & 3D Centerline Fixes (`src/stem_tracker_v2.py` -> `preds/stem_cyl_v2_{train,test}.npz`):**
  * Fixed upper-crown centerline jumps (`26°–56.6°` max tilt -> `2.5°/9.2°` train, `1.9°/5.3°` test) via weighted `C^2` Huber cubic B-spline + tangent-guided tracking.
  * Added 3D surface-normal verticality & radial-alignment bark filtering (`|n_z| < 0.38`, `rad_align > 0.60`) on `1.5 cm` voxel centroids, perpendicular-plane unbiased `p50/p35` Huber-IRLS Gauss-Newton circle fits (`FI >= 0.55H` raw RMSE `0.0229 -> 0.0172`; `FI ALL` raw physical RMSE `0.0149 -> 0.0120`), Kozak taper basis, and **`FI` outer-crown Pipe-Model profiles (`rad < 3.5 m`)**.
* **Joint 1D Monotone Neural Taper Network (`src/stem_nn.py` -> `preds/stem_nn_fise.npz`):**
  * PyTorch 1D ResUNet + BiGRU trained directly on exact scorer evaluation-height MSE across `5f` and `Group` CV; strictly improves `SE` (`5f 0.0056 -> 0.0055`, `5-site LOSO 0.0059 -> 0.0058`) at `w_nn = 0.12`.
* **`NO` Outlier Protection & Full Test Z Coverage:**
  * Upper-bounded test `c4_frac` at `0.20` (train max `0.1960`, protecting sparse test tree `plot11_tree21` `c4_frac = 0.2791` with zero CV change).
  * Extended test output grid to `[min(0.0, floor(laz_zmin)), max(H + 1.0, ceil(laz_zmax) + 0.5)]` so `0/64` test `.laz` points fall outside submitted `Z` bounds.

| Split | Version | Overall RMSE | MAE | FI | SE | NO | `rmse_testmix` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **5-fold Tree-CV** | `stem_v7` | `0.0102` | `0.0069` | `0.0091` | `0.0056` | `0.0141` | `0.0097` |
| **5-fold Tree-CV** | **`stem_v8`** | **`0.0099`** | **`0.0068`** | **`0.0086`** | **`0.0055`** | `0.0141` | **`0.0094`** |
| **Unseen-Group CV** | `stem_v7` | `0.0102` | `0.0068` | `0.0094` | `0.0059` | `0.0131` | `0.0098` |
| **Unseen-Group CV** | **`stem_v8`** | **`0.0098`** | **`0.0067`** | **`0.0089`** | **`0.0058`** | `0.0131` | **`0.0094`** |

* **Paired 2000-rep bootstrap deltas (`stem_v8 - stem_v7`):**
  * **5-fold:** `d_rmse = -0.00029 [-0.00067, +0.00002]`, `d_rmse_testmix = -0.00033 [-0.00076, +0.00003]`
  * **Group (`LOPO/LOSO`):** `d_rmse = -0.00031 [-0.00074, +0.00002]`, `d_rmse_testmix = -0.00036 [-0.00083, +0.00002]`

### B. Whorl Detection (`v11_pure`: `src/prep_mv2d.py`, `src/whorl_mv2d.py`, `src/prep_rc6.py`, `src/tls_v11.py`, `src/build_no_v11.py`, `src/build_v11.py`)
* **Multi-View 2D Orthogonal Side-Projection Detector (`MV2DNet` in `src/whorl_mv2d.py`):**
  * Projects each tree onto `4` vertical planes (`0°, 45°, 90°, 135°`) on exact `1 cm` height × `48` symmetric horizontal bins (`cache_mv2d/`), encodes via shared `2D` multi-scale CNN + explicit left-right branch symmetry + view pooling + `1D` ResUNet-BiGRU.
  * **`mv2d_tls1` (`FI+SE`):** Solo `FI F1 = 0.8175`, `SE F1 = 0.7837` (strongest single model to date!).
  * **`mv2d_no1` (`NO`):** Solo `5f F1 = 0.3196` / `16-plot LOPO F1 = 0.3174` (`+0.057..+0.071` above `cache6` CNNs).
* **Re-Centered `1-cm` Branch Relief CNN (`unet_gru_rc1` on `cache6_rc/`):** OOF `F1@5cm = 0.7890` (`FI 0.7946`, `SE 0.7701`).
* **Per-Source Dual-CV Selection:**
  * **`FI` (`src/tls_v11.py`):** `0.38*v5 + 0.50*mv2d_tls1 + 0.12*unet_gru_rc1` (`oof_tree_F1 = 0.83683`, `thr=0.4, dist=10`). Locked `dist=12`: `5f +0.7093 -> +0.7287` (`+0.0194`), `6-plot LOPO +0.7103 -> +0.7295` (`+0.0192`); also `+0.7294` at `d=10` and `d=14`.
  * **`SE` (`src/tls_v11.py`):** Pure `1-cm` proposer `0.80*v5 + 0.12*mv2d_tls1 + 0.08*unet_gru_rc1` -> `cols17` TLS-LR (`C=0.10, sw=2.5`, `oof_tree_F1 = 0.82677`, `z >= 0.35`, `alpha=1.0`, unanimous `5/5` folds at `dist=6`). `5f +0.6242 -> +0.6360` (`+0.0118`), `5-site LOSO +0.6162 -> +0.6262` (`+0.0100`).
  * **`NO` (`src/build_no_v11.py`):** Retains verified `v10_pure:gauss4` (`5f +0.1502`, `16-plot LOPO +0.1484`, `train_tree_F1 = 0.45792`) after `mv2d_no1` + `meta_v11_LGB` (`AUC 0.7116`) and `decode_dp` (`+0.094..+0.106`) did not top `v10_pure`'s `fcomb` on both splits.
* **Exact `src/compare_board.py` vs `v10_pure:gauss4` (inclusive `5 cm`, 2000-rep bootstrap CI):**
  * `v10_pure:gauss4`: `FI +0.7091 SE +0.6242 NO +0.1502 | board +0.4945`
  * **`v11_pure:gauss4`**: **`FI +0.7275 SE +0.6360 NO +0.1502 | board +0.5046 | d +0.0100 [+0.0029, +0.0174]`**

---

## 3. Reproduction Commands (PowerShell)

```powershell
# 1. Extract stem_v8 physics caches + multi-view 2D + re-centered relief caches
e:\coda\.venv\Scripts\python.exe e:\coda\src\stem_tracker_v2.py all
e:\coda\.venv\Scripts\python.exe e:\coda\src\extract_no_stem_v2.py all
e:\coda\.venv\Scripts\python.exe e:\coda\src\prep_mv2d.py all
e:\coda\.venv\Scripts\python.exe e:\coda\src\prep_rc6.py all

# 2. GPU training: MV2DNet (FI+SE), UNet-GRU re-centered, and StemCurveNet
e:\coda\.venv\Scripts\python.exe e:\coda\src\whorl_mv2d.py cv  --sources tls --split 5f --epochs 55 --steps 22 --bs 8 --seeds 2 --tag mv2d_tls1
e:\coda\.venv\Scripts\python.exe e:\coda\src\whorl_mv2d.py fit --sources tls --epochs 55 --steps 22 --bs 8 --seeds 2 --tag mv2d_tls1
e:\coda\.venv\Scripts\python.exe e:\coda\src\whorl_cnn.py  cv  --cache cache6_rc --rmap --az-rot --arch unet_gru --stretch 0.08 --ema 0.995 --dropout 0.1 --wd 3e-4 --epochs 65 --steps 30 --bs 20 --seeds 3 --tta 0.96,1.0,1.04 --tag unet_gru_rc1
e:\coda\.venv\Scripts\python.exe e:\coda\src\whorl_cnn.py  fit --cache cache6_rc --rmap --az-rot --arch unet_gru --stretch 0.08 --ema 0.995 --dropout 0.1 --wd 3e-4 --epochs 65 --steps 30 --bs 20 --seeds 3 --tta 0.96,1.0,1.04 --tag unet_gru_rc1
e:\coda\.venv\Scripts\python.exe e:\coda\src\stem_nn.py --save

# 3. Select FI/SE/NO, build v11_pure whorls, build stem_v8, verify & package
e:\coda\.venv\Scripts\python.exe e:\coda\src\tls_v11.py
e:\coda\.venv\Scripts\python.exe e:\coda\src\build_v11.py
e:\coda\.venv\Scripts\python.exe e:\coda\src\compare_board.py e:\coda\data\ST_WhorlDetection_StemEstimation\train\branch_references.csv v10_pure:gauss4 v11_pure:gauss4
e:\coda\.venv\Scripts\python.exe e:\coda\src\final_v2.py v11_pure e:\coda\data\ST_WhorlDetection_StemEstimation\train\branch_references.csv v11_pure --no-rule auto --no-filt gauss4
e:\coda\.venv\Scripts\python.exe e:\coda\src\stem_v8.py v8 v10_pure
e:\coda\.venv\Scripts\python.exe e:\coda\src\package.py v11_pure v8 sub_v11_pure
e:\coda\.venv\Scripts\python.exe e:\coda\src\verify_sub.py e:\coda\submissions\sub_v11_pure.zip
```

---

## 4. Next Opportunities (`v12`)

* **Diagnose & Close `RMSE (Stem) = 0.014` -> `0.011`:** Live `RMSE (Stem)` remained `0.014` across `v4`–`v8` despite `FI`/`SE` dual-CV drops (`FI 0.0095 -> 0.0086`, `SE 0.0056 -> 0.0055`) and full `Z` coverage (`0/64` outside `.laz`). Prioritize diagnosing `NO` stem accuracy (unchanged in `v8`) and unseen-plot `FI` harvester/bark diameter offset on test plots.
* **Scale `MV2DNet` + Multi-View Geometry:** `mv2d_tls1` (`4` projection angles, `48` bins) drove live `SE` (`0.573 -> 0.581`) and `FI` (`0.717 -> 0.720`). Next candidates: finer `8`-angle projections / radial-azim slice representations, `NO`-specific Stage-2 candidate features from `mv2d_no1`, and multi-seed ensembling.
