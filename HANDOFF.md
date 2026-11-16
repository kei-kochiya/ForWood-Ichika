# Agent Handoff — FOR-wood Whorl Detection & Stem Profile Estimation (`v5`)

**Date:** 2026-11-16  
**Workspace:** `e:\coda` (Windows, PowerShell)  
**Python env:** `e:\coda\.venv\Scripts\python.exe`  
**Private GitHub Repo:** `https://github.com/kei-kochiya/for-wood-v5` (branch `main`)

---

## 1. Current Competition Status

* **Competition:** Codabench FOR-wood Competition (2 pooled evaluation tasks: **Tree Whorl Detection** & **Stem Profile Estimation** across 3 LiDAR sources: `FI`, `SE`, `NO`).
* **Current live #1 submission on leaderboard:** `submissions/sub_v4_pipe.zip` (`ID 1051050`) — **`Skill 0.442`** (`Skill FI 0.717`, `Skill NO 0.046`, `Skill SE 0.562`, `Precision 0.754`, `Recall 0.812`, `MAE 0.016`, `RMSE (Stem) 0.014`).
* **Latest built & verified submission (ready to upload, not yet submitted):** `submissions/sub_v5.zip` (`91,033` bytes).
  * Passed `src/verify_sub.py`: `2982` whorls (`FI: 1456`, `SE: 658`, `NO: 868`) and `14468` stem rows across `64/64` test trees (`0` missing, `0` NaNs).
  * Strictly beats `v4` on **nested 5-fold whorl CV** (`board Skill +0.4708 -> +0.4719`) and **5-fold OOF stem RMSE** (`testmix 0.0112 -> 0.0104 m`; `FI 0.0106 -> 0.0095 m`).

### Dataset Breakdown (Verified on `e:\coda\data\ST_WhorlDetection_StemEstimation`)
* **Train (`189` trees):** `FI: 131`, `SE: 25`, `NO: 33`
* **Test (`64` trees):** `FI: 45` (`~75%` of stem eval rows), `SE: 12` (`~12%`), `NO: 7` (`~13%`)
* **Source identification (`src/ensemble.py`, `src/stem_diam.py`):**
  * Numeric `TreeID` (`^\d+$`) -> `FI`
  * `^plot\d+_tree\d+$` -> `NO`
  * All others (`center_*`, `edge_*`, `north_*`, `road_*`, `west_*`) -> `SE`
* **Note:** No external/pretrained datasets or backbones are currently used; all models are trained strictly on FOR-wood train data. (Competition rules do allow open pretrained backbones if declared in the Fact Sheet.)

---

## 2. Exact `v5` Architecture & Verified Metrics

### A. Whorl Detection (`v5`: `src/blend_search.py` -> `src/final_v2.py`)

* **Models currently saved on disk (both `preds/oof_<tag>.npz` and `preds/test_heat_<tag>.npz`):**
  * **`cache6` (`1 cm` grid + `36x3` circular azimuthal relief map `R`):** `n2`, `nrm2`, `d2rm`, `unet2`, `unet_attn1`
  * **`cache` (`2 cm` grid, interpolated to `1 cm` during blending):** `gru1` (plus `n1`, `nrm1` on disk)
  * Note on `unet_attn1` (`src/whorl_cnn.py --arch unet_attn`, `cv_unet_attn1.json`: `F1 0.6829`, `FI 0.8032`, `SE 0.7675`, `NO 0.2060`, `thr=0.6`): Its probabilities have higher shoulder calibration (`q90 = 0.4971` vs `0.3812` for `n2`, `0.3987` for `nrm2`), so raising it to **`^1.8`** sharpens peaks before linear blending.
* **Source-specific `v5` heatmap specs:**
  * **`FI` & `NO`:** `0.18*n2 + 0.18*nrm2 + 0.18*gru1 + 0.18*d2rm + 0.18*unet2 + 0.10*unet_attn1^1.8`
  * **`SE`:** `nrm2+gru1+d2rm+unet2` (equal average, `core4`)
* **Decoding (`preds/final_v5.json` -> `preds/whorls_v5.csv`):**
  * `FI`: `peaks(thr=0.3, dist=12, ext=0.0)` (`oof_tree_F1 = 0.8247`, `1456` test whorls)
  * `SE`: `peaks(thr=0.3, dist=6, ext=0.0)` (`oof_tree_F1 = 0.8176`, `658` test whorls)
  * `NO`: `fcomb(start=0.6, spacing=0.11, tau=0.2)` (`train_tree_F1 = 0.4045`, `868` test whorls)
* **Strict nested 5-fold CV (`src/compare_board.py`):**
  * `v4_clean`: `FI +0.7069 | SE +0.6121 | NO +0.0934 | board +0.4708 | NO picks ['fcomb']*5`
  * **`v5`**: **`FI +0.7091 | SE +0.6121 | NO +0.0944 | board +0.4719 | d +0.0011 [-0.0024, +0.0044] | NO picks ['fcomb']*5`**

### B. Stem Profile Estimation (`stem_v6`: `src/stem_v6.py`)

Builds on `stem_v3` (`c2` quantile profiles + `NO` Ridge features), `stem_v4` (`cache6` ring features + Pipe-Model whorl-aware crown features + multi-height `p8` anchors), and `stem_v5` (`16`-azimuth-sector bark radii `< 0.35 m`, clean-sector median `IQR < 0.05 m` from `src/extract_fise_sec.py`):

* **New in `stem_v6.py` (`FI` & `SE`):**
  1. **Anchored allometric taper priors** (`rem^0.60`, `rem^0.72`, `rem^0.90`) fitted by clean-sector-weighted least squares on `[0.12H, 0.52H]` per tree.
  2. **Monotone downward clean-sector envelope** (`np.minimum.accumulate` above `0.15H` after `[0.25, 0.5, 0.25]` smoothing) to cap upward branch-whorl spikes.
  3. **Symmetric clean-sector window minimums** over `[z ± 0.65 m]` and `[z ± 1.25 m]` plus local branch-bulge anomaly `cmed_cur - 0.5*(cmed_up + cmed_dn)`.
  4. **Regularized Ridge smoothing (`alpha=500` joint, `alpha=300` source-specific)** blended with isotonic-constrained GBDT/ET (`wf = 0.40` on `FI`, `ws = 0.25` on `SE`), applied per model via `S4.iso_blend_fise`.
* **`NO` (`33` train trees):** Keeps `StandardScaler + Ridge(alpha=2.0)` on `S3.no_feats` (`0.6*d8 + 0.4*dh` base) + `ES.iso_dec`.
* **5-Fold OOF Stem RMSE Progression:**

| Version | Overall RMSE | MAE | Bias | FI | SE | NO | Test-Weighted Mix |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `stem_v4` (`sub_v4_pipe.zip`) | `0.0118` | `0.0077` | `-0.0002` | `0.0106` | `0.0059` | `0.0161` | `0.0112` |
| `stem_v5` | `0.0118` | `0.0077` | `-0.0002` | `0.0105` | `0.0058` | `0.0161` | `0.0112` |
| **`stem_v6` (`sub_v5.zip`)** | **`0.0111`** | **`0.0074`** | **`-0.0003`** | **`0.0095`** | **`0.0056`** | **`0.0161`** | **`0.0104`** |

---

## 3. Repository Layout (`23` Active Modules in `src/`)

Temporary/unused caches (`cache7`, `cache8`), `10` dead scripts, per-seed `*_s{0,1,2}.npz`, and superseded zip files have already been removed. Notice `.gitignore` ignores `data/`, `cache/`, `cache2/`, `cache6/`, `preds/`, `.venv/`, and intermediate zips while keeping `submissions/sub_v5.zip` tracked (`submissions/sub_v4_pipe.zip` is kept locally only).

```text
e:\coda\
├── README.md
├── HANDOFF.md
├── requirements.txt
├── .gitignore
├── src\
│   ├── stem.py / prep.py / prep2.py / prep6.py      # Build cache (2cm), cache2 (1cm), cache6 (1cm + 36x3 R map)
│   ├── extract_fise_sec.py                          # Build preds/fise_sec_{train,test}.npz (16-sector bark radii)
│   ├── whorl_cnn.py                                 # Vectorized GPU 1D/2D CNN/GRU/UNet/Attn training & inference
│   ├── ensemble.py / evalcv.py / eval_v2.py         # Grid loading, source_of regex, nested F1 helpers
│   ├── eval_no.py / score_v2.py                     # Filtered comb (fcomb) & official Skill metric helpers
│   ├── blend_search.py                              # Supports weighted/powered specs -> oof_<tag>, test_heat_<tag>
│   ├── compare_board.py                             # Strict nested 5-fold CV + 2000-rep paired bootstrap CI
│   ├── final_v2.py                                  # Source-specific decoding -> preds/whorls_<tag>.csv
│   ├── stem_diam.py / eval_stem.py / eval_stem_var.py
│   ├── stem_v3.py / stem_v4.py / stem_v5.py / stem_v6.py
│   ├── package.py                                   # Zips branch_references.csv + stem_references.csv
│   └── verify_sub.py                                # Validates schema, counts, sort order, missing trees
└── submissions\
    ├── sub_v4_pipe.zip                              # Live #1 on Codabench (0.442), local only
    └── sub_v5.zip                                   # Verified v5 submission (tracked in git)
```

---

## 4. Exact Reproduction / Iteration Commands (PowerShell)

**Important Windows/PowerShell notes:** Use `;` instead of `&&` between chained commands. Avoid backslash-escaped inner quotes in `python -c "..."`.

```powershell
# Verify sub_v5.zip schema
e:\coda\.venv\Scripts\python.exe e:\coda\src\verify_sub.py e:\coda\submissions\sub_v5.zip

# Compare whorl ensembles via strict nested 5-fold CV + bootstrap CI
e:\coda\.venv\Scripts\python.exe e:\coda\src\compare_board.py e:\coda\data\ST_WhorlDetection_StemEstimation\train\branch_references.csv v4_clean v5

# Rebuild v5 whorl ensemble & test_heat from saved component heatmaps
e:\coda\.venv\Scripts\python.exe e:\coda\src\blend_search.py --fi "0.18*n2+0.18*nrm2+0.18*gru1+0.18*d2rm+0.18*unet2+0.10*unet_attn1^1.8" --se "nrm2+gru1+d2rm+unet2" --no "0.18*n2+0.18*nrm2+0.18*gru1+0.18*d2rm+0.18*unet2+0.10*unet_attn1^1.8" --out-tag v5 --fit-test
e:\coda\.venv\Scripts\python.exe e:\coda\src\final_v2.py v5 e:\coda\data\ST_WhorlDetection_StemEstimation\train\branch_references.csv v5 --no-rule auto

# Rebuild stem_v6 + package sub_v5.zip
e:\coda\.venv\Scripts\python.exe e:\coda\src\stem_v6.py v6 v5
e:\coda\.venv\Scripts\python.exe e:\coda\src\package.py v5 v6 sub_v5
```

---

## 5. Proven Dead Ends — Do NOT Repeat Blindly

1. **Raw LiDAR intensity / return-number / FFT features (`cache8`, `prep_rich`) and `2 cm` models in `FI`:** Hurt both `FI` (`0.715 -> 0.711`) and `NO` (`0.047 -> 0.020`) on live Codabench (`v3`). Keep clean geometric `cache` / `cache2` / `cache6` features.
2. **Stage-2 LightGBM smooth bump (`whorl_rerank`):** Attenuated `NO` background probabilities (`0.55x`), shrunk `NO` detections, shifted `fcomb` to `start=0.0 m` (while `NO` train GT has `Zmin >= 0.85 m`), and tanked live `Skill NO` to `0.020`.
3. **Unsharpened (`p <= 1.0`) or `logit` blending of `unet_attn1`:** Its higher shoulder probabilities diluted `v4_fi` and `core4`; only `p = 1.8` (`w = 0.10`) improved `FI` (`+0.7069 -> +0.7091`) and `NO` (`+0.0934 -> +0.0944`).
4. **Adding Pipe-Model features or `16`-azimuth-sector features to `NO` stem (`33` trees):** Pipe-Model Ridge increased `NO` RMSE `0.0161 -> 0.0203`; `16`-sector features increased `NO` RMSE `0.01608 -> 0.01614..0.01849`. Keep `NO` stem on simple `Ridge(alpha=2.0)` over `S3.no_feats`.
5. **Post-hoc Gaussian smoothing of `stem_v6` predicted curves:** Did not improve beyond `0.0114` FI+SE RMSE and adds unnecessary blurring before `iso_dec`.

---

## 6. High-Leverage Next Steps for Incoming Agent

1. **Upload `submissions/sub_v5.zip`** (or ask user to upload) to verify real Codabench test score vs `#1` `sub_v4_pipe.zip` (`0.442`).
2. **GPU Whorl Diversity (`whorl_cnn.py`):**
   * **`--balanced` 1D UNet on `cache6` (`1 cm`)**: We started `unet_bal1` (`--cache cache6 --rmap --az-rot --arch unet --balanced --stretch 0.08 --ema 0.995 --wd 5e-4 --dropout 0.1 --epochs 65 --steps 35 --bs 32 --seeds 3 --tta 0.96,1.0,1.04`) — folds 0–2 completed (`319s`, `643s`, `968s`) before cancellation to free GPU. `--balanced` equalizes sampling across `FI (131) / SE (25) / NO (33)` and has never been finished in CV! (Drop `--tta` during `cv` or reduce `--epochs`/`--steps` if faster turnaround is desired.)
   * **`--arch convnext_unet` on clean `1 cm` `cache6`**: Previously only run on `2 cm` `cache8`, never on clean `1 cm` `cache6`.
   * Remember: any new model (`unet_bal1`, `convnext_unet`, etc.) requires running **both** `whorl_cnn.py cv` **and** `whorl_cnn.py fit` to produce `oof_<tag>.npz` + `test_heat_<tag>.npz`.
3. **Stem Profile (`FI` Upper Crown `z/H >= 0.55`):**
   * Even in `stem_v6` (`FI 0.0095 m`), error concentrates above `0.55H` (`[0.55, 0.80)` was `0.0149 m`, `[0.80, 1.10)` was `0.0176 m` on earlier `v6` diagnostics vs `0.0056–0.0077 m` below `0.55H`).
   * Test joint parametric taper fitting (e.g., Kozak / exponential-parabolic exponent fitted per tree or PCHIP/smooth monotone curve instead of piecewise-flat `iso_dec` steps) and check optional gradient boosting libraries (`catboost` / `xgboost` are not currently in `.venv`, `scikit-learn` + `lightgbm` are).
4. **Pretrained 3D Point Cloud Backbones (Explicitly Permitted):**
   * User confirmed organizers allow open pretrained forest/point-cloud models (e.g., `PointTreeFormer`, `ForestFormer3D`) if cited/disclosed in the Method section. Evaluate strictly on nested 5-fold `compare_board.py` before mixing.
