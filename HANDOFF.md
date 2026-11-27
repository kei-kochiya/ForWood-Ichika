# Agent Handoff — FOR-wood Whorl Detection & Stem Profile Estimation (`v14_pure`)

**Date:** 2026-11-28  
**Workspace:** `e:\coda` (`5.627 GB` on disk; temp caches `cache_cyl3d/` & `cache_mv2d_v3/` deleted)  
**Python env:** `e:\coda\.venv\Scripts\python.exe` *(PyTorch 2.11.0+cu128 on RTX 5070)*  
**Private GitHub Repo:** `https://github.com/kei-kochiya/for-wood-v5` (branch `main`)

---

## 1. Competition & Submission Status

* **New Candidate Submission Ready ([submissions/sub_v14_pure.zip](submissions/sub_v14_pure.zip), `97,039` bytes, 100% pure FOR-wood weights & intensity-free):**
  * **Dual-CV Whorls (`src/compare_board.py`, inclusive `5 cm`):** **`FI +0.7465 | SE +0.6386 | NO +0.1502 | board +0.5118`** — paired 2000-rep bootstrap vs `v11_pure:gauss4` (`+0.5046`): **`d = +0.0072 [-0.0024, +0.0190]`** (`FI` CI **`[+0.0099, +0.0292]`**; true 5-site `SE` LOSO **`+0.6416` vs `+0.6262`**, `d = +0.0154`, winning `4/5` unseen SE sites).
  * **Dual-CV Stem (`src/stem_v11.py` vs `stem_v8` & `stem_v10`, evaluated on `v14_pure` whorls):**
    * **`mode='interp'` (5-fold Tree-CV):** `rmse 0.0094` (vs `v8 0.0099`, `v10 0.0095`), `mae 0.0064`, `FI 0.0085`, **`SE 0.0052`** (`v11-v10 d_SE = -0.00033 [-0.00055, -0.00013]`), `NO 0.0126`, **`rmse_testmix 0.0090`**.
    * **`mode='interp'` (Unseen-Group CV):** `rmse 0.0093` (vs `v8 0.0098`), `mae 0.0063`, `FI 0.0089`, **`SE 0.0055`** (`v11-v10 d_SE = -0.00026 [-0.00071, +0.00007]`), `NO 0.0115`, **`rmse_testmix 0.0090`**.
    * **`mode='rows'` (`Zmin = -2.0 m` on `v10`/`v11`):** `5f rmse 0.00950` (`FI 0.00907, SE 0.00561, NO 0.01299, mix 0.00947`), `Group rmse 0.00942` (`FI 0.00941, SE 0.00585, NO 0.01190, mix 0.00951`) — beats both `stem_v8` (`0.02027/0.02026`) and `stem_v10` (`0.00956/0.00948`).
  * **`submissions/sub_v14_pure.zip` Verification Summary (`97,039` bytes):**
    * Passed `src/verify_sub.py` + 64-tree `.laz` extent & monotonicity check: `2,861` whorls (`FI 1441, SE 719, NO 701`, zero NaNs) and `16,557` `stem_v11` rows (`FI 12407 [D=0.0184, med=0.2129, 0.4692]`, `SE 2106 [D=0.0095, med=0.1262, 0.3363]`, `NO 2044 [D=0.0050, med=0.1602, 0.3674]`, `Z=[-2.000, 33.000]`, `64/64` test `.laz` trees fully covered, strictly monotone non-increasing).
* **Live Leaderboard Snapshot (as of 2026-11-27):**
  * **#1 (`mjhossain`, `ID 1071258`, `ForestProfile`):** Skill **`0.473`** (`FI 0.715 | NO 0.088 | SE 0.616 | P 0.757 | R 0.829 | MAE 0.016 | Stem RMSE 0.012`).
  * **#2 (`ichika_hoshino`, `ID 1064074`, `SEMaximizer` = `submissions/sub_v11_pure.zip`):** Skill **`0.469`** (`FI 0.720 | NO 0.106 | SE 0.581 | P 0.760 | R 0.826 | MAE 0.016 | Stem RMSE 0.014`).
  * **#3 (`kazim_raza`, `ID 1071116`, `WoodSet3D`):** Skill **`0.463`** (`FI 0.754 | NO 0.084 | SE 0.552 | P 0.766 | R 0.858 | MAE 0.016 | Stem RMSE 0.012`).

---

## 2. Exact `v14_pure` Upgrades & Dual-CV Verification

### A. Upgraded Centerlines & Surface-Normal `cyl4` (`src/stem_tracker_v4.py`)
* Combines hybrid `cache2` centerline (`track_hybrid_centerline`, slope clamped `[-0.22, 0.22]`) with species-tailored 3D-normal bark filtering (`vox = 0.0085 / 0.012`), `SE` monotonic cap/spike guard, and `17`-col `f3` + `4`-col `g3` into `preds/stem_cyl_v4_{train,test}.npz`:
  * `FI` XY err: `med=0.0045m, p90=0.0239m, max=0.3275m, >0.1m=1.27%`; `c50=0.0121 (+0.0002)`, `env=0.0115` (`0.01158`), `wood=0.0167`, `sc=0.0236`.
  * `SE` XY err: `med=0.0017m, p90=0.0067m, max=0.1666m, >0.1m=0.96%`; `c50=0.0069 (-0.0004)`, `env=0.0067` (`0.00671`), `wood=0.0084`, `sc=0.0238`.
  * `FI` `cyl2` + `cyl4` complementarity: raw `FI` `env_c` RMSE drops from `0.01206` (`cyl2`) / `0.01158` (`cyl4`) to `0.01125` (`40/60`).

### B. Intensity-Free 3D & 2D Whorl Ensemble (`v14_pure`)
* **`Cyl3DNet` (`src/prep_cyl3d.py`, `src/whorl_cyl3d.py`):** True 3D `(7, L, R=8, Theta=24)` cylindrical structure-tensor CNN (`2.5 cm` voxel `k=16`, centered `1 cm` binning, ZERO intensity, `6`-pass TTA, 3 seeds):
  * `cyl3d_tls1` (`se-weight=0.35`): Solo `5f FI=0.8231, SE=0.7884`; `grp FI=0.8211, SE=0.7823`.
  * `cyl3d_se1` (`se-weight=0.70`): Solo `5f FI=0.8160, SE=0.7838`; `grp FI=0.8141, SE=0.7915`.
* **`MV2DNetV3` (`src/prep_mv2d_v3.py`, `src/whorl_mv2d_v3.py`):** `V=6` views `(0,30,60,90,120,150 deg)` × `48` `U_EDGES` bins, `5` pure-geometry+3D channels, ZERO intensity:
  * `mv2d_tls3`: Solo `5f FI=0.8326 (P=0.835 R=0.835), SE=0.7854`; `grp FI=0.8308, SE=0.7858`.
* **`tls_v14.py` + `build_v14.py` (`preds/whorls_v14_pure.csv`):**
  * **`FI` (`fi_v14`):** `fi14_b0.35_g20.14_c30.10_cs0.08_m30.33` (`Z < 0.50 m` masked): `d12 = (5f +0.7471, LOPO +0.7473)`, `free = (5f +0.7465, LOPO +0.7468)` vs `fi_v11 (d12 +0.7287/+0.7295, free +0.7275/+0.7301)`, `g=(0.35, 8)`, `Pu=0.8461` (`FPu=677` vs `722`), `oof_tree_F1=0.84752`, `1,441` test whorls.
  * **`SE` (`se_v14`):** `0.65v5+0.25g2+0.10c3s` proposer + `LR(C=0.04, sw=3.0)` on `cols17 + [w_in_wood, w_az_cov]`: `5f +0.6386` (vs `se_v11 +0.6360`), true 5-site LOSO **`+0.6416`** (`+0.0154` vs `+0.6262`, wins `4/5` sites: `center 0.8791 vs 0.8677`, `edge 0.7469 vs 0.7400`, `north 0.9072 vs 0.8958`, `road 0.7814 vs 0.7806`), `g=(0.25, 8)`, `oof_tree_F1=0.82960`, `719` test whorls.
  * **`NO`:** Preserves `v10_pure:gauss4` (`5f +0.1502`, `16-plot LOPO +0.1484`, `train_tree_F1=0.45792`, `701` test whorls).

### C. 5-Fold Bagged & Shift-Hardened Stem Pipeline (`stem_nn_v3.py`, `stem_v11.py`)
* **Stage-1 & Stage-2 5-fold bagging on test:** Eliminates `m8_f`/`mh_f`/full-train overfit by averaging the exact `5f` fold models (`m8_folds[0..4]`, `mh_folds[0..4]`, `mods11_folds[0..4]`, `mods10_c2_folds[0..4]`, `mods_no9_folds[0..4]`; exact Stage-1 `EV7` reproduction max diff `0.00e+00`).
* **Dual-CV selections:** `w_c4_fi=0.25` (`cyl2 + cyl4` FI ensemble), `w_c4_se=0.25` (drops `col 60/61`, dedicated low-shift `cyl4` `env_c` branch), `w_sway={'FI': 0.0, 'SE': 0.0}`, `nn_picks={'FI': ('avg23', 0.04), 'SE': ('avg13', 0.08)}`, `w_dir=0.0`.
* **Safe tip & stump bounds (`full_test_grid_and_extend_v11`):** Fits `[0.3 .. H+0.5]` matching CV support, flat-extends stump to `Zmin <= -2.0 m` and tip `> H+0.5` so tip extrapolation never pulls `z <= H` downward through `iso_dec`. Train-vs-test drift vs `cyl4 env_c` (`z <= H`): `FI +0.00009 m` (`+0.09 mm`), `SE -0.00177 m` (`-1.77 mm`).

| Evaluation Mode | Split | Version | Overall RMSE | MAE | FI | SE | NO | `rmse_testmix` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`interp`** | **5-fold Tree-CV** | `stem_v8` | `0.0099` | `0.0068` | `0.0086` | `0.0055` | `0.0141` | `0.0094` |
| **`interp`** | **5-fold Tree-CV** | `stem_v10` | `0.0095` | `0.0065` | `0.0086` | `0.0055` | `0.0126` | `0.0090` |
| **`interp`** | **5-fold Tree-CV** | **`stem_v11`** | **`0.0094`** | **`0.0064`** | **`0.0085`** | **`0.0052`** | `0.0126` | **`0.0090`** |
| **`interp`** | **Unseen-Group CV** | `stem_v8` | `0.0098` | `0.0067` | `0.0089` | `0.0058` | `0.0131` | `0.0094` |
| **`interp`** | **Unseen-Group CV** | `stem_v10` | `0.0093` | `0.0064` | `0.0089` | `0.0057` | `0.0115` | `0.0090` |
| **`interp`** | **Unseen-Group CV** | **`stem_v11`** | **`0.0093`** | **`0.0063`** | **`0.0089`** | **`0.0055`** | `0.0115` | **`0.0090`** |
| **`rows`** | **5-fold (`Z>=-2`)** | **`stem_v11`** (`vs v10`) | **`0.00950`** (`0.00956`) | — | **`0.00907`** (`0.00914`) | **`0.00561`** (`0.00579`) | `0.01299` | **`0.00947`** (`0.00953`) |
| **`rows`** | **Group (`Z>=-2`)** | **`stem_v11`** (`vs v10`) | **`0.00942`** (`0.00948`) | — | **`0.00941`** (`0.00949`) | **`0.00585`** (`0.00598`) | `0.01190` | **`0.00951`** (`0.00958`) |

---

## 3. Reproduction Commands (PowerShell)

```powershell
# 1. Extract stem_cyl_v4 + wood3d_prof, 3D Cyl3DNet cache, and 6-view MV2DNetV3 cache
.\.venv\Scripts\python.exe src\stem_tracker_v4.py all
.\.venv\Scripts\python.exe src\prep_cyl3d.py all
.\.venv\Scripts\python.exe src\prep_mv2d_v3.py all

# 2. GPU training: Cyl3DNet (tls1 & se1), MV2DNetV3 (tls3), and StemCurveNet v3
.\.venv\Scripts\python.exe src\whorl_cyl3d.py cv  --split 5f  --epochs 55 --steps 25 --bs 8 --seeds 3 --se-weight 0.35 --sigma-fi 0.030 --sigma-se 0.025 --tag cyl3d_tls1
.\.venv\Scripts\python.exe src\whorl_cyl3d.py cv  --split grp --epochs 55 --steps 25 --bs 8 --seeds 3 --se-weight 0.35 --sigma-fi 0.030 --sigma-se 0.025 --tag cyl3d_tls1
.\.venv\Scripts\python.exe src\whorl_cyl3d.py fit --epochs 55 --steps 25 --bs 8 --seeds 3 --se-weight 0.35 --sigma-fi 0.030 --sigma-se 0.025 --tag cyl3d_tls1
.\.venv\Scripts\python.exe src\whorl_cyl3d.py cv  --split 5f  --epochs 55 --steps 25 --bs 8 --seeds 3 --se-weight 0.70 --sigma-fi 0.030 --sigma-se 0.022 --tag cyl3d_se1
.\.venv\Scripts\python.exe src\whorl_cyl3d.py cv  --split grp --epochs 55 --steps 25 --bs 8 --seeds 3 --se-weight 0.70 --sigma-fi 0.030 --sigma-se 0.022 --tag cyl3d_se1
.\.venv\Scripts\python.exe src\whorl_cyl3d.py fit --epochs 55 --steps 25 --bs 8 --seeds 3 --se-weight 0.70 --sigma-fi 0.030 --sigma-se 0.022 --tag cyl3d_se1
.\.venv\Scripts\python.exe src\whorl_mv2d_v3.py cv  --split 5f  --tag mv2d_tls3
.\.venv\Scripts\python.exe src\whorl_mv2d_v3.py fit --tag mv2d_tls3
.\.venv\Scripts\python.exe src\whorl_mv2d_v3.py cv  --split grp --tag mv2d_tls3

# 3. Lock v14_pure whorls, train StemCurveNet v3 & stem_v11, verify & package
.\.venv\Scripts\python.exe -W ignore src\tls_v14.py
.\.venv\Scripts\python.exe -W ignore src\build_v14.py
.\.venv\Scripts\python.exe -W ignore src\compare_board.py data\ST_WhorlDetection_StemEstimation\train\branch_references.csv v11_pure:gauss4 v14_pure:gauss4
.\.venv\Scripts\python.exe -W ignore src\final_v2.py v14_pure data\ST_WhorlDetection_StemEstimation\train\branch_references.csv v14_pure --no-rule auto --no-filt gauss4
.\.venv\Scripts\python.exe src\stem_nn_v3.py
.\.venv\Scripts\python.exe src\stem_v11.py v11 v14_pure
.\.venv\Scripts\python.exe -W ignore src\package.py v14_pure v11 sub_v14_pure
.\.venv\Scripts\python.exe src\verify_sub.py submissions\sub_v14_pure.zip
```
