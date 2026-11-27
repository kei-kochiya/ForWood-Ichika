# FOR-wood Whorl Detection & Stem Profile Estimation (`v14_pure`)

End-to-end 1D/2D/3D cylindrical & multi-view neural ensemble for whorl detection and physics-guided multi-model stem taper estimation from terrestrial/UAV tree point clouds (`.laz`), 100% pure FOR-wood weights and intensity-free.

## Live Codabench Leaderboard & Candidate `v14_pure`

| Version | Submission | Board Skill | Skill FI | Skill NO | Skill SE | Precision | Recall | MAE | Stem RMSE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v4_clean` | `sub_v4_pipe.zip` | `0.442` | — | — | — | — | — | — | `0.014` |
| `v9_pure` | `ID 1062991` (`NOMaximizer`) | `0.464` | `0.717` | `0.103` | `0.573` | `0.760` | `0.824` | `0.016` | `0.014` |
| `v10_pure` | `ID 1063426` ([sub_v10_pure.zip](submissions/sub_v10_pure.zip)) | `0.465` | `0.717` | **`0.106`** | `0.573` | **`0.761`** | `0.822` | `0.016` | `0.014` |
| **`v11_pure`** | **`ID 1064074` ([sub_v11_pure.zip](submissions/sub_v11_pure.zip))** | **`0.469`** (`#2`) | **`0.720`** | **`0.106`** | **`0.581`** | `0.760` | **`0.826`** | **`0.016`** | `0.014` |
| `v12_pure` | `ID 1066069` ([sub_v12_pure.zip](submissions/sub_v12_pure.zip)) | `0.467` | `0.719` | **`0.106`** | `0.576` | `0.757` | **`0.828`** | **`0.016`** | `0.014` |
| **`v14_pure`** *(ready)* | [sub_v14_pure.zip](submissions/sub_v14_pure.zip) | *pending upload* | *FI +0.0190* | *held `0.106`* | *LOSO +0.0154* | *Pu 0.8461* | — | — | *`stem_v11` bagged + `cyl4`* |

## Verified Dual-CV Performance (`5-Fold Tree-CV` & `Unseen-Group LOPO/LOSO`)

### Whorl Detection (`src/compare_board.py`, inclusive `5 cm`, paired vs plain comb)
| Version | Skill FI | Skill NO | Skill SE | Mean Board Skill | Key Components |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `v10_pure:gauss4` | `+0.7091` | **`+0.1502`** | `+0.6242` | `+0.4945` | `FI/SE`: `v5` + TLS Stage-2 LR; `NO`: `v9_pure` + `meta_LGB` + `fcomb(gauss4)` |
| `v11_pure:gauss4` | `+0.7275` | **`+0.1502`** | `+0.6360` | `+0.5046` | Adds `MV2DNet` (`mv2d_tls1`) + re-centered relief (`unet_gru_rc1`) on `FI`/`SE` |
| `v13_pure:gauss4` | `+0.7339` | **`+0.1502`** | `+0.6360` | `+0.5067` | Intensity-free `8`-view `MV2DNetV2` on `FI` (`thr=0.40, d=8`) + `v11_pure` `SE` |
| **`v14_pure:gauss4`** | **`+0.7465`** | **`+0.1502`** | **`+0.6386`** | **`+0.5118`** (`+0.0072` vs `v11`) | **Intensity-free** `Cyl3DNet` (`cyl3d_tls1`/`se1`) + `MV2DNetV3` (`mv2d_tls3`) + `SE` `wood3d` Stage-2 LR (`+0.6416` true LOSO) |

* **Per-source Dual-CV highlights (`v14_pure`):**
  * **FI (`fi_v14`, `Z < 0.50 m` masked):** `d12: 5f +0.7471, LOPO +0.7473`; `free: 5f +0.7465, LOPO +0.7468` (vs `fi_v11 +0.7275 / +0.7301`; `95%` CI `[+0.0099, +0.0292]`), `Pu=0.8461` (`FPu=677` vs `722`), `oof_tree_F1 = 0.84752`, `1,441` test whorls.
  * **SE (`se_v14`):** `0.65v5+0.25g2+0.10c3s` proposer + `LR(C=0.04, sw=3.0)` on `cols17 + [w_in_wood, w_az_cov]`: `5f +0.6386`, **true 5-site LOSO `+0.6416`** (`+0.0154` over `v11_pure +0.6262`, winning `4/5` sites), `oof_tree_F1 = 0.82960`, `719` test whorls.
  * **NO:** Verified `v10_pure:gauss4` (`5f +0.1502`, `16-plot LOPO +0.1484`, `train_tree_F1 = 0.45792`, `701` test whorls).

### Stem Diameter Profile (`stem_v11`, Dual-CV RMSE in meters)
| Mode | Split | Version | Overall RMSE | MAE | FI (`~75%` test) | SE (`~12%` test) | NO (`~13%` test) | `rmse_testmix` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `interp` | **5-Fold Tree-CV** | `stem_v8` | `0.0099` | `0.0068` | `0.0086` | `0.0055` | `0.0141` | `0.0094` |
| `interp` | **5-Fold Tree-CV** | `stem_v10` | `0.0095` | `0.0065` | `0.0086` | `0.0055` | `0.0126` | `0.0090` |
| `interp` | **5-Fold Tree-CV** | **`stem_v11`** | **`0.0094`** | **`0.0064`** | **`0.0085`** | **`0.0052`** | `0.0126` | **`0.0090`** |
| `interp` | **Unseen-Group CV** | `stem_v8` | `0.0098` | `0.0067` | `0.0089` | `0.0058` | `0.0131` | `0.0094` |
| `interp` | **Unseen-Group CV** | `stem_v10` | `0.0093` | `0.0064` | `0.0089` | `0.0057` | `0.0115` | `0.0090` |
| `interp` | **Unseen-Group CV** | **`stem_v11`** | **`0.0093`** | **`0.0063`** | **`0.0089`** | **`0.0055`** | `0.0115` | **`0.0090`** |
| `rows` | **5f / Group** | `stem_v10` (`Z>=-2`) | `0.00956 / 0.00948` | — | `0.00914 / 0.00949` | `0.00579 / 0.00598` | `0.01299 / 0.01190` | `0.00953 / 0.00958` |
| **`rows`** | **5f / Group** | **`stem_v11` (`Z>=-2`)** | **`0.00950 / 0.00942`** | — | **`0.00907 / 0.00941`** | **`0.00561 / 0.00585`** | `0.01299 / 0.01190` | **`0.00947 / 0.00951`** |

* **`stem_v11` highlights:** Upgrades TLS centerline/bark filter to [stem_tracker_v4.py](src/stem_tracker_v4.py) (`SE` raw `c50` `0.0069m`, `FI` `env` `0.0115m`), eliminates Stage-1/Stage-2 train-vs-test overfit via exact **5-fold model bagging** across all trees (`0.00e+00` Stage-1 mismatch), blends complementary `cyl2 + cyl4` on `FI` (`w_c4_fi=0.25`) + `avg23` `StemCurveNet` (`0.04`), hardens `SE` by dropping shifted `col 60/61` and blending a low-shift `cyl4` `env_c` branch (`w_c4_se=0.25`, `v11-v10 d_SE = -0.00033 [-0.00055, -0.00013]`) + `avg13` `StemCurveNet` (`0.08`), and flat-extends above `H + 0.5 m` with `Zmin <= -2.0 m` coverage (`drift = +0.09 mm FI, -1.77 mm SE`).

## Repository Structure

* **Preprocessing (`src/`):**
  * [stem.py](src/stem.py), [prep.py](src/prep.py), [prep2.py](src/prep2.py), [prep6.py](src/prep6.py), [prep_no.py](src/prep_no.py): Ground-aligned `2 cm` (`cache/`), `1 cm` (`cache2/`), `36`-sector azimuthal relief (`cache6/`), and UAV classification/return (`cache_no/`) caches.
  * [stem_tracker_v2.py](src/stem_tracker_v2.py), [stem_tracker_v3.py](src/stem_tracker_v3.py), [stem_tracker_v4.py](src/stem_tracker_v4.py), [extract_sway_v1.py](src/extract_sway_v1.py), [extract_fise_sec.py](src/extract_fise_sec.py), [extract_fise_sec_v2.py](src/extract_fise_sec_v2.py), [extract_no_stem_v2.py](src/extract_no_stem_v2.py), [extract_no_stem_v3.py](src/extract_no_stem_v3.py): Hybrid `C^2` Huber cubic B-spline 3D centerlines, species-tailored 3D-normal bark filters, PCA sway geometry, and density-invariant 3D occupied voxel Pipe-Model & 2D CPA profiles.
  * [prep_cyl3d.py](src/prep_cyl3d.py), [prep_mv2d.py](src/prep_mv2d.py), [prep_mv2d_v2.py](src/prep_mv2d_v2.py), [prep_mv2d_v2_geo.py](src/prep_mv2d_v2_geo.py), [prep_mv2d_v3.py](src/prep_mv2d_v3.py), [prep_rc6.py](src/prep_rc6.py): Intensity-free 3D voxel structure tensors (`wood3d_prof`), `6`-view 3D-augmented projections (`mv2d_v3`), and `8`-view projections (`mv2d_geo`).
* **Whorl Detection (`src/`):**
  * [whorl_cnn.py](src/whorl_cnn.py), [whorl_cyl3d.py](src/whorl_cyl3d.py), [whorl_mv2d.py](src/whorl_mv2d.py), [whorl_mv2d_v2.py](src/whorl_mv2d_v2.py), [whorl_mv2d_v3.py](src/whorl_mv2d_v3.py): GPU 1D/2D/3D cylindrical relief networks (`Cyl3DNet`, `MV2DNetV2`, `MV2DNetV3`).
  * [tls_v14.py](src/tls_v14.py), [build_v14.py](src/build_v14.py), [compare_board.py](src/compare_board.py), [final_v2.py](src/final_v2.py): Intensity-free Dual-CV per-source selection, paired bootstrap comparison, and peak/`fcomb` decoding (`whorls_v14_pure.csv`).
* **Stem Estimation (`src/`):**
  * [stem_diam.py](src/stem_diam.py), [eval_stem.py](src/eval_stem.py), [eval_stem_v7.py](src/eval_stem_v7.py), [stem_nn.py](src/stem_nn.py), [stem_nn_v2.py](src/stem_nn_v2.py), [stem_nn_v3.py](src/stem_nn_v3.py), [stem_v11.py](src/stem_v11.py): 5-fold bagged Dual-CV `cyl2+cyl4` physics + `StemCurveNet` v1/v2/v3 + L1/Huber + shift-hardened `SE` ensemble (`stem_v11.csv`, `16,557` rows across `64/64` trees).
* **Packaging & Verification (`src/`):**
  * [package.py](src/package.py), [verify_sub.py](src/verify_sub.py): Builds and validates submission archives (`2,861` whorls and `16,557` stem rows across `64/64` test trees).

## Reproduction (`v14_pure` + `stem_v11` Pipeline)

Assuming base caches (`cache/`, `cache2/`, `cache6/`, `cache6_rc/`, `cache_no/`, `stem_cyl_v2`, `no_stem_v3`, `mv2d_tls1`, `mv2d_tls2_geo`, `unet_gru_rc1`, `stem_nn`, `stem_nn_v2`) exist, run from the repo root:

```powershell
# 1. Extract hybrid stem_cyl_v4 + wood3d_prof, 3D Cyl3DNet cache, and 6-view MV2DNetV3 cache
.\.venv\Scripts\python.exe src\stem_tracker_v4.py all
.\.venv\Scripts\python.exe src\prep_cyl3d.py all
.\.venv\Scripts\python.exe src\prep_mv2d_v3.py all

# 2. GPU training: Cyl3DNet (tls1 & se1) & MV2DNetV3 (tls3)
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
