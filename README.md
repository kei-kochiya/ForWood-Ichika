# FOR-wood Whorl Detection & Stem Profile Estimation (`v12_pure`)

End-to-end 1D/2D cylindrical & multi-view side-projection neural ensemble for whorl detection and physics-guided multi-model stem taper estimation from terrestrial/UAV tree point clouds (`.laz`), 100% pure FOR-wood weights.

## Live Codabench Leaderboard & Candidate `v12_pure`

| Version | Submission | Board Skill | Skill FI | Skill NO | Skill SE | Precision | Recall | MAE | Stem RMSE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v4_clean` | `sub_v4_pipe.zip` | `0.442` | — | — | — | — | — | — | `0.014` |
| `v9_pure` | `ID 1062991` (`NOMaximizer`) | `0.464` | `0.717` | `0.103` | `0.573` | `0.760` | `0.824` | `0.016` | `0.014` |
| `v10_pure` | `ID 1063426` ([sub_v10_pure.zip](submissions/sub_v10_pure.zip)) | `0.465` | `0.717` | **`0.106`** | `0.573` | **`0.761`** | `0.822` | `0.016` | `0.014` |
| **`v11_pure`** | **`ID 1064074` ([sub_v11_pure.zip](submissions/sub_v11_pure.zip))** | **`0.469`** (`#1`) | **`0.720`** | **`0.106`** | **`0.581`** | `0.760` | **`0.826`** | **`0.016`** | `0.014` |
| **`v12_pure`** *(ready)* | [sub_v12_pure.zip](submissions/sub_v12_pure.zip) | *pending upload* | *Dual-CV +0.0110* | *held* | *Dual-CV +0.0009* | — | — | — | *Dual-CV NO -1.5/-1.6 mm* |

## Verified Dual-CV Performance (`5-Fold Tree-CV` & `Unseen-Group LOPO/LOSO`)

### Whorl Detection (`src/compare_board.py`, inclusive `5 cm`, paired vs plain comb)
| Version | Skill FI | Skill NO | Skill SE | Mean Board Skill | Key Components |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `v10_pure:gauss4` | `+0.7091` | **`+0.1502`** | `+0.6242` | `+0.4945` | `FI/SE`: `v5` + TLS Stage-2 LR; `NO`: `v9_pure` + `meta_LGB` + `fcomb(gauss4)` |
| `v11_pure:gauss4` | `+0.7275` | **`+0.1502`** | `+0.6360` | `+0.5046` | Adds `MV2DNet` (`mv2d_tls1`) + re-centered relief (`unet_gru_rc1`) on `FI`/`SE` |
| **`v12_pure:gauss4`** | **`+0.7385`** | **`+0.1502`** | **`+0.6369`** | **`+0.5085`** (`+0.0040` CI `[+0.0013, +0.0068]`) | Adds `MV2DNetV2` (`8`-view + intensity + `±5cm` hit head), height-aware `FI` Stage-2 reranker, & `SE` `wood_br` intensity feature |

* **Per-source Dual-CV highlights:**
  * **FI:** Locked `dist=12`: `5f +0.7287 -> +0.7380` (`+0.0093`), `6-plot LOPO +0.7295 -> +0.7397` (`+0.0102`); `oof_tree_F1 = 0.8424` (`thr=0.35`, `1,477` test whorls).
  * **SE:** Pure `1-cm` proposer (`0.80*v5 + 0.12*mv2d_tls1 + 0.08*unet_gru_rc1`) -> Stage-2 `fcols17 + wood_br` TLS-LR (`C=0.08, sw=2.2`, unanimous `dist=6`, `z >= 0.35 m`): `5f +0.6360 -> +0.6369`, `5-site LOSO +0.6282 -> +0.6288`; `oof_tree_F1 = 0.8272` (`677` test whorls).
  * **NO:** `v10_pure:gauss4` (`5f +0.1502`, `16-plot LOPO +0.1484`, `train_tree_F1 = 0.4579`, `701` test whorls).

### Stem Diameter Profile (`stem_v9`, Dual-CV RMSE in meters)
| Split | Version | Overall RMSE | MAE | FI (`~75%` test) | SE (`~12%` test) | NO (`~13%` test) | `rmse_testmix` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **5-Fold Tree-CV** | `stem_v7` | `0.0102` | `0.0069` | `0.0091` | `0.0056` | `0.0141` | `0.0097` |
| **5-Fold Tree-CV** | `stem_v8` | `0.0099` | `0.0068` | `0.0086` | `0.0055` | `0.0141` | `0.0094` |
| **5-Fold Tree-CV** | **`stem_v9`** | **`0.0095`** | **`0.0065`** | **`0.0086`** | **`0.0055`** | **`0.0126`** | **`0.0090`** |
| **Unseen-Group CV** | `stem_v7` | `0.0102` | `0.0068` | `0.0094` | `0.0059` | `0.0131` | `0.0098` |
| **Unseen-Group CV** | `stem_v8` | `0.0098` | `0.0067` | `0.0089` | `0.0058` | `0.0131` | `0.0094` |
| **Unseen-Group CV** | **`stem_v9`** | **`0.0093`** | **`0.0064`** | **`0.0089`** | **`0.0057`** | **`0.0115`** | **`0.0090`** |

* **Key `stem_v9` gains (2000-rep bootstrap):** `5-fold d_rmse = -0.00048 [-0.00102, +0.00002]`, `Group d_rmse = -0.00052 [-0.00089, -0.00019]`; `d_rmse_testmix = -0.00034` (`5f`) / `-0.00037 [-0.00063, -0.00014]` (`Group`); driven by density-invariant `0.25m`/`0.40m` 3D occupied voxel Pipe-Model & 2D CPA (`extract_no_stem_v3.py`, `-1.5 mm` `5f` / `-1.6 mm` `Group` on `NO`), L1/Huber gradient boosted residuals + `StemCurveNet v2` on `FI`, and intensity-gated `stem_cyl_v3` + `StemCurveNet` on `SE`.

## Repository Structure

* **Preprocessing (`src/`):**
  * [stem.py](src/stem.py), [prep.py](src/prep.py), [prep2.py](src/prep2.py), [prep6.py](src/prep6.py), [prep_no.py](src/prep_no.py): Ground-aligned `2 cm` (`cache/`), `1 cm` (`cache2/`), `36`-sector azimuthal relief (`cache6/`), and UAV classification/return (`cache_no/`) caches.
  * [stem_tracker_v2.py](src/stem_tracker_v2.py), [stem_tracker_v3.py](src/stem_tracker_v3.py), [extract_fise_sec.py](src/extract_fise_sec.py), [extract_fise_sec_v2.py](src/extract_fise_sec_v2.py), [extract_no_stem_v2.py](src/extract_no_stem_v2.py), [extract_no_stem_v3.py](src/extract_no_stem_v3.py): Smooth `C^2` Huber cubic B-spline 3D centerlines, intensity-gated surface-normal bark filtering, perpendicular circle fits, and density-invariant 3D occupied voxel Pipe-Model & 2D CPA profiles.
  * [prep_mv2d.py](src/prep_mv2d.py), [prep_mv2d_v2.py](src/prep_mv2d_v2.py), [prep_rc6.py](src/prep_rc6.py): Multi-view `4`-angle & `8`-angle + intensity/multi-return `2D` side projections (`cache_mv2d_v2/`) and re-centered `1-cm` radial relief maps (`cache6_rc/`).
* **Whorl Detection (`src/`):**
  * [whorl_cnn.py](src/whorl_cnn.py), [whorl_mv2d.py](src/whorl_mv2d.py), [whorl_mv2d_v2.py](src/whorl_mv2d_v2.py): GPU 1D/2D cylindrical relief networks and Multi-View 2D `MV2DNet` / `MV2DNetV2` (`V=8` views, intensity, dual peak/`±5cm` hit heads).
  * [tls_v12.py](src/tls_v12.py), [se_v12.py](src/se_v12.py), [build_v12.py](src/build_v12.py), [compare_board.py](src/compare_board.py), [final_v2.py](src/final_v2.py): Dual-CV gated per-source ensembling, height-aware Stage-2 reranking, strict paired bootstrap comparison, and peak/`fcomb` decoding (`whorls_v12_pure.csv`).
* **Stem Estimation (`src/`):**
  * [stem_diam.py](src/stem_diam.py), [eval_stem.py](src/eval_stem.py), [eval_stem_v7.py](src/eval_stem_v7.py), [stem_nn.py](src/stem_nn.py), [stem_nn_v2.py](src/stem_nn_v2.py), [stem_v9.py](src/stem_v9.py): Dual-CV physics + `StemCurveNet` v1/v2 (1D ResUNet-BiGRU) + L1/Huber + isotonic ensemble with full test `.laz` `Z` coverage (`stem_v9.csv`, `15,284` rows across `64/64` trees).
* **Packaging & Verification (`src/`):**
  * [package.py](src/package.py), [verify_sub.py](src/verify_sub.py): Builds and validates submission archives (`2,855` whorls and `15,284` stem rows across `64/64` test trees).

## Reproduction (`v12_pure` + `stem_v9` Pipeline)

Assuming `v11_pure` base caches (`cache/`, `cache2/`, `cache6/`, `cache6_rc/`, `cache_no/`, `stem_cyl_v2`, `mv2d_tls1`, `unet_gru_rc1`, `stem_nn`) exist, run from the repo root (Windows `.venv`):

```powershell
# 1. Extract stem_v9 physics caches + 8-view intensity multi-view 2D cache
.\.venv\Scripts\python.exe src\extract_no_stem_v3.py all
.\.venv\Scripts\python.exe src\stem_tracker_v3.py all
.\.venv\Scripts\python.exe src\prep_mv2d_v2.py all

# 2. Train GPU models (MV2DNetV2 & StemCurveNet v2)
.\.venv\Scripts\python.exe src\whorl_mv2d_v2.py cv  --sources tls --split 5f --epochs 60 --steps 25 --bs 8 --seeds 3 --tag mv2d_tls2
.\.venv\Scripts\python.exe src\whorl_mv2d_v2.py fit --sources tls --epochs 60 --steps 25 --bs 8 --seeds 3 --tag mv2d_tls2
.\.venv\Scripts\python.exe src\whorl_mv2d_v2.py cv  --sources no  --split 5f --epochs 55 --steps 20 --bs 8 --seeds 3 --tag mv2d_no2
.\.venv\Scripts\python.exe src\whorl_mv2d_v2.py fit --sources no  --epochs 55 --steps 20 --bs 8 --seeds 3 --tag mv2d_no2
.\.venv\Scripts\python.exe src\stem_nn_v2.py --save

# 3. Select FI/SE, verify on Dual-CV & compare_board, build stem_v9 & package
.\.venv\Scripts\python.exe -W ignore src\tls_v12.py
.\.venv\Scripts\python.exe -W ignore src\se_v12.py
.\.venv\Scripts\python.exe -W ignore src\build_v12.py
.\.venv\Scripts\python.exe -W ignore src\compare_board.py data\ST_WhorlDetection_StemEstimation\train\branch_references.csv v11_pure:gauss4 v12_pure:gauss4
.\.venv\Scripts\python.exe -W ignore src\final_v2.py v12_pure data\ST_WhorlDetection_StemEstimation\train\branch_references.csv v12_pure --no-rule auto --no-filt gauss4
.\.venv\Scripts\python.exe -W ignore src\stem_v9.py v9 v12_pure
.\.venv\Scripts\python.exe -W ignore src\package.py v12_pure v9 sub_v12_pure
.\.venv\Scripts\python.exe -W ignore src\verify_sub.py submissions\sub_v12_pure.zip
```
