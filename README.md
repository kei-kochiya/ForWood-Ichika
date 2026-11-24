# FOR-wood Whorl Detection & Stem Profile Estimation (`v11_pure`)

End-to-end 1D/2D cylindrical & multi-view side-projection neural ensemble for whorl detection and physics-guided multi-model stem taper estimation from terrestrial/UAV tree point clouds (`.laz`), achieving **#1 on the Codabench leaderboard (`Skill 0.469`, 100% pure FOR-wood weights)**.

## Live Codabench Leaderboard Progression

| Version | Submission | Board Skill | Skill FI | Skill NO | Skill SE | Precision | Recall | MAE | Stem RMSE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v4_clean` | `sub_v4_pipe.zip` | `0.442` | — | — | — | — | — | — | `0.014` |
| `v9_pure` | `ID 1062991` (`NOMaximizer`) | `0.464` | `0.717` | `0.103` | `0.573` | `0.760` | `0.824` | `0.016` | `0.014` |
| `v10_pure` | `ID 1063426` ([sub_v10_pure.zip](submissions/sub_v10_pure.zip)) | `0.465` | `0.717` | **`0.106`** | `0.573` | **`0.761`** | `0.822` | `0.016` | `0.014` |
| **`v11_pure`** | **`ID 1064074` ([sub_v11_pure.zip](submissions/sub_v11_pure.zip))** | **`0.469`** (`#1`) | **`0.720`** | **`0.106`** | **`0.581`** | `0.760` | **`0.826`** | **`0.016`** | `0.014` |

## Verified Dual-CV Performance (`5-Fold Tree-CV` & `Unseen-Group LOPO/LOSO`)

### Whorl Detection (`src/compare_board.py`, inclusive `5 cm`, paired vs plain comb)
| Version | Skill FI | Skill NO | Skill SE | Mean Board Skill | Key Components |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `v10_pure:gauss4` | `+0.7091` | **`+0.1502`** | `+0.6242` | `+0.4945` | `FI/SE`: `v5` + TLS Stage-2 LR; `NO`: `v9_pure` + `meta_LGB` + `fcomb(gauss4)` |
| **`v11_pure:gauss4`** | **`+0.7275`** | **`+0.1502`** | **`+0.6360`** | **`+0.5046`** (`+0.0100` CI `[+0.0029, +0.0174]`) | Adds `MV2DNet` (`mv2d_tls1`) + re-centered relief (`unet_gru_rc1`) on `FI`/`SE` |

* **Per-source Dual-CV highlights:**
  * **FI:** Locked `dist=12` (`5f`: `+0.7093 -> +0.7287`, `6-plot LOPO`: `+0.7103 -> +0.7295`); `oof_tree_F1 = 0.8368` (`thr=0.4, dist=10`).
  * **SE:** Pure `1-cm` proposer (`0.80*v5 + 0.12*mv2d_tls1 + 0.08*unet_gru_rc1`) -> Stage-2 `cols17` TLS-LR (`C=0.10, sw=2.5`, unanimous `dist=6`, `z >= 0.35 m`): `5f`: `+0.6242 -> +0.6360`, `5-site LOSO`: `+0.6162 -> +0.6262`; `oof_tree_F1 = 0.8268`.
  * **NO:** `v10_pure:gauss4` (`5f`: `+0.1502`, `16-plot LOPO`: `+0.1484`, `train_tree_F1 = 0.4579`).

### Stem Diameter Profile (`stem_v8`, Dual-CV RMSE in meters)
| Split | Version | Overall RMSE | MAE | FI (`~75%` test) | SE (`~12%` test) | NO (`~13%` test) | `rmse_testmix` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **5-Fold Tree-CV** | `stem_v7` | `0.0102` | `0.0069` | `0.0091` | `0.0056` | `0.0141` | `0.0097` |
| **5-Fold Tree-CV** | **`stem_v8`** | **`0.0099`** | **`0.0068`** | **`0.0086`** | **`0.0055`** | `0.0141` | **`0.0094`** |
| **Unseen-Group CV** | `stem_v7` | `0.0102` | `0.0068` | `0.0094` | `0.0059` | `0.0131` | `0.0098` |
| **Unseen-Group CV** | **`stem_v8`** | **`0.0098`** | **`0.0067`** | **`0.0089`** | **`0.0058`** | `0.0131` | **`0.0094`** |

## Repository Structure

* **Preprocessing (`src/`):**
  * [stem.py](src/stem.py), [prep.py](src/prep.py), [prep2.py](src/prep2.py), [prep6.py](src/prep6.py), [prep_no.py](src/prep_no.py): Ground-aligned `2 cm` (`cache/`), `1 cm` (`cache2/`), `36`-sector azimuthal relief (`cache6/`), and UAV classification/return (`cache_no/`) caches.
  * [stem_tracker_v2.py](src/stem_tracker_v2.py), [extract_fise_sec.py](src/extract_fise_sec.py), [extract_fise_sec_v2.py](src/extract_fise_sec_v2.py), [extract_no_stem_v2.py](src/extract_no_stem_v2.py): Smooth `C^2` Huber cubic B-spline 3D centerline, surface-normal bark filtering, unbiased perpendicular circle fits, and outer-crown Pipe-Model profiles.
  * [prep_mv2d.py](src/prep_mv2d.py), [prep_rc6.py](src/prep_rc6.py): Multi-view `4`-angle orthogonal `2D` side projections (`cache_mv2d/`) and re-centered `1-cm` radial relief maps (`cache6_rc/`).
* **Whorl Detection (`src/`):**
  * [whorl_cnn.py](src/whorl_cnn.py), [whorl_mv2d.py](src/whorl_mv2d.py): Vectorized GPU 1D/2D cylindrical relief networks (`Net`, `GRU`, `UNet-BiGRU`, `UNet-Attention`) and Multi-View 2D `MV2DNet` with left-right branch symmetry.
  * [tls_v11.py](src/tls_v11.py), [build_no_v11.py](src/build_no_v11.py), [build_v11.py](src/build_v11.py), [compare_board.py](src/compare_board.py), [final_v2.py](src/final_v2.py): Dual-CV gated per-source ensembling, strict paired bootstrap comparison, and peak/`fcomb` decoding (`whorls_v11_pure.csv`).
* **Stem Estimation (`src/`):**
  * [stem_diam.py](src/stem_diam.py), [eval_stem.py](src/eval_stem.py), [eval_stem_v7.py](src/eval_stem_v7.py), [stem_nn.py](src/stem_nn.py), [stem_v8.py](src/stem_v8.py): Dual-CV physics + `StemCurveNet` (1D ResUNet-BiGRU) + multi-model isotonic ensemble with full test `.laz` `Z` coverage (`stem_v8.csv`, `15,284` rows across `64/64` trees).
* **Packaging & Verification (`src/`):**
  * [package.py](src/package.py), [verify_sub.py](src/verify_sub.py): Builds and validates submission archives (`2,828` whorls and `15,284` stem rows across `64/64` test trees).

## Reproduction (`v11_pure` Pipeline)

Place the dataset under `data/ST_WhorlDetection_StemEstimation/{train,test}/`, install dependencies, and run from the repo root (example uses Windows `.venv`):

```powershell
# 1. Build base & upgraded LiDAR feature caches
.\.venv\Scripts\python.exe src\stem_tracker_v2.py all
.\.venv\Scripts\python.exe src\extract_no_stem_v2.py all
.\.venv\Scripts\python.exe src\prep_mv2d.py all
.\.venv\Scripts\python.exe src\prep_rc6.py all

# 2. Train GPU whorl & stem models (MV2DNet, UNet-GRU re-centered, StemCurveNet)
.\.venv\Scripts\python.exe src\whorl_mv2d.py cv  --sources tls --split 5f --epochs 55 --steps 22 --bs 8 --seeds 2 --tag mv2d_tls1
.\.venv\Scripts\python.exe src\whorl_mv2d.py fit --sources tls --epochs 55 --steps 22 --bs 8 --seeds 2 --tag mv2d_tls1
.\.venv\Scripts\python.exe src\whorl_cnn.py  cv  --cache cache6_rc --rmap --az-rot --arch unet_gru --stretch 0.08 --ema 0.995 --dropout 0.1 --wd 3e-4 --epochs 65 --steps 30 --bs 20 --seeds 3 --tta 0.96,1.0,1.04 --tag unet_gru_rc1
.\.venv\Scripts\python.exe src\whorl_cnn.py  fit --cache cache6_rc --rmap --az-rot --arch unet_gru --stretch 0.08 --ema 0.995 --dropout 0.1 --wd 3e-4 --epochs 65 --steps 30 --bs 20 --seeds 3 --tta 0.96,1.0,1.04 --tag unet_gru_rc1
.\.venv\Scripts\python.exe src\stem_nn.py --save

# 3. Select FI/SE/NO, verify on Dual-CV & compare_board, build stem_v8 & package
.\.venv\Scripts\python.exe src\tls_v11.py
.\.venv\Scripts\python.exe src\build_v11.py
.\.venv\Scripts\python.exe src\compare_board.py data\ST_WhorlDetection_StemEstimation\train\branch_references.csv v10_pure:gauss4 v11_pure:gauss4
.\.venv\Scripts\python.exe src\final_v2.py v11_pure data\ST_WhorlDetection_StemEstimation\train\branch_references.csv v11_pure --no-rule auto --no-filt gauss4
.\.venv\Scripts\python.exe src\stem_v8.py v8 v10_pure
.\.venv\Scripts\python.exe src\package.py v11_pure v8 sub_v11_pure
.\.venv\Scripts\python.exe src\verify_sub.py submissions\sub_v11_pure.zip
```
