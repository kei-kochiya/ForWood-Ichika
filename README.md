# FOR-wood Whorl Detection & Stem Profile Estimation (`v13_pure`)

End-to-end 1D/2D cylindrical & multi-view side-projection neural ensemble for whorl detection and physics-guided multi-model stem taper estimation from terrestrial/UAV tree point clouds (`.laz`), 100% pure FOR-wood weights.

## Live Codabench Leaderboard & Candidate `v13_pure`

| Version | Submission | Board Skill | Skill FI | Skill NO | Skill SE | Precision | Recall | MAE | Stem RMSE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v4_clean` | `sub_v4_pipe.zip` | `0.442` | — | — | — | — | — | — | `0.014` |
| `v9_pure` | `ID 1062991` (`NOMaximizer`) | `0.464` | `0.717` | `0.103` | `0.573` | `0.760` | `0.824` | `0.016` | `0.014` |
| `v10_pure` | `ID 1063426` ([sub_v10_pure.zip](submissions/sub_v10_pure.zip)) | `0.465` | `0.717` | **`0.106`** | `0.573` | **`0.761`** | `0.822` | `0.016` | `0.014` |
| **`v11_pure`** | **`ID 1064074` ([sub_v11_pure.zip](submissions/sub_v11_pure.zip))** | **`0.469`** (`#1`) | **`0.720`** | **`0.106`** | **`0.581`** | `0.760` | **`0.826`** | **`0.016`** | `0.014` |
| `v12_pure` | `ID 1066069` ([sub_v12_pure.zip](submissions/sub_v12_pure.zip)) | `0.467` | `0.719` | **`0.106`** | `0.576` | `0.757` | **`0.828`** | **`0.016`** | `0.014` |
| **`v13_pure`** *(ready)* | [sub_v13_pure.zip](submissions/sub_v13_pure.zip) | *pending upload* | *Dual-CV +0.0064* | *held* | *held `v11`* | — | — | — | *`Z>=-2.0m` + NO -1.5/-1.6 mm* |

## Verified Dual-CV Performance (`5-Fold Tree-CV` & `Unseen-Group LOPO/LOSO`)

### Whorl Detection (`src/compare_board.py`, inclusive `5 cm`, paired vs plain comb)
| Version | Skill FI | Skill NO | Skill SE | Mean Board Skill | Key Components |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `v10_pure:gauss4` | `+0.7091` | **`+0.1502`** | `+0.6242` | `+0.4945` | `FI/SE`: `v5` + TLS Stage-2 LR; `NO`: `v9_pure` + `meta_LGB` + `fcomb(gauss4)` |
| `v11_pure:gauss4` | `+0.7275` | **`+0.1502`** | **`+0.6360`** | `+0.5046` | Adds `MV2DNet` (`mv2d_tls1`) + re-centered relief (`unet_gru_rc1`) on `FI`/`SE` |
| `v12_pure:gauss4` | `+0.7385` | **`+0.1502`** | `+0.6369` | `+0.5085` | Added intensity channels + `FI` Stage-2 rerank (showed live intensity drift `0.467`) |
| **`v13_pure:gauss4`** | **`+0.7339`** | **`+0.1502`** | **`+0.6360`** | **`+0.5067`** (`+0.0021` CI `[-0.0006, +0.0049]`) | **Intensity-free** `8`-view `MV2DNetV2` (`mv2d_tls2_geo`) on `FI` (`thr=0.40, d=8`) + exact `v11_pure` `SE` |

* **Per-source Dual-CV highlights:**
  * **FI:** Intensity-free `0.26*v5 + 0.18*mv2d_tls1 + 0.48*mv2d_tls2_geo + 0.08*unet_gru_rc1`: `d12: 5f +0.7287 -> +0.7337`, `6-plot LOPO +0.7295 -> +0.7345`; `free: 5f +0.7275 -> +0.7339`, `6-plot LOPO +0.7301 -> +0.7338`; `oof_tree_F1 = 0.83984` (`thr=0.40, dist=8`, `1,491` test whorls).
  * **SE:** Exact verified pure-geometry `se_v11` (`5f +0.6360`, `5-site LOSO +0.6282`, `oof_tree_F1 = 0.82677`, `671` test whorls, `0.581` live).
  * **NO:** Verified `v10_pure:gauss4` (`5f +0.1502`, `16-plot LOPO +0.1484`, `train_tree_F1 = 0.45792`, `701` test whorls, `0.106` live).

### Stem Diameter Profile (`stem_v10`, Dual-CV RMSE in meters)
| Mode | Split | Version | Overall RMSE | MAE | FI (`~75%` test) | SE (`~12%` test) | NO (`~13%` test) | `rmse_testmix` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `interp` | **5-Fold Tree-CV** | `stem_v8` | `0.0099` | `0.0068` | `0.0086` | **`0.0055`** | `0.0141` | `0.0094` |
| `interp` | **5-Fold Tree-CV** | **`stem_v10`** | **`0.0094`** | **`0.0065`** | **`0.0085`** | `0.0056` | **`0.0126`** | **`0.0090`** |
| `interp` | **Unseen-Group CV** | `stem_v8` | `0.0098` | `0.0067` | `0.0089` | `0.0058` | `0.0131` | `0.0094` |
| `interp` | **Unseen-Group CV** | **`stem_v10`** | **`0.0093`** | **`0.0064`** | `0.0089` | **`0.0057`** | **`0.0115`** | **`0.0090`** |
| `rows` | **5f / Group** | `stem_v9` (`Z>=0`) | `0.0201 / 0.0200` | — | `0.0241 / 0.0242` | `0.0111 / 0.0111` | `0.0130 / 0.0119` | `0.0216 / 0.0216` |
| `rows` | **5f / Group** | **`stem_v10` (`Z>=-2`)** | **`0.0095 / 0.0095`** | — | **`0.0091 / 0.0095`** | **`0.0058 / 0.0060`** | `0.0130 / 0.0119` | **`0.0095 / 0.0096`** |

* **`stem_v10` highlights:** Combines density-invariant `0.25m`/`0.40m` 3D occupied voxel Pipe-Model & 2D CPA on `NO` ([extract_no_stem_v3.py](src/extract_no_stem_v3.py), `-1.5 mm` `5f` / `-1.6 mm` `Group`), L1/Huber residuals + `StemCurveNet v2` on `FI`, intensity-gated `stem_cyl_v3` + `StemCurveNet` on `SE`, and full downward coverage to `Zmin <= -2.0 m` (`0/64` uncovered `.laz` points).

## Repository Structure

* **Preprocessing (`src/`):**
  * [stem.py](src/stem.py), [prep.py](src/prep.py), [prep2.py](src/prep2.py), [prep6.py](src/prep6.py), [prep_no.py](src/prep_no.py): Ground-aligned `2 cm` (`cache/`), `1 cm` (`cache2/`), `36`-sector azimuthal relief (`cache6/`), and UAV classification/return (`cache_no/`) caches.
  * [stem_tracker_v2.py](src/stem_tracker_v2.py), [stem_tracker_v3.py](src/stem_tracker_v3.py), [extract_sway_v1.py](src/extract_sway_v1.py), [extract_fise_sec.py](src/extract_fise_sec.py), [extract_fise_sec_v2.py](src/extract_fise_sec_v2.py), [extract_no_stem_v2.py](src/extract_no_stem_v2.py), [extract_no_stem_v3.py](src/extract_no_stem_v3.py): Smooth `C^2` Huber cubic B-spline 3D centerlines, bark circle fits, PCA sway geometry, and density-invariant 3D occupied voxel Pipe-Model & 2D CPA profiles.
  * [prep_mv2d.py](src/prep_mv2d.py), [prep_mv2d_v2.py](src/prep_mv2d_v2.py), [prep_mv2d_v2_geo.py](src/prep_mv2d_v2_geo.py), [prep_rc6.py](src/prep_rc6.py): Multi-view `4`-angle & intensity-free `8`-angle `2D` side projections and re-centered `1-cm` radial relief maps (`cache6_rc/`).
* **Whorl Detection (`src/`):**
  * [whorl_cnn.py](src/whorl_cnn.py), [whorl_mv2d.py](src/whorl_mv2d.py), [whorl_mv2d_v2.py](src/whorl_mv2d_v2.py): GPU 1D/2D cylindrical relief networks and Multi-View 2D `MV2DNet` / `MV2DNetV2` (`V=8` views, dual peak/`±5 cm` hit heads).
  * [tls_v13.py](src/tls_v13.py), [build_v13.py](src/build_v13.py), [compare_board.py](src/compare_board.py), [final_v2.py](src/final_v2.py): Intensity-free Dual-CV per-source selection, paired bootstrap comparison, and peak/`fcomb` decoding (`whorls_v13_pure.csv`).
* **Stem Estimation (`src/`):**
  * [stem_diam.py](src/stem_diam.py), [eval_stem.py](src/eval_stem.py), [eval_stem_v7.py](src/eval_stem_v7.py), [stem_nn.py](src/stem_nn.py), [stem_nn_v2.py](src/stem_nn_v2.py), [stem_v10.py](src/stem_v10.py): Dual-CV physics + `StemCurveNet` v1/v2 + L1/Huber + isotonic ensemble with `[-2.0, top+]` `Z` coverage (`stem_v10.csv`, `16,557` rows across `64/64` trees).
* **Packaging & Verification (`src/`):**
  * [package.py](src/package.py), [verify_sub.py](src/verify_sub.py): Builds and validates submission archives (`2,863` whorls and `16,557` stem rows across `64/64` test trees).

## Reproduction (`v13_pure` + `stem_v10` Pipeline)

Assuming `v11_pure` base caches (`cache/`, `cache2/`, `cache6/`, `cache6_rc/`, `cache_no/`, `stem_cyl_v2`, `mv2d_tls1`, `unet_gru_rc1`, `stem_nn`) exist, run from the repo root:

```powershell
# 1. Extract stem physics/sway caches + intensity-free 8-view MV2D cache
.\.venv\Scripts\python.exe src\extract_no_stem_v3.py all
.\.venv\Scripts\python.exe src\stem_tracker_v3.py all
.\.venv\Scripts\python.exe src\extract_sway_v1.py all
.\.venv\Scripts\python.exe src\prep_mv2d_v2_geo.py all

# 2. Train GPU models (intensity-free MV2DNetV2 & StemCurveNet v2)
.\.venv\Scripts\python.exe src\whorl_mv2d_v2.py cv  --cache cache_mv2d_geo --sources tls --split 5f --epochs 60 --steps 25 --bs 8 --seeds 3 --tag mv2d_tls2_geo
.\.venv\Scripts\python.exe src\whorl_mv2d_v2.py fit --cache cache_mv2d_geo --sources tls --epochs 60 --steps 25 --bs 8 --seeds 3 --tag mv2d_tls2_geo
.\.venv\Scripts\python.exe src\stem_nn_v2.py --save

# 3. Lock v13_pure whorls, verify Dual-CV & compare_board, build stem_v10 & package
.\.venv\Scripts\python.exe -W ignore src\tls_v13.py
.\.venv\Scripts\python.exe -W ignore src\build_v13.py
.\.venv\Scripts\python.exe -W ignore src\compare_board.py data\ST_WhorlDetection_StemEstimation\train\branch_references.csv v11_pure:gauss4 v13_pure:gauss4
.\.venv\Scripts\python.exe -W ignore src\final_v2.py v13_pure data\ST_WhorlDetection_StemEstimation\train\branch_references.csv v13_pure --no-rule auto --no-filt gauss4
.\.venv\Scripts\python.exe -W ignore src\stem_v10.py v10 v13_pure
.\.venv\Scripts\python.exe -W ignore src\package.py v13_pure v10 sub_v13_pure
.\.venv\Scripts\python.exe -W ignore src\verify_sub.py submissions\sub_v13_pure.zip
```
