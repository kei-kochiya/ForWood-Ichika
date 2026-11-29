# FOR-wood Whorl Detection & Stem Profile Estimation (`v15_pure`)

End-to-end 1D/2D/3D cylindrical, multi-view, and point-patch neural/tabular ensemble for whorl detection and physics-guided stem taper estimation from terrestrial/UAV tree point clouds (`.laz`), 100% pure FOR-wood weights and intensity-free across all new components.

## Live Codabench Leaderboard & Candidate `v15_pure`

| Version | Submission | Board Skill | Skill FI | Skill NO | Skill SE | Precision | Recall | MAE | Stem RMSE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v4_clean` | `sub_v4_pipe.zip` | `0.442` | — | — | — | — | — | — | `0.014` |
| `v9_pure` | `ID 1062991` (`NOMaximizer`) | `0.464` | `0.717` | `0.103` | `0.573` | `0.760` | `0.824` | `0.016` | `0.014` |
| `v10_pure` | `ID 1063426` ([sub_v10_pure.zip](submissions/sub_v10_pure.zip)) | `0.465` | `0.717` | **`0.106`** | `0.573` | `0.761` | `0.822` | `0.016` | `0.014` |
| `v11_pure` | `ID 1064074` ([sub_v11_pure.zip](submissions/sub_v11_pure.zip)) | `0.469` (`#3`) | `0.720` | **`0.106`** | `0.581` | `0.760` | `0.826` | `0.016` | `0.014` |
| `v12_pure` | `ID 1066069` ([sub_v12_pure.zip](submissions/sub_v12_pure.zip)) | `0.467` | `0.719` | **`0.106`** | `0.576` | `0.757` | `0.828` | `0.016` | `0.014` |
| `v13_pure` | `ID 1066153` ([sub_v13_pure.zip](submissions/sub_v13_pure.zip)) | `0.465` | `0.709` | **`0.106`** | `0.581` | `0.751` | `0.827` | `0.016` | `0.014` |
| **`v14_pure`** | **`ID 1071990` ([sub_v14_pure.zip](submissions/sub_v14_pure.zip))** | **`0.473`** (`#2`) | **`0.724`** | **`0.106`** | **`0.589`** | **`0.761`** | **`0.830`** | **`0.016`** | `0.014` |
| **`v15_pure`** *(ready)* | [sub_v15_pure.zip](submissions/sub_v15_pure.zip) | *pending upload* | *FI +0.0031 Dual-CV* | *held `0.106`* | *SE +0.0041 5f / +0.0007 grp* | *FI 0.855 / SE 0.780* | *FI 0.846 / SE 0.896* | — | *`stem_v12` (`c5`+`nn4`+tip)* |

## Verified Dual-CV Performance (`5-Fold Tree-CV` & `Unseen-Group LOPO/LOSO`)

### Whorl Detection (`src/eval_v15_board.py`, inclusive `5 cm`, continuous `0.001 m` Z on `v15`)
| Split | Version | Skill FI | Skill NO | Skill SE | Mean Board Skill | Key Components |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`5f`** | `v11_pure` | `+0.7091` | `+0.1502` | `+0.6242` | `+0.4945` | `fi_v10` + `se_v8` + `no_v10_pure:gauss4` |
| **`5f`** | `v14_pure` | `+0.7465` | `+0.1502` | `+0.6386` | `+0.5118` | `Cyl3DNet` + `MV2DNetV3` + `SE` `wood3d` LR |
| **`5f`** | **`v15_pure`** | **`+0.7496`** (`P=0.855,R=0.846`) | **`+0.1502`** | **`+0.6427`** (`P=0.780,R=0.896`) | **`+0.5142`** (`P(>v14)=0.961`) | Adds multi-scale `mv2d_tls4_ms` (`v4`) + `LR_c19b_mv4` FI residual (`0.10`) + continuous `0.001 m` greedy NMS |
| **`grp`** | `v11_pure` | `+0.7100` | `+0.1509` | `+0.6162` | `+0.4924` | Unseen `FI` plot / `SE` site / `16`-plot `NO` LOPO |
| **`grp`** | `v14_pure` | `+0.7468` | `+0.1509` | `+0.6416` | `+0.5131` | Strict Unseen-Group CV |
| **`grp`** | **`v15_pure`** | **`+0.7497`** (`P=0.856,R=0.845`) | **`+0.1509`** | **`+0.6422`** (`P=0.781,R=0.902`) | **`+0.5143`** (`P(>v14)=0.879`) | `FI`: `mean=+0.0029, P=0.984`; `2,864` test whorls (`FI 1438, SE 725, NO 701`) |

### Stem Diameter Profile (`stem_v12` vs `stem_v11`, Dual-CV RMSE in meters)
| Split | Version | Overall RMSE | MAE | FI | SE | NO | `rmse_testmix` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **5-Fold Tree-CV** | `stem_v11` | `0.00943` | `0.00645` | `0.00854` | `0.00520` | `0.01264` | `0.00899` |
| **5-Fold Tree-CV** | **`stem_v12`** | **`0.00942`** | `0.00645` | **`0.00852`** | **`0.00517`** | `0.01264` | **`0.00897`** |
| **Unseen-Group CV** | `stem_v11` | `0.00930` | `0.00633` | `0.00886` | `0.00548` | `0.01147` | `0.00900` |
| **Unseen-Group CV** | **`stem_v12`** | **`0.00928`** | `0.00633` | **`0.00883`** | **`0.00548`** | `0.01147` | **`0.00898`** |

* **`stem_v12` highlights:** Adds [stem_tracker_v5.py](src/stem_tracker_v5.py) (`2.5 cm` PCA bark masks, 18-angle sway-invariant calipers `d_cal_min`/`d_cal_p15`, `c50_w3d`/`env_w3d`), [stem_nn_v4.py](src/stem_nn_v4.py) (`StemCurveNet-v4` with `v15` whorls & `wood3d_prof`: `FI 0.01022/0.01105`, `SE 0.00805/0.00965`), and smooth `0.5 m` tip taper `D(H) -> 0.005 m` above `H` (`16,557` rows across `64/64` trees; train-vs-test drift vs `cyl4 env_c`: `FI +0.00005 m`, `SE -0.00181 m`).

## New & Updated `v15_pure` Modules (`src/`)

* **Whorls:** [whorl_mv2d_v4.py](src/whorl_mv2d_v4.py), [prep_patches_v15.py](src/prep_patches_v15.py), [patch_refiner_v15.py](src/patch_refiner_v15.py), [no_v15.py](src/no_v15.py), [build_v15.py](src/build_v15.py), [eval_v15_board.py](src/eval_v15_board.py)
* **Stem:** [stem_tracker_v5.py](src/stem_tracker_v5.py), [stem_nn_v4.py](src/stem_nn_v4.py), [stem_v12.py](src/stem_v12.py)

## Reproduction (`v15_pure` + `stem_v12` Pipeline)

```powershell
.\.venv\Scripts\python.exe src\prep_mv2d_v3.py all
.\.venv\Scripts\python.exe src\whorl_mv2d_v4.py cv --split 5f --save-test --tag mv2d_tls4_ms
.\.venv\Scripts\python.exe src\whorl_mv2d_v4.py cv --split grp --tag mv2d_tls4_ms
.\.venv\Scripts\python.exe src\no_v15.py
.\.venv\Scripts\python.exe src\prep_patches_v15.py
.\.venv\Scripts\python.exe src\patch_refiner_v15.py
.\.venv\Scripts\python.exe src\build_v15.py
.\.venv\Scripts\python.exe src\stem_tracker_v5.py all
.\.venv\Scripts\python.exe src\stem_nn_v4.py
.\.venv\Scripts\python.exe src\stem_v12.py v12 v15_pure
.\.venv\Scripts\python.exe src\eval_v15_board.py
.\.venv\Scripts\python.exe src\verify_sub.py submissions\sub_v15_pure.zip
```
