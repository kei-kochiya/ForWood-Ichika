# FOR-wood Whorl Detection & Stem Profile Estimation (`v16_pure`)

End-to-end 1D/2D/3D cylindrical, multi-view, and point-patch neural/tabular ensemble for whorl detection and physics-guided stem taper estimation from terrestrial/UAV tree point clouds (`.laz`), 100% pure FOR-wood weights and intensity-free across all new components.

## Live Codabench Leaderboard & Candidate `v16_pure`

| Version | Submission | Board Skill | Skill FI | Skill NO | Skill SE | Precision | Recall | MAE | Stem RMSE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v4_clean` | `sub_v4_pipe.zip` | `0.442` | — | — | — | — | — | — | `0.014` |
| `v10_pure` | `ID 1063426` ([sub_v10_pure.zip](submissions/sub_v10_pure.zip)) | `0.465` | `0.717` | **`0.106`** | `0.573` | `0.761` | `0.822` | `0.016` | `0.014` |
| `v11_pure` | `ID 1064074` ([sub_v11_pure.zip](submissions/sub_v11_pure.zip)) | `0.469` | `0.720` | **`0.106`** | `0.581` | `0.760` | `0.826` | `0.016` | `0.014` |
| `v14_pure` | `ID 1071990` ([sub_v14_pure.zip](submissions/sub_v14_pure.zip)) | **`0.473`** (`#3`) | **`0.724`** | **`0.106`** | **`0.589`** | **`0.761`** | **`0.830`** | **`0.016`** | `0.014` |
| **`v15_pure`** | **`ID 1074260` ([sub_v15_pure.zip](submissions/sub_v15_pure.zip))** | **`0.474`** (`#1`) | `0.723` | **`0.106`** | **`0.594`** | **`0.761`** | **`0.831`** | **`0.016`** | `0.014` |
| `v16_pure` | *Ready* ([sub_v16_pure.zip](submissions/sub_v16_pure.zip)) | *Dual-CV +0.0048 (`5f`) / +0.0028 (`grp`) vs `v15_pure`* | — | — | — | — | — | — | — |

## Verified Dual-CV Performance (`5-Fold Tree-CV` & `Unseen-Group LOPO/LOSO`)

### Whorl Detection (`src/eval_v16_board.py`, inclusive `5 cm`, continuous `0.001 m` Z)
| Split | Version | Skill FI | Skill NO | Skill SE | Mean Board Skill | Key Components |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`5f`** | `v11_pure` | `+0.7091` | `+0.1502` | `+0.6242` | `+0.4945` | `fi_v10` + `se_v8` + `no_v10_pure:gauss4` |
| **`5f`** | `v14_pure` | `+0.7465` | `+0.1502` | `+0.6386` | `+0.5118` | `Cyl3DNet` + `MV2DNetV3` + `SE` `wood3d` LR |
| **`5f`** | `v15_pure` | `+0.7496` (`P=0.855,R=0.846`) | `+0.1502` | `+0.6427` (`P=0.780,R=0.896`) | `+0.5142` | Multi-scale `mv2d_tls4_ms` + `LR_c19b_mv4` |
| **`5f`** | **`v16_pure`** | **`+0.7517`** (`P=0.854,R=0.850`) | **`+0.1502`** | **`+0.6551`** (`P=0.809,R=0.875`) | **`+0.5190`** (`P(>v15)=0.899`) | Top-masked `cnn1d_tls_tm` + `mv2d_tls5_tm` + `cyl3d_tls2_tm` upper-crown handoff + `Tree 226` centerline fix |
| **`grp`** | `v11_pure` | `+0.7100` | `+0.1509` | `+0.6162` | `+0.4924` | Unseen `FI` plot / `SE` site / `16`-plot `NO` LOPO |
| **`grp`** | `v14_pure` | `+0.7468` | `+0.1509` | `+0.6416` | `+0.5131` | Strict Unseen-Group CV |
| **`grp`** | `v15_pure` | `+0.7497` (`P=0.856,R=0.845`) | `+0.1509` | `+0.6422` (`P=0.781,R=0.902`) | `+0.5143` | Paired bootstrap vs `v14_pure` `FI P=0.984` |
| **`grp`** | **`v16_pure`** | **`+0.7507`** (`P=0.855,R=0.847`) | **`+0.1509`** | **`+0.6495`** (`P=0.794,R=0.894`) | **`+0.5170`** (`P(>v15)=0.906`) | `2,852` test whorls (`FI 1454, SE 697, NO 701`); `west_008` `5` whorls `>16m`, `edge_006` `2` whorls `>8.8m`, `226` `0` whorls `<11.5m` |

### Stem Diameter Profile (`stem_v13` vs `stem_v12`, Dual-CV RMSE in meters)
| Split | Version | Overall RMSE | MAE | FI | SE | NO | `rmse_testmix` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **5-Fold Tree-CV** | `stem_v12` | `0.00942` | `0.00645` | `0.00852` | `0.00518` | `0.01264` | `0.00897` |
| **5-Fold Tree-CV** | **`stem_v13`** | **`0.00938`** | **`0.00642`** | **`0.00850`** | **`0.00513`** | **`0.01257`** | **`0.00894`** |
| **Unseen-Group CV** | `stem_v12` | `0.00928` | `0.00633` | `0.00884` | `0.00548` | `0.01147` | `0.00898` |
| **Unseen-Group CV** | **`stem_v13`** | **`0.00918`** | **`0.00629`** | **`0.00875`** | **`0.00540`** | **`0.01131`** | **`0.00889`** |

* **`v16_pure` + `stem_v13` highlights:**
  1. Fixes `Tree 226` wrong-trunk centerline lock in [stem.py](src/stem.py) (`2.898 m` shift to true center trunk `(3.00, 3.01)`: `D(1.3): 0.3667 m -> 0.3262 m`, `0` false neighbor whorls `< 11.5 m`).
  2. Eliminates upper-crown hard shutoff via top-masked `0%`-intensity [whorl_1d_v16.py](src/whorl_1d_v16.py), [whorl_mv2d_v5.py](src/whorl_mv2d_v5.py), and [whorl_cyl3d_v2.py](src/whorl_cyl3d_v2.py), recovering upper whorls on `west_008` (`5` > `16.0 m`, `max 19.003 m`) and `edge_006` (`2` > `8.8 m`, `max 10.471 m`).
  3. Upgrades stem estimation with `0%`-intensity scale-invariant [stem_nn_v5.py](src/stem_nn_v5.py) (`FI 0.00908/0.00923`, `SE 0.00573/0.00648`), homogeneous zero-intercept Pipe-Model Ridge on `NO` (`w_hom=0.25`), and `NO` Kozak upper-crown tip taper `(0.82, 0.80, 0.40)` (`16,557` rows across `64/64` trees; drift vs `cyl4 env_c`: `FI +0.00008 m`, `SE -0.00184 m`).

## New & Updated `v16_pure` Modules (`src/`)

* **Centerline & Cache Audit:** [stem.py](src/stem.py), [audit_centerline_v16.py](src/audit_centerline_v16.py), [refresh_shifted_caches_v16.py](src/refresh_shifted_caches_v16.py)
* **Whorls:** [whorl_1d_v16.py](src/whorl_1d_v16.py), [whorl_mv2d_v5.py](src/whorl_mv2d_v5.py), [whorl_cyl3d_v2.py](src/whorl_cyl3d_v2.py), [tls_v16.py](src/tls_v16.py), [build_v16.py](src/build_v16.py), [eval_v16_board.py](src/eval_v16_board.py)
* **Stem:** [stem_nn_v5.py](src/stem_nn_v5.py), [stem_v13.py](src/stem_v13.py)

## Reproduction (`v16_pure` + `stem_v13` Pipeline)

```powershell
.\.venv\Scripts\python.exe src\audit_centerline_v16.py
.\.venv\Scripts\python.exe src\refresh_shifted_caches_v16.py
.\.venv\Scripts\python.exe src\whorl_1d_v16.py cv --split 5f --save-test --tag cnn1d_tls_tm
.\.venv\Scripts\python.exe src\whorl_1d_v16.py cv --split grp --tag cnn1d_tls_tm
.\.venv\Scripts\python.exe src\prep_mv2d_v3.py all
.\.venv\Scripts\python.exe src\whorl_mv2d_v5.py cv --split 5f --save-test --tag mv2d_tls5_tm
.\.venv\Scripts\python.exe src\whorl_mv2d_v5.py cv --split grp --tag mv2d_tls5_tm
.\.venv\Scripts\python.exe src\prep_cyl3d.py all
.\.venv\Scripts\python.exe src\whorl_cyl3d_v2.py cv --split 5f --save-test --tag cyl3d_tls2_tm
.\.venv\Scripts\python.exe src\whorl_cyl3d_v2.py cv --split grp --tag cyl3d_tls2_tm
.\.venv\Scripts\python.exe src\tls_v16.py
.\.venv\Scripts\python.exe src\build_v16.py
.\.venv\Scripts\python.exe src\stem_nn_v5.py
.\.venv\Scripts\python.exe src\stem_v13.py v13 v16_pure
.\.venv\Scripts\python.exe src\eval_v16_board.py
.\.venv\Scripts\python.exe src\verify_sub.py submissions\sub_v16_pure.zip
```
