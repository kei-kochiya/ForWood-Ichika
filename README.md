# FOR-wood Whorl Detection & Stem Profile Estimation (`v17_pure`)

End-to-end 1D/2D/3D cylindrical, multi-view, branch-ray attachment, and point-patch neural/tabular ensemble for whorl detection and physics-guided stem taper estimation from terrestrial/UAV tree point clouds (`.laz`), 100% pure FOR-wood weights and intensity-free across all new components.

## Live Codabench Leaderboard & Candidate `v17_pure`

| Version | Submission | Board Skill | Skill FI | Skill NO | Skill SE | Precision | Recall | MAE | Stem RMSE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v4_clean` | `sub_v4_pipe.zip` | `0.442` | — | — | — | — | — | — | `0.014` |
| `v10_pure` | `ID 1063426` ([sub_v10_pure.zip](submissions/sub_v10_pure.zip)) | `0.465` | `0.717` | **`0.106`** | `0.573` | `0.761` | `0.822` | `0.016` | `0.014` |
| `v11_pure` | `ID 1064074` ([sub_v11_pure.zip](submissions/sub_v11_pure.zip)) | `0.469` | `0.720` | **`0.106`** | `0.581` | `0.760` | `0.826` | `0.016` | `0.014` |
| `v14_pure` | `ID 1071990` ([sub_v14_pure.zip](submissions/sub_v14_pure.zip)) | `0.473` (`#3`) | `0.724` | **`0.106`** | `0.589` | `0.761` | `0.830` | `0.016` | `0.014` |
| `v15_pure` | `ID 1074260` ([sub_v15_pure.zip](submissions/sub_v15_pure.zip)) | `0.474` (`#1`) | `0.723` | **`0.106`** | `0.594` | `0.761` | `0.831` | `0.016` | `0.014` |
| **`v16_pure`** | **`ID 1074946` ([sub_v16_pure.zip](submissions/sub_v16_pure.zip))** | **`0.489`** (`#1`) | **`0.744`** | **`0.106`** (`#1`) | **`0.618`** (`#1`) | **`0.776`** (`#1`) | **`0.836`** | **`0.016`** | **`0.011`** (`#1`) |
| `v17_pure` | *Ready* ([sub_v17_pure.zip](submissions/sub_v17_pure.zip)) | *Dual-CV +0.0030 (`5f`) / +0.0035 (`grp`) vs `v16_pure`* | — | — | — | — | — | — | — |

## Verified Dual-CV Performance (`5-Fold Tree-CV` & `Unseen-Group LOPO/LOSO`)

### Whorl Detection (`src/eval_v17_board.py`, inclusive `5 cm`, continuous `0.001 m` Z)
| Split | Version | Skill FI | Skill NO | Skill SE | Mean Board Skill | Key Components |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`5f`** | `v11_pure` | `+0.7091` | `+0.1502` | `+0.6242` | `+0.4945` | `fi_v10` + `se_v8` + `no_v10_pure:gauss4` |
| **`5f`** | `v14_pure` | `+0.7465` | `+0.1502` | `+0.6386` | `+0.5118` | `Cyl3DNet` + `MV2DNetV3` + `SE` `wood3d` LR |
| **`5f`** | `v15_pure` | `+0.7496` (`P=0.855,R=0.846`) | `+0.1502` | `+0.6427` (`P=0.780,R=0.896`) | `+0.5142` | Multi-scale `mv2d_tls4_ms` + `LR_c19b_mv4` |
| **`5f`** | `v16_pure` | `+0.7517` (`P=0.854,R=0.850`) | `+0.1502` | `+0.6551` (`P=0.809,R=0.875`) | `+0.5190` | Top-masked `1D+2D+3D` upper-crown handoff + `Tree 226` centerline fix |
| **`5f`** | **`v17_pure`** | **`+0.7548`** (`P=0.855,R=0.853`) | **`+0.1502`** | **`+0.6609`** (`P=0.813,R=0.876`) | **`+0.5220`** (`P(>v16)=0.908`) | `z_attach` 3D/2D/1D branch-ray models (`attach3d_tm`, `mv2d_tls6_att`, `cnn1d_att_tm`) + width-matched fusion + `dz` sub-cm refinement |
| **`grp`** | `v11_pure` | `+0.7100` | `+0.1509` | `+0.6162` | `+0.4924` | Unseen `FI` plot / `SE` site / `16`-plot `NO` LOPO |
| **`grp`** | `v14_pure` | `+0.7468` | `+0.1509` | `+0.6416` | `+0.5131` | Strict Unseen-Group CV |
| **`grp`** | `v15_pure` | `+0.7497` (`P=0.856,R=0.845`) | `+0.1509` | `+0.6422` (`P=0.781,R=0.902`) | `+0.5143` | Paired bootstrap vs `v14_pure` `FI P=0.984` |
| **`grp`** | `v16_pure` | `+0.7507` (`P=0.855,R=0.847`) | `+0.1509` | `+0.6495` (`P=0.794,R=0.894`) | `+0.5170` | `2,852` test whorls (`FI 1454, SE 697, NO 701`) |
| **`grp`** | **`v17_pure`** | **`+0.7559`** (`P=0.857,R=0.852`) | **`+0.1509`** | **`+0.6546`** (`P=0.803,R=0.886`) | **`+0.5205`** (`P(>v16)=0.902`) | `2,843` test whorls (`FI 1457, SE 685, NO 701`); `FI P(>v16)=0.916`; `Tree 226` strictly on Track A (`37` whorls, `Z=[11.779..24.228]`) |

### Stem Diameter Profile (`stem_v14` vs `stem_v13`, Dual-CV RMSE in meters)
| Split | Version | Overall RMSE | MAE | FI | SE | NO | `rmse_testmix` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **5-Fold Tree-CV** | `stem_v13` | `0.00938` | `0.00642` | `0.00850` | **`0.00513`** | `0.01257` | `0.00894` |
| **5-Fold Tree-CV** | **`stem_v14`** | **`0.00936`** | **`0.00639`** | **`0.00850`** | `0.00514` | **`0.01251`** | **`0.00893`** |
| **Unseen-Group CV** | `stem_v13` | `0.00918` | `0.00629` | `0.00875` | **`0.00540`** | `0.01131` | `0.00889` |
| **Unseen-Group CV** | **`stem_v14`** | **`0.00915`** | **`0.00626`** | **`0.00875`** | `0.00540` | **`0.01123`** | **`0.00887`** |

* **`v17_pure` + `stem_v14` highlights:**
  1. **3D Branch-Ray Bark-Attachment Back-Projection (`z_attach`):** Orients each woody voxel's principal PCA eigenvector radially outward and projects outer-branch segments back onto the stem surface (`z_attach = z - clip(vz_out / max(vr_out, 0.35), -1.25, 1.25) * dr`), alongside inner-bark stub bump channels (`dr in [-0.04, 0.10]`), boosting `<= 3 cm` GT peak SNR by `2.4x–6.6x` on slanted-branch `FI` trees.
  2. **FI-Unstarved 0%-Intensity 3D/2D/1D Suite:** Eliminates `v16`'s `se_weight=0.75` FI batch starvation (`se_weight=0.28..0.30`), removes FI Z-scale blur (`f=1.0`), sharpens Gaussians (`sigma_fi=0.022`, `sigma_se=0.020`), and adds dual prob + sub-cm `dz_hat` heads in [whorl_attach3d.py](src/whorl_attach3d.py) (`Solo FI F1=0.8257 / LOPO=0.8241`, `P=0.835`) and [whorl_mv2d_v6.py](src/whorl_mv2d_v6.py) (`Solo FI F1=0.8347 / LOPO=0.8306`, `P=0.839`).
  3. **NO Upper-Crown Stem Polish ([stem_v14.py](src/stem_v14.py)):** Refines the `NO` upper-crown Kozak tip taper to `(0.76, 0.95, 0.75)` over `w_hom=0.25`, cutting `NO Z[28, 36)` RMSE/bias from `0.0104 / +6.7 mm -> 0.0080 / +2.7 mm` (`5f`) and `0.0100 / +5.9 mm -> 0.0079 / +2.4 mm` (`grp`), while preserving `Tree 226` (`D(1.3) = 0.3261 m`) and alignment drift (`FI +0.09 mm`, `SE -1.83 mm`).

## New `v17_pure` Modules (`src/`)

* **Feature Extractors:** [prep_attach3d.py](src/prep_attach3d.py) (`cache_attach3d` + compact `preds/attach_prof_{train,test}.npz`), [prep_mv2d_v4.py](src/prep_mv2d_v4.py)
* **Whorls:** [whorl_attach3d.py](src/whorl_attach3d.py), [whorl_mv2d_v6.py](src/whorl_mv2d_v6.py), [whorl_1d_v17.py](src/whorl_1d_v17.py), [tls_v17.py](src/tls_v17.py), [build_v17.py](src/build_v17.py), [eval_v17_board.py](src/eval_v17_board.py)
* **Stem:** [stem_v14.py](src/stem_v14.py)

## Reproduction (`v17_pure` + `stem_v14` Pipeline)

```powershell
.\.venv\Scripts\python.exe src\prep_attach3d.py
.\.venv\Scripts\python.exe src\whorl_attach3d.py cv --split 5f --save-test --tag attach3d_tm --epochs 50 --seeds 3 --se-weight 0.28 --sigma-fi 0.022 --sigma-se 0.020
.\.venv\Scripts\python.exe src\whorl_attach3d.py cv --split grp --tag attach3d_tm --epochs 50 --seeds 3 --se-weight 0.28 --sigma-fi 0.022 --sigma-se 0.020
.\.venv\Scripts\python.exe src\prep_mv2d_v4.py
.\.venv\Scripts\python.exe src\whorl_mv2d_v6.py cv --split 5f --save-test --tag mv2d_tls6_att --epochs 50 --seeds 3 --se-weight 0.28 --sigma-fi 0.022 --sigma-se 0.020
.\.venv\Scripts\python.exe src\whorl_mv2d_v6.py cv --split grp --tag mv2d_tls6_att --epochs 50 --seeds 3 --se-weight 0.28 --sigma-fi 0.022 --sigma-se 0.020
.\.venv\Scripts\python.exe src\whorl_1d_v17.py cv --split 5f --save-test --tag cnn1d_att_tm --epochs 50 --se-weight 0.30 --sigma-fi 0.022 --sigma-se 0.020
.\.venv\Scripts\python.exe src\whorl_1d_v17.py cv --split grp --tag cnn1d_att_tm --epochs 50 --se-weight 0.30 --sigma-fi 0.022 --sigma-se 0.020
.\.venv\Scripts\python.exe src\tls_v17.py
.\.venv\Scripts\python.exe src\build_v17.py
.\.venv\Scripts\python.exe src\stem_v14.py v14 v17_pure
.\.venv\Scripts\python.exe src\eval_v17_board.py
.\.venv\Scripts\python.exe src\verify_sub.py submissions\sub_v17_pure.zip
```
