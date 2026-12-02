# FOR-wood Whorl Detection & Stem Profile Estimation (`v18_pure`)

End-to-end 1D/2D/3D cylindrical, multi-view, branch-ray attachment, and geodesic point-set neural/tabular ensemble for whorl detection and physics-guided stem taper estimation from terrestrial/UAV tree point clouds (`.laz`), 100% pure FOR-wood weights and intensity-free across all new components.

## Live Codabench Leaderboard & Candidate `v18_pure`

| Version | Submission | Board Skill | Skill FI | Skill NO | Skill SE | Precision | Recall | MAE | Stem RMSE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v4_clean` | `sub_v4_pipe.zip` | `0.442` | — | — | — | — | — | — | `0.014` |
| `v10_pure` | `ID 1063426` ([sub_v10_pure.zip](submissions/sub_v10_pure.zip)) | `0.465` | `0.717` | **`0.106`** | `0.573` | `0.761` | `0.822` | `0.016` | `0.014` |
| `v11_pure` | `ID 1064074` ([sub_v11_pure.zip](submissions/sub_v11_pure.zip)) | `0.469` | `0.720` | **`0.106`** | `0.581` | `0.760` | `0.826` | `0.016` | `0.014` |
| `v14_pure` | `ID 1071990` ([sub_v14_pure.zip](submissions/sub_v14_pure.zip)) | `0.473` (`#3`) | `0.724` | **`0.106`** | `0.589` | `0.761` | `0.830` | `0.016` | `0.014` |
| `v15_pure` | `ID 1074260` ([sub_v15_pure.zip](submissions/sub_v15_pure.zip)) | `0.474` (`#1`) | `0.723` | **`0.106`** | `0.594` | `0.761` | `0.831` | `0.016` | `0.014` |
| `v16_pure` | `ID 1074946` ([sub_v16_pure.zip](submissions/sub_v16_pure.zip)) | `0.489` (`#2`) | `0.744` | **`0.106`** | **`0.618`** | `0.776` | **`0.836`** | **`0.016`** | **`0.011`** |
| `v17_pure` | `ID 1075467` ([sub_v17_pure.zip](submissions/sub_v17_pure.zip)) | `0.489` (`#1`) | **`0.746`** | **`0.106`** | `0.617` | **`0.779`** | `0.835` | **`0.016`** | **`0.011`** |
| `v17_ext` | *Local ext (`v17 FI + v16 SE + NO`)* | **`0.490`** | — | — | — | — | — | — | — |
| **`v18_pure`** | ***Ready*** ([sub_v18_pure.zip](submissions/sub_v18_pure.zip)) | *Dual-CV `5f +0.5225 / grp +0.5228` (`grp +0.0024` vs `v17_pure`, `P=0.987`)* | — | — | — | — | — | — | — |

## Verified Dual-CV Performance (`5-Fold Tree-CV` & `Unseen-Group LOPO/LOSO`)

### Whorl Detection (`src/eval_v18_board.py`, inclusive `5 cm`, continuous `0.001 m` Z)
| Split | Version | Skill FI | Skill NO | Skill SE | Mean Board Skill | Key Components |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`5f`** | `v11_pure` | `+0.7091` | `+0.1502` | `+0.6242` | `+0.4945` | `fi_v10` + `se_v8` + `no_v10_pure:gauss4` |
| **`5f`** | `v14_pure` | `+0.7465` | `+0.1502` | `+0.6386` | `+0.5118` | `Cyl3DNet` + `MV2DNetV3` + `SE` `wood3d` LR |
| **`5f`** | `v15_pure` | `+0.7496` (`P=0.855,R=0.846`) | `+0.1502` | `+0.6427` (`P=0.780,R=0.896`) | `+0.5142` | Multi-scale `mv2d_tls4_ms` + `LR_c19b_mv4` |
| **`5f`** | `v16_pure` | `+0.7517` (`P=0.854,R=0.850`) | `+0.1502` | `+0.6551` (`P=0.809,R=0.875`) | `+0.5190` | Top-masked `1D+2D+3D` upper-crown handoff + `Tree 226` centerline fix |
| **`5f`** | `v17_pure` | `+0.7548` (`P=0.855,R=0.853`) | `+0.1502` | `+0.6609` (`P=0.813,R=0.876`) | `+0.5220` (`P(>v16)=0.908`) | `z_attach` 3D/2D/1D branch-ray models (`attach3d_tm`, `mv2d_tls6_att`, `cnn1d_att_tm`) + width-matched fusion |
| **`5f`** | `v17_ext` | `+0.7548` (`P=0.855,R=0.853`) | `+0.1502` | `+0.6551` (`P=0.809,R=0.875`) | `+0.5200` | `v17 FI` + `v16 SE` + `v10_pure NO` |
| **`5f`** | **`v18_pure`** | **`+0.7561`** (`P=0.855,R=0.854`) | **`+0.1502`** | **`+0.6611`** (`P=0.812,R=0.877`) | **`+0.5225`** (`P(>v17_pure)=0.784, P(>v17_ext)=0.886`) | Geodesic `PointSet3D` + `Attach3D` + `MV2D` + `1D` + `Logit-LR/LGB` Stage-2 (`FI`) & `geo3` upper-crown handoff (`SE`) |
| **`grp`** | `v11_pure` | `+0.7100` | `+0.1509` | `+0.6162` | `+0.4924` | Unseen `FI` plot / `SE` site / `16`-plot `NO` LOPO |
| **`grp`** | `v14_pure` | `+0.7468` | `+0.1509` | `+0.6416` | `+0.5131` | Strict Unseen-Group CV |
| **`grp`** | `v15_pure` | `+0.7497` (`P=0.856,R=0.845`) | `+0.1509` | `+0.6422` (`P=0.781,R=0.902`) | `+0.5143` | Paired bootstrap vs `v14_pure` `FI P=0.984` |
| **`grp`** | `v16_pure` | `+0.7507` (`P=0.855,R=0.847`) | `+0.1509` | `+0.6495` (`P=0.794,R=0.894`) | `+0.5170` | `2,852` test whorls (`FI 1454, SE 697, NO 701`) |
| **`grp`** | `v17_pure` | `+0.7559` (`P=0.857,R=0.852`) | `+0.1509` | `+0.6546` (`P=0.803,R=0.886`) | `+0.5205` (`P(>v16)=0.902`) | `2,843` test whorls (`FI 1457, SE 685, NO 701`) |
| **`grp`** | `v17_ext` | `+0.7559` (`P=0.857,R=0.852`) | `+0.1509` | `+0.6495` (`P=0.794,R=0.894`) | `+0.5188` | `2,855` test whorls (`FI 1457, SE 697, NO 701`) |
| **`grp`** | **`v18_pure`** | **`+0.7596`** (`P=0.856,R=0.856`) | **`+0.1509`** | **`+0.6578`** (`P=0.804,R=0.888`) | **`+0.5228`** (`P(>v17_pure)=0.987, P(>v17_ext)=0.963`) | `2,889` test whorls (`FI 1493, SE 695, NO 701`); `FI P(>v17)=0.949`; `Tree 226` strictly on Track A (`38` whorls, `Z=[11.778..27.035]`) |

### Stem Diameter Profile (`stem_v15` vs `stem_v14` & `stem_v13`, Dual-CV RMSE in meters)
| Split | Version | Overall RMSE | MAE | FI | SE | NO | `rmse_testmix` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **5-Fold Tree-CV** | `stem_v13` | `0.00938` | `0.00642` | `0.00850` | **`0.00513`** | `0.01257` | `0.00894` |
| **5-Fold Tree-CV** | `stem_v14` | `0.00936` | `0.00639` | `0.00850` | `0.00514` | **`0.01251`** | `0.00893` |
| **5-Fold Tree-CV** | **`stem_v15`** | **`0.00936`** (`0.009358`) | **`0.00639`** (`0.006385`) | **`0.00849`** | **`0.00513`** | **`0.01251`** | **`0.00893`** (`0.008926`) |
| **Unseen-Group CV** | `stem_v13` | `0.00918` | `0.00629` | `0.00875` | `0.00540` | `0.01131` | `0.00889` |
| **Unseen-Group CV** | `stem_v14` | `0.00915` | `0.00626` | `0.00875` | `0.00540` | **`0.01123`** | `0.00887` |
| **Unseen-Group CV** | **`stem_v15`** | **`0.00915`** (`0.009151`) | **`0.00626`** (`0.006260`) | **`0.00875`** | **`0.00540`** (`0.005395`) | **`0.01123`** | **`0.00887`** (`0.008868`) |

* **`v18_pure` + `stem_v15` highlights:**
  1. **3D Voxel-Graph Geodesic Neighbor-Trunk Pruning & `geo_prof_v18` ([prep_geo_v18.py](src/prep_geo_v18.py)):** Breaks lower-bole ground bridges (`z < 0.50*H`) while keeping `>99.9%` target upper crowns, exporting geodesic-pruned 3D point-set, cylindrical, multi-view tensors and permanent 24-col `preds/geo_prof_v18_{train,test}.npz` (LCB `cum_opp_up`, `z_rel_lcb`, `opp_ratio_max`, `pruned_frac_z`, `mean_detour_z`, `upper_norm_wood`).
  2. **True-3D Point-Set + Geodesic-Pruned `Attach3D` & `MV2D` ([whorl_pointset3d.py](src/whorl_pointset3d.py), [whorl_attach3d_v2.py](src/whorl_attach3d_v2.py), [whorl_mv2d_v7.py](src/whorl_mv2d_v7.py), [whorl_1d_v18.py](src/whorl_1d_v18.py)):** Trains continuous 12-feature point-set attention (`pset3d_se`: FI `5f=+0.7043 / GRP=+0.6982`, SE `5f=+0.5967 / GRP=+0.5605`; `pset3d_fi`: FI `5f=+0.6821 / GRP=+0.6920`), geodesic `Cyl3DWoodSetNet` (`attach3d_geo_fi`: FI `5f=+0.7116 / GRP=+0.7123`), and clean pure-2D `MV2DAttachNet` on geodesic-pruned views (`mv2d_geo_fi`: FI `GRP=+0.7271`, SE `LOSO=+0.5889` — `#1` unseen-group solo score on both FI and SE).
  3. **Logit-Space + Clipped-LGB Stage-2 (FI) & Cross-Species Upper-Crown Handoff (SE) ([tls_v18.py](src/tls_v18.py)):** FI `B_LogitLGB_C0.02_w65_a0.65` (`dist_m=0.12`, `Tree 226` routed strictly to Track A with `38` whorls) lifts unseen-plot FI LOPO to `+0.7596 (+0.0037 vs v17_pure)` and `hiR` (`0.693 -> 0.716`); SE `hyb_v17raw_geo3_a0.00_zc0.86_wu1.00` adds `geo3` (`0.40*mvg_fi + 0.30*attg_fi + 0.30*ps3_se`) upper-crown handoff over un-encoded `v17_raw_se`, lifting unseen-site SE LOSO to `+0.6578 (+0.0033 vs v17_pure)` and restoring `Site north` LOSO (`0.8980 -> 0.9044`, `695` test whorls, `west_008 >16=4`, `edge_006 >8.8=3`).
  4. **Honest NO 3D Exploration & Strict Dual-CV Gate ([whorl_no3d_v18.py](src/whorl_no3d_v18.py), [no_v18.py](src/no_v18.py)):** Domain-adapted 3D NO backbones (`pset3d_no` LOPO AUC `0.6739`, `attach3d_no` LOPO AUC `0.6780`) + `no_geoprof_v18` GBDT (`AUC 0.7040 / 0.7025`) lifted continuous in-crown ranking AUC (`0.7116 -> 0.7164`), but no candidate beat `v10_pure:gauss4` (`z0=1.4, s=0.11, tau=0.20`) under the discrete blind-comb threshold on Dual-CV (`+0.1502 / +0.1509`), so `no_v18.py` cleanly preserved the `701` `v10_pure` test whorls.
  5. **Gated Stem Polish & Exhaustive Audit ([stem_v15.py](src/stem_v15.py), [audit_v18.py](src/audit_v18.py)):** Re-evaluating `v18_pure` whorl heatmaps strictly beat `stem_v14` on both `5f` (`0.009358` vs `0.009363`) and `grp` (`0.009151` vs `0.009152`), passing alignment drift (`FI +0.08 mm`, `SE -1.84 mm`), 64/64 `.laz` Z-bound & monotonicity, and 0%-intensity audits.

## New `v18_pure` Modules (`src/`)

* **Feature Extraction:** [prep_geo_v18.py](src/prep_geo_v18.py) (temporary `cache_pset_v18` / `cache_cyl_v18` / `cache_mv_v18` cleaned after training; permanent `preds/geo_prof_v18_{train,test}.npz`)
* **Whorls (TLS & NO):** [whorl_pointset3d.py](src/whorl_pointset3d.py), [whorl_attach3d_v2.py](src/whorl_attach3d_v2.py), [whorl_mv2d_v7.py](src/whorl_mv2d_v7.py), [whorl_1d_v18.py](src/whorl_1d_v18.py), [whorl_no3d_v18.py](src/whorl_no3d_v18.py), [no_v18.py](src/no_v18.py), [tls_v18.py](src/tls_v18.py), [build_v18.py](src/build_v18.py), [eval_v18_board.py](src/eval_v18_board.py), [audit_v18.py](src/audit_v18.py)
* **Stem:** [stem_v15.py](src/stem_v15.py)

## Reproduction (`v18_pure` + `stem_v15` Pipeline)

```powershell
.\.venv\Scripts\python.exe src\prep_geo_v18.py
.\.venv\Scripts\python.exe src\whorl_pointset3d.py cv --split 5f --save-test --tag pset3d_fi --epochs 50 --seeds 3 --se-weight 0.24 --sigma-fi 0.022 --sigma-se 0.020 --upper-prob 0.25
.\.venv\Scripts\python.exe src\whorl_pointset3d.py cv --split grp --tag pset3d_fi --epochs 50 --seeds 3 --se-weight 0.24 --sigma-fi 0.022 --sigma-se 0.020 --upper-prob 0.25
.\.venv\Scripts\python.exe src\whorl_pointset3d.py cv --split 5f --save-test --tag pset3d_se --epochs 50 --seeds 3 --se-weight 0.65 --sigma-fi 0.020 --sigma-se 0.020 --upper-prob 0.35 --p-drop 0.08
.\.venv\Scripts\python.exe src\whorl_pointset3d.py cv --split grp --tag pset3d_se --epochs 50 --seeds 3 --se-weight 0.65 --sigma-fi 0.020 --sigma-se 0.020 --upper-prob 0.35 --p-drop 0.08
.\.venv\Scripts\python.exe src\whorl_attach3d_v2.py cv --split 5f --save-test --tag attach3d_geo_fi --epochs 50 --seeds 3 --se-weight 0.25 --sigma-fi 0.022 --sigma-se 0.020 --upper-prob 0.25
.\.venv\Scripts\python.exe src\whorl_attach3d_v2.py cv --split grp --tag attach3d_geo_fi --epochs 50 --seeds 3 --se-weight 0.25 --sigma-fi 0.022 --sigma-se 0.020 --upper-prob 0.25
.\.venv\Scripts\python.exe src\whorl_attach3d_v2.py cv --split 5f --save-test --tag attach3d_geo_se --epochs 50 --seeds 3 --se-weight 0.65 --sigma-fi 0.020 --sigma-se 0.020 --upper-prob 0.35
.\.venv\Scripts\python.exe src\whorl_attach3d_v2.py cv --split grp --tag attach3d_geo_se --epochs 50 --seeds 3 --se-weight 0.65 --sigma-fi 0.020 --sigma-se 0.020 --upper-prob 0.35
.\.venv\Scripts\python.exe src\whorl_mv2d_v7.py cv --split 5f --save-test --tag mv2d_geo_fi --epochs 50 --steps 25 --bs 8 --seeds 3 --seed0 10 --se-weight 0.25 --sigma-fi 0.022 --sigma-se 0.020 --upper-prob 0.25
.\.venv\Scripts\python.exe src\whorl_mv2d_v7.py cv --split grp --tag mv2d_geo_fi --epochs 50 --steps 25 --bs 8 --seeds 3 --seed0 10 --se-weight 0.25 --sigma-fi 0.022 --sigma-se 0.020 --upper-prob 0.25
.\.venv\Scripts\python.exe src\whorl_mv2d_v7.py cv --split 5f --save-test --tag mv2d_geo_se --epochs 50 --steps 25 --bs 8 --seeds 3 --seed0 10 --se-weight 0.65 --sigma-fi 0.020 --sigma-se 0.020 --upper-prob 0.35
.\.venv\Scripts\python.exe src\whorl_mv2d_v7.py cv --split grp --tag mv2d_geo_se --epochs 50 --steps 25 --bs 8 --seeds 3 --seed0 10 --se-weight 0.65 --sigma-fi 0.020 --sigma-se 0.020 --upper-prob 0.35
.\.venv\Scripts\python.exe src\whorl_1d_v18.py cv --split 5f --save-test --tag cnn1d_geo_v18 --epochs 50
.\.venv\Scripts\python.exe src\whorl_1d_v18.py cv --split grp --tag cnn1d_geo_v18 --epochs 50
.\.venv\Scripts\python.exe src\whorl_no3d_v18.py --mode all
.\.venv\Scripts\python.exe src\no_v18.py
.\.venv\Scripts\python.exe src\tls_v18.py
.\.venv\Scripts\python.exe src\build_v18.py
.\.venv\Scripts\python.exe src\eval_v18_board.py
.\.venv\Scripts\python.exe src\stem_v15.py v15 v18_pure
.\.venv\Scripts\python.exe src\audit_v18.py
```
