# ForWood-Ichika — FOR-wood Whorl Detection & Stem Profile Estimation (`v18_pure` / `IDEKA`)

End-to-end 1D/2D/3D cylindrical, multi-view, branch-ray attachment, and geodesic point-set neural/tabular ensemble for whorl detection and physics-guided stem taper estimation from terrestrial/UAV tree point clouds (`.laz`). Trained strictly on FOR-wood data (zero external/pretrained checkpoints, zero container runtime dependencies, and 0% `.laz` intensity access across all `v16`–`v18` modules).

The codebase is consolidated into `26` self-contained modules under [`src/`](src/) (`<= 1,656` lines each) orchestrated by [`src/rebuild.py`](src/rebuild.py).

## Codabench Benchmark Results (`IDEKA` — Final Rank `#8`, `#1` at Submission on 2026-12-02)

| Version | Submission | Board Skill | Skill FI | Skill NO | Skill SE | Precision | Recall | MAE | Stem RMSE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v4_clean` | `sub_v4_pipe.zip` | `0.442` | — | — | — | — | — | — | `0.014` |
| `v10_pure` | `ID 1063426` (`sub_v10_pure.zip`) | `0.465` | `0.717` | **`0.106`** | `0.573` | `0.761` | `0.822` | `0.016` | `0.014` |
| `v11_pure` | `ID 1064074` (`sub_v11_pure.zip`) | `0.469` | `0.720` | **`0.106`** | `0.581` | `0.760` | `0.826` | `0.016` | `0.014` |
| `v14_pure` | `ID 1071990` (`sub_v14_pure.zip`) | `0.473` | `0.724` | **`0.106`** | `0.589` | `0.761` | `0.830` | `0.016` | `0.014` |
| `v15_pure` | `ID 1074260` (`sub_v15_pure.zip`) | `0.474` | `0.723` | **`0.106`** | `0.594` | `0.761` | `0.831` | `0.016` | `0.014` |
| `v16_pure` | `ID 1074946` (`sub_v16_pure.zip`) | `0.489` | `0.744` | **`0.106`** | `0.618` | `0.776` | `0.836` | **`0.016`** | **`0.011`** |
| `v17_pure` | `ID 1075467` (`sub_v17_pure.zip`) | `0.489` | `0.746` | **`0.106`** | `0.617` | `0.779` | `0.835` | **`0.016`** | **`0.011`** |
| `v17_ext` | `ID 1075486` (`FiMaximizer`, `sub_v17_ext.zip`) | `0.490` | `0.746` | **`0.106`** | `0.618` | `0.778` | `0.836` | **`0.016`** | **`0.011`** |
| **`v18_pure` (Final)** | **`ID 1079770` (`IDEKA`, `sub_v18_pure.zip`)** | **`0.493`** | **`0.755`** | **`0.106`** | **`0.619`** | **`0.781`** | **`0.842`** | **`0.016`** | **`0.011`** |

## Verified Dual-CV Performance (`5-Fold Tree-CV` & `Unseen-Group LOPO/LOSO`)

### Whorl Detection (`python src/rebuild.py --mode eval_audit --eval`, inclusive `5 cm`, continuous `0.001 m` Z)

| Split | Version | Skill FI | Skill NO | Skill SE | Mean Board Skill | Key Components |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`5f`** | `v11_pure` | `+0.7091` (`P=0.838,R=0.815`) | `+0.1502` (`P=0.354,R=0.653`) | `+0.6242` (`P=0.800,R=0.855`) | `+0.4945` | `fi_v10` + `se_v8` + `no_v10_pure:gauss4` |
| **`5f`** | `v14_pure` | `+0.7465` (`P=0.852,R=0.846`) | `+0.1502` | `+0.6386` (`P=0.779,R=0.894`) | `+0.5118` | `Cyl3DNet` + `MV2DNetV3` + `SE` `wood3d` LR |
| **`5f`** | `v15_pure` | `+0.7496` (`P=0.855,R=0.846`) | `+0.1502` | `+0.6427` (`P=0.780,R=0.896`) | `+0.5142` | Multi-scale `mv2d_tls4_ms` + `LR_c19b_mv4` |
| **`5f`** | `v16_pure` | `+0.7517` (`P=0.854,R=0.850`) | `+0.1502` | `+0.6551` (`P=0.809,R=0.875`) | `+0.5190` | Top-masked `1D+2D+3D` upper-crown handoff + `Tree 226` centerline fix |
| **`5f`** | `v17_pure` | `+0.7548` (`P=0.855,R=0.853`) | `+0.1502` | `+0.6609` (`P=0.813,R=0.876`) | `+0.5220` | `z_attach` 3D/2D/1D branch-ray models (`attach3d_tm`, `mv2d_tls6_att`, `cnn1d_att_tm`) + width-matched fusion |
| **`5f`** | `v17_ext` | `+0.7548` (`P=0.855,R=0.853`) | `+0.1502` | `+0.6551` (`P=0.809,R=0.875`) | `+0.5200` | `v17 FI` + `v16 SE` + `v10_pure NO` |
| **`5f`** | **`v18_pure`** | **`+0.7561`** (`P=0.855,R=0.854`) | **`+0.1502`** (`P=0.354,R=0.653`) | **`+0.6611`** (`P=0.812,R=0.877`) | **`+0.5225`** (`P(>v17_pure)=0.7835`, `P(>v17_ext)=0.8860`) | Geodesic `PointSet3D` + `Attach3D` + `MV2D` + `1D` + `Logit-LR/LGB` Stage-2 (`FI`) & `geo3` upper-crown handoff (`SE`) |
| **`grp`** | `v11_pure` | `+0.7100` (`P=0.839,R=0.815`) | `+0.1509` (`P=0.354,R=0.653`) | `+0.6162` (`P=0.800,R=0.855`) | `+0.4924` | Unseen `FI` plot / `SE` site / `16`-plot `NO` LOPO |
| **`grp`** | `v14_pure` | `+0.7468` (`P=0.855,R=0.843`) | `+0.1509` | `+0.6416` (`P=0.783,R=0.899`) | `+0.5131` | Strict Unseen-Group CV |
| **`grp`** | `v15_pure` | `+0.7497` (`P=0.856,R=0.845`) | `+0.1509` | `+0.6422` (`P=0.781,R=0.902`) | `+0.5143` | Continuous-`z_ref` `v15` refiner |
| **`grp`** | `v16_pure` | `+0.7507` (`P=0.855,R=0.847`) | `+0.1509` | `+0.6495` (`P=0.794,R=0.894`) | `+0.5170` | `2,852` test whorls (`FI 1454, SE 697, NO 701`) |
| **`grp`** | `v17_pure` | `+0.7559` (`P=0.857,R=0.852`) | `+0.1509` | `+0.6546` (`P=0.803,R=0.886`) | `+0.5205` | `2,843` test whorls (`FI 1457, SE 685, NO 701`) |
| **`grp`** | `v17_ext` | `+0.7559` (`P=0.857,R=0.852`) | `+0.1509` | `+0.6495` (`P=0.794,R=0.894`) | `+0.5188` | `2,855` test whorls (`FI 1457, SE 697, NO 701`) |
| **`grp`** | **`v18_pure`** | **`+0.7596`** (`P=0.856,R=0.856`) | **`+0.1509`** (`P=0.354,R=0.653`) | **`+0.6578`** (`P=0.804,R=0.888`) | **`+0.5228`** (`P(>v17_pure)=0.9870`, `P(>v17_ext)=0.9625`) | `2,889` test whorls (`FI 1493, SE 695, NO 701`); `FI P(>v17)=0.949`; `Tree 226` strictly on Track A (`38` whorls, `Z=[11.778..27.035]`) |

### Stem Diameter Profile (`stem_v15` vs `stem_v14` & `stem_v13`, Dual-CV RMSE in meters)

| Split | Version | Overall RMSE | MAE | FI | SE | NO | `rmse_testmix` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **5-Fold Tree-CV** | `stem_v13` | `0.00938` | `0.00642` | `0.00850` | **`0.00513`** | `0.01257` | `0.00894` |
| **5-Fold Tree-CV** | `stem_v14` | `0.00936` | `0.00639` | `0.00850` | `0.00514` | **`0.01251`** | `0.00893` |
| **5-Fold Tree-CV** | **`stem_v15`** | **`0.00936`** (`0.009358`) | **`0.00639`** (`0.006385`) | **`0.00849`** | **`0.00513`** | **`0.01251`** | **`0.00893`** (`0.008926`) |
| **Unseen-Group CV** | `stem_v13` | `0.00918` | `0.00629` | `0.00875` | `0.00540` | `0.01131` | `0.00889` |
| **Unseen-Group CV** | `stem_v14` | `0.00915` | `0.00626` | `0.00875` | `0.00540` | **`0.01123`** | `0.00887` |
| **Unseen-Group CV** | **`stem_v15`** | **`0.00915`** (`0.009151`) | **`0.00626`** (`0.006260`) | **`0.00875`** | **`0.00540`** (`0.005395`) | **`0.01123`** | **`0.00887`** (`0.008868`) |

## Key `v18_pure` + `stem_v15` Architecture Highlights

1. **3D Voxel-Graph Geodesic Neighbor-Trunk Pruning (`prep_geo_v18.py`):** Breaks lower-bole ground bridges (`z < 0.50*H`) while keeping `>99.9%` of target upper crowns, exporting temporary 3D point-set, cylindrical, and multi-view tensors plus permanent 24-col `preds/geo_prof_v18_{train,test}.npz` (`cum_opp_up`, `z_rel_lcb`, `opp_ratio_max`, `pruned_frac_z`, `mean_detour_z`, `upper_norm_wood`).
2. **True-3D Point-Set + Geodesic `Attach3D`, `MV2D`, and `1D` Backbones (`train_pset3d.py`, `train_attach3d.py`, `train_mv2d_v5_v7.py`, `train_whorl_1d_tls.py`):** Continuous 12-feature point-set attention (`pset3d_fi`, `pset3d_se`), geodesic `Cyl3DWoodSetNet` (`attach3d_geo_fi`, `attach3d_geo_se`), clean 2D `MV2DAttachNet` on geodesic-pruned views (`mv2d_geo_fi`, `mv2d_geo_se`), and `cnn1d_geo_v18`.
3. **Logit-Space + Clipped-LGB Stage-2 (`FI`) & Cross-Species Upper-Crown Handoff (`SE`) (`tls_v18.py`):** FI `B_LogitLGB_C0.02_w65_a0.65` (`dist_m=0.12`, `Tree 226` routed strictly to Track A with `38` whorls) lifts unseen-plot FI LOPO to `+0.7596` (`+0.0037` vs `v17_pure`); SE `hyb_v17raw_geo3_a0.00_zc0.86_wu1.00` adds `geo3` (`0.40*mvg_fi + 0.30*attg_fi + 0.30*ps3_se`) upper-crown handoff over `v17_raw_se`, lifting unseen-site SE LOSO to `+0.6578` (`695` test whorls).
4. **Honest NO 3D Exploration & Strict Dual-CV Gate (`train_pset3d.py --stage no3d18`, `no_v15_v18.py --stage v18`):** Domain-adapted 3D NO backbones (`pset3d_no`, `attach3d_no`) + `no_geoprof_v18` raised continuous in-crown ranking AUC (`0.7116 -> 0.7164`) without beating `v10_pure:gauss4` (`z0=1.4, s=0.11, tau=0.20`) under the discrete blind-comb Dual-CV gate (`+0.1502 / +0.1509`), so `701` `v10_pure` NO test whorls are preserved cleanly.
5. **Gated Stem Polish (`stem_v14_v15.py --stage v15`):** Re-evaluating `v18_pure` whorl heatmaps improved Dual-CV RMSE over `stem_v14` on both `5f` (`0.009358` vs `0.009363`) and `grp` (`0.009151` vs `0.009152`), passing alignment drift (`FI +0.08 mm`, `SE -1.84 mm`), 64/64 `.laz` Z-bounds (`min <= min(-2.0, z_min)`, `max >= z_max`), monotonic non-increasing `D(Z)`, and 0% `v16`–`v18` `.laz` intensity audits.

## Reproducibility & Technical Notes

- **`.laz` Intensity Policy:** All `13` `v16`–`v18` consolidated modules (`prep_geo_v18.py`, `train_pset3d.py`, `train_attach3d.py`, `train_mv2d_v5_v7.py`, `train_whorl_1d_tls.py`, `train_cyl3d.py`, `no_v15_v18.py`, `tls_v16_v17.py`, `tls_v18.py`, `stem_v12_v13.py`, `stem_v14_v15.py`, `prep_mv_cyl.py`, `rebuild.py`) have **0% `.laz` intensity access** (verified automatically by `--audit`). Legacy pre-`v16` base cache builders and stem extractors (`prep_caches.py`, `stem_extract.py`, `stem_trackers.py`) retain `.laz` intensity reads.
- **Centerline Shift Routing (`v16_shifted_ids.json`):** During iterative development, `v16` detected a `2.90 m` centerline shift on test `Tree 226` relative to earlier pre-`v16` caches and recorded it in `preds/v16_shifted_ids.json` so `tls_v16`–`tls_v18` and `stem_v13`–`stem_v15` route `Tree 226` strictly to Track A / `nn5`. In a fresh full rebuild from raw `.laz`, `prep1`/`prep2`/`prep6` already run the upgraded `fit_stem_multi`, so `prep_caches.py --stage audit16` produces `{"shifted": []}` and all downstream code handles empty or missing `v16_shifted_ids.json` gracefully.
- **Legacy NO Tabular Suite:** `no_legacy_base.py --stage tabular all` generates both the `v1` (`no_lgb5`, `no_hgb5`, `no_et5`, `no_lr5`) and `v2` (`no_lgb5_v2`, `no_lgb4_v2`, `no_hgb5_v2`, `no_mlp5_v2`) OOF/test suites consumed by `v6`–`v18`.
- **Historical CLI Flags:** Commands for `v10`–`v18` match the original training runs (with an unused `--p-drop` documentation typo removed from `pset3d_se` because `train_pset3d.py` never defined that flag). Earliest `v4`–`v9` 1D base flags (`n1`, `n2`, `nrm2`, `gru1`, `d2rm`, `unet2`, `unet_attn1`, `cn_rm1`, `no_pure_ug1`, `no_box5_ug2`, `no_pure_cn1`, `no_ray_u1`) were reconstructed from `cv_*.json`, tag names, and module defaults.

## Repository Layout (`26` Consolidated Modules in `src/`)

| Module | Lines | `--stage` Choices | Role |
| :--- | :---: | :--- | :--- |
| [`rebuild.py`](src/rebuild.py) | `937` | — | Unified `stage2` / `full` (`149` steps) / `eval_audit` / `--build-only` CLI |
| [`core.py`](src/core.py) | `827` | `{final,blend,package,verify}` | Matching metric, folding, blending, zip verification & packaging |
| [`prep_caches.py`](src/prep_caches.py) | `874` | `{prep1,prep2,prep6,rc6,no,audit16,refresh16}` | Base 1D/radial/NO/TLS caches & centerline shift audit/refresh |
| [`prep_mv_cyl.py`](src/prep_mv_cyl.py) | `928` | `{mv1,mv2g,mv3,mv4,cyl3d,attach3d}` | Multi-view 2D, `Cyl3D`, and `Attach3D` tensor extractors |
| [`prep_geo_v18.py`](src/prep_geo_v18.py) | `713` | — | Geodesic voxel-graph pruning (`pset`/`cyl`/`mv` v18 + `geo_prof_v18`) |
| [`train_whorl_1d_base.py`](src/train_whorl_1d_base.py) | `931` | `{cnn,no}` | Base 1D CNN/GRU/UNet/Attn & NO 1D whorl trainers |
| [`train_whorl_1d_se.py`](src/train_whorl_1d_se.py) | `962` | `{v1,v2}` | SE-focused 1D/2cm whorl trainers |
| [`train_whorl_1d_tls.py`](src/train_whorl_1d_tls.py) | `667` | `{v16,v17,v18}` | Top-masked TLS 1D whorl trainers (`cnn1d_tls_tm`, `cnn1d_att_tm`, `cnn1d_geo_v18`) |
| [`train_mv2d_v1_v4.py`](src/train_mv2d_v1_v4.py) | `1375` | `{v1,v2,v3,v4}` | Multi-view 2D trainers (`mv2d_no1`, `mv2d_tls1..mv2d_tls4_ms`) |
| [`train_mv2d_v5_v7.py`](src/train_mv2d_v5_v7.py) | `823` | `{v5,v6,v7}` | Top-masked / geodesic MV2D + `dz` offset heads (`mv2d_tls5_tm`, `mv2d_tls6_att`, `mv2d_geo_*`) |
| [`train_cyl3d.py`](src/train_cyl3d.py) | `639` | `{v1,v2}` | 3D cylindrical ConvNet trainers (`cyl3d_tls1`, `cyl3d_se1`, `cyl3d_tls2_tm`) |
| [`train_attach3d.py`](src/train_attach3d.py) | `776` | `{v1,v2}` | 3D branch-attachment ConvNets (`attach3d_tm`, `attach3d_geo_fi`, `attach3d_geo_se`) |
| [`train_pset3d.py`](src/train_pset3d.py) | `884` | `{pset,no3d18}` | Continuous 3D point-set attention (`pset3d_*`, `no3d18` suite) |
| [`tls_patches.py`](src/tls_patches.py) | `601` | `{v10,v15}` | TLS peak-patch extractors (`v10` & continuous-`z_ref` `v15`) |
| [`tls_refiner.py`](src/tls_refiner.py) | `1331` | `{v10,v15}` | TLS patch refiner & continuous `0.001 m` NMS decoder (`tls_v15`) |
| [`tls_v10_v14.py`](src/tls_v10_v14.py) | `760` | `{v10,v11,v14}` | `v10`–`v14` Dual-CV TLS meta-learners |
| [`tls_v16_v17.py`](src/tls_v16_v17.py) | `1175` | `{v16,v17}` | `v16`–`v17` Track A/B TLS Stage-2 & continuous NMS |
| [`tls_v18.py`](src/tls_v18.py) | `885` | — | `v18` FI Logit-LGB Stage-2 & SE `geo3` upper-crown fusion |
| [`no_legacy_base.py`](src/no_legacy_base.py) | `950` | `{tabular,meta,v10,bv10,bv11}` | NO tabular `v1`/`v2`, meta-learner, and `no_v10_pure`/`no_v11_pure` builders |
| [`no_v15_v18.py`](src/no_v15_v18.py) | `585` | `{v15,v18}` | Dual-CV gated NO meta & decoder evaluators (`v15` & `v18`) |
| [`stem_extract.py`](src/stem_extract.py) | `1571` | `{sec1,sec2,c4,no3,sway}` | Multi-seed circle/RANSAC stem fitter, diameter evaluator & geometric extractors |
| [`stem_helpers.py`](src/stem_helpers.py) | `1521` | `{v11}` | Stem `v3`–`v11` Dual-CV helpers and `stem_v11` CLI |
| [`stem_trackers.py`](src/stem_trackers.py) | `1656` | `{v2,v3,v4,v5}` | Hybrid cylindrical bark trackers (`stem_cyl_v2..v5`) |
| [`stem_nn_all.py`](src/stem_nn_all.py) | `1106` | `{v1,v2,v3,v4,v5}` | 1D ResUNet `StemCurveNet` v1–v5 trainers |
| [`stem_v12_v13.py`](src/stem_v12_v13.py) | `1265` | `{v12,v13}` | Dual-CV stem models `stem_v12` & `stem_v13` |
| [`stem_v14_v15.py`](src/stem_v14_v15.py) | `955` | `{v14,v15}` | Gated NO-tip stem polish (`stem_v14`) & final `stem_v15` |

## Setup & Reproduction

1. **Environment** (tested on Windows 11, Python `3.13.13`, `torch 2.11.0+cu128`, NVIDIA RTX 5070 12 GB):
   ```powershell
   uv venv .venv
   uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu128
   uv pip install --python .venv\Scripts\python.exe -r requirements.txt
   ```
2. **Dataset:** Place the official FOR-wood dataset under:
   ```text
   data/ST_WhorlDetection_StemEstimation/
     train/
       branch_references.csv
       stem_references.csv
       laz/*.laz          (189 trees)
     test/
       laz/*.laz          (64 trees)
   ```
3. **Run via [`src/rebuild.py`](src/rebuild.py):**
   ```powershell
   # A. Rebuild Stage-2 (v15 -> v18 whorls + stem_v12..v15 -> submissions/sub_v18_pure.zip),
   #    then run Dual-CV board bootstrap eval and 64/64 LAZ audit (~3h 39m on CPU):
   #      no_v15 27.2m | stem_v12 21.4m | tls_v16 5.7m | stem_v13 38.5m | tls_v17 16.5m |
   #      stem_v14 39.0m | no_v18 13.0m | tls_v18 10.1m | stem_v15 46.1m
   .\.venv\Scripts\python.exe src\rebuild.py --mode stage2 --eval --audit

   # B. Inspect or run the complete 149-step raw-.laz -> zip pipeline:
   .\.venv\Scripts\python.exe src\rebuild.py --print-full-order
   .\.venv\Scripts\python.exe src\rebuild.py --mode full --eval --audit
   # Resume or retain multi-GB intermediate 2D/3D/patch caches:
   .\.venv\Scripts\python.exe src\rebuild.py --mode full --from-step tls_v18 --keep-temp-caches

   # C. Evaluation & audit only on existing artifacts:
   .\.venv\Scripts\python.exe src\rebuild.py --mode eval_audit --eval --audit
   ```

## Verified Isolated Reconstruction

Rebuilding Stage-2 from scratch inside an isolated sandbox (`python src/rebuild.py --mode stage2 --eval --audit`, `13,162.1 s`) with base caches/data linked read-only and zero pre-existing Stage-2 outputs reproduced [`submissions/sub_v18_pure.zip`](submissions/sub_v18_pure.zip) (`96,136` bytes) identically:
- `branch_references.csv`: `2,889 / 2,889` rows (`FI=1493, SE=695, NO=701`), `max(|dZ|) = 0.00e+00`, byte-for-byte identical CSV.
- `stem_references.csv`: `16,557 / 16,557` rows (`64/64` trees), `max(|dZ|) = 0.00e+00`, `max(|dD|) = 0.00e+00`, byte-for-byte identical CSV.
- `preds/v18_board_eval.json`: exact match across all `5f`, `grp`, and 2000-rep bootstrap fields.
- `--build-only` (`v8b`, `v10`, `v11`, `v14`, `v15`) and 1-tree raw-`.laz` prep smoke tests (`101` FI TLS, `plot11_tree6` NO UAV across `prep_caches`, `prep_mv_cyl`, and `prep_geo_v18`) also matched baselines with `maxdiff = 0.00e+00`.

## Archive Note

This repository (`https://github.com/kei-kochiya/ForWood-Ichika`) is the final archived Review-phase release for the FOR-wood benchmark submission **`IDEKA`** (`v18_pure` + `stem_v15`, Codabench `ID 1079770`, Board Skill `0.493`, Stem RMSE `0.011`, final benchmark phase rank `#8`). Local datasets, virtual environments, and intermediate caches have been cleared from the development machine; to reproduce from a fresh clone:

```powershell
git clone https://github.com/kei-kochiya/ForWood-Ichika.git
cd ForWood-Ichika
uv venv .venv
uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
# Place the FOR-wood dataset under data/ST_WhorlDetection_StemEstimation/{train,test}/
.\.venv\Scripts\python.exe src\rebuild.py --mode full --eval --audit
```
