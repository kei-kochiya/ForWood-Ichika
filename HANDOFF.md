# Agent Handoff — FOR-wood Whorl Detection & Stem Profile Estimation (`v17_pure`)

**Date:** 2026-11-30  
**Workspace:** `e:\coda` (`5.857 GB` on disk; temp caches `cache_attach3d/` & `cache_mv2d_v4/` deleted)  
**Python env:** `e:\coda\.venv\Scripts\python.exe` *(PyTorch 2.11.0+cu128 on RTX 5070)*  
**Private GitHub Repo:** `https://github.com/kei-kochiya/for-wood-v5` (branch `main`)

---

## 1. Competition & Submission Status

* **Live #1 Codabench Leaderboard (`v16_pure`, 2026-11-30 09:38 UTC):**
  * **#1 (`ichika_hoshino`, `ID 1074946`, `SEMaximizer` = [submissions/sub_v16_pure.zip](submissions/sub_v16_pure.zip)):** Skill **`0.489`** (`FI 0.744 | NO 0.106 (#1) | SE 0.618 (#1) | P 0.776 (#1) | R 0.836 | MAE 0.016 | Stem RMSE 0.011 (#1)`).
  * **#2 (`ichika_hoshino`, `ID 1074260`, `v15_pure`):** Skill **`0.474`** (`FI 0.723 | NO 0.106 | SE 0.594 | P 0.761 | R 0.831 | MAE 0.016 | Stem RMSE 0.014`).
  * **#3 (`mjhossain`, `ID 1072586`, `Forest_Profile_4`):** Skill **`0.474`** (`FI 0.716 | NO 0.090 | SE 0.616 | P 0.757 | R 0.830 | MAE 0.016 | Stem RMSE 0.012`).
  * **#4 (`kazim_raza`, `ID 1073410`, `WoodSet3D`):** Skill **`0.464`** (`FI 0.754 | NO 0.084 | SE 0.553 | P 0.767 | R 0.858 | MAE 0.016 | Stem RMSE 0.012`).
* **Latest Verified Candidate Submission (`v17_pure`, [submissions/sub_v17_pure.zip](submissions/sub_v17_pure.zip), `96,025` bytes, 100% pure FOR-wood weights & 0% `.laz` intensity across all `v17` modules):**
  * **Dual-CV Whorls (`src/eval_v17_board.py`, inclusive `5 cm` continuous `0.001 m` Z):**
    * **`5f`:** **`Board +0.5220 | FI +0.7548 (P 0.855, R 0.853) | SE +0.6609 (P 0.813, R 0.876) | NO +0.1502`** — 2000-rep paired bootstrap vs `v16_pure` (`+0.5190`): **`d = +0.0030 [-0.0013, +0.0075], P(>0)=0.908`** (`FI` **`+0.0032, P=0.796`**, `SE` **`+0.0059, P=0.846`**); vs `v15_pure` (`+0.5142`): **`d = +0.0078, P=0.959`**; vs `v14_pure`: **`d = +0.0102 [+0.0010, +0.0187], P=0.986`** (`FI P=0.987`, `SE P=0.957`); vs `v11_pure`: **`P=1.000`**.
    * **`grp` (`FI` LOPO / `SE` LOSO / `NO` 16-plot LOPO):** **`Board +0.5205 | FI +0.7559 (P 0.857, R 0.852) | SE +0.6546 (P 0.803, R 0.886) | NO +0.1509`** — vs `v16_pure` (`+0.5170`): **`d = +0.0034 [-0.0018, +0.0084], P(>0)=0.902`** (`FI` **`+0.0053, P=0.916`**, `SE` **`+0.0048, P=0.767`**); vs `v15_pure` (`+0.5143`): **`d = +0.0062, P=0.947`**; vs `v14_pure`: **`d = +0.0074, P=0.973`** (`FI P=0.979`).
  * **Dual-CV Stem (`src/stem_v14.py` vs verified `stem_v13`):**
    * **5-fold Tree-CV (`mode='interp'`):** `rmse 0.00936` (vs `v13 0.00938`), `mae 0.00639`, `FI 0.00850`, `SE 0.00514` (vs `0.00513`), **`NO 0.01251`** (vs `0.01257`), **`rmse_testmix 0.00893`** (vs `0.00894`).
    * **Unseen-Group CV (`mode='interp'`):** `rmse 0.00915` (vs `v13 0.00918`), `mae 0.00626`, `FI 0.00875`, `SE 0.00540`, **`NO 0.01123`** (vs `0.01131`), **`rmse_testmix 0.00887`** (vs `0.00889`).
    * **NO Tall Upper-Crown Fix (`Z[28, 36)`):** `5f` RMSE **`0.0104 -> 0.0080`** / bias **`+6.7 mm -> +2.7 mm`**; `grp` RMSE **`0.0100 -> 0.0079`** / bias **`+5.9 mm -> +2.4 mm`**.
    * Alignment drift vs `cyl4 env_c` (`z <= H`): `FI +0.00009 m` (`+0.09 mm`), `SE -0.00183 m` (`-1.83 mm`).
  * **`submissions/sub_v17_pure.zip` Audit Summary (`96,025` bytes):**
    * Passed `src/verify_sub.py` and full `64/64` test `.laz` Z-coverage, monotonicity, positive diameter & zero-NaN checks: `2,843` whorls (`FI 1457, SE 685, NO 701`) and `16,557` `stem_v14` rows across `64/64` test trees.
    * **Test `Tree 226` protection verified:** `D(1.3) = 0.3261 m`; Track A whorls: `37` (`Z=[11.779..24.228]`, `0` false lower-trunk detections).
    * **Test `SE` upper-crown verified:** `west_008` `66` whorls (`3 > 16.0 m`, `max 19.004 m`); `edge_006` `45` whorls (`2 > 8.8 m`, `max 10.466 m`).
    * **NO Tall Test Trees (`stem_v14` gentle tip taper):** `plot11_tree16 D(28) = 0.078 m`, `plot21_tree2 D(28) = 0.038 m`, `plot23_tree10 D(28) = 0.020 m`.

---

## 2. Exact `v17_pure` Upgrades & Dual-CV Verification

### Front 1 — 3D Branch-Ray Bark-Attachment Back-Projection (`src/prep_attach3d.py`, `src/prep_mv2d_v4.py`)
* Oriented each woody voxel's (`2.2 cm`, `KNN=16`) principal PCA eigenvector radially outward (`sgn = +1 if dot >= 0 else -1`), projecting branch rays back onto bark surface height `z_attach = z - clip(vz_out / max(vr_out, 0.35), -1.25, 1.25) * dr` (`dr = r - 0.5*c50`), alongside signed slope (`signed_slope`) and near-bark collar protrusion (`bark_bump_dr`, `dr in [-0.04, 0.10]`).
* Verified `156/156` train + `57/57` test finite tensors; boosted `<= 3 cm` GT peak SNR on slanted-branch `FI` train trees (`Train 104: +0.829 -> +2.826`, `Train 129: +1.016 -> +2.435`, `Train 215: +0.470 -> +1.321`, `Train 301: +0.055 -> +0.365`).
* Saved permanent compact 18-col profile cache `preds/attach_prof_{train,test}.npz` and deleted temporary `cache_attach3d/` & `cache_mv2d_v4/` after training.

### Front 2 — FI-Unstarved 0%-Intensity 3D/2D/1D Neural Suite & Dual-CV Stage-2 (`src/whorl_attach3d.py`, `src/whorl_mv2d_v6.py`, `src/whorl_1d_v17.py`, `src/tls_v17.py`, `src/build_v17.py`)
* Fixed `v16`'s `75%` SE batch domination (`se_weight=0.28..0.30`), removed FI Z-scale blur (`f=1.0`), sharpened Gaussian targets (`sigma_fi=0.022`, `sigma_se=0.020`), added Masked Soft-Dice (`0.15`), and added sub-cm `dz_hat` (`[-0.06, +0.06] m`) offset heads in 3D/2D networks:
  * `whorl_attach3d.py` (`attach3d_tm`): continuous NMS `FI 5f=+0.7111 (F1=0.8257 P=0.835 R=0.822)`, `GRP=+0.7093 (F1=0.8241)`, `SE 5f=+0.6091 (F1=0.8140)`, `GRP=+0.5510 (F1=0.7908)`.
  * `whorl_mv2d_v6.py` (`mv2d_tls6_att`): continuous NMS `FI 5f=+0.7259 (F1=0.8347 P=0.839 R=0.835)`, `GRP=+0.7200 (F1=0.8306)`, `SE 5f=+0.6077 (F1=0.8133)`, `GRP=+0.5823 (F1=0.8054)`.
  * `whorl_1d_v17.py` (`cnn1d_att_tm`): continuous NMS `FI 5f=+0.6611 (F1=0.7956)`, `GRP=+0.6594 (F1=0.7939)`.
* `tls_v17.py` added `sigma=1.2` Gaussian width-matching for combining narrow-`sigma` `v17` maps with `v14`/`v16` + Dual-CV sub-cm `dz` sweep:
  * **FI Adopted:** `TrackB hyb_v14_att3_s12_a0.25_zc0.80_wu0.95_dz0.75` (`thr=0.325, dist_m=0.12, alpha_dz=0.75`), `5f=+0.7548 (+0.0031)` | `LOPO=+0.7559 (+0.0052)` (`1457` whorls, `Tree 226` strictly routed to Track A `A_LR_a0.50_dz0.75`).
  * **SE Adopted:** `TrackB hyb_v16_tmA_a0.30_zc0.78_wu0.90` (`thr=0.35, dist_m=0.06, alpha_dz=0.0`), `5f=+0.6609 (+0.0058)` | `LOSO=+0.6546 (+0.0051)` (`685` whorls).
  * **NO:** Preserved verified `v10_pure:gauss4` (`701` whorls).

### Front 3 — Targeted Stem Polish (`src/stem_v14.py`)
* Consumes `v17_pure` whorl heatmaps, sets `n_jobs=1` on cached fold estimators prior to single-tree test inference (~40s test pass vs ~6 min in `v13`), and expands NO Kozak upper-crown tip taper sweep -> selected `(0.76, 0.95, 0.75)` (`w_hom=0.25`, `w_hub=0.00`).
* Beat `stem_v13` on BOTH `5f` (`0.00938 -> 0.00936`) and `grp` (`0.00918 -> 0.00915`), cutting `NO Z[28,36)` positive bias `+6.7 -> +2.7 mm` (`5f`) and `+5.9 -> +2.4 mm` (`grp`).

---

## 3. Reproduction Commands (`v17_pure`, PowerShell)

```powershell
# 1. Extract 0%-intensity 3D branch-ray attachment & 7-channel MV2D-V4 caches
.\.venv\Scripts\python.exe src\prep_attach3d.py
.\.venv\Scripts\python.exe src\prep_mv2d_v4.py

# 2. Train Dual-CV WoodSet3D-Attach, MV2D-V6-Attach, and 1D Attach models (delete heavy caches after step)
.\.venv\Scripts\python.exe src\whorl_attach3d.py cv --split 5f --save-test --tag attach3d_tm --epochs 50 --seeds 3 --se-weight 0.28 --sigma-fi 0.022 --sigma-se 0.020
.\.venv\Scripts\python.exe src\whorl_attach3d.py cv --split grp --tag attach3d_tm --epochs 50 --seeds 3 --se-weight 0.28 --sigma-fi 0.022 --sigma-se 0.020
.\.venv\Scripts\python.exe src\whorl_mv2d_v6.py cv --split 5f --save-test --tag mv2d_tls6_att --epochs 50 --seeds 3 --se-weight 0.28 --sigma-fi 0.022 --sigma-se 0.020
.\.venv\Scripts\python.exe src\whorl_mv2d_v6.py cv --split grp --tag mv2d_tls6_att --epochs 50 --seeds 3 --se-weight 0.28 --sigma-fi 0.022 --sigma-se 0.020
.\.venv\Scripts\python.exe src\whorl_1d_v17.py cv --split 5f --save-test --tag cnn1d_att_tm --epochs 50 --se-weight 0.30 --sigma-fi 0.022 --sigma-se 0.020
.\.venv\Scripts\python.exe src\whorl_1d_v17.py cv --split grp --tag cnn1d_att_tm --epochs 50 --se-weight 0.30 --sigma-fi 0.022 --sigma-se 0.020

# 3. Dual-CV Stage-2 whorl fusion, canonical assembly, stem polish & verification
.\.venv\Scripts\python.exe src\tls_v17.py
.\.venv\Scripts\python.exe src\build_v17.py
.\.venv\Scripts\python.exe src\stem_v14.py v14 v17_pure
.\.venv\Scripts\python.exe src\eval_v17_board.py
.\.venv\Scripts\python.exe src\verify_sub.py submissions\sub_v17_pure.zip
```
