# Agent Handoff — FOR-wood Whorl Detection & Stem Profile Estimation (`v15_pure`)

**Date:** 2026-11-29  
**Workspace:** `e:\coda` (`5.794 GB` on disk; temp caches `cache_cyl3d/` & `cache_mv2d_v3/` deleted)  
**Python env:** `e:\coda\.venv\Scripts\python.exe` *(PyTorch 2.11.0+cu128 on RTX 5070)*  
**Private GitHub Repo:** `https://github.com/kei-kochiya/for-wood-v5` (branch `main`)

---

## 1. Competition & Submission Status

* **New Candidate Submission Verified ([submissions/sub_v15_pure.zip](submissions/sub_v15_pure.zip), `96,151` bytes, 100% pure FOR-wood weights & 0% `.laz` intensity in new modules):**
  * **Dual-CV Whorls (`src/eval_v15_board.py`, inclusive `5 cm` continuous `0.001 m` Z):**
    * **`5f`:** **`Board +0.5142 | FI +0.7496 (P 0.855, R 0.846) | SE +0.6427 (P 0.780, R 0.896) | NO +0.1502`** — 2000-rep paired bootstrap vs `v14_pure` (`+0.5118`): **`d = +0.0024 [-0.0001, +0.0055], P(>0)=0.961`** (`FI` **`+0.0031 [+0.0006, +0.0057], P=0.993`**, `SE` **`+0.0041 [-0.0029, +0.0134], P=0.823`**); vs `v11_pure` (`+0.4945`): **`d = +0.0199 [+0.0081, +0.0346], P=1.000`**.
    * **`grp` (`FI` LOPO / `SE` LOSO / `NO` 16-plot LOPO):** **`Board +0.5143 | FI +0.7497 (P 0.856, R 0.845) | SE +0.6422 (P 0.781, R 0.902) | NO +0.1509`** — vs `v14_pure` (`+0.5131`): **`d = +0.0012 [-0.0007, +0.0034], P=0.879`** (`FI` **`+0.0029 [+0.0002, +0.0056], P=0.984`**); vs `v11_pure` (`+0.4924`): **`d = +0.0222 [+0.0101, +0.0379], P=1.000`**.
  * **Dual-CV Stem (`src/stem_v12.py` vs reconstructed `stem_v11`, evaluated on `v15_pure` whorls):**
    * **5-fold Tree-CV (`mode='interp'`):** `rmse 0.00942` (vs `v11 0.00943`), `mae 0.00645`, `FI 0.00852` (vs `0.00854`), `SE 0.00517` (vs `0.00520`), `NO 0.01264`, **`rmse_testmix 0.00897`** (vs `0.00899`).
    * **Unseen-Group CV (`mode='interp'`):** `rmse 0.00928` (vs `v11 0.00930`), `mae 0.00633`, `FI 0.00883` (vs `0.00886`), `SE 0.00548` (vs `0.00548`), `NO 0.01147`, **`rmse_testmix 0.00898`** (vs `0.00900`).
    * Alignment drift vs `cyl4 env_c` (`z <= H`): `FI +0.00005 m` (`+0.05 mm`), `SE -0.00181 m` (`-1.81 mm`), with `0.5 m` linear tip taper `D(H) -> 0.005 m` above `H`.
  * **`submissions/sub_v15_pure.zip` Verification Summary (`96,151` bytes):**
    * Passed `src/verify_sub.py` and full `64/64` test `.laz` bounds, monotonicity, positive diameter & zero-NaN checks: `2,864` whorls (`FI 1438, SE 725, NO 701`) and `16,557` `stem_v12` rows across `64/64` test trees.
* **Live Leaderboard Snapshot (as of 2026-11-28):**
  * **#1 (`mjhossain`, `ID 1071258`, `ForestProfile`):** Skill **`0.473`** (`FI 0.715 | NO 0.088 | SE 0.616 | P 0.757 | R 0.829 | MAE 0.016 | Stem RMSE 0.012`).
  * **#2 (`ichika_hoshino`, `ID 1071990`, `SEMaximizer` = `submissions/sub_v14_pure.zip`):** Skill **`0.473`** (`FI 0.724 | NO 0.106 | SE 0.589 | P 0.761 | R 0.830 | MAE 0.016 | Stem RMSE 0.014`).
  * **#3 (`ichika_hoshino`, `ID 1064074`, `SEMaximizer` = `submissions/sub_v11_pure.zip`):** Skill **`0.469`** (`FI 0.720 | NO 0.106 | SE 0.581 | P 0.760 | R 0.826 | MAE 0.016 | Stem RMSE 0.014`).
  * **#4 (`kazim_raza`, `ID 1071116`, `WoodSet3D`):** Skill **`0.463`** (`FI 0.754 | NO 0.084 | SE 0.552 | P 0.766 | R 0.858 | MAE 0.016 | Stem RMSE 0.012`).

---

## 2. Exact `v15_pure` Upgrades & Dual-CV Verification

### A. Multi-Scale `MV2DNetV4` (`src/whorl_mv2d_v4.py`, `mv2d_tls4_ms`)
* Per-species Z-scale jitter (`SE: 0.60..1.20x`, `FI: 0.85..1.15x`) with consistent scaling of height-positional channels and Gaussian target width, `30%` upper-half crop bias (`z >= 0.45*H`), `se_weight=0.75`, `5-fold` bagged test predictions (`2325.5s`), and paired Unseen-Group CV (`2613.4s`):
  * **`5f`:** Solo `FI F1=0.8203 (P=0.835, R=0.811)`, `SE F1=0.7848 (P=0.767, R=0.810)`.
  * **`grp`:** Solo `FI F1=0.8126 (P=0.831, R=0.801)`, `SE F1=0.7813 (P=0.763, R=0.808)`.

### B. Multi-Modal 5mm+3D Patch Refiner & Continuous NMS (`src/prep_patches_v15.py`, `src/patch_refiner_v15.py`)
* Extracted `v14`-anchored candidates (`166.06 MB` across `train_5f`, `train_grp`, `test`, `156` train / `57` test TLS trees, `0%` intensity): `5 mm` 2D `(9, 65, 18)` + continuous 3D point-sets `(256, 8)` around `stem_cyl_v4` centerlines + `12`-channel 1D context `[v14, v5, g2, mv4, mv3, c3t, c3s, 5 wood3d]` + `32` shift-safe scalars (`zr_bot = min(z/H, 0.70)`).
* `CoordSoftArgmaxLocNet` (`L=65` CoordConv + 3D bin scatter-max-pool) validated clean sub-bin Z stability (`best_beta=0.00`), while continuous `0.001 m` greedy NMS + `LR_c19b_mv4` residual (`alpha=0.10` FI, `alpha=0.00` SE) beat `fi_v14` and `se_v14` on BOTH CV splits:
  * **`FI` (`LR_c19b_mv4_a0.10_b0.00`, `(0.35, 0.12 m)`, `1,438` whorls):** `5f +0.7496` (vs `+0.7465`), `LOPO +0.7497` (vs `+0.7468`).
  * **`SE` (`Loc_h14_only_a0.00_b0.00`, `(0.25, 0.06 m)`, `725` whorls):** `5f +0.6427` (vs `+0.6386`), `LOSO +0.6422` (vs `+0.6416`); `west_008`: `72` whorls `Z=[2.591..16.174]`.
* **Phase 3 `NO` Gate (`src/no_v15.py`):** Swept 4 LOPO-clean heatmap blends (`mv2d_no1`, `meta_LGB_v11`, CPU-refitted `no_lgb5_v2 + no_hgb5_v2`) across `gauss3..6` and `std_fcomb`/`fine_ss`/`snap_fcomb`/`adap_fcomb`; none cleared `+0.003` over `v10_pure:gauss4` (`5f +0.1502`, `16-plot LOPO +0.1484`), so `NO` cleanly preserves `v10_pure:gauss4` (`701` whorls).

### C. Structure-Tensor Calipers & Neural Stem Fusion (`src/stem_tracker_v5.py`, `src/stem_nn_v4.py`, `src/stem_v12.py`)
* `stem_tracker_v5.py` computes intensity-free `2.5 cm` PCA bark masks, 18-angle sway-invariant calipers (`d_cal_min`, `d_cal_p15`, `d_cal_med`), and `c50_w3d`/`env_w3d` (`SE Z[15,20)` `env_w3d=0.0098 (+0.0045)` bracketing `c4_env=0.0134 (-0.0050)`).
* `stem_nn_v4.py` trained `StemCurveNet-v4` (`FI 5f 0.01022 / grp 0.01105`, `SE 5f 0.00805 / grp 0.00965`) and `StemCurveNet-NO` (`5f 0.01756, LOPO 0.01800`).
* `stem_v12.py` adopted `w_fi=(0.75, 0.25, 0.0)`, `w_se=(0.15, 0.10)`, `nn={'FI': ('nn4', 0.12), 'SE': ('nn3', 0.08)}`, `no_w=(0.0, 0.0, 0.0)`, `use_tip=True` (`0.5 m` linear taper `D(H) -> 0.005 m` above `H`):
  * **`5f`:** `0.00942` (`FI 0.00852`, `SE 0.00517`, `NO 0.01264`, `mix 0.00897`) vs `v11 0.00943` (`mix 0.00899`).
  * **`grp`:** `0.00928` (`FI 0.00883`, `SE 0.00548`, `NO 0.01147`, `mix 0.00898`) vs `v11 0.00930` (`mix 0.00900`).

---

## 3. Reproduction Commands (`v15_pure`, PowerShell)

```powershell
# 1. Phase 1: Multi-scale MV2DNetV4
.\.venv\Scripts\python.exe src\prep_mv2d_v3.py all
.\.venv\Scripts\python.exe src\whorl_mv2d_v4.py cv --split 5f --save-test --tag mv2d_tls4_ms
.\.venv\Scripts\python.exe src\whorl_mv2d_v4.py cv --split grp --tag mv2d_tls4_ms

# 2. Phase 2 & 3: NO Dual-CV Gate + Multi-Modal 5mm+3D Patches & Continuous NMS Refiner
.\.venv\Scripts\python.exe src\no_v15.py
.\.venv\Scripts\python.exe src\prep_patches_v15.py
.\.venv\Scripts\python.exe src\patch_refiner_v15.py
.\.venv\Scripts\python.exe src\build_v15.py

# 3. Phase 4 & 5: Stem v5 Calipers, StemCurveNet-v4/NO, Stem v12, Board Bootstrap & Package
.\.venv\Scripts\python.exe src\stem_tracker_v5.py all
.\.venv\Scripts\python.exe src\stem_nn_v4.py
.\.venv\Scripts\python.exe src\stem_v12.py v12 v15_pure
.\.venv\Scripts\python.exe src\eval_v15_board.py
.\.venv\Scripts\python.exe src\verify_sub.py submissions\sub_v15_pure.zip
```
