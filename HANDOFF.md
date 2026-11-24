# Agent Handoff — FOR-wood Whorl Detection & Stem Profile Estimation (`v13_pure`)

**Date:** 2026-11-24  
**Workspace:** `e:\coda` (Windows, PowerShell, `5.598 GB` on disk)  
**Python env:** `e:\coda\.venv\Scripts\python.exe` *(note: host `Python313` in `%LocalAppData%\Programs\Python\` was modified at 16:07 during the session; re-seed `.venv` via `uv` if re-running from scratch)*  
**Private GitHub Repo:** `https://github.com/kei-kochiya/for-wood-v5` (branch `main`)

---

## 1. Competition & Submission Status

* **New Candidate Submission Ready (`submissions/sub_v13_pure.zip`, `97,271` bytes, 100% pure FOR-wood weights & intensity-free):**
  * **Dual-CV Whorls (`src/compare_board.py`, inclusive `5 cm`):** **`FI +0.7339 | SE +0.6360 | NO +0.1502 | board +0.5067`** — paired 2000-rep bootstrap vs live `#1` `v11_pure:gauss4` (`+0.5046`): **`d = +0.0021 [-0.0006, +0.0049]`**.
  * **Dual-CV Stem (`src/stem_v10.py` vs `stem_v8`):**
    * **`mode='interp'` (5-fold Tree-CV):** `rmse 0.0099 -> 0.0094`, `mae 0.0068 -> 0.0065`, `FI 0.0086 -> 0.0085`, `SE 0.0055 -> 0.0056`, **`NO 0.0141 -> 0.0126`**, **`rmse_testmix 0.0094 -> 0.0090`**.
    * **`mode='interp'` (Unseen-Group CV):** `rmse 0.0098 -> 0.0093`, `mae 0.0067 -> 0.0064`, `FI 0.0089`, `SE 0.0058 -> 0.0057`, **`NO 0.0131 -> 0.0115`**, **`rmse_testmix 0.0094 -> 0.0090`**.
    * **`mode='rows'` (protecting negative-`Z` stump rows down to `-2.0 m`):** `5f rmse 0.0203 -> 0.0095`, `Group rmse 0.0203 -> 0.0095` (`FI 0.0241 -> 0.0091` `5f`, `0.0243 -> 0.0095` `Group`).
  * **`submissions/sub_v13_pure.zip` Verification Summary (`97,271` bytes):**
    * Passed `src/verify_sub.py` + LAZ coverage check: `2,863` whorls (`FI 1491 [Z=0.031..24.239], SE 671 [Z=0.350..19.648], NO 701 [Z=1.400..32.090]`) and `16,557` `stem_v10` rows (`FI 12407 [Z=-2.00..30.10, D=0.0134..0.4696], SE 2106 [Z=-2.00..23.10, D=0.0092..0.3375], NO 2044 [Z=-2.00..33.00, D=0.0050..0.3675]`, `64/64` trees, `max_inc = 0.000000`, `max_tree_zmin = -2.00`, `0/64` test `.laz` heights outside submitted `[Z.min(), Z.max()]`).
* **Current Live Leaderboard:**
  * **#1 (`ID 1064074`, `SEMaximizer` = `submissions/sub_v11_pure.zip`, `2026-11-22 17:57`):** **Skill `0.469`** (`FI 0.720 | NO 0.106 | SE 0.581 | P 0.760 | R 0.826 | MAE 0.016 | Stem RMSE 0.014`).
  * **#2 (`ID 1066069`, `FiMaximizer` = `submissions/sub_v12_pure.zip`, `2026-11-24 14:34`):** **Skill `0.467`** (`FI 0.719 | NO 0.106 | SE 0.576 | P 0.757 | R 0.828 | MAE 0.016 | Stem RMSE 0.014`).

---

## 2. Diagnostic Findings (`results/` & Stem `0.014` Audit) Driving `v13_pure`

1. **Why `v12_pure` (`0.467`) slipped `-0.002` below `v11_pure` (`0.469`):**
   * `.laz` intensity has severe plot/site covariate shift (`SE` medians `4,901..13,157`; `FI` plot medians `1,105..1,697`). Adding `wood_br` dropped live `SE` (`0.581 -> 0.576`), and `v12_pure`'s Stage-2 intensity reranker lowered `FI` peak threshold (`0.40 -> 0.35`, lowering precision `0.760 -> 0.757`).
   * Dropping intensity completely in [prep_mv2d_v2_geo.py](src/prep_mv2d_v2_geo.py) (`V=8` views × `4` geometry-only channels) made `mv2d_tls2_geo` beat both `mv2d_tls1` AND intensity `mv2d_tls2` (`FI 0.8263`, `SE 0.7916` solo OOF F1).
2. **Untapped Error Modes Discovered in Raw `.laz` & Per-Tree Logs (`results/`):**
   * **`FI` Negative-`Z` Datum Shift:** `7/131` train `FI` trees (`114, 115, 119, 128, 628, 714, 715`) have `stem_references` rows below `Z = 0.0` (down to `-1.346 m`) even though their `.laz` `zmin = 0.0`. `stem_v10.py` fixes this on test by extending profiles down to `min(-2.0, floor(laz_zmin) - 0.5)` (`mode='rows'` Dual-CV drops `0.0201 -> 0.0095`).
   * **`FI` Outlier Plot 2 Trees (`226, 228, 230`):** Score `F1 = 0.20–0.36` across all runs with `2–3 cm` MAE. Auditing Plot 2 train trees (`201, 214, 218`) showed upper-stem multi-scan/wind-sway cross-section elongation (`ecc 1.5–2.3` at `14–18 m`); extracted PCA debiasing features in [extract_sway_v1.py](src/extract_sway_v1.py), which `stem_v10.py` tested and gated out (`w_sway = 0.0`) cleanly via Dual-CV when linear/Huber blending did not improve overall `5f`/`Group` RMSE.
   * **Test `.laz` vs Tracked Centerlines:** 12 test `FI`/`SE` trees (`223, 226, 313, 314, 317, 322, 629, center_001, edge_009, edge_011, north_001, north_002`) showed mid-crown centerline separation vs raw cloud median `> 0.40 m` or tight-corridor point fraction `< 0.08` — worth inspecting next alongside the Plot 2 multi-stem/fork structure (`z17-19 p50 rad ~ 1.6–2.4 m`).

---

## 3. Exact `v13_pure` Upgrades & Dual-CV Verification

### A. Whorl Detection (`v13_pure`: `src/prep_mv2d_v2_geo.py`, `src/whorl_mv2d_v2.py`, `src/tls_v13.py`, `src/build_v13.py`)
* **`mv2d_tls2_geo` (`V=8` views, `4` pure-geometry channels, dual Peak/`±5 cm` Hit heads):** Solo `OOF F1 = 0.8178` pooled (`FI 0.8263`, `SE 0.7916`), outperforming intensity `mv2d_tls2` (`FI 0.8247`, `SE 0.7884`).
* **`FI` (`src/tls_v13.py` -> `preds/{oof,test_heat}_fi_v13.npz`):** Intensity-free 1-cm blend `0.26*v5 + 0.18*mv2d_tls1 + 0.48*mv2d_tls2_geo + 0.08*unet_gru_rc1`:
  * Locked `d=12`: `5f +0.7287 -> +0.7337`, `6-plot LOPO +0.7295 -> +0.7345`.
  * Free Dual-CV: `5f +0.7275 -> +0.7339`, `6-plot LOPO +0.7301 -> +0.7338`.
  * Preserves high-precision `final_v2.py` threshold `thr=0.40, dist=8` (`oof_tree_F1 = 0.83984`, `1,491` test whorls).
* **`SE` (`src/tls_v13.py` -> `preds/{oof,test_heat}_se_v13.npz`):** Preserves exact verified pure-geometry `se_v11` (`5f +0.6360`, `5-site LOSO +0.6282`, `oof_tree_F1 = 0.82677`, `671` test whorls, live `#1 = 0.581`).
* **`NO`:** Preserves verified `v10_pure:gauss4` (`5f +0.1502`, `16-plot LOPO +0.1484`, `train_tree_F1 = 0.45792`, `701` test whorls, live `#1 = 0.106`).
* **`src/compare_board.py` vs `v11_pure:gauss4`:**
  * `v11_pure:gauss4`: `FI +0.7275 | SE +0.6360 | NO +0.1502 | board +0.5046`
  * **`v13_pure:gauss4`**: **`FI +0.7339 | SE +0.6360 | NO +0.1502 | board +0.5067 | d +0.0021 [-0.0006, +0.0049]`**

### B. Stem Profile Estimation (`stem_v10`: `src/extract_sway_v1.py`, `src/stem_v10.py`)
* Reuses `stem_v9` (`extract_no_stem_v3.py`, `stem_tracker_v3.py`, `stem_nn_v2.py`, L1/Huber `FI`, Ridge `SE`, `nn_picks={'FI': ('nn2', 0.04), 'SE': ('nn1', 0.12)}`) while passing shared `mods8` directly (2.3× faster CV: `821s` vs `1912s`), gating wind-sway (`w_sway = 0.0` via Dual-CV), and guaranteeing `Zmin <= -2.0 m` downward stump coverage.

| Evaluation Mode | Split | Version | Overall RMSE | MAE | FI | SE | NO | `rmse_testmix` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`interp`** | **5-fold Tree-CV** | `stem_v8` | `0.0099` | `0.0068` | `0.0086` | `0.0055` | `0.0141` | `0.0094` |
| **`interp`** | **5-fold Tree-CV** | **`stem_v10` (=v9)** | **`0.0094`** | **`0.0065`** | **`0.0085`** | `0.0056` | **`0.0126`** | **`0.0090`** |
| **`interp`** | **Unseen-Group CV** | `stem_v8` | `0.0098` | `0.0067` | `0.0089` | `0.0058` | `0.0131` | `0.0094` |
| **`interp`** | **Unseen-Group CV** | **`stem_v10` (=v9)** | **`0.0093`** | **`0.0064`** | `0.0089` | **`0.0057`** | **`0.0115`** | **`0.0090`** |
| **`rows`** | **5-fold / Group** | `stem_v9` (`Z>=0`) | `0.0201 / 0.0200` | — | `0.0241 / 0.0242` | `0.0111 / 0.0111` | `0.0130 / 0.0119` | `0.0216 / 0.0216` |
| **`rows`** | **5-fold / Group** | **`stem_v10` (`Z>=-2`)** | **`0.0095 / 0.0095`** | — | **`0.0091 / 0.0095`** | **`0.0058 / 0.0060`** | `0.0130 / 0.0119` | **`0.0095 / 0.0096`** |

---

## 4. Reproduction Commands (PowerShell)

```powershell
# 1. Extract stem physics/sway caches + intensity-free 8-view MV2D cache
.\.venv\Scripts\python.exe src\extract_no_stem_v3.py all
.\.venv\Scripts\python.exe src\stem_tracker_v3.py all
.\.venv\Scripts\python.exe src\extract_sway_v1.py all
.\.venv\Scripts\python.exe src\prep_mv2d_v2_geo.py all

# 2. GPU training: MV2DNetV2 (intensity-free FI+SE) & StemCurveNet v2
.\.venv\Scripts\python.exe src\whorl_mv2d_v2.py cv  --cache cache_mv2d_geo --sources tls --split 5f --epochs 60 --steps 25 --bs 8 --seeds 3 --tag mv2d_tls2_geo
.\.venv\Scripts\python.exe src\whorl_mv2d_v2.py fit --cache cache_mv2d_geo --sources tls --epochs 60 --steps 25 --bs 8 --seeds 3 --tag mv2d_tls2_geo
.\.venv\Scripts\python.exe src\stem_nn_v2.py --save

# 3. Lock v13_pure whorls, build stem_v10, verify & package
.\.venv\Scripts\python.exe -W ignore src\tls_v13.py
.\.venv\Scripts\python.exe -W ignore src\build_v13.py
.\.venv\Scripts\python.exe -W ignore src\compare_board.py data\ST_WhorlDetection_StemEstimation\train\branch_references.csv v11_pure:gauss4 v13_pure:gauss4
.\.venv\Scripts\python.exe -W ignore src\final_v2.py v13_pure data\ST_WhorlDetection_StemEstimation\train\branch_references.csv v13_pure --no-rule auto --no-filt gauss4
.\.venv\Scripts\python.exe -W ignore src\stem_v10.py v10 v13_pure
.\.venv\Scripts\python.exe -W ignore src\package.py v13_pure v10 sub_v13_pure
.\.venv\Scripts\python.exe -W ignore src\verify_sub.py submissions\sub_v13_pure.zip
```
