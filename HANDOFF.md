# Agent Handoff — FOR-wood Whorl Detection & Stem Profile Estimation (`v9_pure`)

**Date:** 2026-11-22  
**Workspace:** `e:\coda` (Windows, PowerShell)  
**Python env:** `e:\coda\.venv\Scripts\python.exe`  
**Private GitHub Repo:** `https://github.com/kei-kochiya/for-wood-v5` (branch `main`)

---

## 1. Current Competition Status

* **Live `#1` submission on Codabench (`ID 1062991`, `NOMaximizer` = `submissions/sub_v9_pure.zip`, 100% pure FOR-wood weights):**
  * **Board Skill:** **`0.464`** (`#1`, `+0.006` over `#2` `0.458`)
  * **Skill FI:** **`0.717`** (`#1`)
  * **Skill NO:** **`0.103`** (`#1`)
  * **Skill SE:** **`0.573`** (`#1`)
  * **Precision / Recall:** **`0.760` / `0.824`** (`#1`)
  * **MAE / RMSE (Stem):** `0.016` / `0.014` (`stem_v6`)
* **Inclusive-`5 cm` scoring alignment (`src/score_v2.py`):**
  * Organizers clarified predictions **exactly `5.00 cm`** from a reference whorl always count as a match (`TOL + EPS`, `EPS = 1e-9` in `score_v2.py`).
* **Local Verified Submissions:**
  * `submissions/sub_v9_pure.zip` (`90,347` bytes, `2,844` whorls: `FI 1456, SE 659, NO 729`; `14,468` `stem_v6` rows) — **100% pure FOR-wood weights, live `#1` (`0.464`)**
  * `submissions/sub_v9_pfn.zip` (`90,474` bytes, `2,867` whorls: `FI 1456, SE 659, NO 752`; `14,468` `stem_v6` rows) — uses `no_tabpfn_stack` (requires TabPFN 3.5 disclosure if submitted)

---

## 2. Exact `v9_pure` Architecture & Verified Metrics

### A. Whorl Detection (`v9_pure`)
* **`FI` (`v5`, live `0.717`):** `0.18*n2 + 0.18*nrm2 + 0.18*gru1 + 0.18*d2rm + 0.18*unet2 + 0.10*unet_attn1^1.8` (`cache6` + `gru1`), decoded with `peaks(thr=0.30, dist=12, ext=0.0)` (`oof_tree_F1 = 0.8247`).
* **`SE` (`se_v8`, live `0.573`):** Stage-2 TLS-pooled (`131 FI + 25 SE`) `LogisticRegression(C=0.05, sw_SE=3.0)` candidate-peak reranker (`17` features, `z >= 0.35 m`, pure `1 cm` `v5` candidate positions, pure `alpha=1.0` sub-bin encoding, `src/patch_refiner.py`), decoded with `peaks(thr=0.35, dist=6, ext=0.0)` (`oof_tree_F1 = 0.8212`, 5f Skill `+0.6242`, 5-site LOSO `+0.6181`).
* **`NO` (`v9_pure:gauss4`, live `0.103`):** Dedicated `cache_no` pipeline (`src/prep_no.py`, `src/no_tabular.py`, `src/whorl_no.py`, `src/build_v9.py`) blending pure neural heatmaps (`0.50*v4_clean + 0.35*no_pure_ug1 + 0.15*no_box5_ug2`) + tabular models (`no_lgb5_v2, no_lgb4_v2, no_hgb5_v2, no_mlp5_v2, no_lgb5, no_hgb5, no_et5, no_lr5`), smoothed with `gauss4` (`--no-filt gauss4`) and decoded via `fcomb(start=1.4, spacing=0.11, tau=0.19)` (`train_tree_F1 = 0.4562`, nested 5f Skill `+0.1475`, 16-plot LOPO `+0.1482`).
* **Strict nested 5-fold CV (`src/compare_board.py`):**
  * `v8b_pure`: `FI +0.7091 | SE +0.6242 | NO +0.1343 | board +0.4892`
  * `v9_pure:gauss4`: `FI +0.7091 | SE +0.6242 | NO +0.1475 | board +0.4936 | d +0.0044 [-0.0015, +0.0096]`
  * `v9_pfn:mean11`: `FI +0.7091 | SE +0.6242 | NO +0.1495 | board +0.4943 | d +0.0051 [-0.0004, +0.0103]`

### B. Stem Profile Estimation (`stem_v6`)
* Built by `src/stem_v6.py` + `src/extract_fise_sec.py` -> `preds/stem_v6.csv` (`14,468` rows, `64/64` trees).
* 5-fold OOF RMSE: `overall 0.0111 | MAE 0.0074 | FI 0.0095 | SE 0.0056 | NO 0.0161 | rmse_testmix 0.0104`.

---

## 3. Proven Dead Ends — Do NOT Repeat
1. **`PatchLocNet` / `PatchClsNet` (`src/patch_refiner.py`):** 2D patch peak refinement (`beta=0.0` best on both `FI` and `SE`) and 2D patch classifier underperformed `v5`/`TLS-LR`.
2. **`TabPFN 3.5` on `SE` (`src/se_tabpfn.py`):** Scored lower than `pure_lr` on both 5f (`+0.6014` vs `+0.6179`) and LOSO (`+0.5944` vs `+0.6179`).
3. **`v7` `SE` live regressions & `v8` `FI` regression:** Keep `z >= 0.35 m`, pure `1 cm` candidate positions, `alpha = 1.0` sub-bin encoding on `SE`, and `dist = 12` on `FI`.
4. **`w3` / `-4 cm` droop in CNN front-end (`whorl_se.py`):** Hurt clear-bole `center_*` pine stubs; keep `w3` only in Stage-2 `TLS-LR`.
5. **Post-hoc `max11` on `NO` box-trained models, `phase_fcomb`, tooth snapping, `PredSemantic` on `SE`:** All degraded CV / live scores.
