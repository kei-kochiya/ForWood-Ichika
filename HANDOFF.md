# Agent Handoff — FOR-wood Whorl Detection & Stem Profile Estimation (`v16_pure`)

**Date:** 2026-11-30  
**Workspace:** `e:\coda` (`5.814 GB` on disk; temp caches `cache_cyl3d/` & `cache_mv2d_v3/` deleted)  
**Python env:** `e:\coda\.venv\Scripts\python.exe` *(PyTorch 2.11.0+cu128 on RTX 5070)*  
**Private GitHub Repo:** `https://github.com/kei-kochiya/for-wood-v5` (branch `main`)

---

## 1. Competition & Submission Status

* **Latest Verified Candidate Submission (`v16_pure`, [submissions/sub_v16_pure.zip](submissions/sub_v16_pure.zip), `96,111` bytes, 100% pure FOR-wood weights & 0% `.laz` intensity across all `v16` modules):**
  * **Dual-CV Whorls (`src/eval_v16_board.py`, inclusive `5 cm` continuous `0.001 m` Z):**
    * **`5f`:** **`Board +0.5190 | FI +0.7517 (P 0.854, R 0.850) | SE +0.6551 (P 0.809, R 0.875) | NO +0.1502`** — 2000-rep paired bootstrap vs `v15_pure` (`+0.5142`): **`d = +0.0048 [-0.0033, +0.0116], P(>0)=0.899`** (`FI` **`+0.0020 [-0.0005, +0.0047], P=0.943`**, `SE` **`+0.0124 [-0.0117, +0.0331], P=0.865`**); vs `v14_pure` (`+0.5118`): **`d = +0.0072 [-0.0013, +0.0147], P=0.959`** (`FI` **`P=1.000`**); vs `v11_pure`: **`P=1.000`**.
    * **`grp` (`FI` LOPO / `SE` LOSO / `NO` 16-plot LOPO):** **`Board +0.5170 | FI +0.7507 (P 0.855, R 0.847) | SE +0.6495 (P 0.794, R 0.894) | NO +0.1509`** — vs `v15_pure` (`+0.5143`): **`d = +0.0028 [-0.0015, +0.0069], P=0.906`** (`FI` **`+0.0010, P=0.750`**, `SE` **`+0.0075, P=0.876`**); vs `v14_pure`: **`d = +0.0040, P=0.951`** (`FI` **`P=0.995`**).
  * **Dual-CV Stem (`src/stem_v13.py` vs recomputed `stem_v12`, evaluated on `v16_pure` whorls):**
    * **5-fold Tree-CV (`mode='interp'`):** `rmse 0.00938` (vs `v12 0.00942`), `mae 0.00642`, `FI 0.00850` (vs `0.00852`), `SE 0.00513` (vs `0.00518`), `NO 0.01257` (vs `0.01264`), **`rmse_testmix 0.00894`** (vs `0.00897`).
    * **Unseen-Group CV (`mode='interp'`):** `rmse 0.00918` (vs `v12 0.00928`), `mae 0.00629`, `FI 0.00875` (vs `0.00884`), `SE 0.00540` (vs `0.00548`), `NO 0.01131` (vs `0.01147`), **`rmse_testmix 0.00889`** (vs `0.00898`).
    * Alignment drift vs `cyl4 env_c` (`z <= H`): `FI +0.00008 m` (`+0.08 mm`), `SE -0.00184 m` (`-1.84 mm`), with smooth `0.5 m` tip taper `D(H) -> 0.005 m`.
  * **`submissions/sub_v16_pure.zip` Audit Summary (`96,111` bytes):**
    * Passed `src/verify_sub.py` and full `64/64` test `.laz` Z-coverage (`0` uncovered points), monotonicity, positive diameter & zero-NaN checks: `2,852` whorls (`FI 1454, SE 697, NO 701`) and `16,557` `stem_v13` rows across `64/64` test trees.
    * **Test `Tree 226` wrong-trunk fix verified:** `D(1.3): 0.3667 m (v15) -> 0.3262 m (v16)` (refreshed `env_c@1.3 = 0.3230 m`); whorls: `37 (6 below 11.5 m)` -> `35 (0 below 11.5 m, Z=[11.778..24.213])`.
    * **Test `SE` upper-crown recovery verified:** `west_008` `5` whorls `> 16.0 m` (`max 19.003 m` vs `v15` `1` whorl `16.174 m`); `edge_006` `2` whorls `> 8.8 m` (`max 10.471 m` vs `v15` `0` whorls `8.251 m`).
* **Previous Live #1 Leaderboard Snapshot (`v15_pure`, 2026-11-29):**
  * **#1 (`ichika_hoshino`, `ID 1074260`, `SEMaximizer` = `submissions/sub_v15_pure.zip`):** Skill **`0.474`** (`FI 0.723 | NO 0.106 | SE 0.594 | P 0.761 | R 0.831 | MAE 0.016 | Stem RMSE 0.014`).
  * **#2 (`mjhossain`, `ID 1072586`, `Forest_Profile_4`):** Skill **`0.474`** (`FI 0.716 | NO 0.090 | SE 0.616 | P 0.757 | R 0.830 | MAE 0.016 | Stem RMSE 0.012`).
  * **#3 (`ichika_hoshino`, `ID 1071990`, `SEMaximizer` = `submissions/sub_v14_pure.zip`):** Skill **`0.473`** (`FI 0.724 | NO 0.106 | SE 0.589 | P 0.761 | R 0.830 | MAE 0.016 | Stem RMSE 0.014`).

---

## 2. Exact `v16_pure` Upgrades & Dual-CV Verification

### Front 1 — Center- & Top-Aware Multi-Trunk Centerline Fix (`src/stem.py`, `src/audit_centerline_v16.py`, `src/refresh_shifted_caches_v16.py`)
* Added bbox XY center `(bx, by)` + near-center densest peak hints and center-/top-aware candidate scoring in `fit_stem_multi`.
* **Audit (`src/audit_centerline_v16.py`):**
  * `Train (156 TLS trees)`: `0` trees shifted `> 0.20 m`; raw GT `2*sr` RMSE improved `0.01347 -> 0.01331 m`.
  * `Test (57 TLS trees)`: ONLY `Tree 226` shifted (`2.898 m`), moving from neighbor trunk `(0.36, 1.80)` (`D13=0.366`) to true center trunk `(3.00, 3.01)` (`d_ctr=0.006 m`, `D13=0.324`, `env_c@1.3=0.3230 m`).
* Refreshed `cache`, `cache2`, `cache6`, `cache6_rc`, `stem_cyl_v2..v5`, `fise_sec`, `fise_sec_v2`, `stem_sway`, and `wood3d_prof` strictly for shifted `(test, 226)`.

### Front 2 — Top-Masked 0%-Intensity 1D + 2D + 3D Whorl Ensemble (`src/whorl_1d_v16.py`, `src/whorl_mv2d_v5.py`, `src/whorl_cyl3d_v2.py`, `src/tls_v16.py`, `src/build_v16.py`)
* Fixed the unannotated-top-of-crown shutoff by masking training loss to `zb <= max_gt_z + 0.08 m`, capping positional channels (`zr <= 0.68`, `(H-z)/10 >= 0.35`), and dropping all `.laz` intensity channels:
  * `whorl_1d_v16.py` (`cnn1d_tls_tm`): `5f FI=0.7953 SE=0.7657` | `grp FI=0.7873 SE=0.7557`.
  * `whorl_mv2d_v5.py` (`mv2d_tls5_tm`): `5f FI=0.8214 SE=0.7939 (+0.0091)` | `grp FI=0.8130 SE=0.7924 (+0.0111)`.
  * `whorl_cyl3d_v2.py` (`cyl3d_tls2_tm`): `5f FI=0.8162 SE=0.7838` | `grp FI=0.8170 SE=0.7967`.
* `tls_v16.py` selected Track B top-masked upper-crown handoffs on both `FI` (`hyb_v14_tm1_a0.00_zc0.80_wu0.85`, `(0.35, 0.12 m)`) and `SE` (`hyb_v14_tm2_a0.35_zc0.80_wu0.90`, `(0.35, 0.06 m)`), while strictly routing shifted test trees (`Tree 226`) to Track A (`A_LR_a0.30`). `NO` cleanly reuses `v10_pure:gauss4` (`701` whorls).

### Front 3 — Scale-Invariant Stem Neural & Homogeneous NO Pipeline (`src/stem_nn_v5.py`, `src/stem_v13.py`)
* `stem_nn_v5.py` (`StemCurveNet-v5`, 0% intensity, dimensionless ratios normalized by monotone anchor `0.5*tap_adapt + 0.5*env_c`, multiplicative log-ratio head `anchor * exp(0.45 * tanh(res))`, `s ~ Uniform(0.70, 1.15)` diameter-scale jitter):
  * `FI`: **`5f rmse=0.00908`** (`nn4 0.01022`), **`grp rmse=0.00923`** (`nn4 0.01105`); bias slashed `+3.0 -> +0.9 mm`.
  * `SE`: **`5f rmse=0.00573`** (`nn4 0.00805`), **`grp rmse=0.00648`** (`nn4 0.00965`).
  * `Tree 226 D(1.3)`: `nn4(stale)=0.3505 m -> nn5(fresh)=0.3330 m`.
* `stem_v13.py` Dual-CV selected `NN={'FI': ('nn5', 0.30), 'SE': ('nn5', 0.20)}` (with `Tree 226` strictly routed to `nn5`), `no_cfg=(0.0, 0.0, 0.25, 0.0)` using 0%-intensity **Homogeneous Zero-Intercept Pipe-Model Ridge (`fit_intercept=False` on RMS-scaled diameter-unit basis)**, and smooth **NO Kozak upper-crown tip taper `(0.82, 0.80, 0.40)`**.
* Reduced upper-crown test overshoot vs `cyl4 env_c`: `FI Z[15,20) +0.0073 -> +0.0069`, `FI Z[20,25) +0.0125 -> +0.0117`, `SE Z[20,25) +0.0208 -> +0.0195`.

---

## 3. Reproduction Commands (`v16_pure`, PowerShell)

```powershell
# 1. Phase 1: Centerline fix + Tree 226 cache refresh
.\.venv\Scripts\python.exe src\audit_centerline_v16.py
.\.venv\Scripts\python.exe src\refresh_shifted_caches_v16.py

# 2. Phase 2: Top-masked 0%-intensity 1D/2D/3D whorl neural suite
.\.venv\Scripts\python.exe src\whorl_1d_v16.py cv --split 5f --save-test --tag cnn1d_tls_tm
.\.venv\Scripts\python.exe src\whorl_1d_v16.py cv --split grp --tag cnn1d_tls_tm
.\.venv\Scripts\python.exe src\prep_mv2d_v3.py all
.\.venv\Scripts\python.exe src\whorl_mv2d_v5.py cv --split 5f --save-test --tag mv2d_tls5_tm
.\.venv\Scripts\python.exe src\whorl_mv2d_v5.py cv --split grp --tag mv2d_tls5_tm
.\.venv\Scripts\python.exe src\prep_cyl3d.py all
.\.venv\Scripts\python.exe src\whorl_cyl3d_v2.py cv --split 5f --save-test --tag cyl3d_tls2_tm
.\.venv\Scripts\python.exe src\whorl_cyl3d_v2.py cv --split grp --tag cyl3d_tls2_tm

# 3. Phase 3: Top-masked Stage-2 whorl selection & v16_pure assembly
.\.venv\Scripts\python.exe src\tls_v16.py
.\.venv\Scripts\python.exe src\build_v16.py

# 4. Phase 4 & 5: StemCurveNet-v5, stem_v13, paired bootstrap & verification
.\.venv\Scripts\python.exe src\stem_nn_v5.py
.\.venv\Scripts\python.exe src\stem_v13.py v13 v16_pure
.\.venv\Scripts\python.exe src\eval_v16_board.py
.\.venv\Scripts\python.exe src\verify_sub.py submissions\sub_v16_pure.zip
```
