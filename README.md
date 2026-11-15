# FOR-wood Whorl Detection & Stem Profile Estimation (v5)

End-to-end 1D cylindrical relief neural ensemble for whorl detection and physics-guided multi-model stem taper estimation from terrestrial/UAV tree point clouds (`.laz`).

## Verified Performance

### Nested 5-Fold CV (`branch_references.csv`, paired board Skill vs plain comb baseline)
| Version | Skill FI | Skill NO | Skill SE | Mean Board Skill | Whorl Ensemble |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `v4_clean` (live `#1` `sub_v4_pipe.zip`: `Skill 0.442`) | `+0.7069` | `+0.0934` | `+0.6121` | `+0.4708` | `FI/SE`: `1 cm` + `2 cm` relief CNN/BiGRU/UNet; `NO`: `core4` + `fcomb` |
| **`v5`** ([sub_v5.zip](submissions/sub_v5.zip)) | **`+0.7091`** | **`+0.0944`** | **`+0.6121`** | **`+0.4719`** | Adds `0.10 * (unet_attn1^1.8)` on `FI` and `NO`, `nrm2+gru1+d2rm+unet2` on `SE` |

* `v5` whorl OOF F1: `FI 0.8247` (`thr=0.3, dist=12`), `SE 0.8176` (`thr=0.3, dist=6`), `NO 0.4045` (`fcomb`, `start=0.6, spacing=0.11, tau=0.2`, selected `5/5` nested folds).

### 5-Fold OOF Stem Diameter RMSE (m)
| Version | Overall RMSE | MAE | FI (`75%` test) | SE (`12%` test) | NO (`13%` test) | Test-Weighted Mix |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `stem_v4` (`sub_v4_pipe.zip`) | `0.0118` | `0.0077` | `0.0106` | `0.0059` | `0.0161` | `0.0112` |
| `stem_v5` | `0.0118` | `0.0077` | `0.0105` | `0.0058` | `0.0161` | `0.0112` |
| **`stem_v6` (`sub_v5.zip`)** | **`0.0111`** | **`0.0074`** | **`0.0095`** | **`0.0056`** | **`0.0161`** | **`0.0104`** |

## Repository Structure

* **Preprocessing (`src/`):**
  * [stem.py](src/stem.py), [prep.py](src/prep.py), [prep2.py](src/prep2.py), [prep6.py](src/prep6.py): Extract ground-aligned `2 cm` (`cache/`), `1 cm` (`cache2/`), and `36`-sector azimuthal relief maps (`cache6/`) from `.laz` clouds.
  * [extract_fise_sec.py](src/extract_fise_sec.py): Extracts `16`-azimuth-sector bark radii and clean-sector medians (`IQR < 0.05 m`) for `FI` and `SE` (`preds/fise_sec_{train,test}.npz`).
* **Whorl Detection (`src/`):**
  * [whorl_cnn.py](src/whorl_cnn.py): Vectorized GPU 1D/2D cylindrical relief networks (`Net`, `GRU`, `UNet-BiGRU`, `UNet-Attention`).
  * [blend_search.py](src/blend_search.py), [compare_board.py](src/compare_board.py), [final_v2.py](src/final_v2.py): Source-specific blending (`eval_spec`), strict nested 5-fold board evaluation, and peak/`fcomb` decoding (`whorls_v5.csv`).
  * Supporting metrics/CV utilities: [ensemble.py](src/ensemble.py), [evalcv.py](src/evalcv.py), [eval_v2.py](src/eval_v2.py), [eval_no.py](src/eval_no.py), [score_v2.py](src/score_v2.py).
* **Stem Estimation (`src/`):**
  * [stem_diam.py](src/stem_diam.py), [eval_stem.py](src/eval_stem.py), [eval_stem_var.py](src/eval_stem_var.py), [stem_v3.py](src/stem_v3.py), [stem_v4.py](src/stem_v4.py), [stem_v5.py](src/stem_v5.py), [stem_v6.py](src/stem_v6.py): Pipe-Model crown features, `16`-sector bark filtering, lower-stem anchored allometric taper priors (`rem^0.60/0.72/0.90`), monotone clean-sector envelopes, and isotonic-constrained `HistGB` / `LightGBM` / `ExtraTrees` / `Ridge` ensembles.
* **Packaging & Verification (`src/`):**
  * [package.py](src/package.py), [verify_sub.py](src/verify_sub.py): Builds and validates submission zips (`2982` whorls, `14468` stem rows across `64/64` test trees).

## Reproduction (`v5` Pipeline)

Place the competition dataset under `data/ST_WhorlDetection_StemEstimation/{train,test}/`, install dependencies (`pip install -r requirements.txt`), and run from the repo root:

```bash
# 1. Build LiDAR feature caches
python src/prep.py all
python src/prep2.py all
python src/prep6.py all
python src/extract_fise_sec.py all

# 2. Train diverse 1 cm / 2 cm whorl models (CV + full train fit)
python src/whorl_cnn.py cv --cache cache --epochs 60 --seeds 3 --tag gru1 --arch gru --tta 0.96,1.0,1.04
python src/whorl_cnn.py fit --cache cache --epochs 60 --seeds 3 --tag gru1 --arch gru --tta 0.96,1.0,1.04
# Repeat cv + fit for n2, nrm2, d2rm, unet2, and unet_attn1 on cache6

# 3. Blend whorl heatmaps, verify on nested CV, and decode peaks
python src/blend_search.py --fi "0.18*n2+0.18*nrm2+0.18*gru1+0.18*d2rm+0.18*unet2+0.10*unet_attn1^1.8" --se "nrm2+gru1+d2rm+unet2" --no "0.18*n2+0.18*nrm2+0.18*gru1+0.18*d2rm+0.18*unet2+0.10*unet_attn1^1.8" --out-tag v5 --fit-test
python src/compare_board.py data/ST_WhorlDetection_StemEstimation/train/branch_references.csv v4_clean v5
python src/final_v2.py v5 data/ST_WhorlDetection_StemEstimation/train/branch_references.csv v5 --no-rule auto

# 4. Run stem_v6, package, and verify submission schema
python src/stem_v6.py v6 v5
python src/package.py v5 v6 sub_v5
python src/verify_sub.py submissions/sub_v5.zip
```
