# What Does a Fitted Temperature Measure?

Code, saved results, and Lean 4 proofs for

> Noriaki Abe and Gendo Kumoi, "What Does a Fitted Temperature Measure?", submitted to IEEE Access, 2026.

- Python code and saved results: this directory (see below).
- Lean 4 / Mathlib formalization of the propositions: [`lean/`](lean/) (see `lean/README.md`).

## Code

This repository contains the code and the saved results behind every table, figure, and number in the paper. The machine-checked proofs (Lean 4) are in `lean/`.

## Layout

```
README.md                  this file
lean/                      Lean 4 proofs (lake project)
pyproject.toml             dependencies
extract_features.py        builds the frozen-feature caches (ResNet-50, MobileNetV2) and downloads raw CIFAR
ecoc_lib.py                ECOC decoding utilities (only decode_ecoc is used)
O(logM)/linear_codes.py    BCH codes and other binary linear codes (via galois)
calibration/src/           one script per experiment (listed below)
calibration/results/       saved outputs of those scripts (xlsx / parquet / csv / figures)
```

All scripts are run from this directory, for example `python calibration/src/b12_bound_checks.py`.
Each script writes to its own folder under `calibration/results/`.
Scripts that train models accept `--smoke` for a quick check with one seed and a few epochs.

## Reproducing

There are two levels.

**1. From the saved results (minutes, CPU only).** The analysis scripts and the figure script read the files in `calibration/results/` and print or plot the numbers reported in the paper:

```
python calibration/src/make_paper_figures_v3_5.py     # Figures 1-4 -> calibration/results/paper_figures/
python calibration/src/b11_pair_regression.py        # Section VIII-A regression
python calibration/src/b12_bound_checks.py           # Section VII-C bound checks; Table 6 (Section VIII-D)
python calibration/src/b13_tnll_vs_platt.py          # temperature-only fit T vs 1/a
python calibration/src/b15_pair_bootstrap.py         # model-pair bootstrap intervals
python calibration/src/b7_column_anatomy.py --analyse
python calibration/src/b8_cnn_rawimage.py --analyse
```

The synthetic and numerical scripts need no data and run on a CPU (from seconds to about half an hour; `b6_shape_loophole.py` and `b6b_shape_family_misspec.py` are the slowest):
`b0_binary_minimal.py`, `b0_diagnose_diffuse.py`, `b2_identifiability_proof.py`, `b5_location_identifiability.py`, `b5c_location_robustness.py`, `b6_shape_loophole.py`, `b6b_shape_family_misspec.py`, `b9_identified_set_check.py`, `l1_curvature_check.py`.

**2. From scratch (GPU recommended).** Run `python extract_features.py` once. It downloads CIFAR-10/100 and writes the feature caches under `results/`. Then run the training scripts. They overwrite the saved results.

- `b0_realfeature_validation.py`
- `b1_honest_validation.py`
- `b2_detect_mismatch.py`
- `b4_epoch_sweep_cifar100.py`
- `b7_column_anatomy.py`
- `b8_cnn_rawimage.py`
- `b14_teacher_temperature_sensitivity.py`

These experiments use 3-5 seeds of teacher-student pairs. Training is not bitwise deterministic across hardware, so numbers can differ in the last digits.

The saved results were produced with Python 3.13, numpy 2.4, pandas 3.0, scipy 1.17, scikit-learn 1.8, torch 2.12, torchvision 0.27, and tensorflow 2.21.

## Where each result comes from

| Paper | Script | Saved result |
|---|---|---|
| Table 1, Figure 1 (synthetic, scope in $s^2/\tau^2$) | `b0_diagnose_diffuse.py` | `results/b0_binary/b0_diagnose_diffuse.xlsx` |
| Section V: five prior shapes (0.074, 0.088, ...); Remark 2: MSE difference 0.6% and the factor 6.8 (criterion c5) | `b0_binary_minimal.py` | `results/b0_binary/b0_binary_raw.xlsx` |
| Section IV-A (S1): 96.0% of column-epoch observations in epochs 1-10; Appendix A: epoch axis, Figure 4 | `b4_epoch_sweep_cifar100.py` | `results/b4_epoch/` |
| Section VI: semi-synthetic CIFAR-100 (0.125 vs 1.273, 9.8x, the pre-specified first-epoch rule 0.657 vs 0.454) | `b1_honest_validation.py` | `results/b1_honest/b1_honest_curves.xlsx` |
| Table 2 (residual diagnostics) | `b0_realfeature_validation.py` | `results/b0_realfeature/b0_realfeature_raw.xlsx` |
| Section VI: $T$ vs $1/a$ (ratio 1.00, agreement 92-97%); Section VII-C: $\alpha\le T$ | `b13_tnll_vs_platt.py` | `results/b13_tnll_vs_platt/` |
| Table 3, Figure 2 (counterexample, factor 4.48) | `b2_identifiability_proof.py` | `results/b2_detect/b2_identifiability_proof.xlsx` |
| Proposition 5 numerical check (curve, bounds) | `b9_identified_set_check.py` | (printed) |
| Section VII-C: bounds on 52,200 column-epoch observations (99.9%, $L/\tau^2_{\rm oracle}$, $a\le\beta$) | `b12_bound_checks.py` | `results/b12_bound_checks/` |
| Sections VII-C and VIII-D: model-pair bootstrap intervals | `b15_pair_bootstrap.py` | `results/b15_pair_bootstrap/` |
| Table 4 (L1): curvature, maximum curve differences, binned sample sizes | `l1_curvature_check.py` | (printed) |
| Table 4 (L1, L3): Fisher-information sample sizes, skew-normal $\theta^*$ | `b6_shape_loophole.py` | `results/b6_shape/b6_shape_loophole.xlsx` |
| Table 4 (L2): location route, Monte Carlo sample sizes | `b5_location_identifiability.py` | `results/b5_location/b5_location_identifiability.xlsx` |
| Table 4 (L2): robustness to shifts, heavy tails, heteroscedasticity, bimodal $\theta^*$ | `b5c_location_robustness.py` | `results/b5_location/b5c_location_robustness.xlsx` |
| Table 4 (L3): misspecified shape family | `b6b_shape_family_misspec.py` | `results/b6_shape/b6b_shape_family_misspec.xlsx` |
| Section VIII-A: representation mismatch, Table 5, Figure 3 (7.2x / 9.0x) | `b1_honest_validation.py` | `results/b1_honest/b1_honest_curves.xlsx` |
| Section VIII-A: regression ($R^2$ 0.107 to 0.883, contribution +0.776) | `b11_pair_regression.py` | `results/b11_pair_regression/` |
| Sections VIII-A, VIII-B, VIII-D: per-column $\alpha$, $\delta$, $s^2$, $\tau^2_{\rm oracle}$ (frozen features) | `b7_column_anatomy.py` | `results/b7_anatomy/b7_columns.parquet` |
| Section VIII-C: raw-image CNNs, pre-specified hypotheses (+0.70, 8 of 10 pairs, stopping point) | `b8_cnn_rawimage.py` | `results/b8_cnn/` |
| Section VIII-D: direction of the bias, Table 6 | `b12_bound_checks.py` | `results/b12_bound_checks/b12_signed_bias.csv` |
| Section VIII-E, Appendix B: detecting scale mismatch from observables | `b2_detect_mismatch.py` | `results/b2_detect/b2_detect_raw.xlsx` |
| Section X: sensitivity to the teacher temperature | `b14_teacher_temperature_sensitivity.py` | `results/b14_teacher_T/` |
| Shared implementation (Platt fit, temperature fit, the estimator of Corollary 3, flat-prior formula) | `logit_noise_numerics.py` | - |

## Notes

- **Pre-specified criteria.** Several scripts state their decision criteria in a block marked as fixed before the first run. The paper calls these hypotheses "pre-specified". They were fixed in the code and in internal notes, and were not registered publicly.
- **Semi-synthetic labels.** A teacher trained on real labels defines $p^*$. Labels are resampled from $p^*$, and a student is trained on them. Only $p^*$ is constructed; the features and networks are real.
- **ECOC columns.** Every analysis is per binary column of a BCH code: BCH(31,11) for CIFAR-100 and BCH(15,5) for CIFAR-10.
