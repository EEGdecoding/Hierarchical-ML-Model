# Hierarchical-ML-Model

MATLAB code for predicting percentage improvement in HAMD-17 from pretreatment resting-state EEG using nested leave-one-subject-out cross-validation (LOSO). An optional Python implementation accelerates full-pipeline permutation testing.

> Xiaoli Liu\*, Yan Liang\*, Wenwu Zhang\*, Wenlong Wang\*, Siyi Zhu\*, Fang Cheng,
> Yiyun Gong, Xinyu Yang, Guangxue Li, Changzhou Hu, Hongyi Zhi, Junlin Liu,
> Jiangfeng Shi, Zhenzhen Zhu, Shasha Hu, Shujun Wang, Jun Fu,
> Dongsheng Zhou†, Wei Wu†.
> *Accelerated Continuous Theta-Burst Stimulation for Adolescent Depression: A Randomized Trial and an EEG Signature of Treatment Response.*
> \* Equal contribution. † Corresponding authors.

## Model overview

![Hierarchical model development and validation in the study](src/Model.png)

The figure shows the study design. This repository implements the model development and out-of-fold evaluation shown in the upper panel, including fold-specific response classification and full-pipeline permutation tests. The locked-model refit and external validation are outside the scope of these entry points.

| Step | Model operation |
| --- | --- |
| Outer LOSO | Hold out one participant. Use the remaining participants for model selection and fitting. |
| ROI regression | For each of five frequency bands, select the ROI with the lowest inner-LOSO mean squared error (MSE) for predicting Day-11 HAMD-17 percentage improvement. |
| Channel regression | Fit a LASSO to the residuals of the ROI regression. Select the band and penalty that minimize inner-LOSO MSE for the sum of the two predictions. |
| Held-out prediction | Refit both stages on the outer training set and sum their predictions for the held-out participant. |
| Optional classification | Learn a Youden threshold using the selected model’s inner-validation scores. Apply it to the outer held-out score. Response is defined as at least 50% improvement. |

## Quick start in MATLAB

Open the repository folder in MATLAB with the Statistics and Machine Learning Toolbox installed. The example was tested in MATLAB R2022b.

```matlab
run_example
```

The script reads the two MAT files in `example_data/`, prints regression and classification metrics, and leaves `OUT` in the workspace. The example contains **35 simulated participants**. Both MATLAB and Python can read these same files. The simulation seed is `731021`.

| File in `example_output/` | Contents |
| --- | --- |
| [example_per_fold_predictions.csv](example_output/example_per_fold_predictions.csv) | One row per simulated participant with observed improvement, held-out prediction, selected band, ROI, penalty, Youden threshold and predicted class |
| [example_channel_stability.csv](example_output/example_channel_stability.csv) | Channel selection counts across outer folds and mean absolute coefficients |
| [example_prediction_scatter.png](example_output/example_prediction_scatter.png) · [PDF](example_output/example_prediction_scatter.pdf) | Predicted versus observed improvement in the simulation |

## Repository layout

```text
run_example.m                     MATLAB example driver
run_full_pipeline_permutation.m   MATLAB entry for full-pipeline permutation tests
src/                              MATLAB model, feature loaders and plotting functions
example_data/                     Simulated ROI and channel feature cubes (.mat)
example_output/                   Tables and scatter plot from the MATLAB example
run_model.py                      Python command-line entry
python/                           Accelerated fitting and permutation routines
tests/                            Python tests on simulated data
```

## Using your own feature cubes

| MAT variable | Required fields | Feature dimensions |
| --- | --- | --- |
| `roi_data` | `X_roi`, `subjIDs`, `roiNames`, `featNames`, `pctHAMD` | participant × ROI × feature |
| `channel_data` | `X_chan`, `subjIDs`, `chanNames`, `featNames`, `pctHAMD` | participant × channel × feature |

Each cube contains precomputed log10 relative power. The loaders align participants by ID and select `Rel_Delta`, `Rel_Theta`, `Rel_Alpha`, `Rel_Beta` and `Rel_Gamma` by name. The optimized Python implementation requires 35 participants, 17 ROIs and 121 channels. MATLAB also supports other cohort sizes and feature counts.

```matlab
addpath('src')
OUT = train_hierarchical_model(roi_mat, chan_mat, struct('classify', true));
P = run_full_pipeline_permutation(roi_mat, chan_mat, out_dir, 5000);
```

Here `roi_mat` and `chan_mat` are your MAT file paths and `out_dir` is the destination for the permutation results. Set `classify` to `false` in `train_hierarchical_model` for regression alone. For regression-only permutations, pass the same model configuration to `full_pipeline_permutation` in `src/`.

## Accelerated Python implementation

The following commands run the same example with two permutations.

```sh
python -m pip install -r requirements.txt
python run_model.py --roi example_data/roi_feature_cube_example.mat --channels example_data/channel_feature_cube_example.mat --permutations 2 --output outputs/python_example
```

Use `--permutations 0` for training alone, `--permutations 5000` for the full test and `--resume` to continue an interrupted run with the same inputs and configuration. The CLI also accepts `--synthetic` or `--input` for an NPZ or MAT file containing `XR`, `XC`, `y` and optional `ids`. Run `python tests/test_synthetic.py` to check the optimized implementation.

<details>
<summary>Model selection and permutation settings</summary>

- The penalty grid is `logspace(-4,1.5,25)`. Within each inner training fold, channel means and sample standard deviations are estimated from that fold. The residual LASSO includes an intercept.
- The candidate MSE uses inner folds with at most 10 nonzero channel coefficients and requires at least `max(5, ceil(0.60 × n_train))` valid predictions. The outer refit has no additional coefficient cap.
- Threshold learning uses all inner-validation predictions for the selected candidate. The largest observed score attaining the maximum Youden index is chosen. Scores at or above the threshold predict response. Classification requires at least two participants per response class.
- Each permutation shuffles the continuous outcome and repeats all outcome-dependent selections, fits and thresholds. The default is 5,000 permutations with seed `20261121`. The Pearson correlation test is two-sided and the balanced accuracy test is one-sided. Both use the plus-one correction.
- MATLAB uses coordinate-descent LASSO and a Twister permutation stream. Python uses a LARS solver and PCG64. Solvers may differ numerically, and matching seeds generate different permutation schedules. MATLAB accepts a shared one-based schedule via `perm_cfg.indices` in `full_pipeline_permutation`. Use the same implementation for the observed and permuted statistics.

</details>

## Data and license

The downloadable example inputs and outputs are synthetic. Participant recordings, clinical records and fitted study models are excluded. See [data and privacy](PRIVACY.md), [validation notes](VALIDATION.md) and the [MIT License](LICENSE).
