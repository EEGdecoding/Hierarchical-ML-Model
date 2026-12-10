# Hierarchical EEG model: nested LOSO and full-pipeline permutation

> Xiaoli Liu\*, Yan Liang\*, Wenwu Zhang\*, Wenlong Wang\*, Siyi Zhu\*, Fang Cheng,
> Yiyun Gong, Xinyu Yang, Guangxue Li, Changzhou Hu, Hongyi Zhi, Junlin Liu,
> Jiangfeng Shi, Zhenzhen Zhu, Shasha Hu, Shujun Wang, Jun Fu,
> Dongsheng Zhou†, Wei Wu†.
> *Accelerated Continuous Theta-Burst Stimulation for Adolescent Depression: A Randomized Trial and an EEG Signature of Treatment Response.* (\* equal contribution, † corresponding authors)

Code for the current two-level nested leave-one-subject-out (LOSO) hierarchical
regression model, optional same-inner Youden classification, and full-pipeline
outcome permutation. The native reference uses MATLAB R2023b. The optimized
Python backend follows the same model rules and supports the study dimensions.

This is a **code-only release**. No participant data, subject ID lists, clinical
tables, EEG arrays, individual predictions, real-data null distributions,
trained coefficients, or locked models are included. Examples generate new
synthetic data at runtime. Synthetic outputs do not reproduce study results.

## Model and validation rules

The target is continuous Day-11 HAMD-17 percentage improvement (pctHAMD).
Inputs are already prepared log10 relative-power features for delta, theta,
alpha, beta and gamma. Spectral feature extraction is outside this package.

1. Outer LOSO leaves out one participant for evaluation.
2. In each outer training set, inner LOSO selects one ROI per candidate band
   by the MSE of univariate regression with an intercept.
3. With that ROI fixed within the band, each inner training fold refits the ROI
   regression and fits channel LASSO to its in-sample residuals. Channel mean
   imputation and sample-SD standardization use that training fold only.
4. The band/lambda pair minimizes fused inner-validation MSE over five bands
   and `logspace(-4,1.5,25)`. The original rule is preserved: inner LASSO fits
   with more than10 nonzero coefficients are excluded from that candidate's
   MSE; at least `max(5,ceil(0.60*n_train))` valid validation predictions are
   required. The MSE denominator is candidate-specific. It is not silently
   replaced by complete-fold averaging or a stricter sparsity rule.
5. The selected model is refitted on all outer-training participants. Its
   prediction is ROI regression plus channel residual prediction. There is
   no additional coefficient-count cap on this refit.

For the35-person discovery design this means34 outer-training participants and
33 participants per inner fit. Native LASSO settings are `Standardize=false`
(features are already standardized), `Intercept=true`, `RelTol=1e-4` and
`MaxIter=1e5`. No group-level significance filter is used to select features.

## Optional same-inner Youden classification

After selecting the outer-training hyperparameters, **all34** corresponding
inner-validation scores enter threshold learning, including scores excluded
from candidate-MSE averaging by the sparsity rule. Scores are conditional on
the selected hyperparameters; they are not a further end-to-end tuned cross-fit.
The same inner loop serves selection and threshold learning. There is no third
CV level.

Response is `pctHAMD>=50`. Observed-score thresholds are scanned in descending
order; the first strict maximum of `TP/n_positive-FP/n_negative` is retained.
An outer OOF score at or above its fold threshold is positive. The held-out
outcome is excluded from fitting, selection and threshold learning.

Classification requires at least two participants in each response class.
Use `--no-classification` (Python) or `cfg.classify=false` (MATLAB) for continuous
prediction alone. No full-sample/deployment threshold is calculated here.

## Full-pipeline permutation

Each permutation shuffles **continuous pctHAMD outcomes across participants**.
All outcome-dependent ROI/band/lambda selections, ROI and residual fits, inner
validation predictions, outer scores and enabled Youden thresholds are repeated.
For classification the response labels are rederived from each permuted target.
Only X-dependent sufficient statistics are cached. Fixed OOF-score shuffling is
not used.

The continuous statistic is Pearson r with a two-sided alternative:

`p_r = (1 + count(abs(r_null)>=abs(r_observed))) / (B+1)`.

For enabled classification, balanced accuracy is the statistic with a one-sided
greater alternative:

`p_BA = (1 + count(BA_null>=BA_observed)) / (B+1)`.

The implementation uses a1e-12 comparison tolerance for the discrete BA
statistic, as in the analysis. The default is5000 permutations and seed20261121.
Failures halt the run; permutations are not silently discarded. These p values
address their respective statistics, not independent validation, causal treatment
selection, or uncertainty intervals for performance or thresholds.

The Python backend uses `numpy.random.default_rng` (PCG64), matching the analysis
permutation-generation algorithm. MATLAB uses Twister by default; the same
integer seed does not imply identical permutations across these algorithms.
Supply `perm_cfg.indices` (B-by-N, one-based) to the native function to use an
externally generated schedule. For the study-compatible fast implementation,
use the Python entry point and its default seed.

## Python quick start

Tested dependencies: Python3.10, NumPy1.26.0, SciPy1.11.3, Numba0.61.2,
and h5py3.10.0 for MAT v7.3 input.
Create a virtual environment and install:

```sh
python -m pip install -r requirements.txt
python run_model.py --synthetic --permutations 2 --threads 2 --output outputs/synthetic_smoke
```

For user-supplied private arrays:

```sh
python run_model.py --input PRIVATE_INPUT.npz --permutations 5000 --threads 8 --output PRIVATE_OUTPUT
```

`PRIVATE_INPUT.npz` or `.mat` must contain:

| Key | Shape | Meaning |
| --- | --- | --- |
| XR |35 x17 x5 | ROI log10-relative-power features |
| XC |35 x121 x5 | Channel log10-relative-power features |
| y |35 | Continuous pctHAMD target |
| ids |35, optional | Unique row IDs; not written by default |

Bands must be ordered delta/theta/alpha/beta/gamma. Keep participant and channel
orders consistent. The optimized backend intentionally checks these dimensions
and requires finite arrays. It does not apply global data imputation.

The existing two-MAT-file interface is also accepted:

```sh
python run_model.py --roi PRIVATE_ROI.mat --channels PRIVATE_CHANNEL.mat --permutations 5000 --output PRIVATE_OUTPUT
```

The ROI file contains `roi_data` with `X_roi`, `subjIDs`, `roiNames`, `featNames`
and `pctHAMD`; the channel file contains `channel_data` with `X_chan`, `subjIDs`,
`chanNames`, `featNames` and `pctHAMD`. Features may include additional bands or
measures; the five `Rel_*` slices are matched by name. IDs are matched in ROI
order. MAT v7/v7.3 numeric arrays and the feature-cube cell/string metadata are
supported. Duplicate keys and outcome conflicts are rejected.

Use `--permutations 0` for training only. Add `--resume` with unchanged inputs,
source, seed and configuration to resume a checkpoint. `--include-ids` explicitly
includes supplied IDs in local outputs; keep such outputs private.

Outputs include per-fold scores/parameters, selected-candidate inner scores,
observed performance, permutation null statistics, p values, seeds, fingerprints
and failure/completion records. No bootstrap confidence intervals are calculated
by this package.

## MATLAB quick start

MATLAB R2023b and the Statistics and Machine Learning Toolbox are required.

```matlab
run_example                         % generates10 synthetic participants
addpath('src')
cfg=struct('classify',true,'verbose',true);
OUT=train_hierarchical_model(roi_mat,channel_mat,cfg);
P=full_pipeline_permutation(roi_mat,channel_mat,cfg, ...
    struct('n_perm',5000,'seed',20261121));
```

Inputs may be MAT paths or the corresponding structs. The native backend
supports other sample sizes/dimensions meeting its validity rules. Native
full-pipeline permutation is much slower than the optimized backend.
`run_full_pipeline_permutation` additionally saves results to a supplied private
output directory.

## Backend correspondence and checks

The native model uses MATLAB coordinate-descent LASSO; the optimized model uses
LARS homotopy for the same convex objective. Band, ROI, lambda and validity rules
are preserved. Small numerical differences can arise from solver tolerance,
floating point, feature order and near-tied criteria. Use one backend consistently
for an observed statistic and its null distribution. Do not combine a fixed-score
permutation p value with a full-pipeline label.

```sh
python tests/test_synthetic.py
```

The synthetic tests check held-out-outcome exclusion, safe candidate pruning,
and batch-permutation agreement with full individual refits. Local validation
against private study inputs is performed outside the release; no such inputs or
individual outputs are shipped.

## Uploading and privacy

Upload the source-folder contents to the repository root. Runtime-generated
data, outputs and caches are excluded by `.gitignore` and are not part of the
distributed ZIP. Git ignore rules do not remove files already tracked in an
existing repository; inspect tracked files before publishing an update.
Do not upload private feature cubes, ID mappings, predictions, null arrays or
fitted coefficients. The synthetic generators draw new random arrays without
reading study data. See `PRIVACY.md`.

Released under the MIT License.
