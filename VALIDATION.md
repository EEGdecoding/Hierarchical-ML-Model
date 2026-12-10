# Release validation

The delivered source passed these checks before packaging:

- Native MATLAB R2023b synthetic training and full-pipeline permutation.
- Native training privately compared with the current35-participant reference:
  OOF predictions, band/ROI/lambda choices, nonzero counts and classification
  counts matched within the stated numerical tolerance.
- Optimized-engine functions match the current analysis functions; observed
  scores, selected inner predictions and Youden thresholds were privately checked.
- All5000 permutation indices reproduced with the documented PCG64 seed;
  four selected null cases were fully refitted and matched the existing analysis.
  The5000-case analysis was not rerun solely for code packaging.
- All5000 existing null-score sets were reevaluated using the release statistic
  definitions; the continuous and classification plus-one p values matched.
- Synthetic held-out-outcome exclusion, safe-pruning and batch-versus-individual
  full-refit tests passed.
- Continuous-only and classification command-line examples passed, including
  partial-checkpoint resume and rejection of a mismatched resume configuration.
- Archive members were limited to an explicit source/documentation allowlist;
  text was checked for private paths, credentials and study identifiers.

No private inputs, model outputs, clinical values or individual validation tables
are published in this release. Examples generate fresh synthetic draws at runtime.
