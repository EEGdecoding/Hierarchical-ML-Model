# Release validation

## MATLAB example and Python comparison

The MATLAB R2022b example and the optimized Python CLI were run on the same two bundled MAT files. Their 35 IDs, outcomes and feature arrays were also checked against the seeded Python generator. The table reports agreement for this simulated cohort.

| Comparison across the 35 outer folds | Result |
| --- | --- |
| Selected band, ROI, penalty and number of nonzero channels | Matched in every fold |
| Predicted response class | 35 of 35 matched |
| Largest absolute difference in predicted improvement | 0.000049 percentage points |
| Largest absolute difference in Youden threshold | 0.000222 percentage points or less |

The MATLAB driver produced both CSV tables and both scatter plot formats. A separate small MATLAB simulation compared one supplied permutation against an independent refit of the permuted outcomes. The Python CLI completed two full-pipeline permutations on the bundled example. These runs test execution and implementation agreement on simulated inputs.

## Checks recorded for the source release

The original code package reported the following checks before packaging:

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
