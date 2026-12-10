# Code-only release

This distribution contains source code, dependency versions, documentation and
synthetic-data generators only. It contains no binary data fixtures.

Excluded from the ZIP:

- Real participant IDs, demographics and clinical outcome tables.
- Raw EEG, feature cubes and participant-level predictions or labels.
- Real-data permutation arrays, checkpoints, plots and result tables.
- Trained coefficients, locked models and deployment thresholds.
- Local filesystem paths, usernames, credentials, runtime caches and libraries.

The package is assembled from an explicit file allowlist. Archive members and
text content are checked before delivery. Validation outputs stay outside this
source folder. Generated outputs from a future user run are data-dependent and
must be stored privately; `.gitignore` is an additional convenience rather than
a guarantee for files already tracked in Git.

Examples are generated from independent pseudorandom draws using a documented
simulation seed. Synthetic IDs use the `SIM_` prefix. Row names created for an
input without IDs use `ROW_`. Neither generator reads private study data.
