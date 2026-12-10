# Data contract and privacy boundary

The default workflow reads **no clinical files**. It constructs synthetic arrays using `make_cohort`. There is no automatic folder discovery, Dropbox connection, upload, telemetry or remote training call.

Each role contains a NumPy float array `(N,5,3)`:

- Axis 0: one unique subject/record per row.
- Axis 1: nominal weeks **0, 2, 4, 8, 12**, in that order.
- Axis 2: **EASI, NRS, IGA**, in that order.
- Observed IGA must be integer 0–4. Use `NaN` for missingness, never infinity.
- ID arrays have one unique canonical string/integer per row and are disjoint across train, validation, calibration, and query.

The clinical meaning of the original project's fields and actual calendar-time availability were not independently established. The release supports a nominal-visit engineering task, not a claim of patient-level clinical validation.

## Supplying independently authorized arrays

Only do this in a private environment with appropriate data authorization. The interface accepts arrays explicitly:

```python
from longad import Detector
m = Detector('hvar', profile='paper')
m.fit(train, validation, train_subject_ids, validation_subject_ids)
m.calibrate(calibration, calibration_subject_ids)
result = m.evaluate(query, query_subject_ids)
```

There is intentionally no path to any private clinical dataset in this example. Keep authorized private inputs outside this repository. Do not add private records, clinical checkpoints, or patient-level output to Git. The `.gitignore` is a convenience, not a guarantee against explicit force-add operations.

HVar and conditional diffusion require complete targets and at least one historical observation per training/validation record. The packaged TD-VAE and TabDDPM fitting protocol requires initially complete trajectories; artificial history masks are added during conditional training. No code joins files to fill a missing target.

The recorded experimental evidence under `results/synthetic_archive` is aggregate output from detector-independent synthetic cohorts. Notebook outputs and `results/tutorial` are newly generated synthetic demonstrations. Neither directory contains derived results from the restricted clinical benchmark.
