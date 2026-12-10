# What can be reproduced?

“Runs successfully”, “recalculates a table”, and “repeats a scientific experiment” are different claims.

| Target | Included evidence / command | Boundary |
|---|---|---|
| Main teaching workflow | Executed `notebooks/tutorial.ipynb` with five figure groups | Short fits, one newly generated cohort; no paper-performance claim |
| Seven built-in current-benchmark methods | `python -m longad run ... --models ...` and saved inference checkpoints | Existing architectures and score definitions, portable orchestration; numerical equality with historical training is not guaranteed |
| Conditional diffusion adapter | Explicit pinned backend fetch, `diffusion_smoke.json`, local smoke verification | Upstream source not redistributed; requires Git, network for public source and `tqdm` |
| Original synthetic model summary table | `scripts/reproduce_tables.py` | Recomputes 240 saved summary rows from 1,260 per-replicate metric rows; this is not refitting the 100 parent cohorts |
| Other archived synthetic stress/temporal/stream tables | `results/synthetic_archive/` | Retained as evidence; the table script identifies copied aggregates rather than falsely claiming recomputation |
| All original simulation retraining and stress campaigns | Not automated end-to-end in this release | Historical optimizer schedules, replicate protocols and all stress runners are not packaged as an exact replay campaign |
| Restricted clinical development benchmark | Not distributed | No clinical inputs, private checkpoints, patient-level outputs, or clinical-derived aggregate tables are bundled |
| New TD-VAE/TabDDPM independent simulations | Not paper evidence | Added models were not run in the original independent simulation campaign; new synthetic runs are new experiments |

## Preserved model definitions

- HVar: three endpoint heads (16/32/16 hidden units), five latent dimensions per head, KL weights .01/.01/1, fixed history/mask context. HVar is not TD-VAE.
- TD-VAE: single-level temporal variational objective, GRU belief, Gaussian belief/smoothing/transition, duration input, Gaussian decoder. Clinical adaptation rather than replication of the original visual hierarchy.
- TabDDPM: ten continuous + five categorical fields, [128,512] MLP, 1,000 cosine steps, sampled Gaussian + multinomial score. No extra week-1 NRS field.
- Conditional diffusion: existing CSDI-style adapter, four residual layers, 64 channels, eight heads, 50 quadratic-schedule steps, beta_end=.5, history-only conditioning.
- Static DDPM and classical models retain their established current-target definitions.

The portable interface selects checkpoints on validation, records final configuration, and uses fixed common-random-number scoring. It standardizes on CPU and presents one API. Small differences in validation checkpoint timing, framework versions, data generator seeds, batching, and budget profiles mean **no historical checkpoint parity is asserted**. Do not label `paper_scale_synthetic.json` as exact paper reproduction.

## Scoring precision

The paper's added TabDDPM analysis initially used 20 score terms; validation-bank instability led to a disclosed development-stage follow-up using 2,048. It did not retrain weights. The fast tutorial uses 128 terms for runtime only and does not claim the same stability. `profile='paper'` uses 2,048. For a new dataset, precision should be assessed on validation independently of query labels.

## Evidence and environments

See `verification/verification.json` for the actual checks executed for this release. The test suite validates role separation, train-only scaling, target exclusion, missingness abstention, TD-VAE objective decomposition, checkpoint replay and row-order tolerance. The optional backend was byte-checked against the project's existing source and then tested on freshly generated synthetic data.

Default tutorial numerical versions match the executed Python 3.10 kernel. Historical reference core tests used Torch 2.2.0 / NumPy 1.26.4. The first-use audit additionally extracted the ZIP, installed the documented dependencies from scratch in an isolated Python 3.10 environment on macOS Apple Silicon, executed the notebook, and ran all eight current models with plot exports. The optional backend was fetched using the documented script and tested with Torch 2.7.1. See `verification/FIRST_USE_AUDIT.md` and the resolved dependency snapshot. Existing environments were not modified. Other platforms were not freshly executed, and no cross-platform numerical identity is claimed.

Independent simulation summaries are analyzed by cohort. Multiple training seeds and injection realizations of one cohort are not independent clinical replicates. Existing clinical tables in the manuscript cannot be reproduced without separately authorized access to their source data, which this repository does not provide.
