# Longitudinal anomaly detection: reproducible experiments

A research companion for **A Generative Modeling Framework for Prospective Anomaly Detection in Longitudinal Clinical Trial Data**. This repository makes the existing model implementations callable, explains installation, and demonstrates fitting → validation → calibration → evaluation on **fully synthetic** longitudinal data.

**Start here:** [installation, package by package](docs/INSTALL.md) → [executed tutorial](notebooks/tutorial.ipynb) → [model/API guide](docs/MODELS.md) → [reproducibility boundaries](docs/REPRODUCIBILITY.md). [中文入口](README.zh-CN.md).

There are no clinical records, private weights, patient-level clinical scores, reserved validation data, or clinical-data-derived aggregate result files in this release candidate. The figures displayed below are synthetic. No online repository has been created or published by preparing these files.

## Quick start

Use Python **3.10** in a new environment. Run from this repository's root.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install **one** PyTorch command for your system:

**Linux / Windows CPU:**

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
```

**macOS Apple Silicon:**

```bash
python -m pip install torch==2.7.1
```

Then, on either platform:

```bash
python -m pip install -r requirements.txt -r requirements-notebook.txt
python -m pip install --no-deps -e .
python -m pip check
python -m longad doctor
python -m unittest discover -s tests -v
python -m longad run --config configs/demo.json --output outputs/demo_001
```

For Windows activation, macOS Intel compatibility, optional diffusion setup, and troubleshooting, follow [INSTALL.md](docs/INSTALL.md). Do not run both alternative Torch installation commands. GPU is not required; the audited interface deliberately runs on CPU.

Open the tutorial:

```bash
python -m ipykernel install --sys-prefix --name longad --display-name "Python (longad)"
python -m jupyter lab notebooks/tutorial.ipynb
```

Select **Python (longad)**, then **Restart Kernel and Run All Cells**. The distributed notebook already contains executed outputs. Its default short fits demonstrate software behavior; they are **not the paper's performance estimates**.

## What is runnable?

| Model | Information and score | Included / extra setup |
|---|---|---|
| HVar | Earlier visits + masks → predictive-mean residual | Included |
| TD-VAE | Causal belief + latent jump model → predictive-mean residual | Included; single-level clinical adaptation |
| TabDDPM | Complete mixed-type 15-field trajectory → sampled mixed diffusion loss | Included; upstream MIT notice retained |
| Static DDPM | Current three endpoints → one-step reconstruction discrepancy | Included |
| Mahalanobis | Current endpoints → shrinkage covariance distance | `scikit-learn` |
| Isolation Forest | Current endpoints → negative normality score | `scikit-learn` |
| LOF | Current endpoints → novelty-mode negative normality score | `scikit-learn` |
| Conditional diffusion | History + masks → current-target reverse diffusion residual | Optional hash-checked IMDiffusion backend; see installation guide |

HVar is **not TD-VAE**. The conditional diffusion predictor is **not TabDDPM**. The package does not introduce a fusion model. Original retrospective VAE definitions are retained in `longad.legacy`, but are not inserted into the week-12 comparison because their original eleven-field task includes a later visit.

## Three different reproduction goals

1. **Learn and run:** `notebooks/tutorial.ipynb` trains fresh synthetic examples and generates trajectories, validation curves, ROC/PR curves, and missingness coverage plots.
2. **Recalculate reported synthetic evidence:**
   ```bash
   python scripts/reproduce_tables.py --output outputs/archived_tables_001
   python scripts/plot_archived_results.py --output outputs/archived_figures_001
   ```
   The first command recalculates means/MCSEs for the archived model-summary rows and checks them against saved values. The other copied aggregate tables are identified as copied, not recomputed. This is analysis reproduction, not retraining.
3. **Run longer fresh experiments:**
   ```bash
   python -m longad run --config configs/paper_scale_synthetic.json --output outputs/long_run_001
   ```
   This uses larger, paper-scale budgets on a **new synthetic cohort**. It does not recreate the restricted clinical benchmark or the exact archived 100-cohort simulation campaign. There is no claim that demo rankings or metrics equal paper results.

Output directories must be new. Each run records configuration, library versions, training curves, selected checkpoints, preprocessing, synthetic split IDs, scores, ranks, metrics, and figures. `outputs/` and weights are excluded from Git by default.

## Example plots

![Fresh synthetic demonstration](figures/roc_pr.png)

![Published synthetic simulation analysis](figures/archived_simulation_detection.png)

The first figure is generated by the executed tutorial. The second recalculates display values from archived independent synthetic experiments. TD-VAE and TabDDPM were **not** evaluated in those archived independent cohorts.

## Repository map

```text
configs/                  Short demo, longer synthetic run, optional-backend smoke
notebooks/tutorial.ipynb  Executed, self-contained walkthrough with plots
src/longad/               Models, fitting API, data generator, calibration, plotting
scripts/                  Recompute tables, plot archive, fetch optional backend
results/synthetic_archive/ Original synthetic per-replicate aggregate evidence
results/tutorial/         Small synthetic demo summary (not private row data)
figures/                  Tutorial and archived-simulation plots
tests/                    Formula, role separation, masking, checkpoint contracts
docs/                     Installation, model calls, scope, data, release notes
verification/             Actual checks and environment records
```

## Release status and citation

This is a **local publication candidate**. The project owners have not selected an open-source license for the new project code; no rights are silently assigned here. Third-party TabDDPM retains its license. The optional IMDiffusion source is fetched separately and is not redistributed. See [LICENSE_STATUS.md](LICENSE_STATUS.md) and [THIRD_PARTY.md](THIRD_PARTY.md).

Paper bibliography entries are in `references.bib`; `CITATION.cff` identifies this software without inventing a DOI or public repository URL. See [release instructions](docs/RELEASE.md) before creating a remote repository.

[Clean-install audit and tested platforms](verification/FIRST_USE_AUDIT.md).
