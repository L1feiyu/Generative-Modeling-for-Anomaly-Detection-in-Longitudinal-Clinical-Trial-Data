# Generative Modeling for Anomaly Detection in Longitudinal Clinical Trial Data

A research companion for **A Generative Modeling Framework for Prospective Anomaly Detection in Longitudinal Clinical Trial Data**.

This repository provides callable model implementations, documented installation instructions, and an executable tutorial for anomaly detection in longitudinal efficacy data. It demonstrates a complete workflow:

**Synthetic data → training → validation → calibration → anomaly scoring → evaluation and visualization**

The main methodological focus is using generative models to construct an individualized reference from earlier observations and assess departures at a new visit. The repository also includes temporal and joint-trajectory models, static generative models, and classical anomaly detectors for comparison.

**All distributed example data, result tables, and figures concern synthetic data.** Clinical records, private model weights, patient-level clinical outputs, clinical-data-derived aggregate tables, and reserved validation data are not included.

## Start here

| Your goal | Where to start |
|---|---|
| Install the environment | [Installation guide](docs/INSTALL.md) |
| Run an example and generate plots | [Tutorial notebook](notebooks/tutorial.ipynb) |
| Understand and call each model | [Model and API guide](docs/MODELS.md) |
| Understand the required input format | [Data contract](docs/DATA.md) |
| Check what can actually be reproduced | [Reproducibility scope](docs/REPRODUCIBILITY.md) |
| Review installation and execution checks | [First-use audit](verification/FIRST_USE_AUDIT.md) |

## 1. Download the repository

On the GitHub repository page, select **Code → Download ZIP**, then extract the archive.

Alternatively, clone the repository:

```bash
git clone https://github.com/L1feiyu/Generative-Modeling-for-Anomaly-Detection-in-Longitudinal-Clinical-Trial-Data.git
cd Generative-Modeling-for-Anomaly-Detection-in-Longitudinal-Clinical-Trial-Data
```

For a ZIP download, open a terminal in the extracted directory containing:

```text
README.md
pyproject.toml
requirements.txt
src/
notebooks/
```

Run the commands below from that directory.

## 2. Install the environment

Use **Python 3.10** in a separate environment. The clean-install audit used Python 3.10.18 on macOS Apple Silicon.

The implementation runs on **CPU**; a GPU is not required. CUDA and MPS execution have not been certified by this release.

### Create and activate an environment

**macOS / Linux:**

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

**Windows PowerShell:**

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Keep this terminal open and the environment activated for the remaining steps.

### Install PyTorch

Choose **one** command for your platform.

**Linux / Windows CPU:**

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
```

**macOS Apple Silicon — M-series:**

```bash
python -m pip install torch==2.7.1
```

**Intel macOS:** use the separate historical environment described in [INSTALL.md](docs/INSTALL.md), including its compatible Torch and NumPy versions. Do not mix the default and historical numerical requirement files.

### Install the remaining packages

For the default environment:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-notebook.txt
python -m pip install --no-deps -e .
python -m pip check
```

The local package is installed as `longitudinal-anomaly-research` and imported in Python as `longad`. You do not need to install a separate package named `longad` from PyPI.

The `--no-deps` option preserves the versions installed in the preceding steps; use it only after installing PyTorch and the requirement files.

### What the packages do

| Package | Role |
|---|---|
| PyTorch | Neural networks, training, sampling, and model checkpoints |
| NumPy | Arrays, random-number generation, masks, and numerical operations |
| pandas | Result tables and summaries |
| SciPy | Statistical calculations and uncertainty summaries |
| scikit-learn | Classical anomaly detectors and evaluation metrics |
| joblib | Serialization of classical estimators |
| Matplotlib | Tutorial plots and PNG/PDF exports |
| JupyterLab | Interactive notebook interface |
| ipykernel | Python execution kernel for Jupyter |
| nbformat / nbclient | Notebook validation and programmatic execution |
| tqdm | Additional dependency for the optional conditional diffusion backend |

Exact direct-dependency versions and package-specific instructions are documented in [INSTALL.md](docs/INSTALL.md). The resolved clean-install environment is recorded in [first_use_environment.txt](verification/first_use_environment.txt).

### Check the installation

```bash
python -m longad doctor
python -m unittest discover -s tests -v
```

The tests cover important implementation contracts, including data-role separation, train-only preprocessing, temporal information restrictions, missingness behavior, and checkpoint replay.

## 3. Run the tutorial

Register a kernel inside the active environment and start JupyterLab:

```bash
python -m ipykernel install --sys-prefix --name longad --display-name "Python (longad)"
python -m jupyter lab notebooks/tutorial.ipynb
```

In JupyterLab:

1. Open `tutorial.ipynb`.
2. Select the **Python (longad)** kernel.
3. Choose **Restart Kernel and Run All Cells**.

The notebook already contains executed example outputs, but running it again generates a fresh local demonstration.

### What the tutorial includes

The default tutorial runs **HVar, TD-VAE, TabDDPM, and LOF** and demonstrates:

- Synthetic longitudinal data generation.
- Separate training, validation, calibration, and query roles.
- Controlled anomaly injection into query records.
- Model fitting and calibrated anomaly scoring.
- Detection metrics and unmodified-record alert fractions.
- Missingness-related scoring coverage.
- Checkpoint saving and loading.
- ROC and precision–recall curves.
- Synthetic trajectories and validation curves.
- Replotting archived independent simulation summaries.

Five figure groups are displayed in the notebook. Exported figures are saved as PNG and PDF files.

**The short tutorial fits demonstrate software operation. They are not the paper's final performance estimates and do not establish model convergence.**

### Run the notebook without opening a browser

```bash
python scripts/execute_tutorial.py --output outputs/tutorial_executed.ipynb --kernel longad
```

Choose an unused output filename. Existing output notebooks are intentionally preserved.

## 4. Included models

| Model | Information used | Anomaly score / role |
|---|---|---|
| **HVar** | Earlier visits and observation masks | Historical variational prediction followed by a predictive-center residual |
| **Conditional diffusion** | Earlier visits and observation masks | Reverse-diffusion prediction followed by a predictive-center residual |
| **TD-VAE** | Causal longitudinal history | Belief representation, latent jump transition, and decoded prediction |
| **TabDDPM** | Complete mixed-type trajectory, including the current visit | Sampled continuous/categorical diffusion-loss score |
| **Static DDPM** | Current endpoints | One-step reconstruction discrepancy |
| **Mahalanobis** | Current endpoints | Shrinkage-covariance distance |
| **Isolation Forest** | Current endpoints | Native anomaly score |
| **LOF** | Current endpoints | Novelty-mode local density score |

These methods use different information and scoring objectives. Their comparison is not a matched-compute, architecture-only experiment.

### Model naming

- **HVar is not TD-VAE.** It is the historical variational predictor used in the main conditional-model investigation.
- The included **TD-VAE** is a single-level clinical adaptation with a temporal variational objective, not a reproduction of every architectural component in the original visual-data implementation.
- **Conditional diffusion is not TabDDPM.** It predicts current targets from historical context.
- **TabDDPM** scores a mixed continuous/categorical trajectory representation that includes the current visit.
- The optional conditional diffusion backend is a **CSDI-style target-conditional adaptation**, not a reproduction of the complete upstream IMDiffusion anomaly-detection pipeline.
- Earlier retrospective VAE definitions remain available in `longad.legacy`. Their original eleven-feature task includes a later visit and is outside the main five-visit comparison.
- No fusion or ensemble model is introduced by this repository interface.

See [MODELS.md](docs/MODELS.md) for architectures, objectives, scoring definitions, and computational budgets.

## 5. Call the models

### Minimal Python example

```python
from longad import Detector, make_cohort

cohort = make_cohort(seed=42)

model = Detector(
    "tdvae",
    seed_value=42,
    profile="demo",
)

model.fit(
    cohort["train"],
    cohort["validation"],
    cohort["train_id"],
    cohort["validation_id"],
)

model.calibrate(
    cohort["calibration"],
    cohort["calibration_id"],
)

result = model.evaluate(
    cohort["test"],
    cohort["test_id"],
    alpha=0.05,
)

print(result["scores"])
print(result["pvalues"])
print(result["eligible"])
print(result["alerts"])
```

Supported model names are:

```text
hvar
tdvae
tabddpm
ddpm
mahalanobis
isolation_forest
lof
diffusion
```

The `diffusion` option requires the additional setup described below.

### Run all seven built-in current-benchmark models

```bash
python -m longad run --config configs/demo.json --models hvar tdvae tabddpm ddpm mahalanobis isolation_forest lof --output outputs/all_builtin_001
```

This command trains, calibrates, evaluates, and exports plots for the selected models.

### Optional conditional diffusion

Follow the [optional backend installation instructions](docs/INSTALL.md) first. They explain the additional dependency, pinned source revision, hash verification, and `LONGAD_IMDIFFUSION` configuration.

Then run:

```bash
python -m longad run --config configs/diffusion_smoke.json --output outputs/diffusion_smoke_001
```

This is a small software smoke test with two training epochs and eight sampling paths. It is not a performance or convergence experiment.

The external IMDiffusion source is not bundled, and this project's MIT license does not grant rights to that external source.

## 6. Data and evaluation protocol

The main interface expects arrays shaped as:

```text
(subjects, 5 visits, 3 endpoints)
```

The nominal visit order is:

```text
0, 2, 4, 8, 12
```

The endpoint order is:

```text
EASI, NRS, IGA
```

The synthetic generator produces illustrative endpoint-like values. It is not a clinically validated disease model.

Use `NaN` for missing observations. IGA values must follow the categorical format described in [DATA.md](docs/DATA.md).

### Separate data roles

| Role | Purpose |
|---|---|
| Training | Fit preprocessing and model parameters |
| Validation | Select checkpoints and assess development choices |
| Calibration | Construct the reference score distribution |
| Query / test | Evaluate new records without refitting |

Subject IDs must be disjoint across these roles. The software checks the identifiers provided by the caller; it cannot establish whether incorrectly labeled records belong to the same person.

### Interpreting outputs

- `scores`: model-specific anomaly scores.
- `pvalues`: conservative upper-tail calibration ranks.
- `eligible`: whether the required observations are available for scoring.
- `alerts`: whether an eligible record crosses the selected threshold.

A calibration rank is **not the posterior probability that a record is erroneous**.

A record that cannot be scored is an abstention, not a normal observation. Report coverage alongside detection.

### Synthetic anomaly labels

Controlled injections provide known modifications for evaluation. These labels identify modified records, not clinically adjudicated data errors.

Higher detection alone does not establish a better detector. Interpret it together with unmodified-record alert burden, precision, anomaly prevalence, and scoring coverage.

## 7. What can be reproduced?

This repository distinguishes three goals.

### A. Run the teaching workflow

The tutorial generates new synthetic data, fits short-budget models, evaluates injected modifications, and produces figures.

This verifies an executable workflow rather than reproducing the paper's clinical results.

### B. Recalculate archived synthetic summaries

```bash
python scripts/reproduce_tables.py --output outputs/archived_tables_001
python scripts/plot_archived_results.py --output outputs/archived_figures_001
```

The table script recomputes and checks **240 model-summary rows from 1,260 per-replicate metric rows**.

Other retained aggregate tables are explicitly identified as copied summaries rather than independently recomputed results.

This is analysis reproduction from archived synthetic results, not retraining of the original independent cohorts.

### C. Run longer fresh synthetic experiments

```bash
python -m longad run --config configs/paper_scale_synthetic.json --output outputs/long_run_001
```

This uses larger computational budgets on a new synthetic cohort. It does not recreate the restricted clinical benchmark or exactly replay every archived simulation campaign.

TD-VAE and TabDDPM were not evaluated in the archived independent simulation cohorts. Fresh runs of these models must not be presented as results from that earlier campaign.

See [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for the complete boundaries.

## 8. Example figures

### Fresh synthetic tutorial

![ROC and precision–recall curves from the synthetic tutorial](figures/roc_pr.png)

These curves come from the short tutorial fits. They illustrate the evaluation workflow and should not be interpreted as paper-level performance estimates.

### Archived independent simulations

![Archived independent synthetic simulation analysis](figures/archived_simulation_detection.png)

This figure uses archived independent synthetic experiments. Error bars represent Monte Carlo standard errors across cohorts. TD-VAE and TabDDPM are not part of those archived comparisons.

## 9. Outputs and checkpoints

Each experiment writes results to its specified output directory. Depending on the workflow, these include:

- Configuration and environment information.
- Training histories and selected checkpoints.
- Fitted preprocessing and calibration state.
- Synthetic cohort information.
- Scores, metrics, and coverage summaries.
- PNG and PDF figures.

Use a new output directory for each run. Existing results are intentionally preserved.

Saved model files are inference checkpoints; they are not optimizer-resume checkpoints.

Do not commit private data, patient-level outputs, private checkpoints, credentials, or local environments. Review files explicitly before uploading; do not assume that local outputs are automatically excluded from Git.

## 10. Repository structure

```text
configs/                     Demo and longer-run configurations
docs/                        Installation, models, data, and reproducibility
figures/                     Synthetic tutorial and archived-result figures
notebooks/
  tutorial.ipynb             Executed tutorial with embedded plots
results/
  synthetic_archive/        Archived synthetic experiment tables
  tutorial/                 Synthetic tutorial summaries
scripts/                     Execution, plotting, and verification tools
src/
  longad/                    Model interfaces and implementations
tests/                       Implementation contract tests
verification/                Audit reports and environment records

pyproject.toml               Local package configuration
requirements.txt             Default numerical dependencies
requirements-notebook.txt    Notebook dependencies
requirements-diffusion.txt   Optional backend dependency
requirements-reference.txt  Historical numerical environment
LICENSE                      Project MIT license
LICENSE_STATUS.md            Scope and third-party licensing notes
THIRD_PARTY.md               Third-party provenance and notices
CITATION.cff                 Software citation metadata
references.bib               Research bibliography
RELEASE_MANIFEST.json        File manifest for this distribution
```

## 11. Verification and known limits

The first-use audit extracted the publication package and installed the documented dependencies in a new isolated environment.

On **macOS Apple Silicon with Python 3.10.18**, the following passed:

- Dependency consistency checks.
- JupyterLab startup.
- All nine tutorial code cells and five embedded figure groups.
- Training, calibration, scoring, and PNG/PDF export for all eight current models, including the optional conditional diffusion backend.
- A separate legacy VAE software smoke test.
- All six core contract tests.
- Recalculation of the archived synthetic model-summary table.

Windows, Linux, Intel macOS, and Python 3.11 were not freshly executed during that audit. Documented installation alternatives are not cross-platform execution certification.

These checks establish software operation, not clinical effectiveness, universal model superiority, or exact cross-platform numerical equality.

See the [first-use audit](verification/FIRST_USE_AUDIT.md) for details.

`RELEASE_MANIFEST.json` records the selected files in this distribution. It was refreshed after the English-only documentation and licensing review. Later edits can make the strict manifest check fail; regenerate it only after reviewing the changed files. This check is separate from installation, model tests, and notebook execution.

## 12. Troubleshooting

| Problem | What to check |
|---|---|
| `ModuleNotFoundError: longad` | Activate the intended environment and run `python -m pip install --no-deps -e .` from the repository root after installing dependencies |
| Notebook uses the wrong Python | Select **Python (longad)** and inspect the notebook's environment output |
| PyTorch installation fails | Check your Python version, operating system, and processor architecture; see `docs/INSTALL.md` |
| Existing output directory error | Choose a new output path |
| Conditional diffusion cannot start | Complete the optional dependency and backend configuration |
| First plot takes longer to appear | Matplotlib may be building its initial font cache |
| Results differ from archived figures | Short tutorial fits and archived simulations are different experiments |
| Some records have no score | Inspect `eligible` and missingness; abstention is intentional when required observations are absent |

For a reproducible bug report, include the command, model/configuration, Python version, output of `python -m longad doctor`, and the error message. Do not include private clinical records or credentials.

## 13. License and citation

The original project code and accompanying documentation are licensed under the [MIT License](LICENSE), copyright (c) 2026 L1feiyu.

MIT permits use, modification, and redistribution, including commercial use, subject to its terms and preservation of the applicable copyright and license notices. The software is provided without warranty.

Third-party components retain their own licenses and notices. Bundled TabDDPM code retains its upstream MIT license. The optional IMDiffusion source is not distributed with this repository, and the project's MIT license does not apply to that external source.

See [LICENSE_STATUS.md](LICENSE_STATUS.md) and [THIRD_PARTY.md](THIRD_PARTY.md).

If you use this software in research, please cite the project using `CITATION.cff` and acknowledge the relevant upstream methods. Research bibliography entries are provided in `references.bib`.
