# Installation and package calls

## 0. Extract the ZIP and enter the repository

After extracting the downloaded ZIP, enter the **inner** directory containing `pyproject.toml`, `requirements.txt`, and `notebooks/` before running the commands below. For example:

```bash
unzip longitudinal-anomaly-detection_github.zip
cd longitudinal-anomaly-detection
```

On Windows, use Explorer's Extract All, then open PowerShell in that inner folder. Keep this shell open so environment activation remains in effect.

## 1. Create an isolated Python environment

The executed tutorial used Python 3.10.18. Supported metadata is Python 3.10–3.11; use **3.10** for the documented path. Do not use the operating system Python or mix conda environments.

macOS/Linux:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Windows PowerShell:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If Python 3.10 is not installed, install it from [python.org](https://www.python.org/downloads/) or create a conda environment with `conda create -n longad python=3.10` and `conda activate longad`; then use the same pip commands below. You do not need both venv and conda.

## 2. Install PyTorch for your platform

Only one of these alternatives is required. No torchvision or torchaudio is used.

Linux/Windows CPU:

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
```

macOS Apple Silicon (M-series):

```bash
python -m pip install torch==2.7.1
```

The repository uses CPU even if CUDA or MPS is available. GPU behavior is not certified. Consult the official [PyTorch previous-version instructions](https://pytorch.org/get-started/previous-versions/) for platform-specific wheels; do not assume the newest Torch will reproduce the historical results.

**macOS Intel / historical numerical environment:** use a separate Python 3.10 environment, install `torch==2.2.0` using the corresponding macOS wheel, and use `requirements-reference.txt` instead of `requirements.txt`. For Linux CPU the analogous command is `python -m pip install torch==2.2.0 --index-url https://download.pytorch.org/whl/cpu`. The reference file pins NumPy 1.26.4 because the old Torch/NumPy bridge is incompatible with NumPy 2 in this setup. Never install both numerical requirement files into one environment.

## 3. Install numerical, plotting, and notebook packages

Default tutorial environment:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-notebook.txt
python -m pip install --no-deps -e .
python -m pip check
```

`--no-deps` on the last command preserves the explicitly chosen numerical versions. It is appropriate only **after** installing the requirements and Torch. The package distribution name is `longitudinal-anomaly-research`; the Python import is `longad`. It is not necessary to find or install an unrelated package named `longad` from PyPI.

These are direct-dependency pins, not a full transitive lockfile. The first-use audit installed them from scratch in an isolated Python 3.10 virtual environment on macOS Apple Silicon and ran `pip check`. The exact resolved environment is recorded in `verification/first_use_environment.txt`. Linux, Windows, Intel macOS, and Python 3.11 were not freshly installed during that audit; their instructions are not cross-platform execution certification.

## 4. What each package does, and how it is called

| Install name | Default version | Purpose | Import / call used here |
|---|---:|---|---|
| `torch` | 2.7.1 | Neural networks, optimizers, reproducible noise, checkpoints | `import torch`; `Detector(...).fit(...)` |
| `numpy` | 2.2.6 | Arrays, synthetic RNG, masks, rank calculations | `import numpy as np`; `np.random.default_rng(...)` |
| `pandas` | 2.3.0 | Result tables and injection frames | `import pandas as pd`; `pd.read_csv(...)` |
| `scipy` | 1.15.3 | MCSE confidence intervals / diagnostic statistics | `from scipy.stats import t` |
| `scikit-learn` | 1.6.1 | LOF, Isolation Forest, Ledoit–Wolf, AUROC/AP | `from sklearn.metrics import roc_auc_score` |
| `joblib` | 1.5.1 | Classical checkpoint serialization and fingerprinting | `import joblib`; used by `Detector.save/load` |
| `matplotlib` | 3.10.3 | All tutorial figures and PNG/PDF exports | `import matplotlib.pyplot as plt`; `longad.plotting.plot_run(...)` |
| `nbformat` | 5.9.2 | Read/validate notebook files | `nbformat.read(path, as_version=4)` |
| `nbclient` | 0.8.0 | Execute tutorial from top to bottom | `NotebookClient(nb).execute()` |
| `ipykernel` | 6.29.5 | Python kernel selected in Jupyter | `python -m ipykernel install ...` |
| `jupyterlab` | 4.0.11 | Browser-based notebook editor | `python -m jupyter lab ...` |
| `tqdm` (optional) | 4.67.1 | Required by the upstream conditional diffusion backend | `from tqdm import tqdm` |
| `setuptools`, `wheel` | build tools | Build/install this local package | `python -m pip install setuptools wheel` if missing |

`argparse`, `json`, `pathlib`, `hashlib`, `unittest`, and `subprocess` are Python standard-library modules; **do not pip-install them**. YAML, TensorFlow, seaborn, OpenAI APIs, wandb, and cloud services are not required. TabDDPM is vendored with its MIT notice and imported relatively; there is no extra `pip install tabddpm` step.

## 5. Check installation and open the tutorial

```bash
python -m longad doctor
python -m unittest discover -s tests -v
python -m ipykernel install --sys-prefix --name longad --display-name "Python (longad)"
python -m jupyter lab notebooks/tutorial.ipynb
```

`--sys-prefix` installs the kernel specification inside the active virtual environment instead of altering a global user kernel. Launch Jupyter from this same activated environment. Select **Python (longad)**. If the notebook says `ModuleNotFoundError: longad`, install the project from its root in the same environment. The first notebook cell also recognizes a source checkout; it does not silently install dependencies.

For headless execution, without adding `nbconvert`:

```bash
python scripts/execute_tutorial.py --output outputs/tutorial_executed.ipynb --kernel longad
```

The notebook creates a new synthetic run directory each time and never overwrites archived results.

## 6. Optional conditional diffusion backend

The published upstream snapshot lacks an explicit project license. We do not bundle it. The backend used here was checked byte-for-byte against the existing project at revision `b6e07685a0d1ae714c4d7d9e6092d6edcc2e250d` of [IMDiffusion](https://github.com/17000cyh/IMDiffusion). This is the **CSDI-style target-conditional adaptation** in the paper, not a reproduction of the full upstream IMDiffusion anomaly pipeline.

Install Git if unavailable, then explicitly fetch the public source and verify its hashes:

```bash
python -m pip install -r requirements-diffusion.txt
python scripts/fetch_optional_backend.py --destination external/IMDiffusion
export LONGAD_IMDIFFUSION="$PWD/external/IMDiffusion"
python -m longad run --config configs/diffusion_smoke.json --output outputs/diffusion_smoke_001
```

PowerShell environment setting:

```powershell
$env:LONGAD_IMDIFFUSION = (Resolve-Path external/IMDiffusion).Path
```

The fetch command contacts only the public source repository; no study data are sent. `external/` is excluded from the release archive by the packaging allowlist. This repository currently has no `.gitignore`, so do not stage or upload that directory; exclusion from Git is not automatic. Runtime loading checks SHA-256 of both files and fails rather than substituting a different model. The model keeps four layers, 64 channels, eight heads, 50 steps, and beta_end=0.5 even in the smoke test; only training and sampling budgets are smaller.

## Troubleshooting

- **Wrong Python/kernel:** run `python -m longad doctor` in the terminal and the notebook's version cell; select the matching kernel.
- **Old Torch with NumPy 2:** create the separate reference environment using NumPy 1.26.4; do not downgrade a shared work environment.
- **No matching Torch wheel:** check Python version and CPU architecture; use the documented reference alternative for Intel macOS.
- **Output directory exists:** choose a new `--output` path. Existing results are intentionally preserved.
- **Missing `tqdm` / backend:** only conditional diffusion requires this optional setup. Other models and the main tutorial remain usable.
- **Read-only Matplotlib cache:** set `MPLCONFIGDIR` to a writable temporary directory.
- **Slow diffusion:** CPU reverse sampling is expensive. Start with `diffusion_smoke.json`; full 128-path experiments are separate long runs.
- **Notebook figures differ:** demo stochastic fits, software/hardware, and reduced budgets affect values. Archived synthetic aggregate verification uses numerical tolerances; exact cross-platform weight equality is not promised.
