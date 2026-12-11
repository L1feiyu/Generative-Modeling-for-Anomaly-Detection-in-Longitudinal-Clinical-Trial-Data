# Maintaining the public repository

The repository is published at:
https://github.com/L1feiyu/Generative-Modeling-for-Anomaly-Detection-in-Longitudinal-Clinical-Trial-Data

Original project code and accompanying documentation use the MIT License. Preserve all third-party notices. The optional IMDiffusion backend remains external and is not covered by the project's MIT license.

## Before an update

Review the changed files and keep all documentation in English. Preserve the distinction between synthetic demonstrations, archived synthetic analysis, and the undistributed clinical benchmark.

Do not upload clinical inputs, private weights, patient-level results, reserved validation data, credentials, local environments, downloaded optional source, or Python caches.

The owner has chosen not to include `.gitignore` or GitHub Actions configuration for now. Neither is required to run the tutorial. File exclusion is therefore manual, and no automatic hosted test execution is implied. Do not use an unrestricted `git add .`.

## Validation

After documentation-only changes, check links and the publication file list. When implementation or dependencies change, run appropriate checks in the installed environment:

```bash
python -m pip check
python -m unittest discover -s tests -v
python scripts/reproduce_tables.py --output outputs/release_tables_001
python scripts/execute_tutorial.py --output outputs/release_notebook.ipynb --kernel longad
```

Use unused output paths. Optional diffusion needs its separately documented setup.

## Update the file manifest

After reviewing the intended publication files:

```bash
python scripts/check_release.py --write-manifest
python scripts/check_release.py
```

The checker uses an allowlist and validates the selected files and notebook outputs. It does not establish permission to publish arbitrary newly added data, and it is not a complete scanner of all files already tracked by Git. Review the actual repository tree separately for unwanted files.

The current manifest includes LICENSE. Historical audit records describe the environments and checks performed at the time; documentation updates do not imply that the scientific experiments were rerun.
