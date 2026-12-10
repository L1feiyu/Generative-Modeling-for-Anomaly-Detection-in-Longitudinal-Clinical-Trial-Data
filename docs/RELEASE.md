# Publishing this prepared repository

This folder is a prepared local candidate; no remote was created or pushed. The ZIP and repository contain only the explicit release manifest, not the surrounding clinical project.

Before public publication, the project owners need to select a license for their contributions and resolve any institutional authorship/release requirements. No speculative license has been assigned. The optional unlicensed backend must stay external.

Validation commands:

```bash
python -m unittest discover -s tests -v
python scripts/reproduce_tables.py --output outputs/release_tables_001
python scripts/execute_tutorial.py --output outputs/release_notebook.ipynb --kernel longad
python scripts/check_release.py
```

When the owner is ready to publish, create an empty repository in their own GitHub account and use its actual URL (do not copy a fabricated example URL). From this folder:

```bash
git status --short
git add README.md README.zh-CN.md pyproject.toml requirements*.txt .gitignore .github configs docs notebooks src scripts tests results figures verification SOURCE_PROVENANCE.json THIRD_PARTY.md LICENSE_STATUS.md CITATION.cff references.bib RELEASE_MANIFEST.json
git diff --cached --stat
```

Inspect the staged files, commit with your own author identity, add the actual remote, and push. No command here stages `outputs/`, `external/`, clinical inputs, checkpoints, or the parent research project. If working from the ZIP rather than the prepared local Git directory, first run `git init -b main`.

`check_release.py` checks the explicit package boundary and notebook outputs, and verifies the release manifest. It cannot establish that newly added arbitrary data have publication authorization. After authorized edits, regenerate the manifest using `python scripts/check_release.py --write-manifest` and inspect the file list before committing.
