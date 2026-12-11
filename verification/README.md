# Verification records

`FIRST_USE_AUDIT.md` and `first_use_checks.json` describe the clean-install audit of version 0.2.1. `first_use_environment.txt` records the resolved package versions. The delivered notebook and tutorial figures were regenerated in this clean environment.

`verification.json` retains earlier preparation checks (including historical numerical-environment and wheel checks), with a pointer to the new audit; those historical checks are not represented as new wheel tests. The release manifest is regenerated after changes. The current GitHub publication omits the optional `.github/workflows/tests.yml` and `.gitignore` at the owner's request. No automated GitHub Actions test run is claimed. Tests can be run manually using the documented commands. The earlier audit records describe preparation before the owner published the repository; their statements about no remote publication are historical, not the current repository status.
