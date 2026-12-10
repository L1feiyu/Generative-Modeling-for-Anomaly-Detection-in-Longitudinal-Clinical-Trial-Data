# Third-party sources

## TabDDPM — included under upstream notice

- Source: https://github.com/yandex-research/tab-ddpm
- Paper: https://proceedings.mlr.press/v202/kotelnikov23a.html
- Included from the project's existing audited vendor copy: `__init__.py`, `modules.py`, `utils.py`, `gaussian_multinomial_diffsuion.py`.
- MIT license: Copyright (c) 2022 Akim Kotelnikov, retained verbatim at `src/longad/vendor/tab_ddpm/LICENSE.md`.
- These are code-vendored modules, not a separately installed PyPI package. Imports are package-relative. Original attribution comments (rtdl, guided diffusion, multinomial diffusion, and related adaptations) remain in the source. File hashes are listed in SOURCE_PROVENANCE.json.

## IMDiffusion — optional, not redistributed

- Source: https://github.com/17000cyh/IMDiffusion
- Fixed revision: `b6e07685a0d1ae714c4d7d9e6092d6edcc2e250d`
- `diff_models.py` SHA-256: `908b2779decbdd1f4788b43a532b6e0499ba806697b6fe35b2d8b6065c1df58c`
- `main_model.py` SHA-256: `c631ab9e2b5eb39087d2952b644e18c19abb2221e592235271422689f2d90002`
- Both files match the earlier project's conditional diffusion backend byte-for-byte. They are loaded only after explicit setup and checksum verification.
- The inspected snapshot has no explicit project license. No upstream datasets, pretrained checkpoints, or source files from this repository are bundled.
- The paper's model is a CSDI-style current-target adapter, not the full upstream anomaly detection pipeline or an ensemble.

## TD-VAE and other project implementations

The single-level TD-VAE objective follows Gregor et al., https://arxiv.org/abs/1806.03107 (version 3), with the explicitly documented clinical adaptations. It is the existing project implementation from the added-model experiment, not downloaded author code. HVar, static DDPM, synthetic generation and calibration are adapted from existing project modules. No new model class is introduced by this release preparation.
