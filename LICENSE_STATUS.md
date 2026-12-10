# License and third-party rights

## Project license

The original project code and accompanying documentation are licensed under the MIT License, copyright (c) 2026 L1feiyu. See [LICENSE](LICENSE) for the complete terms. The software is provided without warranty, as stated in that license.

## Third-party components

Bundled TabDDPM files retain their upstream MIT license in [src/longad/vendor/tab_ddpm/LICENSE.md](src/longad/vendor/tab_ddpm/LICENSE.md). Preserve their copyright and license notices when redistributing them. Source comments identifying adapted third-party components are also retained.

Installed Python dependencies remain subject to their respective licenses; this project's MIT license does not replace those terms.

## Optional IMDiffusion backend

The inspected upstream IMDiffusion snapshot has no explicit project license. Its source is not included in this repository or the distributed package. The optional setup script downloads a pinned upstream revision and verifies its identity for reproducibility.

This project's MIT license does not apply to that external source. Public availability and hash verification do not establish permission to redistribute it; obtain any necessary permission separately.

## Data and model artifacts

No clinical data, private model weights, patient-level clinical outputs, or reserved validation records are distributed or licensed by this repository. Included examples and result files concern synthetic data.

See [THIRD_PARTY.md](THIRD_PARTY.md) for component provenance and third-party notices.
