# Project rights status

No new open-source license is assigned to the original project code by this packaging step. The project owners must choose an appropriate license and confirm the authority to distribute their contributions before public release. Until then this folder is a **release candidate**, not a claim that all project code is licensed for public reuse.

Bundled TabDDPM files retain their upstream MIT license in `src/longad/vendor/tab_ddpm/LICENSE.md`. Source comments identifying adapted third-party components are retained. Other installed Python libraries are dependencies, not bundled copies.

The optional IMDiffusion snapshot has no explicit project license in the inspected repository. Its source is **not included** in this repository, wheel, or ZIP. An explicit reader-run script fetches the public source to a Git-ignored directory and verifies its identity for reproducibility. Public visibility and download availability are not asserted to grant redistribution rights. Confirm permissions separately before distributing that source.

No clinical data, private weights or reserved validation records are licensed or released by this artifact. See THIRD_PARTY.md and docs/RELEASE.md.
