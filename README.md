# Code and derived evidence: event-level evaluation of continuous mmWave radar fall detection

This repository contains **analysis code and derived data only** for a study of monitoring scope, alarm attribution, decision-time allowance, and missing observations in continuous millimeter-wave radar fall detection.

It intentionally does **not** contain the manuscript, title page, author identity, e-mail address, affiliation, citation metadata, or journal submission files. Raw third-party sensor recordings and annotations are not redistributed here.

## Contents

| Path | Description |
|---|---|
| `code/home/` | Research code for the mm-ADL/mm-ADL-Home point-cloud analyses |
| `code/bathroom/` | Code for the independent bathroom FMCW radar protocol re-examination |
| `data/derived/home/` | Aggregate tables and audit inputs supporting the home-domain results |
| `data/derived/home_measurement_audits/` | Leave-one-participant-out and annotation-boundary sensitivity outputs |
| `data/derived/bathroom/run_20261228_03/` | Complete frozen final bathroom run: scores, rule outputs, event lists, summaries, and audits |
| `figures/` | Seven final figures generated from the frozen evidence |
| `_figure_src/` | Evidence ledgers, final home-domain plotting code, label map, and author-prepared decision-time inputs |
| `make_v16_external_figures.py` | Regenerates the two final external-recheck figures from frozen evidence |
| `v16_figures_manifest.json` | Figure-to-source bindings and checksums |
| `FILE_MANIFEST.csv` | Byte size and SHA-256 of every file in this release |
| `CHECKSUMS.sha256` | SHA-256 list in standard `sha256sum` format |

## Public source datasets

The raw source data remain with their public publishers:

- **mm-ADL:** https://doi.org/10.5281/zenodo.22405011
- **mm-ADL-Home:** https://doi.org/10.5281/zenodo.23456178
- **Independent bathroom FMCW radar dataset:** https://doi.org/10.5281/zenodo.23087458 (published under CC BY 4.0)

These files are derived analysis artifacts, not a replacement for those records. Upstream data and annotation licences continue to apply. No new human data were collected, and no raw participant recordings, sensitive arrays, credentials, or private tokens are included.

## Scope of the code snapshot

- `code/home/` is a research-code snapshot of 116 releaseable files after removing four manuscript-production/reference-formatting helpers that were outside the analysis scope.
- `code/bathroom/` contains the 12 releaseable files of the bathroom re-examination.
- `data/derived/home/` contains the unique frozen tables referenced by `_figure_src/v11_evidence_ledger.json`; the original full experiment working directory was about 2.3 GB and is not needed to inspect the published aggregates.
- `data/derived/bathroom/run_20261228_03/` contains all 104 files from the final run, not a selected subset. The incomplete first two run attempts are excluded.
- The core analysis and other exploratory scripts in `code/home/` are retained as a research snapshot; not every historical development script is needed to reproduce the final manuscript numbers.

The archived scripts retain their original research-workflow variable names and paths. The two final external-figure panels can be regenerated from this directory with Python 3.12, NumPy, pandas, and Matplotlib:

```powershell
python make_v16_external_figures.py
```

In the archival environment (Python 3.12.14, NumPy 2.3.5, pandas 3.0.1, Matplotlib 3.11.2) this deterministically reproduces `figures/fig6_external_replication.png` and `figures/fig7_budget_resolution_tolerance.png`.

## Measurement definitions to keep in mind

- **Home analyses:** an alarm episode's active coverage interval ends at its last threshold exceedance.
- **Bathroom re-examination:** an episode's coverage endpoint is 0.2 s after its last qualifying score; each valid decision score contributes 0.2 s of exposure in both settings.
- **Home monitoring scopes:** all three required a finite score and at least one radar observation among the 40 grid positions. The all-candidate scope imposed no annotation requirement. Continuously valid additionally required valid activity annotations at all 40 positions. Retained-annotation included only continuously valid windows whose endpoint had a binary label after the fall labels were extended by 1 s. Neither annotation-based scope required radar observations at all 40 positions.
- **Bathroom training:** after quality control, 24 P01 recordings were used: 13 with the shower off and 11 with the overhead shower on. The alarm rule was selected on 15 separate P01 side-spray recordings. The 33 P02 recordings from one held-out participant with falls comprised 12 recordings with 301 falls and 21 fall-free recordings that still provided monitoring time.
- **Bathroom alarm rates:** the 232 fixed P02 episodes comprised 214 event-associated and 18 non-event episodes over 1.173167 h of effective exposure. The latter comprised 14 confirmed false alarms, 0 recovery-associated, and 4 attribution-indeterminate episodes. The four rates were 11.93, 0.00, 3.41, and 15.34 alarms/h, respectively. The 232 episode count is not an hours denominator.
- The frozen strict-protocol results remain primary. Budget-resolution, coverage-tolerance, and nominal-end clipping checks are post hoc measurement analyses.

## Result and integrity notes

- The independent bathroom analysis used one held-out participant with falls and a separately trained HGB on a range–Doppler representation. It does not validate the original point-cloud model or establish population or clinical validity.
- `FILE_MANIFEST.csv` covers all staged files except itself, `CHECKSUMS.sha256`, and Git metadata. Check the checksum list from this directory with `sha256sum -c CHECKSUMS.sha256` or `Get-FileHash -Algorithm SHA256`.
- No manuscript PDF/DOCX, personal contact details, or author identity files are part of this clean package.
- `LICENSE` states the MIT terms for author-created code; `LICENSE-DATA.md` states the CC BY 4.0 terms for author-owned derived data and figures. Third-party raw data are not relicensed.

For reproducibility questions or corrections, please use the repository issue tracker.
