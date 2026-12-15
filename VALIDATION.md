# Validation of the standalone folder

Validated on **15 December 2026**, using a fresh local virtual environment with
CPython 3.14.7 on macOS arm64. The tested pins are now consolidated directly in
`requirements.txt`; the earlier installation used the same versions through a
separate constraints file.
`pip check` found no broken dependencies. Evidence from these checks is in
`outputs/validation/`; generated evidence is excluded from Git.

## Code and results preserved

- All **23 scientific Python modules** are byte-identical to the source used
  before this layout change. The reporting module changed to handle the new
  paths and notebook provenance.
- Six of nine simulation code cells are byte-identical. The other three add
  local-import checks, notebook-source provenance, and a source-change check;
  scientific settings, calculations and plotting code are unchanged. The two
  empirical notebooks were combined in their original order. Changes to five
  empirical code cells concern setup, paths, raw-input verification and export
  provenance; data-cleaning and estimation calculations are unchanged.
- The combined empirical notebook completed from the four hash-verified TED
  archives. All **34 empirical CSV exports are byte-identical** to the preceding
  checked release, with no additional or missing CSV files.
- Manuscript text is unchanged. The checked paper has **166 passing checks**,
  a **184-row result ledger**, **603 inventoried numeral-bearing source lines**
  and **12 graphic assets** for its nine numbered figures. PDF compilation
  completed. These counts describe the checks' scope, not a proof of every
  mathematical statement; see the result map and verification limitations.

## Execution checks

- **582 tests passed**; `ruff check src scripts tests replicate.py` passed;
  the simulation smoke check passed. The lint scope is Python source files.
  The merged notebook retains two harmless duplicate imports from its original
  setup cells, which the broader `ruff check .` reports.
- All **33 empirical code cells** ran in order through an actual Jupyter kernel
  in the fresh environment after the import/provenance corrections. This took
  about 202 seconds; the canonical notebook file was unchanged by execution.
  The earlier command-line execution also completed successfully. Jupyter's
  local sockets required running outside the agent's network sandbox.
- A source copy outside the research repository completed a simulation pilot
  with 20 replications per setting. It had no parent Git repository, raw TED
  archives or inherited simulation checkpoints.
- That relocated source copy also assembled the paper from the compact result
  inputs: all 166 checks passed and PDF compilation completed. This used the
  tested Python environment but loaded the relocated folder's own source.

The production simulation estimates supplied under `release-20261214` come
from the completed full run of **14 December 2026**: 160,000 density fits and
60,000 CDF fits. The entire production simulation was **not rerun** for this
folder change. Its scientific code is unchanged. Table 1 reporting diagnostics
were regenerated from the preserved full-run checkpoints using the current
reporting module; ordinary paper assembly needs only the resulting compact
exports. A fresh full run can be made with `python replicate.py --run-id NAME`.

New simulation runs bind the notebook's ordered cell-source hash in their
producing configuration. The historical run's manifest has not been rewritten.
`simulation/reference-source-review.json` records the separately reviewed
conversion and binds that exact historical manifest to the current notebook.
It is a source comparison, not a claim that the historical run executed this
converted notebook. The comparison is in
`outputs/validation/simulation-source-review.diff`.

## Independent review and repository status

ChatGPT Pro independently reviewed the preceding release and its r1 fixes in
[the review conversation](https://chatgpt.com/c/6b201d69-17dc-83eb-96c2-f741900e4d64).
Pro also reviewed the first standalone-folder archive on 15 December. It
independently installed the package, passed the then-current 559 tests and 165
paper checks, ran relocated simulation pilots, rebuilt the PDF, and completed
the full empirical workflow from newly downloaded, hash-verified raw archives.
Its empirical results agree with the paper. Eighteen CSVs matched byte for byte;
fifteen differed only in very small floating-point values, and one differed only
in the order of tied rows. The largest SPA-payment difference was approximately
EUR 1.66e-9; all four empirical paper figures were pixel-identical.

That first folder review gave a qualified pass with two low-severity guard gaps
and four incorrect figure-map destination paths. The current folder corrects
those findings: it rejects cached imports from another project, checks simulation
notebook source identity, and documents the actual LaTeX asset destinations.
The 582-test suite includes the corresponding negative tests. Pro's full first
report is saved at `outputs/validation/standalone-folder-review-20261215.md`.
The corrected archive is attached in Chrome, but its follow-up request has not
been posted: active user interaction interrupted submission, and background
browser access was unavailable. Independent confirmation of the corrections
therefore remains pending; the local checks above have completed.

On 15 December 2026 this project was moved to the sibling `Projects/replication/`
directory and given its own local Git repository on `main`. The old virtual
environment was preserved under the research project's ignored relocation
evidence directory; a fresh environment is created at the new location. No
remote is configured. Relocation checks are recorded separately under
`outputs/validation/relocation-20261215/`.

## Independent repository and consolidated requirements

The move to the sibling `Projects/replication/` directory preserved all source
bytes; only the README and this validation document were updated afterward.
The 109 existing tested package pins were consolidated in `requirements.txt`
without changing versions. Platform conditions for appnope, pexpect and
ptyprocess preserve their dependency-selection behavior. The tested interpreter
remains CPython 3.14.7, recorded at the top of the requirements file and in
`.python-version`.

A fresh environment at the new location installed every applicable pin and
passed `pip check`. The relocated project passed **582 tests**, its smoke
check and a 20-replication simulation pilot. Reference paper assembly passed
**166 checks**, produced **184 ledger rows** and compiled the PDF.
The full empirical and production simulation calculations were not repeated for
this directory/environment-only move. Logs and environment details are in
`outputs/validation/relocation-20261215/`.

The independent Git repository has an initial source commit on `main`. Raw
data, generated outputs, caches and virtual environments are ignored; no remote
is configured and nothing has been published.
