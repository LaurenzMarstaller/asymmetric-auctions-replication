# Replication package

**Structural Estimation of Asymmetric IPV First-Price Auctions with Winner-Only Bids**  
Laurenz Marstaller

This folder is the standalone replication project. It can be copied elsewhere
and used without the surrounding research repository. The two notebooks contain
the actual scientific workflow; shared estimators live in `src/`.

```text
replication/
├── README.md
├── requirements.txt
├── pyproject.toml
├── replicate.py
├── src/heterogeneous_auctions/      # estimators and shared numerical code
├── simulation/simulation.ipynb     # all simulation results
├── empirical/
│   ├── empirical.ipynb             # downloads, preparation, estimation, results
│   └── data-sources.json           # official URLs and exact input hashes
├── paper/manuscript/               # paper source and bibliography
├── docs/                          # paper-to-result map and external statistics
├── scripts/                       # notebook execution and smoke checks
├── tests/
└── outputs/                       # generated simulation results and checked paper
```

## Install

Run the following **from this folder**, after copying it to your preferred
location if desired. The tested reference environment is CPython **3.14.7** on
macOS arm64. `requirements.txt` lists all tested package versions directly and
states the tested Python version at the top. `.python-version` records that
interpreter for environment tools; pip installs packages into an existing Python.

When moving the folder, recreate `.venv/` at the destination. Virtual
environments contain paths tied to their installation location.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
jupyter lab
```

Choose this environment as the notebook kernel. Open either notebook and run its
cells from top to bottom. Start the empirical notebook at Part I: it downloads
missing inputs, prepares the sample, then continues with estimation in Part II.
It is a single notebook; no other empirical notebook has to be run first.

Python 3.11+ is declared in `pyproject.toml`; that is not a guarantee of identical
results across all platforms or dependency versions. The preceding release also
passed independent checks on Python 3.12.16/Linux. Windows has not been validated;
use `.venv\Scripts\activate` and one simulation worker there.

## Run from the command line

The launcher executes the same notebook cells and records the environment and
logs. It does not contain a second estimator implementation.

```bash
# Both notebooks, numerical audit, paper checks and PDF
python replicate.py --run-id paper-full

# One notebook only
python replicate.py --section empirical --run-id empirical-run
python replicate.py --section simulations --run-id simulation-run

# Small simulation execution check (20 replications per setting)
python replicate.py --section simulations --pilot --run-id simulation-pilot
```

The full simulation design uses 10,000 replications per setting, seeds 1–10,000,
160,000 density fits and 60,000 CDF fits. `simulation.ipynb` exposes the run
controls near its beginning. A pilot does not reproduce the paper's numbers.
The full launcher enables the numerical grid audit; the notebook's normal
interactive default leaves that additional audit off.

The preceding full run took about 89 minutes on a 10-logical-CPU, 16-GiB machine,
using three workers. Runtime varies by machine. Plan for 16 GB RAM and 10 GB free
disk. The four public TED archives total about 0.72 GB; full simulation
checkpoints take additional space. Existing matching raw archives can be placed
in `empirical/data/` to avoid downloading them again.

Paper compilation requires `latexmk`, pdfLaTeX, BibTeX and the packages named in
`paper/manuscript/Preamble.tex`. Use `--skip-assembly` for numerical execution
without TeX. Installation and missing data downloads require internet access.

## Find the results and the numbers in the paper

- Empirical tables, figures and provenance: `empirical/output/`.
- Simulation results: `outputs/runs/<run-id>/analysis/`.
- Assembled paper and readable result ledger:
  `outputs/replication/<run-id>/manuscript/`.
- Open `results.html` in that last folder for the searchable ledger. It includes
  calculated prose fragments, table values, diagnostics, derivations and sources.
  `result_ledger.csv` is the corresponding spreadsheet export.
- `result_verification.json` records the checks and input hashes;
  `numeral_inventory.csv` exposes numeral-bearing manuscript lines for review.
- [docs/result-map.md](docs/result-map.md) maps the paper's four tables and nine
  figures to their producers. Introductory external statistics are cited in
  `docs/external-numbers.csv` and are not estimates from the auction sample.

Manuscript values remain manually typeset. Assembly compares them with computed
results and fails on discrepancies; it never replaces the paper's numbers.
After both numerical sections have been generated, rerun those checks with:

```bash
python replicate.py --section assemble --run-id paper-full
```

The checked reference results supplied locally use `release-20261214` as their
run ID. Their simulation estimates come from the completed 14 December run;
the merged empirical notebook and reporting checks are validated separately.
See [VALIDATION.md](VALIDATION.md) for what was actually tested in this layout.

Notebook provenance hashes ordered cell sources, not displayed outputs or
execution counts, so ordinary Jupyter autosaves do not invalidate a run. Changes
to code, markdown or cell order still require rerunning the affected stage.
New simulation runs include that hash in their producing configuration. The
historical `release-20261214` run retains its original manifest and uses the
explicitly labeled source comparison in `simulation/reference-source-review.json`.
The latter documents the folder conversion; it does not claim a new full run.

Each notebook gives its own `src/` first priority. If a kernel has already loaded
another copy of `heterogeneous_auctions`, restart the kernel before running this
folder's notebook.

## Checks and maintenance

```bash
python -m pytest -q
bash scripts/smoke_test_sim.sh
```

Keep estimates in the two notebooks and shared code in `src/`. Generated files,
raw data, virtual environments and caches are ignored by this folder's own
`.gitignore`. This project has its own local Git repository on `main`, separate
from `heterogeneous_auctions_V2`. Source files are versioned; raw data, generated
outputs and `.venv/` stay local and ignored. No remote is configured. Git is not
required to execute the notebooks or launcher.

This is an independent source copy. Later changes in the original research
project do not automatically update this replication folder, or vice versa.

See [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md) for data access and exclusions.
Code licensing, derived-data redistribution and a persistent deposit identifier
remain author decisions before public release.
