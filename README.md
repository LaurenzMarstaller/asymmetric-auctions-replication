# Replication package

**Structural Estimation of Asymmetric IPV First-Price Auctions with Winner-Only Bids**  
Laurenz Marstaller

This package reproduces the simulations, empirical analysis, and reported results
in the paper. It runs independently of the original research project.

```text
replication_asymmetric_auctions/
├── README.md
├── requirements.txt
├── src/heterogeneous_auctions/    # estimators and shared numerical code
├── simulation/simulation.ipynb    # simulations
├── empirical/empirical.ipynb      # download, preparation, and empirical analysis
├── replicate.py                  # run both notebooks and assemble the paper
├── paper/manuscript/              # paper source and bibliography
├── docs/result-map.md             # where each reported result is produced
├── scripts/                      # execution helpers
└── tests/                        # code checks
```

## Installation

Tested with **Python 3.14.7 on macOS arm64**. All tested Python package versions
are in `requirements.txt`. Install Python first, then run these commands from
this folder:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

Use this environment as the notebook kernel. Recreate `.venv` if you move or
rename the folder. `.python-version` records the tested interpreter;
`pyproject.toml` lets pip install the shared code in `src/`.

## Run

Open either notebook and run its cells from top to bottom. The empirical notebook
starts by downloading and preparing the data (Part I), then estimates the model
(Part II). The notebooks can run independently.

To run both notebooks and assemble the paper automatically:

```bash
python replicate.py --run-id paper-full
```

Paper compilation requires `latexmk`, pdfLaTeX, BibTeX, and the LaTeX packages in
`paper/manuscript/Preamble.tex`. Add `--skip-assembly` to run the numerical work
without compiling the paper.

For a quick installation check, run a small simulation:

```bash
python replicate.py --section simulations --pilot --run-id simulation-pilot
```

The pilot uses 20 replications per setting. The paper uses 10,000, with seeds
1–10,000. Run settings are near the beginning of `simulation.ipynb`.

## Data and runtime

The empirical notebook downloads four public [TED procurement award archives](https://data.europa.eu/data/datasets/ted-csv?locale=en)
for 2015, 2016, 2017, and 2018–2023 (about 0.72 GB) into `empirical/data/`.
No account or payment is required. The exact download URLs are in
`empirical/data-sources.json`; the notebook also checks that the downloaded files
match those used for the paper. Raw data are downloaded separately from the code.
These are the legacy TED extracts; complete 2023 coverage is not established.

The reference simulation run took about 89 minutes using three workers on a
machine with 10 logical CPUs and 16 GiB RAM. Empirical execution took about four
minutes with data already downloaded. Allow 16 GB RAM and 10 GB free disk space.
Installation and the initial data downloads require internet access.

## Results

- Empirical tables and figures: `empirical/output/`.
- Simulation tables and figures: `outputs/runs/<run-id>/analysis/`.
- Assembled paper: `outputs/replication/<run-id>/manuscript/main.pdf`.
- Computed numbers, including those mentioned in the text: `results.html` and
  `result_ledger.csv` beside the assembled paper.

[docs/result-map.md](docs/result-map.md) maps tables, figures, and numerical
statements to their output files. Assembly checks the paper's reported values
against the calculations. Background statistics taken from other sources retain
their citations in the paper.

After both notebooks have run, repeat just the paper assembly and checks with:

```bash
python replicate.py --section assemble --run-id paper-full
```

Existing local reference outputs use run ID `release-20261214`. Their simulation
estimates come from the full run of 14 December 2026; reorganizing this package
did not rerun that simulation. Generated outputs, downloaded data, and `.venv/`
are excluded from Git.
