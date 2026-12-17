# Replication package

**Structural Estimation of Asymmetric IPV First-Price Auctions with Winner-Only Bids**  
Laurenz Marstaller

This package generates the figures, tables and numerical results used in the paper.

See [overview.md](overview.md) for a short guide to the code structure and simulation flow.

```text
replication_asymmetric_auctions/
├── README.md
├── requirements.txt
├── replicate.py
├── src/heterogeneous_auctions/     # estimator, simulation and output helpers
├── simulation/
│   ├── simulation.ipynb
│   ├── intermediate/              # calculated simulation results and plots
│   └── output/                    # simulation figures, tables and numbers
└── empirical/
    ├── empirical.ipynb
    ├── data-sources.json
    ├── data/                      # downloaded TED data
    ├── intermediate/              # calculated empirical results and plots
    └── output/                    # empirical figures, tables and numbers
```

## Install and run

Install **Python 3.14.7**, then run these commands from this folder:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python replicate.py
```

This runs the full design: 10,000 simulation replications per setting, followed
through to the reported results. The notebooks use the paper's fixed settings
and triweight kernel. The command runs every code cell in both notebooks.
Each run calculates the full set of results from the beginning.

For each symmetric winner comparison, one run generates a sample and fits both
the pooled and split estimates to those bids. Both reports are returned together;
the notebook schedules 14 density settings producing 16 fits per replication.

## Results

Figures are named by their number in the paper; Figure 1 has four panels.
The simulation notebook's “Numbers used in the paper” cell displays Table 1
and the numerical results quoted in the simulation text and kernel footnote.
It excludes unquoted intermediate settings and diagnostics.
The following export cell saves `table_1.csv`
and one `paper_numbers.csv` with paper location, quantity, setting and full-precision value.

| Folder | Figures | Tables |
|---|---|---|
| `simulation/output/` | `figure_1a.png`–`figure_1d.png`, `figure_2.png`, `figure_3.png`, `figure_4.pdf` (also PNG), `figure_6.png` | `table_1.csv` |
| `empirical/output/` | `figure_5.png`, `figure_7.png`, `figure_8.png`, `figure_9.png` | `table_2.csv`, `table_3.csv`, `table_4.csv` |

The simulation's final cell also copies the numbered figures. Underlying statistics
remain in `simulation/intermediate/`, including the density plots in `density_plots/`.
The empirical notebook displays the quoted numbers and Tables 2–4 directly.
Its export also creates `numbers.csv` and `files.csv`
to index its files and label reported numbers, and copies supporting numerical
estimates to `empirical/output/estimates/`.

## Data and requirements

The empirical notebook downloads four public [TED procurement award archives](https://data.europa.eu/data/datasets/ted-csv?locale=en)
for 2015, 2016, 2017, and 2018–2023 (about 0.72 GB). No account or payment is
required. Download URLs and SHA-256 fingerprints are in `empirical/data-sources.json`.
The notebook checks every downloaded archive against its recorded fingerprint.

All tested package versions are in `requirements.txt`. Allow approximately
90 minutes for simulations and four minutes for empirical analysis after download,
using three workers on a machine with 10 logical CPUs and 16 GiB RAM. Allow 10 GB
free disk space. Installation and initial downloads require internet access.
The tested platform is macOS arm64. Recreate `.venv` if the folder is moved or renamed.

Intermediate estimates are kept in each notebook's `intermediate/` folder. Data, intermediate results and generated outputs are excluded from Git.
