# Replication package

**Structural Estimation of Asymmetric IPV First-Price Auctions with Winner-Only Bids**  
Laurenz Marstaller

This package generates the figures, tables and numerical results used in the paper.

```text
replication_asymmetric_auctions/
├── README.md
├── requirements.txt
├── replicate.py
├── src/heterogeneous_auctions/     # shared estimator and reporting code
├── simulation/
│   ├── simulation.ipynb
│   └── output/                    # simulation figures, tables and numbers
└── empirical/
    ├── empirical.ipynb
    ├── data-sources.json
    ├── data/                      # downloaded TED data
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
and triweight kernel. To inspect the calculations interactively, open the two
notebooks with `jupyter lab` using the same Python environment.

## Results

Open `results.html` in each `output/` folder for a file index and the calculated
numbers. Figures are named by their number in the paper; Figure 1 has four panels.

| Folder | Figures | Tables |
|---|---|---|
| `simulation/output/` | `figure_1a.png`–`figure_1d.png`, `figure_2.png`, `figure_3.png`, `figure_4.pdf` (also PNG), `figure_6.png` | `table_1.csv` |
| `empirical/output/` | `figure_5.png`, `figure_7.png`, `figure_8.png`, `figure_9.png` | `table_2.csv`, `table_3.csv`, `table_4.csv` |

Each folder also contains `numbers.csv`, which identifies the location, meaning,
calculation and source of numbers reported in the text and tables. `files.csv`
describes every exported file. Additional density plots keep descriptive names;
the underlying numerical estimates are in `output/estimates/`.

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

Intermediate calculations and restart checkpoints are kept in each notebook's
`.cache/` folder. Data, caches and generated outputs are excluded from Git.
