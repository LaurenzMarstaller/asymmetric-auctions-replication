# Code overview

The notebooks choose the experiments and assemble the paper's results. The Python
modules provide data generation, estimation, simulation runners, and output helpers.

## Entry points

- [simulation/simulation.ipynb](simulation/simulation.ipynb) defines the auction environments, runs the density and counterfactual studies, and produces simulation results.
- [empirical/empirical.ipynb](empirical/empirical.ipynb) prepares the TED data and applies the shared estimators and counterfactual calculations to observed auctions.
- [replicate.py](replicate.py) executes both notebooks from top to bottom.

## Simulation setup

[scenario_design.py](src/heterogeneous_auctions/simulation/scenario_design.py) separates descriptions of experiments from the objects used to run them:

| Component | Role |
|---|---|
| `DistributionSpec` | Parameters for one bidder type's value distribution. |
| `ScenarioSpec` | One auction environment: distributions, bidder counts, and a base ID. |
| `build_scenario_specs(...)` | Builds the DGPs and returns a dictionary of observation and estimation configurations. |

Each input scenario produces two configurations, `_all` and `_winner`, referencing
the same DGP. They differ in which bids are observed and how estimation proceeds.
Four input scenarios therefore produce four DGPs and eight configurations.
`DENSITY_SETTINGS` selects which configurations, auction counts, and bandwidths run.

Cell 2 contains the choices you edit: `SCENARIOS` describes the auction
environments, and `DENSITY_SETTINGS` selects the runs. Cell 3 builds
`SCENARIO_SPECS`. Each entry supplies the DGP,
estimator constructor, sampling and fitting arguments, true density, and table
labels. Cell 4 passes the selected configurations and their settings:

```python
scenario_orchestrator(
    scenario_settings=DENSITY_SETTINGS,
    scenario_specs={name: SCENARIO_SPECS[name] for name in DENSITY_SETTINGS},
    # replication count, workers and output directory follow
)
```

The counterfactual study accesses its DGP from `SCENARIO_SPECS` separately,
so changing the density selection does not remove its data-generating process.

Setup can compute equilibrium bidding functions, but sampling and fitting happen
later. The requested equilibrium grid is fixed: nonconvergence or failed validation
raises an error immediately. Grid changes must be made explicitly in the notebook. The stored `make_estimator = partial(..., kernel=kernel)` remembers a
constructor and its kernel argument; each call creates a fresh estimator.

## Running the density experiments

The notebook passes the selected configurations to these functions:

| Function | Responsibility |
|---|---|
| `scenario_orchestrator` | Visits each configuration and sample-size/bandwidth setting; collects output tables. |
| `scenario_runner` | Runs one setting and builds its output tables, including the optional pooled report. |
| `run_simulation` | Runs repetitions over seeds and aggregates both results when pooling is requested. |
| `run_sim` | Samples once and fits the estimator; optionally fits the pooled estimate to the same bids. |

The first two live in [scenario_pipeline.py](src/heterogeneous_auctions/simulation/scenario_pipeline.py);
the last two in [simulation_runner.py](src/heterogeneous_auctions/simulation/simulation_runner.py).
[dgp.py](src/heterogeneous_auctions/simulation/dgp.py) generates bids, while
[estimators.py](src/heterogeneous_auctions/simulation/estimators.py) recovers value distributions from bids.

## Matched winner comparisons

Each symmetric winner configuration is scheduled once. `POOLED_REPORTS` supplies
its additional pooled report name through `pooled_report`:

```python
SCENARIO_SPECS["placebo_winner"]["pooled_report"] = "homo_winner"
```

Each repetition generates one sample and fits both estimates to its winning bids.
`run_simulation(paired_pool=True)` returns `{"split": ..., "pooled": ...}`;
`scenario_runner` builds both reports immediately. There is no shared-result cache
or second scenario invocation. The 14 scheduled settings still produce 16 density
fits/reports per replication, with the same names used in the paper.

Both fits receive the actual same bids. Existing seeds provide reproducibility;
no extra sample identifier is needed. This comparison measures the effect of
retaining arbitrary group labels when the true bidder distributions are identical.

## Separate CDF counterfactual study

[cdf_counterfactual_study.py](src/heterogeneous_auctions/simulation/cdf_counterfactual_study.py)
has its own runner. `CDFCounterfactualStudyConfig` holds run controls such as
sample sizes, repetitions, seeds, and batch size; the DGP is supplied separately.
The study generates and fits its own samples. Within each repetition, five
counterfactual methods and three bidder compositions share the recovered CDFs.
It evaluates counterfactual revenues, whereas the density experiments evaluate
density recovery.

## Results

The simulation runners save numerical results under `simulation/.cache/analysis/`.
The subsequent plotting and statistics functions consume those results without
rerunning estimation:

| Function | Saved inputs | Produces |
|---|---|---|
| `build_analysis_plots` in [diagnostics.py](src/heterogeneous_auctions/simulation/diagnostics.py) | `simulation_csvs/density_metrics.csv` and `pointwise_metrics.csv` | Density plots (including Figure 1) and MSE comparisons across sample sizes and bandwidths (Figures 2–3). |
| `density_statistics` in [result_statistics.py](src/heterogeneous_auctions/simulation/result_statistics.py) | Summary and pointwise metrics loaded by the notebook | Table 1 statistics and text numbers: weighted MSEs, lower-tail error shares, and comparisons between estimators. |
| `plot_symmetry_comparison` in the same module | Saved density curves and the statistics above | Figure 6, comparing pooled, split, and asymmetric estimates. |
| `cdf_statistics` in the same module | CDF-study repetition records and population reference values | Counterfactual comparison statistics and recovered tail probabilities. |
| `plot_cdf_counterfactual_study` | Saved CDF-study results | Figure 4. |

`build_analysis_plots` groups plotting calls; it is needed for those figures,
but simulation and numerical estimation do not depend on it. Statistics are
calculated from numerical results, not from plots. Importing these functions in
the first code cell does not execute them; the notebook calls them after the runs.

Both notebooks keep intermediate results in `.cache/`. The simulation's “Numbers
used in the paper” cell displays Table 1 and the other reported statistics,
including error shares and kernel constants. Its export cell saves `table_1.csv`
and `paper_numbers.csv` (paper location, quantity, setting, value) at full precision and copies
figures under their paper filenames. Underlying simulation statistics remain in
`.cache/analysis/`. The empirical notebook
uses [save_results.py](src/heterogeneous_auctions/save_results.py) to export its
figures, tables and labeled numbers. See [README.md](README.md) for running the
replication and locating the outputs.
