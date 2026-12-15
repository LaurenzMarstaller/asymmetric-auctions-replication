# Paper-to-result map

The paper source is `paper/manuscript/main.tex`. The simulation notebook is
`simulation/simulation.ipynb`. The single `empirical/empirical.ipynb` prepares
the data in Part I and estimates the model in Part II.

Assembly writes `results.html`, `result_ledger.csv`, `numeral_inventory.csv`
and `result_verification.json` beside the compiled paper under
`outputs/replication/<run-id>/manuscript/`. The ledger displays calculated
quantities and their sources; manuscript values remain manually typeset and
are checked, never automatically replaced. A line range locates a result block;
it does not certify every mathematical symbol in that block.

The full numerical design requires all 16 density settings, 10,000 replications
per setting and complete CDF seed coverage. Table 1 also has exact-support error
moments, per-seed errors, and all 30,000 fixed-interval diagnostics under the
run's `analysis/paper/` folder. Source/input provenance and all PDF dependencies
are checked. The merged empirical notebook is identified by its ordered cell
sources, so output autosaves are allowed while code edits invalidate provenance.

## Computed quantities

`analysis/` below means the selected run's analysis directory. Estimation remains
in the canonical notebooks and existing package modules. The reporter adds only
formatting, table selection and simple reporting arithmetic.

| Manuscript location / quantities | Canonical producer | Generated source and verification |
|---|---|---|
| Simulation replication counts and seed ranges | `simulation/simulation.ipynb` | `analysis/paper/symmetry_statistics.csv` and `cdf_completion_statistics.csv`; 10,000 attempts, seeds 1–10,000, no excluded CDF draws, and the complete sample-size grid |
| Fixed bid interval in the density design | Existing equilibrium/scenario construction in `simulation/scenario_design.py`, invoked by the notebook | `outputs/simulation_runtime/raw/runs/ID/run_manifest.json`, `configuration.fixed_bid_intervals`; the current manuscript gives the intersection symbolically. The reporter checks that definition and value anchors, a finite ordered producing interval, and exact scientific-source provenance. The scenario-design tests verify the max-of-lowers/min-of-uppers construction. |
| Six density-weighted MSEs, Table `tab:asymmetry_mse` | `simulation/paper_reporting.py::density_paper_statistics` | `analysis/paper/symmetry_statistics.csv`; exact table row comparison at four decimals |
| Pooling reductions of 0.1% / 7.5%, asymmetry changes of +57.1% / −44.3% and type-2 winning shares of 40.0% / 57.4% | Same reporting function | `analysis/paper/symmetry_prose_statistics.json` contains ratios of unrounded WMSEs and empirical win shares, compared at one decimal. |
| About 90% of homogeneous F1 weighted error below 0.5 | Same reporting function, using saved pointwise MSE times true density | `analysis/paper/symmetry_statistics.csv`, `lower_tail_error_share`; the deliberately approximate prose is checked at the nearest ten percentage points |
| Figure 6 median lower boundaries 0.512 / 0.523 / 0.653 | Same reporting function | `analysis/paper/symmetry_statistics.csv` records `median_lower_boundary` among replications with finite mapped endpoints. These are plotted markers. |
| All counterfactual revenue means in simulation results prose, population references and completion widths | `simulation/paper_reporting.py::cdf_paper_statistics` | `analysis/paper/cdf_completion_statistics.csv`; four-decimal means and widths; widths are averaged before rounding. Bracketing counts remain exported but were removed from the current manuscript. |
| Simulation unresolved lower and upper primitive tail percentages | Same function on the identical matched sample | `analysis/paper/cdf_tail_mass_statistics.csv`; `mean_lower_infinite_mass` and `mean_upper_infinite_mass`, multiplied by 100 and rounded to one decimal |
| Gaussian 1.06 and triweight 3.15 bandwidth constants, kernel integrals 350/429 and 1/9 | Formula in the manuscript kernel-choice footnote | Reporter integrates the declared polynomial kernel with SciPy and evaluates the displayed working-model AMISE formula; this is a calculation of the stated rule, not a new bandwidth choice |
| Approximate TED row/ID/award totals, country count, Polish total and complete-outcome count, largest-complete-sample statement | `empirical/empirical.ipynb (Part I)` | `manuscript_numbers.json`, `countries.csv`; comparisons apply the manuscript's millions/thousands rounding |
| Consistently reported outcome information and reporting coverage | Same notebook | `completeness.csv`, `country_year.csv`, `countries.csv`; all distinct nonempty award IDs remain in the denominator, while missing or conflicting repeated values are unavailable. Complementary partial rows do not create complete outcomes. |
| Cumulative selection losses and appendix selection checkpoints | Same notebook | `selection_flow.csv` and `poland_sample_selection.png`; distinct award IDs remaining and excluded by sector at each of 14 stages, from source-sector candidates through the 100-observation cell threshold. The manuscript reports key checkpoints in prose; the reporter checks them, cumulative losses, export agreement and endpoint counts. The full table remains in replication outputs. |
| One outcome per retained lot within a source notice, with a unique award ID | `empirical/empirical.ipynb (Part I)` | `competitive_frame.csv.gz`, `selection_flow.csv`, and preparation provenance in `analysis_manifest.json`; notebooks check unique `YEAR`–`ID_NOTICE_CAN`–`lot_id` and `ID_AWARD` keys. No cross-notice identity or deduplication claim is made. |
| Polish CPV shares 27.9% / 33.5% and pre-cell sample counts 34,024 / 44,957 | Same notebook | `polish_cpv_distribution.csv`, `manuscript_numbers.json`; one-decimal percentage and integer-count checks |
| Eligible cell counts 24 / 21 and observations 44,176 / 32,683 | `empirical/empirical.ipynb (Part II)` | `current_support.csv`; count/sum eligible cells, including pure-type cells |
| Eligible versus fitted cells, the disclosed equipment `(2,0)` failure (10,916 awards), mixed-cell coverage and homogenization sample | Same notebook | Join `current_failed_cells.csv` to `current_support.csv`; require fitted keys in `current_mass_accounting.csv` plus failed keys to partition eligibility. Check all mixed cells fit, `current_aggregation_weights.csv` uses all eligible mixed cells and original lot counts, and regression counts match all screened sector counts. The failed pure cell remains in homogenization and never enters mixed-cell mixtures. |
| Originating observations 5,426 / 5,543; nonfinite winning pseudo-cost counts 272 / 278; approximately 5% footnote | Same notebook | `current_mass_accounting.csv`; select `(n1,n2)=(1,1)`, sum nonfinite winning observations across types; no observation count is interpreted as a probability mass |
| All cells of Table `tab:ted-mass-accounting` | Same notebook | `current_mass_accounting.csv`; winning counts, finite winning-observation counts, distinct finite positive-mass costs and low/finite/high primitive probabilities, at displayed precision |
| Empirical baseline FPA means and every percentage in Table `tab:ted-counterfactual-payments` | Same notebook using existing shared CDF completion/integration functions | `current_counterfactual_payments.csv`; calculate `100*(payment/baseline_fpa - 1)` separately for each sector/scenario/method, one decimal; baseline euros rounded to integers |
| Every finite endpoint, mixture IQR and assumed support endpoint in Table `tab:ted-cost-support` | Same notebook | `current_attachment_ranges.csv`; values rounded to cents after endpoint arithmetic |
| Numerical integration/grid verification | `simulation/numerical_audit.py`, invoked by the simulation notebook | `analysis/numerical_audit/grid_audit.json` and `grid_comparisons.csv`; completed audit and matching hashes of comparisons and current CDF summary are required in production. The old numerical grid-accuracy footnote is commented out and is not a displayed claim. |

## Figures

The simulation notebook calls `simulation/paper_reporting.py::build_paper_report`.
Its `analysis/paper/paper_output_manifest.json` maps generated figures to the
manuscript filenames and records hashes. The reporter refuses to substitute a
historical manuscript figure when a generated source is missing or has the wrong
hash. Empirical PNGs likewise require their producing exploration/analysis
manifest's `figures[filename].sha256`; existence alone is insufficient. A failed
figure check also removes any older copy from the generated assembly directory. Pilot figures can use the canonical manuscript destination for layout
inspection, but the report labels the entire result as unverified.

| Manuscript asset under `figures/` | Generated source |
|---|---|
| `simulations/density_hetero_winner_type_1_L500_bw1.png` | `analysis/density_plots/` |
| `simulations/density_hetero_winner_type_1_L5000_bw1.png` | `analysis/density_plots/` |
| `simulations/density_homo_all_L100_bw1.png` | `analysis/density_plots/` |
| `simulations/density_homo_all_L1000_bw1.png` | `analysis/density_plots/` |
| `simulations/pointwise_mse_by_L_hetero_winner_type_1_bw1.png` | `analysis/MSE_pseudoval_plots/` |
| `simulations/pointwise_mse_by_bandwidth_hetero_winner_type_1_L2500.png` | `analysis/MSE_pseudoval_plots/` |
| `simulations/density_winner_only_asymmetry_comparison_L5000_bw1.png` | `analysis/paper/` |
| `simulations/counterfactual_five_methods_10000_20261121.pdf` | `analysis/counterfactuals/cdf_study/counterfactual_five_methods_paper.pdf` |
| `empirical_illustration/cell_cdfs.png` | `empirical/output/cell_cdfs.png` |
| `empirical_illustration/aggregate_cdfs.png` | `empirical/output/aggregate_cdfs.png` |
| `empirical_illustration/share_countries.png` | `empirical/output/reporting_shares.png` |
| `empirical_illustration/cell_counts.png` | `empirical/output/composition_cells.png` |

Numerical curves, labels and percentile envelopes are produced by the existing
plot/report functions. Rendering metadata and installed font/library versions can
change image/PDF bytes without changing numerical results. Source hashes are
recorded; byte equality with a historical image is not a scientific agreement test.


## Scope

`docs/external-numbers.csv` records the introduction's externally cited EU
procurement/GDP statistics. They are source inputs, not TED sample estimates.
Model choices, mathematical constants, indices and citation years are inventoried
separately. The checks do not certify every theoretical proof.

`paper/manuscript/numerical-claims.json` guards the reviewed active manuscript
text. A new or edited numerical claim requires reviewing its producer/export and
adding a suitable check; do not merely update the digest to silence a failure.

The paper retains its original internal asset names under `figures/simulations/`
and `figures/empirical_illustration/`. These are LaTeX asset destinations, not
additional notebook folders. Assembly creates them from the two current notebooks.
