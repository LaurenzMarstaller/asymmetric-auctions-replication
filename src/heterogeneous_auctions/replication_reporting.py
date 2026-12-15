"""Export labeled figures, tables and numerical results from the two notebooks."""
from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from scipy.integrate import quad


def notebook_source_sha256(path):
    notebook = json.loads(Path(path).read_text())
    cells = [{"id": c["id"], "cell_type": c["cell_type"], "source": "".join(c["source"])}
             for c in notebook["cells"]]
    return hashlib.sha256(json.dumps(cells, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def source_sha256(path):
    path = Path(path)
    return notebook_source_sha256(path) if path.suffix == ".ipynb" else hashlib.sha256(path.read_bytes()).hexdigest()


def _one(frame, **values):
    for column, value in values.items():
        frame = frame.loc[frame[column].eq(value)]
    if len(frame) != 1:
        raise ValueError(f"Expected exactly one result for {values}; found {len(frame)}")
    return frame.iloc[0]


SIMULATION_FIGURES = {
    "density_hetero_winner_type_1_L500_bw1.png": ("figure_1a.png", "Figure 1a: asymmetric winner-only density, L=500"),
    "density_hetero_winner_type_1_L5000_bw1.png": ("figure_1b.png", "Figure 1b: asymmetric winner-only density, L=5,000"),
    "density_homo_all_L100_bw1.png": ("figure_1c.png", "Figure 1c: homogeneous all-bid density, L=100"),
    "density_homo_all_L1000_bw1.png": ("figure_1d.png", "Figure 1d: homogeneous all-bid density, L=1,000"),
    "pointwise_mse_by_L_hetero_winner_type_1_bw1.png": ("figure_2.png", "Figure 2: pointwise MSE across sample sizes"),
    "pointwise_mse_by_bandwidth_hetero_winner_type_1_L2500.png": ("figure_3.png", "Figure 3: bandwidth comparison"),
    "counterfactual_five_methods_paper.pdf": ("figure_4.pdf", "Figure 4: counterfactual revenues"),
    "counterfactual_five_methods_paper.png": ("figure_4.png", "Figure 4: counterfactual revenues (PNG)"),
    "density_winner_only_asymmetry_comparison_L5000_bw1.png": ("figure_6.png", "Figure 6: pooling, placebo split and asymmetry"),
}
EMPIRICAL_FIGURES = {
    "cell_cdfs.png": ("figure_5.png", "Figure 5: recovered cost distributions in the (1,1) cells"),
    "reporting_shares.png": ("figure_7.png", "Figure 7: TED reporting coverage"),
    "composition_cells.png": ("figure_8.png", "Figure 8: bidder-composition cells"),
    "aggregate_cdfs.png": ("figure_9.png", "Figure 9: aggregate cost distributions"),
}


class _Results:
    def __init__(self, source, output):
        self.source, self.output = Path(source), Path(output)
        self.numbers, self.files = [], []
        self.output.mkdir(parents=True, exist_ok=True)
        # A failed rerun must not leave an old index claiming completion.
        (self.output / "results.html").unlink(missing_ok=True)

    def read(self, name):
        path = self.source / name
        return json.loads(path.read_text()) if path.suffix == ".json" else pd.read_csv(path)

    def number(self, location, quantity, group, value, source, decimals=0, calculation=""):
        value = float(value)
        if not np.isfinite(value):
            raise ValueError(f"Nonfinite reported number: {location}, {quantity}, {group}")
        self.numbers.append(dict(paper_location=location, quantity=quantity, group=group, value=value,
                                 displayed_value=f"{value:,.{decimals}f}", source=source, calculation=calculation))

    def table(self, name, title, frame):
        frame.to_csv(self.output / name, index=False)
        self.files.append(dict(file=name, description=title))

    def figures(self, mapping, folders, *, include_densities=False):
        paths = sorted({p for folder in folders for ext in ("*.png", "*.pdf")
                        for p in (self.source / folder).glob(ext)})
        by_name = {}
        for path in paths:
            if path.name in by_name:
                raise ValueError(f"Ambiguous figure filename: {path.name}")
            by_name[path.name] = path
        missing = set(mapping) - by_name.keys()
        if missing:
            raise FileNotFoundError(f"Required figures missing: {sorted(missing)}")
        for name, path in by_name.items():
            if name not in mapping and not (include_densities and path.parent.name == "density_plots"):
                continue
            destination, title = mapping.get(name, (name, "Additional result: " + path.stem.replace("_", " ")))
            shutil.copyfile(path, self.output / destination)
            self.files.append(dict(file=destination, description=title))

    def estimates(self, names):
        folder = self.output / "estimates"
        folder.mkdir(exist_ok=True)
        for name in names:
            path = self.source / name
            shutil.copyfile(path, folder / path.name)
            self.files.append(dict(file="estimates/" + path.name,
                                  description="Numerical estimates: " + path.stem.replace("_", " ")))

    def finish(self, title):
        frame = pd.DataFrame(self.numbers)
        self.table("numbers.csv", "Numbers reported in the text and tables, with their calculations", frame)
        pd.DataFrame(self.files).sort_values("file").to_csv(self.output / "files.csv", index=False)
        links = "\n".join(f'<li><a href="{html.escape(r["file"], quote=True)}">{html.escape(r["file"])}</a>: '
                          f'{html.escape(r["description"])}</li>' for r in sorted(self.files, key=lambda x: x["file"]))
        display = frame.drop(columns=["value"]).rename(columns=lambda c: c.replace("_", " "))
        page = ('<!doctype html><html lang="en"><meta charset="utf-8">'
                f'<title>{html.escape(title)}</title><style>body{{font:16px system-ui;margin:2rem}}'
                'table{border-collapse:collapse}th,td{border:1px solid #ccc;padding:.4rem;text-align:left}'
                'li{margin:.4rem 0}</style>'
                f'<h1>{html.escape(title)}</h1><p>Figures and tables are numbered as in the paper. '
                'numbers.csv contains full-precision values alongside the rounded display values. '
                'Use browser Find to locate a number or quantity.</p>'
                f'<h2>Files</h2><ul>{links}</ul><h2>Reported numbers</h2>{display.to_html(index=False, escape=True)}</html>\n')
        (self.output / "results.html").write_text(page)
        print(f"Results: {self.output / 'results.html'}", flush=True)
        return self.output / "results.html"


def export_simulation_results(source, output):
    result = _Results(source, output)
    symmetry = result.read("report/symmetry_statistics.csv")
    prose = result.read("report/symmetry_prose_statistics.json")
    cdf = result.read("report/cdf_completion_statistics.csv")
    tails = result.read("report/cdf_tail_mass_statistics.csv")
    summary = result.read("simulation_csvs/summary_metrics.csv")
    settings = set(summary[["scenario_id", "L", "bandwidth_scalar"]].itertuples(index=False, name=None))
    expected = {("hetero_winner", size, 1.) for size in (500, 1250, 2500, 5000, 12500, 25000)}
    expected |= {("hetero_winner", 2500, bw) for bw in (.5, 2., 3., 5.)}
    expected |= {("homo_all", size, 1.) for size in (100, 1000)}
    expected |= {(name, 5000, 1.) for name in ("homo_winner", "placebo_winner", "homo_f2_winner", "placebo_f2_winner")}
    if not (settings == expected and summary.n_sims.eq(10000).all()
            and summary.seed_start.eq(1).all() and summary.seed_end.eq(10000).all()
            and set(cdf.L) == {500, 1250, 2500, 5000, 12500, 25000}
            and len(cdf) == 18 and not cdf.duplicated(["L", "composition"]).any()
            and cdf.attempted.eq(10000).all() and cdf.matched_valid.eq(10000).all() and cdf.excluded.eq(0).all()):
        raise ValueError("The paper requires all 16 density settings and 10,000 complete replications per setting.")
    table = []
    for estimator, label in (("pooled", "Homogeneous, pooled"), ("split", "Homogeneous, placebo split"),
                             ("asymmetric", "Asymmetric, two-type")):
        row = {"design": label}
        for target in ("f1", "f2"):
            stat = _one(symmetry, target=target, estimator=estimator)
            row[target + "_weighted_mse"] = stat.weighted_mse
            result.number("Table 1", "Density-weighted MSE", f"{label}, {target}", stat.weighted_mse,
                          "estimates/symmetry_statistics.csv", 4)
            result.number("Simulation results prose", "Weighted error below the lower cutoff (%)",
                          f"{label}, {target}; cutoff={stat.lower_cut:g}", 100*stat.lower_tail_error_share,
                          "estimates/symmetry_statistics.csv", 1, "100 times lower-tail weighted error share")
            if target == "f1" and estimator in {"pooled", "split"}:
                result.number("Simulation results prose", "Approximate weighted error below cutoff (%)", label,
                              round(100*stat.lower_tail_error_share/10)*10, "estimates/symmetry_statistics.csv", 0,
                              "Round the lower-tail error percentage to the nearest ten percentage points")
            if target == "f1":
                result.number("Figure 6", "Median lower boundary", label, stat.median_lower_boundary,
                              "estimates/symmetry_statistics.csv", 3)
        table.append(row)
    result.table("table_1.csv", "Table 1: density-weighted MSE", pd.DataFrame(table))
    for key, value in prose.items():
        is_share = "win_share" in key
        result.number("Simulation results prose", key.replace("_", " ") + (" (%)" if is_share else ""),
                      "", value * (100 if is_share else 1), "estimates/symmetry_prose_statistics.json", 1,
                      "100 times observed winning share" if is_share else "Ratio of unrounded density-weighted MSEs")
    for row in cdf.itertuples():
        for field in [c for c in cdf.columns if c.startswith("mean_") or c == "truth"]:
            result.number("Counterfactual simulation results / Figure 4", field.replace("_", " "),
                          f"L={row.L}, {row.composition}", getattr(row, field),
                          "estimates/cdf_completion_statistics.csv", 4)
    for row in tails.itertuples():
        for field in ("mean_lower_infinite_mass", "mean_upper_infinite_mass"):
            result.number("Counterfactual simulation results", field.replace("_", " ") + " (%)",
                          f"L={row.L}, {row.method}, {row.bidder_type}", 100*getattr(row, field),
                          "estimates/cdf_tail_mass_statistics.csv", 1, "100 times mean primitive tail probability")
    result.number("Simulation design", "Replications per setting", "", summary.n_sims.iloc[0],
                  "estimates/summary_metrics.csv")
    kernel = lambda x: 35/32 * (1-x*x)**3
    square = quad(lambda x: kernel(x)**2, -1, 1)[0]
    moment = quad(lambda x: x*x*kernel(x), -1, 1)[0]
    for name, value, calculation in [
        ("Integral of squared triweight kernel", square, "Integral of K(u)^2 on [-1,1]; equals 350/429"),
        ("Triweight second moment", moment, "Integral of u^2 K(u) on [-1,1]; equals 1/9"),
        ("Gaussian working-model bandwidth constant", (4/3)**.2, "(4/3)^(1/5)"),
        ("Triweight working-model bandwidth constant", (8*np.sqrt(np.pi)/3*square/moment**2)**.2,
         "[8 sqrt(pi) R(K) / (3 mu_2(K)^2)]^(1/5)")]:
        result.number("Kernel-choice footnote", name, "", value, "replication_reporting.py", 2, calculation)
    result.figures(SIMULATION_FIGURES, ["density_plots", "MSE_pseudoval_plots", "MSE_bandwidth_plots",
                                       "report", "counterfactuals/cdf_study"], include_densities=True)
    result.estimates(["simulation_csvs/summary_metrics.csv", "simulation_csvs/pointwise_metrics.csv",
                      "simulation_csvs/density_metrics.csv", "report/symmetry_statistics.csv",
                      "report/symmetry_prose_statistics.json", "report/cdf_completion_statistics.csv",
                      "report/cdf_tail_mass_statistics.csv", "counterfactuals/cdf_study/counterfactual_summary.csv"])
    return result.finish("Simulation results")


def export_empirical_results(source, output):
    result = _Results(source, output)
    counts = result.read("manuscript_numbers.json")
    countries = result.read("countries.csv")
    distribution = result.read("polish_cpv_distribution.csv")
    support = result.read("current_support.csv")
    mass = result.read("current_mass_accounting.csv")
    amounts = result.read("current_counterfactual_payments.csv")
    ranges = result.read("current_attachment_ranges.csv")
    selection = result.read("selection_flow.csv")
    focal = mass.loc[mass.n1.eq(1) & mass.n2.eq(1)].copy()
    sectors = {336: "Pharmaceuticals", 331: "Medical equipment"}
    for key, value in counts["paper_reporting_counts"].items():
        if isinstance(value, (int, float)):
            result.number("Data description / empirical appendix", key, "", value,
                          "estimates/manuscript_numbers.json")
    for key, decimals in [("CSV rows", 0), ("Distinct award IDs", 0),
                           ("reported_awards_noncancelled", 0), ("Polish award records", 1)]:
        result.number("Data description / empirical appendix", key + " (millions)", "",
                      counts["paper_reporting_counts"][key]/1e6, "estimates/manuscript_numbers.json", decimals,
                      "Divide the computed count by one million, then round as displayed")
    poland = _one(countries, ISO_COUNTRY_CODE="PL")
    result.number("Data description", "Complete Polish award records", "Poland", poland.complete,
                  "estimates/countries.csv")
    result.number("Data description", "Complete Polish award records rounded to thousands", "Poland",
                  round(poland.complete/1000)*1000, "estimates/countries.csv", calculation="Round complete count to nearest thousand")
    for cpv, name in sectors.items():
        eligible = support.loc[support.cpv.eq(cpv) & support.eligible.eq(True)]
        for key, value in [("Eligible composition cells", len(eligible)), ("Awards in eligible cells", eligible.lots.sum())]:
            result.number("Data and estimation", key, name, value, "estimates/current_support.csv")
        dist = _one(distribution, code=cpv)
        result.number("Empirical appendix", "Share of Polish award records (%)", name,
                      100*dist.share_of_polish_records, "estimates/polish_cpv_distribution.csv", 1)
        for row in counts["pre_cell_sample"]:
            if int(row["cpv3"]) == cpv:
                result.number("Empirical appendix", "Screened awards before cell-size threshold", name,
                              row["lots"], "estimates/manuscript_numbers.json")
        cell = focal.loc[focal.cpv.eq(cpv)]
        total = _one(cell, type=1).L
        missing = cell.unresolved_winning_observations.sum()
        for key, value, decimals in [("Originating-cell awards", total, 0), ("Nonfinite winning pseudo-costs", missing, 0),
                                     ("Nonfinite winning pseudo-costs (%)", 100*missing/total, 1)]:
            result.number("Counterfactual payments / empirical appendix", key, name, value,
                          "estimates/current_mass_accounting.csv", decimals)
        for row in selection.to_dict("records"):
            for suffix, quantity in [("", "Awards remaining"), ("_excluded", "Awards excluded at this stage")]:
                result.number("Sample selection (empirical appendix)", quantity, name + ": " + row["stage"],
                              row[str(cpv)+suffix], "estimates/selection_flow.csv")
    failed = result.read("current_failed_cells.csv")
    for row in failed.itertuples():
        count = _one(support, cpv=row.cpv, n1=row.n1, n2=row.n2).lots
        result.number("Empirical appendix", "Awards in eligible cell with failed inversion",
                      f"{sectors[row.cpv]}, ({row.n1},{row.n2})", count, "estimates/current_failed_cells.csv")
    payment_rows = []
    for row in amounts.itertuples():
        baseline = _one(amounts, cpv=row.cpv, scenario="FPA (observed)").baseline_fpa
        item = dict(sector=sectors[row.cpv], scenario=row.scenario, composition=row.composition, baseline_fpa_eur=baseline)
        if row.scenario == "FPA (observed)":
            result.number("Table 2", "Mean observed FPA payment (EUR)", sectors[row.cpv], baseline,
                          "estimates/current_counterfactual_payments.csv")
        for method in ("normalize", "recovered_endpoints", "optimistic", "pessimistic"):
            value = 100*(getattr(row, method)/baseline-1)
            item[method+"_percent"] = value
            result.number("Table 2", method.replace("_", " ") + " change (%)",
                          f"{sectors[row.cpv]}, {row.scenario}, {row.composition}", value,
                          "estimates/current_counterfactual_payments.csv", 1, "100*(payment / unrounded observed FPA mean - 1)")
        payment_rows.append(item)
    result.table("table_2.csv", "Table 2: counterfactual payments (% change from observed FPA)", pd.DataFrame(payment_rows))
    fields = ["winning_observations", "finite_wins", "distinct_finite_pseudocosts",
              "unresolved_low_cost_probability", "finite_probability", "unresolved_high_cost_probability"]
    mass_rows = []
    for row in focal.itertuples():
        label = f"{sectors[row.cpv]}, {'SME' if row.type == 1 else 'non-SME'}"
        item = dict(sector=sectors[row.cpv], bidder_type="SME" if row.type == 1 else "non-SME", originating_awards=row.L)
        for key in fields:
            probability = "probability" in key
            value = getattr(row, key)*(100 if probability else 1)
            item[key+("_percent" if probability else "")] = value
            result.number("Table 3", key.replace("_", " ")+(" (%)" if probability else ""), label,
                          value, "estimates/current_mass_accounting.csv", 2 if probability else 0)
        mass_rows.append(item)
    result.table("table_3.csv", "Table 3: observation counts and primitive probability masses", pd.DataFrame(mass_rows))
    range_rows = []
    for key in ("finite_min", "finite_max", "cost_iqr", "lower_cost", "upper_cost"):
        item = {"quantity": key}
        for cpv, name in sectors.items():
            value = _one(ranges, cpv=cpv)[key]
            item[name] = value
            result.number("Table 4", key.replace("_", " ")+" (EUR)", name, value,
                          "estimates/current_attachment_ranges.csv", 2)
        range_rows.append(item)
    result.table("table_4.csv", "Table 4: finite cost endpoints and assumed support", pd.DataFrame(range_rows))
    result.figures(EMPIRICAL_FIGURES, ["."])
    result.estimates([p.name for p in sorted(Path(source).glob("*.csv"))] + ["manuscript_numbers.json"])
    return result.finish("Empirical results")
