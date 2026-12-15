"""Paired fixed and expanding SPA-completion experiments.

The notebook owns the scientific settings and launches this module. Outputs
retain every attempted seed, including fit failures and quantile fallbacks.
Observed FPA revenue is a sample mean, never a structural solver substitute.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq

from .counterfactuals_from_fit import (
    CompletedPrimitiveCDF,
    complete_primitive_cdf,
    expected_spa_revenue_two_types_from_cdfs,
    expected_spa_revenue_two_types_from_completed_cdfs,
    prepare_shared_normalized_primitives,
)
from .estimators import GPV_Estimator_Two_Types_Winner_Only
from .provenance import implementation_provenance, scientific_configuration
from .raw_batches import configuration_hash


@dataclass(frozen=True)
class CompletionStudyConfig:
    l_values: tuple[int, ...] = (250, 500, 1000, 2500, 5000, 10000, 25000, 100000)
    n_sims: int = 500
    seed_start: int = 210001
    fixed_bid_value_anchors: tuple[float, float] = (0.056, 2.49)
    fixed_attachments: tuple[float, float] = (0.9, 2.1)
    quantile_fraction_at_1000: float = 0.05
    quantile_exponent: float = 0.25
    minimum_density_grid: int = 1000
    revision: str = "closed-attachment-completions-2026-11-15"

    def __post_init__(self):
        if not self.l_values or any(int(x) != x or x < 10 for x in self.l_values):
            raise ValueError("l_values must contain integer sample sizes >= 10.")
        if len(set(self.l_values)) != len(self.l_values):
            raise ValueError("l_values must be distinct.")
        if self.n_sims < 2 or int(self.n_sims) != self.n_sims or self.seed_start < 0:
            raise ValueError("At least two replications and a nonnegative seed are required.")
        if not 0 < self.quantile_fraction_at_1000 < 0.5 or self.quantile_exponent <= 0:
            raise ValueError("Quantile fraction must be in (0, .5) and exponent positive.")
        if self.minimum_density_grid < 100:
            raise ValueError("The density grid must have at least 100 points.")
        for bounds in (self.fixed_bid_value_anchors, self.fixed_attachments):
            if len(bounds) != 2 or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
                raise ValueError("Fixed intervals must have ordered finite endpoints.")


class ProperCompletedCDF(CompletedPrimitiveCDF):
    """Compatibility name for the shared right-continuous closed completion."""


def proper_completion(cdf, *, mode: str, support, attachments):
    completed = complete_primitive_cdf(
        cdf, completion_mode=mode,
        support_lower_bound=support[0], support_upper_bound=support[1],
        interior_lower=attachments[0], interior_upper=attachments[1],
    )
    return ProperCompletedCDF(**vars(completed))


def expanding_attachments(cdfs, *, support, sample_size: int, config: CompletionStudyConfig):
    """Central quantiles of each finite primitive subdistribution.

    Quantile selection uses conditional finite mass only to choose locations.
    The completions ALWAYS use the original absolute primitive CDF levels.
    A vanishing support guard keeps cutoffs strictly inside [a,b]. A declared
    deterministic fallback defines an interval when finite quantiles overlap
    badly; its occurrence is recorded, not silently discarded.
    """
    a, b = map(float, support)
    alpha = min(0.10, config.quantile_fraction_at_1000 * (sample_size / 1000) ** -config.quantile_exponent)
    guard = (b - a) / (4 * np.sqrt(sample_size))
    lower, upper = [], []
    diagnostic = {"alpha": alpha, "guard": guard, "attachment_fallback": False}
    for j, cdf in enumerate(cdfs, 1):
        nodes = np.unique(np.asarray(cdf.value_nodes)[np.isfinite(cdf.value_nodes)])
        p_minus = float(cdf.cdf(-np.inf))
        p_finite_top = float(cdf.cdf(np.finfo(float).max))
        finite_mass = p_finite_top - p_minus
        diagnostic[f"finite_mass_type{j}"] = finite_mass
        diagnostic[f"lower_unresolved_type{j}"] = p_minus
        diagnostic[f"upper_unresolved_type{j}"] = 1 - p_finite_top
        if nodes.size == 0 or finite_mass <= 1e-12:
            diagnostic["attachment_fallback"] = True
            continue
        levels = np.asarray(cdf.cdf(nodes), dtype=float)
        indices = np.searchsorted(
            levels, [p_minus + alpha * finite_mass, p_minus + (1 - alpha) * finite_mass],
            side="left",
        )
        low, high = nodes[np.minimum(indices, nodes.size - 1)]
        lower.append(float(low))
        upper.append(float(high))
    ell = max([a + guard, *lower])
    u = min([b - guard, *upper])
    if diagnostic["attachment_fallback"] or not a < ell < u < b:
        diagnostic["attachment_fallback"] = True
        ell, u = a + guard, b - guard
    return (ell, u), diagnostic


def _second_cdf(p, q, n1, n2):
    return p**n1 * q**n2 + n1 * (1-p) * p**(n1-1) * q**n2 + n2 * (1-q) * q**(n2-1) * p**n1


def population_references(dgp, config):
    if not dgp._bid_out.get("converged", False):
        raise ValueError("The baseline DGP equilibrium must converge before simulation.")
    a, b = dgp.a, dgp.b
    lo, hi = config.fixed_bid_value_anchors
    if not a < lo < hi < b or not a < config.fixed_attachments[0] < config.fixed_attachments[1] < b:
        raise ValueError("Scientific intervals must be strictly within the maintained value support.")
    bounds = (min(float(dgp.bidOne(lo)), float(dgp.bidTwo(lo))),
              max(float(dgp.bidOne(hi)), float(dgp.bidTwo(hi))))
    intervals = [
        [brentq(lambda v: float(beta(v)) - bid, a, b) for bid in bounds]
        for beta in (dgp.bidOne, dgp.bidTwo)
    ]
    distributions = (dgp.dgp1, dgp.dgp2)
    def s(v):
        return _second_cdf(float(distributions[0].F(v)), float(distributions[1].F(v)), dgp.n1, dgp.n2)
    oracle_spa = a + quad(lambda v: 1-s(v), a, b, epsabs=1e-10)[0]
    ell, u = config.fixed_attachments
    interior_area = quad(lambda v: 1-s(v), ell, u, epsabs=1e-10)[0]
    pessimistic = a + (ell-a) * (1-s(ell)) + interior_area
    optimistic = ell + interior_area + (b-u) * (1-s(u))
    def normalized_survival(v):
        levels = [np.clip((float(dist.F(v))-float(dist.F(x))) /
                          (float(dist.F(y))-float(dist.F(x))), 0, 1)
                  for dist, (x, y) in zip(distributions, intervals)]
        return 1-_second_cdf(*levels, dgp.n1, dgp.n2)
    knots = sorted({a, b, *np.asarray(intervals).ravel()})
    normalized = a + sum(quad(normalized_survival, x, y, epsabs=1e-10)[0]
                         for x, y in zip(knots[:-1], knots[1:]))
    # Probability integration over independent type maxima; no structural
    # counterfactual solve. The DGP's baseline bid functions are held fixed.
    from scipy.special import roots_legendre
    x, w = roots_legendre(500)
    z, w = (x+1)/2, w/2
    bids1 = np.asarray(dgp.bidOne(dgp.dgp1.F_inv(z ** (1/dgp.n1))))
    bids2 = np.asarray(dgp.bidTwo(dgp.dgp2.F_inv(z ** (1/dgp.n2))))
    oracle_fpa = float(w @ np.maximum(bids1[:, None], bids2[None, :]) @ w)
    return {
        "support": [a, b], "bid_bounds": list(bounds),
        "population_value_intervals": intervals, "spa": oracle_spa, "fpa": oracle_fpa,
        "pessimistic": pessimistic, "optimistic": optimistic, "normalized": normalized,
        "dgp_converged": bool(dgp._bid_out.get("converged", False)),
    }


_DGP = None
_CONFIG = None
_REFERENCES = None


def _initialize_worker(dgp, config, references):
    global _DGP, _CONFIG, _REFERENCES
    _DGP, _CONFIG, _REFERENCES = dgp, config, references


def _study_seed(job):
    sample_size, seed = job
    dgp, config, refs = _DGP, _CONFIG, _REFERENCES
    sample = dgp.sample(L=sample_size, seed=seed, winner_only=True)
    sample_fpa = float(sample.winning_bid.mean())
    output = []
    for design in ("fixed", "expanding"):
        record = {"design": design, "L": sample_size, "seed": seed,
                  "fpa": sample_fpa, "pessimistic": np.nan, "optimistic": np.nan,
                  "normalized": np.nan, "fit_error": "", "normalization_error": "",
                  "attachment_fallback": False}
        try:
            fit = GPV_Estimator_Two_Types_Winner_Only(kernel="triweight")
            # Refining grids prevent a permanent numerical resolution floor.
            value_grid_size = max(config.minimum_density_grid, int(np.ceil(4*np.sqrt(sample_size))))
            fit.fit(
                sample, I=dgp.I, n1=dgp.n1, n2=dgp.n2,
                grid_size=value_grid_size, v_grid_min=0.0, v_grid_max=2.6,
                bid_interior_bounds=tuple(refs["bid_bounds"]) if design == "fixed" else None,
                first_step_grid_size=None,
            )
            cdfs = [fit.primitive_cdf_by_type[j] for j in (1, 2)]
            attachments = config.fixed_attachments
            if design == "expanding":
                attachments, diagnostic = expanding_attachments(
                    cdfs, support=refs["support"], sample_size=sample_size, config=config)
                record.update(diagnostic)
            ell, u = attachments
            record.update(ell=ell, u=u, h_r=fit.h_r,
                          first_step_grid_size=fit.first_step_grid_size, density_grid_size=value_grid_size)
            for j, cdf in enumerate(cdfs, 1):
                record[f"lower_mass_type{j}"] = float(cdf.cdf(np.nextafter(ell, -np.inf)))
                record[f"upper_mass_type{j}"] = 1-float(cdf.cdf(u))
                low, high = cdf.reliable_bounds
                record[f"mapped_endpoint_contains_type{j}"] = bool(np.isfinite([low, high]).all()
                                                                 and low <= ell < u <= high)
            for mode in ("pessimistic", "optimistic"):
                completed = [proper_completion(cdf, mode=mode, support=refs["support"],
                                               attachments=attachments) for cdf in cdfs]
                record[mode] = expected_spa_revenue_two_types_from_completed_cdfs(
                    *completed, n1=dgp.n1, n2=dgp.n2)
            if record["pessimistic"] > record["optimistic"] + 1e-10:
                raise AssertionError("Completion ordering failed.")
            record["completion_width"] = record["optimistic"] - record["pessimistic"]
            record["brackets_spa_truth"] = record["pessimistic"] <= refs["spa"] <= record["optimistic"]
            try:
                # SPA requires no positive-common-support restriction. Use the
                # whole fitted density on the maintained support, with no
                # additional quantile trim, density floor or smoothing.
                nominal = prepare_shared_normalized_primitives(
                    fit.v_grid, fit.f1_on_v_grid, fit.f2_on_v_grid,
                    config={"support_lower_bound": dgp.a, "support_upper_bound": dgp.b,
                            "normalization_smoothing_passes": 0, "normalization_quantile_trim": 0,
                            "trim_mass_epsilon": 0, "trim_density_floor": 0},
                )
                record["normalized"] = expected_spa_revenue_two_types_from_cdfs(
                    nominal.v_grid, nominal.cdf1, nominal.cdf2, n1=dgp.n1, n2=dgp.n2)
                record["density_mass_type1"] = nominal.diagnostics["raw_support_mass_type1"]
                record["density_mass_type2"] = nominal.diagnostics["raw_support_mass_type2"]
            except (ValueError, FloatingPointError) as exc:
                record["normalization_error"] = str(exc)
        except (ValueError, FloatingPointError) as exc:
            record["fit_error"] = str(exc)
        output.append(record)
    return output


def summarize_study(records, refs):
    rows = []
    for (design, size), group in records.groupby(["design", "L"], sort=True):
        for metric in ("pessimistic", "optimistic", "normalized", "fpa"):
            values = group[metric].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            truth = refs["fpa"] if metric == "fpa" else refs["spa"]
            target = refs[metric] if design == "fixed" else truth
            n = values.size
            rows.append(dict(
                design=design, L=int(size), metric=metric, attempted=len(group), valid=n,
                mean=float(np.mean(values)) if n else np.nan,
                mcse=float(np.std(values, ddof=1)/np.sqrt(n)) if n > 1 else np.nan,
                p05=float(np.quantile(values, .05)) if n else np.nan,
                p95=float(np.quantile(values, .95)) if n else np.nan,
                target=target, full_support_truth=truth,
                bias_to_target=float(np.mean(values)-target) if n else np.nan,
                rmse_to_target=float(np.sqrt(np.mean((values-target)**2))) if n else np.nan,
                rmse_to_truth=float(np.sqrt(np.mean((values-truth)**2))) if n else np.nan,
            ))
    return pd.DataFrame(rows)


def run_completion_study(dgp, config, output_dir, *, n_jobs=1, stage="all"):
    """Persist seed records by sample size; analysis never resamples."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if stage not in {"all", "compute", "analyze"}:
        raise ValueError("stage must be all, compute or analyze.")
    spec = {"config": asdict(config), "dgp": scientific_configuration(dgp)}
    digest = configuration_hash(spec)
    provenance = implementation_provenance(dgp)
    fingerprint = configuration_hash({"configuration": spec, "implementation": provenance})
    manifest_path = output_dir / "study_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["configuration_hash"] != digest:
            raise ValueError("Existing completion-study output has a different configuration.")
        saved_fingerprint = configuration_hash({
            "configuration": {"config": manifest["config"], "dgp": manifest["dgp"]},
            "implementation": manifest.get("producing_provenance")})
        if manifest.get("producing_fingerprint") != saved_fingerprint:
            raise ValueError("Completion-study producing fingerprint is missing or invalid; recompute in a new directory.")
        if stage != "analyze" and saved_fingerprint != fingerprint:
            raise ValueError("Existing completion-study output has a different producing implementation; use a new directory.")
        refs = manifest["references"]
    elif stage == "analyze":
        raise FileNotFoundError(manifest_path)
    else:
        if any(output_dir.glob("seeds_L*.csv")):
            raise ValueError("Completion seed files lack a producing manifest; use a new directory.")
        refs = population_references(dgp, config)
        if implementation_provenance(dgp) != provenance:
            raise ValueError("Scientific sources changed while computing completion references; use a new directory.")
        manifest = {**spec, "configuration_hash": digest, "references": refs,
                    "producing_provenance": provenance, "producing_fingerprint": fingerprint}
        manifest_path.write_text(json.dumps(manifest, indent=2)+"\n")
    if stage == "analyze":
        analyses = output_dir / "analyses"
        analyses.mkdir(exist_ok=True)
        analysis = {"producing_fingerprint": manifest["producing_fingerprint"],
                    "analysis_provenance": provenance}
        (analyses / f"analysis-{configuration_hash(analysis)}.json").write_text(
            json.dumps(analysis, indent=2, sort_keys=True)+"\n")
    _initialize_worker(dgp, config, refs)
    executor = None
    if stage != "analyze" and n_jobs > 1:
        executor = ProcessPoolExecutor(max_workers=n_jobs, initializer=_initialize_worker,
                                       initargs=(dgp, config, refs),
                                       mp_context=multiprocessing.get_context("fork"))
    try:
        for size in config.l_values:
            if stage != "analyze" and implementation_provenance(dgp) != provenance:
                raise ValueError("Scientific sources changed during the completion study; use a new directory.")
            path = output_dir / f"seeds_L{size}.csv"
            if path.exists():
                cached = pd.read_csv(path)
                expected = {(d, s) for d in ("fixed", "expanding")
                            for s in range(config.seed_start, config.seed_start+config.n_sims)}
                if set(zip(cached.design, cached.seed)) != expected or len(cached) != 2*config.n_sims:
                    raise ValueError(f"Incomplete or duplicate seed records: {path}")
                continue
            if stage == "analyze":
                raise FileNotFoundError(path)
            jobs = [(size, s) for s in range(config.seed_start, config.seed_start+config.n_sims)]
            iterator = executor.map(_study_seed, jobs, chunksize=5) if executor else map(_study_seed, jobs)
            rows = []
            for i, result in enumerate(iterator, 1):
                rows.extend(result)
                if i % 100 == 0 or i == config.n_sims:
                    print(f"Completion study: L={size:,}, paired seeds {i}/{config.n_sims}", flush=True)
            frame = pd.DataFrame(rows)
            if implementation_provenance(dgp) != provenance:
                raise ValueError("Scientific sources changed during the completion study; refusing to save these seeds.")
            temporary = path.with_suffix(".tmp")
            frame.to_csv(temporary, index=False)
            temporary.replace(path)
    finally:
        if executor:
            executor.shutdown()
    records = pd.concat([pd.read_csv(output_dir/f"seeds_L{n}.csv") for n in config.l_values], ignore_index=True)
    records.to_csv(output_dir/"counterfactual_estimates.csv", index=False)
    summary = summarize_study(records, refs)
    summary.to_csv(output_dir/"counterfactual_summary.csv", index=False)
    diagnostics = records.groupby(["design", "L"]).agg(
        attempted=("seed", "size"), valid_completions=("pessimistic", "count"),
        mean_lower_attachment=("ell", "mean"), mean_upper_attachment=("u", "mean"),
        mean_completion_width=("completion_width", "mean"),
        attachment_fallback_rate=("attachment_fallback", "mean"),
        empirical_bracketing_rate=("brackets_spa_truth", "mean"),
    ).reset_index()
    diagnostics.to_csv(output_dir/"attachment_diagnostics.csv", index=False)
    return summary


def plot_completion_study(output_dir):
    """Two revenue figures with matched axes and Monte Carlo uncertainty."""
    from .diagnostics import _get_pyplot
    from matplotlib.lines import Line2D
    output_dir = Path(output_dir)
    summary = pd.read_csv(output_dir/"counterfactual_summary.csv")
    manifest = json.loads((output_dir/"study_manifest.json").read_text())
    refs = manifest["references"]
    _write_latex_results(output_dir, summary, manifest)
    plt = _get_pyplot()
    styles = {"pessimistic": ("#D55E00", "v", "SPA pessimistic"),
              "optimistic": ("#0072B2", "^", "SPA optimistic"),
              "normalized": ("#009E73", "o", "SPA normalized"),
              "fpa": ("#7A5195", "s", "FPA sample mean")}
    paths = []
    all_means = summary["mean"].dropna()
    ymin = min(all_means.min(), refs["pessimistic"], refs["fpa"]) - .055
    ymax = max(all_means.max(), refs["optimistic"], refs["spa"]) + .055
    for design in ("fixed", "expanding"):
        fig, ax = plt.subplots(figsize=(8.4, 5.5))
        legend = []
        rows = summary[summary.design == design]
        for metric, (color, marker, label) in styles.items():
            part = rows[rows.metric == metric].sort_values("L")
            x = part.L.to_numpy()
            ax.plot(x, part["mean"], color=color, marker=marker, ms=4, lw=1.6)
            ax.fill_between(x, part["mean"]-1.96*part.mcse, part["mean"]+1.96*part.mcse,
                            color=color, alpha=.14, linewidth=0)
            legend.append(Line2D([], [], color=color, marker=marker, ms=4, label=label))
            if design == "fixed" and metric != "fpa":
                ax.axhline(refs[metric], color=color, linestyle="--", lw=1, alpha=.85)
        ax.axhline(refs["spa"], color="#222222", lw=1.5, linestyle=":")
        legend.append(Line2D([], [], color="#222222", lw=1.5, linestyle=":", label="Full-support SPA oracle"))
        if design == "fixed":
            legend.append(Line2D([], [], color="#777777", lw=1, linestyle="--",
                                 label="Population target (matching color)"))
        ax.set_ylabel("Mean revenue")
        ax.set_ylim(ymin, ymax)
        ax.set_xscale("log")
        ticks = sorted(rows.L.unique())
        ax.set_xticks(ticks, [f"{x:,}" for x in ticks], rotation=40, ha="right", fontsize=10)
        ax.set_xlabel("Number of auctions L")
        ax.grid(alpha=.2, linewidth=.5)
        title = "Fixed attachments; broad fixed bid interval" if design == "fixed" else "Expanding attachments from estimated CDF quantiles"
        fig.suptitle(title, fontsize=14, y=.98)
        fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.5, .015),
                   ncol=2, frameon=False, fontsize=10)
        fig.subplots_adjust(left=.12, right=.97, top=.88, bottom=.32)
        for extension in ("pdf", "png"):
            path = output_dir/f"counterfactual_{design}_attachments.{extension}"
            fig.savefig(path, dpi=180)
            paths.append(path)
        plt.close(fig)
    return paths


def _write_latex_results(output_dir, summary, manifest):
    """Export the appendix's numerical statements from the plotted records."""
    records = pd.read_csv(output_dir/"counterfactual_estimates.csv")
    diagnostics = pd.read_csv(output_dir/"attachment_diagnostics.csv")
    refs = manifest["references"]
    largest, smallest = int(summary.L.max()), int(summary.L.min())
    def statistic(design, size, metric, column="mean"):
        row = summary[(summary.design == design) & (summary.L == size) & (summary.metric == metric)]
        return float(row.iloc[0][column])
    def diagnostic(design, size, column):
        return float(diagnostics[(diagnostics.design == design) & (diagnostics.L == size)].iloc[0][column])
    values = {
        "CFReplications": str(manifest["config"]["n_sims"]),
        "CFMaxL": f"{largest:,}", "CFMinL": f"{smallest:,}",
        "CFOracleSPA": f"{refs['spa']:.4f}", "CFOracleFPA": f"{refs['fpa']:.4f}",
        "CFFixedPessTarget": f"{refs['pessimistic']:.4f}",
        "CFFixedOptTarget": f"{refs['optimistic']:.4f}",
        "CFFixedNormTarget": f"{refs['normalized']:.4f}",
        "CFNormMeanStart": f"{statistic('fixed', smallest, 'normalized'):.4f}",
        "CFNormMeanEnd": f"{statistic('fixed', largest, 'normalized'):.4f}",
        "CFExpandWidthStart": f"{diagnostic('expanding', smallest, 'mean_completion_width'):.4f}",
        "CFExpandWidthEnd": f"{diagnostic('expanding', largest, 'mean_completion_width'):.4f}",
        "CFFixedWidthEnd": f"{diagnostic('fixed', largest, 'mean_completion_width'):.4f}",
        "CFExpandLowerStart": f"{diagnostic('expanding', smallest, 'mean_lower_attachment'):.4f}",
        "CFExpandUpperStart": f"{diagnostic('expanding', smallest, 'mean_upper_attachment'):.4f}",
        "CFExpandLowerEnd": f"{diagnostic('expanding', largest, 'mean_lower_attachment'):.4f}",
        "CFExpandUpperEnd": f"{diagnostic('expanding', largest, 'mean_upper_attachment'):.4f}",
        "CFFallbackCount": str(int(records.attachment_fallback.sum())),
        "CFFitFailureCount": str(int(records.fit_error.notna().sum())),
        "CFNormFailureCount": str(int(records.normalization_error.notna().sum())),
    }
    lines = ["% Generated from the saved completion-study records; do not edit numbers."]
    lines += [rf"\newcommand{{\{key}}}{{{value}}}" for key, value in values.items()]
    lines += [r"\newcommand{\CFStudyTable}{%",
              r"\begin{tabular}{r r r r r r}",
              r"\toprule",
              r"& \multicolumn{2}{c}{Fixed attachments} & \multicolumn{2}{c}{Expanding attachments} & \\",
              r"$L$ & Pessimistic & Optimistic & Pessimistic & Optimistic & Normalized SPA\\",
              r"\midrule"]
    for size in sorted(summary.L.unique()):
        numbers = [statistic(design, size, metric) for design, metric in
                   (("fixed", "pessimistic"), ("fixed", "optimistic"),
                    ("expanding", "pessimistic"), ("expanding", "optimistic"),
                    ("fixed", "normalized"))]
        lines.append(f"{size:,} & " + " & ".join(f"{v:.4f}" for v in numbers) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}}"]
    (output_dir/"counterfactual_study_results.tex").write_text("\n".join(lines)+"\n")
