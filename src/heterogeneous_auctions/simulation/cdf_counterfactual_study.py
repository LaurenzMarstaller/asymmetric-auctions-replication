"""Notebook-driven comparison of five CDF-based SPA revenue estimators.

Every seed is retained, including failures. Each fit recovers primitives once
using the original bidder counts; only the revenue functional changes under
entry. Producing source/configuration fingerprints and small atomic checkpoints
prevent mixing implementations or losing an entire sample-size run.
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
from scipy.special import roots_legendre

from .cdf_counterfactuals import CDF_METHODS, compute_five_cdf_counterfactuals
from .estimators import GPV_Estimator_Two_Types_Winner_Only
from .provenance import implementation_provenance, scientific_configuration
from .raw_batches import configuration_hash


METHODS = CDF_METHODS


@dataclass(frozen=True)
class CDFCounterfactualStudyConfig:
    l_values: tuple[int, ...] = (500, 1250, 2500, 5000, 12500, 25000)
    n_sims: int = 10000
    seed_start: int = 1
    checkpoint_size: int = 25
    density_grid_size: int = 1000
    revision: str = "five-cdf-methods-2026-11-21"

    def __post_init__(self):
        for name, minimum in (("n_sims", 2), ("seed_start", 0), ("checkpoint_size", 1), ("density_grid_size", 100)):
            value = getattr(self, name)
            if isinstance(value, bool) or not np.isfinite(value) or int(value) != value or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}.")
        if not self.l_values or len(set(self.l_values)) != len(self.l_values):
            raise ValueError("l_values must be nonempty and distinct.")
        if any(isinstance(x, bool) or not np.isfinite(x) or int(x) != x or x < 10 for x in self.l_values):
            raise ValueError("l_values must contain integer auction counts >= 10.")


def _second_cdf(p, q, n1, n2):
    return p**n1*q**n2 + n1*(1-p)*p**(n1-1)*q**n2 + n2*(1-q)*q**(n2-1)*p**n1


def population_references(dgp):
    """True SPA revenues and baseline FPA revenue from the generating strategies."""
    if not dgp._bid_out.get("converged", False):
        raise ValueError("The baseline DGP equilibrium must converge.")
    compositions = {"baseline": (dgp.n1, dgp.n2), "add_type1": (dgp.n1+1, dgp.n2),
                    "add_type2": (dgp.n1, dgp.n2+1)}
    spa = {}
    for name, (n1, n2) in compositions.items():
        spa[name] = dgp.a + quad(lambda v: 1-_second_cdf(float(dgp.dgp1.F(v)),
            float(dgp.dgp2.F(v)), n1, n2), dgp.a, dgp.b, epsabs=1e-11)[0]
    x, weights = roots_legendre(500)
    z, weights = (x+1)/2, weights/2
    bids1 = np.asarray(dgp.bidOne(dgp.dgp1.F_inv(z**(1/dgp.n1))))
    bids2 = np.asarray(dgp.bidTwo(dgp.dgp2.F_inv(z**(1/dgp.n2))))
    fpa = float(weights @ np.maximum(bids1[:, None], bids2[None, :]) @ weights)
    return {"support": [dgp.a, dgp.b], "compositions": compositions, "spa": spa, "fpa": fpa,
            "dgp_converged": True, "first_step_bandwidth": "1.06 * sd(winning bids) * L**(-1/5)",
            "first_step_grid": "max(10000,L)", "bid_retention": "sample bandwidth trimming only",
            "primitive_recovery_counts": [dgp.n1, dgp.n2]}


_DGP = _CONFIG = _REFERENCES = None


def _initialize_worker(dgp, config, references):
    global _DGP, _CONFIG, _REFERENCES
    _DGP, _CONFIG, _REFERENCES = dgp, config, references


def _study_seed(job):
    size, seed = job
    dgp, config, refs = _DGP, _CONFIG, _REFERENCES
    record = {"L": size, "seed": seed, "fpa": np.nan, "fit_error": "", "density_error": ""}
    for composition in refs["compositions"]:
        record.update({f"{composition}__{method}": np.nan for method in METHODS})
    record.update({f"error__{method}": "" for method in METHODS})
    try:
        sample = dgp.sample(L=size, seed=seed, winner_only=True)
        record["fpa"] = float(sample.winning_bid.mean())
        fit = GPV_Estimator_Two_Types_Winner_Only(kernel="triweight")
        try:
            fit.fit(sample, I=dgp.I, n1=dgp.n1, n2=dgp.n2, bandwidth_scalar=1.0,
                    grid_size=config.density_grid_size, v_grid_min=0.0, v_grid_max=2.6,
                    bid_interior_bounds=None, robust_bandwidth=False, first_step_grid_size=None)
        except ValueError as exc:
            # This documented density-only failure occurs after complete CDF
            # recovery. No density enters any of the five functionals.
            if "density is unavailable: positive finite" not in str(exc) or not fit.primitive_cdf_by_type:
                raise
            record["density_error"] = str(exc)
        cdf1, cdf2 = (fit.primitive_cdf_by_type[j] for j in (1, 2))
        result = compute_five_cdf_counterfactuals(cdf1, cdf2, support=refs["support"],
                                                compositions=refs["compositions"])
        record.update(h_r=fit.h_r, first_step_grid_size=fit.first_step_grid_size)
        for composition, revenues in result["revenues"].items():
            for method, value in revenues.items():
                record[f"{composition}__{method}"] = value
        for method, error in result["errors"].items():
            record[f"error__{method}"] = error
        record["diagnostics"] = json.dumps(result["diagnostics"], sort_keys=True)
    except (ValueError, FloatingPointError) as exc:
        record["fit_error"] = str(exc)
    return record


def summarize_study(records, refs):
    """Save both method-specific summaries and comparisons on identical seeds."""
    metrics = [f"{c}__{m}" for c in refs["compositions"] for m in METHODS]
    rows = []
    for size, group in records.groupby("L", sort=True):
        matched = np.isfinite(group[metrics].to_numpy(dtype=float)).all(axis=1)
        for sample, selection in (("all_valid", group), ("matched", group.loc[matched])):
            for composition, methods in [(c, METHODS) for c in refs["compositions"]] + [("baseline", ("fpa",))]:
                for method in methods:
                    key = "fpa" if method == "fpa" else f"{composition}__{method}"
                    values = selection[key].to_numpy(dtype=float)
                    values = values[np.isfinite(values)]
                    n = len(values)
                    truth = refs["fpa"] if method == "fpa" else refs["spa"][composition]
                    rows.append({"sample": sample, "L": int(size), "composition": composition,
                        "method": method, "attempted": len(group), "valid": n, "matched_valid": int(matched.sum()),
                        "mean": float(np.mean(values)) if n else np.nan,
                        "mcse": float(np.std(values, ddof=1)/np.sqrt(n)) if n > 1 else np.nan,
                        "p05": float(np.quantile(values, .05)) if n else np.nan,
                        "p95": float(np.quantile(values, .95)) if n else np.nan,
                        "truth": truth, "bias": float(np.mean(values)-truth) if n else np.nan,
                        "rmse": float(np.sqrt(np.mean((values-truth)**2))) if n else np.nan})
    return pd.DataFrame(rows)


def _write_csv(frame, path):
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _validate_batch(frame, *, size, seeds, path):
    if len(frame) != len(seeds) or set(frame.seed) != set(seeds) or not (frame.L == size).all():
        raise ValueError(f"Incomplete, duplicate, or wrong sample-size checkpoint: {path}")


def run_cdf_counterfactual_study(dgp, config, output_dir, *, n_jobs=1):
    """Compute small resumable checkpoints; analyze-only never fits or samples."""
    if isinstance(n_jobs, bool) or int(n_jobs) != n_jobs or n_jobs < 1:
        raise ValueError('n_jobs must be a positive integer.')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    spec = {'config': asdict(config), 'dgp': scientific_configuration(dgp)}
    digest = configuration_hash(spec)
    provenance = implementation_provenance(dgp)
    fingerprint = configuration_hash({'configuration': spec, 'implementation': provenance})
    manifest_path = output_dir / 'study_manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest['configuration_hash'] != digest:
            raise ValueError('Existing CDF study configuration differs; use a new directory.')
        saved = configuration_hash({'configuration': {'config': manifest['config'], 'dgp': manifest['dgp']}, 'implementation': manifest.get('producing_provenance')})
        if manifest.get('producing_fingerprint') != saved:
            raise ValueError('Invalid producing fingerprint.')
        if 'all' != 'analyze' and saved != fingerprint:
            raise ValueError('Producing implementation changed; use a new directory.')
        refs = manifest['references']
    else:
        if any(output_dir.glob('batch_*.csv')):
            raise ValueError('Checkpoints without producing manifest cannot be resumed.')
        refs = population_references(dgp)
        if implementation_provenance(dgp) != provenance:
            raise ValueError('Sources changed while computing references.')
        manifest = {**spec, 'configuration_hash': digest, 'references': refs, 'producing_provenance': provenance, 'producing_fingerprint': fingerprint}
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    _initialize_worker(dgp, config, refs)
    frames = []
    for size in config.l_values:
        for start in range(config.seed_start, config.seed_start + config.n_sims, config.checkpoint_size):
            seeds = list(range(start, min(start + config.checkpoint_size, config.seed_start + config.n_sims)))
            path = output_dir / f'batch_L{size}_seed{start}.csv'
            if path.exists():
                frame = pd.read_csv(path, float_precision='round_trip')
                _validate_batch(frame, size=size, seeds=seeds, path=path)
            else:
                if implementation_provenance(dgp) != provenance:
                    raise ValueError('Sources changed during computation; refusing mixed-provenance output.')
                jobs = [(size, seed) for seed in seeds]
                if n_jobs > 1:
                    with ProcessPoolExecutor(max_workers=n_jobs, initializer=_initialize_worker, initargs=(dgp, config, refs), mp_context=multiprocessing.get_context('fork')) as pool:
                        rows = list(pool.map(_study_seed, jobs, chunksize=1))
                else:
                    rows = list(map(_study_seed, jobs))
                if implementation_provenance(dgp) != provenance:
                    raise ValueError('Sources changed during computation; refusing to save checkpoint.')
                frame = pd.DataFrame(rows)
                _write_csv(frame, path)
                print(f'CDF study: L={size:,}, replications {seeds[-1] - config.seed_start + 1}/{config.n_sims}', flush=True)
            frames.append(frame)
    analysis = {'producing_fingerprint': manifest['producing_fingerprint'], 'analysis_provenance': provenance}
    analyses = output_dir / 'analyses'
    analyses.mkdir(exist_ok=True)
    (analyses / f'analysis-{configuration_hash(analysis)}.json').write_text(json.dumps(analysis, indent=2) + '\n')
    records = pd.concat(frames, ignore_index=True)
    _write_csv(records, output_dir / 'counterfactual_estimates.csv')
    summary = summarize_study(records, refs)
    _write_csv(summary, output_dir / 'counterfactual_summary.csv')
    return summary


def plot_cdf_counterfactual_study(output_dir):
    """Plot the paper’s counterfactual revenue figure from the saved simulation estimates."""
    from .diagnostics import _get_pyplot
    output_dir = Path(output_dir)
    summary = pd.read_csv(output_dir / 'counterfactual_summary.csv')
    manifest = json.loads((output_dir / 'study_manifest.json').read_text())
    refs = manifest['references']
    summary = summary[summary['sample'] == 'matched']
    plt = _get_pyplot()
    styles = {'pessimistic': ('#0072B2', 'v', 'Pessimistic'), 'optimistic': ('#D55E00', '^', 'Optimistic'), 'support_endpoints': ('#CC79A7', 'D', 'Support endpoints'), 'recovered_endpoints': ('#E69F00', 's', 'Recovered endpoints'), 'normalize': ('#009E73', 'o', 'CDF normalized')}
    fig, axes = plt.subplots(3, 1, figsize=(6.3, 7.0), sharex=True, sharey=True)
    order = ('normalize', 'recovered_endpoints', 'optimistic', 'support_endpoints', 'pessimistic')
    line_styles = {'normalize': '-', 'optimistic': '-.', 'recovered_endpoints': ':', 'support_endpoints': '-', 'pessimistic': '--'}
    marker_sizes = {'normalize': 4, 'optimistic': 7, 'recovered_endpoints': 3, 'support_endpoints': 3, 'pessimistic': 7}
    row_names = {'baseline': 'Baseline', 'add_type1': 'Add one type-1 bidder', 'add_type2': 'Add one type-2 bidder'}
    baseline_truth = refs['spa']['baseline']
    for panel, (ax, (composition, counts)) in enumerate(zip(axes, refs['compositions'].items())):
        group = summary[summary.composition == composition]
        for method, (color, marker, label) in styles.items():
            data = group[group.method == method].sort_values('L')
            x = data.L.to_numpy()
            ax.fill_between(x, data.p05.to_numpy(), data.p95.to_numpy(), color=color, alpha=0.08, linewidth=0, zorder=0)
        truth = refs['spa'][composition]
        ax.axhline(truth, color='black', ls='--', lw=1.2, zorder=1, label='True SPA revenue')
        if composition == 'baseline':
            data = group[group.method == 'fpa'].sort_values('L')
            ax.plot(data.L, data['mean'], color='#666666', marker='x', ms=4, ls=':', lw=1, zorder=2, label='Observed FPA mean')
            ax.axhline(refs['fpa'], color='#666666', ls='-.', lw=1, zorder=1, label='True baseline FPA')
            benchmark_label = f"True SPA {truth:.4f}; True FPA {refs['fpa']:.4f}"
        else:
            ax.axhline(baseline_truth, color='#777777', ls=':', lw=1.2, zorder=1, label='True baseline SPA')
            ax.annotate(f'Baseline SPA {baseline_truth:.4f}', xy=(0.98, baseline_truth), xycoords=('axes fraction', 'data'), xytext=(0, -5), textcoords='offset points', ha='right', va='top', fontsize=9, color='#555555')
            benchmark_label = f'True SPA {truth:.4f}'
        ax.annotate(benchmark_label, xy=(0.98, truth), xycoords=('axes fraction', 'data'), xytext=(0, -5), textcoords='offset points', ha='right', va='top', fontsize=9, color='black')
        for method in order:
            color, marker, label = styles[method]
            data = group[group.method == method].sort_values('L')
            ax.plot(data.L, data['mean'], color=color, marker=marker, ms=marker_sizes[method], ls=line_styles[method], lw=1.8 if method == 'support_endpoints' else 1.3, markerfacecolor='none' if method in {'pessimistic', 'optimistic'} else color, markeredgewidth=1.0, zorder=6 if method == 'pessimistic' else 4, label=label)
        ax.set_title(f'({chr(97 + panel)}) {row_names[composition]}: ({counts[0]}, {counts[1]})', fontsize=11, loc='left')
        ax.set_xscale('log')
        ticks = manifest['config']['l_values']
        ax.set_xticks(ticks, [f'{n:,}' for n in ticks], rotation=0, ha='center')
        ax.tick_params(axis='both', labelsize=10)
        ax.grid(visible=False)
        ax.minorticks_off()
    legend_handles, legend_labels = axes[0].get_legend_handles_labels()
    legend = dict(zip(legend_labels, legend_handles))
    labels = [styles[method][2] for method in ('pessimistic', 'optimistic', 'normalize', 'support_endpoints', 'recovered_endpoints')]
    labels += ['Observed FPA mean']
    handles = [legend[label] for label in labels]
    axes[-1].set_xlabel('Auctions per sample (L)', fontsize=11)
    fig.supylabel('Expected revenue', fontsize=11, x=0.01)
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1), ncol=2, frameon=False, fontsize=10, handlelength=2.8, columnspacing=2)
    fig.tight_layout(rect=(0.035, 0.01, 1, 0.91), h_pad=1.0)
    paths = []
    for suffix in ('pdf', 'png'):
        stem = 'counterfactual_five_methods_paper'
        path = output_dir / f'{stem}.{suffix}'
        fig.savefig(path, dpi=180)
        paths.append(path)
    plt.close(fig)
    return paths
