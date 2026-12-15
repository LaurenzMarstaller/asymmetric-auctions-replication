"""Check manuscript numbers against canonical outputs and assemble generated figures.

This module performs reporting arithmetic only; estimators stay in their existing
modules/notebooks. Manuscript numbers are never silently overwritten. A failed
check leaves an inspectable JSON report and prevents a strict verification claim.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
import pandas as pd
from scipy.integrate import quad, trapezoid


EMPIRICAL_FIGURES = {
    "cell_cdfs.png": "cell_cdfs.png",
    "aggregate_cdfs.png": "aggregate_cdfs.png",
    "share_countries.png": "reporting_shares.png",
    "cell_counts.png": "composition_cells.png",
}


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def notebook_source_sha256(path):
    """Hash ordered notebook cells, allowing outputs/counts to change on autosave."""
    notebook = json.loads(Path(path).read_text())
    cells = [{"id": cell["id"], "cell_type": cell["cell_type"],
              "source": "".join(cell["source"])} for cell in notebook["cells"]]
    return hashlib.sha256(json.dumps(cells, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def source_sha256(path):
    return notebook_source_sha256(path) if Path(path).suffix == ".ipynb" else _hash(path)


def _compact(text):
    return re.sub(r"\s+", "", text).translate(str.maketrans("", "", "${}"))


def _active_source(text):
    """Remove TeX comments without dropping escaped percentage signs."""
    return "\n".join(re.split(r"(?<!\\)%", line, maxsplit=1)[0] for line in text.splitlines())


class _Checks:
    def __init__(self, source):
        self.source = _active_source(source)
        self.checks = []
        self.inputs = {}

    def read(self, path):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Required reporting input is missing: {path}")
        self.inputs[str(path.resolve())] = _hash(path)
        return json.loads(path.read_text()) if path.suffix == ".json" else pd.read_csv(path)

    def block(self, start, end):
        try:
            lo = self.source.index(start)
            hi = self.source.index(end, lo + len(start))
        except ValueError as exc:
            raise ValueError(f"Manuscript reporting anchor missing: {start!r} / {end!r}") from exc
        return self.source[lo:hi], [self.source[:lo].count("\n") + 1, self.source[:hi].count("\n") + 1]

    def text(self, key, block, expected, sources, derivation):
        text, lines = block
        expected = [expected] if isinstance(expected, str) else expected
        missing = [part for part in expected if _compact(part) not in _compact(text)]
        self.checks.append(dict(id=key, status="pass" if not missing else "mismatch", lines=lines,
                                expected=expected, missing=missing, sources=sources, derivation=derivation,
                                category="computed result; manually typeset and checked"))

    def condition(self, key, passed, details, sources, category="provenance"):
        self.checks.append(dict(id=key, status="pass" if passed else "mismatch", details=details,
                                sources=sources, category=category))


def _one(frame, **values):
    selected = frame
    for column, value in values.items():
        selected = selected.loc[selected[column].eq(value)]
    if len(selected) != 1:
        raise ValueError(f"Expected exactly one report row for {values}; found {len(selected)}")
    return selected.iloc[0]


def export_fixed_interval_audit(run_manifest, output_dir):
    """Regenerate Table 1 winning samples, without fitting, and expose every bound check.

    Called by the canonical simulation notebook. Seeds, distributions and fixed
    intervals come from the producing run, including the shared split-design DGP.
    """
    from .simulation.dgp import Heterogeneous_GPV_DGP
    from .simulation.helpers import bandwidth_rule_of_thumb, trim_bounds

    audit_source = _hash(__file__)
    manifest = json.loads(Path(run_manifest).read_text())
    config = manifest['configuration']
    rows = []
    names = ('hetero_winner', 'placebo_winner', 'placebo_f2_winner')
    for name in names:
        if [5000, 1.0] not in config['scenario_settings'].get(name, []):
            raise ValueError(f'Table 1 audit requires L=5000, c=1 for {name}.')
        spec = next(row for row in config['scenarios'] if row['scenario_id'] + '_winner' == name)
        a, b = spec['type1'], spec['type2']
        dgp = Heterogeneous_GPV_DGP(
            mu1=a['mu'], sigma1=a['sigma'], mu2=b['mu'], sigma2=b['sigma'],
            a=config['value_support'][0], b=config['value_support'][1],
            n1=spec['n1'], n2=spec['n2'], n_grid=config['grid_size'],
            dist_family1=a['family'], dist_family2=b['family'], symmetric_equilibrium=a == b)
        fixed_low, fixed_high = config['fixed_bid_intervals'][name]
        for seed in range(config['seed_start'], config['seed_start'] + config['n_sims']):
            bids = dgp.sample(5000, spec['n1'] + spec['n2'], seed, winner_only=True)['winning_bid'].to_numpy()
            bandwidth = bandwidth_rule_of_thumb(bids, robust=False)
            low, high = trim_bounds(float(bids.min()), float(bids.max()), bandwidth, rho=2)
            rows.append(dict(scenario_id=name, L=5000, bandwidth_scalar=1.0, seed=seed,
                             bid_min=float(bids.min()), bid_max=float(bids.max()), bandwidth=bandwidth,
                             fixed_low=fixed_low, fixed_high=fixed_high,
                             lower_slack=low-fixed_low, upper_slack=fixed_high-high))
        print(f'Audited fixed intervals: {name}, {config["n_sims"]} seeds', flush=True)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    path = output / 'fixed_interval_draws.csv'
    table.to_csv(path, index=False)
    summary = table.groupby('scenario_id', sort=True).agg(
        compared_replications=('seed', 'size'), seed_start=('seed', 'min'), seed_end=('seed', 'max'),
        lower_binding=('lower_slack', lambda x: int((x < 0).sum())),
        upper_binding=('upper_slack', lambda x: int((x < 0).sum())),
        minimum_lower_slack=('lower_slack', 'min'), minimum_upper_slack=('upper_slack', 'min'))
    summary.to_csv(output / 'fixed_interval_summary.csv')
    if _hash(__file__) != audit_source:
        raise ValueError('Reporting source changed during the interval audit; rerun it.')
    receipt = {'configuration': config, 'producing_provenance': manifest.get('producing_provenance'),
               'audit_source_sha256': audit_source,
               'method': 'Regenerate original seeded winning bids; compare fixed bounds to bandwidth-only trimming; no refitting.',
               'files': {name: _hash(output / name) for name in ('fixed_interval_draws.csv', 'fixed_interval_summary.csv')}}
    destination = output / 'fixed_interval_audit.json'
    destination.write_text(json.dumps(receipt, indent=2) + '\n')
    return destination


def _fixed_interval_checks(check, root):
    folder = root / 'paper'
    receipt_path = folder / 'fixed_interval_audit.json'
    if not receipt_path.is_file():
        check.condition('symmetry.fixed_intervals_nonbinding', False,
                        'Run the simulation notebook fixed-interval-audit cell.', [str(receipt_path)])
        return
    receipt = check.read(receipt_path)
    check.inputs[str(Path(__file__).resolve())] = _hash(__file__)
    raw = root.parents[2] / 'simulation_runtime/raw/runs' / root.parent.name / 'run_manifest.json'
    manifest = check.read(raw)
    same = (receipt.get('configuration') == manifest['configuration']
            and receipt.get('producing_provenance') == manifest.get('producing_provenance')
            and receipt.get('audit_source_sha256') == _hash(__file__))
    check.condition('symmetry.fixed_interval_provenance', same, receipt['method'], [str(receipt_path), str(raw)])
    draws = check.read(folder / 'fixed_interval_draws.csv')
    summary = check.read(folder / 'fixed_interval_summary.csv')
    for name in ('fixed_interval_draws.csv', 'fixed_interval_summary.csv'):
        check.condition('hash.' + name, receipt.get('files', {}).get(name) == _hash(folder / name),
                        'Diagnostic export agrees with its receipt.', [str(receipt_path), str(folder / name)])
    names = {'hetero_winner', 'placebo_winner', 'placebo_f2_winner'}
    valid = (set(draws.scenario_id) == set(summary.scenario_id) == names and len(summary) == 3
             and not draws.duplicated(['scenario_id', 'seed']).any())
    for name in names:
        part = draws.loc[draws.scenario_id.eq(name)]
        row = _one(summary, scenario_id=name)
        bounds = manifest['configuration']['fixed_bid_intervals'][name]
        valid = bool(valid and len(part) == 10000 and set(part.seed) == set(range(1, 10001))
                     and (part.L == 5000).all() and (part.bandwidth_scalar == 1).all()
                     and np.isfinite(part.select_dtypes('number')).all().all()
                     and (part.bandwidth > 0).all()
                     and np.allclose(part.fixed_low, bounds[0], rtol=0, atol=1e-14)
                     and np.allclose(part.fixed_high, bounds[1], rtol=0, atol=1e-14)
                     and np.allclose(part.lower_slack, part.bid_min + part.bandwidth - part.fixed_low, rtol=0, atol=1e-14)
                     and np.allclose(part.upper_slack, part.fixed_high - part.bid_max + part.bandwidth, rtol=0, atol=1e-14)
                     and row.compared_replications == 10000 and row.seed_start == 1 and row.seed_end == 10000
                     and row.lower_binding == (part.lower_slack < 0).sum() == 0
                     and row.upper_binding == (part.upper_slack < 0).sum() == 0
                     and np.isclose(row.minimum_lower_slack, part.lower_slack.min())
                     and np.isclose(row.minimum_upper_slack, part.upper_slack.min()))
    check.condition('symmetry.fixed_intervals_nonbinding', valid, summary.to_dict('records'),
                    [str(folder / 'fixed_interval_draws.csv'), str(folder / 'fixed_interval_summary.csv')],
                    'computed result; all 30,000 Table 1 two-type replications')


def export_density_moments(run_manifest, output_dir):
    """Export exact-support error moments from saved Table 1 curves, without fitting.

    Interpolate each seed before squaring at support endpoints. The small moment
    table permits an independent integration without distributing all curves.
    """
    from .simulation.dgp import GPV_DGP
    from .simulation.raw_batches import configuration_hash, read_raw_batch

    audit_source = _hash(__file__)
    run_manifest, output = Path(run_manifest), Path(output_dir)
    manifest = json.loads(run_manifest.read_text())
    cfg = manifest['configuration']
    definitions = {row['scenario_id']: row for row in cfg['scenarios']}
    expected_seeds = set(range(cfg['seed_start'], cfg['seed_start'] + cfg['n_sims']))
    moments, errors, inputs = [], [], {}
    for scenario, selections in (
            ('hetero_winner', [('f1', 'asymmetric', 0), ('f2', 'asymmetric', 1)]),
            ('placebo_winner', [('f1', 'split', 0), ('f1', 'pooled', 2)]),
            ('placebo_f2_winner', [('f2', 'split', 1), ('f2', 'pooled', 2)])):
        files = sorted((run_manifest.parent / f'scenario={scenario}/L=5000/bandwidth=1').glob('*.npz'))
        calculation_path = run_manifest.parent / f'scenario={scenario}/L=5000/bandwidth=1/calculation_manifest.json'
        calculation = json.loads(calculation_path.read_text())
        inputs[calculation_path.relative_to(run_manifest.parent).as_posix()] = _hash(calculation_path)
        expected_fingerprint = configuration_hash({'configuration': calculation['configuration'],
                                                  'implementation': calculation['producing_provenance']})
        if calculation.get('producing_fingerprint') != expected_fingerprint:
            raise ValueError('Saved density calculation fingerprint is inconsistent.')
        if calculation.get('producing_provenance', {}).get('source_sha256') != manifest.get('producing_provenance', {}).get('source_sha256'):
            raise ValueError('Saved density calculation sources disagree with the producing run.')
        seen, grid, totals = set(), None, {}
        for path in files:
            inputs[path.relative_to(run_manifest.parent).as_posix()] = _hash(path)
            batch = read_raw_batch(path, expected_configuration_hash=calculation['producing_fingerprint'])
            for record in batch:
                seed, x, curves = record['seed'], record['x'], record['y']
                if seed in seen or seed not in expected_seeds:
                    raise ValueError(f'Unexpected or duplicate Table 1 seed: {scenario}/{seed}')
                seen.add(seed)
                if grid is None:
                    grid = x.copy()
                    lo, hi = cfg['value_support']
                    exact = np.r_[lo, x[(x > lo) & (x < hi)], hi]
                    if x[0] > lo or x[-1] < hi or np.any(np.diff(x) <= 0):
                        raise ValueError('Saved density grid does not span the support.')
                    for target, estimator, _ in selections:
                        spec = definitions['hetero']['type1' if target == 'f1' else 'type2']
                        truth = GPV_DGP(a=lo, b=hi, mu=spec['mu'], sigma=spec['sigma'],
                                        distribution_family=spec['family']).pdf(exact)
                        totals[target, estimator] = [truth, np.zeros(len(exact)), np.zeros(len(exact))]
                if not np.array_equal(grid, x):
                    raise ValueError('Exact-support moment export requires the common recorded density grid.')
                for target, estimator, index in selections:
                    truth, sum_density, sum_error = totals[target, estimator]
                    estimate = np.interp(exact, x, curves[index])
                    if not np.isfinite(estimate).all():
                        raise ValueError(f'Nonfinite Table 1 curve: {scenario}/{seed}/{index}')
                    squared = (estimate - truth)**2
                    sum_density += estimate
                    sum_error += squared
                    wmse = trapezoid(squared * truth, exact) / trapezoid(truth, exact)
                    errors.append(dict(target=target, estimator=estimator, seed=seed, weighted_mse=float(wmse)))
        if seen != expected_seeds:
            raise ValueError(f'Incomplete saved Table 1 curves for {scenario}.')
        for (target, estimator), (truth, total, squared) in totals.items():
            moments.extend(dict(target=target, estimator=estimator, valuation=float(x),
                                true_density=float(f), density_mean=float(mean / len(seen)),
                                mean_squared_error=float(mse / len(seen)), n_sims=len(seen))
                           for x, f, mean, mse in zip(exact, truth, total, squared))
        print(f'Exported exact-support moments: {scenario}, {len(seen)} seeds', flush=True)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(moments).to_csv(output / 'density_exact_support_moments.csv', index=False)
    pd.DataFrame(errors).to_csv(output / 'density_weighted_errors_by_seed.csv', index=False)
    if _hash(__file__) != audit_source:
        raise ValueError('Reporting source changed during the moment audit; rerun it.')
    receipt = {'configuration': cfg, 'producing_provenance': manifest.get('producing_provenance'),
               'audit_source_sha256': audit_source, 'raw_batch_sha256': inputs,
               'method': 'Per-seed linear interpolation to exact support endpoints before squaring; trapezoidal integration weighted by true density and divided by its numerical mass.',
               'files': {name: _hash(output / name) for name in (
                   'density_exact_support_moments.csv', 'density_weighted_errors_by_seed.csv')}}
    destination = output / 'density_moment_audit.json'
    destination.write_text(json.dumps(receipt, indent=2) + '\n')
    return destination


def _density_moment_checks(check, root):
    folder = root / 'paper'
    receipt_path = folder / 'density_moment_audit.json'
    if not receipt_path.is_file():
        check.condition('symmetry.exact_support_moments', False, 'Run the simulation notebook reporting audit.', [str(receipt_path)])
        return
    receipt = check.read(receipt_path)
    check.inputs[str(Path(__file__).resolve())] = _hash(__file__)
    raw = root.parents[2] / 'simulation_runtime/raw/runs' / root.parent.name / 'run_manifest.json'
    manifest = check.read(raw)
    check.condition('symmetry.density_moment_provenance',
                    receipt.get('configuration') == manifest['configuration']
                    and receipt.get('producing_provenance') == manifest.get('producing_provenance')
                    and receipt.get('audit_source_sha256') == _hash(__file__),
                    receipt['method'], [str(receipt_path), str(raw)])
    for name in ('density_exact_support_moments.csv', 'density_weighted_errors_by_seed.csv'):
        check.condition('hash.' + name, receipt.get('files', {}).get(name) == _hash(folder / name),
                        'Exact-support diagnostic export agrees with its receipt.', [str(receipt_path), str(folder / name)])
    moments = check.read(folder / 'density_exact_support_moments.csv')
    draws = check.read(folder / 'density_weighted_errors_by_seed.csv')
    symmetry = check.read(folder / 'symmetry_statistics.csv')
    valid = (len(moments.groupby(['target', 'estimator'])) == len(draws.groupby(['target', 'estimator'])) == len(symmetry) == 6
             and not moments.duplicated(['target', 'estimator', 'valuation']).any()
             and not draws.duplicated(['target', 'estimator', 'seed']).any()
             and np.isfinite(moments.select_dtypes('number')).all().all()
             and np.isfinite(draws.select_dtypes('number')).all().all()
             and (moments.mean_squared_error >= 0).all() and (draws.weighted_mse >= 0).all())
    results = []
    for row in symmetry.itertuples():
        part = moments.loc[moments.target.eq(row.target) & moments.estimator.eq(row.estimator)].sort_values('valuation')
        seeds = draws.loc[draws.target.eq(row.target) & draws.estimator.eq(row.estimator)]
        x, truth = part.valuation.to_numpy(), part.true_density.to_numpy()
        value = float(trapezoid(part.mean_squared_error * truth, x) / trapezoid(truth, x))
        valid = bool(valid and len(seeds) == 10000 and set(seeds.seed) == set(range(1, 10001))
                     and (part.n_sims == 10000).all() and len(part) > 2
                     and np.allclose([x[0], x[-1]], manifest['configuration']['value_support'], rtol=0, atol=1e-14)
                     and np.isclose(value, row.weighted_mse, rtol=1e-11, atol=1e-14)
                     and np.isclose(value, seeds.weighted_mse.mean(), rtol=1e-11, atol=1e-14))
        results.append(dict(target=row.target, estimator=row.estimator, integrated_wmse=value,
                            mean_seed_wmse=float(seeds.weighted_mse.mean()), reported_wmse=row.weighted_mse))
    check.condition('symmetry.exact_support_moments', valid, results,
                    [str(folder / name) for name in ('density_exact_support_moments.csv',
                     'density_weighted_errors_by_seed.csv', 'symmetry_statistics.csv')], 'computed result; Table 1 independent integration inputs')


def _simulation_checks(check, root):
    folder = root / "paper"
    symmetry_path = folder / "symmetry_statistics.csv"
    symmetry = check.read(symmetry_path)
    prose_path = folder / "symmetry_prose_statistics.json"
    prose = check.read(prose_path)
    cdf_path = folder / "cdf_completion_statistics.csv"
    cdf = check.read(cdf_path)
    tail_path = folder / "cdf_tail_mass_statistics.csv"
    tails = check.read(tail_path)
    manifest_path = folder / "paper_output_manifest.json"
    manifest = check.read(manifest_path)
    check.condition("simulation.replications", bool((symmetry.n_sims == 10000).all()
                    and (symmetry.seed_start == 1).all() and (symmetry.seed_end == 10000).all()
                    and (cdf.attempted == 10000).all() and (cdf.matched_valid == 10000).all()
                    and (cdf.excluded == 0).all()),
                    "Manuscript uses 10,000 seeds 1–10,000 and all fifteen CDF estimates per draw.",
                    [str(symmetry_path), str(cdf_path)])
    simulation_intro = check.block(r"\section{Simulations}", r"\paragraph{Data-generating process.}")
    check.text("simulation.replication_count_text", simulation_intro,
               f"{int(cdf.attempted.iloc[0]):,} Monte Carlo replications are used throughout",
               [str(symmetry_path), str(cdf_path)], "Replication count; every setting is checked above.")
    block = check.block(r"\label{tab:asymmetry_mse}", r"\paragraph{Results.}")
    for estimator, label in (("pooled", "Homogeneous & Pooled"),
                             ("split", "Homogeneous (Placebo-split) & Two-type"),
                             ("asymmetric", "Asymmetric & Two-type")):
        a, b = [_one(symmetry, target=t, estimator=estimator) for t in ("f1", "f2")]
        check.text(f"wmse.{estimator}", block,
                   f"{label} & {a.weighted_mse:.4f} & {b.weighted_mse:.4f}", [str(symmetry_path)],
                   "Saved full-support density-weighted MSE, rounded to four decimals.")
    check.text("symmetry.pooling", block,
               f"by {prose['f1_pooling_reduction_percent']:.1f} percent for f_1 and "
               f"{prose['f2_pooling_reduction_percent']:.1f} percent for f_2", [str(prose_path)],
               "100*(1 - pooled WMSE/split WMSE).")
    check.text("symmetry.asymmetry", block,
               [f"f_1 by {prose['f1_asymmetry_change_percent']:.1f} percent",
                f"f_2 by {abs(prose['f2_asymmetry_change_percent']):.1f} percent"], [str(prose_path)],
               "100*(asymmetric WMSE/split WMSE - 1); reported reduction uses absolute value.")
    check.text("symmetry.win_shares", block,
               f"type-2 winning share rises from {100*prose['homogeneous_type2_win_share']:.1f}\\% to "
               f"{100*prose['asymmetric_type2_win_share']:.1f}\\%", [str(prose_path)],
               "Mean observed winning shares, multiplied by 100.")
    lower = symmetry.loc[(symmetry.target == "f1") & symmetry.estimator.isin(["pooled", "split"])]
    # 'About 90 percent' reports a rounded decade, rather than a precise integer percentage.
    check.condition("symmetry.lower_tail_approximately_90_percent",
                    bool((np.round(100 * lower.lower_tail_error_share / 10) * 10 == 90).all()),
                    {"shares_percent": (100 * lower.lower_tail_error_share).tolist(), "rounding": "nearest ten percent"},
                    [str(symmetry_path)], "computed result; approximate prose")
    check.condition("symmetry.lower_tail_common_threshold", lower.lower_cut.nunique() == 1,
                    {"thresholds": lower.lower_cut.tolist()}, [str(symmetry_path)], "reporting context")
    threshold = float(lower.lower_cut.iloc[0])
    check.text("symmetry.lower_tail_wording", block,
               f"about 90 percent of the weighted error in both cases comes from values below {threshold:g}",
               [str(symmetry_path)], "Approximate error share and the exact threshold used in its computation.")
    result = check.block(r"\paragraph{Results.}", r"\subsection{Data and estimation}")
    first, last = [_one(cdf, L=size, composition="baseline") for size in (500, 25000)]
    check.text("cdf.completion_means", result,
               [f"from {first.mean_pessimistic:.4f} and {first.mean_optimistic:.4f}",
                f"to {last.mean_pessimistic:.4f} and {last.mean_optimistic:.4f}", f"{last.truth:.4f}"],
               [str(cdf_path)], "Matched-sample Monte Carlo means and true SPA expectation.")
    check.text("cdf.completion_width", result,
               f"from {first.mean_completion_width:.4f} to {last.mean_completion_width:.4f}",
               [str(cdf_path)], "Mean of paired optimistic minus pessimistic revenues, rounded after subtraction.")
    for method, direction in (("support_endpoints", "rises"), ("recovered_endpoints", "falls")):
        check.text(f"cdf.{method}", result,
                   f"{direction} from {first['mean_'+method]:.4f} to {last['mean_'+method]:.4f}",
                   [str(cdf_path)], "Mean paired completed-CDF revenue.")
    check.text("cdf.sample_size_context", result,
               f"increasing L from {int(first.L):,} to {int(last.L):,}", [str(cdf_path)],
               "Sample sizes associated with the beginning/end means in the following sentences.")
    # Bracketing counts and the fifteen-estimate sentence were removed from the
    # author manuscript. Complete paired samples remain required above; the full
    # bracketing statistics remain exported, but are no longer displayed claims.
    check.text("cdf.normalization_baseline", result,
               f"from {first.mean_normalize:.4f} to {last.mean_normalize:.4f}", [str(cdf_path)],
               "Mean revenue after conditioning each primitive CDF on its finite part.")
    entry1, entry2 = [_one(cdf, L=25000, composition=c) for c in ("add_type1", "add_type2")]
    check.text("cdf.normalization_entry_context", result,
               f"At L={int(entry1.L):,}, mean normalized revenues under (4,2) and (3,3)",
               [str(cdf_path)], "Sample size and entry compositions associated with the reported means.")
    check.text("cdf.normalization_entry", result,
               [f"are {entry1.mean_normalize:.4f} and {entry2.mean_normalize:.4f}",
                f"{entry1.truth:.4f} and {entry2.truth:.4f}"], [str(cdf_path)],
               "L=25,000 normalized entry revenue means and population references.")
    t1, t2 = [_one(tails, L=25000, method="normalize", bidder_type=t) for t in ("type1", "type2")]
    check.text("cdf.tail_probabilities", result,
               [f"{100*t1.mean_lower_infinite_mass:.1f} percent for type 1 and "
                f"{100*t2.mean_lower_infinite_mass:.1f} percent for type 2",
                f"{100*t1.mean_upper_infinite_mass:.1f} and {100*t2.mean_upper_infinite_mass:.1f} percent"],
               [str(tail_path)], "Mean primitive tail probabilities on the same matched sample, times 100.")
    check.condition("simulation.sample_size_grid",
                    set(cdf.L) == {500, 1250, 2500, 5000, 12500, 25000},
                    {"sample_sizes": sorted(cdf.L.unique().tolist())}, [str(cdf_path)])
    return manifest


def _paired_draw_checks(check, root, manifest):
    """Confirm complete seed pairing and recompute all 90 reported SPA means."""
    path = root / "counterfactuals/cdf_study/counterfactual_estimates.csv"
    expected = [entry["sha256"] for entry in manifest["inputs"]
                if Path(entry["path"]).parts[-3:] == path.parts[-3:]]
    check.inputs[str(path.resolve())] = digest = _hash(path)
    check.condition("cdf.paired_input_hash", expected == [digest],
                    "The paired rows are the input to the simulation reports.", [str(path)])
    methods = ["normalize", "optimistic", "pessimistic", "support_endpoints", "recovered_endpoints"]
    compositions = ["baseline", "add_type1", "add_type2"]
    fields = [f"{c}__{m}" for c in compositions for m in methods]
    errors = ["fit_error", "density_error", *["error__" + m for m in methods]]
    # Skip the large nested diagnostics column. Preserve literal error messages.
    draws = pd.read_csv(path, usecols=["L", "seed", "fpa", *fields, *errors], keep_default_na=False)
    sizes = [500, 1250, 2500, 5000, 12500, 25000]
    pairs = pd.MultiIndex.from_product([sizes, range(1, 10001)], names=["L", "seed"])
    valid = (draws.set_index(["L", "seed"]).index.sort_values().equals(pairs)
             and draws[errors].eq("").all().all()
             and np.isfinite(draws[["fpa", *fields]].to_numpy(dtype=float)).all())
    check.condition("cdf.paired_rows", bool(valid),
                    {"rows": len(draws), "spa_estimates_per_row": len(fields)}, [str(path)])
    summary_path = root / "paper/cdf_completion_statistics.csv"
    summary = check.read(summary_path).set_index(["L", "composition"], verify_integrity=True)
    means = draws.groupby("L")[fields].mean()
    matches = len(summary) == len(sizes) * len(compositions) and all(
        np.isclose(means.at[size, f"{c}__{m}"], summary.at[(size, c), f"mean_{m}"], rtol=0, atol=1e-12)
        for size in sizes for c in compositions for m in methods
    )
    check.condition("cdf.paired_means", matches, "Each method and composition uses the same winning samples.",
                    [str(path), str(summary_path)])


def _empirical_fit_coverage(check, root, support, mass):
    """Account for eligible, failed, fitted and aggregated cells without refitting."""
    keys = ["cpv", "n1", "n2"]
    paths = {name: root / name for name in (
        "current_failed_cells.csv", "current_aggregation_weights.csv",
        "current_regression_summary.csv", "current_sample_counts.csv",
    )}
    failed, weights, regression, samples = [check.read(path) for path in paths.values()]

    def cell_keys(frame):
        return set(frame[keys].itertuples(index=False, name=None))

    eligible = support.loc[support.eligible.eq(True)]
    mixed = eligible.loc[eligible.n1.gt(0) & eligible.n2.gt(0)]
    eligible_keys, failed_keys, fitted_keys = map(cell_keys, (eligible, failed, mass))
    coverage = []
    for cpv in sorted(eligible.cpv.unique()):
        sector = eligible.loc[eligible.cpv.eq(cpv)]
        fitted_sector = sector.loc[[tuple(row) in fitted_keys for row in sector[keys].to_numpy()]]
        failed_sector = sector.loc[[tuple(row) in failed_keys for row in sector[keys].to_numpy()]]
        mixed_sector = mixed.loc[mixed.cpv.eq(cpv)]
        coverage.append(dict(cpv=int(cpv), eligible_cells=len(sector), eligible_awards=int(sector.lots.sum()),
                             fitted_cells=len(fitted_sector), fitted_awards=int(fitted_sector.lots.sum()),
                             failed_cells=len(failed_sector), failed_awards=int(failed_sector.lots.sum()),
                             mixed_cells=len(mixed_sector), mixed_awards=int(mixed_sector.lots.sum())))
    check.condition("empirical.fit_coverage",
                    not failed.duplicated(keys).any() and not (failed_keys & fitted_keys)
                    and eligible_keys == failed_keys | fitted_keys,
                    {"sector_coverage": coverage, "definition": "Successful fit keys come from exported primitive mass accounting."},
                    [str(root / "current_support.csv"), str(root / "current_mass_accounting.csv"),
                     str(paths["current_failed_cells.csv"])], "eligible versus successfully fitted observations")
    check.condition("empirical.disclosed_failure",
                    failed_keys == {(331, 2, 0)} and len(failed) == 1
                    and failed.reason.str.contains("common bid interior is empty", regex=False).all(),
                    {"failed_cells": failed.to_dict(orient="records")}, [str(paths["current_failed_cells.csv"])])
    failed_cell = _one(support, cpv=331, n1=2, n2=0)
    appendix = check.block(r"\section{Empirical data and figures}", r"\subsection*{Cost support}")
    check.text("empirical.failed_cell_disclosure", appendix,
               f"One eligible cell cannot be estimated: the equipment (2,0) cell with {int(failed_cell.lots):,} observations "
               "has an empty retained payment interval", [str(root / "current_support.csv"),
                                                          str(paths["current_failed_cells.csv"])],
               "Join the disclosed failed cell to its eligible sample count; eligibility is not successful estimation.")
    check.condition("empirical.all_mixed_cells_fitted", cell_keys(mixed).issubset(fitted_keys)
                    and not (cell_keys(mixed) & failed_keys),
                    {"mixed_cells": len(mixed), "mixed_awards": int(mixed.lots.sum())},
                    [str(root / "current_support.csv"), str(root / "current_mass_accounting.csv"),
                     str(paths["current_failed_cells.csv"])])
    check.text("empirical.mixed_coverage_wording", appendix, "All eligible mixed cells are successfully fitted",
               [str(paths["current_failed_cells.csv"]), str(root / "current_mass_accounting.csv")],
               "No eligible mixed cell may be omitted because of a fitting failure.")
    joined = weights.merge(mixed[keys + ["lots"]], on=keys, suffixes=("", "_eligible"), validate="one_to_one")
    expected_weights = joined.lots_eligible / joined.groupby("cpv").lots_eligible.transform("sum")
    check.condition("empirical.aggregation_coverage_and_weights",
                    cell_keys(weights) == cell_keys(mixed) and (joined.lots == joined.lots_eligible).all()
                    and bool(np.allclose(joined.weight, expected_weights, rtol=1e-12, atol=1e-14)),
                    {"rule": "All eligible mixed cells, with pre-trimming lots divided by their sector total."},
                    [str(paths["current_aggregation_weights.csv"]), str(root / "current_support.csv")])
    regression_counts = {int(row.cpv): int(row.L) for row in regression.itertuples()}
    sample_counts = {int(row.cpv3): int(row.lots) for row in samples.itertuples()}
    check.condition("empirical.homogenization_sample", regression_counts == sample_counts,
                    {"regression_counts": regression_counts, "all_screened_sector_counts": sample_counts},
                    [str(paths["current_regression_summary.csv"]), str(paths["current_sample_counts.csv"])])
    homog = check.block(r"\paragraph{Homogenization.}", r"\paragraph{Inversion and cost distributions.}")
    check.text("empirical.homogenization_scope", homog,
               "we use all screened awards to estimate",
               [str(paths["current_regression_summary.csv"]), str(paths["current_sample_counts.csv"])],
               "The regression sample is selected before the cell-size screen and before cost inversion.")
    check.text("empirical.homogenization_scope_appendix", appendix,
               "Homogenization uses all screened observations, including those in cells below this threshold",
               [str(paths["current_regression_summary.csv"]), str(paths["current_sample_counts.csv"])],
               "The appendix retains the explicit below-threshold sample clarification.")


def _empirical_checks(check, root):
    source_path = root / "manuscript_numbers.json"
    exploration = check.read(source_path)
    source = exploration["paper_reporting_counts"]
    country_path = root / "countries.csv"
    countries = check.read(country_path)
    poland = _one(countries, ISO_COUNTRY_CODE="PL")
    distribution_path = root / "polish_cpv_distribution.csv"
    distribution = check.read(distribution_path)
    support_path = root / "current_support.csv"
    support = check.read(support_path)
    amounts_path = root / "current_counterfactual_payments.csv"
    amounts = check.read(amounts_path)
    ranges_path = root / "current_attachment_ranges.csv"
    ranges = check.read(ranges_path)
    mass_path = root / "current_mass_accounting.csv"
    mass = check.read(mass_path)
    manifest_path = root / "analysis_manifest.json"
    manifest = check.read(manifest_path)
    params = manifest["parameters"]
    _empirical_fit_coverage(check, root, support, mass)
    check.condition("empirical.risk_set_restriction_removed", params.get("minimum_upper_risk_set") in (None, 0),
                    {"minimum_upper_risk_set": params.get("minimum_upper_risk_set", "absent")}, [str(manifest_path)])
    intro = check.block(r"\subsection{Data and estimation}", r"\paragraph{Homogenization.}")
    check.text("empirical.source_counts.main", intro,
               f"about {round(poland.complete / 1000)*1000:,.0f} records that consistently report",
               [str(source_path), str(country_path)], "Complete Polish records rounded to thousands; global totals are in the appendix.")
    check.condition("empirical.poland_largest_complete_sample", bool(poland.complete == countries.complete.max()),
                    "Poland's complete count must be maximal across countries.", [str(country_path)], "computed ranking")
    check.condition("empirical.poland_most_award_records", bool(poland.records == countries.records.max()),
                    "Poland's award-record count must be maximal across countries.", [str(country_path)], "computed ranking")
    check.condition("empirical.sectors_two_largest", set(distribution.loc[distribution['rank'].isin([1, 2]), 'code']) == {331, 336},
                    "CPV 331 and 336 must occupy the top two ranks among three-digit groups.",
                    [str(distribution_path)], "computed ranking")
    eligible = support.loc[support.eligible.eq(True)]
    pharma, equipment = [eligible.loc[eligible.cpv.eq(cpv)] for cpv in (336, 331)]
    check.text("empirical.eligible_cells", intro,
               f"The eligible sample contains {len(pharma)} pharmaceutical cells with {int(pharma.lots.sum()):,} awards and "
               f"{len(equipment)} equipment cells with {int(equipment.lots.sum()):,} awards",
               [str(support_path)],
               "Count and sum cells with at least 100 awards, including pure-type cells.")
    appendix = check.block(r"\section{Empirical data and figures}", r"\subsection*{Cost support}")
    check.text("empirical.source_counts.appendix", appendix,
               [f"approximately {source['CSV rows']/1e6:.0f} million rows and {source['Distinct award IDs']/1e6:.0f} million",
                f"{source['Country codes']} countries", f"{source['reported_awards_noncancelled']/1e6:.0f} million records",
                f"about {source['Polish award records']/1e6:.1f} million"], [str(source_path)],
               "Same source counts, plus reported awards and all Polish records at displayed precision.")
    shares = [_one(distribution, code=c).share_of_polish_records * 100 for c in (331, 336)]
    check.text("empirical.polish_sector_shares", appendix,
               f"{shares[0]:.1f}\\% and {shares[1]:.1f}\\%", [str(distribution_path)],
               "CPV records divided by all Polish award records, times 100.")
    pre = {str(r["cpv3"]): int(r["lots"]) for r in exploration["pre_cell_sample"]}
    check.text("empirical.pre_cell_counts", appendix,
               f"{pre['331']:,} equipment and {pre['336']:,} pharmaceutical observations", [str(source_path)],
               "Final selection before the 100-award cell screen.")
    selection_path = root / "selection_flow.csv"
    selection = check.read(selection_path)
    check.condition("empirical.selection_export",
                    selection.to_dict("records") == exploration["selection_flow"],
                    "Selection CSV matches the exploration reporting export.", [str(selection_path), str(source_path)])
    for cpv in ("331", "336"):
        losses = selection[cpv].shift().sub(selection[cpv]).fillna(0).astype(int)
        check.condition(f"empirical.selection_accounting.{cpv}",
                        bool(losses.ge(0).all() and losses.equals(selection[cpv + "_excluded"])
                             and selection[cpv].iloc[-2] == pre[cpv]
                             and selection[cpv].iloc[-1] == eligible.loc[eligible.cpv.eq(int(cpv)), "lots"].sum()),
                        "Cumulative award-ID losses; endpoints match screened and cell-eligible samples.",
                        [str(selection_path), str(source_path), str(support_path)])
    core = _one(selection, stage="Valid payment, winner type and 2–100 tenders")
    check.text("empirical.selection_core_checkpoint", appendix,
               f"After lot attribution, award-status and core outcome checks, {int(core['331']):,} equipment "
               f"and {int(core['336']):,} pharmaceutical award IDs remain", [str(selection_path)],
               "Cumulative distinct award IDs after attribution, award status and core outcome checks.")
    cf = check.block(r"\subsection{Counterfactual payments}", r"\section{Conclusion}")
    focal = mass.loc[mass.n1.eq(1) & mass.n2.eq(1)]
    p, e = [_one(focal, cpv=c, type=1) for c in (336, 331)]
    check.text("empirical.originating_counts", cf,
               f"contain {int(p.L):,} pharmaceutical and {int(e.L):,} equipment awards", [str(mass_path)],
               "All originating-cell awards, before finite inversion trimming.")
    missing = [int(focal.loc[focal.cpv.eq(c), "unresolved_winning_observations"].sum()) for c in (336, 331)]
    check.text("empirical.nonfinite_winning_counts", appendix,
               f"{missing[0]} of {int(p.L):,} pharmaceutical awards and {missing[1]} of {int(e.L):,} equipment awards",
               [str(mass_path)], "Sum of type-specific nonfinite winning observations, not probability masses.")
    shares = [100*n/l for n, l in zip(missing, [p.L, e.L])]
    rounded_shares = [round(value) for value in shares]
    check.condition("empirical.approximately_five_percent", all(value == 5 for value in rounded_shares),
                    {"percentages": shares}, [str(mass_path)], "computed result; approximate prose")
    check.text("empirical.nonfinite_share_wording", appendix,
               f"awards, about {rounded_shares[0]}\\% in either sector", [str(mass_path)],
               "The displayed approximate percentage, rounded to the nearest integer, for both sectors.")
    for cpv, name in ((336, "Pharmaceuticals"), (331, "Medical equipment")):
        sector = check.block(f"{name} (CPV {cpv})", r"\midrule" if cpv == 336 else r"\bottomrule")
        baseline = _one(amounts, cpv=cpv, scenario="FPA (observed)").baseline_fpa
        check.text(f"empirical.fpa.{cpv}", sector, f"mean FPA: EUR~{baseline:,.0f}", [str(amounts_path)],
                   "Mean homogenized payment, rounded to whole euros.")
        for scenario, label in (("FPA (observed)", "FPA (observed)"), ("SPA", "SPA"),
                                ("SPA + SME", "SPA + SME"), ("SPA + non-SME", "SPA + non-SME")):
            row = _one(amounts, cpv=cpv, scenario=scenario)
            changes = [100 * (row[m] / baseline - 1) for m in ("normalize", "recovered_endpoints", "optimistic", "pessimistic")]
            check.text(f"empirical.payments.{cpv}.{scenario}", sector,
                       " & ".join([label, row.composition, *[f"{x:.1f}" for x in changes]]), [str(amounts_path)],
                       "100*(expected counterfactual payment / originating observed FPA mean - 1), one decimal.")
        massblock = check.block(f"{name}; {int(_one(focal, cpv=cpv, type=1).L):,} awards", r"\midrule" if cpv == 336 else r"\bottomrule")
        for kind in (1, 2):
            row = _one(focal, cpv=cpv, type=kind)
            fields = ["SME" if kind == 1 else "Non-SME"]
            fields += [f"{int(row[k]):,}" for k in ("winning_observations", "finite_wins", "distinct_finite_pseudocosts")]
            fields += [f"{100*row[k]:.2f}" for k in ("unresolved_low_cost_probability", "finite_probability", "unresolved_high_cost_probability")]
            check.text(f"empirical.mass.{cpv}.{kind}", massblock, " & ".join(fields), [str(mass_path)],
                       "Observation counts and distinct finite atoms; primitive probabilities times 100, two decimals.")
    supportblock = check.block(r"\label{tab:ted-cost-support}", r"\end{table}")
    for key, label in (("finite_min", r"Smallest finite cost \underline c_{\mathrm{fin}}"),
                       ("finite_max", r"Largest finite cost \overline c_{\mathrm{fin}}"),
                       ("cost_iqr", "Finite-mixture IQR D"),
                       ("lower_cost", r"Assumed lower support \underline c=\underline c_{\mathrm{fin}}-D"),
                       ("upper_cost", r"Assumed upper support \bar c=\overline c_{\mathrm{fin}}+D")):
        values = [_one(ranges, cpv=c)[key] for c in (336, 331)]
        check.text(f"empirical.support.{key}", supportblock,
                   f"{label} & {values[0]:,.2f} & {values[1]:,.2f}", [str(ranges_path)],
                   "CDF-weighted support attachment report; round to cents after endpoint arithmetic.")
    return manifest


def _empirical_diagnostics(check, root):
    """Reconstruct the retained intervals and sector curves from the exported inputs."""
    keys = ["cpv", "n1", "n2"]
    support_path = root / "current_support.csv"
    support = check.read(support_path).set_index(keys, verify_integrity=True).sort_index()
    criterion_path = root / "current_criterion_counts.csv"
    criteria = check.read(criterion_path)
    check.condition("empirical.criterion_counts",
                    criteria.groupby(keys).lots.sum().equals(support.lots)
                    and not criteria.duplicated(keys + ["criterion_regime"]).any()
                    and criteria.criterion_regime.isin(["L", "M50", "M_missing", "missing"]).all()
                    and criteria.lots.gt(0).all(),
                    "Final criterion counts reconcile to every screened composition.",
                    [str(support_path), str(criterion_path)])
    intervals_path = root / "current_payment_intervals.csv"
    intervals = check.read(intervals_path).set_index(keys, verify_integrity=True).sort_index()
    h = 1.06 * intervals.sd * intervals.lots ** (-.2)
    low = np.maximum(intervals.q_low, intervals.minimum + h)
    high = np.minimum(intervals.q_high, intervals.maximum - h)
    empty = list(intervals.index[low >= high])
    check.condition("empirical.payment_intervals",
                    intervals.lots.equals(support.loc[support.eligible, "lots"])
                    and bool(np.isfinite(intervals.to_numpy()).all() and (h > 0).all())
                    and all(np.allclose(actual, expected, rtol=1e-12, atol=1e-10)
                            for actual, expected in [(intervals.bandwidth, h), (intervals.retained_low, low),
                                                     (intervals.retained_high, high)])
                    and empty == [(331, 2, 0)],
                    {"cells": len(intervals), "empty_intersections": [list(map(int, key)) for key in empty]},
                    [str(intervals_path), str(support_path)])
    weights_path = root / "current_aggregation_weights.csv"
    weights = check.read(weights_path).set_index(keys, verify_integrity=True)
    components_path = root / "current_mixed_cell_cdfs.csv"
    components = check.read(components_path)
    grid = np.linspace(-200_000, 20_000, 22_001)
    columns = ["SME", "non_SME"]
    mixtures = {cpv: np.zeros((len(grid), 2)) for cpv in weights.index.unique("cpv")}
    valid = set(components[keys].itertuples(index=False, name=None)) == set(weights.index)
    for key, group in components.groupby(keys):
        y = group[columns].to_numpy()
        if (key not in weights.index or not np.array_equal(group.cost, grid)
                or not group.lots.eq(weights.at[key, "lots"]).all()
                or not ((y >= -1e-12) & (y <= 1 + 1e-12)).all()
                or (np.diff(y, axis=0) < -1e-12).any()):
            valid = False
            continue
        mixtures[key[0]] += weights.at[key, "weight"] * y
    check.condition("empirical.mixed_cell_curves", valid,
                    {"cells": len(weights), "points_per_type": len(grid)},
                    [str(components_path), str(weights_path)])
    for cpv, mixture in mixtures.items():
        path = root / f"current_aggregate_cdf_{cpv}.csv"
        aggregate = check.read(path)
        check.condition(f"empirical.mixture.{cpv}",
                        valid and np.array_equal(aggregate.cost, grid)
                        and np.allclose(mixture, aggregate[columns], rtol=0, atol=1e-12),
                        "Both plotted sector CDFs agree with the lot-weighted sum at every grid point.",
                        [str(path), str(components_path), str(weights_path)])


def _payment_checks(check, root):
    """Check all four payment columns against their observed denominators and sensitivity rows."""
    paths = [root / name for name in ("current_focal_payment_totals.csv", "current_counterfactual_payments.csv",
                                      "current_counterfactual_changes.csv", "current_completion_iqr_sensitivity.csv")]
    totals, levels, changes, sensitivity = map(check.read, paths)
    keys = ["cpv", "scenario", "composition"]
    modes = ["normalize", "recovered_endpoints", "optimistic", "pessimistic"]
    baseline = totals.set_index("cpv", verify_integrity=True)
    means = baseline.homogenized_payment_sum / baseline.observation_count
    amounts = levels.set_index(keys, verify_integrity=True).sort_index()
    pct = changes.set_index(keys, verify_integrity=True).sort_index()
    expected = 100 * (amounts[modes].div(amounts.baseline_fpa, axis=0) - 1)
    check.condition("empirical.payment_denominators",
                    set(means.index) == {331, 336} and len(amounts) == 8
                    and np.allclose(means, baseline.homogenized_payment_mean, rtol=1e-12)
                    and np.allclose(means.loc[amounts.index.get_level_values("cpv")], amounts.baseline_fpa, rtol=1e-12)
                    and expected.index.equals(pct.index)
                    and np.allclose(expected, pct[modes], rtol=0, atol=1e-10),
                    "All changes use the unrounded originating FPA sum divided by its count.", list(map(str, paths[:3])))
    comparisons = ["normalize", "optimistic", "pessimistic"]
    at_one = sensitivity.loc[sensitivity.k.eq(1)].set_index(keys[:2], verify_integrity=True).sort_index()
    reported = pct.drop("FPA (observed)", level="scenario").droplevel("composition")
    check.condition("empirical.payment_sensitivity",
                    at_one.index.equals(reported.index)
                    and np.allclose(at_one[[m + "_pct" for m in comparisons]], reported[comparisons],
                                    rtol=0, atol=1e-10),
                    "The one-IQR sensitivity reproduces the displayed specification.", list(map(str, paths[2:])))


def _design_checks(check, root, strict):
    from .simulation.dgp import Heterogeneous_GPV_DGP

    # The canonical workflow fixes this portable raw-output location. Do not
    # search historical runs for a convenient matching configuration.
    raw_manifest = root.parents[2] / "simulation_runtime" / "raw" / "runs" / root.parent.name / "run_manifest.json"
    if not raw_manifest.is_file():
        check.condition("simulation.design_manifest", not strict,
                        "No producing run configuration at the canonical location.", [str(raw_manifest)])
        return
    manifest = check.read(raw_manifest)
    config = manifest["configuration"]
    pairs = {"homo_winner": "placebo_winner", "homo_f2_winner": "placebo_f2_winner"}
    settings = config.get("scenario_settings", {})
    check.condition("simulation.matched_winner_samples",
                    config.get("matched_winner_samples") == pairs
                    and config.get("winner_cdf") == "exact_right_rank"
                    and all(settings.get(name) == [[5000, 1.0]] for name in (*pairs, *pairs.values())),
                    {key: config.get(key) for key in ("matched_winner_samples", "winner_cdf")},
                    [str(raw_manifest)], "Table 1 shared samples and empirical ranks")
    intervals = config.get("fixed_bid_intervals", {})
    density = check.block(r"\subsection{Density estimation.}", r"\paragraph{Winner-only sampling")
    # The author now states the interval symbolically. Check that definition
    # and its anchors, and reject saved fits produced by older scientific code
    # (notably the former envelope instead of intersection implementation).
    anchors = config.get("density_design_value_bounds", [])
    bounds = intervals.get("hetero_winner")
    # Evaluate each image independently of the stored interval. An envelope
    # and an intersection both pass a mere check that the endpoints increase.
    dgp = Heterogeneous_GPV_DGP(n_grid=config["grid_size"])
    images = np.array([dgp.bidOne(anchors), dgp.bidTwo(anchors)])
    intersection = [images[:, 0].max(), images[:, 1].min()]
    check.condition("simulation.fixed_bid_interval.hetero_winner",
                    isinstance(bounds, list) and len(bounds) == 2
                    and bounds[0] < bounds[1] and np.allclose(bounds, intersection, rtol=0, atol=1e-10),
                    {"producing_bid_interval": bounds, "baseline_bid_images": images.tolist()},
                    [str(raw_manifest)], "declared design and numerical settings")
    check.text("simulation.fixed_bid_interval_definition", density,
               r"\mathcal B_1^{\mathrm{dens}}=\bigcap_{\tau\in\mathcal T}\beta_\tau(["
               + ",".join(f"{x:g}" for x in anchors) + "])", [str(raw_manifest)],
               "Intersection of the two equilibrium bid images of the producing run's declared value anchors.")
    package_root = Path(__file__).parent
    current = {}
    for path in sorted(package_root.rglob("*.py")):
        relative = path.relative_to(package_root)
        if (path.name != "replication_reporting.py" and path.stem.isidentifier()
                and all(part.isidentifier() and part != "__pycache__" for part in relative.parts[:-1])):
            current[relative.as_posix()] = _hash(path)
            check.inputs[str(path.resolve())] = current[relative.as_posix()]
    recorded = {name: digest for name, digest in manifest.get("producing_provenance", {}).get("source_sha256", {}).items()
                if name != "replication_reporting.py"}
    check.condition("simulation.producing_sources", recorded == current,
                    {"changed_or_missing": sorted(name for name, digest in current.items() if recorded.get(name) != digest),
                     "obsolete": sorted(set(recorded) - set(current)),
                     "scope": "All importable package Python sources except the manuscript-only reporter."},
                    [str(raw_manifest)], "scientific source provenance")
    check.condition("simulation.declared_design", config.get("value_support") == [0.05, 2.5]
                    and config.get("density_design_value_bounds") == [0.056, 2.49]
                    and config.get("kernel") == "triweight",
                    {key: config.get(key) for key in ("value_support", "density_design_value_bounds", "kernel", "scenarios",
                                                       "scenario_settings", "grid_size")},
                    [str(raw_manifest)], "declared design and numerical settings")


def _design_text_checks(check, empirical_manifest):
    dgp = check.block(r"\paragraph{Data-generating process.}", r"\paragraph{Kernel choice}")
    check.text("simulation.baseline_parameters", dgp,
               [r"(n_1,n_2)=(3,2)", r"(\mu_1,\sigma_1)=(0,1)", r"(\mu_2,\sigma_2)=(1,1)", "[0.05,2.5]"],
               ["simulation/dgp.py"], "Asymmetric baseline used for the bid image check.")
    for key, label, expected in (
        ("density_envelope", "fig:mc_density_2x2", "5th and 95th percentiles"),
        ("bandwidths", "fig:mse_bw_tradeoff_type1_L2500", r"c\in\{0.5,1,2,3,5\}"),
        ("placebo", "fig:placebo_asymmetry_type1", ["5th--95th percentiles", "(n_1,n_2)=(3,2)"]),
    ):
        caption = check.block(r"\label{" + label + "}", r"\end{figure}")
        check.text("simulation.caption." + key, caption, expected, ["simulation/simulation.ipynb"],
                   "Density figure settings and plotted quantiles.")
    params = empirical_manifest["parameters"]
    check.condition("empirical.estimation_parameters",
                    params["bid_quantiles"] == [.025, .975] and params["minimum_cell_size"] == 100
                    and params["exact_smoothing"] is True and params["support_iqr_multiplier"] == 1,
                    "Payment quantiles, minimum cell size, smoothing and outer support.", ["analysis_manifest.json"])
    check.text("empirical.trim_definition",
               check.block(r"\paragraph{Inversion and cost distributions.}", r"\includegraphics"),
               [r"outer 2.5\% of payments at each end", "Q_{.025,s}", "Q_{.975,s}"],
               ["analysis_manifest.json"], "Both cutoffs and the prose must agree.")
    check.text("empirical.mixture_definition",
               check.block(r"\section{Empirical data and figures}", r"\end{document}"),
               ["weights proportional to the number of lot observations in each cell before trimming",
                "The same weights are used for both bidder types."],
               ["current_aggregation_weights.csv"], "Figure 9 uses common pre-trimming lot shares.")


def _analytic_checks(check):
    section = check.block(r"\paragraph{Kernel choice}", r"\subsection{Density estimation.}")
    def kernel(x):
        return 35 / 32 * (1 - x*x)**3
    square = quad(lambda x: kernel(x)**2, -1, 1)[0]
    moment = quad(lambda x: x*x*kernel(x), -1, 1)[0]
    gaussian = (4/3)**0.2
    triweight = (8*np.sqrt(np.pi)/3*square/moment**2)**0.2
    check.condition("analytic.triweight_integrals", bool(np.isclose(square, 350/429) and np.isclose(moment, 1/9)),
                    {"integral_squared_kernel": square, "second_moment": moment}, ["scipy.integrate.quad"], "analytic calculation")
    check.text("analytic.bandwidth_constants", section,
               [f"\\approx {gaussian:.2f}", f"\\approx {triweight:.2f}", "350/429", "1/9"],
               ["scipy.integrate.quad", "Gaussian working-model formula in manuscript"],
               "Numerical integration of the declared triweight kernel and stated AMISE formula.")


def _figure_mapping(check, root, empirical, manifest, manuscript, output):
    source = check.source
    requested = re.findall(r"\\includegraphics(?:\[[^]]*\])?\s*\{([^}]+)\}", source)
    artifacts = {}
    for row in manifest.get("artifacts", []):
        destination = row.get("paper_destination")
        if destination:
            # Pilot uses the same canonical source figure, but a validation name in its manifest.
            if "counterfactual_five_methods_validation" in destination:
                destination = destination.replace("counterfactual_five_methods_validation", "counterfactual_five_methods_10000_20261121")
            artifacts[destination] = row
    empirical_manifests = {}
    for stage in ("analysis", "exploration"):
        path = empirical / f"{stage}_manifest.json"
        empirical_manifests[stage] = check.read(path) if path.is_file() else {}
    mappings = []
    for destination in requested:
        if destination.startswith("figures/empirical_illustration/"):
            name = Path(destination).name
            source_path = empirical / EMPIRICAL_FIGURES[name]
            stage = "analysis" if name in {"cell_cdfs.png", "aggregate_cdfs.png"} else "exploration"
            expected_hash = empirical_manifests[stage].get("figures", {}).get(source_path.name, {}).get("sha256")
        else:
            row = artifacts.get(destination)
            source_path = root / row["path"] if row else None
            expected_hash = row.get("sha256") if row else None
        exists = source_path is not None and source_path.is_file()
        digest = _hash(source_path) if exists else None
        passed = exists and expected_hash is not None and digest == expected_hash
        check.condition(f"figure.{destination}", passed,
                        "Generated source exists and matches its report-manifest hash where available.",
                        [str(source_path)] if source_path else [])
        entry = dict(manuscript_path=destination, source=str(source_path) if source_path else None,
                     sha256=digest, status="pass" if passed else "missing_or_hash_mismatch")
        if passed:
            check.inputs[str(source_path.resolve())] = digest
            target = output / destination
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_path, target)
            reference = manuscript / destination
            entry["reference_sha256"] = _hash(reference) if reference.is_file() else None
            entry["matches_reference_bytes"] = entry["reference_sha256"] == digest if reference.is_file() else None
        else:
            # A reused assembly directory must not retain an older successful
            # export when the newly requested source fails verification.
            (output / destination).unlink(missing_ok=True)
        mappings.append(entry)
    return mappings


def _inventory(check):
    """Keep every numeral-bearing source line visible; do not infer missing checks."""
    inventory = []
    sim = check.source.index(r"\section{Simulations}")
    appendix = check.source.index(r"\subsection{Additional simulation results}")
    empirical = check.source.index(r"\subsection{Data and estimation}")
    proof = check.source.index(r"\section{Conclusion}")
    for line_no, line in enumerate(check.source.splitlines(), 1):
        # Labels, citations and asset filenames are identifiers, not reported numerical results.
        visible = re.sub(r"\\(?:label|ref|eqref|cite\w*|includegraphics)(?:\[[^]]*\])?\s*\{[^}]*\}", "", line)
        if not re.search(r"\d", visible):
            continue
        links = [row["id"] for row in check.checks if "lines" in row and row["lines"][0] <= line_no <= row["lines"][1]]
        pos = sum(len(x) + 1 for x in check.source.splitlines()[:line_no-1])
        category = "mathematical formula, index, citation year, or theory assumption; not a computed estimate"
        if sim <= pos < proof or pos >= appendix:
            category = "design/method/plotting choice or mathematical notation; inspect source and declared configuration"
        if links:
            category = "within checked result block; see individual exact checks (not every symbol is a result)"
        if "2.6 trillion" in line:
            category = "externally cited fact: EC2025SWD332; not reproduced from auction code"
        inventory.append(dict(line=line_no, text=line.strip(), category=category, checks=links))
    return inventory


def _coverage_review(check, manuscript):
    """Require renewed claim review after an edit, including untested new prose.

    The receipt freezes the reviewed text, not its numerical correctness. The
    scoped calculations still have to pass independently on every execution.
    """
    path = manuscript / "numerical-claims.json"
    receipt = check.read(path) if path.is_file() else {}
    digest = hashlib.sha256(check.source.encode()).hexdigest()
    check.condition("manuscript.claim_review_current",
                    receipt.get("active_source_sha256") == digest,
                    {"actual_active_source_sha256": digest,
                     "instruction": "Review changed claims and their producers/checks before updating numerical-claims.json. "
                                    "A matching receipt alone does not verify results."},
                    [str(path)], "claim coverage review")


def _density_export_checks(check, root):
    """Reconstruct Table 1 reporting arithmetic and every plotted setting's coverage."""
    from .simulation.paper_reporting import density_paper_statistics

    summary = check.read(root / 'simulation_csvs/summary_metrics.csv')
    pointwise = check.read(root / 'simulation_csvs/pointwise_metrics.csv')
    density = check.read(root / 'simulation_csvs/density_metrics.csv')
    expected, metrics = density_paper_statistics(summary, pointwise)
    supplied = check.read(root / 'paper/symmetry_statistics.csv')
    prose = check.read(root / 'paper/symmetry_prose_statistics.json')
    keys = ['target', 'estimator', 'scenario_id', 'type_label']
    a, b = [frame.set_index(keys, verify_integrity=True).sort_index() for frame in (expected, supplied)]
    matches = (a.index.equals(b.index) and a.columns.equals(b.columns)
               and np.allclose(a, b, rtol=1e-12, atol=1e-14, equal_nan=True)
               and metrics.keys() == prose.keys()
               and all(np.isclose(value, prose[key], rtol=1e-12, atol=1e-14) for key, value in metrics.items()))
    check.condition('symmetry.reporting_arithmetic', bool(matches),
                    'Recomputed six WMSE reporting rows, tail integrals, ratios and winning shares from canonical numerical exports.',
                    [str(root / name) for name in ('simulation_csvs/summary_metrics.csv',
                     'simulation_csvs/pointwise_metrics.csv', 'paper/symmetry_statistics.csv',
                     'paper/symmetry_prose_statistics.json')])
    raw = root.parents[2] / 'simulation_runtime/raw/runs' / root.parent.name / 'run_manifest.json'
    config = check.read(raw)['configuration']
    settings = {(name, int(size), float(bw)) for name, pairs in config['scenario_settings'].items() for size, bw in pairs}
    declared = {('hetero_winner', size, 1.) for size in (500, 1250, 2500, 5000, 12500, 25000)}
    declared |= {('hetero_winner', 2500, bw) for bw in (.5, 2., 3., 5.)}
    declared |= {('homo_all', size, 1.) for size in (100, 1000)}
    declared |= {(name, 5000, 1.) for name in ('homo_winner', 'placebo_winner', 'homo_f2_winner', 'placebo_f2_winner')}
    group = ['scenario_id', 'L', 'bandwidth_scalar', 'type_label']
    identities = [set(map(tuple, frame[group].drop_duplicates().to_numpy())) for frame in (summary, pointwise, density)]
    actual = {(str(row.scenario_id), int(row.L), float(row.bandwidth_scalar)) for row in summary.itertuples()}
    valid = (actual == settings == declared and identities[0] == identities[1] == identities[2]
             and not summary.duplicated(group).any()
             and (summary.n_sims == 10000).all() and (summary.seed_start == 1).all()
             and (summary.seed_end == 10000).all())
    for frame in (pointwise, density):
        valid = valid and not frame.duplicated(group + ['pseudo_value']).any()
        valid = valid and bool((frame.groupby(group).size() == config['grid_size']).all())
    check.condition('simulation.all_density_settings', bool(valid),
                    {'settings': len(settings), 'missing_settings': sorted(declared - actual),
                     'unexpected_settings': sorted(actual - declared),
                     'summary_rows': len(summary), 'grid_nodes': config['grid_size'],
                     'replications_per_setting': 10000},
                    [str(raw), str(root / 'simulation_csvs/summary_metrics.csv'),
                     str(root / 'simulation_csvs/pointwise_metrics.csv'), str(root / 'simulation_csvs/density_metrics.csv')])


def _simulation_notebook_check(check, root, *, project_root=None):
    """Bind execution to notebook cells; label the reviewed historical conversion separately."""
    project = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[2]
    notebook = project / "simulation/simulation.ipynb"
    raw = root.parents[2] / "simulation_runtime/raw/runs" / root.parent.name / "run_manifest.json"
    manifest = check.read(raw)
    digest = notebook_source_sha256(notebook) if notebook.is_file() else None
    if digest:
        check.inputs[str(notebook.resolve())] = _hash(notebook)
    expected = {"path": "simulation/simulation.ipynb", "sha256": digest, "hash_kind": "cells-v1"}
    sources = [str(notebook), str(raw)]
    if "notebook_source" in manifest.get("configuration", {}):
        kind = "recorded by the producing notebook execution"
        valid = digest is not None and manifest["configuration"]["notebook_source"] == expected
    else:
        # Do not rewrite an old producing manifest to pretend it recorded a hash.
        path = project / "simulation/reference-source-review.json"
        receipt = check.read(path) if path.is_file() else {}
        sources.append(str(path))
        kind = "reviewed source-preserving conversion of the historical reference run; not a new execution"
        valid = (digest is not None and receipt.get("kind") == "reviewed_reference_conversion"
                 and receipt.get("run_id") == manifest.get("run_id")
                 and receipt.get("run_manifest_sha256") == _hash(raw)
                 and receipt.get("notebook_source") == expected)
    check.condition("simulation.notebook_source", bool(valid),
                    {"basis": kind, "current_notebook_sha256": digest,
                     "instruction": "Rerun changed simulation sources under a new run ID. "
                                    "The historical conversion receipt requires an explicit source review."},
                    sources, "notebook source provenance")


def _producer_checks(check, root, empirical, simulation_manifest, empirical_manifest, *, project_root=None):
    """Bind supplied exports to every recorded producer, even on a relocated copy."""
    project = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[2]
    package = project / "src/heterogeneous_auctions"
    names = ["empirical/empirical.ipynb"]
    names += [p.relative_to(project).as_posix() for p in sorted(package.rglob("*.py"))
              if p.stem.isidentifier()
              and all(part.isidentifier() and part != "__pycache__" for part in p.relative_to(package).parts[:-1])]
    current = {name: source_sha256(project / name) if (project / name).is_file() else None for name in names}
    recorded = empirical_manifest.get("source_sha256", {})
    for name, digest in current.items():
        if digest:
            check.inputs[str((project / name).resolve())] = _hash(project / name)
    check.condition("empirical.producing_sources", bool(current) and recorded == current and None not in current.values()
                    and empirical_manifest.get("notebook_hash_kind") == "cells-v1",
                    {"changed_or_missing": sorted(name for name, value in current.items() if recorded.get(name) != value),
                     "obsolete": sorted(set(recorded) - set(current)),
                     "scope": "Combined empirical notebook cells and all importable package sources."},
                    [str(empirical / "analysis_manifest.json")], "scientific source provenance")
    path = empirical / "exploration_manifest.json"
    exploration = check.read(path) if path.is_file() else {}
    notebook = project / "empirical/empirical.ipynb"
    digest = notebook_source_sha256(notebook) if notebook.is_file() else None
    if digest:
        check.inputs[str(notebook.resolve())] = _hash(notebook)
    check.condition("empirical.exploration_source", digest is not None
                    and exploration.get("notebook", {}).get("sha256") == digest
                    and exploration.get("notebook", {}).get("hash_kind") == "cells-v1",
                    "Exploration notebook agrees with the producer of the supplied preparation outputs.",
                    [str(notebook), str(path)], "scientific source provenance")
    prepared = exploration.get("sample", {})
    sample = empirical_manifest.get("sample", {})
    check.condition("empirical.preparation_chain", bool(exploration)
                    and empirical_manifest.get("preparation") == exploration
                    and sample.get("sha256") == prepared.get("sha256")
                    and sample.get("rows") == prepared.get("rows"),
                    "Analysis records the same preparation manifest and sample as exploration; raw rows need not be bundled.",
                    [str(path), str(empirical / "analysis_manifest.json")], "scientific input provenance")
    exploration_tables = exploration.get('tables', {})
    required_exploration = {'country_year.csv', 'countries.csv', 'country_cpv.csv',
                            'paper_reporting_counts.json', 'manuscript_numbers.json',
                            'pre_cell_sample_counts.csv', 'selection_flow.csv'}
    check.condition('empirical.exploration_table_manifest', required_exploration <= exploration_tables.keys(),
                    {'missing': sorted(required_exploration - exploration_tables.keys())}, [str(path)])
    for name, metadata in exploration_tables.items():
        if Path(name).name != name or Path(name).suffix not in {'.csv', '.json'}:
            raise ValueError(f'Unexpected exploration output: {name}')
        table = empirical / name
        digest = _hash(table) if table.is_file() else None
        if digest:
            check.inputs[str(table.resolve())] = digest
        check.condition('hash.exploration.' + name, digest is not None and digest == metadata.get('sha256'),
                        'Numerical exploration output agrees with its producing notebook manifest.', [str(path), str(table)])
    required = ["simulation_csvs/summary_metrics.csv", "simulation_csvs/pointwise_metrics.csv",
                "simulation_csvs/density_metrics.csv", "counterfactuals/cdf_study/study_manifest.json",
                "counterfactuals/cdf_study/counterfactual_estimates.csv"]
    for name in required:
        suffix = Path(name).parts
        records = [row for row in simulation_manifest.get("inputs", [])
                   if Path(row.get("path", "")).parts[-len(suffix):] == suffix]
        path = root / name
        digest = _hash(path) if path.is_file() else None
        if digest:
            check.inputs[str(path.resolve())] = digest
        check.condition("hash.simulation_input." + path.name,
                        digest is not None and len(records) == 1 and records[0].get("sha256") == digest,
                        "Canonical plotting/reporting input agrees with its producing manifest.",
                        [str(path), str(root / "paper/paper_output_manifest.json")])


def _write_readable_ledger(report, output):
    """Display every computed reporting fragment and its derivation and source."""
    project = Path(__file__).resolve().parents[2]

    def portable(value):
        path = Path(value)
        return path.relative_to(project).as_posix() if path.is_absolute() and path.is_relative_to(project) else value

    fields = ["check_id", "status", "category", "manuscript_lines", "displayed_result_or_diagnostic",
              "derivation", "sources"]
    rows = []
    for check in report["checks"]:
        values = check.get("expected", [json.dumps(check.get("details", ""), ensure_ascii=False)])
        for value in values:
            rows.append(dict(zip(fields, [check["id"], check["status"], check.get("category", ""),
                "-".join(map(str, check.get("lines", []))), value, check.get("derivation", ""),
                " ; ".join(portable(value) for value in check.get("sources", []))])))
    with (output / "result_ledger.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with (output / "numeral_inventory.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["line", "text", "category", "checks"])
        writer.writeheader()
        writer.writerows({**row, "checks": "; ".join(row["checks"])} for row in report["numeral_inventory"])
    def escape(value):
        return html.escape(str(value))
    body = "\n".join("<tr>" + "".join(f"<td>{escape(row[field])}</td>" for field in fields) + "</tr>"
                     for row in rows)
    figures = "\n".join(f"<li>{escape(row['manuscript_path'])}: {escape(row['status'])}; "
                         f"source: {escape(portable(row['source']) if row['source'] else 'missing')}</li>"
                         for row in report["figures"])
    limitations = "".join(f"<li>{escape(item)}</li>" for item in report["limitations"])
    (output / "results.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Paper result ledger</title>'
        '<style>body{font:16px system-ui;margin:2rem;color:#17212b}table{border-collapse:collapse;width:100%}'
        'th,td{border:1px solid #ccd2d8;padding:.5rem;text-align:left;vertical-align:top;overflow-wrap:anywhere}'
        'th{background:#edf1f4}td:nth-child(5){min-width:18rem}li{margin:.5rem 0}</style>'
        f'<h1>Paper result ledger</h1><p>Status: <strong>{escape(report["verification_status"])}</strong>.</p>'
        '<p>The displayed fragments below are calculated from the named exports and checked against the paper. '
        'Diagnostic rows also expose unrounded quantities. Line ranges locate the checked blocks; they do not '
        'certify every symbol within those blocks. Use browser Find to locate a number or check ID.</p>'
        '<p><a href="result_ledger.csv">Download ledger CSV</a> · '
        '<a href="numeral_inventory.csv">All numeral-bearing lines</a> · '
        '<a href="result_verification.json">Full verification record</a></p>'
        f'<h2>Scope and exceptions</h2><ul>{limitations}</ul><h2>Figures</h2><ul>{figures}</ul>'
        '<h2>Computed claims and checks</h2><table><thead><tr>'
        + "".join(f"<th>{escape(field.replace('_', ' '))}</th>" for field in fields)
        + f'</tr></thead><tbody>{body}</tbody></table></html>\n')


def build_report(analysis_root, empirical_output, manuscript_dir, output_dir, *, strict=True):
    """Assemble generated assets and verify manually typeset values at shown precision.

    ``strict=False`` is a pilot/reporting diagnostic, never a production-replication
    claim. Failures are retained in the JSON report in both modes. Missing scientific
    inputs fail immediately; missing figures are recorded before strict failure.
    """
    root, empirical, manuscript, output = map(Path, (analysis_root, empirical_output, manuscript_dir, output_dir))
    if output.resolve() == manuscript.resolve():
        raise ValueError("Assembly output must differ from the preserved manuscript source directory.")
    output.mkdir(parents=True, exist_ok=True)
    source_path = manuscript / "main.tex"
    source = source_path.read_text()
    check = _Checks(source)
    _coverage_review(check, manuscript)
    for name in ("main.tex", "Preamble.tex", "references.bib"):
        path = manuscript / name
        check.inputs[str(path.resolve())] = _hash(path)
        shutil.copyfile(path, output / name)
    sim_manifest = _simulation_checks(check, root)
    _simulation_notebook_check(check, root)
    _paired_draw_checks(check, root, sim_manifest)
    empirical_manifest = _empirical_checks(check, empirical)
    _producer_checks(check, root, empirical, sim_manifest, empirical_manifest)
    _density_export_checks(check, root)
    _fixed_interval_checks(check, root)
    _density_moment_checks(check, root)
    _empirical_diagnostics(check, empirical)
    _payment_checks(check, empirical)
    _design_text_checks(check, empirical_manifest)
    # Validate report exports against the existing canonical manifest, rather than
    # accepting an altered statistics CSV solely because the prose also changed.
    for artifact in sim_manifest.get("artifacts", []):
        path = root / artifact["path"]
        if str(path.resolve()) in check.inputs:
            check.condition("hash.simulation." + path.name,
                            _hash(path) == artifact["sha256"],
                            "Loaded report export agrees with its canonical manifest hash.", [str(path)])
    tables = empirical_manifest.get("tables", {})
    expected_tables = {Path(p).name for p in check.inputs
                       if Path(p).parent == empirical.resolve() and Path(p).name.startswith("current_")}
    check.condition("empirical.table_manifest", expected_tables <= tables.keys(),
                    {"missing": sorted(expected_tables - tables.keys())}, [str(empirical / "analysis_manifest.json")])
    for name, metadata in tables.items():
        if Path(name).name != name or not name.startswith("current_") or not name.endswith(".csv"):
            raise ValueError(f"Unexpected empirical analysis table name: {name}")
        path = empirical / name
        digest = _hash(path) if path.is_file() else None
        if digest:
            check.inputs[str(path.resolve())] = digest
        check.condition("hash.empirical." + name, digest is not None and digest == metadata["sha256"],
                        "Empirical table agrees with its canonical manifest hash.", [str(path)])
    _analytic_checks(check)
    _design_checks(check, root, strict)
    figures = _figure_mapping(check, root, empirical, sim_manifest, manuscript, output)
    check.condition("figures.complete", len(figures) == len({row["manuscript_path"] for row in figures}) == 12,
                    "All twelve distinct graphics for the nine manuscript figures are required.", [str(source_path)])
    audit_path = root / "numerical_audit" / "grid_audit.json"
    audit = {"status": "not_run", "explanation": "Grid accuracy claims in the current manuscript are commented out."}
    if audit_path.is_file():
        audit = check.read(audit_path)
        comparisons = audit_path.with_name("grid_comparisons.csv")
        summary = root / "counterfactuals" / "cdf_study" / "counterfactual_summary.csv"
        valid = bool(audit.get("complete") and comparisons.is_file() and summary.is_file()
                     and audit.get("comparisons_sha256") == _hash(comparisons)
                     and audit.get("summary_sha256") == _hash(summary))
        check.condition("numerical_grid_audit", valid, audit, [str(audit_path), str(comparisons), str(summary)])
    else:
        check.condition("numerical_grid_audit", not strict, audit, [str(audit_path)])
    failures = [row["id"] for row in check.checks if row["status"] != "pass"]
    report = dict(
        schema_version=1, mode="production" if strict else "pilot",
        manuscript=source_path.resolve().as_posix(), manuscript_sha256=_hash(source_path),
        manuscript_files={name: check.inputs[str((manuscript / name).resolve())]
                          for name in ("main.tex", "Preamble.tex", "references.bib")},
        pdf_build={"status": "not_requested"},
        verification_status="verified_displayed_computed_results" if strict and not failures else "not_verified",
        computed_checks_pass=not failures, failure_ids=failures, checks=check.checks,
        inputs=[dict(path=k, sha256=v) for k, v in sorted(check.inputs.items())], figures=figures,
        numerical_grid_audit=audit, numeral_inventory=_inventory(check),
        limitations=[
            "Manuscript numerical literals remain manually typeset; exact scoped checks detect stale reported computed results.",
            "The cited EUR 2.6 trillion/15% of GDP in 2023 is an external contextual fact (EC2025SWD332), not generated by these estimators.",
            "Model/support/bandwidth/sample-selection choices, mathematical constants/indices and citation years are inventoried separately from estimates.",
            "Figure byte equality is not required: PNG/PDF rendering metadata and software versions can differ; scientific source outputs and hashes are recorded.",
            "A numeric-block check verifies its listed expected fragments, not every mathematical symbol in that block. The line inventory makes the remaining content reviewable.",
        ],
    )
    destination = output / "result_verification.json"
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    _write_readable_ledger(report, output)
    if strict and failures:
        raise ValueError(f"Manuscript verification failed ({', '.join(failures)}); inspect {destination}")
    return destination


def build_pdf(report_path):
    """Compile exactly the checked source and record a verifiable PDF receipt."""
    report_path = Path(report_path)
    report = json.loads(report_path.read_text())
    output = report_path.parent
    original_source = Path(report["manuscript"])
    expected_source = report["manuscript_sha256"]
    manuscript_files = report.get("manuscript_files", {})
    input_hashes = {**manuscript_files,
                    **{row["manuscript_path"]: row["sha256"] for row in report.get("figures", [])}}

    def unchanged():
        if (set(manuscript_files) != {"main.tex", "Preamble.tex", "references.bib"}
                or manuscript_files.get("main.tex") != expected_source):
            return False
        for name, digest in input_hashes.items():
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts:
                return False
            assembled = output / relative
            if not assembled.is_file() or _hash(assembled) != digest:
                return False
        for name, digest in manuscript_files.items():
            original = original_source if name == "main.tex" else original_source.with_name(name)
            if not original.is_file() or _hash(original) != digest:
                return False
        return True

    def save_receipt(receipt):
        report["pdf_build"] = receipt
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    if not unchanged():
        save_receipt({"status": "source_mismatch"})
        raise ValueError("Manuscript source changed after numerical verification; rerun reporting before PDF compilation.")
    save_receipt({"status": "running", "source_sha256": expected_source})
    try:
        # Force a fresh build so timestamps or earlier auxiliary files cannot
        # make latexmk accept a stale PDF as the current verified manuscript.
        subprocess.run(["latexmk", "-g", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                       cwd=output, check=True)
        if not unchanged():
            raise ValueError("Manuscript source changed during PDF compilation.")
        pdf = output / "main.pdf"
        if not pdf.is_file():
            raise FileNotFoundError("Successful LaTeX command did not produce main.pdf.")
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        save_receipt({"status": "failed", "source_sha256": expected_source, "error": str(exc)})
        raise
    save_receipt({"status": "completed", "sha256": _hash(pdf), "source_sha256": expected_source,
                  "input_sha256": input_hashes})
    return pdf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-root", required=True, type=Path)
    parser.add_argument("--empirical-output", required=True, type=Path)
    parser.add_argument("--manuscript-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--pilot", action="store_true", help="Assemble but never claim production verification.")
    parser.add_argument("--build-pdf", action="store_true", help="Compile the assembled source using latexmk.")
    args = parser.parse_args()
    path = build_report(args.analysis_root, args.empirical_output, args.manuscript_dir, args.output_dir,
                        strict=not args.pilot)
    if args.build_pdf:
        build_pdf(path)
    print(path)


if __name__ == "__main__":
    main()
