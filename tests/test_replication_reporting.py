"""Reporting checks must expose discrepancies rather than rewriting the paper."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from heterogeneous_auctions import replication_reporting as reporting


def test_scoped_check_does_not_accept_a_correct_number_in_the_wrong_table():
    source = 'Other table & 1.2345\nSTART\nReported & $1.2346$\nEND\n'
    checks = reporting._Checks(source)
    checks.text('reported', checks.block('START', 'END'), 'Reported & 1.2345', ['table.csv'], 'rounded to four decimals')
    assert checks.checks[0]['status'] == 'mismatch'
    assert checks.checks[0]['lines'] == [2, 4]
    assert checks.checks[0]['missing'] == ['Reported & 1.2345']


def test_comments_cannot_satisfy_checks_but_escaped_percent_signs_survive():
    checks = reporting._Checks('START\n27.9\\% of records % previously 33.5\\%\nEND')
    checks.text('current', checks.block('START', 'END'), '27.9\\%', ['counts.csv'], 'percent')
    checks.text('stale', checks.block('START', 'END'), '33.5\\%', ['counts.csv'], 'percent')
    assert [row['status'] for row in checks.checks] == ['pass', 'mismatch']
    assert reporting._compact('$-157{,}734.49$') == '-157,734.49'


def test_duplicate_or_missing_statistic_rows_fail_loudly():
    frame = pd.DataFrame({'cpv': [331, 331], 'value': [1, 2]})
    with pytest.raises(ValueError, match='exactly one'):
        reporting._one(frame, cpv=331)
    with pytest.raises(ValueError, match='exactly one'):
        reporting._one(frame, cpv=336)


def test_figure_hash_failure_does_not_fall_back_to_old_manuscript(tmp_path):
    manuscript = tmp_path / 'paper'
    output = tmp_path / 'assembly'
    root = tmp_path / 'analysis'
    for folder in (manuscript, output, root):
        folder.mkdir()
    name = 'figures/simulations/result.png'
    (manuscript / name).parent.mkdir(parents=True)
    (manuscript / name).write_bytes(b'old figure')
    (root / 'new.png').write_bytes(b'changed export')
    check = reporting._Checks(r'\includegraphics{figures/simulations/result.png}')
    manifest = {'artifacts': [{'path': 'new.png', 'paper_destination': name, 'sha256': 'wrong hash'}]}
    result = reporting._figure_mapping(check, root, tmp_path, manifest, manuscript, output)
    assert result[0]['status'] == 'missing_or_hash_mismatch'
    assert not (output / name).exists()
    assert (manuscript / name).read_bytes() == b'old figure'


def test_pilot_records_failures_and_strict_run_leaves_reviewable_report(tmp_path, monkeypatch):
    manuscript = tmp_path / 'manuscript'
    manuscript.mkdir()
    for name in ('main.tex', 'Preamble.tex', 'references.bib'):
        (manuscript / name).write_text('Preserved source\n')

    def simulation(check, root):
        check.condition('changed_number', False, 'Displayed number differs from regenerated result.', ['values.csv'])
        return {'artifacts': []}

    monkeypatch.setattr(reporting, '_simulation_checks', simulation)
    monkeypatch.setattr(reporting, '_simulation_notebook_check', lambda *args: None)
    monkeypatch.setattr(reporting, '_density_export_checks', lambda *args: None)
    monkeypatch.setattr(reporting, '_fixed_interval_checks', lambda *args: None)
    monkeypatch.setattr(reporting, '_density_moment_checks', lambda *args: None)
    monkeypatch.setattr(reporting, '_empirical_checks', lambda *args: {'tables': {}})
    monkeypatch.setattr(reporting, '_empirical_diagnostics', lambda *args: None)
    monkeypatch.setattr(reporting, '_payment_checks', lambda *args: None)
    monkeypatch.setattr(reporting, '_paired_draw_checks', lambda *args: None)
    monkeypatch.setattr(reporting, '_design_text_checks', lambda *args: None)
    monkeypatch.setattr(reporting, '_analytic_checks', lambda *args: None)
    monkeypatch.setattr(reporting, '_design_checks', lambda *args: None)
    monkeypatch.setattr(reporting, '_inventory', lambda *args: [])
    output = tmp_path / 'pilot'
    path = reporting.build_report(tmp_path / 'analysis', tmp_path / 'empirical', manuscript, output, strict=False)
    report = json.loads(path.read_text())
    assert report['mode'] == 'pilot'
    assert report['verification_status'] == 'not_verified'
    assert 'changed_number' in report['failure_ids']
    assert 'figures.complete' in report['failure_ids']
    assert (output / 'main.tex').read_text() == (manuscript / 'main.tex').read_text()
    strict_output = tmp_path / 'production'
    with pytest.raises(ValueError, match='Manuscript verification failed'):
        reporting.build_report(tmp_path / 'analysis', tmp_path / 'empirical', manuscript, strict_output)
    assert (strict_output / 'result_verification.json').is_file()
    with pytest.raises(ValueError, match='must differ'):
        reporting.build_report(tmp_path, tmp_path, manuscript, manuscript)


def _paper_source():
    return (Path(__file__).parents[1] / 'paper/manuscript/main.tex').read_text()


def _design_fixture(tmp_path):
    from heterogeneous_auctions.simulation.provenance import implementation_provenance

    root = tmp_path / 'outputs/runs/example/analysis'
    manifest_path = tmp_path / 'outputs/simulation_runtime/raw/runs/example/run_manifest.json'
    manifest_path.parent.mkdir(parents=True)
    pairs = {'homo_winner': 'placebo_winner', 'homo_f2_winner': 'placebo_f2_winner'}
    manifest = {
        'configuration': {'fixed_bid_intervals': {'hetero_winner': [.05490617846088659, 1.7893690106195281]},
                          'matched_winner_samples': pairs, 'winner_cdf': 'exact_right_rank',
                          'scenario_settings': {name: [[5000, 1.]] for name in (*pairs, *pairs.values())},
                          'grid_size': 1000,
                          'value_support': [.05, 2.5], 'density_design_value_bounds': [.056, 2.49],
                          'kernel': 'triweight'},
        'producing_provenance': implementation_provenance(),
    }
    manifest_path.write_text(json.dumps(manifest))
    return root, manifest_path, manifest


@pytest.mark.parametrize("key", ["matched_winner_samples", "winner_cdf", "scenario_settings"])
def test_table_one_requires_matched_samples_and_exact_ranks(tmp_path, key):
    root, path, manifest = _design_fixture(tmp_path)
    del manifest["configuration"][key]
    path.write_text(json.dumps(manifest))
    check = reporting._Checks(_paper_source())
    reporting._design_checks(check, root, True)
    assert [r["id"] for r in check.checks if r["status"] != "pass"] == [
        "simulation.matched_winner_samples"]


def test_envelope_cannot_pass_as_intersection_even_if_source_hashes_match(tmp_path):
    root, path, manifest = _design_fixture(tmp_path)
    manifest['configuration']['fixed_bid_intervals']['hetero_winner'] = [.0548934641, 1.7950200147]
    path.write_text(json.dumps(manifest))
    check = reporting._Checks(_paper_source())
    reporting._design_checks(check, root, True)
    assert [r["id"] for r in check.checks if r["status"] != "pass"] == [
        "simulation.fixed_bid_interval.hetero_winner"]


@pytest.mark.parametrize("old,new,key", [
    ("outer 2.5", "outer 5", "empirical.trim_definition"),
    ("Q_{.975,s}", "Q_{.950,s}", "empirical.trim_definition"),
    ("5th and 95th", "10th and 90th", "simulation.caption.density_envelope"),
    ("0.5,1,2,3,5", "0.5,1,2,3,4", "simulation.caption.bandwidths"),
    ("lot observations in each cell before trimming", "lots after trimming", "empirical.mixture_definition"),
])
def test_changed_design_descriptions_fail_in_their_own_blocks(old, new, key):
    manifest = dict(parameters=dict(bid_quantiles=[.025, .975], minimum_cell_size=100,
                                    exact_smoothing=True, support_iqr_multiplier=1))
    for source, status in [(_paper_source(), "pass"), (_paper_source().replace(old, new), "mismatch")]:
        check = reporting._Checks(source)
        reporting._design_text_checks(check, manifest)
        assert next(row for row in check.checks if row["id"] == key)["status"] == status


def test_component_grid_and_empty_interval_are_independently_reconstructed(monkeypatch):
    grid = np.linspace(-200000, 20000, 22001)
    lots = pd.DataFrame(dict(cpv=[331, 331], n1=[1, 2], n2=[1, 0], lots=[100, 100]))
    h = 1.06 * 100**(-.2)
    components = pd.DataFrame(dict(cpv=331, n1=1, n2=1, lots=100, cost=grid, SME=.4, non_SME=.3))
    tables = {
        "current_support.csv": lots.assign(eligible=True),
        "current_criterion_counts.csv": lots.assign(criterion_regime="L"),
        "current_payment_intervals.csv": lots.assign(sd=1., bandwidth=h, minimum=0., maximum=20.,
                                                    q_low=[1., .01], q_high=[10., .1],
                                                    retained_low=[1., h], retained_high=[10., .1]),
        "current_aggregation_weights.csv": lots.iloc[:1].assign(weight=1.),
        "current_mixed_cell_cdfs.csv": components,
        "current_aggregate_cdf_331.csv": components[["cost", "SME", "non_SME"]].copy(),
    }

    def failures():
        check = reporting._Checks("")
        monkeypatch.setattr(check, "read", lambda path: tables[path.name])
        reporting._empirical_diagnostics(check, Path("empirical"))
        return {r["id"] for r in check.checks if r["status"] != "pass"}

    assert not failures()
    components.loc[len(grid)-1, "SME"] = .41
    assert failures() == {"empirical.mixture.331"}
    tables["current_payment_intervals.csv"].loc[1, "retained_low"] = .01
    assert "empirical.payment_intervals" in failures()
    components.loc[1, "cost"] = grid[0]
    assert "empirical.mixed_cell_curves" in failures()


def test_paired_rows_detect_duplicate_seeds_even_if_all_means_match(tmp_path, monkeypatch):
    sizes = [500, 1250, 2500, 5000, 12500, 25000]
    compositions = ["baseline", "add_type1", "add_type2"]
    modes = ["normalize", "optimistic", "pessimistic", "support_endpoints", "recovered_endpoints"]
    draws = pd.DataFrame(dict(L=np.repeat(sizes, 10000), seed=np.tile(np.arange(1, 10001), 6),
                              fpa=1., fit_error="", density_error=""))
    for mode in modes:
        draws["error__" + mode] = ""
        for scenario in compositions:
            draws[scenario + "__" + mode] = 1.
    summary = _simulation_context_inputs()["cdf_completion_statistics.csv"]
    path = tmp_path / "counterfactuals/cdf_study/counterfactual_estimates.csv"
    path.parent.mkdir(parents=True)
    path.write_text("test data")
    manifest = dict(inputs=[dict(path=str(path), sha256=reporting._hash(path))])
    monkeypatch.setattr(pd, "read_csv", lambda p, **kwargs: draws if p == path else summary)
    for seed, status in [(1, "pass"), (2, "mismatch")]:
        draws.loc[0, "seed"] = seed
        check = reporting._Checks("")
        monkeypatch.setattr(check, "read", lambda p: summary)
        reporting._paired_draw_checks(check, tmp_path, manifest)
        assert {r["id"]: r["status"] for r in check.checks} == {
            "cdf.paired_input_hash": "pass", "cdf.paired_rows": status, "cdf.paired_means": "pass"}


def test_payment_tables_use_unrounded_baseline_and_one_iqr(monkeypatch):
    modes = ["normalize", "optimistic", "pessimistic", "recovered_endpoints"]
    totals = pd.DataFrame(dict(cpv=[331, 336], observation_count=2, homogenized_payment_sum=21.,
                               homogenized_payment_mean=10.5))
    amounts = pd.DataFrame(dict(cpv=[331]*4 + [336]*4, baseline_fpa=10.5,
                                scenario=["FPA (observed)", "SPA", "SPA + SME", "SPA + non-SME"]*2,
                                composition=["(1,1)", "(1,1)", "(2,1)", "(1,2)"]*2))
    changes = amounts.copy()
    sensitivity = amounts.loc[amounts.scenario.ne("FPA (observed)"), ["cpv", "scenario"]].assign(k=1.)
    for mode in modes:
        amounts[mode] = [10.5, 5.25, 5.25, 5.25]*2
        changes[mode] = [0., -50., -50., -50.]*2
        sensitivity[mode + "_pct"] = -50.

    def failures():
        check = reporting._Checks("")
        tables = iter([totals, amounts, changes, sensitivity])
        monkeypatch.setattr(check, "read", lambda p: next(tables))
        reporting._payment_checks(check, Path("empirical"))
        return {r["id"] for r in check.checks if r["status"] != "pass"}

    assert not failures()
    totals.loc[0, "homogenized_payment_sum"] = 22.
    assert failures() == {"empirical.payment_denominators"}
    sensitivity.loc[1, "normalize_pct"] = -49.
    assert "empirical.payment_sensitivity" in failures()


def test_symbolic_bid_interval_requires_intersection_and_producing_anchors(tmp_path):
    root, _, _ = _design_fixture(tmp_path)
    for before, after in [(r'\bigcap_{\tau\in\mathcal T}\beta_\tau',
                           r'\bigcup_{\tau\in\mathcal T}\beta_\tau'),
                          (r'\beta_\tau([0.056,2.49])', r'\beta_\tau([0.055,2.49])')]:
        source = _paper_source()
        assert source.count(before) == 1
        baseline = reporting._Checks(source)
        reporting._design_checks(baseline, root, True)
        assert all(row['status'] == 'pass' for row in baseline.checks)
        changed = reporting._Checks(source.replace(before, after))
        reporting._design_checks(changed, root, True)
        assert next(row for row in changed.checks
                    if row['id'] == 'simulation.fixed_bid_interval_definition')['status'] == 'mismatch'


@pytest.mark.parametrize('change', ['old_scientific_code', 'missing_provenance', 'reporter_only'])
def test_design_check_rejects_stale_scientific_sources_but_allows_reporter_updates(tmp_path, change):
    root, path, manifest = _design_fixture(tmp_path)
    if change == 'missing_provenance':
        manifest.pop('producing_provenance')
    else:
        name = 'simulation/scenario_design.py' if change == 'old_scientific_code' else 'replication_reporting.py'
        manifest['producing_provenance']['source_sha256'][name] = 'old source hash'
    path.write_text(json.dumps(manifest))
    check = reporting._Checks(_paper_source())
    reporting._design_checks(check, root, True)
    row = next(row for row in check.checks if row['id'] == 'simulation.producing_sources')
    assert row['status'] == ('pass' if change == 'reporter_only' else 'mismatch')


def _simulation_context_inputs():
    """Minimal scalar reports; only context claims are expected to match prose."""
    symmetry = pd.DataFrame([
        dict(target=target, estimator=estimator, weighted_mse=.1, lower_tail_error_share=.9,
             lower_cut=.5, median_lower_boundary=.5, n_sims=10000, seed_start=1, seed_end=10000)
        for target in ('f1', 'f2') for estimator in ('pooled', 'split', 'asymmetric')
    ])
    prose = dict.fromkeys([
        'f1_pooling_reduction_percent', 'f2_pooling_reduction_percent',
        'f1_asymmetry_change_percent', 'f2_asymmetry_change_percent',
        'homogeneous_type1_win_share', 'homogeneous_type2_win_share',
        'asymmetric_type1_win_share', 'asymmetric_type2_win_share',
    ], 0.)
    cdf = pd.DataFrame([
        dict(L=size, composition=composition, attempted=10000, matched_valid=10000, excluded=0,
             truth=1., mean_completion_width=.1, bracketing_count=8437 if size == 500 else 3484,
             mean_normalize=1., mean_pessimistic=1., mean_optimistic=1.,
             mean_support_endpoints=1., mean_recovered_endpoints=1.)
        for size in (500, 1250, 2500, 5000, 12500, 25000)
        for composition in ('baseline', 'add_type1', 'add_type2')
    ])
    tails = pd.DataFrame([dict(L=25000, method='normalize', bidder_type=kind,
                              mean_lower_infinite_mass=.1, mean_upper_infinite_mass=.1)
                          for kind in ('type1', 'type2')])
    return {'symmetry_statistics.csv': symmetry, 'symmetry_prose_statistics.json': prose,
            'cdf_completion_statistics.csv': cdf, 'cdf_tail_mass_statistics.csv': tails,
            'paper_output_manifest.json': {}}


@pytest.mark.parametrize('before,after,failed_id', [
    ('comes from values below $0.5$', 'comes from values below $0.6$', 'symmetry.lower_tail_wording'),
    ('10,000 Monte Carlo replications are used throughout', '9,000 Monte Carlo replications are used throughout',
     'simulation.replication_count_text'),
    ('increasing $L$ from 500 to 25,000', 'increasing $L$ from 5000 to 25,000', 'cdf.sample_size_context'),
])
def test_mutated_simulation_context_is_rejected(monkeypatch, before, after, failed_id):
    inputs = _simulation_context_inputs()
    monkeypatch.setattr(reporting._Checks, 'read', lambda self, path: inputs[Path(path).name])
    source = _paper_source()
    assert source.count(before) == 1
    baseline = reporting._Checks(source)
    reporting._simulation_checks(baseline, Path('analysis'))
    changed = reporting._Checks(source.replace(before, after))
    reporting._simulation_checks(changed, Path('analysis'))
    assert next(x for x in baseline.checks if x['id'] == failed_id)['status'] == 'pass'
    assert next(x for x in changed.checks if x['id'] == failed_id)['status'] == 'mismatch'


def _empirical_context_inputs():
    source_counts = {'CSV rows': 8010176, 'Distinct award IDs': 6953919, 'Country codes': 33,
                     'reported_awards_noncancelled': 5910694, 'Polish award records': 1397714}
    masses = []
    for cpv, size, unresolved in ((336, 5426, (147, 125)), (331, 5543, (155, 123))):
        for kind in (1, 2):
            masses.append(dict(cpv=cpv, n1=1, n2=1, type=kind, L=size,
                               unresolved_winning_observations=unresolved[kind-1], winning_observations=1,
                               finite_wins=1, distinct_finite_pseudocosts=1,
                               unresolved_low_cost_probability=.1, finite_probability=.8,
                               unresolved_high_cost_probability=.1))
    amounts = pd.DataFrame([dict(cpv=cpv, scenario=name, composition=composition, baseline_fpa=100.,
                                normalize=100., recovered_endpoints=100., optimistic=100., pessimistic=100.)
                            for cpv in (331, 336)
                            for name, composition in (('FPA (observed)', '(1,1)'), ('SPA', '(1,1)'),
                                                      ('SPA + SME', '(2,1)'), ('SPA + non-SME', '(1,2)'))])
    selection = pd.DataFrame([
        {'stage': 'Initial candidates', '331': 1000, '331_excluded': 0, '336': 1500, '336_excluded': 0},
        {'stage': 'Valid payment, winner type and 2–100 tenders',
         '331': 900, '331_excluded': 100, '336': 1300, '336_excluded': 200},
        {'stage': 'All research screens', '331': 800, '331_excluded': 100, '336': 1200, '336_excluded': 100},
        {'stage': 'At least 100 observations per cell', '331': 700, '331_excluded': 100,
         '336': 1000, '336_excluded': 200},
    ])
    inputs = {
        'manuscript_numbers.json': {'paper_reporting_counts': source_counts,
                                   'pre_cell_sample': [{'cpv3': '331', 'lots': 800},
                                                       {'cpv3': '336', 'lots': 1200}],
                                   'selection_flow': selection.to_dict('records')},
        'selection_flow.csv': selection,
        'countries.csv': pd.DataFrame([dict(ISO_COUNTRY_CODE='PL', complete=588173, records=1397714)]),
        'polish_cpv_distribution.csv': pd.DataFrame([dict(code=c, share_of_polish_records=.3, rank=i)
                                                    for i, c in enumerate((336, 331), 1)]),
        'current_support.csv': pd.DataFrame([dict(cpv=331, eligible=True, lots=700),
                                             dict(cpv=336, eligible=True, lots=1000)]),
        'current_counterfactual_payments.csv': amounts,
        'current_attachment_ranges.csv': pd.DataFrame([dict(cpv=c, finite_min=0., finite_max=0.,
                                                            cost_iqr=0., lower_cost=0., upper_cost=0.)
                                                       for c in (331, 336)]),
        'current_mass_accounting.csv': pd.DataFrame(masses),
        'analysis_manifest.json': {'parameters': {'minimum_upper_risk_set': None}},
    }
    return inputs


def test_mutated_empirical_approximate_share_is_rejected(monkeypatch):
    monkeypatch.setattr(reporting, '_empirical_fit_coverage', lambda *args: None)
    inputs = _empirical_context_inputs()
    monkeypatch.setattr(reporting._Checks, 'read', lambda self, path: inputs[Path(path).name])
    source = _paper_source()
    before = 'awards, about 5\\% in either sector.'
    assert source.count(before) == 1
    for text, expected in ((source, 'pass'), (source.replace(before, 'awards, about 9\\% in either sector.'), 'mismatch')):
        checks = reporting._Checks(text)
        reporting._empirical_checks(checks, Path('empirical'))
        assert next(x for x in checks.checks if x['id'] == 'empirical.nonfinite_share_wording')['status'] == expected


def _selection_test_source(inputs):
    source = _paper_source()
    core = inputs['selection_flow.csv'].iloc[1]
    return source.replace('60,154 equipment and 87,197 pharmaceutical award IDs remain',
                          f"{core['331']:,} equipment and {core['336']:,} pharmaceutical award IDs remain")


def _selection_checks(monkeypatch, inputs, source):
    monkeypatch.setattr(reporting, '_empirical_fit_coverage', lambda *args: None)
    monkeypatch.setattr(reporting._Checks, 'read', lambda self, path: inputs[Path(path).name])
    checks = reporting._Checks(source)
    reporting._empirical_checks(checks, Path('empirical'))
    return {row['id']: row['status'] for row in checks.checks if row['id'].startswith('empirical.selection')}


def test_selection_checks_counts_losses_and_export_agreement(monkeypatch):
    inputs = _empirical_context_inputs()
    source = _selection_test_source(inputs)
    baseline = _selection_checks(monkeypatch, inputs, source)
    assert baseline and set(baseline.values()) == {'pass'}
    # A changed loss cannot be hidden behind unchanged endpoint counts.
    inputs['selection_flow.csv'].loc[1, '331_excluded'] = 99
    changed = _selection_checks(monkeypatch, inputs, source)
    assert changed['empirical.selection_export'] == 'mismatch'
    assert changed['empirical.selection_accounting.331'] == 'mismatch'
    assert changed['empirical.selection_core_checkpoint'] == 'pass'


def test_selection_accounting_rejects_loss_even_if_prose_and_exports_match(monkeypatch):
    inputs = _empirical_context_inputs()
    inputs['selection_flow.csv'].loc[1, '336_excluded'] = 201
    inputs['manuscript_numbers.json']['selection_flow'] = inputs['selection_flow.csv'].to_dict('records')
    checks = _selection_checks(monkeypatch, inputs, _selection_test_source(inputs))
    assert checks['empirical.selection_export'] == 'pass'
    assert checks['empirical.selection_core_checkpoint'] == 'pass'
    assert checks['empirical.selection_accounting.336'] == 'mismatch'


def test_selection_prose_rejects_stale_displayed_count(monkeypatch):
    inputs = _empirical_context_inputs()
    source = _selection_test_source(inputs)
    before = '900 equipment and 1,300 pharmaceutical award IDs remain'
    assert source.count(before) == 1
    changed = _selection_checks(monkeypatch, inputs, source.replace(before, before.replace('900', '899')))
    assert changed['empirical.selection_accounting.331'] == 'pass'
    assert changed['empirical.selection_core_checkpoint'] == 'mismatch'


@pytest.mark.parametrize('endpoint', ['screened', 'eligible'])
def test_selection_endpoints_must_match_estimation_inputs(monkeypatch, endpoint):
    inputs = _empirical_context_inputs()
    if endpoint == 'screened':
        inputs['manuscript_numbers.json']['pre_cell_sample'][0]['lots'] = 799
    else:
        inputs['current_support.csv'].loc[0, 'lots'] = 699
    checks = _selection_checks(monkeypatch, inputs, _selection_test_source(inputs))
    assert checks['empirical.selection_export'] == 'pass'
    assert checks['empirical.selection_accounting.331'] == 'mismatch'


def _pdf_report(tmp_path):
    original = tmp_path / 'original.tex'
    original.write_text('The checked manuscript.\n')
    output = tmp_path / 'assembly'
    output.mkdir()
    (output / 'main.tex').write_text(original.read_text())
    for name in ('Preamble.tex', 'references.bib'):
        (tmp_path / name).write_text('Checked auxiliary source')
        (output / name).write_text('Checked auxiliary source')
    sources = {name: reporting._hash(output / name) for name in ('main.tex', 'Preamble.tex', 'references.bib')}
    path = output / 'result_verification.json'
    path.write_text(json.dumps({'manuscript': str(original), 'manuscript_sha256': reporting._hash(original),
                               'manuscript_files': sources, 'figures': [],
                               'pdf_build': {'status': 'not_requested'}}))
    return path, original


def test_pdf_receipt_records_current_pdf_and_checked_source(tmp_path, monkeypatch):
    path, original = _pdf_report(tmp_path)

    def compile_pdf(command, cwd, check):
        assert '-g' in command and check
        (cwd / 'main.pdf').write_bytes(b'%PDF-1.7 freshly compiled test document')

    monkeypatch.setattr(reporting.subprocess, 'run', compile_pdf)
    pdf = reporting.build_pdf(path)
    receipt = json.loads(path.read_text())['pdf_build']
    assert receipt == {'status': 'completed', 'sha256': reporting._hash(pdf),
                       'source_sha256': reporting._hash(original),
                       'input_sha256': json.loads(path.read_text())['manuscript_files']}


@pytest.mark.parametrize('mutated_file', ['assembled', 'original'])
def test_pdf_build_rejects_source_changed_since_verification(tmp_path, monkeypatch, mutated_file):
    path, original = _pdf_report(tmp_path)
    target = path.parent / 'main.tex' if mutated_file == 'assembled' else original
    target.write_text('Changed after verification.\n')
    monkeypatch.setattr(reporting.subprocess, 'run', lambda *args, **kwargs: pytest.fail('must not compile stale checks'))
    with pytest.raises(ValueError, match='changed after numerical verification'):
        reporting.build_pdf(path)
    assert json.loads(path.read_text())['pdf_build']['status'] == 'source_mismatch'


def test_pdf_build_detects_mid_build_changes(tmp_path, monkeypatch):
    path, _ = _pdf_report(tmp_path)

    def mutate_during_build(command, cwd, check):
        (cwd / 'main.pdf').write_bytes(b'%PDF-1.7 stale PDF')
        (cwd / 'main.tex').write_text('Concurrently changed text.\n')

    monkeypatch.setattr(reporting.subprocess, 'run', mutate_during_build)
    with pytest.raises(ValueError, match='changed during PDF compilation'):
        reporting.build_pdf(path)
    assert json.loads(path.read_text())['pdf_build']['status'] == 'failed'


def test_empirical_figure_requires_producing_manifest_hash(tmp_path):
    empirical, output, manuscript, analysis = [tmp_path / name for name in ('empirical', 'out', 'paper', 'analysis')]
    for folder in (empirical, output, manuscript, analysis):
        folder.mkdir()
    image = empirical / 'cell_cdfs.png'
    image.write_bytes(b'current empirical figure')
    manifest = empirical / 'analysis_manifest.json'
    destination = 'figures/empirical_illustration/cell_cdfs.png'
    for metadata, status in (({}, 'missing_or_hash_mismatch'),
                             ({'figures': {'cell_cdfs.png': {'sha256': reporting._hash(image)}}}, 'pass')):
        manifest.write_text(json.dumps(metadata))
        checks = reporting._Checks(r'\includegraphics{' + destination + '}')
        mappings = reporting._figure_mapping(checks, analysis, empirical, {}, manuscript, output)
        assert mappings[0]['status'] == status
    image.write_bytes(b'stale or modified figure')
    mappings = reporting._figure_mapping(reporting._Checks(r'\includegraphics{' + destination + '}'),
                                         analysis, empirical, {}, manuscript, output)
    assert mappings[0]['status'] == 'missing_or_hash_mismatch'


def _coverage_inputs():
    support = pd.DataFrame([
        dict(cpv=331, n1=2, n2=0, lots=10916, eligible=True),
        dict(cpv=331, n1=1, n2=1, lots=5543, eligible=True),
        dict(cpv=331, n1=1, n2=2, lots=200, eligible=True),
        dict(cpv=331, n1=3, n2=0, lots=50, eligible=False),
        dict(cpv=336, n1=1, n2=1, lots=5426, eligible=True),
    ])
    fitted = pd.DataFrame([
        dict(cpv=cpv, n1=n1, n2=n2, type=kind)
        for cpv, n1, n2 in ((331, 1, 1), (331, 1, 2), (336, 1, 1)) for kind in (1, 2)
    ])
    inputs = {
        'current_failed_cells.csv': pd.DataFrame([
            dict(cpv=331, n1=2, n2=0, reason='The common bid interior is empty after bandwidth trimming and fixed-bound intersection.')]),
        'current_aggregation_weights.csv': pd.DataFrame([
            dict(cpv=331, n1=1, n2=1, lots=5543, weight=5543/5743),
            dict(cpv=331, n1=1, n2=2, lots=200, weight=200/5743),
            dict(cpv=336, n1=1, n2=1, lots=5426, weight=1.),
        ]),
        'current_regression_summary.csv': pd.DataFrame([dict(cpv=331, L=16709), dict(cpv=336, L=5426)]),
        'current_sample_counts.csv': pd.DataFrame([dict(cpv3=331, lots=16709), dict(cpv3=336, lots=5426)]),
    }
    return support, fitted, inputs


def _run_coverage(monkeypatch, support, fitted, inputs, source=None):
    monkeypatch.setattr(reporting._Checks, 'read', lambda self, path: inputs[Path(path).name])
    checks = reporting._Checks(_paper_source() if source is None else source)
    reporting._empirical_fit_coverage(checks, Path('empirical'), support, fitted)
    return {row['id']: row for row in checks.checks}


def test_failed_pure_cell_is_disclosed_without_changing_mixed_weights(monkeypatch):
    support, fitted, inputs = _coverage_inputs()
    checks = _run_coverage(monkeypatch, support, fitted, inputs)
    assert all(row['status'] == 'pass' for row in checks.values())
    equipment = checks['empirical.fit_coverage']['details']['sector_coverage'][0]
    assert equipment['eligible_cells'] == 3
    assert equipment['fitted_cells'] == 2
    assert equipment['failed_awards'] == 10916
    assert equipment['fitted_awards'] == 5743
    assert equipment['mixed_awards'] == 5743


def test_failed_cell_disclosure_rejects_altered_award_count(monkeypatch):
    support, fitted, inputs = _coverage_inputs()
    source = _paper_source()
    assert source.count('10,916 observations has an empty retained payment interval') == 1
    source = source.replace('10,916 observations has an empty retained payment interval',
                            '10,915 observations has an empty retained payment interval')
    checks = _run_coverage(monkeypatch, support, fitted, inputs, source)
    assert checks['empirical.failed_cell_disclosure']['status'] == 'mismatch'


def test_failed_mixed_cell_cannot_be_hidden_by_reweighted_aggregation(monkeypatch):
    support, fitted, inputs = _coverage_inputs()
    fitted = fitted.loc[~(fitted.cpv.eq(331) & fitted.n2.eq(2))]
    inputs['current_failed_cells.csv'] = pd.concat([
        inputs['current_failed_cells.csv'],
        pd.DataFrame([dict(cpv=331, n1=1, n2=2, reason='The common bid interior is empty.')]),
    ], ignore_index=True)
    weights = inputs['current_aggregation_weights.csv']
    weights = weights.loc[~(weights.cpv.eq(331) & weights.n2.eq(2))].copy()
    weights['weight'] = 1.
    inputs['current_aggregation_weights.csv'] = weights
    checks = _run_coverage(monkeypatch, support, fitted, inputs)
    assert checks['empirical.fit_coverage']['status'] == 'pass'  # all failures accounted for
    assert checks['empirical.disclosed_failure']['status'] == 'mismatch'
    assert checks['empirical.all_mixed_cells_fitted']['status'] == 'mismatch'
    assert checks['empirical.aggregation_coverage_and_weights']['status'] == 'mismatch'


def test_coverage_rejects_missing_fit_wrong_weights_and_regression_exclusion(monkeypatch):
    support, fitted, inputs = _coverage_inputs()
    inputs['current_aggregation_weights.csv'].loc[0, 'weight'] = .5
    inputs['current_regression_summary.csv'].loc[0, 'L'] -= 10916
    fitted = fitted.loc[~(fitted.cpv.eq(331) & fitted.n2.eq(2))]
    checks = _run_coverage(monkeypatch, support, fitted, inputs)
    for key in ('empirical.fit_coverage', 'empirical.aggregation_coverage_and_weights', 'empirical.homogenization_sample'):
        assert checks[key]['status'] == 'mismatch'


def test_new_unmapped_prose_invalidates_claim_review(tmp_path):
    import hashlib
    source = 'Existing result is 12.3 percent.\n'
    receipt = {'active_source_sha256': hashlib.sha256(reporting._active_source(source).encode()).hexdigest()}
    (tmp_path / 'numerical-claims.json').write_text(json.dumps(receipt))
    check = reporting._Checks(source)
    reporting._coverage_review(check, tmp_path)
    assert check.checks[-1]['status'] == 'pass'
    for addition in ('Another result is 42 percent.', 'Another result is forty-two percent.'):
        changed = reporting._Checks(source + addition)
        reporting._coverage_review(changed, tmp_path)
        assert changed.checks[-1]['status'] == 'mismatch'


def test_readable_ledger_displays_computed_fragments_and_escapes_html(tmp_path):
    import csv
    report = {'verification_status': 'not_verified', 'checks': [
        {'id': 'example', 'status': 'mismatch', 'expected': ['1.2345', '<script>'],
         'lines': [10, 12], 'sources': ['values.csv'], 'derivation': 'Mean of unrounded values.'}],
        'figures': [], 'limitations': ['Pilot only'], 'numeral_inventory': []}
    reporting._write_readable_ledger(report, tmp_path)
    with (tmp_path / 'result_ledger.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert [row['displayed_result_or_diagnostic'] for row in rows] == ['1.2345', '<script>']
    assert rows[0]['sources'] == 'values.csv'
    page = (tmp_path / 'results.html').read_text()
    assert '&lt;script&gt;' in page and '<script>' not in page
    assert 'not_verified' in page and 'Pilot only' in page


@pytest.mark.parametrize('name', ['Preamble.tex', 'references.bib', 'figures/plot.png'])
def test_pdf_build_rejects_changed_auxiliary_inputs(tmp_path, monkeypatch, name):
    path, _ = _pdf_report(tmp_path)
    report = json.loads(path.read_text())
    if name.startswith('figures/'):
        figure = path.parent / name
        figure.parent.mkdir()
        figure.write_bytes(b'checked graphic')
        report['figures'] = [{'manuscript_path': name, 'sha256': reporting._hash(figure)}]
        path.write_text(json.dumps(report))
    (path.parent / name).write_bytes(b'changed after numerical verification')
    monkeypatch.setattr(reporting.subprocess, 'run', lambda *args, **kwargs: pytest.fail('must not compile'))
    with pytest.raises(ValueError, match='changed after numerical verification'):
        reporting.build_pdf(path)


def _producer_fixture(tmp_path):
    project, empirical, analysis = tmp_path / 'project', tmp_path / 'empirical', tmp_path / 'analysis'
    empirical.mkdir()
    sources = ['empirical/empirical.ipynb', 'src/heterogeneous_auctions/model.py']
    for name in sources:
        path = project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({'cells': [{'id': 'source', 'cell_type': 'code', 'source': ['x = 1']}]} )
                        if path.suffix == '.ipynb' else 'original source')
    preparation = {'notebook': {'sha256': reporting.notebook_source_sha256(project / sources[0]),
                                 'hash_kind': 'cells-v1'},
                   'sample': {'sha256': 'sample hash', 'rows': 10}}
    preparation['tables'] = {}
    for name in ['country_year.csv', 'countries.csv', 'country_cpv.csv', 'paper_reporting_counts.json',
                 'manuscript_numbers.json', 'pre_cell_sample_counts.csv', 'selection_flow.csv']:
        (empirical / name).write_text('recorded exploration output')
        preparation['tables'][name] = {'sha256': reporting._hash(empirical / name)}
    (empirical / 'exploration_manifest.json').write_text(json.dumps(preparation))
    em = {'source_sha256': {name: reporting.source_sha256(project / name) for name in sources},
          'preparation': preparation, 'sample': preparation['sample'], 'notebook_hash_kind': 'cells-v1'}
    sm = {'inputs': []}
    for name in ['simulation_csvs/summary_metrics.csv', 'simulation_csvs/pointwise_metrics.csv',
                 'simulation_csvs/density_metrics.csv', 'counterfactuals/cdf_study/study_manifest.json',
                 'counterfactuals/cdf_study/counterfactual_estimates.csv']:
        path = analysis / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('original export')
        # The producing path may be from another machine; canonical suffixes relocate it.
        sm['inputs'].append({'path': '/old/machine/analysis/' + name, 'sha256': reporting._hash(path)})
    return project, empirical, analysis, em, sm


@pytest.mark.parametrize('changed,expected', [
    ('empirical/empirical.ipynb', ['empirical.producing_sources', 'empirical.exploration_source']),
    ('src/heterogeneous_auctions/model.py', ['empirical.producing_sources']),
])
def test_stale_empirical_producer_source_cannot_pass(tmp_path, changed, expected):
    project, empirical, analysis, em, sm = _producer_fixture(tmp_path)
    checks = reporting._Checks('')
    reporting._producer_checks(checks, analysis, empirical, sm, em, project_root=project)
    assert all(row['status'] == 'pass' for row in checks.checks)
    target = project / changed
    if target.suffix == '.ipynb':
        notebook = json.loads(target.read_text())
        notebook['cells'][0]['source'] = ['x = 2']
        target.write_text(json.dumps(notebook))
    else:
        target.write_text('changed producer')
    checks = reporting._Checks('')
    reporting._producer_checks(checks, analysis, empirical, sm, em, project_root=project)
    assert [row['id'] for row in checks.checks if row['status'] != 'pass'] == expected


def test_changed_density_plot_input_cannot_hide_behind_a_valid_figure_hash(tmp_path):
    project, empirical, analysis, em, sm = _producer_fixture(tmp_path)
    (analysis / 'simulation_csvs/density_metrics.csv').write_text('changed plotted numerical values')
    checks = reporting._Checks('')
    reporting._producer_checks(checks, analysis, empirical, sm, em, project_root=project)
    assert [row['id'] for row in checks.checks if row['status'] != 'pass'] == [
        'hash.simulation_input.density_metrics.csv']


def test_analysis_must_use_the_supplied_preparation(tmp_path):
    project, empirical, analysis, em, sm = _producer_fixture(tmp_path)
    em['sample'] = {'sha256': 'different sample', 'rows': 10}
    checks = reporting._Checks('')
    reporting._producer_checks(checks, analysis, empirical, sm, em, project_root=project)
    assert [row['id'] for row in checks.checks if row['status'] != 'pass'] == ['empirical.preparation_chain']


def test_changed_exploration_table_is_rejected(tmp_path):
    project, empirical, analysis, em, sm = _producer_fixture(tmp_path)
    (empirical / 'country_year.csv').write_text('changed figure series')
    checks = reporting._Checks('')
    reporting._producer_checks(checks, analysis, empirical, sm, em, project_root=project)
    assert [row['id'] for row in checks.checks if row['status'] != 'pass'] == ['hash.exploration.country_year.csv']


def test_duplicate_density_input_manifest_is_rejected(tmp_path):
    project, empirical, analysis, em, sm = _producer_fixture(tmp_path)
    sm['inputs'].append(sm['inputs'][0])
    checks = reporting._Checks('')
    reporting._producer_checks(checks, analysis, empirical, sm, em, project_root=project)
    assert [row['id'] for row in checks.checks if row['status'] != 'pass'] == [
        'hash.simulation_input.summary_metrics.csv']


def test_density_moments_interpolate_each_seed_before_squaring(tmp_path, monkeypatch):
    from heterogeneous_auctions.simulation.raw_batches import configuration_hash, write_raw_batch
    import heterogeneous_auctions.simulation.dgp as dgp_module

    class Uniform:
        def __init__(self, **kwargs):
            pass

        def pdf(self, x):
            return np.ones_like(x) / 2.45

    monkeypatch.setattr(dgp_module, 'GPV_DGP', Uniform)
    spec = {'mu': 0, 'sigma': 1, 'family': 'trunc_lognormal'}
    manifest = {'configuration_hash': 'recorded config', 'configuration': {
        'value_support': [.05, 2.5], 'seed_start': 1, 'n_sims': 2,
        'scenarios': [{'scenario_id': 'hetero', 'type1': spec, 'type2': spec}]}}
    raw = tmp_path / 'run_manifest.json'
    raw.write_text(json.dumps(manifest))
    curves = [np.array([0., .2, 1.]), np.array([1., .8, 0.])]
    for name in ('hetero_winner', 'placebo_winner', 'placebo_f2_winner'):
        outputs = [dict(seed=i + 1, x=np.array([0., 1.3, 2.6]), y=np.stack([curve] * 3))
                   for i, curve in enumerate(curves)]
        calculation = {'configuration': {}, 'producing_provenance': {}}
        calculation['producing_fingerprint'] = configuration_hash({'configuration': {}, 'implementation': {}})
        write_raw_batch(tmp_path / f'scenario={name}/L=5000/bandwidth=1/batch.npz', outputs,
                        run_configuration_hash=calculation['producing_fingerprint'])
        (tmp_path / f'scenario={name}/L=5000/bandwidth=1/calculation_manifest.json').write_text(
            json.dumps(calculation))
    destination = reporting.export_density_moments(raw, tmp_path / 'report')
    result = pd.read_csv(destination.with_name('density_exact_support_moments.csv'))
    one = result.loc[result.target.eq('f1') & result.estimator.eq('split')]
    x = np.array([.05, 1.3, 2.5])
    expected = np.mean([(np.interp(x, [0., 1.3, 2.6], curve) - 1 / 2.45)**2 for curve in curves], axis=0)
    np.testing.assert_allclose(one.valuation, x)
    np.testing.assert_allclose(one.mean_squared_error, expected)
    wrong = np.interp(x, [0., 1.3, 2.6], np.mean([(curve - 1 / 2.45)**2 for curve in curves], axis=0))
    assert not np.allclose(expected, wrong)
    seeds = pd.read_csv(destination.with_name('density_weighted_errors_by_seed.csv'))
    assert len(seeds) == 12
    assert np.isclose(seeds.weighted_mse.mean(), reporting.trapezoid(expected, x) / 2.45)
    manifest['configuration']['n_sims'] = 3
    raw.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='Incomplete saved'):
        reporting.export_density_moments(raw, tmp_path / 'incomplete')


@pytest.mark.parametrize('corruption', [None, 'binding', 'missing_seed'])
def test_fixed_interval_diagnostic_requires_every_seed_and_zero_binding(tmp_path, corruption):
    root = tmp_path / 'outputs/runs/example/analysis'
    folder = root / 'paper'
    folder.mkdir(parents=True)
    names = ('hetero_winner', 'placebo_winner', 'placebo_f2_winner')
    rows = pd.concat([pd.DataFrame({'scenario_id': name, 'L': 5000, 'bandwidth_scalar': 1.,
                    'seed': np.arange(1, 10001), 'bid_min': .1, 'bid_max': 1.9, 'bandwidth': .1,
                    'fixed_low': .05, 'fixed_high': 2., 'lower_slack': .15, 'upper_slack': .2})
                      for name in names], ignore_index=True)
    if corruption == 'binding':
        rows.loc[0, ['bid_min', 'bandwidth', 'lower_slack', 'upper_slack']] = [.01, .01, -.03, .11]
    if corruption == 'missing_seed':
        rows = rows.iloc[1:]
    summary = rows.groupby('scenario_id').agg(compared_replications=('seed', 'size'), seed_start=('seed', 'min'),
        seed_end=('seed', 'max'), lower_binding=('lower_slack', lambda x: (x < 0).sum()),
        upper_binding=('upper_slack', lambda x: (x < 0).sum()), minimum_lower_slack=('lower_slack', 'min'),
        minimum_upper_slack=('upper_slack', 'min'))
    rows.to_csv(folder / 'fixed_interval_draws.csv', index=False)
    summary.to_csv(folder / 'fixed_interval_summary.csv')
    manifest = {'configuration': {'fixed_bid_intervals': {name: [.05, 2.] for name in names}}}
    raw = tmp_path / 'outputs/simulation_runtime/raw/runs/example/run_manifest.json'
    raw.parent.mkdir(parents=True)
    raw.write_text(json.dumps(manifest))
    receipt = {**manifest, 'audit_source_sha256': reporting._hash(reporting.__file__), 'method': 'fixture',
               'files': {name: reporting._hash(folder / name) for name in (
                   'fixed_interval_draws.csv', 'fixed_interval_summary.csv')}}
    (folder / 'fixed_interval_audit.json').write_text(json.dumps(receipt))
    checks = reporting._Checks('')
    reporting._fixed_interval_checks(checks, root)
    failed = [row['id'] for row in checks.checks if row['status'] != 'pass']
    assert failed == ([] if corruption is None else ['symmetry.fixed_intervals_nonbinding'])
