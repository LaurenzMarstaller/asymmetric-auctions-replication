from notebook_helpers import empirical_notebook
"""The notebook exports current results and identifies the exact input/source."""

import hashlib
from itertools import product
import json
from pathlib import Path
import urllib.request
import zipfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from heterogeneous_auctions.simulation.cdf_counterfactuals import (
    complete_cdf_distribution, expected_spa_revenue_from_atoms, recover_primitive_atoms,
)
from heterogeneous_auctions.simulation.counterfactuals_from_fit import (
    complete_primitive_cdf, expected_spa_revenue_two_types_from_completed_cdfs,
)
from heterogeneous_auctions.simulation.estimators import AbsoluteProductLimitCDF, PrimitiveValueCDF


ROOT = Path(__file__).parents[1]
ANALYSIS_FIGURES = ("cell_cdfs.png", "aggregate_cdfs.png", "completion_iqr_sensitivity.png")
EXPLORATION_FIGURES = (
    "reporting_shares.png", "cpv_coverage.png", "total_bid_distribution.png",
    "poland_sample_selection.png", "composition_cells.png",
)
EXPLORATION_TABLES = (
    'countries.csv', 'country_year.csv', 'country_cpv.csv', 'completeness.csv', 'source_counts.csv',
    'reported_outcomes.csv', 'poland_overview.csv', 'polish_cpv_distribution.csv',
    'total_bid_source_audit.csv', 'total_bid_distribution_zero_or_missing.csv', 'total_bid_coverage.csv',
    'total_bid_distribution.csv', 'selection_flow.csv', 'pre_cell_sample_counts.csv',
    'paper_reporting_counts.json', 'manuscript_numbers.json',
)


def code_cells(name):
    notebook = empirical_notebook(name)
    return {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]
            if cell["cell_type"] == "code"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_catalog(root, archives):
    path = root / 'empirical/data-sources.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'archives': [dict(filename=name, bytes=len(payload),
                    sha256=hashlib.sha256(payload).hexdigest()) for name, payload in archives.items()]}))


def test_direct_notebook_download_rejects_changed_public_input(tmp_path):
    archive = tmp_path / 'ted-contract-award-notices-2015.zip'
    archive.write_bytes(b'changed source')
    write_catalog(tmp_path, {archive.name: b'original documented source'})
    scope = dict(PERIODS=['2015'], DATA=tmp_path, ROOT=tmp_path, json=json,
                 urllib=urllib, file_sha256=digest)
    with pytest.raises(ValueError, match='differs from data-sources.json'):
        exec(code_cells('exploration')['download'], scope)


def test_download_reuses_existing_raw_archive_without_network(tmp_path, monkeypatch):
    archive = tmp_path / "ted-contract-award-notices-2015.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("awards.csv", "ID_AWARD\n1\n")

    def unexpected_download(*args, **kwargs):
        raise AssertionError("Existing raw archive must not be downloaded again")

    monkeypatch.setattr(urllib.request, "urlopen", unexpected_download)
    write_catalog(tmp_path, {archive.name: archive.read_bytes()})
    scope = dict(PERIODS=["2015"], DATA=tmp_path, ROOT=tmp_path, json=json,
                 urllib=urllib, file_sha256=digest)
    exec(code_cells("exploration")["download"], scope)
    assert scope["award_paths"] == [archive]
    assert scope["archive_provenance"][0]["sha256"] == digest(archive)


def test_download_requests_only_award_csv_archives(tmp_path, monkeypatch):
    import io
    import shutil

    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        archive.writestr("awards.csv", "ID_AWARD\n1\n")
    calls = []

    def download(url, **kwargs):
        calls.append(url)
        return io.BytesIO(payload.getvalue())

    monkeypatch.setattr(urllib.request, "urlopen", download)
    write_catalog(tmp_path, {f"ted-contract-award-notices-{period}.zip": payload.getvalue()
                             for period in ("2015", "2018-2023")})
    scope = dict(PERIODS=["2015", "2018-2023"], DATA=tmp_path, ROOT=tmp_path, json=json,
                 urllib=urllib, shutil=shutil, zipfile=zipfile, file_sha256=digest)
    exec(code_cells("exploration")["download"], scope)
    assert calls == [
        f"https://data.europa.eu/api/hub/store/data/ted-contract-award-notices-{period}.zip"
        for period in scope["PERIODS"]
    ]
    catalog = json.loads((ROOT / "empirical/data-sources.json").read_text())
    assert set(catalog) == {"description", "archives"}
    assert all(source["filename"].startswith("ted-contract-award-notices-")
               for source in catalog["archives"])


@pytest.fixture
def export_scope(tmp_path):
    empirical = tmp_path / "empirical"
    data, output = empirical / "data", empirical / "output"
    data.mkdir(parents=True)
    output.mkdir()
    for filename in ANALYSIS_FIGURES:
        (output / filename).write_bytes(b"figure bytes: " + filename.encode())
    source = empirical / "empirical.ipynb"
    source.write_text("source at start of execution")
    sample = data / "competitive_frame.csv.gz"
    sample.write_bytes(b"prepared sample bytes")
    frame = pd.DataFrame({"value": [1.125, 2.25]})
    primitive = PrimitiveValueCDF(AbsoluteProductLimitCDF(
        value_nodes=np.array([-np.inf, -99., -1., 1., 99., np.inf]),
        jump_masses=np.array([.03, 0., .3, .5, 0., .15]),
        lower_residual_mass=.02, reliable_bounds=(-1., 1.)), n_bidders=1)
    sensitivity = pd.DataFrame({"cpv": ["336"], "scenario": ["SPA"], "k": [1.0],
                                "optimistic_pct": [-20.0]}).set_index(["cpv", "scenario", "k"])
    scope = dict(ROOT=tmp_path, EMPIRICAL=empirical, SAMPLE_DIR=data, OUT=output, FIG=output,
                 source_paths=[source], analysis_source_sha256={str(source.relative_to(tmp_path)): digest(source)},
                 sample_input_sha256=digest(sample), file_sha256=digest, source_sha256=digest, notebook_source_sha256=digest, json=json,
                 version=lambda name: "test-version", frame=frame, CPVS=["336", "331"],
                 BID_QUANTILES=(.025, .975), cost_grid=np.array([-200., 20.]),
                 MODES=("normalize", "recovered_endpoints", "optimistic", "pessimistic"),
                 scenarios=[("SPA", 1, 1)], iqr_sensitivity=sensitivity,
                 aggregate_cdfs={"336": frame, "331": frame}, np=np, pd=pd,
                 recover_primitive_atoms=recover_primitive_atoms,
                 value_cdfs={cpv: {1: primitive, 2: primitive} for cpv in ("336", "331")},
                 homogenized={cpv: pd.DataFrame({"n1": [1, 1, 1, 2], "n2": [1, 1, 1, 1],
                                                 "bid": [2., 3., 7., 999.]}) for cpv in ("336", "331")})
    for variable in ["sample_counts", "support", "regression_summary", "regression_coefficients",
                     "failed_cells", "payment_intervals", "criterion_counts", "cell_estimates",
                     "mass_accounting", "endpoints", "attachment_ranges",
                     "payment_table", "payment_changes", "aggregation_weights"]:
        scope[variable] = frame.copy()
    scope["cell_cdfs"] = {("331", 1, 1): frame, ("336", 1, 1): frame}
    (output / "exploration_manifest.json").write_text(json.dumps({"sample": {"sha256": digest(sample)}}))
    return scope


def test_export_overwrites_old_results_with_current_tables_and_provenance(export_scope):
    scope = export_scope
    target = scope["OUT"] / "current_counterfactual_changes.csv"
    target.write_text("old,unrelated\n0,999\n")
    exec(code_cells("analysis")["export-results"], scope)
    result = pd.read_csv(target)
    np.testing.assert_array_equal(result.value, scope["payment_changes"].value)
    manifest = json.loads((scope["OUT"] / "analysis_manifest.json").read_text())
    assert len(manifest["tables"]) == 20
    assert manifest["tables"]["current_mixed_cell_cdfs.csv"]["rows"] == 4
    assert {"current_payment_intervals.csv", "current_criterion_counts.csv"} <= manifest["tables"].keys()
    assert manifest["parameters"]["minimum_upper_risk_set"] is None
    assert manifest["sample"]["sha256"] == scope["sample_input_sha256"]
    assert manifest["source_sha256"] == scope["analysis_source_sha256"]
    assert set(manifest["figures"]) == set(ANALYSIS_FIGURES)
    for filename, record in manifest["figures"].items():
        assert record["sha256"] == digest(scope["FIG"] / filename)
    for filename, record in manifest["tables"].items():
        assert record["sha256"] == digest(scope["OUT"] / filename)
        assert record["rows"] == len(pd.read_csv(scope["OUT"] / filename))


def test_focal_exports_preserve_root_atoms_tails_and_only_aggregate_payment_totals(export_scope):
    scope = export_scope
    exec(code_cells("analysis")["export-results"], scope)
    atoms = pd.read_csv(scope["OUT"] / "current_focal_primitive_atoms.csv", float_precision="round_trip")
    assert list(atoms) == ["cpv", "n1", "n2", "type", "atom_kind", "cost", "probability"]
    assert set(zip(atoms.cpv, atoms.type)) == {(336, 1), (336, 2), (331, 1), (331, 2)}
    for _, law in atoms.groupby(["cpv", "type"]):
        np.testing.assert_array_equal(law.cost, [-np.inf, -1., 1., np.inf])
        np.testing.assert_allclose(law.probability, [.15, .5, .3, .05], rtol=0, atol=1e-15)
        assert law.atom_kind.tolist() == ["low_cost_tail", "finite", "finite", "high_cost_tail"]
        assert law.probability.sum() == pytest.approx(1.)
    totals = pd.read_csv(scope["OUT"] / "current_focal_payment_totals.csv")
    assert list(totals) == ["cpv", "n1", "n2", "observation_count", "homogenized_payment_sum",
                            "homogenized_payment_mean"]
    np.testing.assert_array_equal(totals.observation_count, [3, 3])
    np.testing.assert_array_equal(totals.homogenized_payment_sum, [12., 12.])
    np.testing.assert_array_equal(totals.homogenized_payment_mean, [4., 4.])


def test_exported_laws_allow_independent_iqr_and_all_spa_payments_without_raw_rows(export_scope):
    scope = export_scope
    scope.update(display=lambda *args: None, complete_primitive_cdf=complete_primitive_cdf,
                 spa_exact=expected_spa_revenue_two_types_from_completed_cdfs,
                 complete_cdf_distribution=complete_cdf_distribution,
                 expected_spa_revenue_from_atoms=expected_spa_revenue_from_atoms)
    cells = code_cells("analysis")
    for cell in ("counterfactual-distributions", "spa", "export-results"):
        exec(cells[cell], scope)
    atoms = pd.read_csv(scope["OUT"] / "current_focal_primitive_atoms.csv", float_precision="round_trip")
    table = pd.read_csv(scope["OUT"] / "current_counterfactual_payments.csv", float_precision="round_trip")
    ranges = pd.read_csv(scope["OUT"] / "current_attachment_ranges.csv", float_precision="round_trip")
    for cpv in (336, 331):
        laws = [atoms.loc[atoms.cpv.eq(cpv) & atoms.type.eq(kind)] for kind in (1, 2)]
        finite = [law.loc[np.isfinite(law.cost)] for law in laws]
        grid = np.unique(np.concatenate([law.cost.to_numpy() for law in finite]))
        mixture = sum(np.array([law.loc[law.cost.le(x), "probability"].sum() for x in grid])
                      / law.probability.sum() / 2 for law in finite)
        q25, q75 = grid[np.searchsorted(mixture, [.25, .75])]
        iqr = q75 - q25
        assert iqr == pytest.approx(ranges.loc[ranges.cpv.eq(cpv), "cost_iqr"].item())
        a, b = grid[0] - iqr, grid[-1] + iqr
        for mode in scope["MODES"]:
            completed = []
            for law, interior in zip(laws, finite):
                costs, probabilities = law.cost.to_numpy().copy(), law.probability.to_numpy().copy()
                ell, upper = interior.cost.min(), interior.cost.max()
                if mode == "normalize":
                    probabilities = probabilities[np.isfinite(costs)]
                    probabilities /= probabilities.sum()
                    costs = costs[np.isfinite(costs)]
                else:
                    low, high = {"recovered_endpoints": (ell, upper),
                                 "optimistic": (a, np.nextafter(upper, np.inf)),
                                 "pessimistic": (np.nextafter(ell, -np.inf), b)}[mode]
                    costs[np.isneginf(costs)], costs[np.isposinf(costs)] = low, high
                completed.append((costs, probabilities))
            for scenario, n1, n2 in scope["scenarios"]:
                bidders = [completed[0]] * n1 + [completed[1]] * n2
                expected = 0.
                for indices in product(*(range(len(costs)) for costs, _ in bidders)):
                    outcome = sorted(costs[index] for (costs, _), index in zip(bidders, indices))[1]
                    probability = np.prod([probs[index] for (_, probs), index in zip(bidders, indices)])
                    expected += outcome * probability
                reported = table.loc[table.cpv.eq(cpv) & table.scenario.eq(scenario), mode].item()
                assert expected == pytest.approx(reported, abs=1e-13)


@pytest.mark.parametrize("changed", ["source", "sample", "preparation"])
def test_export_refuses_changed_inputs_or_sources_before_writing_tables(export_scope, changed):
    scope = export_scope
    if changed == "source":
        scope["source_paths"][0].write_text("changed implementation")
    elif changed == "sample":
        (scope["SAMPLE_DIR"] / "competitive_frame.csv.gz").write_bytes(b"different sample")
    else:
        (scope["OUT"] / "exploration_manifest.json").write_text(json.dumps({"sample": {"sha256": "wrong"}}))
    with pytest.raises(ValueError, match="changed during|differs from"):
        exec(code_cells("analysis")["export-results"], scope)
    assert not list(scope["OUT"].glob("current_*.csv"))
    assert not (scope["OUT"] / "analysis_manifest.json").exists()


@pytest.fixture
def exploration_export_scope(tmp_path):
    empirical = tmp_path / "empirical"
    data, output = empirical / "data", empirical / "output"
    data.mkdir(parents=True)
    output.mkdir()
    for filename in EXPLORATION_FIGURES:
        (output / filename).write_bytes(b"exploration figure bytes: " + filename.encode())
    for filename in EXPLORATION_TABLES:
        (output / filename).write_bytes(b'exploration numerical output: ' + filename.encode())
    source = empirical / "empirical.ipynb"
    source.write_text("source at start of exploration")
    sample = data / "competitive_frame.csv.gz"
    sample.write_bytes(b"fresh exploration sample")
    frame = pd.DataFrame({"value": [1.125, 2.25]})
    return dict(
        ROOT=tmp_path, EMPIRICAL=empirical, DATA=data, OUT=output, FIG=output,
        exploration_source_sha256=digest(source), file_sha256=digest, source_sha256=digest, notebook_source_sha256=digest, json=json,
        source_counts={"rows": 2}, overview=frame, poland_overview=frame,
        selection_flow=frame, paper_selection={}, paper_sample=frame, paper_counts={},
        archive_provenance=[], PERIODS=["2015"], CPVS=["336", "331"], COLUMNS=["value"],
        sample_path=sample, frame=frame, derived_workspace=SimpleNamespace(cleanup=lambda: None),
    )


def test_exploration_export_records_actual_figure_hashes(exploration_export_scope):
    scope = exploration_export_scope
    # Hash the current bytes, including a figure replaced during this execution.
    (scope["FIG"] / "reporting_shares.png").write_bytes(b"current reporting figure")
    exec(code_cells("exploration")["export"], scope)
    manifest = json.loads((scope["OUT"] / "exploration_manifest.json").read_text())
    assert set(manifest["figures"]) == set(EXPLORATION_FIGURES)
    for filename, record in manifest["figures"].items():
        assert record["sha256"] == digest(scope["FIG"] / filename)
    assert manifest["sample"]["sha256"] == digest(scope["sample_path"])
    assert set(manifest['tables']) == set(EXPLORATION_TABLES)
    for filename, record in manifest['tables'].items():
        assert record['sha256'] == digest(scope['OUT'] / filename)


@pytest.mark.parametrize("notebook,cell_id,fixture_name,figure", [
    ("analysis", "export-results", "export_scope", "aggregate_cdfs.png"),
    ("exploration", "export", "exploration_export_scope", "composition_cells.png"),
])
def test_export_requires_all_expected_figures(request, notebook, cell_id, fixture_name, figure):
    scope = request.getfixturevalue(fixture_name)
    (scope["FIG"] / figure).unlink()
    with pytest.raises(FileNotFoundError):
        exec(code_cells(notebook)[cell_id], scope)
    assert not (scope["OUT"] / f"{notebook}_manifest.json").exists()
