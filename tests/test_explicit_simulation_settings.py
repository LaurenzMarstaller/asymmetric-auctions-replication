"""Sparse paper settings must never expand into a Cartesian experiment."""
import pytest

from heterogeneous_auctions.simulation import scenario_pipeline as pipeline


def test_explicit_pairs_run_once_and_do_not_expand(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline, "scenario_runner", lambda **kw: calls.append(kw) or pipeline._empty_tables())
    plan = {"winner": [(500, 1.0), (2500, 1.0), (2500, 3.0)], "pooled": [(5000, 1.0)]}
    pipeline.scenario_orchestrator(
        scenario_specs={"winner": {}, "pooled": {}}, scenario_settings=plan,
        l_values=[100, 500, 2500, 5000], bandwidth_factors=[.5, 1, 2, 3, 5],
        n_sims=20, seed_start=7, raw_batch_dir=tmp_path, stage="compute",
    )
    assert [(row["scenario_id"], row["L"], row["bandwidth_scalar"]) for row in calls] == [
        ("winner", 500, 1.0), ("winner", 2500, 1.0), ("winner", 2500, 3.0), ("pooled", 5000, 1.0),
    ]
    assert all(row["n_sims"] == 20 and row["seed_start"] == 7 for row in calls)


@pytest.mark.parametrize("pairs", [[], [(0, 1)], [(1.5, 1)], [(100, 0)], [(100, float("nan"))],
                                   [(100, True)], [(True, 1)], [(100, 1), (100, 1.0)], [(100,)]])
def test_entire_plan_is_validated_before_first_fit(tmp_path, monkeypatch, pairs):
    monkeypatch.setattr(pipeline, "scenario_runner", lambda **kw: pytest.fail("Invalid plan started fitting"))
    with pytest.raises(ValueError, match="distinct"):
        pipeline.scenario_orchestrator(
            scenario_specs={"first": {}, "invalid": {}},
            scenario_settings={"first": [(100, 1)], "invalid": pairs},
            l_values=[100], bandwidth_factors=[1], n_sims=2, raw_batch_dir=tmp_path,
        )


def test_explicit_plan_requires_complete_unambiguous_selection(tmp_path):
    common = dict(scenario_specs={"winner": {}}, l_values=[100], bandwidth_factors=[1],
                  n_sims=2, raw_batch_dir=tmp_path)
    with pytest.raises(ValueError, match="exactly the selected"):
        pipeline.scenario_orchestrator(**common, scenario_settings={})
    with pytest.raises(ValueError, match="not both"):
        pipeline.scenario_orchestrator(**common, scenario_settings={"winner": [(100, 1)]},
                                       scenario_l_values={"winner": [500]})
