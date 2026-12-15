import json
from itertools import product
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from heterogeneous_auctions.simulation.completion_study import (
    CompletionStudyConfig, expanding_attachments, proper_completion,
    population_references, run_completion_study, plot_completion_study,
)
from heterogeneous_auctions.simulation.counterfactuals_from_fit import (
    expected_spa_revenue_two_types_from_completed_cdfs,
)
from heterogeneous_auctions.simulation.dgp import Heterogeneous_GPV_DGP
from heterogeneous_auctions.simulation.estimators import AbsoluteProductLimitCDF, PrimitiveValueCDF


def primitive(nodes, masses, residual=0, n=1):
    return PrimitiveValueCDF(AbsoluteProductLimitCDF(
        np.asarray(nodes), np.asarray(masses), residual, (0, 1)), n)


def test_completion_is_a_proper_cdf_at_literal_atoms():
    original = primitive([.2, .5, .8], [.25, .5, .25])
    pessimistic = proper_completion(original, mode="pessimistic", support=(0, 1), attachments=(.3, .7))
    optimistic = proper_completion(original, mode="optimistic", support=(0, 1), attachments=(.3, .7))
    probes = np.array([-.1, 0, .3, .5, .7, 1, 1.1])
    assert np.allclose(pessimistic.cdf(probes), [0, .25, .25, .75, 1, 1, 1])
    assert np.allclose(optimistic.cdf(probes), [0, 0, .25, .75, .75, 1, 1])
    assert pessimistic.cdf(.7) == pessimistic.cdf(np.nextafter(.7, np.inf)) == 1
    for cdf in (pessimistic, optimistic):
        assert np.all(np.diff(cdf.cdf(probes)) >= 0)


def test_nested_completion_ranges_and_convergence_for_uniform_population():
    nodes = (np.arange(1000) + .5)/1000
    original = primitive(nodes, np.full(1000, .001))
    previous = (-np.inf, np.inf)
    for ell, u in [(.3, .7), (.1, .9), (.01, .99)]:
        values = []
        for mode in ("pessimistic", "optimistic"):
            completed = proper_completion(original, mode=mode, support=(0, 1), attachments=(ell, u))
            values.append(expected_spa_revenue_two_types_from_completed_cdfs(
                completed, completed, n1=2, n2=3))
        assert previous[0] <= values[0] <= 4/6 <= values[1] <= previous[1]
        previous = values
    assert previous[1]-previous[0] < .001


def test_quantiles_use_finite_primitive_mass_but_completion_keeps_absolute_levels():
    original = primitive([-np.inf, .2, .4, .6, .8, np.inf], [.1, .2, .2, .2, .2, .1])
    config = CompletionStudyConfig(quantile_fraction_at_1000=.05)
    interval, diag = expanding_attachments([original, original], support=(0, 1),
                                          sample_size=1000, config=config)
    assert interval == (.2, .8)
    assert diag["finite_mass_type1"] == pytest.approx(.8)
    assert not diag["attachment_fallback"]
    completed = proper_completion(original, mode="optimistic", support=(0, 1), attachments=interval)
    # The .2 atom is retained; only mass strictly below the attachment moves.
    assert completed.lower_tail_mass == pytest.approx(.1)
    assert completed.upper_tail_mass == pytest.approx(.1)
    assert completed.cdf(.4) == original.cdf(.4)


@pytest.mark.parametrize("mode", ["pessimistic", "optimistic"])
@pytest.mark.parametrize("shift", [0.0, -3.0])
def test_closed_completion_keeps_both_endpoint_atoms_and_matches_enumeration(mode, shift):
    support = (shift, 1.0 + shift)
    ell, u = 0.3 + shift, 0.8 + shift
    atoms = [
        (np.array([-0.2, 0.3, 0.5, 0.8, 1.2]) + shift,
         np.array([0.1, 0.2, 0.25, 0.15, 0.3])),
        (np.array([-0.1, 0.3, 0.6, 0.8, 1.1]) + shift,
         np.array([0.2, 0.1, 0.15, 0.25, 0.3])),
    ]
    completed = []
    relocated_atoms = []
    for nodes, masses in atoms:
        cdf = proper_completion(primitive(nodes, masses), mode=mode,
                                support=support, attachments=(ell, u))
        completed.append(cdf)
        # Independent construction: only strict exterior atoms are moved.
        destinations = nodes.copy()
        destinations[nodes < ell] = support[0] if mode == "pessimistic" else ell
        destinations[nodes > u] = u if mode == "pessimistic" else support[1]
        relocated_atoms.append(list(zip(destinations, masses)))
        probes = np.unique(np.r_[destinations, np.nextafter(destinations, -np.inf), support])
        expected = np.array([masses[destinations <= x].sum() for x in probes])
        np.testing.assert_allclose(cdf.cdf(probes), expected, atol=1e-14)
        assert cdf.lower_tail_mass == pytest.approx(masses[nodes < ell].sum())
        assert cdf.upper_tail_mass == pytest.approx(masses[nodes > u].sum())
        for cutoff in (ell, u):
            jump = cdf.cdf(cutoff) - cdf.cdf(np.nextafter(cutoff, -np.inf))
            assert jump == pytest.approx(masses[destinations == cutoff].sum())
            assert jump >= masses[nodes == cutoff].sum() - 1e-14
            assert cdf.cdf(cutoff) == pytest.approx(cdf.cdf(np.nextafter(cutoff, np.inf)))

    expected_revenue = 0.0
    for outcome in product(*([relocated_atoms[0]] * 3 + [relocated_atoms[1]] * 2)):
        values, probabilities = zip(*outcome)
        expected_revenue += sorted(values)[-2] * np.prod(probabilities)
    actual = expected_spa_revenue_two_types_from_completed_cdfs(*completed, n1=3, n2=2)
    assert actual == pytest.approx(expected_revenue, abs=1e-13)


def test_closed_completion_unchanged_without_cutoff_atoms():
    continuous = SimpleNamespace(cdf=lambda x: np.clip(np.asarray(x), 0, 1), value_nodes=[])
    x = np.array([-0.1, 0, 0.1, 0.3, 0.4, 0.7, 0.8, 1, 1.1])
    for mode, expected in (
        ("pessimistic", [0, .3, .3, .3, .4, 1, 1, 1, 1]),
        ("optimistic", [0, 0, 0, .3, .4, .7, .7, 1, 1]),
        ("normalize", np.clip((x - .3) / .4, 0, 1)),
    ):
        completed = proper_completion(continuous, mode=mode, support=(0, 1), attachments=(.3, .7))
        np.testing.assert_allclose(completed.cdf(x), expected, atol=1e-14)


def test_expanding_quantiles_cover_fixed_interiors_in_consistent_sequence():
    cfg = CompletionStudyConfig()
    endpoints = []
    for size in (100, 10000, 1000000):
        nodes = (np.arange(1000)+.5)/1000
        tail = size ** -.25 / 4
        original = primitive(np.r_[-np.inf, nodes, np.inf],
                             np.r_[tail, np.full(1000, (1-2*tail)/1000), tail])
        interval, diag = expanding_attachments([original, original], support=(0, 1),
                                              sample_size=size, config=cfg)
        assert not diag["attachment_fallback"]
        endpoints.append(interval)
    assert endpoints[-1][0] < .02 and endpoints[-1][1] > .98
    assert endpoints[0][0] > endpoints[-1][0]
    assert endpoints[0][1] < endpoints[-1][1]


def test_no_finite_mass_uses_declared_fallback():
    original = primitive([-np.inf, np.inf], [.5, .5])
    interval, diag = expanding_attachments([original, original], support=(0, 1),
                                          sample_size=100, config=CompletionStudyConfig())
    assert diag["attachment_fallback"]
    assert interval == (.025, .975)


def test_small_paired_study_reanalysis_and_figures(tmp_path):
    dgp = Heterogeneous_GPV_DGP(n_grid=300)
    cfg = CompletionStudyConfig(l_values=(100, 200), n_sims=2, minimum_density_grid=100)
    refs = population_references(dgp, cfg)
    assert refs["pessimistic"] < refs["spa"] < refs["optimistic"]
    assert abs(refs["normalized"]-refs["spa"]) < .01
    summary = run_completion_study(dgp, cfg, tmp_path, n_jobs=1)
    records = pd.read_csv(tmp_path/"counterfactual_estimates.csv")
    assert len(records) == 8 and len(summary) == 16
    assert records.groupby(["L", "seed"]).fpa.nunique().eq(1).all()
    assert records.first_step_grid_size.eq(10000).all()
    before = (tmp_path/"seeds_L100.csv").read_bytes()
    repeated = run_completion_study(dgp, cfg, tmp_path, stage="analyze")
    pd.testing.assert_frame_equal(summary, repeated)
    assert (tmp_path/"seeds_L100.csv").read_bytes() == before
    paths = plot_completion_study(tmp_path)
    assert len(paths) == 4 and all(p.stat().st_size > 1000 for p in paths)
    with pytest.raises(ValueError, match="different configuration"):
        run_completion_study(dgp, CompletionStudyConfig(l_values=(100,), n_sims=3), tmp_path)
