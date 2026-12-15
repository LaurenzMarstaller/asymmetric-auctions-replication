from notebook_helpers import empirical_notebook
"""Counterfactual notebook checks: reuse fits, preserve atoms, vary only tails."""
from pathlib import Path
from types import SimpleNamespace

import nbformat
import numpy as np
import pandas as pd
import pytest

from heterogeneous_auctions.simulation.estimators import AbsoluteProductLimitCDF, PrimitiveValueCDF
from heterogeneous_auctions.simulation.counterfactuals_from_fit import (
    complete_primitive_cdf,
    expected_spa_revenue_two_types_from_completed_cdfs,
)


from heterogeneous_auctions.simulation.cdf_counterfactuals import (
    complete_cdf_distribution, expected_spa_revenue_from_atoms,
)


def notebook_namespace():
    notebook = nbformat.from_dict(empirical_notebook('analysis'))
    code = {cell.id: cell.source for cell in notebook.cells if cell.cell_type == 'code'}
    # Zero-mass extremes must not determine the attachment range.
    primitive = PrimitiveValueCDF(AbsoluteProductLimitCDF(
        value_nodes=np.array([-np.inf, -99., -1., 1., 99., np.inf]),
        jump_masses=np.array([.1, 0., .4, .4, 0., .1]),
        lower_residual_mass=0., reliable_bounds=(-1., 1.)), n_bidders=1)
    fit = SimpleNamespace(primitive_cdf_by_type={1: primitive, 2: primitive},
                          h_fstar1=1., h_fstar2=2.)
    ns = dict(np=np, pd=pd, CPVS=['336'], fits={('336', 1, 1): fit},
              homogenized={'336': pd.DataFrame({'n1': [1, 1], 'n2': [1, 1], 'bid': [2., 2.]})},
              display=lambda *args: None, complete_primitive_cdf=complete_primitive_cdf,
              spa_exact=expected_spa_revenue_two_types_from_completed_cdfs,
              complete_cdf_distribution=complete_cdf_distribution,
              expected_spa_revenue_from_atoms=expected_spa_revenue_from_atoms)
    exec(code['counterfactual-settings'], ns)
    return code, ns


def test_focal_normalization_and_exact_spa_payments():
    code, ns = notebook_namespace()
    assert ns['value_cdfs']['336'] is ns['fits'][('336', 1, 1)].primitive_cdf_by_type
    exec(code['counterfactual-distributions'], ns)
    assert len(ns['counterfactual_cdfs']) == 8  # Two types x four treatments.
    exec(code['spa'], ns)
    table = ns['payment_table'].xs('336', level='cpv')
    # Independent conditional costs +/-1: E[max of two]=.5; E[median of three]=0.
    assert table.loc[('SPA', '(1,1)'), 'normalize'] == pytest.approx(.5)
    assert table.loc[('SPA + SME', '(2,1)'), 'normalize'] == pytest.approx(0.)
    assert table.loc[('SPA + non-SME', '(1,2)'), 'normalize'] == pytest.approx(0.)
    cdf = ns['counterfactual_cdfs'][('336', 1, 'normalize')].cdf
    assert np.allclose(cdf(np.array([-2., -1., 0., 1., 2.])), [0., .5, .5, 1., 1.])
    assert cdf(-1.) == pytest.approx(.5)
    assert np.isnan(cdf(np.nan))


def test_empirical_ranges_ignore_zero_mass_and_preserve_finite_atoms():
    code, ns = notebook_namespace()
    exec(code['counterfactual-distributions'], ns)
    assert np.allclose(ns['attachment_ranges'][['lower_cost', 'upper_cost']], [[-3, 3]])
    primitive = ns['value_cdfs']['336'][1]
    for mode in ['optimistic', 'pessimistic']:
        completed = ns['counterfactual_cdfs'][('336', 1, mode)]
        assert np.allclose(completed.cdf([-1., 0., 1.]), primitive.cdf([-1., 0., 1.]))
        assert completed.lower_tail_mass == pytest.approx(.1)
        assert completed.upper_tail_mass == pytest.approx(.1)


def test_iqr_support_does_not_use_density_bandwidth():
    code, ns = notebook_namespace()
    ns['fits'][('336', 1, 1)].h_fstar1 = np.nan
    ns['fits'][('336', 1, 1)].h_fstar2 = 1e6
    exec(code['counterfactual-distributions'], ns)
    assert np.allclose(ns['attachment_ranges'][['lower_cost', 'upper_cost']], [[-3, 3]])


def test_iqr_uses_probability_weights_and_keeps_extreme_finite_nodes():
    code, ns = notebook_namespace()
    p = PrimitiveValueCDF(AbsoluteProductLimitCDF(
        value_nodes=np.array([-np.inf, -100., -1., 1., 100., np.inf]),
        jump_masses=np.array([.1, .01, .39, .39, .01, .1]),
        lower_residual_mass=0., reliable_bounds=(-100., 100.)), n_bidders=1)
    ns['value_cdfs']['336'] = {1: p, 2: p}
    exec(code['counterfactual-distributions'], ns)
    bounds = ns['attachment_ranges'].iloc[0]
    assert bounds.cost_iqr == pytest.approx(2.)
    assert (bounds.lower_cost, bounds.upper_cost) == pytest.approx((-102., 102.))
    for mode in ['optimistic', 'pessimistic']:
        completed = ns['counterfactual_cdfs']['336', 1, mode]
        np.testing.assert_allclose(completed.cdf([-100., -1., 1., 100.]), p.cdf([-100., -1., 1., 100.]))


def test_zero_cost_iqr_stops_instead_of_inventing_a_margin():
    code, ns = notebook_namespace()
    p = PrimitiveValueCDF(AbsoluteProductLimitCDF(
        value_nodes=np.array([-np.inf, 0., np.inf]), jump_masses=np.array([.1, .8, .1]),
        lower_residual_mass=0., reliable_bounds=(-1., 1.)), n_bidders=1)
    ns['value_cdfs']['336'] = {1: p, 2: p}
    with pytest.raises(ValueError, match='positive finite cost IQR'):
        exec(code['counterfactual-distributions'], ns)


def test_shared_normalization_includes_exact_boundary_atoms():
    _, ns = notebook_namespace()
    primitive = ns['value_cdfs']['336'][1]
    normalized = complete_primitive_cdf(primitive, completion_mode='normalize',
        support_lower_bound=-3., support_upper_bound=3., interior_lower=-1., interior_upper=1.)
    assert np.allclose(normalized.cdf([-2, -1, 0, 1, 2]), [0, .5, .5, 1, 1])
    assert normalized.cdf(-np.inf) == 0
    assert normalized.cdf(np.inf) == 1
    with pytest.raises(ValueError, match='positive mass'):
        complete_primitive_cdf(primitive, completion_mode='normalize',
            support_lower_bound=-3., support_upper_bound=3., interior_lower=-.5, interior_upper=.5)


@pytest.mark.parametrize('counts', [(1, 1), (2, 1), (1, 2)])
def test_completion_support_sensitivity_equals_outer_atom_probability(counts):
    """Changing an outer endpoint moves only the corresponding order-statistic atom."""
    low_cost = [.10, .20]
    high_cost = [.15, .25]
    primitives = [PrimitiveValueCDF(AbsoluteProductLimitCDF(
        value_nodes=np.array([-np.inf, -1., 1., np.inf]),
        jump_masses=np.array([hi, .3, 1-lo-hi-.3, lo]),
        lower_residual_mass=0., reliable_bounds=(-1., 1.)), n_bidders=1)
        for lo, hi in zip(low_cost, high_cost)]

    def payment(mode, a, b):
        completed = [complete_primitive_cdf(
            g, completion_mode=mode, support_lower_bound=-b, support_upper_bound=-a,
            interior_lower=np.nextafter(-1., -np.inf),
            interior_upper=np.nextafter(1., np.inf)) for g in primitives]
        return -expected_spa_revenue_two_types_from_completed_cdfs(*completed, *counts)

    n1, n2 = counts
    # Enumerate the Bernoulli tail events independently of the notebook formulas.
    from itertools import product
    tails = low_cost[:1]*n1 + low_cost[1:]*n2
    lower_slope = sum(np.prod([q if event else 1-q for q, event in zip(tails, events)])
                      for events in product([0, 1], repeat=n1+n2) if sum(events) >= 2)
    tails = high_cost[:1]*n1 + high_cost[1:]*n2
    upper_slope = sum(np.prod([q if event else 1-q for q, event in zip(tails, events)])
                      for events in product([0, 1], repeat=n1+n2) if sum(events) >= n1+n2-1)
    assert payment('pessimistic', -3, 8)-payment('pessimistic', -3, 3) == pytest.approx(5*upper_slope)
    assert payment('optimistic', -8, 3)-payment('optimistic', -3, 3) == pytest.approx(-5*lower_slope)
    assert payment('optimistic', -3, 8) == pytest.approx(payment('optimistic', -3, 3))
    assert payment('pessimistic', -8, 3) == pytest.approx(payment('pessimistic', -3, 3))



def test_normalization_and_recovered_endpoints_use_same_finite_primitive_atoms():
    code, ns = notebook_namespace()
    primitive = PrimitiveValueCDF(AbsoluteProductLimitCDF(
        value_nodes=np.array([-np.inf, -2., 1., np.inf]),
        jump_masses=np.array([.3, .2, .4, .1]), lower_residual_mass=0.,
        reliable_bounds=(-2., 1.)), n_bidders=2)
    ns['value_cdfs']['336'] = {1: primitive, 2: primitive}
    exec(code['counterfactual-distributions'], ns)
    recovered = ns['counterfactual_cdfs']['336', 1, 'recovered_endpoints']
    normalized = ns['counterfactual_cdfs']['336', 1, 'normalize']
    np.testing.assert_array_equal(recovered.values, [-2., 1.])
    np.testing.assert_allclose(recovered.masses, [np.sqrt(.5), 1 - np.sqrt(.5)])
    finite_mass = np.sqrt(.9) - np.sqrt(.3)
    assert normalized.cdf(-2.) == pytest.approx((np.sqrt(.5) - np.sqrt(.3)) / finite_mass)
    row = ns['endpoints'].iloc[0]
    assert row.low_tail == pytest.approx(1 - np.sqrt(.9))
    assert row.high_tail == pytest.approx(np.sqrt(.3))
    assert recovered.cdf(0.) != pytest.approx(normalized.cdf(0.))
