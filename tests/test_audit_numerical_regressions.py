"""Independent analytic regressions for the November 2026 implementation audit."""
import numpy as np
import pandas as pd
import pytest

from heterogeneous_auctions.simulation import counterfactuals_from_fit as cf
from heterogeneous_auctions.simulation import scenario_metrics as sm
from heterogeneous_auctions.simulation import simulation_runner as sr
from heterogeneous_auctions.simulation import asymmetric_fpa_bidding as bidding


@pytest.mark.parametrize('a,b', [(0.05, 2.5), (-2.0, -1.0)])
@pytest.mark.parametrize('n1,n2', [(3, 2), (4, 2), (3, 3)])
def test_uniform_pushforward_and_revenue_are_analytic(a, b, n1, n2):
    v = np.linspace(a, b, 101)
    f = np.ones_like(v) / (b-a)
    n = n1+n2
    def beta(x):
        return a+(n-1)/n*(np.asarray(x)-a)
    _, _, G = cf.bid_cdf_from_value_pdf_and_strategy(v, f, beta)
    assert G(a) == pytest.approx(0.0, abs=1e-14)
    np.testing.assert_allclose(G(beta(v)), (v-a)/(b-a), atol=1e-14)
    revenue = cf.expected_fpa_revenue_two_types_from_value_pdfs_and_strategies(v,f,f,beta,beta,n1,n2)
    assert revenue == pytest.approx(a+(b-a)*(n-1)/(n+1), abs=2e-13)


def test_pushforward_retains_flat_strategy_atom_without_smearing():
    v = np.linspace(0.0, 1.0, 101)
    f = 2*v
    def beta(x):
        return np.minimum(np.asarray(x), .5)
    _, _, G = cf.bid_cdf_from_value_pdf_and_strategy(v, f, beta)
    assert G(np.nextafter(.5, -np.inf)) == pytest.approx(.25)
    assert G(.5) == pytest.approx(1.0)
    revenue = cf.expected_fpa_revenue_two_types_from_value_pdfs_and_strategies(v,f,f,beta,beta,3,2)
    assert revenue == pytest.approx(.5-.5**11/11, abs=2e-14)
    def constant(x):
        return np.zeros_like(x)
    assert cf.expected_fpa_revenue_two_types_from_value_pdfs_and_strategies(v,f,f,constant,constant,3,2) == 0


def test_legacy_rejects_nonconvergence_even_with_finite_legal_bids(monkeypatch):
    v = np.linspace(.05,2.5,101)
    f = np.ones_like(v)
    def beta(x):
        return .05 + .8*(np.asarray(x)-.05)
    monkeypatch.setattr(bidding, 'solve_fpa_two_groups', lambda **kw: (beta,beta,{'converged':False}))
    with pytest.raises(RuntimeError, match='did not converge'):
        cf.solve_asym_fpa_from_value_pdf(v,f,f,3,2,solver_max_attempts=1)


def test_legacy_rejects_converged_but_profitable_deviations(monkeypatch):
    v = np.linspace(.05,2.5,101)
    f = np.ones_like(v)
    def beta(x):
        return .05 + .3*(np.asarray(x)-.05)
    monkeypatch.setattr(bidding, 'solve_fpa_two_groups', lambda **kw: (beta,beta,{'converged':True}))
    with pytest.raises(RuntimeError, match='profitable grid deviation'):
        cf.solve_asym_fpa_from_value_pdf(v,f,f,3,2,solver_max_attempts=1)


def test_solver_rates_count_exhausted_failures_but_separate_preparation():
    key = 'rev_fpa_cf_add_t1_hat_normalize'
    rows = pd.DataFrame([
        {key+'_solver_attempted':True,key+'_solver_converged':True,
         'counterfactual_add_type1_normalize_first_attempt_succeeded':True,key+'_status':'ok'},
        {key+'_solver_attempted':True,key+'_solver_converged':False,key+'_status':'failed'},
        {key+'_solver_attempted':False,key+'_solver_converged':False,key+'_status':'failed'},
    ])
    result = sr.build_counterfactual_solver_summary(rows)
    result = result[result.bidder_type.eq('type1')]
    assert len(result) == 2
    assert set(result.attempt_count) == {2}
    assert set(result.success_percentage) == {50.0}
    assert set(result.preparation_failure_count) == {1}


@pytest.mark.parametrize('heterogeneous', [True,False])
@pytest.mark.parametrize('a,b', [(.05,2.5),(-2.,-1.)])
def test_secondary_spa_support_offset_and_numpy_126_api(monkeypatch,heterogeneous,a,b):
    # Exercise compatibility without relying on a locally installed NumPy 1.x.
    monkeypatch.delattr(np,'trapezoid',raising=False)
    v = np.linspace(a,b,10001)
    pdf = np.ones_like(v)/(b-a)
    sim = {'x':v,'curves_by_type':{1:{'mean':pdf},2:{'mean':pdf}},'curves':{'mean':pdf}}
    result = sm._spa_from_recovered_density(sim,is_heterogeneous=heterogeneous,n1=3,n2=2,total_bidders=5)
    assert result == pytest.approx(a+(b-a)*4/6,abs=1e-8)


def test_equilibrium_validator_rejects_positive_mass_ties(monkeypatch):
    from heterogeneous_auctions.simulation.dgp import Heterogeneous_GPV_DGP
    from heterogeneous_auctions.simulation import dgp as dgp_module
    v = np.linspace(.05, 2.5, 101)
    f = np.ones_like(v)
    def tied(**kwargs):
        def beta(x):
            return np.full_like(x, kwargs['vmin'], dtype=float)
        return beta, beta, {'converged': True}
    monkeypatch.setattr(bidding, 'solve_fpa_two_groups', tied)
    primitives = cf.prepare_shared_normalized_primitives(v, f, f)
    with pytest.raises(RuntimeError, match='flat strategy'):
        cf.evaluate_shared_normalized_fpa(primitives,n1=3,n2=2,config={'solver_max_attempts':1})
    with pytest.raises(RuntimeError, match='flat strategy'):
        cf.solve_asym_fpa_from_value_pdf(v,f,f,3,2,solver_max_attempts=1)
    monkeypatch.setattr(dgp_module,'solve_fpa_two_groups',tied)
    with pytest.raises(ValueError,match='flat strategy'):
        Heterogeneous_GPV_DGP(n_grid=80,dist_family1='uniform',dist_family2='uniform')


def test_legacy_orchestration_counts_failed_solves_and_separates_preparation(monkeypatch):
    key = 'rev_fpa_cf_add_t1_hat_normalize'
    def evaluator(estimator, data, config):
        if estimator == 'solver_failure':
            raise cf.FPASolverError('all attempts failed', attempt_count=3)
        if estimator == 'preparation_failure':
            raise ValueError('invalid density')
        return {key: 1.2, 'rev_fpa_cf_add_t1_hat': 1.2,
                'counterfactual_add_type1_normalize_first_attempt_succeeded': True}
    monkeypatch.setattr(sr, 'counterfactual_add_type1', evaluator)
    config = {'counterfactual_targets': ['add_type1'], 'mass_completion_modes': ['normalize']}
    rows = pd.DataFrame([sr._compute_counterfactual_row(name, None, i, config)
                         for i, name in enumerate(('success', 'solver_failure', 'preparation_failure'))])
    assert rows[key + '_solver_attempted'].tolist() == [True, True, False]
    summary = sr.build_counterfactual_solver_summary(rows)
    assert set(summary.attempt_count) == {2}
    assert set(summary.success_percentage) == {50.0}
    assert set(summary.preparation_failure_count) == {1}


def test_legacy_modes_are_isolated_and_keep_normalized_primary(monkeypatch):
    attempted = []
    def evaluator(estimator, data, config):
        mode, = config['mass_completion_modes']
        attempted.append(mode)
        if mode == 'pessimistic':
            raise cf.FPASolverError('failed pessimistic solver', attempt_count=3)
        value = 1.2 if mode == 'normalize' else 1.5
        return {f'rev_fpa_cf_add_t1_hat_{mode}': value, 'rev_fpa_cf_add_t1_hat': value,
                f'counterfactual_add_type1_{mode}_first_attempt_succeeded': True,
                'counterfactual_t1_result': {'revenue': value},
                'counterfactual_t1_results_by_mass': {mode: {'revenue': value}}}
    monkeypatch.setattr(sr, 'counterfactual_add_type1', evaluator)
    row = sr._compute_counterfactual_row(None, None, 1, {
        'counterfactual_targets': ['add_type1'],
        'mass_completion_modes': ['normalize', 'pessimistic', 'optimistic'],
    })
    assert attempted == ['normalize', 'pessimistic', 'optimistic']
    assert row['rev_fpa_cf_add_t1_hat'] == 1.2
    assert row['counterfactual_t1_result']['revenue'] == 1.2
    assert set(row['counterfactual_t1_results_by_mass']) == {'normalize', 'optimistic'}
    assert np.isnan(row['rev_fpa_cf_add_t1_hat_pessimistic'])
    assert row['rev_fpa_cf_add_t1_hat_pessimistic_solver_attempted'] is True
    assert row['rev_fpa_cf_add_t1_hat_optimistic'] == 1.5
