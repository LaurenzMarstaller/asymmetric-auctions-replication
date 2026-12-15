from notebook_helpers import empirical_notebook
import itertools
import numpy as np
import pandas as pd
import pytest

from heterogeneous_auctions.simulation.estimators import (
    GPV_Estimator_Two_Types_Winner_Only as WinnerOnly,
    AbsoluteProductLimitCDF, PrimitiveValueCDF,
)
from heterogeneous_auctions.simulation.counterfactuals_from_fit import (
    complete_primitive_cdf,
    expected_spa_revenue_two_types_from_completed_cdfs as spa_exact,
    expected_spa_revenue_two_types_from_cdfs as spa_grid,
)
from heterogeneous_auctions.simulation.helpers import triweight_kernel
from heterogeneous_auctions.simulation.cdf_counterfactuals import (
    recover_primitive_atoms, complete_cdf_distribution, expected_spa_revenue_from_atoms,
)


def primitive(costs, masses):
    return PrimitiveValueCDF(AbsoluteProductLimitCDF(
        value_nodes=-np.asarray(costs), jump_masses=np.asarray(masses),
        lower_residual_mass=0., reliable_bounds=(-2.,1.)), n_bidders=1)


def complete(p, mode, ell=.15, upper=1., cap=2.):
    return complete_primitive_cdf(p, completion_mode=mode, support_lower_bound=-cap,
        support_upper_bound=0., interior_lower=-upper, interior_upper=-ell)


def cost_cdf(p,x):
    return 1-p.cdf(np.nextafter(-np.asarray(x),-np.inf))


def test_shared_exact_path_matches_paper_subdensity_inverse():
    bids=np.array([.1,.2,.2,.35,.5,.5,.65,.8,.95,1.])
    g=np.array([1,1,2,2,1,2,1,2,1,2])
    h=.15
    fit=WinnerOnly().fit((bids,g),I=5,n1=3,n2=2,h_r=h,
        exact_smoothing=True,v_grid_min=0,v_grid_max=2)
    nodes=fit.b_nodes
    H=(bids[None,:]<=nodes[:,None]).mean(axis=1)
    K=triweight_kernel((nodes[:,None]-bids)/h)
    r1=K[:,g==1].sum(axis=1)/(len(bids)*h*H)
    r2=K[:,g==2].sum(axis=1)/(len(bids)*h*H)
    lo,hi=fit.trim_bid_bounds_by_type[1]
    mask=(nodes>=lo)&(nodes<=hi)
    np.testing.assert_allclose(fit.v1_nodes[mask],(nodes+1/(2/3*r1+r2))[mask])
    np.testing.assert_allclose(fit.v2_nodes[mask],(nodes+1/(r1+.5*r2))[mask])


def test_robust_bandwidth_and_pure_cells_preserve_scale():
    rng=np.random.default_rng(82)
    b=np.r_[rng.uniform(.5,1.5,599),20.]
    options=dict(I=3,n1=3,n2=0,exact_smoothing=True,robust_bandwidth=True,
                 grid_size=301,v_grid_min=-5,v_grid_max=2)
    fit=WinnerOnly().fit((-b,np.ones(len(b))),**options)
    expected=1.06*min(np.std(b,ddof=1),np.subtract(*np.quantile(b,[.75,.25]))/1.349)*len(b)**(-.2)
    assert fit.h_r==pytest.approx(expected)
    assert set(fit.primitive_cdf_by_type)=={1}
    np.testing.assert_array_equal(fit.f2_on_v_grid,0.)
    cdf=fit.product_limit_max_cdf_by_type[1]
    nodes=cdf.value_nodes[np.isfinite(cdf.value_nodes)&(cdf.jump_masses>0)]
    expected_f=1.06*min(np.std(nodes,ddof=1),np.subtract(*np.quantile(nodes,[.75,.25]))/1.349)*len(nodes)**(-.2)
    assert fit.h_fstar1==pytest.approx(expected_f)
    scaled=WinnerOnly().fit((-3*b,np.ones(len(b))),**dict(options,v_grid_min=-15,v_grid_max=6))
    np.testing.assert_allclose(scaled.v1_nodes,3*fit.v1_nodes)
    np.testing.assert_allclose(scaled.f1_on_v_grid,fit.f1_on_v_grid/3,atol=1e-10)
    with pytest.raises(ValueError,match="absent type"):
        WinnerOnly().fit((-b,np.full(len(b),2)),**options)
    with pytest.raises(ValueError,match="integer type counts"):
        WinnerOnly().fit((-b,np.ones(len(b))),**dict(options,n1=2.5))


def test_reflection_keeps_atoms_and_absolute_negative_mass():
    p=primitive([-.4,.2,.5,.8,1.3],[.1,.2,.35,.2,.15])
    np.testing.assert_allclose(cost_cdf(p,[-.4,0,.2,.5,.8,1.3]),[.1,.1,.3,.65,.85,1.])
    opt,pes=complete(p,"optimistic"),complete(p,"pessimistic")
    np.testing.assert_allclose(cost_cdf(opt,[0,.1,.3,.7,1.1]),[.1,.1,.3,.65,1.])
    np.testing.assert_allclose(cost_cdf(pes,[0,.1,.3,.7,1.1]),[0,0,.3,.65,.85])
    assert opt.diagnostics["interior_mass_target"]==pytest.approx(.75)
    assert pes.diagnostics["interior_mass_target"]==pytest.approx(.75)


def test_completed_spa_matches_enumerated_second_lowest_cost():
    p=primitive([-.4,.2,.5,.8,1.3],[.1,.2,.35,.2,.15])
    weights=np.array([.1,.2,.35,.2,.15])
    for mode,costs in [("optimistic",[0,.2,.5,.8,1.]),("pessimistic",[.15,.2,.5,.8,2.])]:
        d=complete(p,mode)
        for n1,n2 in [(1,1),(2,1),(1,2),(2,2)]:
            expected=sum(np.sort(np.asarray(costs)[list(indices)])[1]*np.prod(weights[list(indices)])
                for indices in itertools.product(range(5),repeat=n1+n2))
            assert -spa_exact(d,d,n1,n2)==pytest.approx(expected,abs=1e-12)


def test_completion_entry_extrema_bound_all_convex_tail_completions():
    p1=primitive([-.2,.2,.5,.8,1.3],[.2,.25,.2,.1,.25])
    p2=primitive([-.2,.2,.5,.8,1.3],[.1,.1,.35,.3,.15])
    opt1,pes1=complete(p1,"optimistic"),complete(p1,"pessimistic")
    opt2,pes2=complete(p2,"optimistic"),complete(p2,"pessimistic")
    low=-spa_exact(pes1,opt2,1,2)+spa_exact(pes1,opt2,2,1)
    high=-spa_exact(opt1,pes2,1,2)+spa_exact(opt1,pes2,2,1)
    knots=np.unique(np.r_[opt1.integration_knots,opt2.integration_knots])
    v=(knots[:-1]+knots[1:])/2
    widths=np.diff(knots)
    for t1,t2 in itertools.product(np.linspace(0,1,11),repeat=2):
        F1=1-(t1*opt1.cdf(v)+(1-t1)*pes1.cdf(v))
        F2=1-(t2*opt2.cdf(v)+(1-t2)*pes2.cdf(v))
        A=widths@((F1-F2)*(F1+F2-2*F1*F2))
        assert low-1e-12 <= A <= high+1e-12
    F1,F2=1-pes1.cdf(v),1-opt2.cdf(v)
    assert widths@((F1-F2)*(F1+F2-2*F1*F2))==pytest.approx(low)
    F1,F2=1-opt1.cdf(v),1-pes2.cdf(v)
    assert widths@((F1-F2)*(F1+F2-2*F1*F2))==pytest.approx(high)


def test_normalized_spa_uniform_order_statistics_and_units():
    v=np.linspace(-1,0,10001)
    p=-spa_grid(v,lambda z:z+1,lambda z:z+1,2,3)
    assert p==pytest.approx(2/6,abs=1e-7)
    assert -spa_grid(3*v,lambda z:z/3+1,lambda z:z/3+1,2,3)==pytest.approx(3*p)


def test_direct_mixtures_preserve_tail_mass_and_identical_lot_weights():
    from types import SimpleNamespace
    x = np.array([-.4, .2, .5, .8, 1.3])
    p1 = primitive([-np.inf, .2, .5, np.inf], [.1, .2, .4, .3])
    p2 = primitive([-np.inf, .2, .5, np.inf], [.2, .1, .5, .2])
    fits = {('336', 1, 1): SimpleNamespace(primitive_cdf_by_type={1:p1, 2:p2}),
            ('336', 2, 1): SimpleNamespace(primitive_cdf_by_type={1:p2, 2:p1})}
    scope = dict(np=np, pd=pd, CPVS=['336'], cost_grid=x, fits=fits,
        mixed=pd.DataFrame(dict(cpv=['336','336'],n1=[1,2],n2=[1,1],lots=[100,300])),
        display=lambda *args: None)
    # Exercise the mixture arithmetic without rendering the appended figure.
    source = notebook_cell('direct-aggregation').split('# Plot the direct mixtures:', 1)[0]
    exec(source, scope)
    result = scope['aggregate_cdfs']['336']
    components = scope['cell_cdfs']
    assert set(components) == set(fits)
    for key, component in components.items():
        np.testing.assert_array_equal(component.cost, x)
        assert component.lots.eq(100 if key[1] == 1 else 300).all()
        for j, column in enumerate(['SME', 'non_SME'], 1):
            np.testing.assert_allclose(component[column], cost_cdf(fits[key].primitive_cdf_by_type[j], x))
    np.testing.assert_allclose(result.SME, .25*cost_cdf(p1,x) + .75*cost_cdf(p2,x))
    np.testing.assert_allclose(result.non_SME, .25*cost_cdf(p2,x) + .75*cost_cdf(p1,x))
    assert result.SME.iloc[0] > 0 and result.SME.iloc[-1] < 1
    del fits[('336',2,1)]
    with pytest.raises(ValueError, match='missing mixed-cell fits'):
        exec(source, scope)


def test_homogenization_preserves_composition_effects_and_ignores_winner_label(tmp_path):
    rng = np.random.default_rng(82)
    count = 600
    composition = np.tile(["1_1", "2_1"], count // 2)
    # Project size is strongly correlated with composition. Fixed effects must
    # still recover the within-cell elasticity and preserve the competition effect.
    estimate = np.exp(rng.uniform(7, 11, count) + 2 * (composition == "2_1"))
    later_year, finer_product, other_region = rng.integers(0, 2, size=(3, count))
    project_effect = .7*np.log(estimate) + .2*later_year + .3*finer_product - .1*other_region
    d = pd.DataFrame(
        dict(
            bid_eur=np.exp(project_effect - 0.4 * (composition == "2_1")),
            estimate_eur=estimate,
            composition=composition,
            ID_NOTICE_CAN=np.arange(count).astype(str),
            YEAR=np.where(later_year, "2021", "2020"),
            cpv4=np.where(finer_product, "3361", "3360"),
            cpv3="336",
            TYPE_OF_CONTRACT="U",
            region=np.where(other_region, "PL22", "PL21"),
            CN_DURATION="12",
            group=rng.integers(1, 3, count),
        )
    )
    import json
    from pathlib import Path
    nb = empirical_notebook("analysis")
    code = next("".join(c["source"]) for c in nb["cells"] if c.get("id") == "homogenization")
    scope = dict(np=np, pd=pd, selected=d, CPVS=["336"], display=lambda *x: None)
    exec(compile(code, "homogenization", "exec"), scope)
    adjusted = scope["homogenized"]["336"]
    assert not list(tmp_path.iterdir())
    assert scope["regression_summary"].estimate_elasticity.iloc[0] == pytest.approx(0.7)
    assert not scope["regression_summary"].cross_fitting.any()
    means = adjusted.groupby("composition").bid.mean()
    assert means["2_1"] / means["1_1"] == pytest.approx(np.exp(-0.4))
    # The baseline composition's standardized payment is in euros at the mean
    # project characteristics, with no division by the reference estimate.
    assert means["1_1"] == pytest.approx(np.exp(project_effect.mean()))
    coefficients = scope["regression_coefficients"].set_index("variable").coefficient
    assert "Intercept" not in coefficients.index
    assert coefficients["C(composition)[1_1]"] == pytest.approx(0, abs=1e-10)
    assert coefficients["C(composition)[2_1]"] == pytest.approx(-.4)
    for name, expected in [("C(YEAR)[T.2021]", .2), ("C(cpv4)[T.3361]", .3), ("C(region)[T.PL22]", -.1)]:
        assert coefficients[name] == pytest.approx(expected)
    scope["selected"] = d.assign(group=3 - d.group)
    exec(compile(code, "homogenization", "exec"), scope)
    flipped = scope["homogenized"]["336"]
    np.testing.assert_allclose(adjusted.bid, flipped.bid)
    np.testing.assert_allclose(adjusted.bid * adjusted.project_scale, d.bid_eur)
    # Row order must not change the project adjustment or composition effects.
    scope["selected"] = d.iloc[::-1].reset_index(drop=True)
    exec(compile(code, "homogenization", "exec"), scope)
    reordered = scope["homogenized"]["336"].set_index("ID_NOTICE_CAN").sort_index()
    expected = adjusted.set_index("ID_NOTICE_CAN").sort_index()
    np.testing.assert_allclose(reordered.bid, expected.bid)

def notebook_cell(cell_id):
    import json
    from pathlib import Path
    nb = empirical_notebook("analysis")
    return next("".join(c["source"]) for c in nb["cells"] if c.get("id") == cell_id)

def test_cells_pool_criteria_and_require_only_100_awards(tmp_path):
    d = pd.DataFrame(dict(
        cpv3="336", n1=[1]*100+[0]*100+[2]*99, n2=[1]*100+[2]*100+[0]*99,
        ID_AWARD=np.arange(299), ID_NOTICE_CAN="one notice", group=[1]*100+[2]*100+[1]*99,
        criterion_regime=["L", "M50", "missing"]*99+["L", "L"]))
    scope = dict(pd=pd, np=np, selected=d, display=lambda *args: None)
    exec(compile(notebook_cell("selection"), "selection", "exec"), scope)
    t = scope["support"].set_index(["n1","n2"])
    assert len(t) == 3
    assert t.loc[(1,1), "eligible"]  # one notice and no non-SME wins
    assert t.loc[(0,2), "eligible"]  # pure cell included
    assert not t.loc[(2,0), "eligible"]
    assert not list(tmp_path.iterdir())  # Counting cells requires no filesystem writes.
    assert t.loc[(2,0), "lots"] == 99  # Full inventory includes ineligible cells.
    assert t.loc[(1,1), "sme_wins"] == 100
    assert t.loc[(1,1), "non_sme_wins"] == 0
    assert len(scope["eligible"]) == 2
    assert len(scope["mixed"]) == 1


@pytest.mark.parametrize("quantiles", [(.025,.975), (.05,.95)])
def test_notebook_calls_shared_fit_with_quantile_and_bandwidth_intersection(tmp_path, quantiles):
    rng=np.random.default_rng(728)
    b=rng.uniform(.5,2,100)
    a=pd.DataFrame(dict(bid=b,group=np.ones(100,int),n1=2,n2=0,estimate_eur=1.))
    from scipy.integrate import cumulative_trapezoid
    scope=dict(np=np,pd=pd,WinnerOnly=WinnerOnly,recover_primitive_atoms=recover_primitive_atoms,
        cumulative_trapezoid=cumulative_trapezoid,
        eligible=pd.DataFrame(dict(cpv=["336"],n1=[2],n2=[0])),
        homogenized={"336":a},BID_QUANTILES=quantiles,
        display=lambda *args:None)
    exec(compile(notebook_cell("estimate"),"estimate","exec"),scope)
    exec(compile(notebook_cell("estimate-diagnostics"),"estimate-diagnostics","exec"),scope)
    fit=scope["fits"][("336",2,0)]
    assert isinstance(fit,WinnerOnly)
    assert fit.h_r == pytest.approx(1.06 * np.std(b, ddof=1) * len(b)**(-.2))
    lo,hi=-fit.trim_bid_bounds_by_type[1][1],-fit.trim_bid_bounds_by_type[1][0]
    assert lo>=max(b.min()+fit.h_r,np.quantile(b,quantiles[0]))-1e-12
    assert hi<=min(b.max()-fit.h_r,np.quantile(b,quantiles[1]))+1e-12
    assert hi == pytest.approx(min(b.max()-fit.h_r,np.quantile(b,quantiles[1])))
    assert (b>=hi).sum() < 20  # The removed restriction would reduce this endpoint.
    accounting = scope["mass_accounting"].iloc[0]
    assert accounting.winning_observations == 100
    assert accounting.finite_wins + accounting.unresolved_winning_observations == 100
    assert (accounting.finite_probability + accounting.unresolved_low_cost_probability
            + accounting.unresolved_high_cost_probability) == pytest.approx(1.)
    assert accounting.finite_probability != pytest.approx(accounting.finite_wins / 100)
    assert scope["cell_estimates"].L.iloc[0]==100
    assert set(fit.primitive_cdf_by_type)=={1}
    cdf=fit.product_limit_max_cdf_by_type[1]
    assert cdf.total_jump_mass+cdf.lower_residual_mass==pytest.approx(1)
    # A nonfinite inversion inside the admitted region must stop the main analysis.
    # It is not the same as the deliberately unresolved mass outside that region.
    blo,bhi=fit.trim_bid_bounds_by_type[1]
    interior=np.flatnonzero((fit.b_nodes>=blo)&(fit.b_nodes<=bhi))
    fit.v1_nodes[interior[len(interior)//2]]=np.inf
    with pytest.raises(ValueError,match="Undefined inverse inside retained region"):
        exec(compile(notebook_cell("estimate-diagnostics"),"estimate-diagnostics","exec"),scope)


def test_origin_change_shifts_costs_support_and_payments_together():
    rng=np.random.default_rng(85)
    b=rng.uniform(.5,2,400)
    g=rng.integers(1,3,400)
    offset=2.7
    options=dict(I=3,n1=2,n2=1,exact_smoothing=True,robust_bandwidth=True,v_grid_min=-10,v_grid_max=10)
    first=WinnerOnly().fit((-b,g),bid_interior_bounds=tuple(np.quantile(-b,[.025,.975])),**options)
    moved=WinnerOnly().fit((-(b+offset),g),bid_interior_bounds=tuple(np.quantile(-b,[.025,.975])-offset),**options)
    for j in [1,2]:
        np.testing.assert_allclose(getattr(moved,f'v{j}_nodes'),getattr(first,f'v{j}_nodes')-offset)
    for mode in ['optimistic','pessimistic']:
        old=[complete_primitive_cdf(first.primitive_cdf_by_type[j],completion_mode=mode,
             support_lower_bound=-5.,support_upper_bound=5.,interior_lower=-1.,interior_upper=-.1) for j in [1,2]]
        new=[complete_primitive_cdf(moved.primitive_cdf_by_type[j],completion_mode=mode,
             support_lower_bound=-5.-offset,support_upper_bound=5.-offset,
             interior_lower=-1.-offset,interior_upper=-.1-offset) for j in [1,2]]
        for counts in [(1,1),(2,1),(1,2)]:
            before=-spa_exact(*old,*counts)
            after=-spa_exact(*new,*counts)
            assert after==pytest.approx(before+offset)
            # Restoring the correspondingly shifted project component gives identical euros.
            assert 100*after+(900-100*offset)==pytest.approx(100*before+900)


def test_stronger_quantile_trimming_preserves_inversion_on_common_bids():
    rng=np.random.default_rng(881)
    b=rng.lognormal(0,.35,600)
    g=rng.integers(1,3,len(b))
    fits=[WinnerOnly().fit((-b,g),I=2,n1=1,n2=1,
        bid_interior_bounds=tuple(np.quantile(-b,[q,1-q])),
        robust_bandwidth=True,exact_smoothing=True,grid_size=301,
        v_grid_min=-5,v_grid_max=2) for q in [.025,.05]]
    first,tighter=fits
    assert first.h_r==pytest.approx(tighter.h_r)
    np.testing.assert_array_equal(first.b_nodes,tighter.b_nodes)
    for j in [1,2]:
        v,w=[getattr(f,f"v{j}_nodes") for f in fits]
        common=np.isfinite(v)&np.isfinite(w)
        assert common.any()
        assert np.isfinite(w).sum() <= np.isfinite(v).sum()
        np.testing.assert_allclose(v[common],w[common],atol=1e-12)


def test_completion_rejects_absence_of_finite_positive_mass():
    from types import SimpleNamespace
    p = primitive([-np.inf, 0., np.inf], [.4, 0., .6])
    scope = dict(np=np, pd=pd, CPVS=['336'], value_cdfs={'336':{1:p, 2:p}},
                 fits={('336',1,1):SimpleNamespace(h_fstar1=1.,h_fstar2=1.)})
    with pytest.raises(ValueError, match='No finite support'):
        exec(notebook_cell('counterfactual-distributions'), scope)


def test_counterfactual_table_uses_fixed_observed_fpa_denominator():
    from types import SimpleNamespace
    p = primitive([-np.inf, -1., 1., np.inf], [.1,.4,.4,.1])
    fit = SimpleNamespace(primitive_cdf_by_type={1:p,2:p},h_fstar1=1.,h_fstar2=1.)
    scope = dict(np=np,pd=pd,CPVS=['336','331'],
        fits={(cpv,1,1):fit for cpv in ['336','331']},
        failed_cells=pd.DataFrame([dict(cpv='331',n1=2,n2=0)]),
        homogenized={cpv:pd.DataFrame(dict(bid=[baseline],n1=[1],n2=[1]))
                     for cpv,baseline in [('336',2.),('331',4.)]},
        complete_primitive_cdf=complete_primitive_cdf,spa_exact=spa_exact,
        complete_cdf_distribution=complete_cdf_distribution,
        expected_spa_revenue_from_atoms=expected_spa_revenue_from_atoms,display=lambda *args:None)
    for name in ['counterfactual-settings','counterfactual-distributions','spa']:
        exec(notebook_cell(name),scope)
    levels, changes = scope['payment_table'], scope['payment_changes']
    for cpv, baseline in [('336',2.),('331',4.)]:
        key=(cpv,'SPA','(1,1)')
        assert levels.loc[key,'baseline_fpa'] == baseline
        assert levels.loc[key,'normalize'] == pytest.approx(.5)
        assert changes.loc[key,'normalize'] == pytest.approx(100*(.5/baseline-1))
        np.testing.assert_allclose(changes.loc[(cpv,'FPA (observed)','(1,1)')],0.)


def test_normalization_conditions_individual_cdf_after_type_root():
    p = PrimitiveValueCDF(AbsoluteProductLimitCDF(
        value_nodes=np.array([-np.inf,-1.,1.,np.inf]),
        jump_masses=np.array([.1,.4,.4,.1]), lower_residual_mass=0.,
        reliable_bounds=(-1.,1.)), n_bidders=2)
    normalized = complete_primitive_cdf(p, completion_mode='normalize',
        support_lower_bound=-3.,support_upper_bound=3.,interior_lower=-1.,interior_upper=1.)
    expected=(np.sqrt(.5)-np.sqrt(.1))/(np.sqrt(.9)-np.sqrt(.1))
    assert normalized.cdf(-1.) == pytest.approx(expected)
    assert normalized.cdf(-1.) != pytest.approx(.5)  # Not normalized maximum-CDF masses.
    assert normalized.cdf(1.) == pytest.approx(1.)


def test_single_fit_reports_failure_without_changing_eligibility():
    b = np.r_[np.linspace(1, 2, 99), 1e12]
    a = pd.DataFrame(dict(bid=b, group=1, n1=2, n2=0, estimate_eur=1.))
    eligible = pd.DataFrame(dict(cpv=["336"], n1=[2], n2=[0]))
    scope = dict(np=np, pd=pd, WinnerOnly=WinnerOnly,
                 recover_primitive_atoms=recover_primitive_atoms, eligible=eligible,
                 homogenized={"336": a}, BID_QUANTILES=(.025,.975),
                 display=lambda *args: None)
    exec(compile(notebook_cell("estimate"), "estimate", "exec"), scope)
    assert scope["fits"] == {}
    assert len(scope["failed_cells"]) == 1
    assert "empty" in scope["failed_cells"].reason.iloc[0]
    interval = scope["payment_intervals"].iloc[0]
    assert interval.retained_low > interval.retained_high
    assert interval.bandwidth == pytest.approx(1.06 * b.std(ddof=1) * len(b)**(-.2))
    assert interval.lots == len(b)
    pd.testing.assert_frame_equal(scope["eligible"], eligible)


def test_requested_cost_grid_does_not_clip_recovered_costs():
    rng = np.random.default_rng(240)
    a = pd.DataFrame(dict(bid=rng.uniform(30_000, 120_000, 200), group=1,
                          n1=2, n2=0, estimate_eur=50_000.))
    scope = dict(np=np, pd=pd, WinnerOnly=WinnerOnly, recover_primitive_atoms=recover_primitive_atoms,
                 eligible=pd.DataFrame(dict(cpv=["336"], n1=[2], n2=[0])),
                 homogenized={"336": a}, BID_QUANTILES=(.025, .975),
                 display=lambda *args: None)
    calls = []
    class CountedEstimator(WinnerOnly):
        def fit(self, *args, **kwargs):
            calls.append(1)
            return super().fit(*args, **kwargs)
    scope["WinnerOnly"] = CountedEstimator
    exec(compile(notebook_cell("estimate"), "estimate", "exec"), scope)
    assert "raw_curves" not in scope and "cell_estimates" not in scope
    exec(compile(notebook_cell("estimate-diagnostics"), "estimate-diagnostics", "exec"), scope)
    assert len(calls) == 1
    grid = scope["cost_grid"]
    np.testing.assert_array_equal(grid, np.linspace(-200_000, 20_000, 22_001))
    after = scope["fits"][("336", 2, 0)]
    np.testing.assert_array_equal(scope["value_grid"], -grid[::-1])
    np.testing.assert_allclose(after.v_grid, scope["value_grid"])
    assert scope["value_grid"][0] < 0 < scope["value_grid"][-1]
    finite_costs = -after.v1_nodes[np.isfinite(after.v1_nodes)]
    assert finite_costs.max() > grid[-1]
    assert scope["cell_estimates"].outside_grid_wins.iloc[0] > 0
    assert after.primitive_cdf_by_type[1].cdf(-grid[-1]) > 0


def test_estimation_is_separate_from_focal_completion_assumptions():
    import ast
    tree=ast.parse(notebook_cell('estimate'))
    forbidden={'support_caps','cost_support','interior_bounds','TAIL_WIDTHS','counterfactual_cdfs'}
    assert not any(isinstance(node,ast.Name) and node.id in forbidden for node in ast.walk(tree))
    selected_cdfs={1:object(),2:object()}
    from types import SimpleNamespace
    scope=dict(CPVS=['336'],fits={('336',1,1):SimpleNamespace(primitive_cdf_by_type=selected_cdfs)})
    exec(notebook_cell('counterfactual-settings'),scope)
    assert scope['value_cdfs']['336'] is selected_cdfs
