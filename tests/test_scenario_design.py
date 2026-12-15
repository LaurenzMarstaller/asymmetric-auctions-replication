import numpy as np
import pytest

from heterogeneous_auctions.simulation.scenario_design import (
    DistributionSpec,
    ScenarioSpec,
    build_scenario_design,
)


def _build_design(**kwargs):
    type1 = DistributionSpec("trunc_lognormal", 0.0, 1.0)
    type2 = DistributionSpec("trunc_lognormal", 1.0, 1.0)
    placebo = DistributionSpec("trunc_lognormal", 0.0, 1.0)
    return build_scenario_design(
        scenarios=[
            ScenarioSpec("homo", "homogeneous", type1, n1=5),
            ScenarioSpec("hetero", "two_type", type1, n1=3, n2=2, type2=type2, run_counterfactual=True),
            ScenarioSpec("placebo", "two_type", placebo, n1=3, n2=2, type2=placebo),
        ],
        base_l_values=[100, 250],
        winner_l_multiplier=5,
        kernel="triweight",
        value_min=0.055,
        value_max=2.5,
        grid_size=50,
        bid_grid_min=0.0,
        bid_grid_max=3.0,
        value_grid_min=0.0,
        value_grid_max=2.6,
        **kwargs,
    )


def test_regular_and_placebo_scenarios_coexist_explicitly() -> None:
    design = _build_design()
    assert set(design.scenario_specs) == {
        "homo_all",
        "homo_winner",
        "hetero_all",
        "hetero_winner",
        "placebo_all",
        "placebo_winner",
    }
    assert design.counterfactual_scenario_ids == ["hetero_winner"]
    assert design.scenario_l_values["homo_all"] == [100, 250]
    assert design.scenario_l_values["placebo_winner"] == [500, 1250]


def test_placebo_uses_identical_groups_and_symmetric_equilibrium() -> None:
    design = _build_design()
    dgp = design.scenario_specs["placebo_all"]["dgp"]
    values = np.linspace(dgp.a, dgp.b, 20)
    np.testing.assert_allclose(dgp.dgp1.F(values), dgp.dgp2.F(values))
    np.testing.assert_allclose(dgp.bidOne(values), dgp.bidTwo(values))
    assert design.scenario_specs["placebo_all"]["meta"]["group_distributions_identical"] is True
    assert design.scenario_specs["hetero_all"]["meta"]["group_distributions_identical"] is False


def test_scenario_validation_fails_loudly() -> None:
    distribution = DistributionSpec("trunc_lognormal", 0.0, 1.0)
    with pytest.raises(ValueError, match="type2"):
        ScenarioSpec("bad", "two_type", distribution, n1=3, n2=2)
    with pytest.raises(ValueError, match="Counterfactual"):
        ScenarioSpec("bad_homo", "homogeneous", distribution, n1=5, run_counterfactual=True)


def test_fixed_bid_interval_is_set_before_sampling_and_only_for_two_type_winners() -> None:
    design = _build_design(bid_interior_value_bounds=(0.056, 2.49))
    spec = design.scenario_specs["hetero_winner"]
    low, high = spec["fit_kwargs"]["bid_interior_bounds"]
    dgp = spec["dgp"]
    assert low < high
    for bid in (dgp.bidOne, dgp.bidTwo):
        assert low >= float(bid(0.056))
        assert high <= float(bid(2.49))
    for scenario in ("homo_all", "homo_winner", "hetero_all", "placebo_all"):
        assert "bid_interior_bounds" not in design.scenario_specs[scenario]["fit_kwargs"]
    with pytest.raises(ValueError, match="strictly inside"):
        _build_design(bid_interior_value_bounds=(0.055, 2.49))


def test_separate_spa_scenario_preserves_broad_density_fit_and_sample() -> None:
    broad_bounds = (0.056, 2.49)
    spa_bounds = (0.75, 2.3)
    design = _build_design(
        bid_interior_value_bounds=broad_bounds,
        counterfactual_bid_interior_value_bounds=spa_bounds,
    )
    density = design.scenario_specs["hetero_winner"]
    spa = design.scenario_specs["hetero_winner_spa"]
    assert design.counterfactual_scenario_ids == ["hetero_winner_spa"]
    assert density["counterfactual"] is False
    assert spa["counterfactual"] is True
    assert spa["dgp"] is density["dgp"]
    assert spa["make_estimator"] is density["make_estimator"]
    assert spa["sample_kwargs"] == density["sample_kwargs"]
    assert design.scenario_l_values["hetero_winner_spa"] == design.scenario_l_values["hetero_winner"]
    assert density["meta"]["setting"] == "hetero_winner"
    assert density["meta"]["purpose"] == "density_estimation"
    assert spa["meta"]["setting"] == "hetero_winner_spa"
    assert spa["meta"]["purpose"] == "spa_counterfactual"
    assert spa["meta"]["density_scenario_id"] == "hetero_winner"
    assert "placebo_winner_spa" not in design.scenario_specs

    dgp = density["dgp"]
    for spec, anchors, lower_op, upper_op in (
        (density, broad_bounds, max, min),
        (spa, spa_bounds, min, max),
    ):
        expected = (
            lower_op(float(dgp.bidOne(anchors[0])), float(dgp.bidTwo(anchors[0]))),
            upper_op(float(dgp.bidOne(anchors[1])), float(dgp.bidTwo(anchors[1]))),
        )
        np.testing.assert_allclose(spec["fit_kwargs"]["bid_interior_bounds"], expected)
    assert density["fit_kwargs"] is not spa["fit_kwargs"]
    assert density["fit_kwargs"]["bid_interior_bounds"] != spa["fit_kwargs"]["bid_interior_bounds"]
    for seed in (13, 29):
        np.testing.assert_array_equal(
            density["dgp"].sample(20, 5, seed, **density["sample_kwargs"]),
            spa["dgp"].sample(20, 5, seed, **spa["sample_kwargs"]),
        )


@pytest.mark.parametrize("bounds", [
    (0.055, 2.3), (0.8, 2.5), (0.9, 0.8), (0.8, np.nan), (0.8,), (0.8, 2.3, 2.4),
])
def test_separate_spa_anchors_must_be_ordered_and_strictly_inside_support(bounds) -> None:
    with pytest.raises(ValueError, match="counterfactual_bid_interior_value_bounds.*strictly inside"):
        _build_design(counterfactual_bid_interior_value_bounds=bounds)


def test_omitting_separate_spa_anchors_retains_combined_workflow() -> None:
    design = _build_design(
        bid_interior_value_bounds=(0.056, 2.49),
        counterfactual_bid_interior_value_bounds=None,
    )
    assert design.counterfactual_scenario_ids == ["hetero_winner"]
    assert "hetero_winner_spa" not in design.scenario_specs
