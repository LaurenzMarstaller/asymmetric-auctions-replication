import numpy as np

from heterogeneous_auctions.simulation.dgp import Heterogeneous_GPV_DGP
from heterogeneous_auctions.simulation.estimators import GPV_Estimator_Two_Types


def test_heterogeneous_winner_only_trim_bounds_are_finite_for_notebook_setup() -> None:
    n1, n2 = 3, 2
    grid_size = 1000
    dgp = Heterogeneous_GPV_DGP(
        mu1=0.0,
        sigma1=1.0,
        mu2=1.0,
        sigma2=1.0,
        a=0.055,
        b=2.5,
        n1=n1,
        n2=n2,
        n_grid=grid_size,
        dist_family1="trunc_lognormal",
        dist_family2="trunc_lognormal",
    )
    estimator = GPV_Estimator_Two_Types(kernel="triweight")
    estimator.fit(
        dgp.sample(L=500, I=n1 + n2, seed=1, winner_only=True),
        n1 + n2,
        n1=n1,
        n2=n2,
        b_grid_min=0.0,
        b_grid_max=3.0,
        v_grid_min=0.0,
        v_grid_max=2.6,
        grid_size=grid_size,
        winner_only=True,
    )

    raw_bounds = estimator.trim_pseudo_bounds_by_type
    padded_bounds = estimator.trim_pseudo_bounds_padded_by_type

    assert raw_bounds is not None
    assert padded_bounds is not None

    for type_id in (1, 2):
        raw_low, raw_high = raw_bounds[type_id]
        padded_low, padded_high = padded_bounds[type_id]
        assert np.isfinite(raw_low)
        assert np.isfinite(raw_high)
        assert raw_low < raw_high
        assert np.isfinite(padded_low)
        assert np.isfinite(padded_high)
        assert padded_low < padded_high
