import numpy as np
import pytest

from heterogeneous_auctions.simulation.dgp import GPV_DGP, Heterogeneous_GPV_DGP


def test_dgp_defaults_use_maintained_value_support() -> None:
    homogeneous = GPV_DGP()
    heterogeneous = Heterogeneous_GPV_DGP(
        n_grid=50,
        symmetric_equilibrium=True,
        mu2=0.0,
    )

    assert (homogeneous.a, homogeneous.b) == (0.05, 2.5)
    assert (heterogeneous.a, heterogeneous.b) == (0.05, 2.5)


def test_two_group_dgp_uses_common_strategy_for_identical_distributions() -> None:
    dgp = Heterogeneous_GPV_DGP(
        mu1=0.0,
        sigma1=1.0,
        mu2=0.0,
        sigma2=1.0,
        a=0.055,
        b=2.5,
        n1=3,
        n2=2,
        n_grid=100,
        symmetric_equilibrium=True,
    )
    values = np.linspace(dgp.a, dgp.b, 20)

    assert np.allclose(dgp.dgp1.F(values), dgp.dgp2.F(values))
    assert np.allclose(dgp.dgp1.pdf(values), dgp.dgp2.pdf(values))
    assert np.allclose(dgp.bidOne(values), dgp.bidTwo(values))
    assert np.all(np.isfinite(dgp.bidOne(values)))
    assert np.isfinite(dgp.bbar)


def test_symmetric_equilibrium_rejects_different_distributions() -> None:
    with pytest.raises(ValueError, match="identical group value distributions"):
        Heterogeneous_GPV_DGP(
            mu1=0.0,
            sigma1=1.0,
            mu2=1.0,
            sigma2=1.0,
            n_grid=50,
            symmetric_equilibrium=True,
        )
