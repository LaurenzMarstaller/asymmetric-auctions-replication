

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Iterable, Literal

import numpy as np

from .dgp import GPV_DGP, Heterogeneous_GPV_DGP
from .estimators import GPV_Estimator, GPV_Estimator_Two_Types


@dataclass(frozen=True)
class DistributionSpec:
    """Input parameters for one bidder type's value distribution.

    The dataclass generates the constructor DistributionSpec(family, mu, sigma).
    It only stores parameters; build_scenario_specs later uses them in a DGP.
    For this paper, family="trunc_lognormal". The parameters mu and sigma are
    the mean and standard deviation of log values before truncation. Common
    truncation bounds are supplied separately as value_min and value_max.

    Example: DistributionSpec(family="trunc_lognormal", mu=0.0, sigma=1.0).
    """

    family: str
    mu: float
    sigma: float

@dataclass(frozen=True)
class ScenarioSpec:
    """Input recipe for one auction environment, used later to build one DGP.

    The dataclass constructor takes scenario_id, model, type1 and n1; n2
    defaults to zero and type2 defaults to None. It stores the inputs and
    calls __post_init__ to check them; build_scenario_specs builds the DGP later.

    scenario_id is a base name: "hetero" becomes "hetero_all"/"hetero_winner".
    For model="homogeneous", type1 describes all n1 bidders (n1 >= 2);
    leave n2=0 and type2=None. For model="two_type", provide both distributions
    and positive n1/n2 counts. Two types may have the same distribution, as
    in the placebo-split experiments.

    Example: ScenarioSpec(scenario_id="hetero", model="two_type",
                          type1=f1, n1=3, n2=2, type2=f2),
    where f1 and f2 are DistributionSpec instances.
    """

    scenario_id: str
    model: Literal["homogeneous", "two_type"]
    type1: DistributionSpec
    n1: int
    n2: int = 0
    type2: DistributionSpec | None = None

    def __post_init__(self) -> None:
        if not self.scenario_id or not self.scenario_id.replace("_", "").isalnum():
            raise ValueError("scenario_id must contain only letters, numbers, and underscores.")
        if self.model == "homogeneous":
            if int(self.n1) < 2 or int(self.n2) != 0 or self.type2 is not None:
                raise ValueError("A homogeneous scenario needs n1 >= 2, n2 = 0, and no type2 distribution.")
        elif self.model == "two_type":
            if int(self.n1) < 1 or int(self.n2) < 1 or self.type2 is None:
                raise ValueError("A two-type scenario needs positive n1/n2 and a type2 distribution.")
        else:
            raise ValueError(f"Unsupported scenario model: {self.model!r}")

    @property
    def total_bidders(self) -> int:
        return int(self.n1) + int(self.n2)

def _same_distribution(left: DistributionSpec, right: DistributionSpec) -> bool:
    return bool(
        left.family == right.family
        and np.isclose(float(left.mu), float(right.mu))
        and np.isclose(float(left.sigma), float(right.sigma))
    )


def build_scenario_specs(
    *,
    scenarios: Iterable[ScenarioSpec],
    kernel: str,
    value_min: float,
    value_max: float,
    grid_size: int,
    bid_grid_min: float,
    bid_grid_max: float,
    value_grid_min: float,
    value_grid_max: float,
    bid_interior_value_bounds: tuple[float, float] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build one DGP per input recipe and collect two run settings per DGP.

    `scenarios` is a collection of ScenarioSpec recipes, e.g. [hetero, homo].
    Common kernel, value support and numerical grids apply to all recipes.
    The outer loop builds a DGP for each recipe; the inner loop registers:
    - "<id>_all": observe all bids and use the all-bids estimation mode;
    - "<id>_winner": observe winning bids and use winner-only estimation.

    Each pair shares its DGP; all pairs go into one scenario_specs dictionary.
    Each entry stores settings and an estimator factory, not fitted estimates.
    Returns a dictionary indexed by IDs such as "hetero_winner". Each entry
    contains dgp, make_estimator, sample_kwargs, fit_kwargs, true_density and meta.

    Optional value anchors fix a common bid interval for two-type winner fits.
    DGPs may solve equilibria here; sampling and fitting happen in the runner.
    """

    definitions = tuple(scenarios)  # Keep the same input recipes for repeated traversal.
    if not definitions:
        raise ValueError("At least one scenario must be supplied.")
    ids = [definition.scenario_id for definition in definitions]
    if len(set(ids)) != len(ids):
        raise ValueError("Scenario IDs must be unique.")

    fit_grid = {
        "b_grid_min": float(bid_grid_min),
        "b_grid_max": float(bid_grid_max),
        "v_grid_min": float(value_grid_min),
        "v_grid_max": float(value_grid_max),
        "grid_size": int(grid_size),
    }
    if bid_interior_value_bounds is not None:
        anchors = np.asarray(bid_interior_value_bounds, dtype=float)
        if (
            anchors.shape != (2,)
            or not np.all(np.isfinite(anchors))
            or not float(value_min) < anchors[0] < anchors[1] < float(value_max)
        ):
            raise ValueError(
                "bid_interior_value_bounds must contain two ordered finite anchors strictly inside the value support."
            )
    scenario_specs: dict[str, dict[str, Any]] = {}

    for definition in definitions:
        if definition.model == "homogeneous":
            dgp = GPV_DGP(
                a=float(value_min),
                b=float(value_max),
                mu=float(definition.type1.mu),
                sigma=float(definition.type1.sigma),
                distribution_family=definition.type1.family,
            )
            true_density: Any = dgp.pdf
            make_estimator = partial(GPV_Estimator, kernel=kernel)
            fit_base = dict(fit_grid)
            family1 = getattr(dgp, "distribution_family", definition.type1.family)
            family2: Any = np.nan
            is_heterogeneous = False
            identical = False
        else:
            assert definition.type2 is not None
            identical = _same_distribution(definition.type1, definition.type2)
            dgp = Heterogeneous_GPV_DGP(
                mu1=float(definition.type1.mu),
                sigma1=float(definition.type1.sigma),
                mu2=float(definition.type2.mu),
                sigma2=float(definition.type2.sigma),
                a=float(value_min),
                b=float(value_max),
                n1=int(definition.n1),
                n2=int(definition.n2),
                n_grid=int(grid_size),
                dist_family1=definition.type1.family,
                dist_family2=definition.type2.family,
                symmetric_equilibrium=identical,
            )
            true_density = {1: dgp.dgp1.pdf, 2: dgp.dgp2.pdf}
            make_estimator = partial(GPV_Estimator_Two_Types, kernel=kernel)
            fit_base = {"n1": int(definition.n1), "n2": int(definition.n2), **fit_grid}
            family1 = getattr(dgp.dgp1, "distribution_family", definition.type1.family)
            family2 = getattr(dgp.dgp2, "distribution_family", definition.type2.family)
            is_heterogeneous = True

        for suffix, winner_only in (("all", False), ("winner", True)):  # Two modes per DGP.
            scenario_id = f"{definition.scenario_id}_{suffix}"
            fit_kwargs = dict(fit_base, **({"winner_only": True} if winner_only else {}))
            if winner_only and is_heterogeneous and bid_interior_value_bounds is not None:
                # Map value anchors to bids for each type, then intersect the
                # bid intervals (max of lowers, min of uppers) before sampling.
                lower, upper = map(float, bid_interior_value_bounds)
                fixed_low = max(float(dgp.bidOne(lower)), float(dgp.bidTwo(lower)))
                fixed_high = min(float(dgp.bidOne(upper)), float(dgp.bidTwo(upper)))
                fit_kwargs["bid_interior_bounds"] = (fixed_low, fixed_high)
            scenario_specs[scenario_id] = {
                "dgp": dgp,
                "make_estimator": make_estimator,
                "fit_kwargs": fit_kwargs,
                "sample_kwargs": {"winner_only": True} if winner_only else None,
                "true_density": true_density,
                "meta": {
                    "setting": scenario_id,
                    "base_scenario_id": definition.scenario_id,
                    "is_heterogeneous": is_heterogeneous,
                    "group_distributions_identical": identical,
                    "winner_only": winner_only,
                    "n1": int(definition.n1),
                    "n2": int(definition.n2),
                    "total_bidders": definition.total_bidders,
                    "cdf_family_type1": family1,
                    "cdf_family_type2": family2,
                },
            }

    return scenario_specs
