from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Iterable, Literal

import numpy as np

from .dgp import GPV_DGP, Heterogeneous_GPV_DGP
from .estimators import GPV_Estimator, GPV_Estimator_Two_Types


@dataclass(frozen=True)
class DistributionSpec:
    """Parameters passed directly to a primitive value distribution."""

    family: str
    mu: float
    sigma: float

    def as_dict(self) -> dict[str, str | float]:
        return {"family": self.family, "mu": float(self.mu), "sigma": float(self.sigma)}


@dataclass(frozen=True)
class ScenarioSpec:
    """One scientific DGP before expansion into all-bid and winner-only runs."""

    scenario_id: str
    model: Literal["homogeneous", "two_type"]
    type1: DistributionSpec
    n1: int
    n2: int = 0
    type2: DistributionSpec | None = None
    run_counterfactual: bool = False

    def __post_init__(self) -> None:
        if not self.scenario_id or not self.scenario_id.replace("_", "").isalnum():
            raise ValueError("scenario_id must contain only letters, numbers, and underscores.")
        if self.model == "homogeneous":
            if int(self.n1) < 2 or int(self.n2) != 0 or self.type2 is not None:
                raise ValueError("A homogeneous scenario needs n1 >= 2, n2 = 0, and no type2 distribution.")
            if self.run_counterfactual:
                raise ValueError("Counterfactual analysis currently requires a two-type scenario.")
        elif self.model == "two_type":
            if int(self.n1) < 1 or int(self.n2) < 1 or self.type2 is None:
                raise ValueError("A two-type scenario needs positive n1/n2 and a type2 distribution.")
        else:
            raise ValueError(f"Unsupported scenario model: {self.model!r}")

    @property
    def total_bidders(self) -> int:
        return int(self.n1) + int(self.n2)

    def as_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "model": self.model,
            "type1": self.type1.as_dict(),
            "type2": None if self.type2 is None else self.type2.as_dict(),
            "n1": int(self.n1),
            "n2": int(self.n2),
            "run_counterfactual": bool(self.run_counterfactual),
        }


@dataclass(frozen=True)
class ScenarioDesign:
    """Runtime scenario specifications plus a serializable scientific description."""

    definitions: tuple[ScenarioSpec, ...]
    scenario_specs: dict[str, dict[str, Any]]
    scenario_l_values: dict[str, list[int]]

    @property
    def counterfactual_scenario_ids(self) -> list[str]:
        return [
            scenario_id
            for scenario_id, spec in self.scenario_specs.items()
            if bool(spec.get("counterfactual", False))
        ]

    def manifest_scenarios(self) -> list[dict[str, Any]]:
        return [definition.as_dict() for definition in self.definitions]


def _same_distribution(left: DistributionSpec, right: DistributionSpec) -> bool:
    return bool(
        left.family == right.family
        and np.isclose(float(left.mu), float(right.mu))
        and np.isclose(float(left.sigma), float(right.sigma))
    )


def _l_values_for_mode(
    base_l_values: Iterable[int], *, winner_only: bool, winner_l_multiplier: int
) -> list[int]:
    values = [int(value) for value in base_l_values]
    if not values or any(value < 1 for value in values):
        raise ValueError("base_l_values must contain positive integers.")
    if int(winner_l_multiplier) < 1:
        raise ValueError("winner_l_multiplier must be at least 1.")
    multiplier = int(winner_l_multiplier) if winner_only else 1
    return [multiplier * value for value in values]


def build_scenario_design(
    *,
    scenarios: Iterable[ScenarioSpec],
    base_l_values: Iterable[int],
    winner_l_multiplier: int,
    kernel: str,
    value_min: float,
    value_max: float,
    grid_size: int,
    bid_grid_min: float,
    bid_grid_max: float,
    value_grid_min: float,
    value_grid_max: float,
    bid_interior_value_bounds: tuple[float, float] | None = None,
    counterfactual_bid_interior_value_bounds: tuple[float, float] | None = None,
) -> ScenarioDesign:
    """Build explicit scenarios using one common DGP/estimator implementation.

    Value anchors select fixed common bid intervals from the known equilibrium
    before sampling. Optional counterfactual anchors create a separate
    ``<scenario>_winner_spa`` fit for each requested counterfactual, preserving
    the original winner-only fit for density analysis. The paired scenarios
    share a DGP, sample sizes, and sampling arguments, so matching seeds produce
    identical auction samples. Omitting counterfactual anchors keeps the
    original combined density/counterfactual workflow.
    """

    definitions = tuple(scenarios)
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
    for name, bounds in (
        ("bid_interior_value_bounds", bid_interior_value_bounds),
        ("counterfactual_bid_interior_value_bounds", counterfactual_bid_interior_value_bounds),
    ):
        if bounds is not None:
            anchors = np.asarray(bounds, dtype=float)
            if (
                anchors.shape != (2,)
                or not np.all(np.isfinite(anchors))
                or not float(value_min) < anchors[0] < anchors[1] < float(value_max)
            ):
                raise ValueError(f"{name} must contain two ordered finite anchors strictly inside the value support.")
    scenario_specs: dict[str, dict[str, Any]] = {}
    scenario_l_values: dict[str, list[int]] = {}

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

        for suffix, winner_only in (("all", False), ("winner", True)):
            scenario_id = f"{definition.scenario_id}_{suffix}"
            fit_kwargs = dict(fit_base, **({"winner_only": True} if winner_only else {}))
            if winner_only and is_heterogeneous and bid_interior_value_bounds is not None:
                # Fixed before sampling: intersect both types' bid images so
                # both true inverses stay within the declared value anchors.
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
                "counterfactual": bool(definition.run_counterfactual and winner_only),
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
            scenario_l_values[scenario_id] = _l_values_for_mode(
                base_l_values,
                winner_only=winner_only,
                winner_l_multiplier=int(winner_l_multiplier),
            )
            if (
                definition.run_counterfactual
                and winner_only
                and counterfactual_bid_interior_value_bounds is not None
            ):
                lower, upper = map(float, counterfactual_bid_interior_value_bounds)
                counterfactual_bounds = (
                    min(float(dgp.bidOne(lower)), float(dgp.bidTwo(lower))),
                    max(float(dgp.bidOne(upper)), float(dgp.bidTwo(upper))),
                )
                original = scenario_specs[scenario_id]
                original["counterfactual"] = False
                original["meta"]["purpose"] = "density_estimation"
                counterfactual_id = f"{scenario_id}_spa"
                scenario_specs[counterfactual_id] = {
                    **original,
                    "fit_kwargs": {**fit_kwargs, "bid_interior_bounds": counterfactual_bounds},
                    "sample_kwargs": dict(original["sample_kwargs"]),
                    "counterfactual": True,
                    "meta": {
                        **original["meta"],
                        "setting": counterfactual_id,
                        "purpose": "spa_counterfactual",
                        "density_scenario_id": scenario_id,
                    },
                }
                scenario_l_values[counterfactual_id] = list(scenario_l_values[scenario_id])

    return ScenarioDesign(
        definitions=definitions,
        scenario_specs=scenario_specs,
        scenario_l_values=scenario_l_values,
    )
