from __future__ import annotations


from dataclasses import dataclass, field
from typing import Any, Literal


import numpy as np

from .cdf_counterfactuals import (
    AtomicValueDistribution,
    expected_spa_revenue_from_atoms,
    recover_primitive_atoms,
)


ArrayLike = np.ndarray
MassCompletion = Literal["normalize", "pessimistic", "optimistic"]
VALUE_SUPPORT_LOWER = 0.05
VALUE_SUPPORT_UPPER = 2.5


def _has_primitive_atom_weights(primitive):
    return getattr(primitive, "maximum_cdf", None) is not None and hasattr(primitive, "n_bidders")


@dataclass(frozen=True)
class CompletedPrimitiveCDF:
    """Normalize a closed interior distribution or complete its strict tails.

    Original mass at both cutoffs remains at its original location. Only mass
    strictly below ``ell`` or strictly above ``u`` is relocated: to ``a,u``
    for the pessimistic completion, and ``ell,b`` for the optimistic one.
    Relocation can add mass at an attachment but never moves its existing atom.
    Normalization conditions on the closed interval, including both atoms.
    """

    primitive_cdf: Any
    completion_mode: MassCompletion
    support_lower_bound: float
    support_upper_bound: float
    interior_lower: float
    interior_upper: float
    lower_tail_mass: float
    upper_tail_mass: float
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def cdf(self, x: ArrayLike) -> ArrayLike:
        """Evaluate the right-continuous completed CDF."""

        x_arr = np.asarray(x, dtype=float)
        if self.completion_mode == "normalize" and _has_primitive_atom_weights(self.primitive_cdf):
            # Conditioning can amplify a tiny retained atom that rounded
            # absolute CDF levels would lose when subtracting the lower tail.
            return _completed_primitive_atoms(self, self.integration_knots).cdf(x_arr)
        scalar = x_arr.ndim == 0
        flat = x_arr.reshape(-1)
        out = np.full(flat.shape, np.nan, dtype=float)
        finite_or_infinite = ~np.isnan(flat)
        if not np.any(finite_or_infinite):
            return float(out[0]) if scalar else out.reshape(x_arr.shape)

        values = flat[finite_or_infinite]
        if self.completion_mode == "normalize":
            mass = 1.0 - self.lower_tail_mass - self.upper_tail_mass
            levels = (np.asarray(self.primitive_cdf.cdf(values)) - self.lower_tail_mass) / mass
            out[finite_or_infinite] = np.clip(levels, 0.0, 1.0)
            out = out.reshape(x_arr.shape)
            return float(out) if scalar else out

        result = np.zeros(values.shape, dtype=float)
        at_or_above_support = values >= float(self.support_lower_bound)
        at_or_above_upper_support = values >= float(self.support_upper_bound)
        in_interior = (
            (values >= float(self.interior_lower))
            & (values <= float(self.interior_upper))
        )

        if self.completion_mode == "pessimistic":
            between_lower_support_and_interior = (
                at_or_above_support & (values < float(self.interior_lower))
            )
            result[between_lower_support_and_interior] = float(self.lower_tail_mass)
            result[values > float(self.interior_upper)] = 1.0
        else:
            between_interior_and_upper_support = (
                (values > float(self.interior_upper)) & ~at_or_above_upper_support
            )
            result[between_interior_and_upper_support] = float(1.0 - self.upper_tail_mass)

        if np.any(in_interior):
            result[in_interior] = np.asarray(
                self.primitive_cdf.cdf(values[in_interior]), dtype=float
            )
        if self.completion_mode == "pessimistic":
            # The strict upper tail is a literal atom at u. This adds to,
            # rather than relocates, any original atom already at u.
            result[values >= float(self.interior_upper)] = 1.0
        result[at_or_above_upper_support] = 1.0
        result[values < float(self.support_lower_bound)] = 0.0
        out[finite_or_infinite] = np.clip(result, 0.0, 1.0)
        out = out.reshape(x_arr.shape)
        return float(out) if scalar else out

    @property
    def integration_knots(self) -> np.ndarray:
        """All points at which the completed step CDF can jump."""

        raw_nodes = np.asarray(getattr(self.primitive_cdf, "value_nodes", []), dtype=float)
        interior_nodes = raw_nodes[
            np.isfinite(raw_nodes)
            & (raw_nodes > float(self.interior_lower))
            & (raw_nodes < float(self.interior_upper))
        ]
        return np.unique(
            np.concatenate(
                (
                    np.asarray(
                        [
                            self.support_lower_bound,
                            self.interior_lower,
                            self.interior_upper,
                            self.support_upper_bound,
                        ],
                        dtype=float,
                    ),
                    interior_nodes,
                )
            )
        )


def complete_primitive_cdf(
    primitive_cdf: Any,
    *,
    completion_mode: MassCompletion,
    support_lower_bound: float,
    support_upper_bound: float,
    interior_lower: float,
    interior_upper: float,
) -> CompletedPrimitiveCDF:
    """Complete tails, or normalize the direct CDF on a closed interior interval."""

    if completion_mode not in {"normalize", "pessimistic", "optimistic"}:
        raise ValueError(
            "Direct primitive-CDF completion requires normalize, pessimistic or optimistic mode."
        )
    if primitive_cdf is None or not callable(getattr(primitive_cdf, "cdf", None)):
        raise ValueError("A callable primitive product-limit CDF is required.")
    if not (
        support_lower_bound < interior_lower < interior_upper < support_upper_bound
    ):
        raise ValueError(
            "Interior inference cutoffs must lie strictly inside the value support."
        )

    # The retained information is the measure on [ell,u], including both
    # endpoint atoms. Only F(ell-) and 1-F(u) are unresolved tail mass.
    lower_point = np.nextafter(interior_lower, -np.inf)
    lower_level = float(primitive_cdf.cdf(lower_point))
    upper_level = float(primitive_cdf.cdf(interior_upper))
    if not (
        np.isfinite(lower_level)
        and np.isfinite(upper_level)
        and -1e-12 <= lower_level <= upper_level + 1e-12
        and upper_level <= 1.0 + 1e-12
    ):
        raise ValueError(
            "Primitive product-limit CDF is invalid at the fixed inference cutoffs: "
            f"F(lower)={lower_level}, F(upper)={upper_level}."
        )
    lower_level = float(np.clip(lower_level, 0.0, 1.0))
    upper_level = float(np.clip(upper_level, lower_level, 1.0))
    lower_mass = lower_level
    interior_mass = upper_level - lower_level
    upper_mass = 1.0 - upper_level
    if _has_primitive_atom_weights(primitive_cdf):
        values, masses = recover_primitive_atoms(primitive_cdf)
        lower_mass = float(masses[values < interior_lower].sum())
        interior_mass = float(masses[(values >= interior_lower) & (values <= interior_upper)].sum())
        upper_mass = float(masses[values > interior_upper].sum())
        lower_level = lower_mass
        upper_level = float(masses[values <= interior_upper].sum())
    if completion_mode == "normalize" and interior_mass <= 0:
        raise ValueError("Normalization requires positive mass on the interior interval.")

    reliable_raw = getattr(primitive_cdf, "reliable_bounds", (np.nan, np.nan))
    reliable_bounds = [float(reliable_raw[0]), float(reliable_raw[1])]
    maximum_cdf = getattr(primitive_cdf, "maximum_cdf", None)
    maximum_jump_mass = getattr(maximum_cdf, "total_jump_mass", np.nan)
    maximum_residual_mass = getattr(maximum_cdf, "lower_residual_mass", np.nan)
    diagnostics = {
        "completion_representation": (
            "normalized_direct_product_limit_cdf" if completion_mode == "normalize"
            else "direct_product_limit_cdf_with_closed_interval_atoms"
        ),
        "tail_mass_source": "product_limit_cdf_fixed_inference_region",
        "interior_inference_region": [float(interior_lower), float(interior_upper)],
        "retained_interval": "closed",
        "estimator_reliability_region": reliable_bounds,
        "cdf_at_interior_lower": float(primitive_cdf.cdf(interior_lower)),
        "cdf_left_limit_at_interior_lower": lower_level,
        "cdf_at_interior_upper": upper_level,
        "lower_truncated_mass_target": lower_mass,
        "interior_mass_target": interior_mass,
        "upper_truncated_mass_target": upper_mass,
        "completed_total_mass": float(lower_mass + interior_mass + upper_mass),
        "maximum_product_limit_jump_mass": float(maximum_jump_mass),
        "maximum_product_limit_lower_residual_mass": float(maximum_residual_mass),
    }
    completed = CompletedPrimitiveCDF(
        primitive_cdf=primitive_cdf,
        completion_mode=completion_mode,  # type: ignore[arg-type]
        support_lower_bound=float(support_lower_bound),
        support_upper_bound=float(support_upper_bound),
        interior_lower=float(interior_lower),
        interior_upper=float(interior_upper),
        lower_tail_mass=lower_mass,
        upper_tail_mass=upper_mass,
        diagnostics=diagnostics,
    )

    knots = completed.integration_knots
    midpoints = 0.5 * knots[:-1] + 0.5 * knots[1:]
    probe = np.unique(np.concatenate((knots, midpoints)))
    levels = np.asarray(completed.cdf(probe), dtype=float)
    if (
        np.any(~np.isfinite(levels))
        or np.any(levels < -1e-12)
        or np.any(levels > 1.0 + 1e-12)
        or np.any(np.diff(levels) < -1e-12)
    ):
        raise ValueError("Completed primitive CDF failed range or monotonicity checks.")
    return completed


# Backward-compatible name for existing simulation callers and saved scripts.
_build_completed_primitive_cdf = complete_primitive_cdf


def _completed_primitive_atoms(distribution, integration_knots):
    """Adapt the existing closed completion to the shared atomic integrator.

    Product-limit primitives expose maximum jumps, so their tiny transformed
    masses survive even when their rounded CDF levels coincide. Generic CDF
    objects retain the former midpoint convention on the common knot grid;
    probabilities absent from their supplied CDF levels cannot be recovered.
    """
    primitive = getattr(distribution, "primitive_cdf", None)
    if _has_primitive_atom_weights(primitive):
        values, masses = recover_primitive_atoms(primitive)
        ell, upper = float(distribution.interior_lower), float(distribution.interior_upper)
        retained = (values >= ell) & (values <= upper)
        if distribution.completion_mode == "normalize":
            total = float(masses[retained].sum())
            if total <= 0:
                raise ValueError("Normalization requires positive mass on the interior interval.")
            return AtomicValueDistribution(values[retained], masses[retained] / total)
        if distribution.completion_mode == "pessimistic":
            lower_location, upper_location = distribution.support_lower_bound, upper
        elif distribution.completion_mode == "optimistic":
            lower_location, upper_location = ell, distribution.support_upper_bound
        else:
            raise ValueError("Unknown completed primitive CDF mode.")
        locations = values.copy()
        locations[values < ell] = lower_location
        locations[values > upper] = upper_location
        return AtomicValueDistribution(locations, masses)

    midpoints = 0.5 * integration_knots[:-1] + 0.5 * integration_knots[1:]
    levels = np.asarray(distribution.cdf(midpoints), dtype=float)
    if levels.shape != midpoints.shape or np.any(~np.isfinite(levels)):
        raise ValueError("Completed primitive CDF contains invalid levels.")
    masses = np.diff(np.r_[0.0, np.clip(levels, 0.0, 1.0), 1.0])
    return AtomicValueDistribution(integration_knots, masses)


def expected_spa_revenue_two_types_from_completed_cdfs(
    distribution1: CompletedPrimitiveCDF,
    distribution2: CompletedPrimitiveCDF,
    n1: int,
    n2: int,
) -> float:
    """Exactly integrate closed completions using stable atomic tail arithmetic."""

    try:
        valid_counts = all(
            np.isscalar(n) and not isinstance(n, (bool, np.bool_))
            and np.isfinite(n) and int(n) == n and n >= 1 for n in (n1, n2)
        )
    except (TypeError, ValueError, OverflowError):
        valid_counts = False
    if not valid_counts:
        raise ValueError("n1 and n2 must be positive integers.")
    support1 = (
        float(distribution1.support_lower_bound),
        float(distribution1.support_upper_bound),
    )
    support2 = (
        float(distribution2.support_lower_bound),
        float(distribution2.support_upper_bound),
    )
    if not np.allclose(support1, support2, rtol=0.0, atol=1e-12):
        raise ValueError("Both completed primitive CDFs must use the same value support.")
    support_lower, support_upper = support1
    if not np.isfinite(support1).all() or support_lower >= support_upper:
        raise ValueError("Completed primitive CDF support must have ordered finite endpoints.")
    knots = np.unique(
        np.concatenate((distribution1.integration_knots, distribution2.integration_knots))
    )
    knots = knots[
        np.isfinite(knots) & (knots >= support_lower) & (knots <= support_upper)
    ]
    if knots.size < 2 or knots[0] != support_lower or knots[-1] != support_upper:
        raise ValueError("Completed primitive CDF integration support is incomplete.")

    atoms1 = _completed_primitive_atoms(distribution1, knots)
    atoms2 = _completed_primitive_atoms(distribution2, knots)
    revenue = expected_spa_revenue_from_atoms(atoms1, atoms2, n1=int(n1), n2=int(n2))
    if not np.isfinite(revenue) or revenue < support_lower - 1e-10 or revenue > support_upper + 1e-10:
        raise ValueError(f"Completed SPA revenue is outside the value support: {revenue}.")
    return float(np.clip(revenue, support_lower, support_upper))
