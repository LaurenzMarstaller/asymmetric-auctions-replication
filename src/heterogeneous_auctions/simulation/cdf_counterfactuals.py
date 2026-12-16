"""Five SPA estimators based on the absolute recovered primitive CDFs.

These calculations neither smooth a density nor solve another FPA equilibrium.
Primitive masses are differences of ``F_max ** (1 / n_original)``; the bidder
counts of the counterfactual enter only the second-highest-value calculation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
from scipy.stats import binom


CDF_METHODS = (
    "normalize", "pessimistic", "optimistic", "support_endpoints", "recovered_endpoints",
)


def _support_pair(support) -> tuple[float, float]:
    bounds = np.asarray(support, dtype=float)
    if bounds.shape != (2,) or not np.all(np.isfinite(bounds)) or bounds[0] >= bounds[1]:
        raise ValueError("Support must contain two ordered finite endpoints.")
    return float(bounds[0]), float(bounds[1])


def _bidder_counts(n1, n2) -> tuple[int, int]:
    counts = (n1, n2)
    if any(isinstance(n, (bool, np.bool_)) or not np.isfinite(n) or int(n) != n or n < 0 for n in counts):
        raise ValueError("Bidder counts must be nonnegative integers.")
    if n1 + n2 < 2:
        raise ValueError("SPA revenue requires at least two bidders.")
    return int(n1), int(n2)


@dataclass(frozen=True)
class AtomicValueDistribution:
    """A proper finite discrete distribution, with coincident atoms combined."""

    values: np.ndarray
    masses: np.ndarray

    def __post_init__(self):
        values = np.asarray(self.values, dtype=float).reshape(-1)
        masses = np.asarray(self.masses, dtype=float).reshape(-1)
        if values.shape != masses.shape or not values.size:
            raise ValueError("Atom values and masses must have the same nonempty shape.")
        if np.any(~np.isfinite(values)) or np.any(~np.isfinite(masses)) or np.any(masses < 0):
            raise ValueError("Completed atoms require finite values and nonnegative finite masses.")
        if not np.isclose(masses.sum(), 1.0, atol=1e-12, rtol=1e-12):
            raise ValueError("Completed atom masses must sum to one.")
        keep = masses > 0
        values, inverse = np.unique(values[keep], return_inverse=True)
        masses = np.bincount(inverse, weights=masses[keep], minlength=values.size)
        # Close floating-point summation error in a large atom, preserving
        # arbitrarily small positive atoms whose location can be very large.
        masses[np.argmax(masses)] += 1.0 - float(masses.sum())
        values.setflags(write=False)
        masses.setflags(write=False)
        cumulative = np.minimum(np.cumsum(masses), 1.0)
        cumulative[-1] = 1.0
        cumulative.setflags(write=False)
        reverse_cumulative = np.minimum(np.cumsum(masses[::-1])[::-1], 1.0)
        reverse_cumulative.setflags(write=False)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "masses", masses)
        object.__setattr__(self, "_cumulative", cumulative)
        object.__setattr__(self, "_reverse_cumulative", reverse_cumulative)

    def cdf(self, x):
        query = np.asarray(x, dtype=float)
        index = np.searchsorted(self.values, query, side="right")
        levels = np.r_[0.0, self._cumulative][index]
        levels = np.where(np.isnan(query), np.nan, levels)
        return float(levels) if levels.ndim == 0 else levels

    def survival(self, x):
        """P(V > x), accumulated from atoms rather than subtracting from one."""
        query = np.asarray(x, dtype=float)
        index = np.searchsorted(self.values, query, side="right")
        levels = np.r_[self._reverse_cumulative, 0.0][index]
        levels = np.where(np.isnan(query), np.nan, levels)
        return float(levels) if levels.ndim == 0 else levels


def recover_primitive_atoms(primitive_cdf) -> tuple[np.ndarray, np.ndarray]:
    """Recover primitive probability atoms, including the two infinite tails.

    For product-limit primitives, transform maximum jumps by stable differences
    of roots of cumulative levels. This preserves very small upper atoms that
    ordinary subtraction of rounded CDF levels would erase. Generic CDF-like
    objects use level differences. Taking a root of each maximum jump weight
    would be incorrect. Zero-mass nodes never determine finite extrema.
    """
    if primitive_cdf is None or not callable(getattr(primitive_cdf, "cdf", None)):
        raise ValueError("An absolute primitive CDF with value_nodes is required.")
    maximum = getattr(primitive_cdf, "maximum_cdf", None)
    if maximum is not None and hasattr(primitive_cdf, "n_bidders"):
        nodes = np.asarray(maximum.value_nodes, dtype=float).reshape(-1)
        weights = np.asarray(maximum.jump_masses, dtype=float).reshape(-1)
        residual = float(maximum.lower_residual_mass)
        n = primitive_cdf.n_bidders
        if (nodes.shape != weights.shape or np.any(np.isnan(nodes))
                or np.any(~np.isfinite(weights)) or np.any(weights < 0)
                or not np.isfinite(residual) or residual < 0
                or isinstance(n, (bool, np.bool_)) or not np.isfinite(n) or int(n) != n or n < 1):
            raise ValueError("Invalid primitive maximum distribution or original bidder count.")
        values, inverse = np.unique(np.r_[-np.inf, nodes], return_inverse=True)
        weights = np.bincount(inverse, weights=np.r_[residual, weights], minlength=values.size)
        if not np.isclose(weights.sum(), 1.0, rtol=0.0, atol=1e-12):
            raise ValueError("Primitive maximum atom weights must sum to one.")
        positive = weights > 0
        values, weights = values[positive], weights[positive]
        previous = np.r_[0.0, np.cumsum(weights)[:-1]]
        power = 1.0 / int(n)
        if n == 1:
            masses = weights.copy()
        else:
            masses = np.empty_like(weights)
            zero = previous == 0
            masses[zero] = weights[zero]**power
            small = (~zero) & (weights <= previous)
            masses[small] = previous[small]**power * np.expm1(
                power * np.log1p(weights[small] / previous[small]))
            large = (~zero) & (~small)
            after = previous[large] + weights[large]
            # A ratio weights/previous could overflow here. Log differences
            # remain finite even for a subnormal prefix and a unit-size jump.
            masses[large] = after**power * -np.expm1(
                power * (np.log(previous[large]) - np.log(after)))
        if np.any(~np.isfinite(masses)) or np.any(masses < 0):
            raise ValueError("Primitive root transformation produced invalid probability masses.")
        if not np.isclose(masses.sum(), 1.0, rtol=0.0, atol=1e-12):
            raise ValueError("Primitive root-transformed masses must sum to one.")
        masses[np.argmax(masses)] += 1.0 - float(masses.sum())
        positive = masses > 0
        return values[positive], masses[positive]
    raw = np.asarray(getattr(primitive_cdf, "value_nodes", None), dtype=float).reshape(-1)
    if np.any(np.isnan(raw)):
        raise ValueError("Primitive value_nodes must exist and cannot contain NaN.")
    values = np.unique(np.r_[-np.inf, raw, np.inf])
    levels = np.asarray(primitive_cdf.cdf(values), dtype=float)
    if levels.shape != values.shape or np.any(~np.isfinite(levels)):
        raise ValueError("Primitive CDF must supply finite levels at all finite and infinite nodes.")
    if (np.any(levels < -1e-12) or np.any(levels > 1.0 + 1e-12)
            or np.any(np.diff(levels) < -1e-12) or abs(levels[-1] - 1.0) > 1e-12):
        raise ValueError("Primitive CDF levels must be nondecreasing probabilities ending at one.")
    levels = np.maximum.accumulate(np.clip(levels, 0.0, 1.0))
    levels[-1] = 1.0
    masses = np.diff(np.r_[0.0, levels])
    positive = masses > 0
    return values[positive], masses[positive]


def _complete_atoms(values, masses, *, method, support):
    if method not in CDF_METHODS:
        raise ValueError(f"Unknown CDF completion method: {method}.")
    a, b = _support_pair(support)
    finite = np.isfinite(values)
    finite_values, finite_masses = values[finite], masses[finite]
    lower_infinite = float(masses[np.isneginf(values)].sum())
    upper_infinite = float(masses[np.isposinf(values)].sum())
    finite_mass = float(finite_masses.sum())
    diagnostics = {
        "finite_mass": finite_mass,
        "lower_infinite_mass": lower_infinite,
        "upper_infinite_mass": upper_infinite,
        "finite_lower": float(finite_values[0]) if finite_values.size else np.nan,
        "finite_upper": float(finite_values[-1]) if finite_values.size else np.nan,
        "finite_mass_below_support": float(masses[finite & (values < a)].sum()),
        "finite_mass_above_support": float(masses[finite & (values > b)].sum()),
    }

    if method == "support_endpoints":
        completed_values, completed_masses = np.clip(values, a, b), masses
        retained = finite & (values >= a) & (values <= b)
        ell, u = a, b
        lower_mass = float(masses[values < a].sum())
        upper_mass = float(masses[values > b].sum())
    elif method in {"normalize", "recovered_endpoints"}:
        if not finite_values.size or finite_mass <= 0:
            raise ValueError(f"{method} requires positive finite recovered probability mass.")
        ell, u = float(finite_values[0]), float(finite_values[-1])
        retained = finite
        lower_mass, upper_mass = lower_infinite, upper_infinite
        if method == "normalize":
            completed_values, completed_masses = finite_values, finite_masses / finite_mass
        else:
            completed_values, completed_masses = np.clip(values, ell, u), masses
    else:
        retained = finite & (values > a) & (values < b)
        if not np.any(retained):
            raise ValueError(f"{method} requires a finite positive-mass jump strictly inside the support.")
        ell, u = float(values[retained][0]), float(values[retained][-1])
        lower_mass = float(masses[values < ell].sum())
        upper_mass = float(masses[values > u].sum())
        # Literal inner-endpoint atoms represent the limits of admissible
        # placements at ell- and u+. They add to existing atoms, never remove
        # their original mass, and yield the exact infimum/supremum revenue.
        lower_at, upper_at = (a, u) if method == "pessimistic" else (ell, b)
        completed_values = np.r_[lower_at, values[retained], upper_at]
        completed_masses = np.r_[lower_mass, masses[retained], upper_mass]

    distribution = AtomicValueDistribution(completed_values, completed_masses)
    diagnostics.update({
        "lower_tail_mass": lower_mass, "upper_tail_mass": upper_mass,
        "retained_lower": ell, "retained_upper": u,
        "retained_mass": float(masses[retained].sum()),
        "completed_support_lower": float(distribution.values[0]),
        "completed_support_upper": float(distribution.values[-1]),
        "completed_total_mass": float(distribution.masses.sum()),
        "completion_is_limit": method in {"pessimistic", "optimistic"},
    })
    return distribution, diagnostics


def complete_cdf_distribution(primitive_cdf, *, method: str, support):
    """Return a completed atomic distribution and its mass diagnostics."""
    values, masses = recover_primitive_atoms(primitive_cdf)
    return _complete_atoms(values, masses, method=method, support=support)


def _second_highest_probabilities(distribution1, distribution2, x, *, n1, n2):
    """Return P(second-highest <= x) and P(second-highest > x).

    Within type j, the number of values above x is Binomial(n_j, tail_prob_j).
    Compute both tails directly to preserve probabilities close to zero.
    """
    cdf1, cdf2 = distribution1.cdf(x), distribution2.cdf(x)
    tail_prob1, tail_prob2 = distribution1.survival(x), distribution2.survival(x)
    # At most one bidder exceeds x: none, one from type 1, or one from type 2.
    second_highest_cdf = cdf1**n1 * cdf2**n2
    if n1:
        second_highest_cdf += n1 * tail_prob1 * cdf1**(n1 - 1) * cdf2**n2
    if n2:
        second_highest_cdf += n2 * tail_prob2 * cdf2**(n2 - 1) * cdf1**n1

    # At least two exceed x, split into disjoint cases by the type-1 count.
    # sf(k) means P(count > k); pmf(k) means P(count == k).
    second_highest_survival = (
        binom.sf(1, n1, tail_prob1)  # At least two from type 1.
        + binom.pmf(1, n1, tail_prob1) * binom.sf(0, n2, tail_prob2)
        + binom.pmf(0, n1, tail_prob1) * binom.sf(1, n2, tail_prob2)
    )
    return second_highest_cdf, second_highest_survival


def expected_spa_revenue_from_atoms(distribution1, distribution2, *, n1, n2) -> float:
    """Integrate the expected second-highest value exactly between atom locations.

    Both probabilities are constant on each interval between knots. Integrate
    survival above zero and subtract the CDF integral below zero. This handles
    different supports, negative values, ties, and an absent bidder type.
    """
    n1, n2 = _bidder_counts(n1, n2)
    knots = np.unique(np.r_[distribution1.values, distribution2.values, 0.0])
    if knots.size == 1:
        return 0.0
    left_endpoints = knots[:-1]
    second_highest_cdf, second_highest_survival = _second_highest_probabilities(
        distribution1, distribution2, left_endpoints, n1=n1, n2=n2,
    )
    with np.errstate(over="raise", invalid="raise"):
        try:
            widths = np.diff(knots)
            positive = left_endpoints >= 0
            # Split the expectation at zero. This also avoids cancellation of
            # a very negative support minimum against a huge survival integral.
            positive_terms = widths[positive] * np.clip(second_highest_survival[positive], 0.0, 1.0)
            negative_terms = widths[~positive] * np.clip(second_highest_cdf[~positive], 0.0, 1.0)
            revenue = float(np.sum(positive_terms, dtype=np.longdouble)
                            - np.sum(negative_terms, dtype=np.longdouble))
        except FloatingPointError as exc:
            raise ValueError("SPA revenue integration overflowed its finite support.") from exc
    if not np.isfinite(revenue):
        raise ValueError("SPA revenue is not finite.")
    return revenue


def compute_five_cdf_counterfactuals(
    cdf1: Any, cdf2: Any, *, support, compositions: Mapping[str, tuple[int, int]],
) -> dict:
    """Evaluate all five methods, isolating each method's unavailable estimates.

    Returns ``revenues[composition][method]``, ``diagnostics[method][type]`` and
    ``errors[method]``. Failed methods have NaN revenues and explicit errors;
    every attempted method remains represented. Global configuration errors
    raise immediately. Primitive recovery always uses original bidder counts.
    """
    support = _support_pair(support)
    if not compositions:
        raise ValueError("At least one counterfactual composition is required.")
    compositions = {str(name): _bidder_counts(*counts) for name, counts in compositions.items()}
    result = {
        "revenues": {name: {method: np.nan for method in CDF_METHODS} for name in compositions},
        "diagnostics": {}, "errors": {},
    }
    try:
        recovered = [recover_primitive_atoms(cdf) for cdf in (cdf1, cdf2)]
    except (ValueError, TypeError, AttributeError) as exc:
        result["errors"] = {method: str(exc) for method in CDF_METHODS}
        return result
    for method in CDF_METHODS:
        try:
            completed = [_complete_atoms(*atoms, method=method, support=support) for atoms in recovered]
            result["diagnostics"][method] = {f"type{i+1}": item[1] for i, item in enumerate(completed)}
            estimates = {
                name: expected_spa_revenue_from_atoms(completed[0][0], completed[1][0], n1=n1, n2=n2)
                for name, (n1, n2) in compositions.items()
            }
            for name, revenue in estimates.items():
                result["revenues"][name][method] = revenue
        except (ValueError, TypeError, FloatingPointError) as exc:
            result["errors"][method] = str(exc)
    for estimates in result["revenues"].values():
        low, direct, high = (estimates[m] for m in ("pessimistic", "support_endpoints", "optimistic"))
        tolerance = 1e-10 * max(1.0, abs(support[0]), abs(support[1]))
        if np.isfinite([low, direct, high]).all() and not (low <= direct + tolerance and direct <= high + tolerance):
            raise ValueError("Support-endpoint SPA revenue falls outside its completion bounds.")
    return result
