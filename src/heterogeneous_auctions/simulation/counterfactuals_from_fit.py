from __future__ import annotations


import warnings
import hashlib
from dataclasses import dataclass, field
from typing import Any, Callable, Literal


import numpy as np
import pandas as pd

from .cdf_counterfactuals import (
    AtomicValueDistribution,
    expected_spa_revenue_from_atoms,
    recover_primitive_atoms,
)



ArrayLike = np.ndarray
Mechanism = Literal["SPA", "T1", "T2"]
MassCompletion = Literal["normalize", "pessimistic", "optimistic"]
VALUE_SUPPORT_LOWER = 0.05
VALUE_SUPPORT_UPPER = 2.5


class FPASolverError(RuntimeError):
    """A failed numerical solve, distinct from invalid primitive preparation."""

    def __init__(self, message: str, *, attempt_count: int):
        super().__init__(message)
        self.solver_attempted = True
        self.attempt_count = int(attempt_count)



@dataclass(frozen=True)
class CounterfactualConfig:
    mechanism: Mechanism
    mass_completion: MassCompletion = "normalize"
    add_bidders: int = 0
    composition_override: dict[str, int] | None = None
    trim: bool = True
    trim_mass_epsilon: float = 1e-6
    trim_density_floor: float = 1e-12
    trim_min_points: int = 50
    trim_q: float = 0.0
    trim_mode: str = "none"
    support_lower_bound: float = VALUE_SUPPORT_LOWER
    support_upper_bound: float = VALUE_SUPPORT_UPPER
    interior_inference_region: tuple[float, float] | None = None
    require_inference_region_within_reliable_bounds: bool = True




@dataclass(frozen=True)
class TailCompletionMetadata:
    lower_mass: float = 0.0
    upper_mass: float = 0.0
    trim_low: float | None = None
    trim_high: float | None = None
    support_lower_bound: float = VALUE_SUPPORT_LOWER
    support_upper_bound: float = VALUE_SUPPORT_UPPER
    source: str = "heuristic"

    @property
    def interior_mass(self) -> float:
        return float(max(1.0 - float(self.lower_mass) - float(self.upper_mass), 0.0))


@dataclass(frozen=True)
class CompletedValueDistribution:
    """A retained continuous density plus exact tail point masses."""

    v_grid: ArrayLike
    interior_pdf: ArrayLike
    lower_atom_location: float | None
    lower_atom_mass: float
    upper_atom_location: float | None
    upper_atom_mass: float
    support_lower_bound: float
    support_upper_bound: float
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def interior_mass(self) -> float:
        return float(_TRAPZ(self.interior_pdf, self.v_grid))

    @property
    def total_mass(self) -> float:
        return float(self.interior_mass + self.lower_atom_mass + self.upper_atom_mass)

    def cdf(self, x: ArrayLike, *, include_atoms_at_x: bool = True) -> ArrayLike:
        """Evaluate the mixed CDF, optionally taking the left limit at atoms."""

        v = np.asarray(self.v_grid, dtype=float).reshape(-1)
        f = np.asarray(self.interior_pdf, dtype=float).reshape(-1)
        x_arr = np.asarray(x, dtype=float)
        increments = 0.5 * (f[:-1] + f[1:]) * np.diff(v)
        continuous_cdf = np.concatenate(([0.0], np.cumsum(increments)))
        out = np.interp(
            x_arr,
            v,
            continuous_cdf,
            left=0.0,
            right=float(continuous_cdf[-1]),
        )
        comparison = np.greater_equal if include_atoms_at_x else np.greater
        if self.lower_atom_location is not None and self.lower_atom_mass > 0.0:
            out = out + float(self.lower_atom_mass) * comparison(x_arr, self.lower_atom_location)
        if self.upper_atom_location is not None and self.upper_atom_mass > 0.0:
            out = out + float(self.upper_atom_mass) * comparison(x_arr, self.upper_atom_location)
        return np.clip(out, 0.0, 1.0)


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


@dataclass
class CounterfactualResult:
    mechanism: Mechanism
    revenue: float
    diagnostics: dict[str, Any] = field(default_factory=dict)


    def as_dict(self) -> dict[str, Any]:
        return {
            "mechanism": str(self.mechanism),
            "revenue": float(self.revenue),
            "diagnostics": dict(self.diagnostics),
        }




def _TRAPZ(y: ArrayLike, x: ArrayLike) -> float:
    """
    Version-robust trapezoid integration helper.
    """


    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    if hasattr(np, "trapz"):
        return float(np.trapz(y, x))
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    x_arr = np.asarray(x, dtype=float).reshape(-1)
    if y_arr.shape != x_arr.shape:
        raise ValueError("x and y must have the same shape for trapezoid integration.")
    if y_arr.size < 2:
        return 0.0
    return float(np.sum(0.5 * (y_arr[1:] + y_arr[:-1]) * np.diff(x_arr)))




def _warn_distribution_check(message: str) -> None:
    warnings.warn(message, RuntimeWarning, stacklevel=3)




def _check_pdf_cdf_quality(
    *,
    label: str,
    v_grid: ArrayLike,
    f_norm: ArrayLike,
    F_grid: ArrayLike | None = None,
    mass_tol: float = 1e-4,
    endpoint_tol: float = 1e-6,
) -> bool:
    """
    Validate whether a grid PDF/CDF pair behaves like a proper distribution.


    Returns True when checks pass within tolerance. Emits warnings when checks fail.
    """


    ok = True
    v = np.asarray(v_grid, dtype=float).reshape(-1)
    f = np.asarray(f_norm, dtype=float).reshape(-1)


    if v.shape != f.shape:
        _warn_distribution_check(
            f"{label}: PDF shape check failed ({v.shape=} vs {f.shape=})."
        )
        return False


    if np.any(~np.isfinite(f)):
        _warn_distribution_check(f"{label}: PDF contains non-finite values.")
        ok = False


    if np.any(f < -1e-10):
        _warn_distribution_check(f"{label}: PDF contains negative values below tolerance.")
        ok = False


    mass = float(_TRAPZ(np.clip(f, 0.0, None), v))
    if (not np.isfinite(mass)) or (abs(mass - 1.0) > float(mass_tol)):
        _warn_distribution_check(
            f"{label}: PDF mass check failed (mass={mass:.8g}, target=1.0)."
        )
        ok = False


    if F_grid is not None:
        F = np.asarray(F_grid, dtype=float).reshape(-1)
        if F.shape != v.shape:
            _warn_distribution_check(
                f"{label}: CDF shape check failed ({v.shape=} vs {F.shape=})."
            )
            return False
        if np.any(~np.isfinite(F)):
            _warn_distribution_check(f"{label}: CDF contains non-finite values.")
            ok = False
        if np.any(np.diff(F) < -1e-8):
            _warn_distribution_check(f"{label}: CDF is not monotone nondecreasing.")
            ok = False
        if abs(float(F[0])) > float(endpoint_tol) or abs(float(F[-1]) - 1.0) > float(endpoint_tol):
            _warn_distribution_check(
                f"{label}: CDF endpoint check failed (F[min]={float(F[0]):.8g}, F[max]={float(F[-1]):.8g})."
            )
            ok = False


    return ok


def _coerce_mass_completion_mode(mode: str | None) -> MassCompletion:
    text = str(mode or "normalize").strip().lower()
    if text not in {"normalize", "pessimistic", "optimistic"}:
        raise ValueError(
            f"Unknown mass completion mode: {mode!r}. "
            "Expected one of: normalize, pessimistic, optimistic."
        )
    return text  # type: ignore[return-value]


def _value_support_from_config(
    config: dict[str, Any] | None,
) -> tuple[float, float]:
    """Return one validated value support from the scientific configuration."""

    cfg = dict(config or {})
    support_pair = cfg.get("value_support")
    if support_pair is not None:
        if not isinstance(support_pair, (tuple, list, np.ndarray)) or len(support_pair) != 2:
            raise ValueError("value_support must contain exactly two endpoints.")
        pair_lower, pair_upper = (float(support_pair[0]), float(support_pair[1]))
        if "support_lower_bound" in cfg and cfg["support_lower_bound"] is not None:
            if not np.isclose(float(cfg["support_lower_bound"]), pair_lower):
                raise ValueError(
                    "value_support and support_lower_bound specify different lower bounds."
                )
        if "support_upper_bound" in cfg and cfg["support_upper_bound"] is not None:
            if not np.isclose(float(cfg["support_upper_bound"]), pair_upper):
                raise ValueError(
                    "value_support and support_upper_bound specify different upper bounds."
                )
        support_lower, support_upper = pair_lower, pair_upper
    else:
        lower_raw = cfg.get("support_lower_bound", VALUE_SUPPORT_LOWER)
        upper_raw = cfg.get("support_upper_bound", VALUE_SUPPORT_UPPER)
        support_lower = VALUE_SUPPORT_LOWER if lower_raw is None else float(lower_raw)
        support_upper = VALUE_SUPPORT_UPPER if upper_raw is None else float(upper_raw)

    if not (np.isfinite(support_lower) and np.isfinite(support_upper)):
        raise ValueError("Value-support endpoints must be finite.")
    if support_lower >= support_upper:
        raise ValueError("Value support must have a strictly positive width.")
    return float(support_lower), float(support_upper)


def _interior_inference_region_from_config(
    config: dict[str, Any] | None,
    *,
    required: bool = False,
) -> tuple[float, float] | None:
    """Return the fixed interior inference cutoffs, if configured."""

    cfg = dict(config or {})
    raw = cfg.get("interior_inference_region")
    if raw is None:
        if required:
            raise ValueError(
                "interior_inference_region is required for direct-CDF completion."
            )
        return None
    if not isinstance(raw, (tuple, list, np.ndarray)) or len(raw) != 2:
        raise ValueError("interior_inference_region must contain exactly two cutoffs.")
    lower, upper = float(raw[0]), float(raw[1])
    support_lower, support_upper = _value_support_from_config(cfg)
    if not (np.isfinite(lower) and np.isfinite(upper)):
        raise ValueError("Interior inference cutoffs must be finite.")
    if not (support_lower < lower < upper < support_upper):
        raise ValueError(
            "Interior inference region must lie strictly inside the value support."
        )
    return lower, upper


def _mass_completion_modes_from_config(config: dict[str, Any] | None) -> list[MassCompletion]:
    cfg = dict(config or {})
    raw_modes = cfg.get("mass_completion_modes")
    if raw_modes is None:
        raw_modes = ["normalize", "pessimistic", "optimistic"]
    if isinstance(raw_modes, str):
        raw_modes = [raw_modes]
    modes: list[MassCompletion] = []
    for raw_mode in raw_modes:
        mode = _coerce_mass_completion_mode(str(raw_mode))
        if mode not in modes:
            modes.append(mode)
    if not modes:
        modes = ["normalize"]
    return modes


def _coerce_tail_completion_metadata(
    tail_metadata: TailCompletionMetadata | dict[str, Any] | None,
    *,
    v_grid: ArrayLike,
    f_clean: ArrayLike,
) -> TailCompletionMetadata:
    v = np.asarray(v_grid, dtype=float).reshape(-1)
    f = np.asarray(f_clean, dtype=float).reshape(-1)
    if v.shape != f.shape:
        raise ValueError("v_grid and f_clean must have the same shape.")

    positive_idx = np.flatnonzero(f > 0.0)
    default_trim_low = float(v[positive_idx[0]]) if positive_idx.size else float(v[0])
    default_trim_high = float(v[positive_idx[-1]]) if positive_idx.size else float(v[-1])
    support_mass = float(_TRAPZ(f, v))
    heuristic_missing = float(max(1.0 - support_mass, 0.0))

    if isinstance(tail_metadata, TailCompletionMetadata):
        raw = {
            "lower_mass": float(tail_metadata.lower_mass),
            "upper_mass": float(tail_metadata.upper_mass),
            "trim_low": tail_metadata.trim_low,
            "trim_high": tail_metadata.trim_high,
            "support_lower_bound": float(tail_metadata.support_lower_bound),
            "support_upper_bound": float(tail_metadata.support_upper_bound),
            "source": str(tail_metadata.source),
        }
    elif tail_metadata is None:
        raw = {
            "lower_mass": 0.0,
            "upper_mass": heuristic_missing,
            "trim_low": default_trim_low,
            "trim_high": default_trim_high,
            "support_lower_bound": VALUE_SUPPORT_LOWER,
            "support_upper_bound": VALUE_SUPPORT_UPPER,
            "source": "grid_heuristic",
        }
    else:
        raw = dict(tail_metadata)

    lower_mass = raw.get("lower_mass", 0.0)
    upper_mass = raw.get("upper_mass", heuristic_missing)
    lower_mass_f = float(np.clip(float(lower_mass), 0.0, 1.0)) if lower_mass is not None else 0.0
    upper_mass_f = float(np.clip(float(upper_mass), 0.0, 1.0 - lower_mass_f)) if upper_mass is not None else heuristic_missing

    support_lower_raw = raw.get("support_lower_bound", VALUE_SUPPORT_LOWER)
    support_upper_raw = raw.get("support_upper_bound", VALUE_SUPPORT_UPPER)
    support_lower = float(support_lower_raw) if support_lower_raw is not None else VALUE_SUPPORT_LOWER
    support_upper = float(support_upper_raw) if support_upper_raw is not None else VALUE_SUPPORT_UPPER
    if not np.isfinite(support_lower):
        support_lower = VALUE_SUPPORT_LOWER
    if not np.isfinite(support_upper):
        support_upper = VALUE_SUPPORT_UPPER
    if support_upper < support_lower:
        support_upper = support_lower

    trim_low_raw = raw.get("trim_low", default_trim_low)
    trim_high_raw = raw.get("trim_high", default_trim_high)
    trim_low = float(trim_low_raw) if trim_low_raw is not None and np.isfinite(trim_low_raw) else default_trim_low
    trim_high = float(trim_high_raw) if trim_high_raw is not None and np.isfinite(trim_high_raw) else default_trim_high
    trim_low = float(np.clip(trim_low, support_lower, support_upper))
    trim_high = float(np.clip(trim_high, trim_low, support_upper))
    return TailCompletionMetadata(
        lower_mass=lower_mass_f,
        upper_mass=upper_mass_f,
        trim_low=trim_low,
        trim_high=trim_high,
        support_lower_bound=support_lower,
        support_upper_bound=support_upper,
        source=str(raw.get("source", "heuristic")),
    )


def _add_uniform_mass_interval(
    v_grid: ArrayLike,
    f_grid: ArrayLike,
    *,
    mass: float,
    interval_left: float,
    interval_right: float,
) -> tuple[np.ndarray, np.ndarray]:
    v = np.asarray(v_grid, dtype=float).reshape(-1)
    f = np.asarray(f_grid, dtype=float).reshape(-1)
    if v.shape != f.shape:
        raise ValueError("v_grid and f_grid must have the same shape.")

    mass_f = float(mass)
    if mass_f <= 0.0:
        return v, f

    left = float(interval_left)
    right = float(interval_right)
    if not np.isfinite(left) or not np.isfinite(right) or right <= left:
        raise ValueError("Mass-completion interval must be finite with positive width.")

    extra_points = np.array([left, right], dtype=float)
    v_aug = np.unique(np.concatenate([v, extra_points]))
    f_aug = np.interp(v_aug, v, f, left=0.0, right=0.0)
    mask = (v_aug >= left) & (v_aug <= right)
    f_aug[mask] = f_aug[mask] + mass_f / float(right - left)
    return v_aug, f_aug


def _prepare_completed_value_distribution(
    v_grid: ArrayLike,
    f_hat_raw: ArrayLike,
    *,
    mass_completion: MassCompletion,
    trim_q: float,
    trim_mode: str,
    tail_metadata: TailCompletionMetadata | dict[str, Any] | None = None,
) -> CompletedValueDistribution:
    """
    Build the retained continuous distribution and exact extremal tail atoms.

    The optimistic and pessimistic objects are probability measures, not
    ordinary densities.  Their omitted mass is kept as point mass at the
    maintained support endpoints or at the interior completion cutoffs.  A
    continuous approximation is constructed separately only for
    the density-based FPA equilibrium solver.
    """

    mode = _coerce_mass_completion_mode(mass_completion)
    v = np.asarray(v_grid, dtype=float).reshape(-1)
    f_raw = np.asarray(f_hat_raw, dtype=float).reshape(-1)
    if v.shape != f_raw.shape:
        raise ValueError("v_grid and f_hat_raw must have the same shape.")
    if v.size < 2:
        raise ValueError("v_grid must have at least two points.")
    if np.any(np.diff(v) <= 0):
        raise ValueError("v_grid must be strictly increasing.")

    f_clean_raw = np.where(np.isfinite(f_raw), f_raw, 0.0)
    min_density = float(np.min(f_clean_raw)) if f_clean_raw.size else 0.0
    if min_density < -1e-12:
        raise ValueError(
            f"Counterfactual density has negative values (min={min_density:.8g})."
        )
    f_clean = np.clip(f_clean_raw, 0.0, None)
    trim_applied = False
    trim_info: dict[str, Any] = {}
    if float(trim_q) > 0.0 and str(trim_mode) == "cdf-quantile":
        pre_trim_mass = float(_TRAPZ(f_clean, v))
        if np.isfinite(pre_trim_mass) and pre_trim_mass > 0.0:
            f_for_cdf = normalize_pdf_on_grid(v, f_clean)
            F_grid, _ = cdf_from_pdf_grid(v, f_for_cdf)
            lo = int(np.searchsorted(F_grid, float(trim_q), side="left"))
            hi = int(np.searchsorted(F_grid, 1.0 - float(trim_q), side="right") - 1)
            lo = int(np.clip(lo, 0, v.size - 1))
            hi = int(np.clip(hi, 0, v.size - 1))
            trim_info = {"trim_lo_idx": lo, "trim_hi_idx": hi}
            if hi > lo:
                f_trim = f_clean.copy()
                f_trim[:lo] = 0.0
                f_trim[hi + 1 :] = 0.0
                f_clean = f_trim
                trim_applied = True
        elif np.isfinite(pre_trim_mass) and pre_trim_mass == 0.0:
            trim_info = {"trim_skipped": "zero_mass_input"}

    tail_info = _coerce_tail_completion_metadata(tail_metadata, v_grid=v, f_clean=f_clean)
    support_lower = float(tail_info.support_lower_bound)
    support_upper = float(tail_info.support_upper_bound)
    trim_low = float(tail_info.trim_low if tail_info.trim_low is not None else support_lower)
    trim_high = float(tail_info.trim_high if tail_info.trim_high is not None else support_upper)

    completion_knots = (
        [support_lower, support_upper]
        if mode == "normalize"
        else [support_lower, trim_low, trim_high, support_upper]
    )
    v_aug = np.unique(
        np.concatenate([v, np.asarray(completion_knots, dtype=float)])
    )
    f_aug = np.interp(v_aug, v, f_clean, left=0.0, right=0.0)
    support_mask = (v_aug >= support_lower) & (v_aug <= support_upper)
    v_aug = v_aug[support_mask]
    f_aug = f_aug[support_mask]
    if mode != "normalize":
        interior_mask = (v_aug >= trim_low) & (v_aug <= trim_high)
        f_aug[~interior_mask] = 0.0

    support_mass = float(_TRAPZ(f_aug, v_aug))
    if not np.isfinite(support_mass):
        raise ValueError("Counterfactual density mass is not finite after cleanup/trimming.")
    if support_mass < 0.0:
        raise ValueError("Counterfactual density has negative mass after cleanup/trimming.")

    lower_target = float(tail_info.lower_mass)
    upper_target = float(tail_info.upper_mass)
    interior_target = float(tail_info.interior_mass)
    diagnostics: dict[str, Any] = {
        "mass_completion_mode": str(mode),
        "support_mass_pre_completion": float(support_mass),
        "missing_mass_target": float(max(1.0 - support_mass, 0.0)),
        "lower_truncated_mass_target": lower_target,
        "upper_truncated_mass_target": upper_target,
        "interior_mass_target": interior_target,
        "interior_lower_cutoff": float(tail_info.trim_low)
        if tail_info.trim_low is not None
        else np.nan,
        "interior_upper_cutoff": float(tail_info.trim_high)
        if tail_info.trim_high is not None
        else np.nan,
        "support_lower_bound": float(tail_info.support_lower_bound),
        "support_upper_bound": float(tail_info.support_upper_bound),
        "tail_mass_source": str(tail_info.source),
        "trim_applied": bool(trim_applied),
        "completion_representation": "continuous_normalization" if mode == "normalize" else "exact_point_masses",
        **trim_info,
    }
    if support_mass == 0.0:
        diagnostics["zero_mass_input"] = True
        diagnostics["mass_completion_fallback"] = "zero_mass_input"
        return CompletedValueDistribution(
            v_grid=v_aug,
            interior_pdf=np.zeros_like(v_aug),
            lower_atom_location=None,
            lower_atom_mass=0.0,
            upper_atom_location=None,
            upper_atom_mass=0.0,
            support_lower_bound=support_lower,
            support_upper_bound=support_upper,
            diagnostics=diagnostics,
        )

    if mode == "normalize":
        f_out = normalize_pdf_on_grid(v_aug, f_aug)
        diagnostics["mass_completion_fallback"] = (
            "support_mass_ge_one" if support_mass >= 1.0 - 1e-12 else "normalize_rescale"
        )
        _check_pdf_cdf_quality(label=f"mass_completion_{mode}", v_grid=v_aug, f_norm=f_out)
        return CompletedValueDistribution(
            v_grid=v_aug,
            interior_pdf=f_out,
            lower_atom_location=None,
            lower_atom_mass=0.0,
            upper_atom_location=None,
            upper_atom_mass=0.0,
            support_lower_bound=support_lower,
            support_upper_bound=support_upper,
            diagnostics=diagnostics,
        )

    if lower_target <= 1e-12 and upper_target <= 1e-12:
        f_out = normalize_pdf_on_grid(v_aug, f_aug)
        diagnostics["mass_completion_fallback"] = "no_tail_mass_target"
        _check_pdf_cdf_quality(label=f"mass_completion_{mode}", v_grid=v_aug, f_norm=f_out)
        return CompletedValueDistribution(
            v_grid=v_aug,
            interior_pdf=f_out,
            lower_atom_location=None,
            lower_atom_mass=0.0,
            upper_atom_location=None,
            upper_atom_mass=0.0,
            support_lower_bound=support_lower,
            support_upper_bound=support_upper,
            diagnostics=diagnostics,
        )

    interior_scale = float(interior_target / support_mass) if support_mass > 0.0 else 0.0
    diagnostics["interior_rescale_factor"] = interior_scale
    interior_pdf = np.asarray(f_aug * interior_scale, dtype=float)
    if mode == "optimistic":
        lower_location = trim_low
        upper_location = support_upper
        diagnostics["lower_tail_placement"] = "highest_value_below_interior"
        diagnostics["upper_tail_placement"] = "maximum_valuation"
    else:
        lower_location = support_lower
        upper_location = trim_high
        diagnostics["lower_tail_placement"] = "minimum_valuation"
        diagnostics["upper_tail_placement"] = "lowest_value_above_interior"
    diagnostics["lower_point_mass_location"] = float(lower_location)
    diagnostics["upper_point_mass_location"] = float(upper_location)
    diagnostics["total_mass_post_completion_pre_norm"] = float(
        _TRAPZ(interior_pdf, v_aug) + lower_target + upper_target
    )

    completed = CompletedValueDistribution(
        v_grid=v_aug,
        interior_pdf=interior_pdf,
        lower_atom_location=float(lower_location) if lower_target > 0.0 else None,
        lower_atom_mass=lower_target,
        upper_atom_location=float(upper_location) if upper_target > 0.0 else None,
        upper_atom_mass=upper_target,
        support_lower_bound=support_lower,
        support_upper_bound=support_upper,
        diagnostics=diagnostics,
    )
    if not np.isclose(completed.total_mass, 1.0, rtol=0.0, atol=1e-8):
        raise ValueError(
            "Completed distribution mass differs from one "
            f"(mass={completed.total_mass:.8g})."
        )
    return completed


def _solver_density_from_completed(
    completed: CompletedValueDistribution,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Convert exact atoms to fixed one-grid-cell, one-sided density blocks."""

    v = np.asarray(completed.v_grid, dtype=float)
    f = np.asarray(completed.interior_pdf, dtype=float)
    diagnostics = dict(completed.diagnostics)
    if completed.lower_atom_mass <= 0.0 and completed.upper_atom_mass <= 0.0:
        return v, f, diagnostics

    trim_low = float(diagnostics["interior_lower_cutoff"])
    trim_high = float(diagnostics["interior_upper_cutoff"])
    support_lower = float(completed.support_lower_bound)
    support_upper = float(completed.support_upper_bound)
    mode = str(diagnostics["mass_completion_mode"])
    if mode == "optimistic":
        lower_candidates = v[(v >= support_lower) & (v < trim_low)]
        upper_candidates = v[(v >= trim_high) & (v < support_upper)]
        if lower_candidates.size == 0 or upper_candidates.size == 0:
            raise ValueError("No grid cell is available below an optimistic completion point.")
        lower_interval = (float(lower_candidates[-1]), trim_low)
        upper_interval = (float(upper_candidates[-1]), support_upper)
    elif mode == "pessimistic":
        lower_candidates = v[(v > support_lower) & (v <= trim_low)]
        upper_candidates = v[(v > trim_high) & (v <= support_upper)]
        if lower_candidates.size == 0 or upper_candidates.size == 0:
            raise ValueError("No grid cell is available above a pessimistic completion point.")
        lower_interval = (support_lower, float(lower_candidates[0]))
        upper_interval = (trim_high, float(upper_candidates[0]))
    else:
        return v, f, diagnostics

    diagnostics["solver_atom_approximation"] = "one_sided_single_grid_cell"
    diagnostics["solver_lower_atom_approximation_width"] = float(
        lower_interval[1] - lower_interval[0]
    )
    diagnostics["solver_upper_atom_approximation_width"] = float(
        upper_interval[1] - upper_interval[0]
    )
    diagnostics["lower_completion_interval"] = [float(lower_interval[0]), float(lower_interval[1])]
    diagnostics["upper_completion_interval"] = [float(upper_interval[0]), float(upper_interval[1])]
    v_out, f_out = _add_uniform_mass_interval(
        v,
        f,
        mass=completed.lower_atom_mass,
        interval_left=lower_interval[0],
        interval_right=lower_interval[1],
    )
    v_out, f_out = _add_uniform_mass_interval(
        v_out,
        f_out,
        mass=completed.upper_atom_mass,
        interval_left=upper_interval[0],
        interval_right=upper_interval[1],
    )
    f_out = normalize_pdf_on_grid(v_out, f_out)
    diagnostics["solver_density_mass"] = float(_TRAPZ(f_out, v_out))
    return v_out, f_out, diagnostics


def _prepare_density_with_mass_completion(
    v_grid: ArrayLike,
    f_hat_raw: ArrayLike,
    *,
    mass_completion: MassCompletion,
    trim_q: float,
    trim_mode: str,
    tail_metadata: TailCompletionMetadata | dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build the continuous density consumed by the FPA solver."""

    completed = _prepare_completed_value_distribution(
        v_grid,
        f_hat_raw,
        mass_completion=mass_completion,
        trim_q=trim_q,
        trim_mode=trim_mode,
        tail_metadata=tail_metadata,
    )
    return _solver_density_from_completed(completed)


@dataclass(frozen=True)
class FitResultAdapter:
    """Normalized view over post-fit objects used by counterfactual routines."""


    v_grid: ArrayLike
    f1_hat_raw: ArrayLike
    f2_hat_raw: ArrayLike
    n1: int
    n2: int
    winner_only: bool
    tail_metadata_type1: TailCompletionMetadata
    tail_metadata_type2: TailCompletionMetadata
    primitive_cdf_type1: Any | None = None
    primitive_cdf_type2: Any | None = None




def _extract_sorted_unique_grid_with_arrays(
    v_grid_raw: Any,
    arrays_raw: list[Any],
) -> tuple[ArrayLike, list[ArrayLike]]:
    v_grid = np.asarray(v_grid_raw, dtype=float).reshape(-1)
    if v_grid.size < 2:
        raise ValueError("v_grid must have at least two points.")


    arrays = [np.asarray(arr, dtype=float).reshape(-1) for arr in arrays_raw]
    for arr in arrays:
        if arr.shape != v_grid.shape:
            raise ValueError("All density arrays must match v_grid shape.")


    order = np.argsort(v_grid)
    v_grid = v_grid[order]
    arrays = [arr[order] for arr in arrays]


    uniq_v, inv = np.unique(v_grid, return_inverse=True)
    if uniq_v.size != v_grid.size:
        counts = np.bincount(inv).astype(float)
        collapsed_arrays = []
        for arr in arrays:
            sums = np.zeros_like(uniq_v, dtype=float)
            np.add.at(sums, inv, arr)
            collapsed_arrays.append(sums / np.maximum(counts, 1.0))
        v_grid = uniq_v
        arrays = collapsed_arrays


    if np.any(np.diff(v_grid) <= 0):
        raise ValueError("v_grid must be strictly increasing after preprocessing.")
    return v_grid, arrays




def _tail_metadata_for_type(
    *,
    fit_result: Any,
    config: dict[str, Any] | None,
    type_id: int,
    v_grid: ArrayLike,
    f_raw: ArrayLike,
) -> TailCompletionMetadata:
    cfg = dict(config or {})
    support_lower, support_upper = _value_support_from_config(cfg)
    inference_region = _interior_inference_region_from_config(cfg)
    if inference_region is not None:
        primitive_map = getattr(fit_result, "primitive_cdf_by_type", None) or {}
        primitive_cdf = primitive_map.get(type_id)
        if primitive_cdf is None or not callable(getattr(primitive_cdf, "cdf", None)):
            raise ValueError(
                "The fitted winner-only estimator does not expose the direct "
                f"primitive product-limit CDF for type {type_id}."
            )

        lower_cutoff, upper_cutoff = inference_region
        reliable_map = getattr(fit_result, "reliable_value_bounds_by_type", None) or {}
        reliable_raw = reliable_map.get(type_id, getattr(primitive_cdf, "reliable_bounds", None))
        if not (
            isinstance(reliable_raw, (tuple, list, np.ndarray))
            and len(reliable_raw) == 2
            and np.all(np.isfinite(np.asarray(reliable_raw, dtype=float)))
        ):
            raise ValueError(
                f"Type {type_id} has no finite estimator reliability region."
            )
        reliable_lower, reliable_upper = float(reliable_raw[0]), float(reliable_raw[1])
        if reliable_lower >= reliable_upper:
            raise ValueError(
                f"Type {type_id} has an invalid estimator reliability region: "
                f"[{reliable_lower}, {reliable_upper}]."
            )
        require_containment = bool(
            cfg.get("require_inference_region_within_reliable_bounds", True)
        )
        if require_containment and (
            reliable_lower > lower_cutoff + 1e-12
            or reliable_upper < upper_cutoff - 1e-12
        ):
            raise ValueError(
                f"Type {type_id} estimator reliability region "
                f"[{reliable_lower:.8g}, {reliable_upper:.8g}] does not contain "
                f"the fixed interior inference region "
                f"[{lower_cutoff:.8g}, {upper_cutoff:.8g}]."
            )

        lower_level = float(primitive_cdf.cdf(np.nextafter(lower_cutoff, -np.inf)))
        upper_level = float(primitive_cdf.cdf(upper_cutoff))
        if not (
            np.isfinite(lower_level)
            and np.isfinite(upper_level)
            and -1e-12 <= lower_level <= upper_level + 1e-12
            and upper_level <= 1.0 + 1e-12
        ):
            raise ValueError(
                f"Type {type_id} primitive CDF is invalid at the fixed cutoffs: "
                f"F(lower)={lower_level}, F(upper)={upper_level}."
            )
        return TailCompletionMetadata(
            lower_mass=float(np.clip(lower_level, 0.0, 1.0)),
            upper_mass=float(np.clip(1.0 - upper_level, 0.0, 1.0)),
            trim_low=float(lower_cutoff),
            trim_high=float(upper_cutoff),
            support_lower_bound=float(support_lower),
            support_upper_bound=float(support_upper),
            source="product_limit_cdf_fixed_inference_region",
        )

    tail_map = getattr(fit_result, "counterfactual_tail_masses_by_type", None) or {}
    padded_trim_map = getattr(fit_result, "trim_pseudo_bounds_padded_by_type", None) or {}
    raw_trim_map = getattr(fit_result, "trim_pseudo_bounds_by_type", None) or {}
    tail_entry = tail_map.get(type_id)
    trim_entry = padded_trim_map.get(type_id)
    if not (
        isinstance(trim_entry, (tuple, list))
        and len(trim_entry) == 2
        and np.all(np.isfinite(np.asarray(trim_entry, dtype=float)))
    ):
        trim_entry = raw_trim_map.get(type_id)

    raw: dict[str, Any] = {
        "support_lower_bound": support_lower,
        "support_upper_bound": support_upper,
        "source": "heuristic",
    }
    if isinstance(tail_entry, dict):
        raw.update(tail_entry)
        raw["source"] = str(tail_entry.get("source", "estimator_recorded"))
    if isinstance(trim_entry, (tuple, list)) and len(trim_entry) == 2:
        raw.setdefault("trim_low", trim_entry[0])
        raw.setdefault("trim_high", trim_entry[1])
    return _coerce_tail_completion_metadata(raw, v_grid=v_grid, f_clean=f_raw)


def adapt_fit_result(
    fit_result: Any,
    data: Any = None,
    config: dict | None = None,
) -> FitResultAdapter:
    """
    Adapt the two-type estimator to the counterfactual interface.

    The estimator must expose the project's canonical fields:
    - `v_grid`
    - `f1_on_v_grid`, `f2_on_v_grid`
    - `n1`, `n2`, and `winner_only`


    Counterfactuals are restricted to heterogeneous winner-only fits.
    """


    del data
    cfg = dict(config or {})
    v_grid_raw = getattr(fit_result, "v_grid", None)
    f1_raw = getattr(fit_result, "f1_on_v_grid", None)
    f2_raw = getattr(fit_result, "f2_on_v_grid", None)
    n1_raw = getattr(fit_result, "n1", None)
    n2_raw = getattr(fit_result, "n2", None)
    winner_only_raw = getattr(fit_result, "winner_only", None)
    primitive_map = getattr(fit_result, "primitive_cdf_by_type", None) or {}


    missing: list[str] = []
    if v_grid_raw is None:
        missing.append("v_grid")
    if f1_raw is None:
        missing.append("f1_on_v_grid")
    if f2_raw is None:
        missing.append("f2_on_v_grid")
    if n1_raw is None:
        missing.append("n1")
    if n2_raw is None:
        missing.append("n2")
    if winner_only_raw is None:
        missing.append("winner_only")
    if missing:
        raise ValueError(f"fit_result is missing required fields: {', '.join(missing)}")


    v_grid, (f1_hat_raw, f2_hat_raw) = _extract_sorted_unique_grid_with_arrays(
        v_grid_raw,
        [f1_raw, f2_raw],
    )
    n1 = int(n1_raw)
    n2 = int(n2_raw)
    if n1 < 1 or n2 < 1:
        raise ValueError("n1 and n2 must be positive integers.")


    winner_only = bool(winner_only_raw)
    if not winner_only:
        raise NotImplementedError(
            "Counterfactuals are implemented only for heterogeneous winner-only fits."
        )

    tail_metadata_type1 = _tail_metadata_for_type(
        fit_result=fit_result,
        config=cfg,
        type_id=1,
        v_grid=v_grid,
        f_raw=f1_hat_raw,
    )
    tail_metadata_type2 = _tail_metadata_for_type(
        fit_result=fit_result,
        config=cfg,
        type_id=2,
        v_grid=v_grid,
        f_raw=f2_hat_raw,
    )


    return FitResultAdapter(
        v_grid=v_grid,
        f1_hat_raw=f1_hat_raw,
        f2_hat_raw=f2_hat_raw,
        n1=n1,
        n2=n2,
        winner_only=winner_only,
        tail_metadata_type1=tail_metadata_type1,
        tail_metadata_type2=tail_metadata_type2,
        primitive_cdf_type1=primitive_map.get(1),
        primitive_cdf_type2=primitive_map.get(2),
    )




def _extract_winning_bids(data: Any) -> ArrayLike | None:
    if not isinstance(data, pd.DataFrame) or "winning_bid" not in data.columns:
        return None
    bids = data["winning_bid"].to_numpy(dtype=float).reshape(-1)
    return bids[np.isfinite(bids)]




def normalize_pdf_on_grid(v_grid: ArrayLike, f_raw: ArrayLike) -> ArrayLike:
    """
    Normalize a raw PDF on a grid.


    Steps:
    1) replace non-finite values with 0
    2) clip negatives to 0
    3) integrate via trapezoid
    4) divide by mass
    """


    v = np.asarray(v_grid, dtype=float).reshape(-1)
    f = np.asarray(f_raw, dtype=float).reshape(-1)
    if v.shape != f.shape:
        raise ValueError("v_grid and f_raw must have the same shape.")
    if v.size < 2:
        raise ValueError("v_grid must have at least two points.")
    if np.any(np.diff(v) <= 0):
        raise ValueError("v_grid must be strictly increasing.")


    f = np.where(np.isfinite(f), f, 0.0)
    f = np.clip(f, 0.0, None)
    mass = float(_TRAPZ(f, v))
    if not np.isfinite(mass) or mass <= 0.0:
        raise ValueError("Raw density has non-positive mass on grid; cannot normalize.")
    f_norm = f / mass


    # Numerical guardrail: enforce proper normalization even under coarse grids.
    norm_mass = float(_TRAPZ(f_norm, v))
    if not np.isfinite(norm_mass) or norm_mass <= 0.0:
        raise ValueError("Normalized density has non-positive mass on grid.")
    if not np.isclose(norm_mass, 1.0, rtol=0.0, atol=1e-8):
        _warn_distribution_check(
            "Normalized density mass differs from 1 after scaling; applying corrective renormalization."
        )
        f_norm = f_norm / norm_mass


    _check_pdf_cdf_quality(label="normalize_pdf_on_grid", v_grid=v, f_norm=f_norm)
    return f_norm




def cdf_from_pdf_grid(
    v_grid: ArrayLike,
    f_norm: ArrayLike,
) -> tuple[ArrayLike, Callable[[ArrayLike], ArrayLike]]:
    """
    Build CDF values and callable from a normalized grid PDF.
    """


    v = np.asarray(v_grid, dtype=float).reshape(-1)
    f = np.asarray(f_norm, dtype=float).reshape(-1)
    if v.shape != f.shape:
        raise ValueError("v_grid and f_norm must have the same shape.")
    if v.size < 2:
        raise ValueError("v_grid must have at least two points.")
    if np.any(np.diff(v) <= 0):
        raise ValueError("v_grid must be strictly increasing.")


    dx = np.diff(v)
    increments = 0.5 * (f[:-1] + f[1:]) * dx
    F_grid = np.concatenate(([0.0], np.cumsum(increments)))
    total = float(F_grid[-1])
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("Normalized PDF integrates to non-positive mass.")
    if not np.isclose(total, 1.0, rtol=0.0, atol=1e-8):
        _warn_distribution_check(
            f"CDF mass check failed before endpoint normalization (mass={total:.8g}); rescaling CDF."
        )
    F_grid = F_grid / total
    F_grid = np.maximum.accumulate(np.clip(F_grid, 0.0, 1.0))
    F_grid[-1] = 1.0
    F_grid[0] = 0.0


    _check_pdf_cdf_quality(label="cdf_from_pdf_grid", v_grid=v, f_norm=f, F_grid=F_grid)


    def F_callable(x: ArrayLike) -> ArrayLike:
        x_arr = np.asarray(x, dtype=float)
        return np.interp(x_arr, v, F_grid, left=0.0, right=1.0)


    return F_grid, F_callable




def trim_grid(
    x: ArrayLike,
    f: ArrayLike,
    *,
    mass_epsilon: float = 1e-6,
    density_floor: float = 1e-12,
    min_points: int = 50,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Trim low-density tails on a 1D grid while preserving a contiguous support.
    """


    x_arr = np.asarray(x, dtype=float).reshape(-1)
    f_arr = np.asarray(f, dtype=float).reshape(-1)
    if x_arr.shape != f_arr.shape:
        raise ValueError("x and f must have the same shape.")
    if x_arr.size < 2:
        raise ValueError("x must have at least two points.")
    if np.any(np.diff(x_arr) <= 0):
        raise ValueError("x must be strictly increasing.")


    f_clip = np.clip(np.where(np.isfinite(f_arr), f_arr, 0.0), 0.0, None)
    dx = np.diff(x_arr)
    avg = 0.5 * (f_clip[:-1] + f_clip[1:])
    seg_mass = avg * dx
    total_mass = float(np.sum(seg_mass))
    min_keep = int(np.clip(int(min_points), 2, x_arr.size))


    if not np.isfinite(total_mass) or total_mass <= 0.0:
        return x_arr, f_clip, {
            "trimmed": False,
            "reason": "nonpositive_mass",
            "i_left": 0,
            "i_right": int(x_arr.size - 1),
            "x_min_pre": float(x_arr[0]),
            "x_max_pre": float(x_arr[-1]),
            "x_min_post": float(x_arr[0]),
            "x_max_post": float(x_arr[-1]),
            "total_mass_pre": total_mass,
        }


    left_cum = np.concatenate(([0.0], np.cumsum(seg_mass)))
    right_cum = np.concatenate(([0.0], np.cumsum(seg_mass[::-1])))


    i_left = int(np.searchsorted(left_cum, float(mass_epsilon), side="left"))
    i_right_from_end = int(np.searchsorted(right_cum, float(mass_epsilon), side="left"))
    i_right = int(x_arr.size - 1 - i_right_from_end)


    i_left = int(np.clip(i_left, 0, x_arr.size - 1))
    i_right = int(np.clip(i_right, 0, x_arr.size - 1))
    if i_right < i_left:
        i_left, i_right = 0, int(x_arr.size - 1)


    while i_left < i_right and f_clip[i_left] < float(density_floor):
        i_left += 1
    while i_right > i_left and f_clip[i_right] < float(density_floor):
        i_right -= 1


    if (i_right - i_left + 1) < min_keep:
        mid = x_arr.size // 2
        half = min_keep // 2
        i_left = max(0, mid - half)
        i_right = min(x_arr.size - 1, i_left + min_keep - 1)
        i_left = max(0, i_right - min_keep + 1)


    x_trim = x_arr[i_left : i_right + 1]
    f_trim = f_clip[i_left : i_right + 1]
    trimmed = bool(i_left > 0 or i_right < x_arr.size - 1)
    return x_trim, f_trim, {
        "trimmed": trimmed,
        "i_left": int(i_left),
        "i_right": int(i_right),
        "x_min_pre": float(x_arr[0]),
        "x_max_pre": float(x_arr[-1]),
        "x_min_post": float(x_trim[0]),
        "x_max_post": float(x_trim[-1]),
        "total_mass_pre": total_mass,
        "mass_epsilon": float(mass_epsilon),
        "density_floor": float(density_floor),
        "min_points": int(min_keep),
    }




def trim_density_support(
    v_grid: ArrayLike,
    f1_norm: ArrayLike,
    f2_norm: ArrayLike,
    *,
    mass_epsilon: float = 1e-6,
    density_floor: float = 1e-12,
    min_points: int = 50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Jointly trim two type-specific value densities on a shared contiguous support.
    """


    v = np.asarray(v_grid, dtype=float).reshape(-1)
    f1 = np.asarray(f1_norm, dtype=float).reshape(-1)
    f2 = np.asarray(f2_norm, dtype=float).reshape(-1)
    if v.shape != f1.shape or v.shape != f2.shape:
        raise ValueError("v_grid, f1_norm, and f2_norm must share the same shape.")
    if v.size < 2:
        raise ValueError("v_grid must have at least two points.")
    if np.any(np.diff(v) <= 0):
        raise ValueError("v_grid must be strictly increasing.")


    f1_pos = np.clip(np.where(np.isfinite(f1), f1, 0.0), 0.0, None)
    f2_pos = np.clip(np.where(np.isfinite(f2), f2, 0.0), 0.0, None)
    combined = np.maximum(f1_pos, f2_pos)


    _, _, trim_diag = trim_grid(
        v,
        combined,
        mass_epsilon=mass_epsilon,
        density_floor=density_floor,
        min_points=min_points,
    )
    i_left = int(trim_diag["i_left"])
    i_right = int(trim_diag["i_right"])


    v_trim = v[i_left : i_right + 1]
    f1_trim_raw = f1_pos[i_left : i_right + 1]
    f2_trim_raw = f2_pos[i_left : i_right + 1]
    if v_trim.size < 2:
        raise ValueError("Trimmed support is degenerate.")


    f1_trim = normalize_pdf_on_grid(v_trim, f1_trim_raw)
    f2_trim = normalize_pdf_on_grid(v_trim, f2_trim_raw)
    diag: dict[str, Any] = dict(trim_diag)
    diag.update(
        {
            "mass_type1_pre_trim_window": float(_TRAPZ(f1_trim_raw, v_trim)),
            "mass_type2_pre_trim_window": float(_TRAPZ(f2_trim_raw, v_trim)),
            "mass_type1_post": float(_TRAPZ(f1_trim, v_trim)),
            "mass_type2_post": float(_TRAPZ(f2_trim, v_trim)),
        }
    )
    return v_trim, f1_trim, f2_trim, diag




def expected_spa_revenue_two_types_from_cdfs(
    v_grid: ArrayLike,
    F1: Callable[[ArrayLike], ArrayLike],
    F2: Callable[[ArrayLike], ArrayLike],
    n1: int,
    n2: int,
) -> float:
    """
    Compute SPA expected revenue as E[second-highest value].


    Formula:
      F_S(v) = P(S <= v) = P(at most one bidder > v)
             = F1(v)^n1 F2(v)^n2
               + n1 (1-F1(v)) F1(v)^(n1-1) F2(v)^n2
               + n2 (1-F2(v)) F2(v)^(n2-1) F1(v)^n1


      E[S] = ∫ (1 - F_S(v)) dv
    """


    v = np.asarray(v_grid, dtype=float).reshape(-1)
    if np.any(np.diff(v) <= 0):
        raise ValueError("v_grid must be strictly increasing.")
    F1v = np.clip(np.asarray(F1(v), dtype=float), 0.0, 1.0)
    F2v = np.clip(np.asarray(F2(v), dtype=float), 0.0, 1.0)


    fs = (
        (F1v**n1) * (F2v**n2)
        + n1 * (1.0 - F1v) * (F1v ** max(n1 - 1, 0)) * (F2v**n2)
        + n2 * (1.0 - F2v) * (F2v ** max(n2 - 1, 0)) * (F1v**n1)
    )
    integrand = np.clip(1.0 - fs, 0.0, None)
    v_min = float(v[0])
    return v_min + float(_TRAPZ(integrand, v))


def expected_spa_revenue_two_types_from_completed_distributions(
    distribution1: CompletedValueDistribution,
    distribution2: CompletedValueDistribution,
    n1: int,
    n2: int,
) -> float:
    """Compute SPA revenue without smearing completed point masses across grid cells."""

    support_lower = float(
        min(distribution1.support_lower_bound, distribution2.support_lower_bound)
    )
    support_upper = float(
        max(distribution1.support_upper_bound, distribution2.support_upper_bound)
    )
    knots = np.unique(
        np.concatenate(
            [
                np.asarray(distribution1.v_grid, dtype=float),
                np.asarray(distribution2.v_grid, dtype=float),
                np.asarray(
                    [
                        support_lower,
                        support_upper,
                        distribution1.lower_atom_location,
                        distribution1.upper_atom_location,
                        distribution2.lower_atom_location,
                        distribution2.upper_atom_location,
                    ],
                    dtype=float,
                ),
            ]
        )
    )
    knots = knots[np.isfinite(knots) & (knots >= support_lower) & (knots <= support_upper)]
    if knots.size < 2:
        raise ValueError("Completed SPA support has fewer than two distinct points.")

    def _second_highest_survival(F1v: ArrayLike, F2v: ArrayLike) -> ArrayLike:
        F1_arr = np.clip(np.asarray(F1v, dtype=float), 0.0, 1.0)
        F2_arr = np.clip(np.asarray(F2v, dtype=float), 0.0, 1.0)
        fs = (
            (F1_arr**n1) * (F2_arr**n2)
            + n1 * (1.0 - F1_arr) * (F1_arr ** max(n1 - 1, 0)) * (F2_arr**n2)
            + n2 * (1.0 - F2_arr) * (F2_arr ** max(n2 - 1, 0)) * (F1_arr**n1)
        )
        return np.clip(1.0 - fs, 0.0, None)

    segment_left = knots[:-1]
    segment_right = knots[1:]
    survival_left = _second_highest_survival(
        distribution1.cdf(segment_left, include_atoms_at_x=True),
        distribution2.cdf(segment_left, include_atoms_at_x=True),
    )
    survival_right = _second_highest_survival(
        distribution1.cdf(segment_right, include_atoms_at_x=False),
        distribution2.cdf(segment_right, include_atoms_at_x=False),
    )
    area = np.sum(
        0.5 * (survival_left + survival_right) * (segment_right - segment_left)
    )
    return support_lower + float(area)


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




def expected_fpa_revenue_two_types_from_bid_cdfs(
    b_grid: ArrayLike,
    G1: Callable[[ArrayLike], ArrayLike],
    G2: Callable[[ArrayLike], ArrayLike],
    n1: int,
    n2: int,
) -> float:
    """
    Compute FPA expected revenue E[max bid] from type bid CDFs.


    G_max(b) = G1(b)^n1 * G2(b)^n2
    E[max bid] = ∫ (1 - G_max(b)) db
    """


    b = np.asarray(b_grid, dtype=float).reshape(-1)
    if np.any(np.diff(b) <= 0):
        raise ValueError("b_grid must be strictly increasing.")
    G1b = np.clip(np.asarray(G1(b), dtype=float), 0.0, 1.0)
    G2b = np.clip(np.asarray(G2(b), dtype=float), 0.0, 1.0)
    gmax = (G1b**n1) * (G2b**n2)
    integrand = np.clip(1.0 - gmax, 0.0, None)
    b_min = float(b[0])
    return b_min + float(_TRAPZ(integrand, b))




def _validate_fpa_bid_values(
    v: ArrayLike, bids: ArrayLike, *, strategy_tolerance: float = 1e-5,
) -> dict[str, Any]:
    """Measure violations without changing bids; reject values beyond tolerance."""
    if v.ndim != 1 or v.size < 2 or np.any(~np.isfinite(v)) or np.any(np.diff(v) <= 0):
        raise ValueError("FPA strategy requires a finite increasing value grid.")
    if bids.shape != v.shape:
        raise ValueError("beta(v_grid) must return an array with the same shape as v_grid.")
    if np.any(~np.isfinite(bids)):
        raise ValueError("FPA strategy contains nonfinite bids.")
    if not np.isfinite(strategy_tolerance) or strategy_tolerance < 0:
        raise ValueError("solver_strategy_tolerance must be finite and nonnegative.")
    tolerance = float(strategy_tolerance) * float(v[-1] - v[0])
    # Bids may be negative on a negative value support. The common lower
    # support endpoint, rather than zero, is the economic lower bound.
    below_support = np.maximum(float(v[0]) - bids, 0.0)
    above_value = np.maximum(bids - v, 0.0)
    # Running peaks measure the largest downward excursion, including a series
    # of small declines. They are never substituted for the actual bids.
    decreases = np.maximum.accumulate(bids) - bids
    violation = np.maximum.reduce([below_support, above_value, decreases])
    diagnostics = {
        "has_economic_violation": bool(np.any(below_support > 0) or np.any(above_value > 0)),
        "has_monotonicity_violation": bool(np.any(decreases > 0)),
        "max_negative_bid": float(np.max(np.maximum(-bids, 0.0))),
        "max_bid_below_support": float(np.max(below_support)),
        "max_bid_above_value": float(np.max(above_value)),
        "max_monotonicity_violation": float(np.max(decreases)),
        "max_strategy_violation": float(np.max(violation)),
        "max_boundary_strategy_violation": float(np.max(violation[[0, -1]])),
        "max_interior_strategy_violation": float(np.max(violation[1:-1], initial=0.0)),
        "strategy_tolerance": tolerance,
    }
    if diagnostics["max_strategy_violation"] > tolerance:
        raise ValueError(
            "FPA strategy violates economic bounds or monotonicity: "
            f"bid_below_support={diagnostics['max_bid_below_support']:.6g}, "
            f"bid_above_value={diagnostics['max_bid_above_value']:.6g}, "
            f"monotonicity_drop={diagnostics['max_monotonicity_violation']:.6g}, "
            f"tolerance={tolerance:.6g}."
        )
    return diagnostics


def bid_cdf_from_value_pdf_and_strategy(
    v_grid: ArrayLike,
    f_norm: ArrayLike,
    beta: Callable[[ArrayLike], ArrayLike],
    *,
    strategy_tolerance: float = 1e-5,
) -> tuple[ArrayLike, ArrayLike, Callable[[ArrayLike], ArrayLike]]:
    """
    Build G(b)=P(beta(V)<=b) from piecewise-linear PDFs and strategies.

    Integrate PDF segments over the strategy preimage, including flat-strategy
    atoms. An atomless primitive with a strictly increasing strategy has zero
    CDF at its lowest bid. Bids are used unchanged. Nonfinite bids and economic/monotonicity violations
    beyond ``strategy_tolerance`` times the value range raise an error. Smaller
    violations emit a warning; no observations or probability mass are dropped.
    """


    v = np.asarray(v_grid, dtype=float).reshape(-1)
    f = normalize_pdf_on_grid(v, f_norm)
    segment_mass = 0.5 * (f[:-1] + f[1:]) * np.diff(v)
    levels = np.r_[0.0, np.cumsum(segment_mass)]
    levels /= levels[-1]
    b_vals = np.asarray(beta(v), dtype=float)
    diagnostics = _validate_fpa_bid_values(v, b_vals, strategy_tolerance=strategy_tolerance)
    roundoff = 64 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(v))))
    if diagnostics["max_strategy_violation"] > roundoff:
        warnings.warn(
            "FPA strategy has economic or monotonicity violations within numerical "
            f"tolerance (maximum={diagnostics['max_strategy_violation']:.6g}); bids are unchanged.",
            RuntimeWarning, stacklevel=2,
        )
    def G_callable(x: ArrayLike) -> ArrayLike:
        x_arr = np.asarray(x, dtype=float)
        flat_x = x_arr.reshape(-1)
        if np.all(np.diff(b_vals) >= 0):
            # Integrate the piecewise-linear PDF over beta's preimage. Using
            # side='right' includes the complete atom of any flat strategy
            # segment at its bid, without assigning endpoint quadrature mass.
            index = np.searchsorted(b_vals, flat_x, side="right") - 1
            out = np.where(index < 0, 0.0, 1.0)
            inside = (index >= 0) & (index < v.size - 1)
            i = index[inside]
            t = (flat_x[inside] - b_vals[i]) / (b_vals[i + 1] - b_vals[i])
            out[inside] = levels[i] + (v[i + 1] - v[i]) * (
                f[i] * t + 0.5 * (f[i + 1] - f[i]) * t * t
            )
        else:
            # A tolerated numerical decrease is still pushed forward unchanged.
            # Sum each segment's exact preimage rather than sorting PDF weights.
            out = np.zeros_like(flat_x)
            for i, db in enumerate(np.diff(b_vals)):
                if db == 0:
                    out += segment_mass[i] * (flat_x >= b_vals[i])
                else:
                    t = np.clip((flat_x - b_vals[i]) / db, 0.0, 1.0)
                    partial = (v[i + 1] - v[i]) * (
                        f[i] * t + 0.5 * (f[i + 1] - f[i]) * t * t
                    )
                    out += partial if db > 0 else segment_mass[i] - partial
        return np.where(np.isnan(flat_x), np.nan, np.clip(out, 0.0, 1.0)).reshape(x_arr.shape)

    b_unique = np.unique(b_vals)
    G_unique = G_callable(b_unique)
    return b_unique, G_unique, G_callable




def expected_fpa_revenue_two_types_from_value_pdfs_and_strategies(
    v_grid: ArrayLike,
    f1_norm: ArrayLike,
    f2_norm: ArrayLike,
    beta1: Callable[[ArrayLike], ArrayLike],
    beta2: Callable[[ArrayLike], ArrayLike],
    n1: int,
    n2: int,
    *,
    strategy_tolerance: float = 1e-5,
) -> float:
    """
    Compute FPA expected revenue E[max bid] deterministically from value PDFs and
    equilibrium bid strategies.
    """


    b1_grid, _, G1 = bid_cdf_from_value_pdf_and_strategy(
        v_grid, f1_norm, beta1, strategy_tolerance=strategy_tolerance,
    )
    b2_grid, _, G2 = bid_cdf_from_value_pdf_and_strategy(
        v_grid, f2_norm, beta2, strategy_tolerance=strategy_tolerance,
    )
    b_grid = np.unique(np.concatenate([b1_grid, b2_grid]))
    if n1 < 1 or n2 < 1 or int(n1) != n1 or int(n2) != n2:
        raise ValueError("Bidder counts must be positive integers.")
    if b_grid.size == 1:
        return float(b_grid[0])
    # Between strategy knots each CDF is quadratic (linear PDFs and bids).
    # Gauss-Legendre with N+1 nodes integrates their product exactly up to
    # roundoff. Interior nodes also handle flat-strategy atoms without smearing.
    nodes, weights = np.polynomial.legendre.leggauss(int(n1 + n2) + 1)
    half_width = 0.5 * np.diff(b_grid)
    points = 0.5 * (b_grid[:-1] + b_grid[1:])[:, None] + half_width[:, None] * nodes
    survival = 1.0 - G1(points) ** n1 * G2(points) ** n2
    return float(b_grid[0] + np.sum(half_width * (np.clip(survival, 0.0, 1.0) @ weights)))




@dataclass(frozen=True)
class SharedNormalizedPrimitives:
    """One explicitly prepared economy, shared across mechanisms and counts."""

    v_grid: np.ndarray
    f1_pdf: np.ndarray
    f2_pdf: np.ndarray
    cdf1: Callable[[ArrayLike], ArrayLike]
    cdf2: Callable[[ArrayLike], ArrayLike]
    diagnostics: dict[str, Any]


def prepare_shared_normalized_primitives(
    v_grid: ArrayLike,
    f1_raw: ArrayLike,
    f2_raw: ArrayLike,
    *,
    config: dict | None = None,
) -> SharedNormalizedPrimitives:
    """Normalize and clean support once; never adapt the economy to solver success.

    Normalization deliberately assigns all probability to the retained density.
    The absolute product-limit CDF and its lower-tail mass are separate objects.
    Additional convolution smoothing is disabled by default.
    """
    cfg = dict(config or {})
    v = np.asarray(v_grid, dtype=float).reshape(-1)
    raw = [np.asarray(f, dtype=float).reshape(-1) for f in (f1_raw, f2_raw)]
    if v.size < 5 or np.any(~np.isfinite(v)) or np.any(np.diff(v) <= 0):
        raise ValueError("Shared normalization requires an increasing finite grid of at least five points.")
    if any(f.shape != v.shape or np.any(~np.isfinite(f)) or np.any(f < -1e-12) for f in raw):
        raise ValueError("Shared normalization requires finite nonnegative densities on the common grid.")
    lower, upper = _value_support_from_config(cfg)
    if v[0] > lower or v[-1] < upper:
        raise ValueError("Density grid must cover the maintained value support.")
    v_out = np.unique(np.r_[lower, v[(v > lower) & (v < upper)], upper])
    if v_out.size < 5:
        raise ValueError("Maintained value support contains too few density grid points.")
    pdfs = [np.interp(v_out, v, np.maximum(f, 0.0)) for f in raw]
    initial_masses = [float(_TRAPZ(f, v_out)) for f in pdfs]
    pdfs = [normalize_pdf_on_grid(v_out, f) for f in pdfs]
    passes = cfg.get("normalization_smoothing_passes", 0)
    if not isinstance(passes, (int, np.integer)) or passes < 0:
        raise ValueError("normalization_smoothing_passes must be a nonnegative integer.")
    kernel = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9.0
    for _ in range(int(passes)):
        pdfs = [normalize_pdf_on_grid(v_out, np.convolve(f, kernel, mode="same")) for f in pdfs]
    epsilon = float(cfg.get("trim_mass_epsilon", 1e-5))
    floor = float(cfg.get("trim_density_floor", 1e-12))
    if not np.isfinite(epsilon) or not 0 <= epsilon < 0.5 or not np.isfinite(floor) or floor < 0:
        raise ValueError("Shared support-cleanup thresholds are invalid.")
    if epsilon > 0 or floor > 0:
        v_out, f1, f2, trim_diag = trim_density_support(
            v_out, *pdfs, mass_epsilon=epsilon, density_floor=floor,
            min_points=int(cfg.get("trim_min_points", 50)),
        )
    else:
        f1, f2 = pdfs
        trim_diag = {"trimmed": False, "mass_type1_pre_trim_window": 1.0,
                     "mass_type2_pre_trim_window": 1.0}
    # The equilibrium algorithm requires a common interval with positive PDFs.
    # Select this economy before any solve, identically for every composition.
    # Intersecting type-specific quantile windows can remove more than q per type.
    q = float(cfg.get("normalization_quantile_trim", 0.001))
    if not np.isfinite(q) or not 0 <= q < 0.5:
        raise ValueError("normalization_quantile_trim must lie in [0, 0.5).")
    filter_disabled = q == 0 and epsilon == 0 and floor == 0
    if filter_disabled:
        # Full-support oracle calls must retain zero-density endpoints as well.
        # Unsupported interior zeros are an FPA-specific failure, not an SPA one.
        keep = np.ones(v_out.size, dtype=bool)
    else:
        positive = (f1 > floor) & (f2 > floor)
        if not np.any(positive):
            raise ValueError("Normalized densities have no common positive support.")
        F1_grid, _ = cdf_from_pdf_grid(v_out, f1)
        F2_grid, _ = cdf_from_pdf_grid(v_out, f2)
        common_low = max(float(v_out[positive][0]), float(np.interp(q, F1_grid, v_out)),
                         float(np.interp(q, F2_grid, v_out)))
        common_high = min(float(v_out[positive][-1]), float(np.interp(1 - q, F1_grid, v_out)),
                          float(np.interp(1 - q, F2_grid, v_out)))
        keep = (v_out >= common_low) & (v_out <= common_high)
        if np.sum(keep) < 5 or not np.all(positive[keep]):
            raise ValueError("Shared quantile interval is degenerate or contains a zero-density gap.")
    common_masses = [float(_TRAPZ(f[keep], v_out[keep])) for f in (f1, f2)]
    v_out = v_out[keep]
    f1 = normalize_pdf_on_grid(v_out, f1[keep])
    f2 = normalize_pdf_on_grid(v_out, f2[keep])
    _, F1 = cdf_from_pdf_grid(v_out, f1)
    _, F2 = cdf_from_pdf_grid(v_out, f2)
    fingerprint = hashlib.sha256()
    for arr in (v_out, f1, f2):
        fingerprint.update(np.asarray(arr, dtype="<f8").tobytes())
    diagnostics = {
        "representation": "shared_smoothed_normalized_density" if passes else "shared_normalized_density",
        "smoothing_passes": int(passes), "smoothing_kernel": kernel.tolist(),
        "normalization_quantile_trim": q,
        "support_filter_disabled": filter_disabled,
        "raw_support_mass_type1": initial_masses[0], "raw_support_mass_type2": initial_masses[1],
        "support_lower": float(v_out[0]), "support_upper": float(v_out[-1]),
        "removed_mass_type1": 1.0 - float(trim_diag["mass_type1_pre_trim_window"]) * common_masses[0],
        "removed_mass_type2": 1.0 - float(trim_diag["mass_type2_pre_trim_window"]) * common_masses[1],
        "common_support_mass_type1": common_masses[0], "common_support_mass_type2": common_masses[1],
        "trim": trim_diag, "fingerprint": fingerprint.hexdigest(),
    }
    for arr in (v_out, f1, f2):
        arr.setflags(write=False)
    return SharedNormalizedPrimitives(v_out, f1, f2, F1, F2, diagnostics)


def _validate_shared_fpa_strategies(
    primitives: SharedNormalizedPrimitives, beta1: Callable, beta2: Callable,
    n1: int, n2: int, cfg: dict,
) -> dict[str, Any]:
    """Validate unchanged strategies and check profitable grid deviations."""
    v = primitives.v_grid
    scale = max(float(v[-1] - v[0]), 1e-12)
    relative_tolerance = float(cfg.get("solver_strategy_tolerance", 1e-5))
    bids = [np.asarray(beta(v), dtype=float) for beta in (beta1, beta2)]
    checks = [_validate_fpa_bid_values(v, b, strategy_tolerance=relative_tolerance) for b in bids]
    for b, F in zip(bids, (primitives.cdf1, primitives.cdf2)):
        if np.any((np.diff(b) == 0) & (np.diff(np.asarray(F(v))) > 0)):
            # Positive-mass ties cannot be an equilibrium of these atomless
            # primitives. G(b)^rivals would incorrectly treat a tie as a win.
            raise RuntimeError("FPA equilibrium has a flat strategy segment with positive primitive mass.")
    quality = {key: max(check[key] for check in checks) for key in checks[0]}
    bid_cdfs = [bid_cdf_from_value_pdf_and_strategy(
        v, f, beta, strategy_tolerance=relative_tolerance,
    )[2] for f, beta in zip((primitives.f1_pdf, primitives.f2_pdf), (beta1, beta2))]
    candidates = np.unique(np.r_[np.linspace(float(v[0]), max(float(b.max()) for b in bids), 121),
                                bids[0][::max(1, v.size // 60)], bids[1][::max(1, v.size // 60)]])
    probe = np.linspace(float(v[0]), float(v[-1]), 31)
    regret = 0.0
    for j, beta in enumerate((beta1, beta2)):
        exponents = (n1 - int(j == 0), n2 - int(j == 1))
        win = bid_cdfs[0](candidates) ** exponents[0] * bid_cdfs[1](candidates) ** exponents[1]
        best = np.max((probe[:, None] - candidates[None, :]) * win[None, :], axis=1)
        own = np.asarray(beta(probe))
        achieved = (probe - own) * bid_cdfs[0](own) ** exponents[0] * bid_cdfs[1](own) ** exponents[1]
        regret = max(regret, float(np.max(best - achieved)))
    profit_tolerance = float(cfg.get("solver_profit_tolerance", 5e-3)) * scale
    if not np.isfinite(profit_tolerance) or profit_tolerance < 0:
        raise ValueError("solver_profit_tolerance must be finite and nonnegative.")
    if regret > profit_tolerance:
        raise RuntimeError(f"FPA strategy has a profitable grid deviation ({regret:.6g}).")
    return {**quality, "profit_tolerance": profit_tolerance,
            "max_grid_profit_regret": max(0.0, regret)}


def evaluate_shared_normalized_fpa(
    primitives: SharedNormalizedPrimitives, *, n1: int, n2: int, config: dict | None = None,
) -> tuple[float, dict[str, Any]]:
    """Solve and integrate one fixed normalized economy; retries change numerics only."""
    from .asymmetric_fpa_bidding import solve_fpa_two_groups

    cfg = dict(config or {})
    if n1 < 1 or n2 < 1:
        raise ValueError("Counterfactual bidder counts must be positive.")
    v, f1, f2 = primitives.v_grid, primitives.f1_pdf, primitives.f2_pdf
    if np.any(f1[1:-1] <= 0) or np.any(f2[1:-1] <= 0):
        raise ValueError("Fixed-primitives FPA solver requires positive densities in the support interior.")
    grid = int(cfg.get("solver_n_grid", 250))
    iterations = int(cfg.get("solver_max_iter", 120))
    tol = float(cfg.get("solver_tol", 1e-9))
    relax = float(cfg.get("solver_relax", 0.8))
    ref = int(cfg.get("reference_group", 2))
    attempts = [(grid, iterations, relax, ref),
                (max(grid, 400), max(iterations, 300), 0.6, ref),
                (max(grid, 600), max(iterations, 600), 0.45, 3 - ref),
                (max(grid, 1000), max(iterations, 600), 0.6, ref),
                (max(grid, 2000), max(iterations, 1200), 0.6, ref)]
    errors = []
    for attempt, (size, max_iter, relaxation, reference) in enumerate(
        attempts[:max(1, int(cfg.get("solver_max_attempts", 5)))], start=1
    ):
        try:
            beta1, beta2, solver_diag = solve_fpa_two_groups(
                n1=int(n1), n2=int(n2), cdf1=primitives.cdf1, cdf2=primitives.cdf2,
                pdf1=lambda x: np.interp(x, v, f1, left=0.0, right=0.0),
                pdf2=lambda x: np.interp(x, v, f2, left=0.0, right=0.0),
                vmin=float(v[0]), vmax=float(v[-1]), n_grid=size, max_iter=max_iter,
                tol=tol, relax=relaxation, reference_group=reference, verbose=False,
            )
            if not bool(solver_diag.get("converged", False)):
                raise RuntimeError("FPA equilibrium solver did not converge.")
            quality = _validate_shared_fpa_strategies(primitives, beta1, beta2, n1, n2, cfg)
            revenue = expected_fpa_revenue_two_types_from_value_pdfs_and_strategies(
                v, f1, f2, beta1, beta2, n1=n1, n2=n2,
                strategy_tolerance=float(cfg.get("solver_strategy_tolerance", 1e-5)),
            )
            if not np.isfinite(revenue):
                raise RuntimeError("FPA revenue is nonfinite.")
            history = np.asarray(solver_diag.get("history_max_delta_b", []), dtype=float)
            return float(revenue), {
                "converged": True, "iterations": int(solver_diag.get("iterations", 0)),
                "final_delta": float(history[-1]) if history.size else np.nan,
                "attempt": attempt, "first_attempt_succeeded": attempt == 1,
                "n_grid": size, "reference_group": reference,
                "primitives_fingerprint": primitives.diagnostics["fingerprint"], **quality,
            }
        except Exception as exc:
            errors.append(f"attempt {attempt} (grid={size}, relax={relaxation}, ref={reference}): {exc}")
    raise FPASolverError("Fixed-primitives FPA calculation failed: " + " | ".join(errors),
                         attempt_count=len(errors))


def compute_counterfactual_suite(fit_result: Any, data: Any = None, config: dict | None = None) -> dict:
    """Evaluate all requested compositions, isolating each target's failures.

    The estimator's bidder counts recover primitives once. Counterfactual counts
    enter revenue/equilibrium calculations only; they never alter that recovery.
    """
    cfg = dict(config or {})
    requested = cfg.get("counterfactual_targets", ["baseline", "spa", "add_type1", "add_type2",
                                                   "spa_add_type1", "spa_add_type2"])
    targets = set([requested] if isinstance(requested, str) else requested)
    if targets - {"baseline", "spa", "add_type1", "add_type2", "spa_add_type1", "spa_add_type2"}:
        raise ValueError("Unknown counterfactual target in the shared suite.")
    fpa_modes = cfg.get("fpa_mass_completion_modes", ["normalize"])
    if ([fpa_modes] if isinstance(fpa_modes, str) else list(fpa_modes)) != ["normalize"]:
        raise ValueError("The shared scientific suite supports normalized FPA only.")
    spa_modes = _mass_completion_modes_from_config(cfg)
    out: dict[str, Any] = {"counterfactual_error": ""}
    errors: list[str] = []

    def record(metric, value=np.nan, error=""):
        if not error and not np.isfinite(value):
            error = "Counterfactual revenue is nonfinite."
        out[metric] = float(value)
        out[metric + "_status"] = "failed" if error else "ok"
        out[metric + "_error"] = str(error)
        if error:
            errors.append(f"{metric}: {error}")
            if metric.startswith("rev_fpa") and metric != "rev_fpa_observed":
                out.setdefault(metric + "_solver_attempted", False)
                out[metric + "_solver_converged"] = False

    if "baseline" in targets:
        bids = _extract_winning_bids(data)
        if bids is None or not bids.size:
            record("rev_fpa_observed", error="No finite observed winning bids.")
        else:
            record("rev_fpa_observed", np.mean(bids))
    norm_cfg = {k: val for k, val in cfg.items() if k != "interior_inference_region"}
    try:
        adapter = adapt_fit_result(fit_result, data=data, config=norm_cfg)
    except Exception as exc:
        for target, stem in (("baseline", "rev_fpa_structural"),
                             ("add_type1", "rev_fpa_cf_add_t1_hat_normalize"),
                             ("add_type2", "rev_fpa_cf_add_t2_hat_normalize")):
            if target in targets:
                record(stem, error=str(exc))
        for target, stem in (("spa", "rev_spa_hat"), ("spa_add_type1", "rev_spa_cf_add_t1_hat"),
                             ("spa_add_type2", "rev_spa_cf_add_t2_hat")):
            if target in targets:
                for mode in spa_modes:
                    record(stem + "_" + mode, error=str(exc))
        out["counterfactual_error"] = " | ".join(errors)
        return out
    compositions = [("baseline", adapter.n1, adapter.n2),
                    ("add_type1", adapter.n1 + 1, adapter.n2),
                    ("add_type2", adapter.n1, adapter.n2 + 1)]
    normalized = []
    spa_jobs = []
    for name, n1, n2 in compositions:
        suffix = "" if name == "baseline" else ("_cf_add_t1" if name == "add_type1" else "_cf_add_t2")
        if name in targets:
            metric = "rev_fpa_structural" if name == "baseline" else f"rev_fpa{suffix}_hat_normalize"
            normalized.append((metric, "FPA", n1, n2))
        spa_target = "spa" if name == "baseline" else "spa_" + name
        if spa_target in targets:
            for mode in spa_modes:
                metric = f"rev_spa{suffix}_hat_{mode}"
                if mode == "normalize":
                    normalized.append((metric, "SPA", n1, n2))
                else:
                    spa_jobs.append((metric, mode, n1, n2))
    if normalized:
        try:
            primitives = prepare_shared_normalized_primitives(
                adapter.v_grid, adapter.f1_hat_raw, adapter.f2_hat_raw, config=norm_cfg,
            )
            out["normalized_primitives_diagnostics"] = primitives.diagnostics
            out["normalized_primitives_fingerprint"] = primitives.diagnostics["fingerprint"]
        except Exception as exc:
            for metric, _, _, _ in normalized:
                record(metric, error=str(exc))
        else:
            for metric, mechanism, n1, n2 in normalized:
                try:
                    if mechanism == "SPA":
                        value = expected_spa_revenue_two_types_from_cdfs(
                            primitives.v_grid, primitives.cdf1, primitives.cdf2, n1, n2,
                        )
                    else:
                        value, diag = evaluate_shared_normalized_fpa(primitives, n1=n1, n2=n2, config=cfg)
                        out[metric + "_solver_attempted"] = True
                        out[metric + "_solver_diagnostics"] = diag
                        out[metric + "_solver_converged"] = True
                        if metric != "rev_fpa_structural":
                            label = "type1" if "t1" in metric else "type2"
                            out[f"counterfactual_add_{label}_normalize_first_attempt_succeeded"] = diag["first_attempt_succeeded"]
                    record(metric, value)
                except Exception as exc:
                    if mechanism == "FPA":
                        out[metric + "_solver_attempted"] = bool(getattr(exc, "solver_attempted", False))
                        out[metric + "_solver_converged"] = False
                        if metric != "rev_fpa_structural":
                            label = "type1" if "t1" in metric else "type2"
                            out[f"counterfactual_add_{label}_normalize_first_attempt_succeeded"] = False
                    record(metric, error=str(exc))
    if spa_jobs:
        try:
            bound_adapter = adapt_fit_result(fit_result, data=data, config=cfg)
            interval = _interior_inference_region_from_config(cfg, required=True)
            support = _value_support_from_config(cfg)
        except Exception as exc:
            for metric, _, _, _ in spa_jobs:
                record(metric, error=str(exc))
        else:
            for metric, mode, n1, n2 in spa_jobs:
                try:
                    distributions = [complete_primitive_cdf(
                        cdf, completion_mode=mode, support_lower_bound=support[0],
                        support_upper_bound=support[1], interior_lower=interval[0], interior_upper=interval[1],
                    ) for cdf in (bound_adapter.primitive_cdf_type1, bound_adapter.primitive_cdf_type2)]
                    out.setdefault("spa_completion_diagnostics", {})[mode] = {
                        "type1": dict(distributions[0].diagnostics),
                        "type2": dict(distributions[1].diagnostics),
                    }
                    value = expected_spa_revenue_two_types_from_completed_cdfs(*distributions, n1=n1, n2=n2)
                    record(metric, value)
                except Exception as exc:
                    record(metric, error=str(exc))
    for base in ("rev_spa_hat", "rev_spa_cf_add_t1_hat", "rev_spa_cf_add_t2_hat",
                 "rev_fpa_cf_add_t1_hat", "rev_fpa_cf_add_t2_hat"):
        low, high = out.get(base + "_pessimistic", np.nan), out.get(base + "_optimistic", np.nan)
        if np.isfinite(low) and np.isfinite(high) and low > high + 1e-10:
            for mode in ("pessimistic", "optimistic"):
                record(base + "_" + mode, error="SPA completion ordering failed.")
        if base + "_normalize" in out:
            out[base] = out[base + "_normalize"]
    out["counterfactual_error"] = " | ".join(errors)
    return out


def baseline_revenues(
    fit_result: Any,
    data: Any = None,
    config: dict | None = None,
) -> dict[str, Any]:
    """
    Compute structural and observed baseline FPA revenues.
    """


    adapter = adapt_fit_result(fit_result, data=data, config=None)
    n1, n2 = adapter.n1, adapter.n2


    cfg = dict(config or {})
    error = ""
    try:
        solver_kwargs = _solver_kwargs_from_config(cfg)
        f1_norm = normalize_pdf_on_grid(adapter.v_grid, adapter.f1_hat_raw)
        f2_norm = normalize_pdf_on_grid(adapter.v_grid, adapter.f2_hat_raw)
        beta1, beta2 = solve_asym_fpa_from_value_pdf(
            adapter.v_grid,
            f1_norm,
            f2_norm,
            n1=n1,
            n2=n2,
            **solver_kwargs,
        )
        rev_structural = expected_fpa_revenue_two_types_from_value_pdfs_and_strategies(
            adapter.v_grid,
            f1_norm,
            f2_norm,
            beta1,
            beta2,
            n1=n1,
            n2=n2,
            strategy_tolerance=float(cfg.get("solver_strategy_tolerance", 1e-5)),
        )
    except Exception as exc:
        rev_structural = np.nan
        error = str(exc)

    winning_bids = _extract_winning_bids(data)
    rev_observed = float(np.nanmean(winning_bids)) if winning_bids is not None and winning_bids.size else np.nan


    return {
        "rev_fpa_structural": float(rev_structural),
        "rev_fpa_observed": float(rev_observed),
        "rev_fpa_structural_error": error,
    }




def solve_asym_fpa_from_value_pdf(
    v_grid: ArrayLike,
    f1_pdf: ArrayLike,
    f2_pdf: ArrayLike,
    n1: int,
    n2: int,
    **kwargs,
) -> tuple[Callable[[ArrayLike], ArrayLike], Callable[[ArrayLike], ArrayLike]]:
    """
    Solve asymmetric FPA equilibrium from value PDFs on a grid.


    Normalize the supplied PDFs once. Retries change only solver numerics;
    smoothing, truncating, or adding mass would change the economy and is never
    a solver fallback. All accepted strategies must converge and pass economic
    and profitable-deviation checks against these same primitives.
    """
    from .asymmetric_fpa_bidding import solve_fpa_two_groups


    v = np.asarray(v_grid, dtype=float).reshape(-1)
    f1_norm = normalize_pdf_on_grid(v, f1_pdf)
    f2_norm = normalize_pdf_on_grid(v, f2_pdf)


    solver_n_grid = int(kwargs.pop("solver_n_grid", 1500))
    solver_max_iter = int(kwargs.pop("solver_max_iter", 250))
    solver_tol = float(kwargs.pop("solver_tol", 1e-12))
    solver_relax = float(kwargs.pop("solver_relax", 0.8))
    reference_group = int(kwargs.pop("reference_group", 2))
    solver_verbose = bool(kwargs.pop("solver_verbose", False))
    strategy_tolerance = float(kwargs.pop("solver_strategy_tolerance", 1e-5))
    stable_solver_profile = bool(kwargs.pop("stable_solver_profile", True))
    # Retain the old keyword for callers; the supplied PDFs are now always first.
    kwargs.pop("allow_unstable_raw_fallback", False)
    solver_max_attempts = max(1, int(kwargs.pop("solver_max_attempts", 18)))
    kwargs.pop("preserve_completed_support", False)  # Always preserve it now.
    return_diagnostics = bool(kwargs.pop("return_diagnostics", False))
    profit_tolerance = float(kwargs.pop("solver_profit_tolerance", 5e-3))
    attempts = [("raw", v, f1_norm, f2_norm)]
    _, F1_fixed = cdf_from_pdf_grid(v, f1_norm)
    _, F2_fixed = cdf_from_pdf_grid(v, f2_norm)
    primitives = SharedNormalizedPrimitives(v, f1_norm, f2_norm, F1_fixed, F2_fixed, {})

    if stable_solver_profile:
        relax_primary = float(np.clip(solver_relax, 0.55, 0.8))
        alt_ref = 1 if int(reference_group) == 2 else 2
        param_attempts: list[tuple[int, int, float, float, int, bool]] = [
            (
                max(220, min(900, solver_n_grid)),
                max(140, solver_max_iter),
                max(1e-9, solver_tol),
                relax_primary,
                reference_group,
                False,
            ),
            (
                max(200, min(800, solver_n_grid)),
                max(120, solver_max_iter),
                max(1e-8, solver_tol),
                0.6,
                reference_group,
                False,
            ),
            (
                max(180, min(700, solver_n_grid)),
                max(120, solver_max_iter),
                max(1e-8, solver_tol),
                0.6,
                alt_ref,
                False,
            ),
        ]
    else:
        param_attempts = [
            (solver_n_grid, solver_max_iter, solver_tol, solver_relax, reference_group, solver_verbose),
            (max(200, min(800, solver_n_grid)), max(120, solver_max_iter), max(1e-9, solver_tol), 0.6, reference_group, False),
            (max(180, min(600, solver_n_grid)), max(120, solver_max_iter), max(1e-8, solver_tol), 0.45, 1, False),
            (max(180, min(600, solver_n_grid)), max(120, solver_max_iter), max(1e-8, solver_tol), 0.45, 2, False),
        ]
    # Finer retries preserve the same PDFs and tolerances. A larger grid alone
    # is insufficient for some fits; use the successful damped reference solve.
    param_attempts.extend([
        (max(solver_n_grid, 1000), max(solver_max_iter, 600), solver_tol, 0.6, reference_group, False),
        (max(solver_n_grid, 2000), max(solver_max_iter, 1200), solver_tol, 0.6, reference_group, False),
    ])


    errors: list[str] = []
    attempt_counter = 0
    for label, v_try, f1_try, f2_try in attempts:
        for n_grid_try, max_iter_try, tol_try, relax_try, ref_group_try, verbose_try in param_attempts:
            if attempt_counter >= solver_max_attempts:
                break
            attempt_counter += 1
            try:
                _, F1 = cdf_from_pdf_grid(v_try, f1_try)
                _, F2 = cdf_from_pdf_grid(v_try, f2_try)


                def pdf1(x: ArrayLike) -> ArrayLike:
                    return np.interp(np.asarray(x, dtype=float), v_try, f1_try, left=0.0, right=0.0)


                def pdf2(x: ArrayLike) -> ArrayLike:
                    return np.interp(np.asarray(x, dtype=float), v_try, f2_try, left=0.0, right=0.0)


                result = solve_fpa_two_groups(
                    n1=int(n1),
                    n2=int(n2),
                    cdf1=F1,
                    pdf1=pdf1,
                    cdf2=F2,
                    pdf2=pdf2,
                    vmin=float(v_try[0]),
                    vmax=float(v_try[-1]),
                    n_grid=int(n_grid_try),
                    max_iter=int(max_iter_try),
                    tol=float(tol_try),
                    relax=float(relax_try),
                    reference_group=int(ref_group_try),
                    verbose=bool(verbose_try),
                    **kwargs,
                )
                if not isinstance(result, tuple) or len(result) < 3:
                    raise RuntimeError("Solver must return strategies and convergence diagnostics.")
                if not bool(result[2].get("converged", False)):
                    raise RuntimeError("FPA equilibrium solver did not converge.")
                beta1_raw, beta2_raw = result[0], result[1]


                def beta1(v_in: ArrayLike) -> ArrayLike:
                    arr = np.asarray(v_in, dtype=float)
                    arr_clip = np.clip(arr, float(v_try[0]), float(v_try[-1]))
                    return np.asarray(beta1_raw(arr_clip), dtype=float)


                def beta2(v_in: ArrayLike) -> ArrayLike:
                    arr = np.asarray(v_in, dtype=float)
                    arr_clip = np.clip(arr, float(v_try[0]), float(v_try[-1]))
                    return np.asarray(beta2_raw(arr_clip), dtype=float)


                strategy_checks = [
                    _validate_fpa_bid_values(v, beta(v), strategy_tolerance=strategy_tolerance)
                    for beta in (beta1, beta2)
                ]
                quality = _validate_shared_fpa_strategies(
                    primitives, beta1, beta2, n1, n2,
                    {"solver_strategy_tolerance": strategy_tolerance,
                     "solver_profit_tolerance": profit_tolerance},
                )
                if return_diagnostics:
                    return beta1, beta2, {
                        "converged": True, "attempt": attempt_counter,
                        "n_grid": int(n_grid_try), "max_iter": int(max_iter_try),
                        "relax": float(relax_try), "reference_group": int(ref_group_try),
                        **quality,
                        "first_attempt_succeeded": attempt_counter == 1,
                        "primitive_attempt": label,
                        "type1_strategy": strategy_checks[0],
                        "type2_strategy": strategy_checks[1],
                    }
                return beta1, beta2
            except Exception as exc:
                errors.append(
                    f"{label}|n_grid={n_grid_try}|relax={relax_try}|ref={ref_group_try}: {exc}"
                )
                continue
        if attempt_counter >= solver_max_attempts:
            break


    if attempt_counter >= solver_max_attempts:
        errors.append(f"solver_max_attempts_reached={solver_max_attempts}")
    raise FPASolverError(
        "Asymmetric FPA solver failed for all stabilization attempts:\n- "
        + "\n- ".join(errors), attempt_count=attempt_counter,
    )




def _solver_kwargs_from_config(cfg: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "solver_n_grid",
        "solver_max_iter",
        "solver_tol",
        "solver_relax",
        "solver_max_attempts",
        "reference_group",
        "solver_verbose",
        "solver_strategy_tolerance",
        "solver_profit_tolerance",
        "stable_solver_profile",
        "allow_unstable_raw_fallback",
    }
    return {k: v for k, v in cfg.items() if k in allowed}




def _coerce_counterfactual_config(
    config: CounterfactualConfig | dict[str, Any] | None,
    mechanism: Mechanism,
) -> CounterfactualConfig:
    if isinstance(config, CounterfactualConfig):
        if config.mechanism == mechanism:
            return config
        return CounterfactualConfig(
            mechanism=mechanism,
            mass_completion=_coerce_mass_completion_mode(config.mass_completion),
            add_bidders=int(config.add_bidders),
            composition_override=config.composition_override,
            trim=bool(config.trim),
            trim_mass_epsilon=float(config.trim_mass_epsilon),
            trim_density_floor=float(config.trim_density_floor),
            trim_min_points=int(config.trim_min_points),
            trim_q=float(config.trim_q),
            trim_mode=str(config.trim_mode),
            support_lower_bound=float(config.support_lower_bound),
            support_upper_bound=float(config.support_upper_bound),
            interior_inference_region=config.interior_inference_region,
            require_inference_region_within_reliable_bounds=bool(
                config.require_inference_region_within_reliable_bounds
            ),
        )


    cfg = dict(config or {})
    composition_override = cfg.get("composition_override")
    if composition_override is not None and not isinstance(composition_override, dict):
        raise ValueError("composition_override must be a dict when provided.")

    support_lower, support_upper = _value_support_from_config(cfg)
    inference_region = _interior_inference_region_from_config(cfg)


    return CounterfactualConfig(
        mechanism=mechanism,
        mass_completion=_coerce_mass_completion_mode(cfg.get("mass_completion", "normalize")),
        add_bidders=int(cfg.get("add_bidders", 0)),
        composition_override=composition_override,
        trim=bool(cfg.get("trim", True)),
        trim_mass_epsilon=float(cfg.get("trim_mass_epsilon", 1e-6)),
        trim_density_floor=float(cfg.get("trim_density_floor", 1e-12)),
        trim_min_points=int(cfg.get("trim_min_points", 50)),
        trim_q=float(cfg.get("trim_q", 0.0)),
        trim_mode=str(cfg.get("trim_mode", "none")),
        support_lower_bound=support_lower,
        support_upper_bound=support_upper,
        interior_inference_region=inference_region,
        require_inference_region_within_reliable_bounds=bool(
            cfg.get("require_inference_region_within_reliable_bounds", True)
        ),
    )




def _resolve_counterfactual_counts(
    adapter: FitResultAdapter,
    cfg: CounterfactualConfig,
) -> tuple[int, int]:
    n1_new = int(adapter.n1)
    n2_new = int(adapter.n2)
    if cfg.mechanism == "T1":
        n1_new += 1
    elif cfg.mechanism == "T2":
        n2_new += 1


    extra = max(int(cfg.add_bidders), 0)
    if extra > 0:
        if cfg.mechanism == "T1":
            n1_new += extra
        elif cfg.mechanism == "T2":
            n2_new += extra


    override = cfg.composition_override or {}
    if override:
        n1_new = int(override.get("n1", override.get("type1", override.get("t1", n1_new))))
        n2_new = int(override.get("n2", override.get("type2", override.get("t2", n2_new))))
    if n1_new < 1 or n2_new < 1:
        raise ValueError("Counterfactual composition must keep both bidder groups positive.")
    return n1_new, n2_new




def _counterfactual_spa_from_adapter(
    adapter: FitResultAdapter,
    cfg: CounterfactualConfig,
) -> CounterfactualResult:
    if cfg.mass_completion in {"pessimistic", "optimistic"} and (
        cfg.interior_inference_region is not None
    ):
        if adapter.primitive_cdf_type1 is None or adapter.primitive_cdf_type2 is None:
            raise ValueError(
                "Direct-CDF SPA completion requires primitive product-limit CDFs "
                "for both bidder types."
            )
        interior_lower, interior_upper = cfg.interior_inference_region
        distribution1 = complete_primitive_cdf(
            adapter.primitive_cdf_type1,
            completion_mode=cfg.mass_completion,
            support_lower_bound=float(cfg.support_lower_bound),
            support_upper_bound=float(cfg.support_upper_bound),
            interior_lower=float(interior_lower),
            interior_upper=float(interior_upper),
        )
        distribution2 = complete_primitive_cdf(
            adapter.primitive_cdf_type2,
            completion_mode=cfg.mass_completion,
            support_lower_bound=float(cfg.support_lower_bound),
            support_upper_bound=float(cfg.support_upper_bound),
            interior_lower=float(interior_lower),
            interior_upper=float(interior_upper),
        )
        revenue = expected_spa_revenue_two_types_from_completed_cdfs(
            distribution1,
            distribution2,
            n1=int(adapter.n1),
            n2=int(adapter.n2),
        )
        diagnostics = {
            "mass_handling": {
                "convention": "direct_absolute_product_limit_cdf",
                "type1": dict(distribution1.diagnostics),
                "type2": dict(distribution2.diagnostics),
            },
            "support_bounds": {
                "v_min": float(cfg.support_lower_bound),
                "v_max": float(cfg.support_upper_bound),
            },
            "interior_inference_region": [
                float(interior_lower),
                float(interior_upper),
            ],
            "n1": int(adapter.n1),
            "n2": int(adapter.n2),
            "mass_completion_mode": str(cfg.mass_completion),
        }
        return CounterfactualResult(
            mechanism="SPA",
            revenue=float(revenue),
            diagnostics=diagnostics,
        )

    distribution1 = _prepare_completed_value_distribution(
        adapter.v_grid,
        adapter.f1_hat_raw,
        mass_completion=cfg.mass_completion,
        trim_q=float(cfg.trim_q),
        trim_mode=str(cfg.trim_mode),
        tail_metadata=adapter.tail_metadata_type1,
    )
    distribution2 = _prepare_completed_value_distribution(
        adapter.v_grid,
        adapter.f2_hat_raw,
        mass_completion=cfg.mass_completion,
        trim_q=float(cfg.trim_q),
        trim_mode=str(cfg.trim_mode),
        tail_metadata=adapter.tail_metadata_type2,
    )
    v1 = np.asarray(distribution1.v_grid, dtype=float)
    v2 = np.asarray(distribution2.v_grid, dtype=float)
    info1 = dict(distribution1.diagnostics)
    info2 = dict(distribution2.diagnostics)
    if bool(info1.get("zero_mass_input", False)) or bool(info2.get("zero_mass_input", False)):
        raise ValueError("SPA counterfactual density has zero usable mass.")

    v_eval = np.unique(np.concatenate([v1, v2]))
    rev_spa_hat = expected_spa_revenue_two_types_from_completed_distributions(
        distribution1,
        distribution2,
        n1=int(adapter.n1),
        n2=int(adapter.n2),
    )
    diagnostics: dict[str, Any] = {
        "mass_handling": {
            "convention": "counterfactual_only_renormalization",
            "type1": info1,
            "type2": info2,
        },
        "support_bounds": {
            "v_min": float(v_eval[0]),
            "v_max": float(v_eval[-1]),
        },
        "n1": int(adapter.n1),
        "n2": int(adapter.n2),
        "mass_completion_mode": str(cfg.mass_completion),
    }
    return CounterfactualResult(mechanism="SPA", revenue=float(rev_spa_hat), diagnostics=diagnostics)




def _counterfactual_fpa_from_adapter(
    adapter: FitResultAdapter,
    cfg: CounterfactualConfig,
    raw_config: dict[str, Any],
) -> CounterfactualResult:
    cfg_dict = dict(raw_config or {})
    v1, f1_norm, info1 = _prepare_density_with_mass_completion(
        adapter.v_grid,
        adapter.f1_hat_raw,
        mass_completion=cfg.mass_completion,
        trim_q=float(cfg.trim_q),
        trim_mode=str(cfg.trim_mode),
        tail_metadata=adapter.tail_metadata_type1,
    )
    v2, f2_norm, info2 = _prepare_density_with_mass_completion(
        adapter.v_grid,
        adapter.f2_hat_raw,
        mass_completion=cfg.mass_completion,
        trim_q=float(cfg.trim_q),
        trim_mode=str(cfg.trim_mode),
        tail_metadata=adapter.tail_metadata_type2,
    )
    n1_new, n2_new = _resolve_counterfactual_counts(adapter, cfg)
    if bool(info1.get("zero_mass_input", False)) or bool(info2.get("zero_mass_input", False)):
        raise ValueError("FPA counterfactual density has zero usable mass.")

    v_joint = np.unique(np.concatenate([v1, v2]))
    f1_joint = np.interp(v_joint, v1, f1_norm, left=0.0, right=0.0)
    f2_joint = np.interp(v_joint, v2, f2_norm, left=0.0, right=0.0)
    preserve_completed_support = cfg.mass_completion in ("pessimistic", "optimistic")
    if bool(cfg.trim) and not preserve_completed_support:
        v_solver, f1_solver, f2_solver, trim_diag = trim_density_support(
            v_joint,
            f1_joint,
            f2_joint,
            mass_epsilon=float(cfg.trim_mass_epsilon),
            density_floor=float(cfg.trim_density_floor),
            min_points=int(cfg.trim_min_points),
        )
    else:
        v_solver = np.asarray(v_joint, dtype=float)
        f1_solver = np.asarray(f1_joint, dtype=float)
        f2_solver = np.asarray(f2_joint, dtype=float)
        trim_diag = {
            "trimmed": False,
            "reason": "disabled_for_tail_completion" if preserve_completed_support else "disabled",
            "i_left": 0,
            "i_right": int(v_solver.size - 1),
            "x_min_pre": float(v_solver[0]),
            "x_max_pre": float(v_solver[-1]),
            "x_min_post": float(v_solver[0]),
            "x_max_post": float(v_solver[-1]),
        }


    solver_kwargs = _solver_kwargs_from_config(cfg_dict)
    beta1, beta2, solver_diagnostics = solve_asym_fpa_from_value_pdf(
        v_solver,
        f1_solver,
        f2_solver,
        n1=n1_new,
        n2=n2_new,
        return_diagnostics=True,
        **solver_kwargs,
    )


    strategy_tolerance = float(cfg_dict.get("solver_strategy_tolerance", 1e-5))
    b1_grid, _, G1 = bid_cdf_from_value_pdf_and_strategy(
        v_solver, f1_solver, beta1, strategy_tolerance=strategy_tolerance,
    )
    b2_grid, _, G2 = bid_cdf_from_value_pdf_and_strategy(
        v_solver, f2_solver, beta2, strategy_tolerance=strategy_tolerance,
    )
    b_grid = np.unique(np.concatenate([b1_grid, b2_grid]))
    rev = expected_fpa_revenue_two_types_from_value_pdfs_and_strategies(
        v_solver, f1_solver, f2_solver, beta1, beta2,
        n1=n1_new, n2=n2_new, strategy_tolerance=strategy_tolerance,
    )
    diagnostics = {
        "mass_handling": {
            "convention": "counterfactual_only_renormalization",
            "type1": info1,
            "type2": info2,
        },
        "support_bounds": {
            "v_min": float(v_solver[0]),
            "v_max": float(v_solver[-1]),
            "b_min": float(b_grid[0]),
            "b_max": float(b_grid[-1]),
        },
        "trim": dict(trim_diag),
        "composition": {
            "baseline_n1": int(adapter.n1),
            "baseline_n2": int(adapter.n2),
            "counterfactual_n1": int(n1_new),
            "counterfactual_n2": int(n2_new),
        },
        "mass_completion_mode": str(cfg.mass_completion),
        "first_attempt_succeeded": bool(solver_diagnostics["first_attempt_succeeded"]),
        "solver_diagnostics": solver_diagnostics,
    }
    return CounterfactualResult(mechanism=cfg.mechanism, revenue=float(rev), diagnostics=diagnostics)




def _counterfactual_from_adapter(
    adapter: FitResultAdapter,
    cfg: CounterfactualConfig,
    raw_config: dict[str, Any] | None = None,
) -> CounterfactualResult:
    if cfg.mechanism == "SPA":
        return _counterfactual_spa_from_adapter(adapter, cfg)
    if cfg.mechanism in {"T1", "T2"}:
        return _counterfactual_fpa_from_adapter(adapter, cfg, dict(raw_config or {}))
    raise ValueError(f"Unsupported mechanism: {cfg.mechanism}")




def counterfactual_spa(
    fit_result: Any,
    data: Any = None,
    config: dict | None = None,
) -> dict[str, Any]:
    """
    Compute SPA counterfactual revenue from the fitted primitive value CDFs.
    """


    cfg_raw = dict(config or {})
    adapter = adapt_fit_result(fit_result, data=data, config=cfg_raw)
    modes = _mass_completion_modes_from_config(cfg_raw)
    results_by_mode: dict[str, CounterfactualResult] = {}
    for mode in modes:
        cfg_mode = _coerce_counterfactual_config(
            config={**cfg_raw, "mass_completion": str(mode)},
            mechanism="SPA",
        )
        results_by_mode[str(mode)] = _counterfactual_from_adapter(adapter, cfg_mode, raw_config=cfg_raw)

    if "pessimistic" in results_by_mode and "optimistic" in results_by_mode:
        pessimistic_revenue = float(results_by_mode["pessimistic"].revenue)
        optimistic_revenue = float(results_by_mode["optimistic"].revenue)
        ordering_ok = pessimistic_revenue <= optimistic_revenue + 1e-10
        ordering = {
            "pessimistic_revenue": pessimistic_revenue,
            "optimistic_revenue": optimistic_revenue,
            "pessimistic_le_optimistic": bool(ordering_ok),
        }
        results_by_mode["pessimistic"].diagnostics["completion_ordering"] = ordering
        results_by_mode["optimistic"].diagnostics["completion_ordering"] = ordering
        if not ordering_ok:
            raise RuntimeError(
                "SPA completion ordering failed: pessimistic revenue exceeds "
                "optimistic revenue."
            )

    primary_mode = "normalize" if "normalize" in results_by_mode else str(modes[0])
    primary = results_by_mode[primary_mode]
    out: dict[str, Any] = {
        "rev_spa_hat": float(primary.revenue),
        "counterfactual_spa_result": primary.as_dict(),
        "counterfactual_spa_results_by_mass": {mode: result.as_dict() for mode, result in results_by_mode.items()},
    }
    for mode, result in results_by_mode.items():
        out[f"rev_spa_hat_{mode}"] = float(result.revenue)
    return out


def counterfactual_add_type1(
    fit_result: Any,
    data: Any = None,
    config: dict | None = None,
) -> dict[str, Any]:
    """
    Expected FPA revenue when adding one additional type-1 bidder.
    """


    cfg_raw = dict(config or {})
    adapter = adapt_fit_result(fit_result, data=data, config=cfg_raw)
    modes = _mass_completion_modes_from_config(cfg_raw)
    results_by_mode: dict[str, CounterfactualResult] = {}
    for mode in modes:
        cfg_mode = _coerce_counterfactual_config(
            config={**cfg_raw, "mass_completion": str(mode)},
            mechanism="T1",
        )
        results_by_mode[str(mode)] = _counterfactual_from_adapter(adapter, cfg_mode, raw_config=cfg_raw)

    primary_mode = "normalize" if "normalize" in results_by_mode else str(modes[0])
    primary = results_by_mode[primary_mode]
    out: dict[str, Any] = {
        "rev_fpa_cf_add_t1_hat": float(primary.revenue),
        "counterfactual_t1_result": primary.as_dict(),
        "counterfactual_t1_results_by_mass": {mode: result.as_dict() for mode, result in results_by_mode.items()},
    }
    for mode, result in results_by_mode.items():
        out[f"rev_fpa_cf_add_t1_hat_{mode}"] = float(result.revenue)
        if "first_attempt_succeeded" in result.diagnostics:
            out[f"counterfactual_add_type1_{mode}_first_attempt_succeeded"] = bool(
                result.diagnostics["first_attempt_succeeded"]
            )
    return out




def counterfactual_add_type2(
    fit_result: Any,
    data: Any = None,
    config: dict | None = None,
) -> dict[str, Any]:
    """
    Expected FPA revenue when adding one additional type-2 bidder.
    """


    cfg_raw = dict(config or {})
    adapter = adapt_fit_result(fit_result, data=data, config=cfg_raw)
    modes = _mass_completion_modes_from_config(cfg_raw)
    results_by_mode: dict[str, CounterfactualResult] = {}
    for mode in modes:
        cfg_mode = _coerce_counterfactual_config(
            config={**cfg_raw, "mass_completion": str(mode)},
            mechanism="T2",
        )
        results_by_mode[str(mode)] = _counterfactual_from_adapter(adapter, cfg_mode, raw_config=cfg_raw)

    primary_mode = "normalize" if "normalize" in results_by_mode else str(modes[0])
    primary = results_by_mode[primary_mode]
    out: dict[str, Any] = {
        "rev_fpa_cf_add_t2_hat": float(primary.revenue),
        "counterfactual_t2_result": primary.as_dict(),
        "counterfactual_t2_results_by_mass": {mode: result.as_dict() for mode, result in results_by_mode.items()},
    }
    for mode, result in results_by_mode.items():
        out[f"rev_fpa_cf_add_t2_hat_{mode}"] = float(result.revenue)
        if "first_attempt_succeeded" in result.diagnostics:
            out[f"counterfactual_add_type2_{mode}_first_attempt_succeeded"] = bool(
                result.diagnostics["first_attempt_succeeded"]
            )
    return out
