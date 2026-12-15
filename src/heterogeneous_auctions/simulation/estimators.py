from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from scipy.signal import fftconvolve

from .helpers import (
    bandwidth_rule_of_thumb,
    apply_tail_trimming,
    empirical_cdf,
    empirical_pdf_k,
    get_kernel,
    get_kernel_spec,
    inversion_homogeneous,
    trim_bounds,
    padded_trim_pseudo_bounds,
    triweight_kernel,
    uniform_kernel,
    weighted_kde,
)


@dataclass(frozen=True)
class AbsoluteProductLimitCDF:
    """Absolute product-limit CDF of a type-specific winning value.

    ``jump_masses`` are the reverse product-limit increments on ``value_nodes``.
    They deliberately retain their absolute scale.  The product-limit residual
    below the first observed bid is represented separately by
    ``lower_residual_mass`` instead of renormalizing the jumps to one.

    Values trimmed below and above the reliable bid interval are represented by
    nodes at ``-np.inf`` and ``np.inf`` respectively.  Consequently a finite
    CDF evaluation includes lower-tail jumps but excludes upper-tail jumps.
    """

    value_nodes: np.ndarray
    jump_masses: np.ndarray
    lower_residual_mass: float
    reliable_bounds: tuple[float, float]

    def __post_init__(self) -> None:
        nodes = np.asarray(self.value_nodes, dtype=float).reshape(-1)
        masses = np.asarray(self.jump_masses, dtype=float).reshape(-1)
        if nodes.shape != masses.shape:
            raise ValueError("value_nodes and jump_masses must have the same shape.")
        if np.any(np.isnan(nodes)):
            raise ValueError("value_nodes cannot contain NaN.")
        if np.any(~np.isfinite(masses)) or np.any(masses < -1e-14):
            raise ValueError("jump_masses must be finite and nonnegative.")

        residual = float(self.lower_residual_mass)
        if not np.isfinite(residual) or residual < -1e-14:
            raise ValueError("lower_residual_mass must be finite and nonnegative.")

        bounds = tuple(float(x) for x in self.reliable_bounds)
        if len(bounds) != 2:
            raise ValueError("reliable_bounds must contain exactly two values.")

        order = np.argsort(nodes, kind="stable")
        nodes = np.array(nodes[order], dtype=float, copy=True)
        masses = np.array(np.maximum(masses[order], 0.0), dtype=float, copy=True)
        total = residual + float(np.sum(masses))
        if not np.isclose(total, 1.0, rtol=1e-10, atol=1e-10):
            raise ValueError(
                "Product-limit residual and absolute jump masses must sum to one; "
                f"got {total:.16g}."
            )

        nodes.setflags(write=False)
        masses.setflags(write=False)
        object.__setattr__(self, "value_nodes", nodes)
        object.__setattr__(self, "jump_masses", masses)
        object.__setattr__(self, "lower_residual_mass", max(residual, 0.0))
        object.__setattr__(self, "reliable_bounds", bounds)

    @property
    def total_jump_mass(self) -> float:
        return float(np.sum(self.jump_masses))

    def cdf(self, x):
        """Evaluate the right-continuous absolute maximum CDF at ``x``."""

        x_arr = np.asarray(x, dtype=float)
        scalar = x_arr.ndim == 0
        x_flat = x_arr.reshape(-1)
        out = np.full(x_flat.shape, np.nan, dtype=float)
        valid = ~np.isnan(x_flat)
        if np.any(valid):
            cumulative = np.concatenate(([0.0], np.cumsum(self.jump_masses)))
            indices = np.searchsorted(self.value_nodes, x_flat[valid], side="right")
            levels = self.lower_residual_mass + cumulative[indices]
            out[valid] = np.clip(levels, 0.0, 1.0)
        out = out.reshape(x_arr.shape)
        return float(out) if scalar else out


@dataclass(frozen=True)
class PrimitiveValueCDF:
    """Primitive value CDF induced by a type-maximum product-limit CDF."""

    maximum_cdf: AbsoluteProductLimitCDF
    n_bidders: int

    def __post_init__(self) -> None:
        n_bidders = int(self.n_bidders)
        if n_bidders <= 0:
            raise ValueError("n_bidders must be positive.")
        object.__setattr__(self, "n_bidders", n_bidders)

    @property
    def reliable_bounds(self) -> tuple[float, float]:
        """Raw mapped bid-trim interval; it does not replace fixed cutoffs."""

        return self.maximum_cdf.reliable_bounds

    @property
    def value_nodes(self) -> np.ndarray:
        return self.maximum_cdf.value_nodes

    @property
    def maximum_jump_masses(self) -> np.ndarray:
        return self.maximum_cdf.jump_masses

    @property
    def maximum_lower_residual_mass(self) -> float:
        return self.maximum_cdf.lower_residual_mass

    @property
    def lower_residual_mass(self) -> float:
        return float(self.maximum_lower_residual_mass ** (1.0 / self.n_bidders))

    def cdf(self, x):
        """Evaluate the primitive CDF, ``F(v) = F_max(v) ** (1 / n)``."""

        maximum_level = self.maximum_cdf.cdf(x)
        result = np.asarray(maximum_level, dtype=float) ** (1.0 / self.n_bidders)
        return float(result) if result.ndim == 0 else result


def _bandwidth_fallback_scale(x: np.ndarray, default_scale: float = 1.0) -> float:
    arr = np.asarray(x, dtype=float).reshape(-1)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return float(default_scale)
    spread = float(np.max(finite) - np.min(finite))
    abs_level = float(np.max(np.abs(finite)))
    scale = max(spread, abs_level, float(default_scale))
    if not np.isfinite(scale) or scale <= 0:
        scale = float(default_scale)
    return float(scale)


def _ensure_positive_bandwidth(h: float, x: np.ndarray, default_scale: float = 1.0) -> float:
    if h is not None and np.isfinite(h) and float(h) > 0:
        return float(h)
    scale = _bandwidth_fallback_scale(x, default_scale=default_scale)
    return max(1e-4, 0.01 * scale)


def _validate_bandwidth_scalar(bandwidth_scalar: float) -> float:
    scalar = float(bandwidth_scalar)
    if not np.isfinite(scalar) or scalar <= 0:
        raise ValueError("bandwidth_scalar must be a finite positive number.")
    return scalar


def _scaled_rule_of_thumb(x: np.ndarray, bandwidth_scalar: float) -> float:
    return float(_validate_bandwidth_scalar(bandwidth_scalar) * bandwidth_rule_of_thumb(x))


def _pseudo_value_from_bid(b_value: float, denom_value: float) -> float:
    if not np.isfinite(b_value) or not np.isfinite(denom_value) or denom_value <= 0.0:
        return np.nan
    return float(float(b_value) + 1.0 / float(denom_value))


def _boundary_cdf_pdf_values(
    b_value: float,
    grid: np.ndarray,
    cdf_grid: np.ndarray,
    pdf_grid: np.ndarray,
) -> tuple[float, float]:
    b_eval = float(b_value)
    G_val = float(np.interp(b_eval, grid, cdf_grid, left=0.0, right=1.0))
    g_val = float(np.interp(b_eval, grid, pdf_grid, left=0.0, right=0.0))
    return G_val, g_val


def _reverse_hazard_at_bid(
    b_value: float,
    grid: np.ndarray,
    cdf_grid: np.ndarray,
    pdf_grid: np.ndarray,
) -> float:
    G_val, g_val = _boundary_cdf_pdf_values(b_value, grid, cdf_grid, pdf_grid)
    if not np.isfinite(G_val) or not np.isfinite(g_val) or G_val <= 0.0 or g_val <= 0.0:
        return np.nan
    return float(g_val / G_val)


def _boundary_G_over_g(
    b_value: float,
    grid: np.ndarray,
    cdf_grid: np.ndarray,
    pdf_grid: np.ndarray,
) -> float:
    G_val, g_val = _boundary_cdf_pdf_values(b_value, grid, cdf_grid, pdf_grid)
    if not np.isfinite(G_val) or not np.isfinite(g_val) or g_val <= 0.0:
        return np.nan
    return float(G_val / g_val)


def _trim_bound_pair(
    low_raw: float,
    high_raw: float,
    h_value: float,
    rho: int,
) -> tuple[float, float, float, float]:
    low_raw_f = float(low_raw)
    high_raw_f = float(high_raw)
    low_padded, high_padded = padded_trim_pseudo_bounds(low_raw_f, high_raw_f, h_value, rho)
    return low_raw_f, high_raw_f, float(low_padded), float(high_padded)


def _primitive_tail_masses_from_trimmed_winner_weights(
    weights: np.ndarray,
    low_mask: np.ndarray,
    high_mask: np.ndarray,
    n_bidders_of_type: int,
    lower_residual_mass: float = 0.0,
) -> dict[str, float]:
    w = np.asarray(weights, dtype=float).reshape(-1)
    low = np.asarray(low_mask, dtype=bool).reshape(-1)
    high = np.asarray(high_mask, dtype=bool).reshape(-1)
    if w.shape != low.shape or w.shape != high.shape:
        raise ValueError("weights, low_mask, and high_mask must have the same shape.")

    residual = float(lower_residual_mass)
    total_mass = residual + float(np.sum(w))
    if total_mass <= 0.0 or not np.isfinite(total_mass):
        return {
            "lower_mass": 0.0,
            "upper_mass": 0.0,
            "interior_mass": 0.0,
            "winner_lower_mass": 0.0,
            "winner_upper_mass": 0.0,
            "winner_interior_mass": 0.0,
        }

    lower_star = float(np.clip(residual + np.sum(w[low]), 0.0, 1.0))
    upper_star = float(np.clip(np.sum(w[high]), 0.0, 1.0 - lower_star))
    interior_star = float(max(1.0 - lower_star - upper_star, 0.0))

    exponent = 1.0 / float(max(int(n_bidders_of_type), 1))
    lower_mass = float(np.clip(lower_star ** exponent, 0.0, 1.0))
    upper_mass = float(np.clip(1.0 - (1.0 - upper_star) ** exponent, 0.0, 1.0 - lower_mass))
    interior_mass = float(max(1.0 - lower_mass - upper_mass, 0.0))
    return {
        "lower_mass": lower_mass,
        "upper_mass": upper_mass,
        "interior_mass": interior_mass,
        "winner_lower_mass": lower_star,
        "winner_upper_mass": upper_star,
        "winner_interior_mass": interior_star,
    }


class GPV_Estimator:
    """
    Estimator for GPV-style pseudo-values and density from bids.

    Usage:
      est = GPV_Estimator()
      est.fit(bids, I)

    Estimation procedure: 
        1) Flatten bids to 1D array. Checks. Set up parameters like h_g. 
        2) Estimate bid CDF G and density g at bids. KDE with bandwidth h_g can be slow for
           large samples, so grid + FFT convolution is used if available.
        3) Compute pseudo-values by inverting the GPV first-order condition on bids and trim 
        4) Use pseud-values to compute the density



    """
    def __init__(self, kernel: str = "triweight"):
        self.kernel_name = kernel
        self.bandwidth_scalar: float = 1.0
        # placeholders for results
        self.bids: Optional[np.ndarray] = None
        self.I: Optional[int] = None
        self.winner_only: Optional[bool] = None
        self.h_g: Optional[float] = None
        self.h_f: Optional[float] = None
        self.v_grid: Optional[np.ndarray] = None
        self.bids_min: Optional[float] = None
        self.bids_max: Optional[float] = None
        self.interior_low: Optional[float] = None
        self.interior_high: Optional[float] = None
        self.v_interior_low: Optional[float] = None
        self.v_interior_high: Optional[float] = None
        self.trim_bid_low: Optional[float] = None
        self.trim_bid_high: Optional[float] = None
        self.trim_pseudo_low_raw: Optional[float] = None
        self.trim_pseudo_high_raw: Optional[float] = None
        self.trim_pseudo_low_padded: Optional[float] = None
        self.trim_pseudo_high_padded: Optional[float] = None
        self.G_at_bids: Optional[np.ndarray] = None
        self.g_at_bids: Optional[np.ndarray] = None
        self.pseudo_vals: Optional[np.ndarray] = None
        self.pseudo_vals_interior: Optional[np.ndarray] = None
        self.F_I_on_grid: Optional[np.ndarray] = None
        self.F_on_grid: Optional[np.ndarray] = None
        self.f_on_v_grid: Optional[np.ndarray] = None
        self.rho_g: Optional[int] = None
        self.fast_grid: Optional[np.ndarray] = None
        self.fast_cdf: Optional[np.ndarray] = None
        self.fast_pdf: Optional[np.ndarray] = None

    @staticmethod
    def _fast_cdf_kde_grid(
        bids: np.ndarray,
        h: float,
        kernel_func,
        kernel_support_radius: float,
        grid_size: int,
        b_min: float,
        b_max: float,
        use_fft: bool = True,
        # Computes the CDF on the grid as a standard nonparametric CDF (points below grid value / n_total).
        # Computes the kernel density estimate on the grid. (This uses convolution and speeds it up with FFT)
        # Non-finite values are excluded from the grid and contribute only to the CDF mass.

    ):
        bids = np.asarray(bids, dtype=float).reshape(-1)
        n_total = bids.size
        if n_total == 0:
            raise ValueError("bids must be non-empty.")
        if not np.isfinite(h) or h <= 0:
            raise ValueError("h must be finite and positive.")
        if b_min >= b_max:
            raise ValueError("b_min must be less than b_max.")
        grid_size = max(int(grid_size), 3)
        x_grid = np.linspace(float(b_min), float(b_max), grid_size)
        dx = x_grid[1] - x_grid[0]
        if dx <= 0:
            raise ValueError("Invalid grid spacing; check b_min/b_max and grid_size.")
        finite_mask = np.isfinite(bids)
        bids_finite = bids[finite_mask]
        n = float(n_total)
        # CDF ranks do not depend on the density's binning or padded domain.
        # In particular, lower-infinite observations retain their CDF mass.
        cdf_grid = empirical_cdf(x_grid, bids)

        use_fft = bool(use_fft)
        if not use_fft:
            dens_grid = empirical_pdf_k(x_grid, bids, h, kernel_func=kernel_func).flatten()
            return x_grid, cdf_grid, dens_grid

        radius = float(kernel_support_radius)
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("kernel_support_radius must be finite and positive.")
        half = int(np.ceil(radius * h / dx))
        half = max(1, half) # at least one grid point to the left and right to evaluate
        # A finite observation outside the requested grid still contributes if
        # its kernel overlaps the grid. Bin on an extended grid, then crop the
        # convolution; never clamp exterior observations onto an output edge.
        padded_size = grid_size + 2 * half
        padded_min = float(b_min) - half * dx
        contributing = bids_finite[
            (bids_finite >= b_min - radius * h)
            & (bids_finite <= b_max + radius * h)
        ]
        idx = np.rint((contributing - padded_min) / dx).astype(int)
        counts = np.bincount(idx, minlength=padded_size).astype(float)
        lags = np.arange(-half, half + 1) * dx  # lags for kernel evaluation, evalute points [-half, ...,0,..., half]
        kernel = kernel_func(lags / h) / h # precomputed kernel values for the covolution scaled by bandwidth h
        dens_grid = fftconvolve(counts, kernel, mode="same")[half:half + grid_size] / n
        return x_grid, cdf_grid, dens_grid

    # ---------- main fit procedure ----------
    def fit(
        self,
        bids: np.ndarray,
        I: int,
        h_g: float = None,
        bandwidth_scalar: float = 1.0,
        rho_g: int = 2,
        grid_size: int = 500,
        b_grid_min: float = None,
        b_grid_max: float = None,
        v_grid_min: float = None,
        v_grid_max: float = None,
        winner_only: bool = False,
        use_fft_grid: bool = True,
        fft_grid_size: int = 10000,
    ):
        """
        Compute pseudo-values and an estimated density on those pseudo-values.

        Parameters
        ----------
        bids : array-like
            DataFrame or array with shape (L, I); 2D inputs are flattened.
        I : int
            Number of bidders.
        h_g : optional float
            Bandwidth for the bid CDF/density; if None uses rule-of-thumb.
        rho_g : int
            trimming multipliers used in GPV for boundary exclusion.
        fft_grid_size : int
            Internal smoothing grid size for both stages; defaults to 10,000.
        """

    ## Step 1: Checks, set up parameters, estimate G and g at bids.
        if grid_size <= 1:
            raise ValueError("grid_size must be greater than 1.")
        bids = np.asarray(bids, dtype=float).flatten()
        if bids.size == 0:
            raise ValueError("bids must be non-empty.")
        if I <= 1:
            raise ValueError("I must be greater than 1.")
        self.bandwidth_scalar = _validate_bandwidth_scalar(bandwidth_scalar)
        self.bids = bids
        self.I = int(I)
        self.winner_only = bool(winner_only)
        self.rho_g = int(rho_g)
        kernel_spec = get_kernel_spec(self.kernel_name)
        kernel_func = kernel_spec["func"]
        kernel_support_radius = kernel_spec["support_radius"]
        bids_min = float(bids.min())
        bids_max = float(bids.max())
        self.bids_min = bids_min
        self.bids_max = bids_max

        # bandwidth for g
        if h_g is None:
            self.h_g = _scaled_rule_of_thumb(bids, self.bandwidth_scalar)
        else:
            self.h_g = float(h_g)
        self.h_g = _ensure_positive_bandwidth(
            self.h_g,
            bids,
            default_scale=max(abs(bids_max), abs(bids_min), 1.0),
        )



    ## Step 2: estimate G and g at bids via grid + FFT convolution
        b_min = bids_min if b_grid_min is None else float(b_grid_min)
        b_max = bids_max if b_grid_max is None else float(b_grid_max)
        if b_min >= b_max:
            raise ValueError("b_grid_min must be less than b_grid_max.")

        fast_grid, fast_cdf, fast_pdf = self._fast_cdf_kde_grid(
            bids,
            self.h_g,
            kernel_func,
            kernel_support_radius,
            int(fft_grid_size),
            b_min,
            b_max,
            use_fft=use_fft_grid,
        )
        self.fast_grid = fast_grid
        self.fast_cdf = fast_cdf
        self.fast_pdf = fast_pdf

        # compute G and g via the grid, then interpolate to bids
        self.G_at_bids = np.interp(bids, fast_grid, fast_cdf, left=0.0, right=1.0)
        self.g_at_bids = np.interp(bids, fast_grid, fast_pdf, left=0.0, right=0.0)

        ratio_bids = np.full_like(self.G_at_bids, np.inf, dtype=float)
        g_mask = self.g_at_bids > 0
        ratio_bids[g_mask] = self.G_at_bids[g_mask] / self.g_at_bids[g_mask]

    ## Step 3: invert the GPV first-order condition on bids.
        # IMPORTANT: one needs to keep the entire sample size for the final KDE step, removing some observations will overstate the density.
        interior_low, interior_high = trim_bounds(bids_min, bids_max, self.h_g, self.rho_g)
        self.interior_low = float(interior_low)
        self.interior_high = float(interior_high)
        self.trim_bid_low = float(interior_low)
        self.trim_bid_high = float(interior_high)
        low_mask = bids < interior_low
        high_mask = bids > interior_high
        interior_mask = ~(low_mask | high_mask)
        pseudo_vals_interior = np.array([], dtype=float)
        if np.any(interior_mask):
            pseudo_vals_interior = inversion_homogeneous(
                bids[interior_mask],
                self.I,
                ratio_bids[interior_mask],
                winner_only=self.winner_only,
            )
        self.h_f = _scaled_rule_of_thumb(pseudo_vals_interior, self.bandwidth_scalar)

        trim_low_ratio = _boundary_G_over_g(interior_low, fast_grid, fast_cdf, fast_pdf)
        trim_high_ratio = _boundary_G_over_g(interior_high, fast_grid, fast_cdf, fast_pdf)
        self.trim_pseudo_low_raw = float(
            inversion_homogeneous(
                np.asarray([float(interior_low)], dtype=float),
                self.I,
                np.asarray([trim_low_ratio], dtype=float),
                winner_only=self.winner_only,
            )[0]
        ) if np.isfinite(trim_low_ratio) else np.nan
        self.trim_pseudo_high_raw = float(
            inversion_homogeneous(
                np.asarray([float(interior_high)], dtype=float),
                self.I,
                np.asarray([trim_high_ratio], dtype=float),
                winner_only=self.winner_only,
            )[0]
        ) if np.isfinite(trim_high_ratio) else np.nan
        _, _, low_padded, high_padded = _trim_bound_pair(
            self.trim_pseudo_low_raw,
            self.trim_pseudo_high_raw,
            self.h_f,
            self.rho_g,
        )
        if np.isfinite(low_padded):
            self.trim_pseudo_low_padded = float(low_padded)
            self.v_interior_low = float(self.trim_pseudo_low_padded)
        else:
            self.trim_pseudo_low_padded = np.nan
            self.v_interior_low = None
        if np.isfinite(high_padded):
            self.trim_pseudo_high_padded = float(high_padded)
            self.v_interior_high = float(self.trim_pseudo_high_padded)
        else:
            self.trim_pseudo_high_padded = np.nan
            self.v_interior_high = None

        pseudo_vals = np.full_like(bids, np.inf, dtype=float)
        pseudo_vals[low_mask] = -np.inf # Set the value to -inf for low bids, because it keeps the CDF consistent and removes it from the density estimation (apart from preventing the reweighting)
        if pseudo_vals_interior.size > 0:
            pseudo_vals[interior_mask] = pseudo_vals_interior
        self.pseudo_vals = pseudo_vals
        self.pseudo_vals_interior = pseudo_vals_interior
        
    ## Step 4: estimate the value density by kernel smoothing.

        pseudo_vals_full = self.pseudo_vals
        if v_grid_min is None or v_grid_max is None:
            raise ValueError("v_grid_min and v_grid_max must be provided for density estimation.")
        f_min = float(v_grid_min)
        f_max = float(v_grid_max)
        if f_min >= f_max:
            raise ValueError("v_grid_min must be less than v_grid_max.")
        self.h_f = _ensure_positive_bandwidth(
            self.h_f,
            pseudo_vals_interior,
            default_scale=max(f_max - f_min, 1.0),
        )
        self.v_grid = np.linspace(f_min, f_max, grid_size)

        f_grid, f_cdf, f_pdf = self._fast_cdf_kde_grid(
            pseudo_vals_full,
            self.h_f,
            kernel_func,
            kernel_support_radius,
            int(fft_grid_size),
            f_min,
            f_max,
            use_fft=use_fft_grid,
        )
        f_I_on_grid = np.interp(self.v_grid, f_grid, f_pdf, left=0.0, right=0.0)
        F_I_on_grid = np.interp(self.v_grid, f_grid, f_cdf, left=0.0, right=1.0)
        
        if self.winner_only: # winner only adjustment necessary
            self.F_I_on_grid = F_I_on_grid
            self.F_on_grid = np.power(self.F_I_on_grid, 1.0 / self.I)
            denom = self.I * self.F_on_grid ** (self.I - 1.0)
            self.f_on_v_grid = np.zeros_like(f_I_on_grid)
            denom_mask = np.isfinite(denom) & (denom > 0)
            self.f_on_v_grid[denom_mask] = f_I_on_grid[denom_mask] / denom[denom_mask]
        else:
            self.F_I_on_grid = np.array([])
            self.F_on_grid = np.array([])
            self.f_on_v_grid = f_I_on_grid

        return self

    def summary(self) -> dict:
        return {
            'N_bids': None if self.bids is None else int(self.bids.size),
            'I': self.I,
            'winner_only': self.winner_only,
            'bandwidth_scalar': float(self.bandwidth_scalar),
            'h_g': float(self.h_g) if self.h_g is not None else None,
            'h_f': float(self.h_f) if self.h_f is not None else None,
            'n_pseudo_interior': None if self.pseudo_vals_interior is None else int(self.pseudo_vals_interior.size)
        }


class GPV_Estimator_Two_Types:
    """
    Two-type GPV estimator using all bids with known group ordering.

    Input format (winner_only=False):
      - bids: DataFrame or array shape (L, n1+n2) with group 1 columns first, group 2 columns last.
      - types: optional array of same length as bids.flatten().

    Input format (winner_only=True):
      - bids: DataFrame or array shape (L, 2) with columns [winning_bid, winner_group].


    Procedure: 
        1) Flatten bids to 1D array. Checks. Set up parameters like h_g. 
        2) Estimate bid CDF G and density g at bids. KDE with bandwidth h_g can be slow for
           large samples, so grid + FFT convolution is used if available.
        3) Compute pseudo-values by inverting the GPV first-order condition on bids and trim 
        4) Use pseud-values to compute the density
    """

    def __init__(self, kernel: str = "triweight", winner_only: bool = False):
        self.kernel_name = kernel
        self.bandwidth_scalar: float = 1.0
        self.n1: Optional[int] = None
        self.n2: Optional[int] = None
        self.h_g1: Optional[float] = None
        self.h_g2: Optional[float] = None
        self.h_f1: Optional[float] = None
        self.h_f2: Optional[float] = None
        self.winner_only: bool = bool(winner_only)
        self.v_grid: Optional[np.ndarray] = None
        self.f1_on_v_grid: Optional[np.ndarray] = None
        self.f2_on_v_grid: Optional[np.ndarray] = None
        self.f_on_v_grid: Optional[np.ndarray] = None
        self.which_type: Optional[int] = None
        self.df_results: Optional[pd.DataFrame] = None
        self.b_nodes: Optional[np.ndarray] = None
        self.v1_nodes: Optional[np.ndarray] = None
        self.v2_nodes: Optional[np.ndarray] = None
        self.h_r: Optional[float] = None
        self.rho_g: Optional[int] = None
        self.b_min: Optional[float] = None
        self.b_max: Optional[float] = None
        self.trim_bid_bounds_by_type: Optional[dict[int, tuple[float, float]]] = None
        self.trim_pseudo_bounds_by_type: Optional[dict[int, tuple[float, float]]] = None
        self.trim_pseudo_bounds_padded_by_type: Optional[dict[int, tuple[float, float]]] = None

    ## Step 1: check for errors, flatten inputs
    @staticmethod
    def _flatten_inputs(bids, types, n1: int, n2: int):
        bids = np.asarray(bids, dtype=float)
        if types is None:
            if bids.ndim != 2:
                raise ValueError("If types is None, bids must be 2D (L, I) ordered by type.")
            I = bids.shape[1]
            if I != (n1 + n2):
                raise ValueError(f"bids has {I} columns but n1+n2={n1+n2}.")
            b1 = bids[:, :n1].reshape(-1)
            b2 = bids[:, n1:].reshape(-1)
            bids_flat = np.concatenate([b1, b2], axis=0)
            types_flat = np.concatenate(
                [np.ones_like(b1, dtype=int), 2 * np.ones_like(b2, dtype=int)],
                axis=0,
            )
            return bids_flat, types_flat
        bids_flat = bids.reshape(-1)
        types_flat = np.asarray(types, dtype=int).reshape(-1)
        if bids_flat.shape[0] != types_flat.shape[0]:
            raise ValueError("bids and types must have the same number of elements.")
        return bids_flat, types_flat

    @staticmethod
    def _grid_cdf_pdf(
        sample,
        h,
        kernel_func,
        kernel_support_radius: float,
        grid_size: int = 10000,
        use_fft: bool = True,
        b_min: float = None,
        b_max: float = None,
    ):
        sample = np.asarray(sample, dtype=float).reshape(-1)
        if sample.size == 0:
            raise ValueError("sample must be non-empty.")
        if b_min is None or b_max is None:
            finite_mask = np.isfinite(sample)
            if not np.any(finite_mask):
                raise ValueError("sample has no finite values to set grid bounds.")
            b_min = float(np.min(sample[finite_mask]))
            b_max = float(np.max(sample[finite_mask]))
        return GPV_Estimator._fast_cdf_kde_grid(
            sample,
            h,
            kernel_func,
            kernel_support_radius,
            int(grid_size),
            float(b_min),
            float(b_max),
            use_fft=use_fft,
        )

    def fit(
        self,
        bids,
        I: int,
        n1: int = None,
        n2: int = None,
        types=None,
        h_g1: float = None,
        h_g2: float = None,
        bandwidth_scalar: float = 1.0,
        rho_g: int = 2,
        grid_size: int = 500,
        b_grid_min: float = None,
        b_grid_max: float = None,
        v_grid_min: float = None,
        v_grid_max: float = None,
        which_type: int = 1,
        winner_only: bool = None,
        h_r: float = None,
        h_gstar1: float = None,
        h_gstar2: float = None,
        bid_interior_bounds: tuple[float, float] = None,
    ):
        self.bandwidth_scalar = _validate_bandwidth_scalar(bandwidth_scalar)
        use_winner_only = self.winner_only if winner_only is None else bool(winner_only)
        if use_winner_only:
            impl = GPV_Estimator_Two_Types_Winner_Only(kernel=self.kernel_name)
            impl.fit(
                bids,
                I,
                n1=n1,
                n2=n2,
                h_r=h_r,
                h_gstar1=h_gstar1,
                h_gstar2=h_gstar2,
                bid_interior_bounds=bid_interior_bounds,
                bandwidth_scalar=self.bandwidth_scalar,
                rho_g=rho_g,
                grid_size=grid_size,
                v_grid_min=v_grid_min,
                v_grid_max=v_grid_max,
                which_type=which_type,
            )
            self.__dict__.update(impl.__dict__)
            self.winner_only = True
            return self
        if n1 is None or n2 is None:
            raise ValueError("n1 and n2 must be provided.")
        self.n1 = int(n1)
        self.n2 = int(n2)
        self.which_type = int(which_type)
        self.winner_only = False
        kernel_spec = get_kernel_spec(self.kernel_name)
        kernel_func = kernel_spec["func"]
        kernel_support_radius = kernel_spec["support_radius"]

        bids_flat, types_flat = self._flatten_inputs(bids, types, self.n1, self.n2)
        b1 = bids_flat[types_flat == 1]
        b2 = bids_flat[types_flat == 2]
        if b1.size == 0 or b2.size == 0:
            raise ValueError("Need non-empty bids for both types.")
        b_min = float(np.min(bids_flat)) if b_grid_min is None else float(b_grid_min)
        b_max = float(np.max(bids_flat)) if b_grid_max is None else float(b_grid_max)
        if b_min >= b_max:
            raise ValueError("b_grid_min must be less than b_grid_max.")
        self.b_min = b_min
        self.b_max = b_max

        self.h_g1 = float(h_g1) if h_g1 is not None else _scaled_rule_of_thumb(b1, self.bandwidth_scalar)
        self.h_g2 = float(h_g2) if h_g2 is not None else _scaled_rule_of_thumb(b2, self.bandwidth_scalar)
    ## Step 2: estimate G and g at bids via grid + FFT convolution
        grid1, G1_grid, g1_grid = self._grid_cdf_pdf(
            b1,
            self.h_g1,
            kernel_func,
            kernel_support_radius,
            grid_size=10000,
            use_fft=True,
            b_min=b_min,
            b_max=b_max,
        )
        grid2, G2_grid, g2_grid = self._grid_cdf_pdf(
            b2,
            self.h_g2,
            kernel_func,
            kernel_support_radius,
            grid_size=10000,
            use_fft=True,
            b_min=b_min,
            b_max=b_max,
        )

        G1_b1 = np.interp(b1, grid1, G1_grid, left=0.0, right=1.0)
        g1_b1 = np.interp(b1, grid1, g1_grid, left=0.0, right=0.0)
        G1_b2 = np.interp(b2, grid1, G1_grid, left=0.0, right=1.0)
        g1_b2 = np.interp(b2, grid1, g1_grid, left=0.0, right=0.0)

        G2_b1 = np.interp(b1, grid2, G2_grid, left=0.0, right=1.0)
        g2_b1 = np.interp(b1, grid2, g2_grid, left=0.0, right=0.0)
        G2_b2 = np.interp(b2, grid2, G2_grid, left=0.0, right=1.0)
        g2_b2 = np.interp(b2, grid2, g2_grid, left=0.0, right=0.0)

        haz1_b1 = np.zeros_like(G1_b1)
        haz2_b1 = np.zeros_like(G2_b1)
        mask1 = (G1_b1 > 0) & (g1_b1 > 0)
    # Step 3: compute inverse bidding functions for each type.
        mask2 = (G2_b1 > 0) & (g2_b1 > 0)
        haz1_b1[mask1] = g1_b1[mask1] / G1_b1[mask1]
        haz2_b1[mask2] = g2_b1[mask2] / G2_b1[mask2]
        denom1 = (self.n1 - 1) * haz1_b1 + self.n2 * haz2_b1
        v1 = b1 + np.where(denom1 > 0, 1.0 / denom1, np.inf)

        haz1_b2 = np.zeros_like(G1_b2)
        haz2_b2 = np.zeros_like(G2_b2)
        mask3 = (G1_b2 > 0) & (g1_b2 > 0)
        mask4 = (G2_b2 > 0) & (g2_b2 > 0)
        haz1_b2[mask3] = g1_b2[mask3] / G1_b2[mask3]
        haz2_b2[mask4] = g2_b2[mask4] / G2_b2[mask4]
        denom2 = self.n1 * haz1_b2 + (self.n2 - 1) * haz2_b2
        v2 = b2 + np.where(denom2 > 0, 1.0 / denom2, np.inf)

        # Step 3.2: trim in bid space and mark tails with +/-inf.
        # DANGEROUS: later KDE must keep the full L*n mass (prevent reweighting).
        min_b1, max_b1 = float(b1.min()), float(b1.max())
        min_b2, max_b2 = float(b2.min()), float(b2.max())
        low1, high1 = trim_bounds(min_b1, max_b1, self.h_g1, rho_g)
        low2, high2 = trim_bounds(min_b2, max_b2, self.h_g2, rho_g)
        low1_mask = b1 < low1
        high1_mask = b1 > high1
        interior1_mask = ~(low1_mask | high1_mask)
        low2_mask = b2 < low2
        high2_mask = b2 > high2
        interior2_mask = ~(low2_mask | high2_mask)

        haz1_low1 = _reverse_hazard_at_bid(low1, grid1, G1_grid, g1_grid)
        haz2_low1 = _reverse_hazard_at_bid(low1, grid2, G2_grid, g2_grid)
        haz1_high1 = _reverse_hazard_at_bid(high1, grid1, G1_grid, g1_grid)
        haz2_high1 = _reverse_hazard_at_bid(high1, grid2, G2_grid, g2_grid)
        v1_low_raw = _pseudo_value_from_bid(low1, (self.n1 - 1) * haz1_low1 + self.n2 * haz2_low1)
        v1_high_raw = _pseudo_value_from_bid(high1, (self.n1 - 1) * haz1_high1 + self.n2 * haz2_high1)

        haz1_low2 = _reverse_hazard_at_bid(low2, grid1, G1_grid, g1_grid)
        haz2_low2 = _reverse_hazard_at_bid(low2, grid2, G2_grid, g2_grid)
        haz1_high2 = _reverse_hazard_at_bid(high2, grid1, G1_grid, g1_grid)
        haz2_high2 = _reverse_hazard_at_bid(high2, grid2, G2_grid, g2_grid)
        v2_low_raw = _pseudo_value_from_bid(low2, self.n1 * haz1_low2 + (self.n2 - 1) * haz2_low2)
        v2_high_raw = _pseudo_value_from_bid(high2, self.n1 * haz1_high2 + (self.n2 - 1) * haz2_high2)

        v1_full = np.full_like(v1, np.inf, dtype=float)
        v2_full = np.full_like(v2, np.inf, dtype=float)
        v1_full[low1_mask] = -np.inf
        v2_full[low2_mask] = -np.inf
        v1_full[interior1_mask] = v1[interior1_mask]
        v2_full[interior2_mask] = v2[interior2_mask]
    ## Step 4: estimate the value density by kernel smoothing.
        if v_grid_min is None or v_grid_max is None:
            raise ValueError("v_grid_min and v_grid_max must be provided.")
        if v_grid_min >= v_grid_max:
            raise ValueError("v_grid_min must be less than v_grid_max.")
        self.v_grid = np.linspace(float(v_grid_min), float(v_grid_max), grid_size)

       
        self.h_f1 = _scaled_rule_of_thumb(v1[np.isfinite(v1)], self.bandwidth_scalar)
        self.h_f2 = _scaled_rule_of_thumb(v2[np.isfinite(v2)], self.bandwidth_scalar)

        _, _, v1_low_padded, v1_high_padded = _trim_bound_pair(v1_low_raw, v1_high_raw, self.h_f1, rho_g)
        _, _, v2_low_padded, v2_high_padded = _trim_bound_pair(v2_low_raw, v2_high_raw, self.h_f2, rho_g)

        self.trim_bid_bounds_by_type = {
            1: (float(low1), float(high1)),
            2: (float(low2), float(high2)),
        }
        self.trim_pseudo_bounds_by_type = {
            1: (float(v1_low_raw), float(v1_high_raw)),
            2: (float(v2_low_raw), float(v2_high_raw)),
        }
        self.trim_pseudo_bounds_padded_by_type = {
            1: (float(v1_low_padded), float(v1_high_padded)),
            2: (float(v2_low_padded), float(v2_high_padded)),
        }

        v1_grid, _, v1_pdf = self._grid_cdf_pdf(
            v1_full,
            self.h_f1,
            kernel_func,
            kernel_support_radius,
            grid_size=10000,
            use_fft=True,
            b_min=v_grid_min,
            b_max=v_grid_max,
        )
        v2_grid, _, v2_pdf = self._grid_cdf_pdf(
            v2_full,
            self.h_f2,
            kernel_func,
            kernel_support_radius,
            grid_size=10000,
            use_fft=True,
            b_min=v_grid_min,
            b_max=v_grid_max,
        )
        self.f1_on_v_grid = np.interp(self.v_grid, v1_grid, v1_pdf, left=0.0, right=0.0)
        self.f2_on_v_grid = np.interp(self.v_grid, v2_grid, v2_pdf, left=0.0, right=0.0)

        if self.which_type == 2:
            self.f_on_v_grid = self.f2_on_v_grid
        else:
            self.f_on_v_grid = self.f1_on_v_grid

        self.df_results = pd.DataFrame(
            {
                "v_grid": self.v_grid,
                "f1_on_grid": self.f1_on_v_grid,
                "f2_on_grid": self.f2_on_v_grid,
            }
        )
        return self


class GPV_Estimator_Two_Types_Winner_Only:
    """
    Two-type GPV estimator using winner-only bids with known winner group.

    Input format:
      - winning_data: DataFrame or array shape (L, 2) with columns
        ["winning_bid", "winner_group"].


    Procedure:
        1) estimate each winner-type subdensity with a common bandwidth
        2) divide by the empirical transaction-price CDF
        3) compute pseudo-values at unique bids
        4) reverse the KM weights 
        5) Compute the weighted KDE on the pseudo-values with those weights
        6) Adjust for winner-only
    """

    def __init__(self, kernel: str = "triweight"):
        self.kernel_name = kernel
        self.bandwidth_scalar: float = 1.0
        self.n1: Optional[int] = None
        self.n2: Optional[int] = None
        self.h_r1: Optional[float] = None
        self.h_r2: Optional[float] = None
        self.h_r: Optional[float] = None
        self.h_gstar1: Optional[float] = None
        self.h_gstar2: Optional[float] = None
        self.h_fstar1: Optional[float] = None
        self.h_fstar2: Optional[float] = None
        self.v_grid: Optional[np.ndarray] = None
        self.f1_on_v_grid: Optional[np.ndarray] = None
        self.f2_on_v_grid: Optional[np.ndarray] = None
        self.f_on_v_grid: Optional[np.ndarray] = None
        self.which_type: Optional[int] = None
        self.df_results: Optional[pd.DataFrame] = None
        self.b_min: Optional[float] = None
        self.b_max: Optional[float] = None
        self.rho_g: Optional[int] = None
        self.trim_bid_bounds_by_type: Optional[dict[int, tuple[float, float]]] = None
        self.trim_pseudo_bounds_by_type: Optional[dict[int, tuple[float, float]]] = None
        self.trim_pseudo_bounds_padded_by_type: Optional[dict[int, tuple[float, float]]] = None
        self.counterfactual_tail_masses_by_type: Optional[dict[int, dict[str, float]]] = None
        self.product_limit_max_cdf_by_type: Optional[dict[int, AbsoluteProductLimitCDF]] = None
        self.primitive_cdf_by_type: Optional[dict[int, PrimitiveValueCDF]] = None
        self.reliable_value_bounds_by_type: Optional[dict[int, tuple[float, float]]] = None
        self.bid_interior_bounds: Optional[tuple[float, float]] = None

# Step 0: set up helper functions
    @staticmethod
    def _parse_winner_data(data): 
        if isinstance(data, tuple) and len(data) == 2:
            return np.asarray(data[0], dtype=float), np.asarray(data[1], dtype=int)
        arr = np.asarray(data)
        if arr.ndim != 2 or arr.shape[1] < 2:
            raise ValueError("winner-only data must have two columns: bid, group")
        return arr[:, 0].astype(float), arr[:, 1].astype(int)

    @staticmethod 
    # computes the reverse hazard increments from the winning bids and their groups
    # returns: sorted unique bid values, d1 and d2 counts at each unique increment, risk is the cumulative count
    def _reverse_hazard_increments(bids: np.ndarray, groups: np.ndarray):
        bids = np.asarray(bids, dtype=float).reshape(-1)
        groups = np.asarray(groups, dtype=int).reshape(-1)
        order = np.argsort(bids)
        b_sorted = bids[order]
        g_sorted = groups[order]
        uniq, inv_sorted = np.unique(b_sorted, return_inverse=True)
        counts = np.bincount(inv_sorted, minlength=uniq.size).astype(float)
        d1 = np.bincount(inv_sorted, weights=(g_sorted == 1), minlength=uniq.size).astype(float)
        d2 = np.bincount(inv_sorted, weights=(g_sorted == 2), minlength=uniq.size).astype(float)
        risk = np.cumsum(counts)
        inv_original = np.empty_like(inv_sorted)
        inv_original[order] = inv_sorted
        return uniq, d1, d2, risk, inv_original

    @staticmethod
    # take increments and returns the smoothed reverse hazard rate at b_eval points
    # it smoothes the increments from above
    def _smooth_reverse_hazard(b_eval, nodes, increments, h, kernel_func):
        b_eval = np.asarray(b_eval, dtype=float).reshape(-1)
        nodes = np.asarray(nodes, dtype=float).reshape(-1)
        inc = np.asarray(increments, dtype=float).reshape(-1)
        if nodes.size == 0 or h <= 0:
            return np.zeros_like(b_eval)
        out = np.empty_like(b_eval)
        for start in range(0, b_eval.size, 128):
            u = (b_eval[start:start + 128, None] - nodes[None, :]) / h
            out[start:start + 128] = (kernel_func(u) * inc[None, :]).sum(axis=1) / h
        return out

    @staticmethod
    # returns the same smoothed reverse hazard values but on a grid
    def _smooth_reverse_hazard_grid(
        b_eval,
        nodes,
        increments,
        h,
        kernel_func,
        kernel_support_radius: float,
        grid_size: int = 10000,
    ):
        b_eval = np.asarray(b_eval, dtype=float).reshape(-1)
        nodes = np.asarray(nodes, dtype=float).reshape(-1)
        inc = np.asarray(increments, dtype=float).reshape(-1)
        if nodes.size == 0 or h <= 0:
            return np.zeros_like(b_eval)
        if fftconvolve is None:
            return GPV_Estimator_Two_Types_Winner_Only._smooth_reverse_hazard(
                b_eval, nodes, increments, h, kernel_func
            )
        x_min = float(nodes.min())
        x_max = float(nodes.max())
        if x_min == x_max:
            out = np.zeros_like(b_eval)
            out[b_eval == x_min] = inc.sum() / h
            return out
        grid_size = max(int(grid_size), 3)
        x_grid = np.linspace(x_min, x_max, grid_size)
        dx = x_grid[1] - x_grid[0]
        if dx <= 0:
            return GPV_Estimator_Two_Types_Winner_Only._smooth_reverse_hazard(
                b_eval, nodes, increments, h, kernel_func
            )
        idx = np.round((nodes - x_min) / dx).astype(int)
        idx = np.clip(idx, 0, grid_size - 1)
        delta_bin = np.bincount(idx, weights=inc, minlength=grid_size)
        half = int(np.ceil(float(kernel_support_radius) * h / dx))
        half = max(1, half)
        lags = np.arange(-half, half + 1) * dx
        kernel = kernel_func(lags / h) / h
        r_grid = fftconvolve(delta_bin, kernel, mode="same")
        result = np.interp(b_eval, x_grid, r_grid, left=0.0, right=0.0)
        if kernel_func in (triweight_kernel, uniform_kernel):
            # FFT roundoff and grid interpolation can leak positive density
            # into empty compact-kernel windows, creating enormous inverses.
            # Test the original nodes, without imposing a density threshold.
            # Both kernels are positive between their support endpoints; the
            # kernel itself decides whether an endpoint contributes.
            active = np.sort(nodes[inc > 0])
            occupied = np.zeros(b_eval.shape, dtype=bool)
            if active.size:
                positions = np.searchsorted(active, b_eval)
                left = active[np.clip(positions - 1, 0, active.size - 1)]
                right = active[np.clip(positions, 0, active.size - 1)]
                occupied = (kernel_func((b_eval - left) / h) > 0) | (kernel_func((b_eval - right) / h) > 0)
            result[~occupied] = 0.0
        return result

    def fit(
        self,
        winning_data,
        I: int,
        n1: int = None,
        n2: int = None,
        h_r: float = None,
        h_gstar1: float = None,
        h_gstar2: float = None,
        bandwidth_scalar: float = 1.0,
        rho_g: int = 2,
        grid_size: int = 500,
        v_grid_min: float = None,
        v_grid_max: float = None,
        which_type: int = 1,
        bid_interior_bounds: tuple[float, float] = None,
        robust_bandwidth: bool = False,
        exact_smoothing: bool = False,
        first_step_grid_size: int | None = 10000,
    ):
        """Fit the paper's winner-only estimator.

        ``bid_interior_bounds`` is a fixed common bid interval B1, chosen before
        observing the sample. It is intersected with pooled bid-tail trimming.
        ``None`` retains bandwidth-only trimming for existing callers; the
        paper's fixed-interior construction requires explicit bounds.
        ``h_gstar1`` and ``h_gstar2`` remain aliases for the single common
        first-step bandwidth and must agree with any other supplied alias.
        ``robust_bandwidth`` replaces the standard deviation by its minimum
        with IQR/1.349 in both bandwidth rules. ``exact_smoothing`` evaluates
        the same kernel sum in blocks instead of approximating it on a grid.
        Defaults preserve the simulation settings. A zero count is allowed
        for an absent type; no primitive CDF is returned for that type.
        ``first_step_grid_size=None`` grows the convolution grid with sample
        size (at least 10,000 points); an integer fixes its resolution.
        A type with positive finite recovered mass but no positive rule-of-thumb
        second-stage bandwidth raises ``ValueError`` rather than returning a
        zero density. The absolute and primitive CDFs remain available on the
        estimator for callers that only need the recovered distribution.
        """
        if n1 is None or n2 is None:
            raise ValueError("n1 and n2 must be provided.")
        if any(not np.isfinite(n) or n < 0 or n != int(n) for n in (n1, n2)) or n1 + n2 < 2 or I != n1 + n2:
            raise ValueError("Nonnegative integer type counts summing to I >= 2 are required.")
        self.n1 = int(n1)
        self.n2 = int(n2)
        self.which_type = int(which_type)
        self.bandwidth_scalar = _validate_bandwidth_scalar(bandwidth_scalar)
        kernel_spec = get_kernel_spec(self.kernel_name)
        kernel_func = kernel_spec["func"]
        kernel_support_radius = kernel_spec["support_radius"]
        self.rho_g = int(rho_g)

        winning_bids, winner_groups = self._parse_winner_data(winning_data)
        if winning_bids.size == 0:
            raise ValueError("winning_bids must be non-empty.")
        if not np.all(np.isfinite(winning_bids)):
            raise ValueError("winning_bids must be finite.")
        if not np.all(np.isin(winner_groups, [1, 2])):
            raise ValueError("winner_groups must be in {1,2}.")
        if (self.n1 == 0 and np.any(winner_groups == 1)) or (self.n2 == 0 and np.any(winner_groups == 2)):
            raise ValueError("An absent type cannot be the winner.")
        self.b_min = float(winning_bids.min())
        self.b_max = float(winning_bids.max())

        if bid_interior_bounds is not None:
            bounds = np.asarray(bid_interior_bounds, dtype=float)
            if bounds.shape != (2,) or not np.all(np.isfinite(bounds)) or bounds[0] >= bounds[1]:
                raise ValueError("bid_interior_bounds must be two finite, increasing bounds.")
            self.bid_interior_bounds = (float(bounds[0]), float(bounds[1]))
        else:
            self.bid_interior_bounds = None

        # Step 1: reverse-hazard increments at unique bids.
        b_nodes, d1, d2, risk, _ = self._reverse_hazard_increments(
            winning_bids, winner_groups
        )

        delta1 = np.zeros_like(d1, dtype=float)
        delta2 = np.zeros_like(d2, dtype=float)
        mask = risk > 0
        delta1[mask] = d1[mask] / risk[mask]
        delta2[mask] = d2[mask] / risk[mask]

        # Step 2: use one pooled first-step bandwidth. Legacy type-specific
        # arguments can specify this common value, but cannot disagree.
        supplied_bandwidths = [float(h) for h in (h_r, h_gstar1, h_gstar2) if h is not None]
        common_h_r = supplied_bandwidths[0] if supplied_bandwidths else self.bandwidth_scalar * bandwidth_rule_of_thumb(
            winning_bids, robust=robust_bandwidth
        )
        if not np.isfinite(common_h_r) or common_h_r <= 0:
            raise ValueError("The common reverse-hazard bandwidth must be finite and positive.")
        if any(not np.isclose(h, common_h_r, rtol=1e-12, atol=0.0) for h in supplied_bandwidths):
            raise ValueError("Winner-only estimation requires one common first-step bandwidth; h_r and h_gstar aliases must agree.")
        self.h_r = self.h_r1 = self.h_r2 = common_h_r
        self.h_gstar1 = self.h_gstar2 = common_h_r

        low_b, high_b = trim_bounds(self.b_min, self.b_max, common_h_r, rho_g)
        if self.bid_interior_bounds is not None:
            low_b = max(low_b, self.bid_interior_bounds[0])
            high_b = min(high_b, self.bid_interior_bounds[1])
        if low_b >= high_b:
            raise ValueError("The common bid interior is empty after bandwidth trimming and fixed-bound intersection.")
        low_b1 = low_b2 = low_b
        high_b1 = high_b2 = high_b

        # Smooth subdistribution masses d_tau/L, then divide by the exact
        # empirical H at the evaluation point. Smoothing d_tau/Y instead is a
        # different estimator. The existing convolution helper is linear in
        # its input masses and also supports exact-kernel subclass overrides.
        b_eval = np.concatenate((b_nodes, [low_b, high_b]))
        H_eval = empirical_cdf(b_eval, winning_bids)
        self.H_at_nodes = H_eval[:-2]
        smoother = self._smooth_reverse_hazard if exact_smoothing else self._smooth_reverse_hazard_grid
        if first_step_grid_size is not None and (
            not isinstance(first_step_grid_size, (int, np.integer)) or first_step_grid_size < 3
        ):
            raise ValueError("first_step_grid_size must be an integer >= 3 or None.")
        self.first_step_grid_size = (
            max(10000, winning_bids.size) if first_step_grid_size is None else int(first_step_grid_size)
        )
        smoothing_options = {} if exact_smoothing else dict(
            kernel_support_radius=kernel_support_radius, grid_size=self.first_step_grid_size
        )
        gamma1_eval = smoother(
            b_eval,
            b_nodes,
            d1 / winning_bids.size,
            common_h_r,
            kernel_func=kernel_func,
            **smoothing_options,
        )
        gamma2_eval = smoother(
            b_eval,
            b_nodes,
            d2 / winning_bids.size,
            common_h_r,
            kernel_func=kernel_func,
            **smoothing_options,
        )
        r1_eval = gamma1_eval / H_eval
        r2_eval = gamma2_eval / H_eval
        r1_nodes = r1_eval[:-2]
        r2_nodes = r2_eval[:-2]
        
        # Step 3: compute pseudo-values at unique bids (winner-only formula) and trim tails.

        own1 = (self.n1 - 1) / self.n1 if self.n1 else 0.0
        own2 = (self.n2 - 1) / self.n2 if self.n2 else 0.0
        denom1_nodes = own1 * r1_nodes + r2_nodes
        denom2_nodes = own2 * r2_nodes + r1_nodes
        v1_nodes_raw = np.full_like(b_nodes, np.inf, dtype=float)
        v2_nodes_raw = np.full_like(b_nodes, np.inf, dtype=float)
        node_mask1 = denom1_nodes > 0
        node_mask2 = denom2_nodes > 0
        v1_nodes_raw[node_mask1] = b_nodes[node_mask1] + 1.0 / denom1_nodes[node_mask1]
        v2_nodes_raw[node_mask2] = b_nodes[node_mask2] + 1.0 / denom2_nodes[node_mask2]

        r1_low1, r1_high1 = r1_eval[-2:]
        r2_low1, r2_high1 = r2_eval[-2:]
        v1_low_raw = _pseudo_value_from_bid(low_b1, own1 * r1_low1 + r2_low1)
        v1_high_raw = _pseudo_value_from_bid(high_b1, own1 * r1_high1 + r2_high1)

        r1_low2, r1_high2 = r1_low1, r1_high1
        r2_low2, r2_high2 = r2_low1, r2_high1
        v2_low_raw = _pseudo_value_from_bid(low_b2, own2 * r2_low2 + r1_low2)
        v2_high_raw = _pseudo_value_from_bid(high_b2, own2 * r2_high2 + r1_high2)

        v1_nodes, low_mask1, high_mask1 = apply_tail_trimming(b_nodes, v1_nodes_raw, low_b1, high_b1)
        v2_nodes, low_mask2, high_mask2 = apply_tail_trimming(b_nodes, v2_nodes_raw, low_b2, high_b2)

        # Step 4: reverse Kaplan-Meier weights via product-limit increments.
        tail1 = 1.0 - delta1  # survival factor at each node
        tail2 = 1.0 - delta2
        g1_star = np.empty_like(delta1)
        g2_star = np.empty_like(delta2)
        g1_star[-1] = 1.0
        g2_star[-1] = 1.0
        if delta1.size > 1:
            rev_prod1 = np.cumprod(tail1[::-1])
            g1_star[:-1] = rev_prod1[-2::-1]
        if delta2.size > 1:
            rev_prod2 = np.cumprod(tail2[::-1])
            g2_star[:-1] = rev_prod2[-2::-1]

        w1_nodes = g1_star * delta1
        w2_nodes = g2_star * delta2

        # Step 5: compute weighted KDE/ECDF on pseudo-values using those weights.
        if v_grid_min is None or v_grid_max is None:
            raise ValueError("v_grid_min and v_grid_max must be provided for winner-only estimation.")
        if v_grid_min >= v_grid_max:
            raise ValueError("v_grid_min must be less than v_grid_max.")
        self.v_grid = np.linspace(float(v_grid_min), float(v_grid_max), grid_size)

        self.b_nodes = b_nodes
        self.v1_nodes = v1_nodes
        self.v2_nodes = v2_nodes

        self.trim_bid_bounds_by_type = {
            1: (float(low_b1), float(high_b1)),
            2: (float(low_b2), float(high_b2)),
        }
        self.trim_pseudo_bounds_by_type = {
            1: (float(v1_low_raw), float(v1_high_raw)),
            2: (float(v2_low_raw), float(v2_high_raw)),
        }
        self.reliable_value_bounds_by_type = {
            j: self.trim_pseudo_bounds_by_type[j] for j, n in ((1, self.n1), (2, self.n2)) if n
        }

        # Use the same absolute product-limit distribution for the density
        # correction and all exposed CDFs. Unobserved lower-tail residual mass
        # belongs in the CDF, not in a normalization of the observed jumps.
        max_cdf1 = AbsoluteProductLimitCDF(
            value_nodes=v1_nodes,
            jump_masses=w1_nodes,
            lower_residual_mass=float(np.prod(tail1)),
            reliable_bounds=self.trim_pseudo_bounds_by_type[1],
        )
        max_cdf2 = AbsoluteProductLimitCDF(
            value_nodes=v2_nodes,
            jump_masses=w2_nodes,
            lower_residual_mass=float(np.prod(tail2)),
            reliable_bounds=self.trim_pseudo_bounds_by_type[2],
        )
        self.product_limit_max_cdf_by_type = {
            j: cdf for j, n, cdf in ((1, self.n1, max_cdf1), (2, self.n2, max_cdf2)) if n
        }
        self.primitive_cdf_by_type = {
            j: PrimitiveValueCDF(maximum_cdf=cdf, n_bidders=n)
            for j, n, cdf in ((1, self.n1, max_cdf1), (2, self.n2, max_cdf2)) if n
        }
        # A failed refit must not leave densities from an earlier sample on
        # the estimator while exposing the newly recovered CDFs.
        self.f1_on_v_grid = self.f2_on_v_grid = self.f_on_v_grid = None
        self.h_fstar1 = self.h_fstar2 = None
        self.trim_pseudo_bounds_padded_by_type = None
        self.df_results = None
        # Tail accounting follows the final mapped nodes, including interior
        # inverse-FOC failures assigned to +inf, not just bid-trimming masks.
        self.counterfactual_tail_masses_by_type = {
            j: _primitive_tail_masses_from_trimmed_winner_weights(
                cdf.jump_masses,
                np.isneginf(cdf.value_nodes),
                np.isposinf(cdf.value_nodes),
                n,
                cdf.lower_residual_mass,
            )
            for j, n, cdf in ((1, self.n1, max_cdf1), (2, self.n2, max_cdf2))
        }

        def _estimate_weighted_winner_distribution(max_cdf, type_id):
            v_nodes = max_cdf.value_nodes
            w_nodes = max_cdf.jump_masses
            mask = np.isfinite(v_nodes) & (w_nodes > 0)
            v_used = v_nodes[mask]
            w_used = w_nodes[mask]
            h = self.bandwidth_scalar * bandwidth_rule_of_thumb(v_used, robust=robust_bandwidth)
            if v_used.size == 0:
                f_star = np.zeros_like(self.v_grid, dtype=float)
            else:
                if not np.isfinite(h) or h <= 0:
                    raise ValueError(
                        f"Type {type_id} density is unavailable: positive finite "
                        "product-limit mass has no positive second-stage "
                        "rule-of-thumb bandwidth. Its recovered CDF is available "
                        "in primitive_cdf_by_type."
                    )
                f_star = weighted_kde(
                    self.v_grid,
                    v_used,
                    w_used,
                    h,
                    kernel_func=kernel_func,
                    weight_total=1.0,
                ).flatten()
            F_star = max_cdf.cdf(self.v_grid)
            return f_star, F_star, h

        f1_star, F1_star, self.h_fstar1 = _estimate_weighted_winner_distribution(
            max_cdf1, 1
        )
        f2_star, F2_star, self.h_fstar2 = _estimate_weighted_winner_distribution(
            max_cdf2, 2
        )

        _, _, v1_low_padded, v1_high_padded = _trim_bound_pair(v1_low_raw, v1_high_raw, self.h_fstar1, rho_g)
        _, _, v2_low_padded, v2_high_padded = _trim_bound_pair(v2_low_raw, v2_high_raw, self.h_fstar2, rho_g)

        self.trim_pseudo_bounds_padded_by_type = {
            1: (float(v1_low_padded), float(v1_high_padded)),
            2: (float(v2_low_padded), float(v2_high_padded)),
        }
        # Step 6: adjust from winner-only density to the primitive density.
        f1_corr = np.zeros_like(f1_star)
        f2_corr = np.zeros_like(f2_star)
        for n, F_star, f_star, corrected in ((self.n1, F1_star, f1_star, f1_corr), (self.n2, F2_star, f2_star, f2_corr)):
            mask = F_star > 0
            if n:
                corrected[mask] = f_star[mask] * F_star[mask] ** (1.0 / n - 1.0) / n

        self.f1_on_v_grid = f1_corr
        self.f2_on_v_grid = f2_corr

        if self.which_type == 2:
            self.f_on_v_grid = self.f2_on_v_grid
        else:
            self.f_on_v_grid = self.f1_on_v_grid

        self.df_results = pd.DataFrame(
            {
                "v_grid": self.v_grid,
                "f1_on_grid": self.f1_on_v_grid,
                "f2_on_grid": self.f2_on_v_grid,
            }
        )
        return self
