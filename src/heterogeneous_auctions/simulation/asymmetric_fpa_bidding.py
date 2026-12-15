from __future__ import annotations

import math
from typing import Callable

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.interpolate import PchipInterpolator
from scipy.stats import lognorm


def validate_solver_settings(*, n1, n2, vmin, vmax, n_grid, max_iter, tol, relax, reference_group):
    """Reject invalid numerical settings before an iteration can claim success."""
    for name, value, minimum in (("n1", n1, 1), ("n2", n2, 1),
                                  ("n_grid", n_grid, 5), ("max_iter", max_iter, 1)):
        if isinstance(value, (bool, np.bool_)) or not np.isscalar(value) or not np.isfinite(value) or int(value) != value or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    if reference_group not in (1, 2) or isinstance(reference_group, (bool, np.bool_)):
        raise ValueError("reference_group must be 1 or 2.")
    if not np.isfinite([vmin, vmax]).all() or not vmax > vmin:
        raise ValueError("Need finite vmax > vmin.")
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive.")
    if not np.isfinite(relax) or not 0 < relax <= 1:
        raise ValueError("relax must be finite and in (0, 1].")


def _trunc_lognorm_cdf_pdf(v, mu_log, sigma_log, vmin, vmax):
    if not (vmax > vmin > 0):
        raise ValueError("Need vmax > vmin > 0 for truncated lognormal.")
    dist = lognorm(s=sigma_log, scale=math.exp(mu_log))
    fmin = dist.cdf(vmin)
    fmax = dist.cdf(vmax)
    z = fmax - fmin
    if z <= 0:
        raise ValueError("Truncation mass ~0; choose vmin/vmax with nontrivial probability mass.")
    f = (dist.cdf(v) - fmin) / z
    p = dist.pdf(v) / z
    return f, p


def make_F_over_f_on_unit_interval(mu_log, sigma_log, vmin, vmax):
    scale = vmax - vmin

    def h(x):
        v = vmin + scale * np.asarray(x)
        fv, pv = _trunc_lognorm_cdf_pdf(v, mu_log, sigma_log, vmin, vmax)
        px = pv * scale
        return fv / np.maximum(px, 1e-300)

    return h, scale


def make_F_over_f_on_unit_interval_from_cdf_pdf(
    cdf: Callable[[np.ndarray], np.ndarray],
    pdf: Callable[[np.ndarray], np.ndarray],
    vmin: float,
    vmax: float,
):
    if not (vmax > vmin):
        raise ValueError("Need vmax > vmin.")
    scale = vmax - vmin

    def h(x):
        v = vmin + scale * np.asarray(x, dtype=float)
        fv = np.asarray(cdf(v), dtype=float)
        pv = np.asarray(pdf(v), dtype=float)
        px = pv * scale
        return fv / np.maximum(px, 1e-300)

    return h, scale


def make_first_derivative_matrix(n, h, impose_right_bc=True):
    e = np.ones(n)
    d = sp.diags([-e, e], [-1, 1], shape=(n, n), format="csc") / (2.0 * h)
    if impose_right_bc:
        d_rhs = np.zeros(n)
        d_rhs[-1] = 1.0 / (2.0 * h)
        return d, d_rhs

    d = d.tolil()
    d[-1, -3:] = np.array([1.0, -4.0, 3.0]) / (2.0 * h)
    d = d.tocsc()
    d_rhs = np.zeros(n)
    return d, d_rhs


def _solve_fpa_two_groups_from_h(
    *,
    n1: int,
    n2: int,
    h1: Callable[[np.ndarray], np.ndarray],
    h2: Callable[[np.ndarray], np.ndarray],
    vmin: float,
    vmax: float,
    n_grid: int = 20000,
    max_iter: int = 800,
    tol: float = 1e-15,
    relax: float = 0.8,
    reference_group: int = 2,
    verbose: bool = True,
    params_meta: dict | None = None,
):
    validate_solver_settings(n1=n1, n2=n2, vmin=vmin, vmax=vmax,
                             n_grid=n_grid, max_iter=max_iter, tol=tol,
                             relax=relax, reference_group=reference_group)
    n1, n2, n_grid, max_iter = map(int, (n1, n2, n_grid, max_iter))

    scale = vmax - vmin
    h = 1.0 / (n_grid + 1)
    vn = np.linspace(h, 1.0 - h, n_grid)

    dv, dv_rhs = make_first_derivative_matrix(n_grid, h, impose_right_bc=True)
    db, db_rhs = make_first_derivative_matrix(n_grid, h, impose_right_bc=False)

    if reference_group == 2:
        h_ref = h2
        h_other = h1
        n_ref = n2
        n_other = n1
    else:
        h_ref = h1
        h_other = h2
        n_ref = n1
        n_other = n2

    b = 0.8 * vn
    v_other = vn.copy()
    history = []
    residual_history = []

    for it in range(1, max_iter + 1):
        den = (n_other - 1.0) * v_other - n_other * vn + b
        den = np.where(np.abs(den) < 1e-14, np.where(den >= 0, 1e-14, -1e-14), den)

        c = (h_other(v_other) / h_ref(vn)) / den
        if not np.isfinite(c).all():
            raise RuntimeError("FPA solver produced nonfinite valuation coefficients.")
        lhs_v = dv + sp.diags(n_ref * c, 0, format="csc")
        rhs_v = c * ((n_ref - 1.0) * vn + b) - dv_rhs
        v_new = spla.spsolve(lhs_v, rhs_v)
        if not np.isfinite(v_new).all():
            raise RuntimeError("FPA solver produced nonfinite inverse valuations.")
        residual_v = float(np.max(np.abs(v_new - v_other)))
        v_other = relax * v_new + (1.0 - relax) * v_other

        num = (n_ref - 1.0) * vn - n_ref * v_other + b
        ratio = num / den
        b_coeff = (1.0 / h_ref(vn)) * (n_other * ratio + (n_ref - 1.0))
        if not np.isfinite(b_coeff).all():
            raise RuntimeError("FPA solver produced nonfinite bid coefficients.")
        lhs_b = db + sp.diags(b_coeff, 0, format="csc")
        rhs_b = b_coeff * vn - db_rhs
        b_new = spla.spsolve(lhs_b, rhs_b)
        if not np.isfinite(b_new).all():
            raise RuntimeError("FPA solver produced nonfinite bids.")

        b_old = b
        residual = max(residual_v, float(np.max(np.abs(b_new - b_old))))
        b = relax * b_new + (1.0 - relax) * b
        delta_b = float(np.max(np.abs(b - b_old)))
        history.append(delta_b)
        residual_history.append(residual)
        if verbose:
            print(f"iter {it:3d}: max|Δb| = {delta_b:.3e}")
        # A tiny relaxation can make updates arbitrarily small without solving
        # either fixed-point equation. Measure the unrelaxed residuals instead.
        if residual < tol:
            break

    if b.size >= 4:
        b_bar_norm = float(np.dot(np.array([-1.0, 4.0, -6.0, 4.0]), b[-4:]))
    else:
        b_bar_norm = float(b[-1])

    b_ref_norm = PchipInterpolator(vn, b, extrapolate=True)
    order = np.argsort(v_other)
    v_other_sorted = v_other[order]
    b_sorted = b[order]
    uniq_v_other, uniq_idx = np.unique(v_other_sorted, return_index=True)
    b_other_norm = PchipInterpolator(uniq_v_other, b_sorted[uniq_idx], extrapolate=True)

    def _to_x(v):
        return (np.asarray(v, dtype=float) - vmin) / scale

    def bid_group1(v):
        x = _to_x(v)
        b_norm_val = b_other_norm(x) if reference_group == 2 else b_ref_norm(x)
        return vmin + scale * b_norm_val

    def bid_group2(v):
        x = _to_x(v)
        b_norm_val = b_ref_norm(x) if reference_group == 2 else b_other_norm(x)
        return vmin + scale * b_norm_val

    v_ref = vmin + scale * vn
    b_ref = vmin + scale * b
    v_other_out = vmin + scale * v_other
    b_other_out = vmin + scale * b

    out = {
        "reference_group": reference_group,
        "vn_grid_norm": vn,
        "vA_norm": v_other,
        "b_norm": b,
        "b_bar_norm": b_bar_norm,
        "v_ref": v_ref,
        "b_ref": b_ref,
        "v_other": v_other_out,
        "b_other": b_other_out,
        "b_bar": vmin + scale * b_bar_norm,
        "history_max_delta_b": np.array(history),
        "history_max_fixed_point_residual": np.array(residual_history),
        "converged": (len(residual_history) > 0 and residual_history[-1] < tol),
        "iterations": len(history),
        "params": dict(
            n1=n1,
            n2=n2,
            vmin=vmin,
            vmax=vmax,
            n_grid=n_grid,
            max_iter=max_iter,
            tol=tol,
            relax=relax,
            **(params_meta or {}),
        ),
    }
    return bid_group1, bid_group2, out


def solve_fpa_two_groups(
    *,
    n1: int,
    n2: int,
    cdf1: Callable[[np.ndarray], np.ndarray],
    pdf1: Callable[[np.ndarray], np.ndarray],
    cdf2: Callable[[np.ndarray], np.ndarray],
    pdf2: Callable[[np.ndarray], np.ndarray],
    vmin: float,
    vmax: float,
    n_grid: int = 20000,
    max_iter: int = 800,
    tol: float = 1e-15,
    relax: float = 0.8,
    reference_group: int = 2,
    verbose: bool = True,
):
    h1, _ = make_F_over_f_on_unit_interval_from_cdf_pdf(cdf1, pdf1, vmin, vmax)
    h2, _ = make_F_over_f_on_unit_interval_from_cdf_pdf(cdf2, pdf2, vmin, vmax)
    return _solve_fpa_two_groups_from_h(
        n1=n1,
        n2=n2,
        h1=h1,
        h2=h2,
        vmin=vmin,
        vmax=vmax,
        n_grid=n_grid,
        max_iter=max_iter,
        tol=tol,
        relax=relax,
        reference_group=reference_group,
        verbose=verbose,
        params_meta={"distribution_type": "generic_cdf_pdf"},
    )


def solve_fpa_two_groups_lognormal(
    n1,
    n2,
    mu1_log,
    sigma1_log,
    mu2_log,
    sigma2_log,
    vmin,
    vmax,
    n_grid=20000,
    max_iter=800,
    tol=1e-15,
    relax=0.8,
    reference_group=2,
    verbose=True,
):
    h1, _ = make_F_over_f_on_unit_interval(mu1_log, sigma1_log, vmin, vmax)
    h2, _ = make_F_over_f_on_unit_interval(mu2_log, sigma2_log, vmin, vmax)
    return _solve_fpa_two_groups_from_h(
        n1=n1,
        n2=n2,
        h1=h1,
        h2=h2,
        vmin=vmin,
        vmax=vmax,
        n_grid=n_grid,
        max_iter=max_iter,
        tol=tol,
        relax=relax,
        reference_group=reference_group,
        verbose=verbose,
        params_meta={
            "distribution_type": "trunc_lognormal",
            "mu1_log": mu1_log,
            "sigma1_log": sigma1_log,
            "mu2_log": mu2_log,
            "sigma2_log": sigma2_log,
        },
    )


def plot_bids(b1, b2, vmin, vmax, title="Two-group asymmetric FPA bidding functions"):
    import matplotlib.pyplot as plt

    v = np.linspace(vmin, vmax, 400)
    plt.figure(figsize=(7, 4.5))
    plt.plot(v, b1(v), label="Group 1 bid b1(v)")
    plt.plot(v, b2(v), label="Group 2 bid b2(v)")
    plt.plot(v, v, linestyle="--", label="45° line (b=v)")
    plt.xlabel("Value v")
    plt.ylabel("Bid b(v)")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.show()
