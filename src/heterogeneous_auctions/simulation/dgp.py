from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.interpolate import PchipInterpolator

from .asymmetric_fpa_bidding import solve_fpa_two_groups, validate_solver_settings
from .distributions import ValueDistribution, build_value_distribution


def _positive_integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value) or not np.isfinite(value) or int(value) != value or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def _validate_equilibrium(dgp, *, n_grid, tolerance=1e-5):
    """Check numerical strategies against the primitive bid laws, unchanged.

    Tolerances are in units of the value-support width, so translating values
    (including to negative support) does not change acceptance. This is a
    finite-grid numerical diagnostic, not a proof of equilibrium.
    """
    scale = dgp.b - dgp.a
    absolute_tolerance = tolerance * scale
    values = np.linspace(dgp.a, dgp.b, max(4097, 4 * int(n_grid) + 1))
    bids = [np.asarray(beta(values), dtype=float) for beta in (dgp.bidOne, dgp.bidTwo)]
    cdfs = [np.asarray(dist.F(values), dtype=float) for dist in (dgp.dgp1, dgp.dgp2)]
    checks = {}
    for group, (bid, cdf) in enumerate(zip(bids, cdfs), 1):
        if bid.shape != values.shape or not np.isfinite(bid).all():
            raise ValueError("DGP equilibrium contains nonfinite or malformed bids.")
        if cdf.shape != values.shape or not np.isfinite(cdf).all() or np.any(np.diff(cdf) < -1e-12) or np.any((cdf < -1e-12) | (cdf > 1 + 1e-12)):
            raise ValueError("DGP primitive CDF must be finite, monotone, and in [0, 1].")
        if not np.allclose(cdf[[0, -1]], [0, 1], rtol=0, atol=1e-10):
            raise ValueError("DGP primitive CDF must span the maintained support.")
        if np.any((np.diff(bid) == 0) & (np.diff(cdf) > 0)):
            raise ValueError("DGP equilibrium has a flat strategy segment with positive primitive mass.")
        checks[f"max_overbid_type{group}"] = float(np.max(np.maximum(bid - values, 0)))
        checks[f"max_monotonicity_drop_type{group}"] = float(np.max(np.maximum.accumulate(bid) - bid))
        checks[f"lower_endpoint_error_type{group}"] = abs(float(bid[0]) - dgp.a)
    checks["upper_endpoint_mismatch"] = abs(float(bids[0][-1] - bids[1][-1]))
    if max(checks.values()) > absolute_tolerance:
        failures = ", ".join(f"{key}={value:.6g}" for key, value in checks.items() if value > absolute_tolerance)
        raise ValueError(f"DGP equilibrium violates economic or common-endpoint conditions: {failures}; tolerance={absolute_tolerance:.6g}.")

    # Push forward CDF increments, moving every mass with its unchanged bid.
    # This remains well-defined for roundoff-scale nonmonotonicity.
    induced = []
    for bid, cdf in zip(bids, cdfs):
        masses = np.diff(cdf, prepend=0.0)
        order = np.argsort(bid, kind="stable")
        nodes, first = np.unique(bid[order], return_index=True)
        last = np.r_[first[1:] - 1, bid.size - 1]
        levels = np.cumsum(masses[order])[last]
        induced.append(lambda x, nodes=nodes, levels=levels: np.interp(x, nodes, levels, left=0, right=1))
    candidates = np.unique(np.r_[
        np.linspace(min(float(bid.min()) for bid in bids), max(float(bid.max()) for bid in bids), 2049),
        bids[0][::max(1, values.size // 1024)], bids[1][::max(1, values.size // 1024)],
        bids[0][-1], bids[1][-1],
    ])
    probes = np.linspace(dgp.a, dgp.b, 101)
    regret = 0.0
    for group, beta in enumerate((dgp.bidOne, dgp.bidTwo)):
        powers = (dgp.n1 - int(group == 0), dgp.n2 - int(group == 1))
        win = induced[0](candidates) ** powers[0] * induced[1](candidates) ** powers[1]
        best = np.maximum(0, np.max((probes[:, None] - candidates) * win, axis=1))
        own = np.asarray(beta(probes))
        achieved = (probes - own) * induced[0](own) ** powers[0] * induced[1](own) ** powers[1]
        regret = max(regret, float(np.max(best - achieved)))
    if not np.isfinite(regret) or regret > absolute_tolerance:
        raise ValueError(f"DGP equilibrium has a profitable grid deviation ({regret:.6g}); tolerance={absolute_tolerance:.6g}.")
    return {**checks, "max_grid_profit_regret": regret, "validation_grid_size": values.size,
            "strategy_tolerance": absolute_tolerance, "profit_tolerance": absolute_tolerance}


def _validate_sample(values, bids, *, lower, upper):
    if np.shape(values) != np.shape(bids) or not np.isfinite(values).all() or not np.isfinite(bids).all():
        raise ValueError("DGP produced nonfinite or malformed sampled values or bids.")
    tolerance = 1e-5 * (upper - lower)
    if np.any(values < lower - tolerance) or np.any(values > upper + tolerance) or np.any(bids > values + tolerance):
        raise ValueError("DGP sampled values or bids violate the maintained support or no-overbidding condition.")


class GPV_DGP:
    """
    GPV-style DGP with configurable value distribution on [a, b]
    and equilibrium first-price bids with I symmetric risk-neutral bidders.
    """

    def __init__(
        self,
        mu: float = 0.0,
        sigma: float = 1.0,
        a: float = 0.05,
        b: float = 2.5,
        bid_grid_size: int = 1500,
        distribution_family: str = "trunc_lognormal",
        value_distribution: ValueDistribution | None = None,
    ):
        self.mu = float(mu)
        self.sigma = float(sigma)
        self.a = float(a)
        self.b = float(b)
        if not np.isfinite([self.a, self.b]).all() or not self.b > self.a:
            raise ValueError("DGP support must have finite a < b.")
        self.bid_grid_size = _positive_integer(bid_grid_size, "bid_grid_size", 2)
        self._bid_interps = {}
        if value_distribution is None:
            self.distribution_family = str(distribution_family)
            self.value_distribution = build_value_distribution(
                self.distribution_family,
                a=self.a,
                b=self.b,
                mu=self.mu,
                sigma=self.sigma,
            )
        else:
            self.distribution_family = "custom"
            self.value_distribution = value_distribution

    def F(self, x):
        return self.value_distribution.cdf(np.asarray(x, dtype=float))

    def pdf(self, x):
        return self.value_distribution.pdf(np.asarray(x, dtype=float))

    def F_inv(self, u):
        return self.value_distribution.ppf(np.asarray(u, dtype=float))

    def _bid_scalar(self, v, I):
        """
        Equilibrium bid for a single valuation v with I bidders:

            b(v) = v - 1 / F(v)^(I-1) * ∫_a^v F(u)^(I-1) du
        """
        Fv = float(self.F(v))
        if Fv <= 0.0:
            return v

        def integrand(u):
            Fu = float(self.F(u))
            return Fu ** (I - 1)

        integral_val, _ = quad(integrand, self.a, v)
        return v - integral_val / (Fv ** (I - 1))

    @staticmethod
    def _cumtrapz(y: np.ndarray, x: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=float)
        x = np.asarray(x, dtype=float)
        dx = np.diff(x)
        area = 0.5 * (y[:-1] + y[1:]) * dx
        return np.concatenate(([0.0], np.cumsum(area)))

    def _build_bid_interpolator(self, I: int):
        if self.bid_grid_size <= 1:
            raise ValueError("bid_grid_size must be greater than 1.")
        v_grid = np.linspace(float(self.a), float(self.b), int(self.bid_grid_size))
        Fv = self.F(v_grid)
        integrand = Fv ** (I - 1)
        integral = self._cumtrapz(integrand, v_grid)
        bids = v_grid.copy()
        mask = Fv > 0
        bids[mask] = v_grid[mask] - integral[mask] / (Fv[mask] ** (I - 1))
        bids = np.maximum.accumulate(bids)
        return PchipInterpolator(v_grid, bids, extrapolate=True)

    def _get_bid_interpolator(self, I: int):
        I = _positive_integer(I, "I", 2)
        interp = self._bid_interps.get(I)
        if interp is None:
            interp = self._build_bid_interpolator(I)
            self._bid_interps[I] = interp
        return interp

    def bidding_function(self, vals, I):
        vals = np.asarray(vals, dtype=float)
        bid_func = self._get_bid_interpolator(I)
        return bid_func(vals)

    def sample(self, L: int = 200, I: int = 5, seed: int = 1, winner_only: bool = False):
        L, I = _positive_integer(L, "L"), _positive_integer(I, "I", 2)
        rng = np.random.default_rng(seed)
        u = rng.uniform(size=(L, I))
        vals = self.F_inv(u)
        bids = self.bidding_function(vals, I)
        _validate_sample(vals, bids, lower=self.a, upper=self.b)

        bid_cols = [f"bid_{j + 1}" for j in range(I)]
        bids_df = pd.DataFrame(bids, columns=bid_cols)

        if winner_only:
            return pd.DataFrame({"winning_bid": bids_df.max(axis=1).to_numpy()})
        return bids_df


class Heterogeneous_GPV_DGP:
    """
    Two-group DGP with configurable group distributions and precomputed bid functions.
    """

    def __init__(
        self,
        mu1: float = 0.0,
        sigma1: float = 1.0,
        mu2: float = 1.0,
        sigma2: float = 1.0,
        a: float = 0.05,
        b: float = 2.5,
        n1: int = 3,
        n2: int = 2,
        n_grid: int = 1500,
        max_iter: int = 80,
        tol: float = 1e-12,
        relax: float = 0.8,
        reference_group: int = 2,
        verbose: bool = False,
        dist_family1: str = "trunc_lognormal",
        dist_family2: str = "trunc_lognormal",
        value_distribution1: ValueDistribution | None = None,
        value_distribution2: ValueDistribution | None = None,
        symmetric_equilibrium: bool = False,
    ):
        validate_solver_settings(n1=n1, n2=n2, vmin=a, vmax=b, n_grid=n_grid,
                                 max_iter=max_iter, tol=tol, relax=relax,
                                 reference_group=reference_group)
        self.solver_settings = {"n_grid": int(n_grid), "max_iter": int(max_iter),
                                "tol": float(tol), "relax": float(relax),
                                "reference_group": int(reference_group)}
        self.dgp1 = GPV_DGP(
            mu=mu1,
            sigma=sigma1,
            a=a,
            b=b,
            distribution_family=dist_family1,
            value_distribution=value_distribution1,
        )
        self.dgp2 = GPV_DGP(
            mu=mu2,
            sigma=sigma2,
            a=a,
            b=b,
            distribution_family=dist_family2,
            value_distribution=value_distribution2,
        )
        self.n1 = int(n1)
        self.n2 = int(n2)
        self.I = self.n1 + self.n2
        self.mu1, self.sigma1 = float(mu1), float(sigma1)
        self.mu2, self.sigma2 = float(mu2), float(sigma2)
        self.a, self.b = float(a), float(b)
        self.symmetric_equilibrium = bool(symmetric_equilibrium)

        if self.symmetric_equilibrium:
            validation_grid = np.linspace(self.a, self.b, 101)
            distributions_match = np.allclose(
                self.dgp1.F(validation_grid),
                self.dgp2.F(validation_grid),
                rtol=1e-10,
                atol=1e-12,
            ) and np.allclose(
                self.dgp1.pdf(validation_grid),
                self.dgp2.pdf(validation_grid),
                rtol=1e-10,
                atol=1e-12,
            )
            if not distributions_match:
                raise ValueError("symmetric_equilibrium requires identical group value distributions.")

            self.dgp1.bid_grid_size = int(n_grid)
            self.dgp2.bid_grid_size = int(n_grid)

            def common_bid(v):
                return self.dgp1.bidding_function(v, self.I)

            self._bid1 = common_bid
            self._bid2 = common_bid
            self._bid_out = {
                "b_bar": float(np.asarray(common_bid(self.b), dtype=float)),
                "converged": True,
                "symmetric_equilibrium": True,
            }
        else:
            self._bid1, self._bid2, self._bid_out = solve_fpa_two_groups(
                n1=self.n1,
                n2=self.n2,
                cdf1=self.dgp1.F,
                pdf1=self.dgp1.pdf,
                cdf2=self.dgp2.F,
                pdf2=self.dgp2.pdf,
                vmin=self.a,
                vmax=self.b,
                n_grid=n_grid,
                max_iter=max_iter,
                tol=tol,
                relax=relax,
                reference_group=reference_group,
                verbose=verbose,
            )

        refinements = []
        actual_grid = int(n_grid)
        for attempt in range(5):
            if not self._bid_out.get("converged", False):
                raise RuntimeError("DGP equilibrium solver did not converge; no observations were generated.")
            try:
                quality = _validate_equilibrium(self, n_grid=actual_grid)
                break
            except ValueError as exc:
                if attempt == 4:
                    raise ValueError(f"DGP equilibrium failed validation after numerical grid refinement: {exc}") from exc
                refinements.append({"n_grid": actual_grid, "reason": str(exc)})
                actual_grid *= 2
                if self.symmetric_equilibrium:
                    self.dgp1.bid_grid_size = actual_grid
                    self.dgp2.bid_grid_size = actual_grid
                    self.dgp1._bid_interps.clear()
                    self.dgp2._bid_interps.clear()
                    self._bid_out["b_bar"] = float(common_bid(self.b))
                else:
                    self._bid1, self._bid2, self._bid_out = solve_fpa_two_groups(
                        n1=self.n1, n2=self.n2, cdf1=self.dgp1.F, pdf1=self.dgp1.pdf,
                        cdf2=self.dgp2.F, pdf2=self.dgp2.pdf, vmin=self.a, vmax=self.b,
                        **{**self.solver_settings, "n_grid": actual_grid}, verbose=verbose,
                    )
        self.actual_solver_settings = {**self.solver_settings, "n_grid": actual_grid}
        self._bid_out.update(equilibrium_validation=quality, requested_settings=dict(self.solver_settings),
                             actual_settings=dict(self.actual_solver_settings), refinements=refinements)

    def bidOne(self, v):
        return self._bid1(v)

    def bidTwo(self, v):
        return self._bid2(v)

    @property
    def bbar(self) -> float:
        return float(self._bid_out.get("b_bar", np.nan))

    def sample(
        self,
        L: int = 200,
        I: int = None,
        seed: int = 1,
        winner_only: bool = False,
        return_vals: bool = False,
    ):
        L = _positive_integer(L, "L")
        if I is None:
            I = self.I
        if _positive_integer(I, "I", 2) != self.I:
            raise ValueError(f"I must equal n1 + n2 ({self.I}) for this DGP.")
        rng = np.random.default_rng(seed)
        u1 = rng.uniform(size=(L, self.n1))
        u2 = rng.uniform(size=(L, self.n2))
        vals1 = self.dgp1.F_inv(u1)
        vals2 = self.dgp2.F_inv(u2)
        bids1 = self.bidOne(vals1)
        bids2 = self.bidTwo(vals2)
        _validate_sample(vals1, bids1, lower=self.a, upper=self.b)
        _validate_sample(vals2, bids2, lower=self.a, upper=self.b)
        bids = np.concatenate([bids1, bids2], axis=1)

        bid_cols = [f"bid_g1_{j + 1}" for j in range(self.n1)] + [f"bid_g2_{j + 1}" for j in range(self.n2)]
        bids_df = pd.DataFrame(bids, columns=bid_cols)

        if winner_only:
            winner_col = np.argmax(bids, axis=1)
            winning_bid = bids[np.arange(L), winner_col]
            winner_group = np.where(winner_col < self.n1, 1, 2)
            wins_df = pd.DataFrame(
                {
                    "winning_bid": winning_bid,
                    "winner_group": winner_group,
                }
            )
            if return_vals:
                vals = np.concatenate([vals1, vals2], axis=1)
                val_cols = [f"value_g1_{j + 1}" for j in range(self.n1)] + [
                    f"value_g2_{j + 1}" for j in range(self.n2)
                ]
                vals_df = pd.DataFrame(vals, columns=val_cols)
                return wins_df, vals_df
            return wins_df

        if return_vals:
            vals = np.concatenate([vals1, vals2], axis=1)
            val_cols = [f"value_g1_{j + 1}" for j in range(self.n1)] + [f"value_g2_{j + 1}" for j in range(self.n2)]
            vals_df = pd.DataFrame(vals, columns=val_cols)
            return bids_df, vals_df
        return bids_df
