from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np
from scipy.stats import lognorm


class ValueDistribution(Protocol):
    def cdf(self, x: np.ndarray | float) -> np.ndarray:
        ...

    def pdf(self, x: np.ndarray | float) -> np.ndarray:
        ...

    def ppf(self, u: np.ndarray | float) -> np.ndarray:
        ...


@dataclass(frozen=True)
class CallableValueDistribution:
    cdf_func: Callable[[np.ndarray], np.ndarray]
    pdf_func: Callable[[np.ndarray], np.ndarray]
    ppf_func: Callable[[np.ndarray], np.ndarray]

    def cdf(self, x: np.ndarray | float) -> np.ndarray:
        return np.asarray(self.cdf_func(np.asarray(x, dtype=float)), dtype=float)

    def pdf(self, x: np.ndarray | float) -> np.ndarray:
        return np.asarray(self.pdf_func(np.asarray(x, dtype=float)), dtype=float)

    def ppf(self, u: np.ndarray | float) -> np.ndarray:
        return np.asarray(self.ppf_func(np.asarray(u, dtype=float)), dtype=float)


@dataclass(frozen=True)
class TruncatedLogNormalDistribution:
    mu: float
    sigma: float
    a: float
    b: float

    def __post_init__(self) -> None:
        if self.a <= 0:
            raise ValueError("a must be positive for truncated lognormal.")
        if self.b <= self.a:
            raise ValueError("b must be greater than a.")
        if self.sigma <= 0:
            raise ValueError("sigma must be positive.")

    @property
    def _base(self):
        return lognorm(s=float(self.sigma), scale=np.exp(float(self.mu)))

    @property
    def _f0_a(self) -> float:
        return float(self._base.cdf(self.a))

    @property
    def _f0_b(self) -> float:
        return float(self._base.cdf(self.b))

    @property
    def _norm(self) -> float:
        z = self._f0_b - self._f0_a
        if z <= 0:
            raise ValueError("Truncation interval has near-zero probability mass.")
        return float(z)

    def cdf(self, x: np.ndarray | float) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        out = np.zeros_like(x, dtype=float)
        below = x <= self.a
        above = x >= self.b
        inside = ~(below | above)
        out[above] = 1.0
        if np.any(inside):
            out[inside] = (self._base.cdf(x[inside]) - self._f0_a) / self._norm
        return out

    def pdf(self, x: np.ndarray | float) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        out = np.zeros_like(x, dtype=float)
        inside = (x >= self.a) & (x <= self.b)
        if np.any(inside):
            out[inside] = self._base.pdf(x[inside]) / self._norm
        return out

    def ppf(self, u: np.ndarray | float) -> np.ndarray:
        u = np.asarray(u, dtype=float)
        u = np.clip(u, 0.0, 1.0)
        z = self._f0_a + u * self._norm
        return self._base.ppf(z)


@dataclass(frozen=True)
class UniformValueDistribution:
    a: float
    b: float

    def __post_init__(self) -> None:
        if self.b <= self.a:
            raise ValueError("b must be greater than a.")

    def cdf(self, x: np.ndarray | float) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        width = float(self.b - self.a)
        out = (x - self.a) / width
        return np.clip(out, 0.0, 1.0)

    def pdf(self, x: np.ndarray | float) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        out = np.zeros_like(x, dtype=float)
        inside = (x >= self.a) & (x <= self.b)
        out[inside] = 1.0 / float(self.b - self.a)
        return out

    def ppf(self, u: np.ndarray | float) -> np.ndarray:
        u = np.asarray(u, dtype=float)
        u = np.clip(u, 0.0, 1.0)
        return self.a + u * (self.b - self.a)


def build_value_distribution(
    family: str,
    *,
    a: float,
    b: float,
    mu: float = 0.0,
    sigma: float = 1.0,
) -> ValueDistribution:
    family_key = family.strip().lower()
    if family_key in {"trunc_lognormal", "truncated_lognormal", "lognormal"}:
        return TruncatedLogNormalDistribution(mu=mu, sigma=sigma, a=a, b=b)
    if family_key in {"uniform", "unif"}:
        return UniformValueDistribution(a=a, b=b)
    raise ValueError(f"Unknown value distribution family: {family}")
