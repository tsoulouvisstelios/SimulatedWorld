"""Bounded distributions (fixed, beta, lognormal, PERT, poisson helpers).

Every distribution is sampled by inverse CDF from uniforms that the caller
supplies (see futures.py), so nothing here draws random numbers (R1, R2).

Kinds and what they are for (R3):
  fixed      zero width, one value. Used by hand-calculation tests.
  beta       rates and percentages, always inside (0, 1).
  lognormal  money, always above 0, long right tail.
  pert       a value between hard limits (durations, counts of months).

Building a distribution:
  Dist.from_range(kind, low, high, sureness)
      sureness is the chance (0.5 to 0.999) that the true value lies inside
      [low, high].  beta and lognormal are fitted so that low and high are the
      (1-s)/2 and (1+s)/2 quantiles.  pert is different: low and high are hard
      limits, the mode defaults to the middle, and sureness sets how sharply it
      peaks at the mode (lambda = 8 * sureness, so 0.5 is the classic 4).
  Dist.from_mean(kind, mean, cv)
      mean and coefficient of variation (sd / mean).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import optimize, special, stats

EPS = 1e-12
SQRT7 = math.sqrt(7.0)
KINDS = ("fixed", "beta", "lognormal", "pert")


def clip_u(u) -> np.ndarray:
    """Keep uniforms strictly inside (0, 1) so inverse CDFs stay finite."""
    return np.clip(np.asarray(u, dtype=float), EPS, 1.0 - EPS)


def _check_sureness(sureness: float) -> float:
    s = float(sureness)
    if not 0.5 <= s < 1.0:
        raise ValueError(f"sureness must be in [0.5, 1), got {sureness}")
    return s


def _fit_beta(low: float, high: float, sureness: float) -> tuple[float, float]:
    """Beta(a, b) whose (1-s)/2 and (1+s)/2 quantiles are low and high."""
    if not 0.0 < low < high < 1.0:
        raise ValueError(f"beta range needs 0 < low < high < 1, got {low}, {high}")
    q_lo, q_hi = (1.0 - sureness) / 2.0, (1.0 + sureness) / 2.0

    def resid(x):
        a, b = np.exp(x)
        return np.array([special.betainc(a, b, low) - q_lo,
                         special.betainc(a, b, high) - q_hi])

    mid = (low + high) / 2.0
    geo = math.sqrt(low * high)
    best = None
    for m0 in (mid, geo):
        for k0 in (4.0, 20.0, 100.0, 1000.0):
            x0 = np.log([m0 * k0, (1.0 - m0) * k0])
            sol = optimize.root(resid, x0, method="hybr")
            err = float(np.max(np.abs(resid(sol.x))))
            a, b = np.exp(sol.x)
            if err < 1e-9 and 1e-3 < a < 1e7 and 1e-3 < b < 1e7:
                return float(a), float(b)
            if best is None or err < best[0]:
                best = (err, a, b)
    raise ValueError(f"could not fit a beta to range {low}..{high} at sureness {sureness}")


@dataclass(frozen=True)
class Dist:
    kind: str
    params: dict = field(default_factory=dict)

    def __post_init__(self):
        k, p = self.kind, self.params
        if k not in KINDS:
            raise ValueError(f"unknown distribution kind {k!r}")
        need = {"fixed": ("value",), "beta": ("a", "b"), "lognormal": ("mu", "sigma"),
                "pert": ("low", "mode", "high", "lam")}[k]
        for key in need:
            if key not in p or not math.isfinite(float(p[key])):
                raise ValueError(f"{k} needs finite parameter {key!r}")
        if k == "beta" and not (p["a"] > 0 and p["b"] > 0):
            raise ValueError("beta needs a > 0 and b > 0")
        if k == "lognormal" and p["sigma"] < 0:
            raise ValueError("lognormal needs sigma >= 0")
        if k == "pert":
            if not (p["low"] <= p["mode"] <= p["high"]) or p["lam"] <= 0:
                raise ValueError("pert needs low <= mode <= high and lam > 0")

    # ---- constructors -------------------------------------------------
    @classmethod
    def fixed(cls, value: float) -> "Dist":
        return cls("fixed", {"value": float(value)})

    @classmethod
    def beta(cls, a: float, b: float) -> "Dist":
        return cls("beta", {"a": float(a), "b": float(b)})

    @classmethod
    def lognormal(cls, mu: float, sigma: float) -> "Dist":
        return cls("lognormal", {"mu": float(mu), "sigma": float(sigma)})

    @classmethod
    def pert(cls, low: float, mode: float, high: float, lam: float = 4.0) -> "Dist":
        return cls("pert", {"low": float(low), "mode": float(mode),
                            "high": float(high), "lam": float(lam)})

    @classmethod
    def from_range(cls, kind: str, low: float, high: float, sureness: float = 0.9,
                   mode: float | None = None) -> "Dist":
        low, high = float(low), float(high)
        if not low <= high:
            raise ValueError(f"need low <= high, got {low}, {high}")
        if kind == "fixed":
            return cls.fixed((low + high) / 2.0 if mode is None else mode)
        s = _check_sureness(sureness)
        if kind == "pert":
            m = (low + high) / 2.0 if mode is None else float(mode)
            return cls.pert(low, m, high, lam=8.0 * s)
        if not low < high:
            raise ValueError(f"{kind} needs low < high")
        if kind == "lognormal":
            if low <= 0:
                raise ValueError("lognormal needs low > 0")
            z = float(special.ndtri((1.0 + s) / 2.0))
            mu = (math.log(low) + math.log(high)) / 2.0
            sigma = (math.log(high) - math.log(low)) / (2.0 * z)
            return cls.lognormal(mu, sigma)
        if kind == "beta":
            a, b = _fit_beta(low, high, s)
            return cls.beta(a, b)
        raise ValueError(f"unknown distribution kind {kind!r}")

    @classmethod
    def from_mean(cls, kind: str, mean: float, cv: float = 0.3) -> "Dist":
        mean, cv = float(mean), float(cv)
        if kind == "fixed":
            return cls.fixed(mean)
        if cv < 0:
            raise ValueError("cv must be >= 0")
        if kind == "lognormal":
            if mean <= 0:
                raise ValueError("lognormal needs mean > 0")
            s2 = math.log(1.0 + cv * cv)
            return cls.lognormal(math.log(mean) - s2 / 2.0, math.sqrt(s2))
        if kind == "beta":
            if not 0.0 < mean < 1.0:
                raise ValueError("beta needs 0 < mean < 1")
            if cv == 0:
                raise ValueError("beta needs cv > 0 (use fixed for zero width)")
            kappa = (1.0 - mean) / (mean * cv * cv) - 1.0
            if kappa <= 0:
                raise ValueError(f"cv {cv} is too large for a beta with mean {mean}")
            return cls.beta(mean * kappa, (1.0 - mean) * kappa)
        if kind == "pert":
            half = SQRT7 * cv * mean
            if mean - half < 0:
                raise ValueError(f"cv {cv} is too large for a positive pert with mean {mean}")
            return cls.pert(mean - half, mean, mean + half, lam=4.0)
        raise ValueError(f"unknown distribution kind {kind!r}")

    # ---- sampling -----------------------------------------------------
    def _beta_ab(self) -> tuple[float, float]:
        p = self.params
        span = p["high"] - p["low"]
        return (1.0 + p["lam"] * (p["mode"] - p["low"]) / span,
                1.0 + p["lam"] * (p["high"] - p["mode"]) / span)

    def ppf(self, u) -> np.ndarray:
        """Inverse CDF: map uniforms in (0, 1) to values."""
        u = clip_u(u)
        p = self.params
        if self.kind == "fixed":
            return np.full(u.shape, p["value"])
        if self.kind == "beta":
            return special.betaincinv(p["a"], p["b"], u)
        if self.kind == "lognormal":
            return np.exp(p["mu"] + p["sigma"] * special.ndtri(u))
        if p["high"] == p["low"]:
            return np.full(u.shape, p["low"])
        a, b = self._beta_ab()
        return p["low"] + (p["high"] - p["low"]) * special.betaincinv(a, b, u)

    # ---- summaries ----------------------------------------------------
    def mean(self) -> float:
        p = self.params
        if self.kind == "fixed":
            return p["value"]
        if self.kind == "beta":
            return p["a"] / (p["a"] + p["b"])
        if self.kind == "lognormal":
            return math.exp(p["mu"] + p["sigma"] ** 2 / 2.0)
        return (p["low"] + p["lam"] * p["mode"] + p["high"]) / (p["lam"] + 2.0)

    def sd(self) -> float:
        p = self.params
        if self.kind == "fixed":
            return 0.0
        if self.kind == "beta":
            a, b = p["a"], p["b"]
            return math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1.0)))
        if self.kind == "lognormal":
            s2 = p["sigma"] ** 2
            return math.sqrt((math.exp(s2) - 1.0) * math.exp(2.0 * p["mu"] + s2))
        m = self.mean()
        return math.sqrt(max((m - p["low"]) * (p["high"] - m) / (p["lam"] + 3.0), 0.0))

    def support(self) -> tuple[float, float]:
        """Smallest and largest value this distribution can produce."""
        p = self.params
        if self.kind == "fixed":
            return p["value"], p["value"]
        if self.kind == "beta":
            return 0.0, 1.0
        if self.kind == "lognormal":
            return 0.0, math.inf
        return p["low"], p["high"]

    def interval(self, mass: float = 0.9) -> tuple[float, float]:
        q = np.array([(1.0 - mass) / 2.0, (1.0 + mass) / 2.0])
        lo, hi = self.ppf(q)
        return float(lo), float(hi)

    # ---- json ---------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "params": {k: float(v) for k, v in self.params.items()}}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Dist":
        return cls(d["kind"], {k: float(v) for k, v in d["params"].items()})


# ---- discrete helpers (inverse CDF, stable when n or lam changes a little) --

def binom_ppf(u, n, p) -> np.ndarray:
    """Binomial counts from uniforms. n is rounded to a whole number, p kept in 0..1."""
    u = clip_u(u)
    n = np.rint(np.asarray(n, dtype=float)).astype(np.int64)
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    u, n, p = np.broadcast_arrays(u, n, p)
    out = np.where(p >= 1.0, n, 0).astype(float)
    ok = (n > 0) & (p > 0.0) & (p < 1.0)
    if ok.any():
        out[ok] = stats.binom.ppf(u[ok], n[ok], p[ok])
    return out


def poisson_ppf(u, lam) -> np.ndarray:
    """Poisson counts from uniforms."""
    u = clip_u(u)
    lam = np.asarray(lam, dtype=float)
    u, lam = np.broadcast_arrays(u, lam)
    out = np.zeros(u.shape)
    ok = lam > 0.0
    if ok.any():
        out[ok] = stats.poisson.ppf(u[ok], lam[ok])
    return out
