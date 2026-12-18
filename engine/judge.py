"""Monte Carlo scoring of one plan (R11).

judge(recipe, plan, futures) plays the plan through the pre-drawn futures with
world.simulate and condenses the outcome into one score plus the numbers the
screen needs.

Score weights (R11, kept from the brief after checking them on the hotel case):
    score = 0.60 * P(win) + 0.20 * closeness + 0.20 * upside - penalty
All three parts are on a 0..1 scale.  `penalty` is 10 * max(0, P(disaster) - limit)
in search mode (R10) and 0 in final mode, where the hard limit is applied by the
caller instead.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from .futures import Futures
from .recipe import Recipe
from .world import FLAGS, simulate

W_WIN = 0.60
W_CLOSE = 0.20
W_UPSIDE = 0.20
PENALTY_SLOPE = 10.0
DEFAULT_LIMIT = 0.05
UPSIDE_TOP_SHARE = 0.25


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson interval for a probability seen k times in n futures (R14, +/-)."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    d = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


@dataclass
class JudgeResult:
    score: float            # includes the penalty when judged in search mode
    p_win: float
    p_disaster: float
    closeness: float
    upside: float
    penalty: float
    p_double: float         # P(outcome >= 2 * target), used for surprises (R15)
    mean_outcome: float
    n: int                  # futures used
    top_flag: str | None    # most common failure flag (R8), None if nothing failed
    flag_rates: dict[str, float] = field(default_factory=dict)  # among failed futures

    @property
    def p_win_ci(self) -> tuple[float, float]:
        return wilson(self.p_win * self.n, self.n)

    @property
    def p_disaster_ci(self) -> tuple[float, float]:
        return wilson(self.p_disaster * self.n, self.n)

    @property
    def p_win_pm(self) -> float:
        lo, hi = self.p_win_ci
        return (hi - lo) / 2

    @property
    def p_disaster_pm(self) -> float:
        lo, hi = self.p_disaster_ci
        return (hi - lo) / 2

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["p_win_pm"] = self.p_win_pm
        d["p_disaster_pm"] = self.p_disaster_pm
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "JudgeResult":
        keys = {"score", "p_win", "p_disaster", "closeness", "upside", "penalty", "p_double",
                "mean_outcome", "n", "top_flag", "flag_rates"}
        return cls(**{k: d[k] for k in keys})


def judge(recipe: Recipe, plan: dict, futures: Futures, limit: float = DEFAULT_LIMIT,
          search: bool = True) -> JudgeResult:
    """Score one plan on the given futures.  search=True applies the R10 penalty."""
    r = simulate(recipe, plan, futures)
    n = futures.n
    target = float(recipe.win.target)
    outcome = np.asarray(r.outcome, dtype=float)

    p_win = float(r.win.mean())
    p_dis = float(r.disaster.mean())

    if target > 0:
        closeness = float(np.clip(outcome / target, 0.0, 1.0).mean())
        k = max(1, int(math.ceil(UPSIDE_TOP_SHARE * n)))
        top = np.partition(outcome, n - k)[n - k:]
        upside = float(min(1.0, np.maximum(top - target, 0.0).mean() / target))
        p_double = float((outcome >= 2.0 * target).mean())
    else:  # a target of zero or less has no scale to measure closeness against
        closeness = p_win
        upside = p_win
        p_double = p_win

    penalty = PENALTY_SLOPE * max(0.0, p_dis - limit) if search else 0.0
    score = W_WIN * p_win + W_CLOSE * closeness + W_UPSIDE * upside - penalty

    failed = (~r.win) | r.disaster
    n_failed = int(failed.sum())
    rates: dict[str, float] = {}
    top_flag = None
    if n_failed:
        rates = {f: float(r.flags[f][failed].mean()) for f in FLAGS}
        best = max(FLAGS, key=lambda f: rates[f])
        top_flag = best if rates[best] > 0 else None

    return JudgeResult(float(score), p_win, p_dis, closeness, upside, float(penalty), p_double,
                       float(outcome.mean()), int(n), top_flag, rates)
