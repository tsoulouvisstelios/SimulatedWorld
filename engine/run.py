"""One call that does a whole run: search, retest, result (the flow in docs/flow.png).

run(recipe, seed, progress_callback, stop_check) -> RunResult, which converts to
and from plain JSON so the engine can move online later.  No screen code here.

progress_callback receives dicts with at least: phase, fraction (0..1 over the
whole run), line (the terminal log text).  stop_check() -> bool is polled
between evaluations; a stop ends the search within one evaluation.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .explorer import ExploreConfig, explore, plan_key
from .finalists import FinalistsResult, PlanResult, build_finalists
from .futures import Futures
from .judge import DEFAULT_LIMIT
from .recipe import Recipe

RETEST_SHARE = 0.15       # last part of the progress bar belongs to the retest


@dataclass
class RunConfig:
    limit: float = DEFAULT_LIMIT        # hard disaster limit (R10), owner can change
    n_futures: int = 1000               # search futures (R1)
    n_retest: int = 10000               # retest futures (R14)
    max_tries: int = 5000
    time_limit: float = 120.0           # seconds for the search
    patience: int = 300
    exhaustive_limit: int = 3000
    progress_every: int = 20

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class RunResult:
    recipe_name: str
    seed: int
    config: dict[str, Any]
    mode: str
    grid_size: int
    n_months: int
    n_futures_search: int
    n_futures_retest: int
    tries: int
    evals: int
    cache_hits: int
    stop_reason: str
    stopped: bool
    retested: bool
    elapsed_search: float
    elapsed_total: float
    lever_names: list[str]
    no_plan_meets_limit: bool
    message: str
    baseline: PlanResult
    ranked: list[PlanResult]
    rejected: list[PlanResult]
    surprises: list[PlanResult]
    least_bad: list[PlanResult]
    archive: list[list[float]] = field(default_factory=list)  # [*lever values, score, p_win, p_disaster]

    def best(self) -> PlanResult | None:
        return self.ranked[0] if self.ranked else None

    def to_dict(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        for k in ("baseline",):
            d[k] = getattr(self, k).to_dict()
        for k in ("ranked", "rejected", "surprises", "least_bad"):
            d[k] = [p.to_dict() for p in getattr(self, k)]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RunResult":
        d = dict(d)
        d["baseline"] = PlanResult.from_dict(d["baseline"])
        for k in ("ranked", "rejected", "surprises", "least_bad"):
            d[k] = [PlanResult.from_dict(p) for p in d[k]]
        return cls(**d)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> "RunResult":
        return cls.from_dict(json.loads(text))


def retest_seed(seed: int) -> int:
    """A different, fixed seed for the fresh futures."""
    return (int(seed) * 7919 + 104729) % (2 ** 31 - 1)


def run(recipe: Recipe, seed: int = 0, progress_callback: Callable[[dict], None] | None = None,
        stop_check: Callable[[], bool] | None = None, config: RunConfig | None = None) -> RunResult:
    cfg = config or RunConfig()
    recipe.validate()
    t0 = time.monotonic()
    cb = progress_callback or (lambda d: None)

    def scaled(d: dict) -> None:
        d = dict(d)
        d["fraction"] = d.get("fraction", 0.0) * (1 - RETEST_SHARE)
        cb(d)

    def scaled_retest(d: dict) -> None:
        d = dict(d)
        d["fraction"] = (1 - RETEST_SHARE) + d.get("fraction", 0.0) * RETEST_SHARE
        cb(d)

    futures = Futures.draw(recipe, cfg.n_futures, seed)
    ecfg = ExploreConfig(seed=seed, limit=cfg.limit, exhaustive_limit=cfg.exhaustive_limit,
                         max_tries=cfg.max_tries, patience=cfg.patience, time_limit=cfg.time_limit,
                         progress_every=cfg.progress_every)
    found = explore(recipe, futures, ecfg, scaled, stop_check)
    stopped = found.stop_reason == "stopped"

    fin: FinalistsResult
    if stopped:
        fin = build_finalists(recipe, found, None, cfg.limit)
    else:
        fresh = Futures.draw(recipe, cfg.n_retest, retest_seed(seed))
        fin = build_finalists(recipe, found, fresh, cfg.limit, progress_callback=scaled_retest,
                              stop_check=stop_check)
        stopped = stopped or not fin.retested     # a stop during the retest
    cb({"phase": "done", "fraction": 1.0, "line": ">> done"})

    names = [lv.name for lv in recipe.levers]
    archive = [[e.plan[n] for n in names] + [e.result.score, e.result.p_win, e.result.p_disaster]
               for e in found.archive.values()]
    return RunResult(
        recipe_name=recipe.name, seed=seed, config=cfg.to_dict(), mode=found.mode,
        grid_size=found.grid_size, n_months=recipe.n_months, n_futures_search=cfg.n_futures,
        n_futures_retest=fin.n_futures, tries=found.tries, evals=found.evals,
        cache_hits=found.cache_hits, stop_reason="stopped" if stopped else found.stop_reason,
        stopped=stopped, retested=fin.retested, elapsed_search=found.elapsed,
        elapsed_total=time.monotonic() - t0, lever_names=names,
        no_plan_meets_limit=fin.no_plan_meets_limit, message=fin.message, baseline=fin.baseline,
        ranked=fin.ranked, rejected=fin.rejected, surprises=fin.surprises, least_bad=fin.least_bad,
        archive=archive)
