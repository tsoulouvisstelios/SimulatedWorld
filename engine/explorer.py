"""Exhaustive search or simulated annealing over plans (R12, R13).

A plan is one value per lever.  Every plan is judged on the same futures (R1), so
its score never changes and is cached.  The archive keeps every plan tried.

Annealing details:
  * start at "doing nothing"; a move changes ONE lever by one or a few grid steps
  * start temperature is set from a sample of one-lever moves so that about 80% of
    the worse moves are accepted at first (R13), never hard-coded
  * geometric cooling over `cool_tries` tries, then the run goes on at the floor
    temperature until `patience` tries in a row bring no better score
  * the stop-after-no-improvement counter only starts once cooling has finished;
    counting from try 1 stopped runs while the walk was still hot and exploring
  * a final greedy polish checks every one-step neighbour of the best plan
Other stops: max_tries, time_limit, stop flag (checked before every evaluation).
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .futures import Futures
from .judge import DEFAULT_LIMIT, JudgeResult, judge
from .recipe import Recipe

EXHAUSTIVE_LIMIT = 3000
ACCEPT_WORSE = 0.80         # share of worse moves accepted at the start


@dataclass
class ExploreConfig:
    seed: int = 0
    limit: float = DEFAULT_LIMIT        # disaster limit (R10)
    exhaustive_limit: int = EXHAUSTIVE_LIMIT
    max_tries: int = 5000
    patience: int = 300
    cool_tries: int = 800
    time_limit: float = 120.0           # seconds
    progress_every: int = 20
    temp_samples: int = 40


@dataclass
class Entry:
    plan: dict[str, float]
    result: JudgeResult


@dataclass
class ExploreResult:
    mode: str                           # "exhaustive" | "annealing"
    grid_size: int
    archive: dict[tuple, Entry]         # every plan tried, in the order tried
    tries: int
    evals: int                          # distinct plans simulated
    cache_hits: int
    stop_reason: str                    # done | no_improvement | max_tries | time_limit | stopped
    elapsed: float
    start_temp: float | None = None
    history: list[tuple[int, float]] = field(default_factory=list)  # (try, best score)

    def best(self) -> Entry:
        return max(self.archive.values(), key=lambda e: e.result.score)


def grid_size(recipe: Recipe) -> int:
    n = 1
    for lv in recipe.levers:
        n *= len(lv.values())
    return n


def plan_key(recipe: Recipe, plan: dict) -> tuple:
    return tuple(round(float(plan[lv.name]), 9) for lv in recipe.levers)


def plan_distance(recipe: Recipe, a: dict, b: dict) -> float:
    """Mean over levers of |index difference| / (values - 1); 0 = same plan, 1 = opposite corners."""
    parts = []
    for lv in recipe.levers:
        vals = lv.values()
        if len(vals) < 2:
            continue
        ia = min(range(len(vals)), key=lambda i: abs(vals[i] - a[lv.name]))
        ib = min(range(len(vals)), key=lambda i: abs(vals[i] - b[lv.name]))
        parts.append(abs(ia - ib) / (len(vals) - 1))
    return float(np.mean(parts)) if parts else 0.0


class Scorer:
    """Judges plans on one set of futures and caches the result per plan (R13)."""

    def __init__(self, recipe: Recipe, futures: Futures, limit: float = DEFAULT_LIMIT):
        self.recipe, self.futures, self.limit = recipe, futures, limit
        self.cache: dict[tuple, JudgeResult] = {}
        self.evals = 0
        self.hits = 0

    def score(self, plan: dict) -> JudgeResult:
        key = plan_key(self.recipe, plan)
        got = self.cache.get(key)
        if got is not None:
            self.hits += 1
            return got
        res = judge(self.recipe, plan, self.futures, self.limit, search=True)
        self.cache[key] = res
        self.evals += 1
        return res


def explore(recipe: Recipe, futures: Futures, config: ExploreConfig | None = None,
            progress_callback: Callable[[dict], None] | None = None,
            stop_check: Callable[[], bool] | None = None) -> ExploreResult:
    cfg = config or ExploreConfig()
    recipe.validate()
    scorer = Scorer(recipe, futures, cfg.limit)
    size = grid_size(recipe)
    t0 = time.monotonic()
    stop_check = stop_check or (lambda: False)
    cb = progress_callback or (lambda d: None)
    if size <= cfg.exhaustive_limit:
        return _exhaustive(recipe, scorer, size, cfg, cb, stop_check, t0)
    return _anneal(recipe, scorer, size, cfg, cb, stop_check, t0)


# --------------------------------------------------------------------- helpers
def _plan_from_idx(recipe: Recipe, grids: list[list[float]], idx) -> dict[str, float]:
    return {lv.name: float(grids[k][idx[k]]) for k, lv in enumerate(recipe.levers)}


def _start_idx(recipe: Recipe, grids) -> list[int]:
    out = []
    for k, lv in enumerate(recipe.levers):
        out.append(min(range(len(grids[k])), key=lambda i: abs(grids[k][i] - lv.current)))
    return out


def _progress(phase, tries, max_tries, scorer, best_entry, temp, t0, cfg, fraction) -> dict:
    r = best_entry.result
    return {
        "phase": phase, "try": tries, "max_tries": max_tries, "evals": scorer.evals,
        "cache_hits": scorer.hits, "temp": temp, "best_score": r.score,
        "best_p_win": r.p_win, "best_p_disaster": r.p_disaster,
        "best_plan": dict(best_entry.plan), "elapsed": time.monotonic() - t0,
        "fraction": float(min(1.0, max(0.0, fraction))),
        "line": (f">> try {tries} | temp {temp:.4f} | best {r.score:.3f} | "
                 f"P(win) {r.p_win * 100:.0f}% | P(disaster) {r.p_disaster * 100:.1f}%"),
    }


def _finish(mode, size, scorer, archive, tries, reason, t0, start_temp, history) -> ExploreResult:
    return ExploreResult(mode, size, archive, tries, scorer.evals, scorer.hits, reason,
                         time.monotonic() - t0, start_temp, history)


def _exhaustive(recipe, scorer, size, cfg, cb, stop_check, t0) -> ExploreResult:
    grids = [lv.values() for lv in recipe.levers]
    start = _start_idx(recipe, grids)
    rng = np.random.default_rng([cfg.seed, 11])
    rest = [c for c in itertools.product(*[range(len(g)) for g in grids]) if list(c) != start]
    order = [tuple(start)] + [rest[i] for i in rng.permutation(len(rest))]  # shuffled: a stop still covers the grid
    archive: dict[tuple, Entry] = {}
    best: Entry | None = None
    history: list[tuple[int, float]] = []
    reason = "done"
    tries = 0
    for idx in order:
        if tries > 0:                       # doing nothing is always judged, even on an instant stop
            if stop_check():
                reason = "stopped"
                break
            if time.monotonic() - t0 > cfg.time_limit:
                reason = "time_limit"
                break
        plan = _plan_from_idx(recipe, grids, idx)
        res = scorer.score(plan)
        tries += 1
        archive[plan_key(recipe, plan)] = Entry(plan, res)
        if best is None or res.score > best.result.score:
            best = archive[plan_key(recipe, plan)]
            history.append((tries, res.score))
        if tries % cfg.progress_every == 0 or tries == len(order):
            cb(_progress("search", tries, len(order), scorer, best, 0.0, t0, cfg, tries / len(order)))
    if best is not None and (tries % cfg.progress_every != 0) and reason != "done":
        cb(_progress("search", tries, len(order), scorer, best, 0.0, t0, cfg, tries / len(order)))
    return _finish("exhaustive", size, scorer, archive, tries, reason, t0, None, history)


def _neighbour(rng, grids, idx, movable) -> list[int]:
    """Change ONE lever by one or a few steps (occasionally a bigger jump on long levers)."""
    k = movable[rng.integers(len(movable))]
    n = len(grids[k])
    u = rng.random()
    if u < 0.55:
        s = 1
    elif u < 0.80:
        s = 2
    elif u < 0.92:
        s = 3
    else:
        s = int(rng.integers(1, max(2, n // 4) + 1))
    d = s if rng.random() < 0.5 else -s
    new = idx[k] + d
    if new < 0 or new >= n:
        new = idx[k] - d
        if new < 0 or new >= n:
            new = min(max(new, 0), n - 1)
    out = list(idx)
    out[k] = new
    return out


def _anneal(recipe, scorer, size, cfg, cb, stop_check, t0) -> ExploreResult:
    rng = np.random.default_rng([cfg.seed, 13])
    grids = [lv.values() for lv in recipe.levers]
    movable = [k for k, g in enumerate(grids) if len(g) > 1]
    archive: dict[tuple, Entry] = {}

    def evaluate(idx) -> Entry:
        plan = _plan_from_idx(recipe, grids, idx)
        key = plan_key(recipe, plan)
        res = scorer.score(plan)
        if key not in archive:
            archive[key] = Entry(plan, res)
        return archive[key]

    def out_of_time() -> str | None:
        if stop_check():
            return "stopped"
        if time.monotonic() - t0 > cfg.time_limit:
            return "time_limit"
        return None

    cur = _start_idx(recipe, grids)
    cur_e = evaluate(cur)
    best_e = cur_e
    history = [(0, best_e.result.score)]
    reason = "no_improvement"
    tries = 0

    # automatic start temperature: score drops seen on random one-lever moves
    drops: list[float] = []
    for _ in range(cfg.temp_samples):
        if (r := out_of_time()):
            return _finish("annealing", size, scorer, archive, tries, r, t0, None, history)
        a = [int(rng.integers(len(g))) for g in grids]
        ea = evaluate(a)
        eb = evaluate(_neighbour(rng, grids, a, movable))
        drops.append(abs(ea.result.score - eb.result.score))
        if ea.result.score > best_e.result.score:
            best_e = ea
        if eb.result.score > best_e.result.score:
            best_e = eb
    t_start = _start_temp(drops)
    t_end = t_start * 0.005
    cool = max(1, min(cfg.cool_tries, cfg.max_tries))
    alpha = (t_end / t_start) ** (1.0 / cool)

    temp = t_start
    stale = 0
    cb(_progress("search", 0, cfg.max_tries, scorer, best_e, temp, t0, cfg, 0.0))
    while True:
        if tries >= cfg.max_tries:
            reason = "max_tries"
            break
        if (r := out_of_time()):
            reason = r
            break
        tries += 1
        cand = _neighbour(rng, grids, cur, movable)
        ce = evaluate(cand)
        delta = ce.result.score - cur_e.result.score
        if delta >= 0 or rng.random() < math.exp(delta / max(temp, 1e-12)):
            cur, cur_e = cand, ce
        if ce.result.score > best_e.result.score + 1e-12:
            best_e = ce
            history.append((tries, best_e.result.score))
            stale = 0
        elif tries > cool:
            stale += 1
        if tries <= cool:
            temp *= alpha
        if tries % cfg.progress_every == 0:
            frac = max(tries / cfg.max_tries, (time.monotonic() - t0) / cfg.time_limit,
                       0.5 * min(1.0, tries / cool) + 0.5 * stale / cfg.patience if tries > 0 else 0)
            frac = min(frac, 0.99)
            cb(_progress("search", tries, cfg.max_tries, scorer, best_e, temp, t0, cfg, frac))
        if stale >= cfg.patience:
            reason = "no_improvement"
            break

    # polish: walk downhill-free neighbours of the best plan until none is better
    if reason not in ("stopped", "time_limit"):
        improved = True
        while improved:
            improved = False
            base = _start_idx_from_plan(grids, recipe, best_e.plan)
            for k in movable:
                for d in (-1, 1):
                    j = base[k] + d
                    if 0 <= j < len(grids[k]):
                        if out_of_time():
                            improved = False
                            break
                        nb = list(base)
                        nb[k] = j
                        e = evaluate(nb)
                        if e.result.score > best_e.result.score + 1e-12:
                            best_e = e
                            improved = True
                            history.append((tries, e.result.score))
            if out_of_time():
                break
    cb(_progress("search", tries, cfg.max_tries, scorer, best_e, temp, t0, cfg, 1.0))
    return _finish("annealing", size, scorer, archive, tries, reason, t0, t_start, history)


def _start_temp(drops: list[float]) -> float:
    """Temperature at which the average sampled worse move is accepted ACCEPT_WORSE of the time.

    Solved by bisection instead of mean/ln(0.8) so that a few huge penalty cliffs
    (R10) cannot push the temperature far above the scale of ordinary moves.
    """
    d = np.asarray([x for x in drops if x > 1e-12])
    if d.size == 0:
        return 0.05
    lo, hi = 1e-9, float(d.max()) * 100.0
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        if float(np.exp(-d / mid).mean()) < ACCEPT_WORSE:
            lo = mid
        else:
            hi = mid
    return hi


def _start_idx_from_plan(grids, recipe, plan) -> list[int]:
    return [min(range(len(grids[k])), key=lambda i: abs(grids[k][i] - plan[lv.name]))
            for k, lv in enumerate(recipe.levers)]
