"""Retest finalists on fresh futures (R14), apply the hard limit (R10), pick surprises (R15).

Everything shown to the owner comes from the RETEST numbers.  The search numbers
are biased upward (the best of hundreds of plans picked on the same futures), so
they only choose WHO gets retested, never the ranking.

Who is retested:
  * the top `top_k` (10) distinct plans by search score
  * doing nothing, always
  * the 3 plans with the lowest search P(disaster), so a safe option and the
    "least bad" list exist even when the search score buried them
  * surprise candidates: highest search P(outcome >= 2 x target) and plans
    near the best score that sit far from it
Ranking: plans that pass the limit after retest, by retest score (no penalty).
If none passes: `no_plan_meets_limit` and the least-bad plans (penalised score).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .explorer import ExploreResult, Entry, plan_distance, plan_key
from .futures import Futures
from .judge import DEFAULT_LIMIT, JudgeResult, judge
from .recipe import Recipe

TOP_K = 10
MAX_SURPRISES = 3
SURPRISE_SCORE_BAND = 0.10      # (a) within 10% of the best score
SURPRISE_DISTANCE = 0.5         # (a) normalised lever distance from the best plan
LEAST_BAD = 5


@dataclass
class PlanResult:
    plan: dict[str, float]
    search: JudgeResult | None
    retest: JudgeResult | None
    is_baseline: bool = False
    passes_limit: bool | None = None
    rank: int | None = None
    distance_from_best: float | None = None
    reason: str = ""                     # for surprises: why it is listed
    vs_baseline: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan": dict(self.plan),
            "search": self.search.to_dict() if self.search else None,
            "retest": self.retest.to_dict() if self.retest else None,
            "p_win_ci": list(self.retest.p_win_ci) if self.retest else None,
            "p_disaster_ci": list(self.retest.p_disaster_ci) if self.retest else None,
            "is_baseline": self.is_baseline, "passes_limit": self.passes_limit,
            "rank": self.rank, "distance_from_best": self.distance_from_best,
            "reason": self.reason, "vs_baseline": dict(self.vs_baseline),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PlanResult":
        return cls(dict(d["plan"]),
                   JudgeResult.from_dict(d["search"]) if d["search"] else None,
                   JudgeResult.from_dict(d["retest"]) if d["retest"] else None,
                   d["is_baseline"], d["passes_limit"], d["rank"], d["distance_from_best"],
                   d["reason"], dict(d["vs_baseline"]))


@dataclass
class FinalistsResult:
    retested: bool
    ranked: list[PlanResult]          # pass the limit, best first
    rejected: list[PlanResult]        # retested but over the limit
    baseline: PlanResult              # doing nothing, always present
    surprises: list[PlanResult]
    least_bad: list[PlanResult]       # only filled when no plan meets the limit
    no_plan_meets_limit: bool
    message: str
    n_futures: int


def _needs_stop(stop_check) -> bool:
    return bool(stop_check and stop_check())


def build_finalists(recipe: Recipe, found: ExploreResult, retest_futures: Futures | None,
                    limit: float = DEFAULT_LIMIT, top_k: int = TOP_K,
                    progress_callback: Callable[[dict], None] | None = None,
                    stop_check: Callable[[], bool] | None = None) -> FinalistsResult:
    """retest_futures=None means the run was stopped: rank on search numbers, say so."""
    arch = found.archive
    base_plan = recipe.default_plan()
    base_key = plan_key(recipe, base_plan)
    ordered = sorted(arch.items(), key=lambda kv: -kv[1].result.score)
    best_entry = ordered[0][1]
    pool: dict[tuple, str] = {}

    def add(key, why=""):
        pool.setdefault(key, why)

    for key, _ in ordered[:top_k]:
        add(key)
    add(base_key)
    for key, _ in sorted(arch.items(), key=lambda kv: kv[1].result.p_disaster)[:3]:
        add(key)
    for key, _ in sorted(arch.items(), key=lambda kv: -kv[1].result.p_double)[:3]:
        add(key)
    near = [(k, e) for k, e in ordered
            if e.result.score >= best_entry.result.score * (1 - SURPRISE_SCORE_BAND)]
    near.sort(key=lambda kv: -plan_distance(recipe, kv[1].plan, best_entry.plan))
    for key, _ in near[:3]:
        add(key)

    keys = [k for k in pool if k in arch]
    results: dict[tuple, PlanResult] = {}
    n_test = retest_futures.n if retest_futures else 0
    for i, key in enumerate(keys):
        plan = arch[key].plan
        search = arch[key].result
        if retest_futures is not None:
            if i > 0 and _needs_stop(stop_check):
                retest_futures = None          # stopped while retesting: finish on what we have
                n_test = 0
                results = {}
                break
            retest = judge(recipe, plan, retest_futures, limit, search=False)
            if progress_callback:
                progress_callback({"phase": "retest", "done": i + 1, "total": len(keys),
                                   "fraction": (i + 1) / len(keys),
                                   "line": f">> retest {i + 1}/{len(keys)} | P(win) {retest.p_win * 100:.0f}% | "
                                           f"P(disaster) {retest.p_disaster * 100:.1f}%"})
        else:
            retest = None
        results[key] = PlanResult(dict(plan), search, retest, is_baseline=(key == base_key))

    if retest_futures is None:
        return _unretested(recipe, found, base_key, limit, top_k)

    # hard limit after the retest (R10, R14)
    for pr in results.values():
        pr.passes_limit = pr.retest.p_disaster <= limit + 1e-12
    base = results[base_key]
    passers = [pr for pr in results.values() if pr.passes_limit]
    passers.sort(key=lambda p: -p.retest.score)
    rejected = [pr for pr in results.values() if not pr.passes_limit]
    rejected.sort(key=lambda p: -(p.retest.score - _pen(p, limit)))
    for i, pr in enumerate(passers, 1):
        pr.rank = i
    best = passers[0] if passers else None
    for pr in results.values():
        pr.vs_baseline = {
            "score": pr.retest.score - base.retest.score,
            "p_win": pr.retest.p_win - base.retest.p_win,
            "p_disaster": pr.retest.p_disaster - base.retest.p_disaster,
        }
        if best is not None:
            pr.distance_from_best = plan_distance(recipe, pr.plan, best.plan)

    surprises = _surprises(recipe, passers, best, base)

    if passers:
        least_bad: list[PlanResult] = []
        message = ""
        no_plan = False
    else:
        no_plan = True
        least_bad = sorted(results.values(), key=lambda p: -(p.retest.score - _pen(p, limit)))[:LEAST_BAD]
        message = (f"No plan meets your disaster limit of {limit * 100:.1f}%, including doing nothing. "
                   f"The least-bad plans are listed; the lowest chance of disaster among them is "
                   f"{min(p.retest.p_disaster for p in least_bad) * 100:.1f}%.")
    return FinalistsResult(True, passers, rejected, base, surprises, least_bad, no_plan, message, n_test)


def _pen(pr: PlanResult, limit: float) -> float:
    return 10.0 * max(0.0, pr.retest.p_disaster - limit)


def _surprises(recipe, passers, best, base) -> list[PlanResult]:
    if best is None:
        return []
    others = [p for p in passers if p is not best and not p.is_baseline]
    a = [p for p in others
         if p.retest.score >= best.retest.score * (1 - SURPRISE_SCORE_BAND)
         and plan_distance(recipe, p.plan, best.plan) >= SURPRISE_DISTANCE]
    a.sort(key=lambda p: -plan_distance(recipe, p.plan, best.plan))
    b = sorted((p for p in others if p.retest.p_double > 0), key=lambda p: -p.retest.p_double)[:MAX_SURPRISES]
    out: list[PlanResult] = []
    ia = ib = 0
    while len(out) < MAX_SURPRISES and (ia < len(a) or ib < len(b)):
        for src, kind in ((a, "a"), (b, "b")):
            idx = ia if kind == "a" else ib
            while idx < len(src) and src[idx] in out:
                idx += 1
            if idx < len(src) and len(out) < MAX_SURPRISES:
                p = src[idx]
                p.reason = ("scores within 10% of the best plan but is a very different plan"
                            if kind == "a" else
                            f"among the highest chance of reaching twice the target "
                            f"({p.retest.p_double * 100:.0f}%)")
                out.append(p)
                idx += 1
            if kind == "a":
                ia = idx
            else:
                ib = idx
    return out


def _unretested(recipe, found: ExploreResult, base_key, limit, top_k) -> FinalistsResult:
    """Stopped runs: no retest happened, so say so and list the best search plans."""
    ordered = sorted(found.archive.items(), key=lambda kv: -kv[1].result.score)
    prs = []
    for i, (key, e) in enumerate(ordered[:top_k], 1):
        prs.append(PlanResult(dict(e.plan), e.result, None, key == base_key,
                              e.result.p_disaster <= limit, i))
    base_e = found.archive.get(base_key)
    base = (next((p for p in prs if p.is_baseline), None)
            or PlanResult(recipe.default_plan(), base_e.result if base_e else None, None, True))
    ok = [p for p in prs if p.passes_limit]
    return FinalistsResult(False, ok, [p for p in prs if not p.passes_limit], base, [], [],
                           not ok, "Run stopped before the retest: these numbers are from the search "
                                   "futures and are biased upward.", 0)
