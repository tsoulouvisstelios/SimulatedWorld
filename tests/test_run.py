"""Finalists and run(): retest decides, hard limit, doing nothing, no-plan case, JSON, stop."""

import json
import threading
import time

import pytest

from engine import finalists as fin
from engine.explorer import ExploreConfig, explore, plan_key
from engine.finalists import build_finalists
from engine.futures import Futures
from engine.judge import JudgeResult
from engine.recipe import Disaster, Recipe
from engine.run import RunConfig, RunResult, retest_seed, run
from tests.conftest import big_levers, search_recipe

FAST = RunConfig(n_futures=200, n_retest=2000)


@pytest.fixture(scope="module")
def result():
    return run(search_recipe(), seed=3, config=FAST)


def test_run_uses_fresh_futures_for_the_retest(result):
    assert result.n_futures_search == 200 and result.n_futures_retest == 2000
    assert retest_seed(3) != 3
    assert result.retested and not result.stopped
    assert result.mode == "exhaustive"
    assert 1 <= len(result.ranked) <= 14


def test_ranking_uses_retest_numbers_not_search_numbers(result):
    scores = [p.retest.score for p in result.ranked]
    assert scores == sorted(scores, reverse=True)
    assert [p.rank for p in result.ranked] == list(range(1, len(scores) + 1))
    assert all(p.retest.n == 2000 and p.search.n == 200 for p in result.ranked)


def test_retest_overrides_search_order_and_the_limit(monkeypatch):
    """Fake retest numbers that contradict the search: the retest must win."""
    r = search_recipe()
    f = Futures.draw(r, 100, 1)
    found = explore(r, f, ExploreConfig(seed=0))
    top = sorted(found.archive.values(), key=lambda e: -e.result.score)[:3]
    search_best, other, third = (plan_key(r, e.plan) for e in top)

    def fake_judge(recipe, plan, futures, limit, search=True):
        key = plan_key(recipe, plan)
        if key == search_best:
            return JudgeResult(0.9, 0.9, 0.20, 1, 1, 0.0, 0.1, 1, 10, None)    # over the limit
        if key == other:
            return JudgeResult(0.5, 0.5, 0.01, 1, 1, 0.0, 0.1, 1, 10, None)
        if key == third:
            return JudgeResult(0.6, 0.6, 0.02, 1, 1, 0.0, 0.1, 1, 10, None)
        return JudgeResult(0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0, 10, None)

    monkeypatch.setattr(fin, "judge", fake_judge)
    out = build_finalists(r, found, Futures.draw(r, 10, 2), limit=0.05)
    assert plan_key(r, out.ranked[0].plan) == third          # not the search favourite
    assert plan_key(r, out.ranked[1].plan) == other
    assert search_best not in [plan_key(r, p.plan) for p in out.ranked]
    assert search_best in [plan_key(r, p.plan) for p in out.rejected]   # hard limit after the retest
    assert not out.no_plan_meets_limit


def test_hard_limit_is_applied_after_the_retest(result):
    lim = result.config["limit"]
    assert all(p.retest.p_disaster <= lim for p in result.ranked)
    assert all(p.retest.p_disaster > lim for p in result.rejected)
    assert all(p.passes_limit for p in result.ranked)


def test_doing_nothing_is_always_in_the_result(result):
    r = search_recipe()
    assert result.baseline.is_baseline and result.baseline.plan == r.default_plan()
    assert result.baseline.retest is not None
    listed = [p for p in result.ranked + result.rejected if p.is_baseline]
    assert len(listed) == 1
    for p in result.ranked:
        assert set(p.vs_baseline) == {"score", "p_win", "p_disaster"}


def test_plus_minus_is_shown(result):
    best = result.ranked[0].to_dict()
    lo, hi = best["p_win_ci"]
    assert lo <= best["retest"]["p_win"] <= hi
    assert best["retest"]["p_win_pm"] > 0 and best["retest"]["p_disaster_pm"] > 0


def test_surprises_pass_the_limit_and_are_a_separate_list(result):
    assert len(result.surprises) <= 3
    best = result.ranked[0]
    for s in result.surprises:
        assert s.passes_limit and s.plan != best.plan and not s.is_baseline and s.reason


def test_all_plans_fail_the_limit_gives_a_plain_answer_and_least_bad_plans():
    r = search_recipe(disaster=Disaster(loss_limit=None, cash_below=1e9))   # always a disaster
    res = run(r, seed=1, config=FAST)
    assert res.no_plan_meets_limit
    assert "No plan meets your disaster limit" in res.message
    assert res.ranked == [] and res.surprises == []
    assert 1 <= len(res.least_bad) <= 5
    assert res.baseline.plan == r.default_plan() and res.baseline.passes_limit is False
    json.dumps(res.to_dict())          # still JSON-able


def test_json_round_trip(result):
    text = result.to_json()
    again = RunResult.from_json(text)
    assert again.to_dict() == result.to_dict()
    assert json.loads(text)["recipe_name"] == "search test"


def test_same_seed_same_result():
    a = run(search_recipe(), seed=7, config=FAST).to_dict()
    b = run(search_recipe(), seed=7, config=FAST).to_dict()
    for d in (a, b):
        for k in ("elapsed_search", "elapsed_total"):
            d.pop(k)
    assert a == b


def test_progress_covers_search_and_retest_and_ends_at_one():
    seen = []
    run(search_recipe(), seed=1, config=FAST, progress_callback=seen.append)
    phases = {d["phase"] for d in seen}
    assert {"search", "retest", "done"} <= phases
    fr = [d["fraction"] for d in seen]
    assert fr == sorted(fr) and fr[-1] == 1.0
    assert all("line" in d for d in seen)


def test_stop_flag_ends_a_whole_run_within_one_second():
    r = search_recipe(levers=big_levers())
    flag = threading.Event()
    stamp = {}

    def stopper():
        time.sleep(0.5)
        stamp["at"] = time.monotonic()
        flag.set()

    threading.Thread(target=stopper, daemon=True).start()
    res = run(r, seed=0, config=RunConfig(n_futures=1000, n_retest=10000, max_tries=100000,
                                          time_limit=60), stop_check=flag.is_set)
    assert time.monotonic() - stamp["at"] < 1.0
    assert res.stopped and res.stop_reason == "stopped" and not res.retested
    assert res.baseline.plan == r.default_plan()
    assert "stopped before the retest" in res.message
    json.dumps(res.to_dict())


def test_hotel_case_runs_and_reports():
    r = Recipe.load("data/recipes/hotel_outreach.json")
    res = run(r, seed=1)
    assert res.mode == "exhaustive" and res.grid_size == 33
    assert res.n_futures_search == 1000 and res.n_futures_retest == 10000
    assert res.baseline.retest is not None
    assert res.ranked or res.no_plan_meets_limit
