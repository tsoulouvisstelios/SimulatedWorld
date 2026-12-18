"""Explorer: exhaustive vs annealing (R13), brute-force check, cache, stop flag, stop rules."""

import threading
import time

import pytest

from engine.explorer import (ExploreConfig, Scorer, explore, grid_size, plan_distance, plan_key)
from engine.futures import Futures
from tests.conftest import big_levers, search_recipe


@pytest.fixture(scope="module")
def small():
    r = search_recipe()                       # 676 plans
    f = Futures.draw(r, 200, 5)
    brute = explore(r, f, ExploreConfig(seed=0))      # <= 3,000: tests every plan
    return r, f, brute


def test_small_grid_is_exhaustive_and_tries_every_plan(small):
    r, f, brute = small
    assert brute.mode == "exhaustive"
    assert grid_size(r) == 676 == len(brute.archive) == brute.evals
    assert brute.stop_reason == "done"


def test_large_grid_uses_annealing():
    r = search_recipe(levers=big_levers())
    assert grid_size(r) > 3000
    res = explore(r, Futures.draw(r, 100, 1), ExploreConfig(seed=0, max_tries=60, cool_tries=60))
    assert res.mode == "annealing"
    assert res.stop_reason == "max_tries"
    assert res.start_temp > 0


def test_annealing_finds_the_brute_force_best_in_at_least_9_of_10_seeds(small):
    r, f, brute = small
    best = brute.best().result.score
    found = 0
    for seed in range(10):
        got = explore(r, f, ExploreConfig(seed=seed, exhaustive_limit=0))
        assert got.mode == "annealing"
        if got.best().result.score >= best - 1e-9:
            found += 1
        assert got.evals < grid_size(r), "annealing should not need the whole grid"
    assert found >= 9


def test_annealing_finds_the_best_on_a_grid_over_3000_plans():
    """Same check on a grid that is annealed because of its size, brute forced for the answer (6 seeds, the 10-seed rule is tested above)."""
    r = search_recipe(levers=big_levers())
    f = Futures.draw(r, 40, 3)
    sc = Scorer(r, f)
    import itertools
    best = max(sc.score({"emails": e, "people": p, "hours": h, "idle": i}).score
               for e, p, h, i in itertools.product(*[lv.values() for lv in r.levers]))
    hits = sum(explore(r, f, ExploreConfig(seed=s)).best().result.score >= best - 1e-9
               for s in range(6))
    assert hits >= 5


def test_same_plan_scores_identically_twice_and_the_cache_hits(small):
    r, f, _ = small
    sc = Scorer(r, f)
    plan = {"emails": 900, "people": 1, "hours": 50}
    a, b = sc.score(plan), sc.score(plan)
    assert a is b and a == b
    assert (sc.evals, sc.hits) == (1, 1)
    sc.score({"emails": 600, "people": 1, "hours": 50})
    assert (sc.evals, sc.hits) == (2, 1)


def test_annealing_revisits_are_served_from_the_cache(small):
    r, f, _ = small
    res = explore(r, f, ExploreConfig(seed=1, exhaustive_limit=0))
    assert res.cache_hits > 0
    assert res.evals == len(res.archive)
    assert res.tries + 80 >= res.evals          # evals never exceed tries plus the sampling phase


def test_archive_holds_every_plan_tried_and_doing_nothing_first(small):
    r, f, _ = small
    res = explore(r, f, ExploreConfig(seed=2, exhaustive_limit=0))
    assert next(iter(res.archive)) == plan_key(r, r.default_plan())
    for e in res.archive.values():
        r.check_plan(e.plan)


def test_stop_flag_ends_the_search_within_one_second():
    r = search_recipe(levers=big_levers())
    f = Futures.draw(r, 1000, 1)
    flag = threading.Event()
    stamp = {}

    def stopper():
        time.sleep(0.4)
        stamp["at"] = time.monotonic()
        flag.set()

    threading.Thread(target=stopper, daemon=True).start()
    res = explore(r, f, ExploreConfig(seed=0, max_tries=10_000, cool_tries=10_000),
                  stop_check=flag.is_set)
    lag = time.monotonic() - stamp["at"]
    assert res.stop_reason == "stopped"
    assert lag < 1.0
    assert default_in(res, r)


def default_in(res, r):
    return plan_key(r, r.default_plan()) in res.archive


def test_stop_flag_in_exhaustive_mode_still_judges_doing_nothing(small):
    r, f, _ = small
    res = explore(r, f, ExploreConfig(seed=0), stop_check=lambda: True)
    assert res.stop_reason == "stopped"
    assert default_in(res, r) and len(res.archive) == 1


def test_time_limit_and_max_tries_stop_the_search():
    r = search_recipe(levers=big_levers())
    f = Futures.draw(r, 1000, 1)
    t = explore(r, f, ExploreConfig(seed=0, time_limit=0.3, max_tries=10_000, cool_tries=10_000))
    assert t.stop_reason == "time_limit" and t.elapsed < 1.5
    m = explore(r, f, ExploreConfig(seed=0, max_tries=25, cool_tries=25))
    assert m.stop_reason == "max_tries" and m.tries == 25


def test_stops_after_300_tries_without_improvement():
    r = search_recipe(levers=big_levers())
    f = Futures.draw(r, 100, 1)
    res = explore(r, f, ExploreConfig(seed=0, cool_tries=100, patience=300))
    assert res.stop_reason == "no_improvement"
    last_gain = res.history[-1][0]
    assert res.tries - max(last_gain, 100) >= 300 or res.tries - last_gain >= 300


def test_progress_callback_reports_for_the_live_log(small):
    r, f, _ = small
    seen = []
    explore(r, f, ExploreConfig(seed=0, exhaustive_limit=0, progress_every=10), seen.append)
    assert len(seen) >= 5
    for d in seen:
        assert {"try", "temp", "best_score", "best_p_win", "best_p_disaster", "fraction",
                "line", "evals", "cache_hits"} <= set(d)
        assert d["line"].startswith(">> try ")
        assert 0 <= d["fraction"] <= 1
    assert seen[-1]["fraction"] == 1.0


def test_flat_landscape_does_not_crash():
    """All plans score the same (nothing can be won or lost): no division by zero."""
    from engine.recipe import Disaster, Win
    r = search_recipe(levers=big_levers(), win=Win("sales_count", 10_000),
                      disaster=Disaster(None, None))
    res = explore(r, Futures.draw(r, 50, 1), ExploreConfig(seed=0, max_tries=400, cool_tries=100))
    assert res.archive


def test_plan_distance_is_normalised(small):
    r, _, _ = small
    lo = {"emails": 0, "people": 0, "hours": 10}
    hi = {"emails": 3600, "people": 3, "hours": 130}
    assert plan_distance(r, lo, lo) == 0.0
    assert plan_distance(r, lo, hi) == pytest.approx(1.0)
    assert plan_distance(r, lo, {"emails": 3600, "people": 0, "hours": 10}) == pytest.approx(1 / 3)
