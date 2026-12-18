"""Judge: R11 score, R10 penalty, same plan = same score (risk 1)."""

import pytest

from engine.futures import Futures
from engine.judge import (PENALTY_SLOPE, W_CLOSE, W_UPSIDE, W_WIN, judge, wilson)
from engine.recipe import Disaster, Win
from tests.conftest import search_recipe


@pytest.fixture
def futures(recipe):
    return Futures.draw(recipe, 300, 5)


def test_same_plan_scores_identically_twice(recipe, futures):
    plan = {"emails": 900, "people": 1, "hours": 50}
    a = judge(recipe, plan, futures)
    b = judge(recipe, plan, futures)
    assert a == b


def test_score_is_the_documented_formula(recipe, futures):
    plan = {"emails": 900, "people": 0, "hours": 60}
    j = judge(recipe, plan, futures, limit=0.0)
    expect = W_WIN * j.p_win + W_CLOSE * j.closeness + W_UPSIDE * j.upside - j.penalty
    assert j.score == pytest.approx(expect)
    assert j.penalty == pytest.approx(PENALTY_SLOPE * max(0.0, j.p_disaster - 0.0))
    for part in (j.p_win, j.closeness, j.upside, j.p_double):
        assert 0.0 <= part <= 1.0


def test_penalty_only_in_search_mode_and_only_above_the_limit(recipe, futures):
    plan = {"emails": 1500, "people": 0, "hours": 60}
    s = judge(recipe, plan, futures, limit=0.05, search=True)
    f = judge(recipe, plan, futures, limit=0.05, search=False)
    assert s.p_disaster > 0.05, "test plan should be risky"
    assert f.penalty == 0.0
    assert s.penalty == pytest.approx(10 * (s.p_disaster - 0.05))
    assert f.score - s.score == pytest.approx(s.penalty)
    safe = judge(recipe, {"emails": 600, "people": 0, "hours": 90}, futures, limit=0.05)
    assert safe.p_disaster <= 0.05 and safe.penalty == 0.0


def test_score_has_a_slope_when_the_win_is_out_of_reach():
    """R11: with a target nobody reaches, P(win) is flat 0 but closeness still ranks plans."""
    r = search_recipe(win=Win("sales_count", 10_000))
    f = Futures.draw(r, 300, 5)
    low = judge(r, {"emails": 300, "people": 0, "hours": 60}, f)
    high = judge(r, {"emails": 600, "people": 0, "hours": 60}, f)
    assert low.p_win == high.p_win == 0.0
    assert high.score > low.score > 0.0


def test_top_failure_flag_and_rates(recipe, futures):
    j = judge(recipe, {"emails": 0, "people": 0, "hours": 30}, futures)   # sends nothing
    assert j.p_win == 0.0
    assert j.top_flag == "too_few_customers"
    assert j.flag_rates["too_few_customers"] == pytest.approx(1.0)
    r = search_recipe(win=Win("sales_count", 1))
    got = judge(r, {"emails": 600, "people": 0, "hours": 130}, Futures.draw(r, 200, 1))
    assert got.p_win > 0.9


def test_wilson_interval_matches_the_brief_rule_of_thumb():
    lo, hi = wilson(50, 1000)                  # 5% of 1,000 futures
    assert (hi - lo) / 2 == pytest.approx(0.014, abs=0.002)   # about +/-1.4 points (R14)
    assert wilson(0, 10000)[0] == 0.0
