"""World: hand calculations, one test per delay (R7), pool, capacity, disaster path,
reproducibility (R1, R2) and a statistical check against the analytic expected value."""

import re
from pathlib import Path

import numpy as np
import pytest

from engine.distributions import Dist
from engine.futures import Futures
from engine.recipe import Disaster, Input, Lever, Recipe, Win
from engine.world import FLAGS, simulate

ROOT = Path(__file__).resolve().parent.parent
FUNNEL = {"rate_1": 0.5, "rate_2": 0.4, "rate_3": 0.5}      # 0.1 sales per contact


def make(params, *, months=6, levers=None, inputs=None, win=None, disaster=None, mode="expected"):
    return Recipe(
        name="t", n_months=months, count_mode=mode,
        inputs=inputs or [],
        levers=levers if levers is not None else [Lever("reach", 100, 0, 200, 50)],
        params=params,
        win=win or Win("total_profit", 1e12),
        disaster=disaster or Disaster(None, None),
    ).validate()


def run(recipe, plan=None, n=3, seed=0):
    f = Futures.draw(recipe, n, seed)
    return simulate(recipe, plan or recipe.default_plan(), f)


def row(x):
    """All futures must agree in expected mode; return one row."""
    assert np.allclose(x, x[0]), "futures differ in a zero-luck recipe"
    return x[0]


# ---------------------------------------------------------------- hand calculation
def test_fixed_case_matches_month_by_month_hand_table():
    """
    price 100, delivery 20/sale, fixed 50/month, setup 200 (month 0), 0.50 per contact,
    start cash 1000, reach 100/month, pool 250, funnel 0.2 * 0.5 * 0.5 = 0.05 sales/contact,
    sale delay 1 month, payment delay 1 month.

    month            0     1     2     3     4     5
    contacts       100   100    50     0     0     0     (pool 250 runs out in month 2)
    sales (t+1)      0     5     5   2.5     0     0
    revenue          0   500   500   250     0     0     (price * sales)
    fixed           50    50    50    50    50    50
    setup          200     0     0     0     0     0
    delivery         0   100   100    50     0     0
    contact cost    50    50    25     0     0     0
    costs          300   200   175   100    50    50
    profit        -300   300   325   150   -50   -50
    cash in (t-1)    0     0   500   500   250     0
    cash           700   500   825  1225  1425  1375
    customers        0     5    10  12.5  12.5  12.5
    """
    r = make({"start_cash": 1000, "setup_cost": 200, "fixed_costs": 50, "price": "price",
              "unit_cost": 20, "cost_per_contact": 0.5, "reach": "reach", "pool": 250,
              "rate_1": 0.2, "rate_2": 0.5, "rate_3": 0.5, "sale_delay": 1, "payment_delay": 1},
             inputs=[Input("price", Dist.fixed(100), unit="money")],
             win=Win("total_profit", 450), disaster=Disaster(250, 0))
    res = run(r)
    assert row(res.contacts) == pytest.approx([100, 100, 50, 0, 0, 0])
    assert row(res.sales) == pytest.approx([0, 5, 5, 2.5, 0, 0])
    assert row(res.revenue) == pytest.approx([0, 500, 500, 250, 0, 0])
    assert row(res.costs) == pytest.approx([300, 200, 175, 100, 50, 50])
    assert row(res.profit) == pytest.approx([-300, 300, 325, 150, -50, -50])
    assert row(res.cash) == pytest.approx([700, 500, 825, 1225, 1425, 1375])
    assert row(res.customers) == pytest.approx([0, 5, 10, 12.5, 12.5, 12.5])
    # cumulative profit -300, 0, 325, 475, 425, 375 : target 450 first reached in month index 3
    assert res.win.all() and (res.win_month == 3).all()
    assert row(res.outcome) == pytest.approx(475)
    # cumulative loss peaks at 300 > 250 in month 0
    assert res.disaster.all() and (res.disaster_month == 0).all()
    assert not res.flags["ran_out_of_cash"].any()


def test_rolling_three_month_profit_win():
    """Rolling 3-month mean of the profits above: -300+300+325 -> 108.33 (m2), 258.33 (m3),
    (325+150-50)/3 = 141.67 (m4), 16.67 (m5).  Target 250 is first met at month index 3."""
    params = {"start_cash": 1000, "setup_cost": 200, "fixed_costs": 50, "price": 100, "unit_cost": 20,
              "cost_per_contact": 0.5, "reach": "reach", "pool": 250, "rate_1": 0.2, "rate_2": 0.5,
              "rate_3": 0.5, "sale_delay": 1}
    res = run(make(params, win=Win("monthly_profit", 250, 6, 3)))
    assert (res.win_month == 3).all() and row(res.outcome) == pytest.approx(775 / 3)
    # one lucky month is not a win: a target above any 3-month mean is never met
    assert not run(make(params, win=Win("monthly_profit", 300, 6, 3))).win.any()
    # a 2-month deadline is shorter than the 3-month window and is refused
    with pytest.raises(ValueError):
        make(params, win=Win("monthly_profit", 1, 2, 3))


@pytest.mark.parametrize("metric,target,expect", [
    ("sales_count", 12.5, 3), ("sales_count", 13, -1), ("customers", 10, 2),
    ("cash", 1225, 3), ("cash", 1500, -1), ("total_profit", 0, 1)])
def test_other_win_metrics(metric, target, expect):
    params = {"start_cash": 1000, "setup_cost": 200, "fixed_costs": 50, "price": 100, "unit_cost": 20,
              "cost_per_contact": 0.5, "reach": "reach", "pool": 250, "rate_1": 0.2, "rate_2": 0.5,
              "rate_3": 0.5, "sale_delay": 1, "payment_delay": 1}
    res = run(make(params, win=Win(metric, target)))
    assert (res.win_month == expect).all()


def test_win_deadline_is_respected():
    params = {"price": 100, "reach": "reach", "pool": 250, "rate_1": 0.2, "rate_2": 0.5, "rate_3": 0.5}
    # sales_count 5 happens in month 0 (sale_delay 0, 5 per 100 contacts)
    assert (run(make(params, win=Win("sales_count", 10, 1))).win == False).all()      # noqa: E712
    assert (run(make(params, win=Win("sales_count", 10, 2))).win == True).all()       # noqa: E712


# ---------------------------------------------------------------- delays (R7)
ONE_COHORT = dict(FUNNEL, reach="reach", pool=100)         # only month 0 reaches anyone, 10 sales


@pytest.mark.parametrize("d", [0, 1, 2, 5])
def test_contact_to_sale_delay_lands_in_exact_month(d):
    res = run(make(dict(ONE_COHORT, sale_delay=d)))
    expected = np.zeros(6)
    expected[d] = 10
    assert row(res.sales) == pytest.approx(expected)


def test_sale_delay_beyond_horizon_means_no_sales_and_no_crash():
    res = run(make(dict(ONE_COHORT, sale_delay=9)))
    assert row(res.sales) == pytest.approx(np.zeros(6))


@pytest.mark.parametrize("d", [0, 1, 3])
def test_payment_delay_cash_arrives_in_exact_month(d):
    res = run(make(dict(ONE_COHORT, sale_delay=0, price=100, start_cash=1000, payment_delay=d)))
    cash = row(res.cash)
    expected = np.where(np.arange(6) >= d, 2000.0, 1000.0)
    assert cash == pytest.approx(expected)
    assert row(res.revenue)[0] == pytest.approx(1000)       # earned in month 0 whatever the delay


STOCK = dict(ONE_COHORT, pool=600, stock_unit_cost=5, stock_order=20, sale_delay=0, price=50)


@pytest.mark.parametrize("lead", [0, 1, 3])
def test_stock_lead_time_first_sale_in_exact_month(lead):
    r = make(dict(STOCK, lead_time=lead))
    res = run(r)
    sales = row(res.sales)
    assert sales[:lead] == pytest.approx(np.zeros(lead))
    assert sales[lead] == pytest.approx(10)                 # demand is 10 deals a month
    # ordered in month 0 and paid in month 0, however long it takes to arrive
    assert row(res.costs)[0] == pytest.approx(20 * 5)
    assert res.flags["stock_out"].all() == (lead > 0)
    assert res.flags["stock_out"].any() == (lead > 0)
    assert row(res.lost_sales)[:lead] == pytest.approx(np.full(lead, 10.0))


def test_stock_spoilage_and_start_stock():
    # start 100 units, 10 deals a month, 10% of what is left spoils each month end
    res = run(make(dict(ONE_COHORT, pool=600, sale_delay=0, stock_order=0, stock_unit_cost=5,
                        start_stock=100, spoilage=0.1)))
    assert row(res.stock)[:3] == pytest.approx([81.0, 63.9, 48.51])
    assert row(res.sales)[:3] == pytest.approx([10, 10, 10])


def test_stock_runs_dry_and_loses_sales():
    res = run(make(dict(ONE_COHORT, pool=600, sale_delay=0, stock_order=0, stock_unit_cost=5, start_stock=25),
                   ))
    assert row(res.sales) == pytest.approx([10, 10, 5, 0, 0, 0])
    assert row(res.lost_sales) == pytest.approx([0, 0, 5, 10, 10, 10])
    assert res.flags["stock_out"].all()


def test_minimum_order_is_applied():
    res = run(make(dict(STOCK, lead_time=0, stock_order=30, min_order=50)))
    assert row(res.costs)[0] == pytest.approx(50 * 5)


# ---------------------------------------------------------------- pool, capacity
def test_finite_pool_runs_out_in_every_random_future():
    r = make({"price": 100, "reach": "reach", "pool": 5000, "rate_1": "r1", "rate_2": 0.5, "rate_3": 0.5},
             months=12, levers=[Lever("reach", 1000, 0, 3000, 500)], mode="random",
             inputs=[Input("r1", Dist.from_range("beta", 0.01, 0.3, 0.8), unit="rate")])
    res = run(r, n=400, seed=2)
    assert (res.contacts.sum(axis=1) == 5000).all()
    assert (res.contacts[:, 5:] == 0).all() and (res.contacts[:, :5] == 1000).all()
    # contacts stop, so sales stop: nothing is sold after the pool is gone and the funnel has paid out
    assert (res.sales[:, 5:] == 0).all()
    # sending more per month cannot get past the pool
    big = simulate(r, {"reach": 3000.0}, Futures.draw(r, 400, 2))
    assert (big.contacts.sum(axis=1) == 5000).all()


def test_pool_of_uncertain_size_is_respected():
    r = make({"reach": "reach", "pool": "market", "rate_1": 0.1}, months=12,
             levers=[Lever("reach", 400, 0, 1000, 100)], mode="random",
             inputs=[Input("market", Dist.from_range("lognormal", 500, 3000, 0.8), unit="count")])
    f = Futures.draw(r, 300, 1)
    res = simulate(r, r.default_plan(), f)
    assert (res.contacts.sum(axis=1) <= np.floor(f.inputs["market"])).all()
    assert (res.contacts.sum(axis=1) == np.minimum(400 * 12, np.floor(f.inputs["market"]))).all()


CAP = dict(ONE_COHORT, pool=600, sale_delay=0, price=100, owner_hours=0, n_people=4,
           hours_per_person=40, hours_per_sale=10, pay=1000)


def test_capacity_caps_sales_and_loses_the_rest():
    res = run(make(dict(CAP, unavailable_prob=0.5)))        # 2 of 4 people on average, 80 h -> 8 sales
    assert row(res.sales) == pytest.approx(np.full(6, 8.0))
    assert row(res.lost_sales) == pytest.approx(np.full(6, 2.0))
    assert res.flags["hit_capacity"].all() and res.flags["person_dropped_out"].all()
    assert row(res.costs) == pytest.approx(np.full(6, 4000.0))       # everyone hired is paid


def test_enough_capacity_loses_nothing():
    res = run(make(dict(CAP, unavailable_prob=0.0)))        # 160 h -> 16 sales, only 10 wanted
    assert row(res.sales) == pytest.approx(np.full(6, 10.0))
    assert not res.flags["hit_capacity"].any() and not res.flags["person_dropped_out"].any()


def test_owner_hours_add_capacity():
    res = run(make(dict(CAP, n_people=0, owner_hours=30, hours_per_sale=10)))
    assert row(res.sales) == pytest.approx(np.full(6, 3.0))


def test_random_dropouts_change_capacity_between_futures():
    r = make(dict(CAP, unavailable_prob="out", pay=0), mode="random", months=12,
             inputs=[Input("out", Dist.from_range("beta", 0.2, 0.7, 0.8), unit="rate")])
    res = run(r, n=500, seed=4)
    assert res.sales.max() <= 16 and res.sales.min() >= 0
    assert 0.2 < res.flags["person_dropped_out"].mean() <= 1
    assert res.flags["hit_capacity"].any() and not res.flags["hit_capacity"].all()


# ---------------------------------------------------------------- recurring revenue and shocks
def test_recurring_revenue_and_churn_expected_mode():
    # 10 sales in month 0 only; recurring 20/month from the month after; churn 10% a month
    res = run(make(dict(ONE_COHORT, sale_delay=0, price=100, recurring_price=20, churn=0.1)))
    assert row(res.customers) == pytest.approx([10, 9, 8.1, 7.29, 6.561, 5.9049])
    assert row(res.revenue) == pytest.approx([1000, 180, 162, 145.8, 131.22, 118.098])


def test_shock_scales_demand_and_costs_for_its_duration():
    r = make(dict(ONE_COHORT, pool=600, sale_delay=0, price=100, fixed_costs=100, shock_prob=0.5,
                  shock_demand=0.5, shock_cost=2.0, shock_months=2))
    f = Futures.draw(r, 2, 0)
    f.u_shock[:] = 0.9                                      # no shock ...
    f.u_shock[:, 1] = 0.1                                   # ... except one starting in month 1
    res = simulate(r, r.default_plan(), f)
    assert row(res.sales) == pytest.approx([10, 5, 5, 10, 10, 10])
    assert row(res.costs) == pytest.approx([100, 200, 200, 100, 100, 100] )
    assert res.flags["shock_hit"].all()


def test_seasonality_multiplies_first_funnel_rate():
    season = [1.0] * 12
    season[2] = 2.0                                         # March
    r = make(dict(FUNNEL, reach="reach", pool=600, sale_delay=0), months=4,
             levers=[Lever("reach", 100, 0, 200, 50)])
    r.seasonality, r.start_month = season, 1                # month 0 = February
    assert row(run(r).sales) == pytest.approx([10, 20, 10, 10])


# ---------------------------------------------------------------- disaster on the path (R9)
def test_cash_below_zero_midway_is_a_disaster_even_if_the_end_is_fine():
    # cash 100, costs 60/month; the 10 sales (1000) are earned in month 1 but paid in month 2
    r = make({"start_cash": 100, "fixed_costs": 60, "price": 100, "payment_delay": 1, "sale_delay": 1,
              **{k: v for k, v in FUNNEL.items()}, "reach": "reach", "pool": 100},
             months=5, disaster=Disaster(None, 0.0))
    res = run(r)
    assert row(res.cash) == pytest.approx([40, -20, 920, 860, 800])
    assert res.disaster.all() and (res.disaster_month == 1).all()
    assert res.flags["ran_out_of_cash"].all()
    assert (res.cash[:, -1] > 0).all()                      # fine at the end, still a disaster


def test_loss_limit_midway_is_a_disaster_even_if_it_recovers():
    r = make({"start_cash": 100000, "fixed_costs": 100, "price": 3000, "sale_delay": 3, **FUNNEL,
              "reach": "reach", "pool": 100},
             months=6, disaster=Disaster(150.0, None))
    res = run(r)
    cum = np.cumsum(row(res.profit))
    assert cum.min() == pytest.approx(-300) and cum[-1] > 0
    assert res.disaster.all() and (res.disaster_month == 1).all()   # -200 < -150 first in month 1
    assert not res.flags["ran_out_of_cash"].any()


def test_no_disaster_when_limits_not_reached():
    r = make({"start_cash": 5000, "fixed_costs": 10, "price": 100, **FUNNEL, "reach": "reach", "pool": 100},
             disaster=Disaster(1000.0, 0.0))
    res = run(r)
    assert not res.disaster.any() and (res.disaster_month == -1).all()


def test_too_few_customers_flag():
    r = make({"fixed_costs": 100, "price": 10, **FUNNEL, "reach": "reach", "pool": 100})
    assert run(r).flags["too_few_customers"].all()          # revenue 100 < costs 600
    r2 = make({"fixed_costs": 1, "price": 1000, **FUNNEL, "reach": "reach", "pool": 100})
    assert not run(r2).flags["too_few_customers"].any()


# ---------------------------------------------------------------- reproducibility (R1, R2)
def hotel_like(months=12):
    return make(
        {"start_cash": 4000, "fixed_costs": 100, "price": "price", "unit_cost": 300, "cost_per_contact": 0.05,
         "reach": "reach", "pool": 9000, "rate_1": "r1", "rate_2": "r2", "rate_3": "r3",
         "sale_delay": "delay", "payment_delay": 1},
        months=months, mode="random", levers=[Lever("reach", 600, 0, 3000, 300)],
        inputs=[Input("price", Dist.from_range("lognormal", 1200, 1800, 0.8), unit="money"),
                Input("r1", Dist.from_range("beta", 0.001, 0.01, 0.8), unit="rate"),
                Input("r2", Dist.from_range("beta", 0.3, 0.8, 0.8), unit="rate"),
                Input("r3", Dist.from_range("beta", 0.1, 0.4, 0.8), unit="rate"),
                Input("delay", Dist.pert(1, 2, 3), unit="months")],
        win=Win("sales_count", 20), disaster=Disaster(2500, 0))


def same(a, b):
    for name in ("cash", "revenue", "costs", "sales", "customers", "profit", "contacts", "lost_sales",
                 "win", "win_month", "outcome", "disaster", "disaster_month"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name
    for k in FLAGS:
        assert np.array_equal(a.flags[k], b.flags[k]), k


def test_same_seed_and_plan_give_identical_output():
    r = hotel_like()
    plan = {"reach": 900.0}
    same(simulate(r, plan, Futures.draw(r, 800, seed=21)), simulate(r, plan, Futures.draw(r, 800, seed=21)))


def test_two_plans_see_identical_futures_and_the_same_plan_scores_identically():
    r = hotel_like()
    f = Futures.draw(r, 800, seed=3)
    before = f.copy()
    a = simulate(r, {"reach": 600.0}, f)
    b = simulate(r, {"reach": 900.0}, f)
    c = simulate(r, {"reach": 600.0}, f)                     # same plan again, after another plan ran
    for k, v in f.arrays().items():
        assert np.array_equal(v, before.arrays()[k]), f"simulate changed futures: {k}"
    same(a, c)
    assert not np.array_equal(a.sales, b.sales)


def test_more_reach_never_gives_fewer_sales_on_the_same_futures():
    """Common random numbers (R1): while the pool does not bind (600 * 12 <= 9000), the plan that
    reaches more people sees the same luck, so with inverse-CDF counts it gets at least as many
    deals in every single future."""
    r = hotel_like()
    f = Futures.draw(r, 1500, seed=8)
    low = simulate(r, {"reach": 300.0}, f).sales.sum(axis=1)
    high = simulate(r, {"reach": 600.0}, f).sales.sum(axis=1)
    assert (high >= low).all()


def test_world_source_never_draws_random_numbers():
    src = (ROOT / "engine" / "world.py").read_text(encoding="utf-8")
    assert not re.search(r"np\.random|default_rng|import random|from random|RandomState", src)


def test_futures_from_wrong_recipe_are_refused():
    a, b = hotel_like(12), hotel_like(6)
    with pytest.raises(ValueError):
        simulate(b, b.default_plan(), Futures.draw(a, 10, 0))
    with pytest.raises(ValueError):
        simulate(a, {"reach": 650.0}, Futures.draw(a, 10, 0))      # off the lever grid
    with pytest.raises(ValueError):
        simulate(a, {}, Futures.draw(a, 10, 0))


# ---------------------------------------------------------------- statistics
def test_simulated_mean_matches_analytic_expected_value_within_2_percent():
    """500 contacts a month for 12 months, pool never binds, deals arrive 2 months later.
    Cohorts 0..9 pay out inside the year: E[sales] = 10 * 500 * E[r1] E[r2] E[r3]
    (rates are independent, so the mean of the product is the product of the means)."""
    m1, m2, m3 = 0.02, 0.5, 0.25
    r = make(
        {"start_cash": 1000, "fixed_costs": 100, "price": "price", "unit_cost": "uc", "reach": "reach",
         "pool": 1_000_000, "rate_1": "r1", "rate_2": "r2", "rate_3": "r3", "sale_delay": 2,
         "payment_delay": 1},
        months=12, mode="random", levers=[Lever("reach", 500, 0, 1000, 100)],
        inputs=[Input("price", Dist.from_mean("lognormal", 1500, 0.2), unit="money"),
                Input("uc", Dist.from_mean("lognormal", 200, 0.3), unit="money"),
                Input("r1", Dist.from_mean("beta", m1, 0.3), unit="rate"),
                Input("r2", Dist.from_mean("beta", m2, 0.2), unit="rate"),
                Input("r3", Dist.from_mean("beta", m3, 0.2), unit="rate")])
    res = run(r, n=20_000, seed=7)
    e_sales = 10 * 500 * m1 * m2 * m3                                   # 12.5
    assert res.contacts.sum(axis=1).mean() == 6000
    assert res.sales.sum(axis=1).mean() == pytest.approx(e_sales, rel=0.02)
    assert res.customers[:, -1].mean() == pytest.approx(e_sales, rel=0.02)
    assert res.revenue.sum(axis=1).mean() == pytest.approx(1500 * e_sales, rel=0.02)
    assert res.costs.sum(axis=1).mean() == pytest.approx(12 * 100 + 200 * e_sales, rel=0.02)
    assert res.profit.sum(axis=1).mean() == pytest.approx(1500 * e_sales - 1200 - 200 * e_sales, rel=0.02)


def test_random_counts_average_to_expected_counts():
    """Same recipe in random mode and expected mode (with every rate fixed): the random total
    sales average n*p within 2%."""
    params = {"price": 100, "reach": "reach", "pool": 1_000_000, "rate_1": 0.05, "rate_2": 0.4,
              "rate_3": 0.5, "sale_delay": 1}
    lev = [Lever("reach", 1000, 0, 2000, 500)]
    exp = run(make(params, months=12, levers=lev), n=1)
    rnd = run(make(params, months=12, levers=lev, mode="random"), n=8000, seed=5)
    assert rnd.sales.sum(axis=1).mean() == pytest.approx(row(exp.sales).sum(), rel=0.02)
    assert row(exp.sales).sum() == pytest.approx(11 * 1000 * 0.05 * 0.4 * 0.5)
    assert rnd.sales.sum(axis=1).std() > 0                              # and it really is random


def test_churn_random_mean_matches_analytic():
    # 100 customers at start, 5% monthly churn, no new sales: E[customers_t] = 100 * 0.95^(t+1)
    r = make({"start_customers": 100, "churn": 0.05, "recurring_price": 10}, months=12, mode="random",
             levers=[Lever("dummy", 0, 0, 1, 1)])
    res = run(r, n=10_000, seed=9)
    expect = 100 * 0.95 ** np.arange(1, 13)
    assert res.customers.mean(axis=0) == pytest.approx(expect, rel=0.02)


# ---------------------------------------------------------------- bounds
def test_nothing_negative_and_rates_stay_in_unit_interval():
    r = hotel_like()
    f = Futures.draw(r, 3000, seed=13)
    for name, arr in f.inputs.items():
        assert np.isfinite(arr).all() and arr.min() >= 0, name
        if name in ("r1", "r2", "r3"):
            assert arr.max() <= 1
    res = simulate(r, r.default_plan(), f)
    for name in ("revenue", "costs", "sales", "customers", "contacts", "lost_sales"):
        assert getattr(res, name).min() >= 0, name
    assert np.isfinite(res.cash).all() and np.isfinite(res.profit).all()
    assert set(res.flags) == set(FLAGS)
    assert all(v.shape == (3000,) and v.dtype == bool for v in res.flags.values())


def test_recipe_refuses_a_rate_that_can_leave_zero_to_one():
    with pytest.raises(ValueError):
        make({"reach": "reach", "pool": 10, "rate_1": "bad"},
             inputs=[Input("bad", Dist.from_range("lognormal", 0.01, 0.5, 0.8))])
    with pytest.raises(ValueError):
        make({"reach": "reach", "pool": 10, "rate_1": 1.5})
    with pytest.raises(ValueError):
        make({"price": -5})
    with pytest.raises(ValueError):
        make({"reach": "reach", "rate_1": 0.1})          # no finite pool (R6)
