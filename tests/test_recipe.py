"""Recipe JSON round trip, atomic utf-8 save, validation, and the hotel test case."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from engine.distributions import Dist
from engine.futures import Futures
from engine.recipe import Disaster, Input, Lever, Recipe, Win
from engine.world import simulate

HOTEL = Path(__file__).resolve().parent.parent / "data" / "recipes" / "hotel_outreach.json"


def small():
    return Recipe(
        name="Café € test", n_months=6,
        inputs=[Input("price", Dist.from_range("lognormal", 100, 200, 0.8), True, "guess €150", "money")],
        levers=[Lever("reach", 100, 0, 300, 100), Lever("mode", 2, options=[1, 2, 5])],
        params={"price": "price", "reach": "reach", "pool": 1000, "rate_1": 0.1},
        win=Win("sales_count", 5), disaster=Disaster(100.0),
    )


def test_json_round_trip_and_utf8_euro(tmp_path):
    r = small()
    path = tmp_path / "sub" / "r.json"
    r.save(path)
    raw = path.read_bytes()
    assert "€".encode("utf-8") in raw and b"\\u20ac" not in raw     # real utf-8, not escaped
    back = Recipe.load(path)
    assert back == r
    assert json.loads(raw.decode("utf-8"))["name"] == "Café € test"


def test_save_is_atomic_and_leaves_no_temp_file(tmp_path):
    r = small()
    path = tmp_path / "r.json"
    r.save(path)
    r.name = "second"
    r.save(path)
    assert Recipe.load(path).name == "second"
    assert [p.name for p in tmp_path.iterdir()] == ["r.json"]


def test_failed_write_keeps_the_old_file(tmp_path, monkeypatch):
    r = small()
    path = tmp_path / "r.json"
    r.save(path)
    old = path.read_bytes()
    monkeypatch.setattr(Recipe, "to_json", lambda self: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        r.save(path)
    assert path.read_bytes() == old
    assert [p.name for p in tmp_path.iterdir()] == ["r.json"]


def test_lever_grid():
    lv = Lever("x", 300, 0, 900, 300)
    assert lv.values() == [0, 300, 600, 900]
    assert lv.contains(600) and not lv.contains(450) and not lv.contains(1200)
    assert Lever("o", 2, options=[1, 2, 5]).values() == [1, 2, 5]
    with pytest.raises(ValueError):
        Lever("bad", 450, 0, 900, 300)                   # current not on grid
    with pytest.raises(ValueError):
        Lever("bad", 0, 0, 10, 0)


def test_default_plan_is_everything_at_current():
    assert small().default_plan() == {"reach": 100.0, "mode": 2.0}


@pytest.mark.parametrize("change", [
    lambda r: r.params.update(nonsense=1),
    lambda r: r.params.update(price="ghost"),
    lambda r: setattr(r, "n_months", 61),
    lambda r: setattr(r, "win", Win("magic", 1)),
    lambda r: r.params.update(rate_3=0.5),               # gap: rate_2 missing
    lambda r: r.inputs.append(Input("price", Dist.fixed(1))),   # duplicate name
    lambda r: r.params.update(hours_per_sale=5),         # capacity without people
    lambda r: r.params.update(stock_order=5),            # stock without a unit cost
])
def test_invalid_recipes_are_refused(change):
    r = small()
    change(r)
    with pytest.raises(ValueError):
        r.validate()


def test_hotel_recipe_loads_and_every_unknown_is_a_marked_guess():
    r = Recipe.load(HOTEL)
    assert r.n_months == 12 and r.win.metric == "sales_count" and r.win.target == 20
    known = {i.name for i in r.inputs if not i.is_guess}
    assert known == {"contacts_left", "price"}
    assert r.input("contacts_left").dist.params["value"] == 9000      # 9,600 minus the 600 already sent
    assert r.input("price").dist.mean() == pytest.approx(1500, rel=0.02)
    assert r.disaster.is_guess
    assert "€" in r.input("price").source or "EUR" in r.input("price").source
    assert Recipe.from_json(r.to_json()) == r


def test_hotel_recipe_runs_and_stays_in_bounds():
    r = Recipe.load(HOTEL)
    f = Futures.draw(r, 1000, seed=1)
    for lv_values in ({"emails_per_month": 0.0, "freelancers": 0.0},
                      r.default_plan(),
                      {"emails_per_month": 3000.0, "freelancers": 2.0}):
        res = simulate(r, lv_values, f)
        assert res.cash.shape == (1000, 12)
        assert res.contacts.sum(axis=1).max() <= 9000
        assert min(res.sales.min(), res.revenue.min(), res.costs.min(), res.customers.min()) >= 0
        assert np.isfinite(res.cash).all()
    # doing nothing sells nothing and just burns the monthly tool cost: no sales, no win
    none = simulate(r, {"emails_per_month": 0.0, "freelancers": 0.0}, f)
    assert none.sales.sum() == 0 and not none.win.any() and none.flags["too_few_customers"].all()
    # contacting the whole list every month still runs out of people (R6)
    big = simulate(r, {"emails_per_month": 3000.0, "freelancers": 0.0}, f)
    assert (big.contacts.sum(axis=1) == 9000).all()
    # all deals arrive in a burst, the owner alone (about 1 website a month) cannot build them all:
    # sales are lost to capacity, and hiring two freelancers wins them back
    base = simulate(r, r.default_plan(), f)
    assert big.flags["hit_capacity"].mean() > base.flags["hit_capacity"].mean()
    assert big.lost_sales.sum() > base.lost_sales.sum()
    hired = simulate(r, {"emails_per_month": 3000.0, "freelancers": 2.0}, f)
    assert hired.sales.sum(axis=1).mean() > big.sales.sum(axis=1).mean()
    assert hired.sales.sum(axis=1).mean() > base.sales.sum(axis=1).mean()


def test_months_can_be_changed_for_a_longer_horizon():
    r = dataclasses.replace(Recipe.load(HOTEL), n_months=60)
    res = simulate(r, r.default_plan(), Futures.draw(r, 200, seed=1))
    assert res.cash.shape == (200, 60)
