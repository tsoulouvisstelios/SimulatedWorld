"""Futures: pre-drawn, seeded, shapes depend on the recipe only (R1, R2)."""

import dataclasses

import numpy as np

from engine.distributions import Dist
from engine.futures import Futures
from engine.recipe import Disaster, Input, Lever, Recipe, Win


def make(levers=None, n_months=6, price_dist=None):
    return Recipe(
        name="t", n_months=n_months,
        inputs=[Input("price", price_dist or Dist.from_range("lognormal", 900, 1800, 0.8), unit="money"),
                Input("rate", Dist.from_range("beta", 0.01, 0.05, 0.8), unit="rate")],
        levers=levers or [Lever("reach", 100, 0, 400, 100)],
        params={"price": "price", "reach": "reach", "pool": 5000, "rate_1": "rate"},
        win=Win("total_profit", 100), disaster=Disaster(500))


def test_same_seed_same_futures():
    a, b = Futures.draw(make(), 500, seed=11), Futures.draw(make(), 500, seed=11)
    for k, v in a.arrays().items():
        assert np.array_equal(v, b.arrays()[k]), k


def test_different_seed_different_futures():
    a, b = Futures.draw(make(), 500, seed=1), Futures.draw(make(), 500, seed=2)
    assert not np.array_equal(a.u_funnel, b.u_funnel)
    assert not np.array_equal(a.inputs["price"], b.inputs["price"])


def test_shapes_depend_on_recipe_only_not_on_levers_or_plan():
    plain = Futures.draw(make(), 300, seed=3)
    other_levers = Futures.draw(make(levers=[Lever("reach", 0, 0, 5000, 1)]), 300, seed=3)
    assert {k: v.shape for k, v in plain.arrays().items()} == \
           {k: v.shape for k, v in other_levers.arrays().items()}
    # lever grid (and so any plan) leaves every random number untouched
    for k, v in plain.arrays().items():
        assert np.array_equal(v, other_levers.arrays()[k]), k
    assert plain.u_funnel.shape == (300, 6, 3)
    assert plain.u_churn.shape == (300, 6)
    assert plain.inputs["price"].shape == (300,)


def test_changing_a_distribution_keeps_the_uniforms_common():
    a = Futures.draw(make(), 400, seed=5)
    b = Futures.draw(make(price_dist=Dist.from_range("lognormal", 300, 3000, 0.8)), 400, seed=5)
    assert np.array_equal(a.u_inputs, b.u_inputs) and np.array_equal(a.u_funnel, b.u_funnel)
    # same luck, so the two price draws are rank-identical
    assert np.array_equal(np.argsort(a.inputs["price"]), np.argsort(b.inputs["price"]))


def test_uniforms_are_in_unit_interval_and_inputs_in_bounds():
    f = Futures.draw(make(), 2000, seed=9)
    for name in ("u_funnel", "u_churn", "u_people", "u_shock", "u_inputs"):
        arr = getattr(f, name)
        assert arr.min() >= 0.0 and arr.max() < 1.0
    assert f.inputs["rate"].min() > 0 and f.inputs["rate"].max() < 1
    assert f.inputs["price"].min() > 0


def test_months_change_shape_but_not_first_inputs():
    a, b = Futures.draw(make(n_months=6), 100, seed=4), Futures.draw(make(n_months=12), 100, seed=4)
    assert b.u_funnel.shape == (100, 12, 3)
    assert np.array_equal(a.u_inputs, b.u_inputs)


def test_copy_is_independent():
    a = Futures.draw(make(), 50, seed=1)
    b = a.copy()
    b.u_funnel[:] = 0
    assert a.u_funnel.max() > 0
    assert dataclasses.is_dataclass(a)
