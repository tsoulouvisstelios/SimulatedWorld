"""Shared recipes for the search tests."""

import pytest

from engine.distributions import Dist
from engine.recipe import Disaster, Input, Lever, Recipe, Win


def search_recipe(n_months=6, levers=None, disaster=None, win=None) -> Recipe:
    """Cheap recipe with an interior optimum: more emails help until capacity or cash bites,
    hired people and owner hours add capacity, cash runs out if volume ramps too fast."""
    return Recipe(
        name="search test", n_months=n_months,
        inputs=[
            Input("rate", Dist.beta(4, 96), unit="rate"),            # about 4%
            Input("close", Dist.beta(8, 12), unit="rate"),           # about 40%
            Input("build", Dist.lognormal(4.0, 0.2), unit="money"),
        ],
        levers=levers or [
            Lever("emails", 600, 0, 3600, 300),                      # 13
            Lever("people", 0, 0, 3, 1),                             # 4
            Lever("hours", 30, 10, 130, 10),                         # 13
        ],
        params={"start_cash": 2500, "fixed_costs": 150, "price": 1200, "unit_cost": "build",
                "cost_per_contact": 1.0, "reach": "emails", "pool": 20000,
                "rate_1": "rate", "rate_2": "close", "rate_3": 0.5, "sale_delay": 1,
                "payment_delay": 1, "owner_hours": "hours", "n_people": "people",
                "hours_per_person": 40, "pay": 700, "unavailable_prob": 0.1,
                "hours_per_sale": 10},
        win=win or Win("sales_count", 25),
        disaster=disaster or Disaster(loss_limit=3500, cash_below=0.0),
    ).validate()


@pytest.fixture
def recipe():
    return search_recipe()


def big_levers():
    """3,380 plans (> 3,000), so the Explorer must anneal.  `idle` changes nothing."""
    return [
        Lever("emails", 600, 0, 3600, 300),
        Lever("people", 0, 0, 3, 1),
        Lever("hours", 30, 10, 130, 10),
        Lever("idle", 0, 0, 4, 1),
    ]
