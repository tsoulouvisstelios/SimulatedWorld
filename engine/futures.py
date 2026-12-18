"""Pre-drawn random numbers (the futures) built once from a seed.

R1: everything random is drawn here, once, and its shape depends only on the
recipe (futures, months, number of inputs), never on the plan.  The world
only reads these arrays.
R2: one explicit seeded generator, drawn in a fixed order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .recipe import Recipe

N_FUNNEL = 3


@dataclass
class Futures:
    seed: int
    n: int
    n_months: int
    input_names: tuple[str, ...]
    u_inputs: np.ndarray    # (n, n_inputs)  uniforms behind the per-future input values
    inputs: dict            # name -> (n,)   this future's value of each uncertain input
    u_funnel: np.ndarray    # (n, months, 3) uniforms for the funnel step counts
    u_churn: np.ndarray     # (n, months)
    u_people: np.ndarray    # (n, months)
    u_shock: np.ndarray     # (n, months)

    @classmethod
    def draw(cls, recipe: Recipe, n: int = 1000, seed: int = 0) -> "Futures":
        recipe.validate()
        if n < 1:
            raise ValueError("n must be >= 1")
        m = recipe.n_months
        names = recipe.input_names()
        rng = np.random.default_rng(seed)
        u_inputs = rng.random((n, len(names)))
        u_funnel = rng.random((n, m, N_FUNNEL))
        u_churn = rng.random((n, m))
        u_people = rng.random((n, m))
        u_shock = rng.random((n, m))
        inputs = {name: recipe.input(name).dist.ppf(u_inputs[:, k]) for k, name in enumerate(names)}
        return cls(seed, n, m, names, u_inputs, inputs, u_funnel, u_churn, u_people, u_shock)

    def arrays(self) -> dict[str, np.ndarray]:
        out = {"u_inputs": self.u_inputs, "u_funnel": self.u_funnel, "u_churn": self.u_churn,
               "u_people": self.u_people, "u_shock": self.u_shock}
        out.update({f"input:{k}": v for k, v in self.inputs.items()})
        return out

    def copy(self) -> "Futures":
        return Futures(self.seed, self.n, self.n_months, self.input_names,
                       self.u_inputs.copy(), {k: v.copy() for k, v in self.inputs.items()},
                       self.u_funnel.copy(), self.u_churn.copy(),
                       self.u_people.copy(), self.u_shock.copy())
