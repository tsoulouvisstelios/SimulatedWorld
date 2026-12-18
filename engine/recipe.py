"""Recipe, Input, Lever, Win, Disaster dataclasses with JSON conversion.

A Recipe describes one decision.  It never holds random numbers or results.

`params` wires the business template (brief section 5) to the recipe.  Each
entry maps a template parameter name (see PARAMS) to either a plain number or
the NAME of an Input (uncertain, drawn once per future) or a Lever (set by the
plan).  Template blocks switch on by which parameters are present:

  money      start_cash setup_cost fixed_costs price unit_cost cost_per_contact
             payment_delay
  customers  reach pool rate_1 [rate_2 [rate_3]] sale_delay start_customers
             recurring_price churn
  people     owner_hours n_people hours_per_person pay unavailable_prob
             hours_per_sale            (capacity is on when hours_per_sale is set)
  stock      stock_order stock_unit_cost min_order lead_time spoilage
             start_stock units_per_sale (stock is on when stock_order is set)
  risks      shock_prob shock_demand shock_cost shock_months (plus seasonality)
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .distributions import Dist

SCHEMA_VERSION = 1

# name -> (kind, default).  kind: rate is 0..1, every other kind is >= 0.
PARAMS: dict[str, tuple[str, float]] = {
    "start_cash": ("money", 0.0),
    "setup_cost": ("money", 0.0),
    "fixed_costs": ("money", 0.0),
    "price": ("money", 0.0),
    "unit_cost": ("money", 0.0),
    "cost_per_contact": ("money", 0.0),
    "payment_delay": ("months", 0.0),
    "reach": ("count", 0.0),
    "pool": ("count", 0.0),
    "rate_1": ("rate", 0.0),
    "rate_2": ("rate", 0.0),
    "rate_3": ("rate", 0.0),
    "sale_delay": ("months", 0.0),
    "start_customers": ("count", 0.0),
    "recurring_price": ("money", 0.0),
    "churn": ("rate", 0.0),
    "owner_hours": ("hours", 0.0),
    "n_people": ("count", 0.0),
    "hours_per_person": ("hours", 0.0),
    "pay": ("money", 0.0),
    "unavailable_prob": ("rate", 0.0),
    "hours_per_sale": ("hours", 0.0),
    "stock_order": ("count", 0.0),
    "stock_unit_cost": ("money", 0.0),
    "min_order": ("count", 0.0),
    "lead_time": ("months", 0.0),
    "spoilage": ("rate", 0.0),
    "start_stock": ("count", 0.0),
    "units_per_sale": ("count", 1.0),
    "shock_prob": ("rate", 0.0),
    "shock_demand": ("factor", 1.0),
    "shock_cost": ("factor", 1.0),
    "shock_months": ("months", 1.0),
}
UNITS = ("rate", "money", "count", "months", "hours", "factor", "other")
WIN_METRICS = ("monthly_profit", "total_profit", "sales_count", "customers", "cash")
COUNT_MODES = ("random", "expected")
MAX_MONTHS = 60


def _bounds(kind: str) -> tuple[float, float]:
    return (0.0, 1.0) if kind == "rate" else (0.0, math.inf)


@dataclass
class Input:
    """An uncertain number.  Drawn once per future from `dist`."""
    name: str
    dist: Dist
    is_guess: bool = False
    source: str = ""
    unit: str = "other"
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "dist": self.dist.to_dict(), "is_guess": self.is_guess,
                "source": self.source, "unit": self.unit, "description": self.description}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Input":
        return cls(d["name"], Dist.from_dict(d["dist"]), bool(d.get("is_guess", False)),
                   d.get("source", ""), d.get("unit", "other"), d.get("description", ""))


@dataclass
class Lever:
    """Something the owner can change.  Plans are points on its grid (R12)."""
    name: str
    current: float
    min: float = 0.0
    max: float = 0.0
    step: float = 1.0
    options: list[float] | None = None
    description: str = ""

    def __post_init__(self):
        if self.options is not None:
            self.options = [float(x) for x in self.options]
            if not self.options:
                raise ValueError(f"lever {self.name}: options is empty")
            self.min, self.max = min(self.options), max(self.options)
        else:
            if self.step <= 0:
                raise ValueError(f"lever {self.name}: step must be > 0")
            if self.max < self.min:
                raise ValueError(f"lever {self.name}: max < min")
        if not self.contains(self.current):
            raise ValueError(f"lever {self.name}: current {self.current} is not on its grid")

    def contains(self, v: float) -> bool:
        if self.options is not None:
            return any(abs(v - o) < 1e-9 for o in self.options)
        if v < self.min - 1e-9 or v > self.max + 1e-9:
            return False
        k = (v - self.min) / self.step
        return abs(k - round(k)) < 1e-6

    def values(self) -> list[float]:
        if self.options is not None:
            return list(self.options)
        n = int(math.floor((self.max - self.min) / self.step + 1e-9)) + 1
        return [round(self.min + i * self.step, 10) for i in range(n)]

    def to_dict(self) -> dict[str, Any]:
        d = {"name": self.name, "current": self.current, "description": self.description}
        if self.options is not None:
            d["options"] = list(self.options)
        else:
            d.update(min=self.min, max=self.max, step=self.step)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Lever":
        if "options" in d and d["options"] is not None:
            return cls(d["name"], d["current"], options=d["options"],
                       description=d.get("description", ""))
        return cls(d["name"], d["current"], d["min"], d["max"], d["step"],
                   description=d.get("description", ""))


@dataclass
class Win:
    """metric reaches target by month `by_month` (1-based, default the horizon).

    monthly_profit uses a rolling average over `window` months (R9); the other
    metrics are checked month by month as they stand.
    """
    metric: str
    target: float
    by_month: int | None = None
    window: int = 3

    def to_dict(self) -> dict[str, Any]:
        return {"metric": self.metric, "target": self.target,
                "by_month": self.by_month, "window": self.window}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Win":
        return cls(d["metric"], d["target"], d.get("by_month"), d.get("window", 3))


@dataclass
class Disaster:
    """Disaster at ANY month: cumulative loss above loss_limit, or cash below cash_below."""
    loss_limit: float | None = None
    cash_below: float | None = 0.0
    is_guess: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"loss_limit": self.loss_limit, "cash_below": self.cash_below,
                "is_guess": self.is_guess}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Disaster":
        return cls(d.get("loss_limit"), d.get("cash_below", 0.0), bool(d.get("is_guess", False)))


@dataclass(kw_only=True)
class Recipe:
    name: str
    n_months: int = 12
    inputs: list[Input] = field(default_factory=list)
    levers: list[Lever] = field(default_factory=list)
    params: dict[str, float | str] = field(default_factory=dict)
    win: Win
    disaster: Disaster
    description: str = ""
    start_month: int = 0                      # calendar month of month 0, 0 = January
    seasonality: list[float] | None = None    # 12 multipliers on the first funnel rate
    count_mode: str = "random"                # "expected": counts = n*p, for hand calculations

    # ---- lookups ------------------------------------------------------
    def input_names(self) -> tuple[str, ...]:
        return tuple(sorted(i.name for i in self.inputs))

    def input(self, name: str) -> Input:
        for i in self.inputs:
            if i.name == name:
                return i
        raise KeyError(name)

    def lever(self, name: str) -> Lever:
        for lv in self.levers:
            if lv.name == name:
                return lv
        raise KeyError(name)

    def default_plan(self) -> dict[str, float]:
        """'Doing nothing': every lever at its current value (R12)."""
        return {lv.name: float(lv.current) for lv in self.levers}

    def check_plan(self, plan: dict[str, float]) -> None:
        names = {lv.name for lv in self.levers}
        if set(plan) != names:
            raise ValueError(f"plan must set exactly the levers {sorted(names)}, got {sorted(plan)}")
        for lv in self.levers:
            if not lv.contains(plan[lv.name]):
                raise ValueError(f"plan value {plan[lv.name]} is not on the grid of lever {lv.name}")

    # ---- validation ---------------------------------------------------
    def validate(self) -> "Recipe":
        if not 1 <= self.n_months <= MAX_MONTHS:
            raise ValueError(f"n_months must be 1..{MAX_MONTHS}")
        if not 0 <= self.start_month <= 11:
            raise ValueError("start_month must be 0..11")
        if self.count_mode not in COUNT_MODES:
            raise ValueError(f"count_mode must be one of {COUNT_MODES}")
        if self.seasonality is not None:
            if len(self.seasonality) != 12 or min(self.seasonality) < 0:
                raise ValueError("seasonality needs 12 values, each >= 0")
        names = [i.name for i in self.inputs] + [lv.name for lv in self.levers]
        if len(set(names)) != len(names):
            raise ValueError("input and lever names must be unique")
        for i in self.inputs:
            if i.unit not in UNITS:
                raise ValueError(f"input {i.name}: unknown unit {i.unit!r}")
            if i.unit not in ("other",):
                lo, hi = _bounds(i.unit)
                s_lo, s_hi = i.dist.support()
                if s_lo < lo or s_hi > hi:
                    raise ValueError(f"input {i.name}: values can leave the range {lo}..{hi} of {i.unit}")

        p = self.params
        for key, ref in p.items():
            if key not in PARAMS:
                raise ValueError(f"unknown template parameter {key!r}")
            lo, hi = _bounds(PARAMS[key][0])
            if isinstance(ref, str):
                if ref in {i.name for i in self.inputs}:
                    s_lo, s_hi = self.input(ref).dist.support()
                elif ref in {lv.name for lv in self.levers}:
                    s_lo, s_hi = self.lever(ref).min, self.lever(ref).max
                else:
                    raise ValueError(f"param {key}: {ref!r} is neither an input nor a lever")
            else:
                s_lo = s_hi = float(ref)
            if s_lo < lo or s_hi > hi:
                raise ValueError(f"param {key}: values can leave the range {lo}..{hi}")
        if "reach" in p:
            for need in ("pool", "rate_1"):
                if need not in p:
                    raise ValueError(f"reach needs {need} (finite pool, R6)")
        steps = [k for k in ("rate_1", "rate_2", "rate_3") if k in p]
        if steps != ["rate_1", "rate_2", "rate_3"][:len(steps)]:
            raise ValueError("funnel rates must be rate_1, then rate_2, then rate_3 with no gaps")
        if steps and "reach" not in p:
            raise ValueError("funnel rates need reach")
        if "hours_per_sale" in p and not ("owner_hours" in p or "n_people" in p):
            raise ValueError("capacity needs owner_hours or n_people")
        if "hours_per_sale" in p and not isinstance(p["hours_per_sale"], str) and p["hours_per_sale"] <= 0:
            raise ValueError("hours_per_sale must be > 0")
        if "stock_order" in p and "stock_unit_cost" not in p:
            raise ValueError("stock needs stock_unit_cost")

        w = self.win
        if w.metric not in WIN_METRICS:
            raise ValueError(f"win metric must be one of {WIN_METRICS}")
        by = w.by_month or self.n_months
        if not 1 <= by <= self.n_months:
            raise ValueError("win by_month must be within the horizon")
        if w.metric == "monthly_profit" and (w.window < 1 or by < w.window):
            raise ValueError("monthly_profit needs by_month >= window")
        return self

    # ---- json ---------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_VERSION, "name": self.name, "description": self.description,
            "n_months": self.n_months, "start_month": self.start_month,
            "seasonality": self.seasonality, "count_mode": self.count_mode,
            "inputs": [i.to_dict() for i in self.inputs],
            "levers": [lv.to_dict() for lv in self.levers],
            "params": dict(self.params),
            "win": self.win.to_dict(), "disaster": self.disaster.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Recipe":
        if d.get("schema", SCHEMA_VERSION) != SCHEMA_VERSION:
            raise ValueError(f"unsupported recipe schema {d.get('schema')}")
        return cls(
            name=d["name"], description=d.get("description", ""),
            n_months=d.get("n_months", 12), start_month=d.get("start_month", 0),
            seasonality=d.get("seasonality"), count_mode=d.get("count_mode", "random"),
            inputs=[Input.from_dict(x) for x in d.get("inputs", [])],
            levers=[Lever.from_dict(x) for x in d.get("levers", [])],
            params=dict(d.get("params", {})),
            win=Win.from_dict(d["win"]), disaster=Disaster.from_dict(d["disaster"]),
        ).validate()

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> "Recipe":
        return cls.from_dict(json.loads(text))

    def save(self, path: str | os.PathLike) -> None:
        """Write utf-8 JSON to a temp file, then replace (OneDrive safe, risk 17)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(self.to_json())
                fh.write("\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()

    @classmethod
    def load(cls, path: str | os.PathLike) -> "Recipe":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_json(fh.read())
