"""Month-by-month business simulation, vectorised over futures.

simulate(recipe, plan, futures) reads the pre-drawn Futures and nothing else
that is chancy (R1).  Arrays have shape (futures, months) (R5); the only Python
loop is over months.

Order of events inside month t (the order matters for the delay tests, R7):
  1  shock check          a shock lasts `shock_months` months, scaling demand and costs
  2  reach                contacts = min(reach, pool left); the pool is used up (R6)
  3  funnel               reached -> rate_1 -> rate_2 -> rate_3 = deals; the deals of this
                          month's contacts become sales in month t + sale_delay
  4  stock                the order placed now arrives in month t + lead_time (0 = now)
  5  capacity             people left after random drop-outs; hours / hours_per_sale
  6  sales                min(deals due now, capacity, stock); the rest are lost
  7  customers            last month's customers, minus churn, plus new sales
  8  revenue              price * sales (accrual) + recurring_price * returning customers;
                          cash arrives payment_delay months later
  9  costs, cash          paid in the month they happen; setup cost in month 0

Cash may go below zero; the run goes on and the path is judged afterwards (R9).
Lost sales are lost, not queued.  A shock scales demand (first funnel rate) and
costs (fixed, delivery, stock purchases); people pay and contact cost are not scaled.
count_mode "expected" replaces every binomial count by n*p for hand calculations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .distributions import binom_ppf
from .futures import Futures
from .recipe import PARAMS, Recipe

FLAGS = ("ran_out_of_cash", "too_few_customers", "hit_capacity",
         "person_dropped_out", "stock_out", "shock_hit")


@dataclass
class SimResult:
    cash: np.ndarray          # (F, M) cash at the end of each month
    revenue: np.ndarray       # (F, M) earned in the month (before payment delay)
    costs: np.ndarray         # (F, M)
    sales: np.ndarray         # (F, M) new sales (customers won)
    customers: np.ndarray     # (F, M) customers at the end of the month
    profit: np.ndarray        # (F, M) revenue - costs
    contacts: np.ndarray      # (F, M) people reached
    lost_sales: np.ndarray    # (F, M) deals lost to capacity or empty stock
    stock: np.ndarray         # (F, M) units in stock at the end of the month
    flags: dict               # name -> (F,) bool   (R8)
    win: np.ndarray           # (F,) bool
    win_month: np.ndarray     # (F,) first month index (0-based) the target was reached, -1
    outcome: np.ndarray       # (F,) best value of the win metric by the deadline
    disaster: np.ndarray      # (F,) bool, checked on the whole path
    disaster_month: np.ndarray  # (F,) first month index of disaster, -1


def _resolve(recipe: Recipe, plan: dict, futures: Futures) -> dict:
    out = {}
    for key, ref in recipe.params.items():
        if isinstance(ref, str):
            out[key] = float(plan[ref]) if ref in plan else futures.inputs[ref]
        else:
            out[key] = float(ref)
    return out


def _months(x, F: int) -> np.ndarray:
    """Whole-month delays, one per future."""
    return np.broadcast_to(np.maximum(np.rint(x), 0).astype(np.int64), (F,))


def _win_path(metric: str, window: int, profit, cash, sales, customers) -> np.ndarray:
    F, M = profit.shape
    if metric == "monthly_profit":
        path = np.full((F, M), -np.inf)
        if M >= window:
            cs = np.cumsum(profit, axis=1)
            lagged = np.concatenate([np.zeros((F, 1)), cs[:, :M - window]], axis=1)
            path[:, window - 1:] = (cs[:, window - 1:] - lagged) / window
        return path
    if metric == "total_profit":
        return np.cumsum(profit, axis=1)
    if metric == "sales_count":
        return np.cumsum(sales, axis=1)
    if metric == "customers":
        return customers
    return cash


def _first_true(hit: np.ndarray):
    any_hit = hit.any(axis=1)
    return any_hit, np.where(any_hit, hit.argmax(axis=1), -1)


def simulate(recipe: Recipe, plan: dict, futures: Futures) -> SimResult:
    F, M = futures.n, recipe.n_months
    if futures.n_months != M or tuple(futures.input_names) != recipe.input_names():
        raise ValueError("futures were drawn for a different recipe shape")
    recipe.check_plan(plan)

    P = _resolve(recipe, plan, futures)
    expected = recipe.count_mode == "expected"

    def g(name):
        return P[name] if name in P else PARAMS[name][1]

    def count(u, n, p):
        p = np.clip(p, 0.0, 1.0)
        return n * p if expected else binom_ppf(u, n, p)

    rows = np.arange(F)
    has_reach = "reach" in P
    has_cap = "hours_per_sale" in P
    has_stock = "stock_order" in P
    has_shock = "shock_prob" in P
    has_churn = "churn" in P
    rates = [P[k] for k in ("rate_1", "rate_2", "rate_3") if k in P]

    sale_delay = _months(g("sale_delay"), F)
    pay_delay = _months(g("payment_delay"), F)
    lead = _months(g("lead_time"), F)
    season = np.asarray(recipe.seasonality if recipe.seasonality is not None else [1.0] * 12)

    price, unit_cost = g("price"), g("unit_cost")
    fixed, contact_cost = g("fixed_costs"), g("cost_per_contact")
    rec_price, churn = g("recurring_price"), g("churn")
    n_people, pay = g("n_people"), g("pay")
    ups = np.maximum(g("units_per_sale"), 1e-9)
    spoil = g("spoilage")
    hired_pay = n_people * pay
    if not expected:
        n_people = np.rint(n_people)

    pool_left = np.floor(np.broadcast_to(g("pool"), (F,))).astype(float)
    cash_now = np.broadcast_to(np.asarray(g("start_cash"), dtype=float), (F,)).copy()
    stock_now = np.broadcast_to(np.asarray(g("start_stock"), dtype=float), (F,)).copy()
    active = np.broadcast_to(np.asarray(g("start_customers"), dtype=float), (F,)).copy()
    if not expected:
        active = np.rint(active)
    shock_left = np.zeros(F)

    pending = np.zeros((F, M + 1))    # deals due per month; last column catches "after horizon"
    receipts = np.zeros((F, M + 1))
    arrivals = np.zeros((F, M + 1))

    cash = np.empty((F, M)); revenue = np.empty((F, M)); costs = np.empty((F, M))
    sales_a = np.empty((F, M)); customers = np.empty((F, M)); contacts_a = np.zeros((F, M))
    lost_a = np.zeros((F, M)); stock_a = np.zeros((F, M))
    f_cap = np.zeros(F, bool); f_drop = np.zeros(F, bool)
    f_stock = np.zeros(F, bool); f_shock = np.zeros(F, bool)

    for t in range(M):
        # 1 shocks
        dmult = cmult = 1.0
        if has_shock:
            hit = futures.u_shock[:, t] < g("shock_prob")
            shock_left = np.where(hit, g("shock_months"), shock_left)
            on = shock_left > 0
            shock_left = np.maximum(shock_left - 1.0, 0.0)
            dmult = np.where(on, g("shock_demand"), 1.0)
            cmult = np.where(on, g("shock_cost"), 1.0)
            f_shock |= hit

        # 2 reach and 3 funnel
        contacts = 0.0
        if has_reach:
            contacts = np.maximum(np.floor(np.minimum(g("reach"), pool_left)), 0.0)
            pool_left = pool_left - contacts
            contacts_a[:, t] = contacts
            cur = count(futures.u_funnel[:, t, 0], contacts,
                        rates[0] * season[(recipe.start_month + t) % 12] * dmult)
            for k in range(1, len(rates)):
                cur = count(futures.u_funnel[:, t, k], cur, rates[k])
            pending[rows, np.minimum(t + sale_delay, M)] += cur

        # 4 stock
        order_cost = 0.0
        if has_stock:
            q = np.asarray(g("stock_order"), dtype=float)
            q = np.where(q > 0, np.maximum(q, g("min_order")), 0.0)
            order_cost = q * g("stock_unit_cost") * cmult
            arrivals[rows, np.minimum(t + lead, M)] += q
            stock_now = stock_now + arrivals[:, t]

        # 5 capacity, 6 sales
        demand = pending[:, t]
        sold = demand
        if has_cap:
            unavail = count(futures.u_people[:, t], n_people, g("unavailable_prob"))
            hours = g("owner_hours") + (n_people - unavail) * g("hours_per_person")
            cap = np.floor(hours / np.maximum(g("hours_per_sale"), 1e-9) + 1e-9)
            f_cap |= demand > cap
            f_drop |= unavail > 0
            sold = np.minimum(sold, cap)
        if has_stock:
            units = np.floor(stock_now / ups + 1e-9)
            f_stock |= sold > units
            sold = np.minimum(sold, units)
        lost_a[:, t] = demand - sold
        sales_a[:, t] = sold

        # 7 customers
        stayed = active
        if has_churn:
            stayed = active - count(futures.u_churn[:, t], active, churn)
        active = stayed + sold
        customers[:, t] = active
        if has_stock:
            stock_now = np.maximum(stock_now - sold * ups, 0.0) * (1.0 - spoil)
            stock_a[:, t] = stock_now

        # 8 revenue and 9 costs, cash
        rev = price * sold + rec_price * stayed
        revenue[:, t] = rev
        receipts[rows, np.minimum(t + pay_delay, M)] += rev
        cost = fixed * cmult + hired_pay + unit_cost * sold * cmult + contact_cost * contacts + order_cost
        if t == 0:
            cost = cost + g("setup_cost")
        costs[:, t] = cost
        cash_now = cash_now + receipts[:, t] - cost
        cash[:, t] = cash_now

    profit = revenue - costs
    cum_profit = np.cumsum(profit, axis=1)

    # R9 win: metric reaches target by month `by_month`
    w = recipe.win
    by = w.by_month or M
    path = _win_path(w.metric, w.window, profit, cash, sales_a, customers)[:, :by]
    won, win_month = _first_true(path >= w.target - 1e-9)
    outcome = path.max(axis=1)

    # R9 disaster: any month, whole path
    d = recipe.disaster
    d_hit = np.zeros((F, M), bool)
    if d.loss_limit is not None:
        d_hit |= cum_profit < -d.loss_limit
    if d.cash_below is not None:
        d_hit |= cash < d.cash_below
    disaster, disaster_month = _first_true(d_hit)

    flags = {
        "ran_out_of_cash": (cash < 0).any(axis=1),
        "too_few_customers": revenue.sum(axis=1) < costs.sum(axis=1),
        "hit_capacity": f_cap,
        "person_dropped_out": f_drop,
        "stock_out": f_stock,
        "shock_hit": f_shock,
    }
    return SimResult(cash, revenue, costs, sales_a, customers, profit, contacts_a, lost_a,
                     stock_a, flags, won, win_month, outcome, disaster, disaster_month)
