"""Weekly simulation of a serial supply chain with five tiers.

Tier 0 serves the customer. Each tier orders from the next one, and tier 4 orders
from an external source that never runs out. All arrays have shape (runs, tiers), so
many independent runs move forward together.

What happens in a week:
    1. shipments sent LEAD_TIME weeks ago arrive;
    2. each tier sees its demand: tier 0 the customer, the others last week's orders;
    3. each tier ships what it can, and what is missing becomes backlog;
    4. holding and backlog costs are charged;
    5. every tier places an order, which its supplier sees next week.
"""
from dataclasses import dataclass

import numpy as np

TIERS = 5
LEAD_TIME = 2            # weeks between shipping and arrival
HOLDING_COST = 1.0       # per unit in stock per week
BACKLOG_COST = 5.0       # per unit of backlog per week
DISRUPTED_TIER = 3       # the tier whose shipments are cut during a disruption
MAX_ORDER = 500.0


@dataclass
class Scenario:
    """Demand and shocks, fixed before any policy acts, so every policy faces the same ones."""
    demand: np.ndarray     # (runs, weeks)
    capacity: np.ndarray   # (runs, weeks), most units the disrupted tier can ship
    start: np.ndarray      # (runs,), first disrupted week, -1 if there is none
    end: np.ndarray        # (runs,), first week after the disruption, -1 if there is none

    @property
    def runs(self):
        return self.demand.shape[0]

    @property
    def weeks(self):
        return self.demand.shape[1]


def make_scenario(runs, weeks, seed, disruption=1.0):
    """Autocorrelated demand around a level that jumps now and then.

    `disruption` is the probability that a run has one disruption, which lasts 4 to 8
    weeks and leaves the disrupted tier 0 to 30 units of weekly capacity.
    """
    rng = np.random.default_rng(seed)
    level = np.empty((runs, weeks))
    level[:, 0] = rng.uniform(80, 120, runs)
    jump = rng.random((runs, weeks)) < 1 / 26            # about one jump every six months
    new_level = rng.uniform(70, 130, (runs, weeks))
    noise = np.zeros((runs, weeks))
    shock = rng.normal(0, 8, (runs, weeks))
    for t in range(1, weeks):
        level[:, t] = np.where(jump[:, t], new_level[:, t], level[:, t - 1])
        noise[:, t] = 0.5 * noise[:, t - 1] + shock[:, t]
    demand = np.maximum(0, np.round(level + noise))

    hit = rng.random(runs) < disruption
    start = np.where(hit, rng.integers(weeks // 3, weeks // 2, runs), -1)
    end = np.where(hit, start + rng.integers(4, 9, runs), -1)
    left = rng.uniform(0, 30, runs)
    week = np.arange(weeks)[None, :]
    disrupted = (week >= start[:, None]) & (week < end[:, None])
    capacity = np.where(disrupted, left[:, None], np.inf)
    return Scenario(demand, capacity, start, end)


class SupplyChain:
    """State of the chain. Call `observe_week()`, choose the orders, call `place_orders()`."""

    def __init__(self, scenario):
        self.scenario = scenario
        n = scenario.runs
        first = scenario.demand[:, :1]
        self.week = 0
        self.stock = np.repeat(first * 2.0, TIERS, axis=1)
        self.backlog = np.zeros((n, TIERS))
        self.transit = np.repeat(first[:, :, None], TIERS, axis=1).repeat(LEAD_TIME, axis=2)
        self.orders = np.repeat(first, TIERS, axis=1)    # last week's orders
        self.incoming = self.orders.copy()               # demand seen by each tier
        self.owed = np.zeros((n, TIERS))                 # ordered, not yet shipped
        self.cost = np.zeros((n, TIERS))

    @property
    def done(self):
        return self.week >= self.scenario.weeks

    @property
    def on_order(self):
        """Units each tier has ordered and not received."""
        return self.transit.sum(axis=2) + self.owed

    def observe_week(self):
        """Steps 1 to 4: arrivals, demand, shipments, costs."""
        t = self.week
        self.stock += self.transit[:, :, 0]
        self.transit[:, :, :-1] = self.transit[:, :, 1:]

        self.incoming = np.column_stack([self.scenario.demand[:, t], self.orders[:, :-1]])
        wanted = self.backlog + self.incoming
        shipped = np.minimum(self.stock, wanted)
        limit = self.scenario.capacity[:, t]
        shipped[:, DISRUPTED_TIER] = np.minimum(shipped[:, DISRUPTED_TIER], limit)
        self.stock -= shipped
        self.backlog = wanted - shipped

        # tier i receives what tier i+1 ships; the last tier gets its full order
        self.transit[:, :, -1] = np.column_stack([shipped[:, 1:], self.orders[:, -1]])
        self.owed = np.column_stack([self.backlog[:, 1:], np.zeros(len(self.stock))])
        self.cost = HOLDING_COST * self.stock + BACKLOG_COST * self.backlog

    def place_orders(self, orders):
        """Step 5. The new orders count as owed until the supplier ships them."""
        self.orders = np.clip(orders, 0.0, MAX_ORDER)
        self.owed = self.owed + self.orders
        self.week += 1


def simulate(policy, scenario):
    """Run a policy on a scenario and return the weekly history."""
    chain = SupplyChain(scenario)
    policy.reset(scenario.runs)
    keep = {"orders": [], "stock": [], "backlog": [], "cost": []}
    while not chain.done:
        chain.observe_week()
        orders = policy.orders(chain)
        keep["stock"].append(chain.stock.copy())
        keep["backlog"].append(chain.backlog.copy())
        keep["cost"].append(chain.cost.copy())
        chain.place_orders(orders)
        keep["orders"].append(chain.orders.copy())
    return {name: np.stack(values, axis=1) for name, values in keep.items()}   # (runs, weeks, tiers)
