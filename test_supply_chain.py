import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from heuristics import MRP, EchelonBaseStock
from metrics import bullwhip, recovery_weeks
from supply_chain import DISRUPTED_TIER, LEAD_TIME, SupplyChain, make_scenario, simulate


class PassDemand:
    """Every tier orders exactly what it was asked for."""

    def reset(self, runs):
        pass

    def orders(self, chain):
        return chain.incoming.copy()


def test_same_seed_same_scenario():
    a, b = make_scenario(5, 60, 3), make_scenario(5, 60, 3)
    assert np.array_equal(a.demand, b.demand) and np.array_equal(a.capacity, b.capacity)


def test_disruption_does_not_change_demand():
    assert np.array_equal(make_scenario(5, 60, 3, 0.0).demand, make_scenario(5, 60, 3, 1.0).demand)


@pytest.mark.parametrize("policy", [MRP(0.2, 0.5), EchelonBaseStock(0.2, 0.5)])
def test_no_units_appear_or_vanish(policy):
    """What enters from the source, minus what customers get, is the change in stock and transit."""
    scenario = make_scenario(20, 80, 4)
    chain = SupplyChain(scenario)
    inside = lambda: chain.stock.sum(axis=1) + chain.transit.sum(axis=(1, 2))
    start, bought, sold = inside(), 0.0, 0.0
    while not chain.done:
        backlog = chain.backlog[:, 0].copy()
        bought = bought + chain.orders[:, -1]
        chain.observe_week()
        sold = sold + backlog + chain.incoming[:, 0] - chain.backlog[:, 0]
        chain.place_orders(policy.orders(chain))
    assert np.allclose(inside(), start + bought - sold)


def test_order_arrives_after_lead_time():
    scenario = make_scenario(1, 20, 5, disruption=0.0)
    chain = SupplyChain(scenario)
    chain.observe_week()
    orders = chain.incoming.copy()
    orders[0, -1] = 400
    chain.place_orders(orders)                 # the source sees it next week, then it travels
    arrivals = []
    for _ in range(LEAD_TIME + 1):
        arrivals.append(chain.transit[0, -1, 0])
        chain.observe_week()
        chain.place_orders(chain.incoming.copy())
    assert arrivals[-1] == 400 and 400 not in arrivals[:-1]


def test_disruption_limits_shipments():
    scenario = make_scenario(10, 80, 6, disruption=1.0)
    chain = SupplyChain(scenario)
    while not chain.done:
        chain.observe_week()
        limit = scenario.capacity[:, chain.week]
        assert (chain.transit[:, DISRUPTED_TIER - 1, -1] <= limit + 1e-9).all()
        chain.place_orders(chain.incoming.copy())


def test_passing_demand_on_gives_bullwhip_near_one():
    scenario = make_scenario(50, 400, 7, disruption=0.0)
    assert bullwhip(simulate(PassDemand(), scenario), scenario).mean() == pytest.approx(1, abs=0.05)


def test_mrp_amplifies_when_it_reacts_faster():
    scenario = make_scenario(50, 104, 8, disruption=0.0)
    slow = bullwhip(simulate(MRP(0.05, 0.5), scenario), scenario).mean()
    fast = bullwhip(simulate(MRP(0.4, 0.5), scenario), scenario).mean()
    assert fast > slow > 1


def test_recovery_is_counted_from_the_end_of_the_disruption():
    scenario = make_scenario(1, 60, 9, disruption=1.0)
    end = scenario.end[0]
    backlog = np.zeros((1, 60, 5))
    backlog[0, scenario.start[0]:end + 6, 0] = 10
    assert recovery_weeks({"backlog": backlog}, scenario)[0] == 6
