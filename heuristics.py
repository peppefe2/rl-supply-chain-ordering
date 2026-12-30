"""Ordering rules without learning, used as benchmarks.

MRP: each tier forecasts demand with exponential smoothing and orders its net requirement,
that is what it needs over the lead time plus safety stock, minus what it has and expects.
    local   every tier sees only the orders it receives, as in a decentralised MRP
    shared  every tier sees customer demand

Echelon base stock: same idea, but a tier counts all the stock from itself down to the
customer. It needs data from the whole chain, like the RL agents, so it is the fairer rival.
"""
import numpy as np

from supply_chain import LEAD_TIME, TIERS, simulate

COVER = LEAD_TIME + 2    # shipping, plus one week for the order to be seen and one for review
ALPHAS = (0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5)


class MRP:
    safety_grid = np.arange(-2.0, 3.01, 0.25)

    def __init__(self, alpha, safety_weeks, shared=False):
        self.alpha = alpha                             # smoothing factor of the forecast
        self.safety_weeks = np.array(safety_weeks)     # weeks of demand, one value per tier
        self.shared = shared
        self.forecast = None

    def reset(self, runs):
        self.forecast = None

    def update_forecast(self, seen):
        if self.forecast is None:
            self.forecast = seen.astype(float).copy()
        self.forecast = self.alpha * seen + (1 - self.alpha) * self.forecast

    def orders(self, chain):
        self.update_forecast(chain.incoming[:, :1] if self.shared else chain.incoming)
        target = self.forecast * (COVER + self.safety_weeks)
        position = chain.stock - chain.backlog + chain.on_order
        return np.maximum(0, target - position)


class EchelonBaseStock(MRP):
    safety_grid = np.arange(-6.0, 6.01, 0.5)

    def __init__(self, alpha, safety_weeks):
        super().__init__(alpha, safety_weeks, shared=True)
        self.cover = (LEAD_TIME + 1) * np.arange(1, TIERS + 1) + 1

    def orders(self, chain):
        self.update_forecast(chain.incoming[:, :1])
        target = self.forecast * (self.cover + self.safety_weeks)
        held = np.cumsum(chain.stock + chain.transit.sum(axis=2), axis=1)
        position = held - chain.backlog[:, :1] + chain.owed
        return np.maximum(0, target - position)


def tune(build, scenario, metric, rounds=4):
    """Lowest `metric` over the smoothing factor and one safety stock per tier.

    Grid search with a common safety stock first, then one parameter at a time. The rivals
    are tuned as carefully as the agents are trained, or the test is unfair.
    """
    def score(alpha, safety):
        return metric(simulate(build(alpha, safety), scenario), scenario)

    grid = [float(s) for s in build(0.1, [0.0] * TIERS).safety_grid]
    best = min((score(a, [s] * TIERS), a, [s] * TIERS) for a in ALPHAS for s in grid)
    for _ in range(rounds):
        for tier in range(TIERS):
            for s in grid:
                trial = best[2][:tier] + [s] + best[2][tier + 1:]
                best = min(best, (score(best[1], trial), best[1], trial))
        for a in ALPHAS:
            best = min(best, (score(a, best[2]), a, best[2]))
    return {"alpha": best[1], "safety_weeks": best[2]}
