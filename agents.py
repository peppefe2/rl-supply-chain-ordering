"""The two RL experts: what they see, what they decide, and how they are combined.

An expert outputs one number in [-1, 1] per tier. The order is
    smoothed customer demand + output * MAX_CORRECTION
so an output of zero means "pass customer demand upstream".
"""
import numpy as np
from stable_baselines3 import PPO

from supply_chain import TIERS

SMOOTHING = 0.2
MAX_CORRECTION = 100.0
SCALE = 100.0                    # units are divided by this before reaching the network
OBSERVATION_SIZE = 6 * TIERS + 2


class Observer:
    """Builds the observation. It keeps the smoothed demand, so it is reset with every run."""

    def __init__(self):
        self.smoothed = None

    def reset(self):
        self.smoothed = None

    def look(self, chain):
        customer = chain.incoming[:, 0]
        if self.smoothed is None:
            self.smoothed = customer.astype(float).copy()
        self.smoothed = SMOOTHING * customer + (1 - SMOOTHING) * self.smoothed
        s = self.smoothed[:, None]
        parts = [
            (chain.stock - 2 * s) / SCALE,
            chain.backlog / SCALE,
            (chain.transit[:, :, 0] - s) / SCALE,
            (chain.transit[:, :, 1] - s) / SCALE,
            chain.owed / SCALE,
            (chain.orders - s) / SCALE,
            (customer[:, None] - s) / SCALE,
            (s - SCALE) / SCALE,
        ]
        return np.clip(np.concatenate(parts, axis=1), -10, 10).astype(np.float32)

    def to_orders(self, action):
        return np.maximum(0, self.smoothed[:, None] + np.clip(action, -1, 1) * MAX_CORRECTION)


class Expert:
    """One trained PPO policy."""

    def __init__(self, path):
        self.model = PPO.load(path, device="cpu")
        self.observer = Observer()

    def reset(self, runs):
        self.observer.reset()

    def orders(self, chain):
        observation = self.observer.look(chain)
        action, _ = self.model.predict(observation, deterministic=True)
        return self.observer.to_orders(action)


class Blend:
    """Weighted average of the two proposals. The planner chooses the weight."""

    def __init__(self, stability, cost, weight):
        self.stability, self.cost, self.weight = stability, cost, weight

    def reset(self, runs):
        self.stability.reset(runs)
        self.cost.reset(runs)

    def orders(self, chain):
        return (self.weight * self.stability.orders(chain)
                + (1 - self.weight) * self.cost.orders(chain))
