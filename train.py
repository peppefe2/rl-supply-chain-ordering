"""Train the two experts with PPO (Stable-Baselines3).

    python train.py --expert cost --seed 0
    python train.py --expert stability --seed 0
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv

from agents import OBSERVATION_SIZE, Observer
from supply_chain import TIERS, SupplyChain, make_scenario

WEEKS = 104
RUNS = 64                       # simulated in parallel
STABILITY_WEIGHT = 1.0
TRAINING_SEEDS = 1_000_000      # scenario seeds start here, far from the evaluation ones


def cost_reward(chain, excess):
    return -chain.cost.sum(axis=1) / 1000


def stability_reward(chain, excess):
    """Punishes orders that move away from smoothed customer demand, plus the cost."""
    return -STABILITY_WEIGHT * ((excess / 25) ** 2).mean(axis=1) - chain.cost.sum(axis=1) / 1000


REWARDS = {"cost": cost_reward, "stability": stability_reward}


class ChainEnv(VecEnv):
    """RUNS supply chains as one Stable-Baselines3 environment. All episodes end together."""

    def __init__(self, reward, seed):
        super().__init__(
            RUNS,
            spaces.Box(-10, 10, (OBSERVATION_SIZE,), np.float32),
            spaces.Box(-1, 1, (TIERS,), np.float32),
        )
        self.reward = reward
        self.next_seed = TRAINING_SEEDS * (seed + 1)
        self.observer = Observer()

    def _start(self):
        self.chain = SupplyChain(make_scenario(RUNS, WEEKS + 1, self.next_seed, disruption=0.5))
        self.next_seed += 1
        self.observer.reset()
        self.chain.observe_week()
        return self.observer.look(self.chain)

    def reset(self):
        return self._start()

    def step_async(self, actions):
        self.actions = actions

    def step_wait(self):
        self.chain.place_orders(self.observer.to_orders(self.actions))
        excess = self.chain.orders - self.observer.smoothed[:, None]
        self.chain.observe_week()
        observation = self.observer.look(self.chain)
        reward = self.reward(self.chain, excess).astype(np.float32)
        last = self.chain.week == WEEKS
        infos = [{} for _ in range(RUNS)]
        if last:
            # the horizon is a time limit, not the end of the business, so PPO bootstraps
            infos = [{"terminal_observation": row, "TimeLimit.truncated": True}
                     for row in observation]
            observation = self._start()
        return observation, reward, np.full(RUNS, last), infos

    def close(self):
        pass

    def get_attr(self, name, indices=None):
        return [getattr(self, name, None)] * RUNS

    def set_attr(self, name, value, indices=None):
        setattr(self, name, value)

    def env_method(self, name, *args, indices=None, **kwargs):
        raise NotImplementedError

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * RUNS


def train(expert, seed, steps, folder="models"):
    torch.set_num_threads(1)
    env = ChainEnv(REWARDS[expert], seed)
    model = PPO(
        "MlpPolicy", env, seed=seed, device="cpu", verbose=0,
        n_steps=WEEKS, batch_size=832, n_epochs=8,
        learning_rate=lambda left: 3e-4 * left + 2e-5,
        gamma=0.98, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
        policy_kwargs={"net_arch": [128, 128], "log_std_init": -1.0},
    )
    model.learn(steps)
    Path(folder).mkdir(exist_ok=True)
    path = f"{folder}/{expert}_seed{seed}"
    model.save(path)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--expert", choices=REWARDS, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=3_000_000)
    args = parser.parse_args()
    print("saved", train(args.expert, args.seed, args.steps) + ".zip")
