"""Bandit policies. None of these read the true arm means.

Rebuild this file yourself. The earlier version is in solution/agents.py.
Open it only after check.py passes, and then compare.

train.py and check.py need these names and constructor arguments:

    RandomAgent(k, seed)
    EpsilonGreedy(k, seed, epsilon)
    UCB(k, seed)
    ThompsonSampling(k, seed)

Every agent has two methods:

    select(t)            -> int, the arm to pull. t counts pulls from 1.
    update(arm, reward)  -> None. reward is 0.0 or 1.0.

Use np.random.default_rng(seed) for all randomness, so runs repeat.
"""

import numpy as np


class Agent:
    def __init__(self, k, seed):
        self.k = k
        self.rng = np.random.default_rng(seed)
        # TODO: what does an agent need to remember about each arm?

    def select(self, t):
        raise NotImplementedError

    def update(self, arm, reward):
        # TODO: keep a running mean of the reward of each arm, without
        # storing the rewards. check.py reads it from self.values.
        raise NotImplementedError


class RandomAgent(Agent):
    def select(self, t):
        raise NotImplementedError


class EpsilonGreedy(Agent):
    def __init__(self, k, seed, epsilon):
        super().__init__(k, seed)
        self.epsilon = epsilon

    def select(self, t):
        # TODO: when several arms tie for the best value, which one do you
        # pull? The answer changes what epsilon = 0 does.
        raise NotImplementedError


class UCB(Agent):
    def select(self, t):
        # TODO: the bonus divides by the pull count. Handle a count of zero.
        raise NotImplementedError


class ThompsonSampling(Agent):
    def select(self, t):
        raise NotImplementedError

    def update(self, arm, reward):
        raise NotImplementedError
