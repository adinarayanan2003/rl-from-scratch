"""Stationary Bernoulli bandit. The agent only observes the reward."""

import numpy as np


class BernoulliBandit:
    def __init__(self, k=10, seed=None, probs=None):
        self.rng = np.random.default_rng(seed)
        self.k = k
        if probs is None:
            self.probs = self.rng.uniform(0.0, 1.0, size=k)
        else:
            self.probs = np.asarray(probs, dtype=float)
            if self.probs.shape != (k,):
                raise ValueError(f"expected {k} arm means, got {self.probs.shape}")

    @property
    def best_prob(self):
        return float(self.probs.max())

    def pull(self, arm):
        return float(self.rng.random() < self.probs[arm])

    def gap(self, arm):
        """Expected regret of pulling this arm once. Not shown to the agent."""
        return float(self.best_prob - self.probs[arm])
