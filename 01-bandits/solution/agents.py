"""Bandit policies. None of these read the true arm means."""

import numpy as np


class Agent:
    def __init__(self, k, seed):
        self.k = k
        self.rng = np.random.default_rng(seed)
        self.counts = np.zeros(k, dtype=int)
        self.values = np.zeros(k, dtype=float)

    def select(self, t):
        raise NotImplementedError

    def update(self, arm, reward):
        self.counts[arm] += 1
        n = self.counts[arm]
        self.values[arm] += (reward - self.values[arm]) / n

    def _argmax(self, scores):
        best = np.flatnonzero(scores == scores.max())
        return int(self.rng.choice(best))

    def _unpulled(self):
        missing = np.flatnonzero(self.counts == 0)
        if len(missing) == 0:
            return None
        return int(self.rng.choice(missing))


class RandomAgent(Agent):
    def select(self, t):
        return int(self.rng.integers(0, self.k))


class EpsilonGreedy(Agent):
    def __init__(self, k, seed, epsilon):
        super().__init__(k, seed)
        self.epsilon = epsilon

    def select(self, t):
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.k))
        return self._argmax(self.values)


class UCB(Agent):
    """UCB1. Unpulled arms are tried before the bonus is defined."""

    def __init__(self, k, seed, c=np.sqrt(2.0)):
        super().__init__(k, seed)
        self.c = c

    def select(self, t):
        missing = self._unpulled()
        if missing is not None:
            return missing
        bonus = self.c * np.sqrt(np.log(t) / self.counts)
        return self._argmax(self.values + bonus)


class ThompsonSampling(Agent):
    """Bernoulli Thompson sampling with a Beta(1, 1) prior on each arm."""

    def __init__(self, k, seed):
        super().__init__(k, seed)
        self.successes = np.ones(k, dtype=float)
        self.failures = np.ones(k, dtype=float)

    def select(self, t):
        sample = self.rng.beta(self.successes, self.failures)
        return self._argmax(sample)

    def update(self, arm, reward):
        super().update(arm, reward)
        if reward >= 0.5:
            self.successes[arm] += 1
        else:
            self.failures[arm] += 1
