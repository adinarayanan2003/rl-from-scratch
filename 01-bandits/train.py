"""Compare bandit policies by average cumulative regret.

Regret at each pull is the gap between the best arm and the arm that was
pulled. The agent never sees that gap, only the Bernoulli reward.

    python train.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from agents import EpsilonGreedy, RandomAgent, ThompsonSampling, UCB
from env import BernoulliBandit

# Textbook UCB (bonus sqrt(2 ln t / n)) still trails ε = 0.1 at 2,000 pulls.
# By 8,000 its per-step regret has fallen below that fixed exploration rate.
T = 8_000
RUNS = 200
K = 10
EPSILON = 0.1
SEED = 0


def run_once(agent_cls, bandit_seed, agent_seed, **agent_kwargs):
    # Same arm means for every policy on this run. The reward stream is separate,
    # so policies do not share noise just because they pull in a different order.
    means = BernoulliBandit(k=K, seed=bandit_seed).probs
    env = BernoulliBandit(k=K, seed=agent_seed, probs=means)
    agent = agent_cls(K, agent_seed, **agent_kwargs)
    regret = np.empty(T, dtype=float)
    total = 0.0
    for t in range(1, T + 1):
        arm = agent.select(t)
        reward = env.pull(arm)
        agent.update(arm, reward)
        total += env.gap(arm)
        regret[t - 1] = total
    return regret


def average_regret(agent_cls, base_seed, **agent_kwargs):
    curves = np.empty((RUNS, T), dtype=float)
    for i in range(RUNS):
        curves[i] = run_once(
            agent_cls,
            bandit_seed=base_seed + i,
            agent_seed=base_seed + 10_000 + i,
            **agent_kwargs,
        )
    mean = curves.mean(axis=0)
    stderr = curves.std(axis=0, ddof=1) / np.sqrt(RUNS)
    return mean, stderr


def main():
    specs = [
        ("random", RandomAgent, {}, "0.45"),
        (f"ε-greedy (ε = {EPSILON})", EpsilonGreedy, {"epsilon": EPSILON}, "C1"),
        ("ε-greedy (ε = 0)", EpsilonGreedy, {"epsilon": 0.0}, "0.65"),
        ("UCB", UCB, {}, "C0"),
        ("Thompson sampling", ThompsonSampling, {}, "C2"),
    ]

    out_dir = Path(__file__).resolve().parent / "plots"
    out_dir.mkdir(exist_ok=True)

    print(f"{RUNS} runs, {T} pulls, {K} arms, seed {SEED}")
    steps = np.arange(1, T + 1)
    curves = []
    for name, cls, kwargs, color in specs:
        mean, stderr = average_regret(cls, SEED, **kwargs)
        slope = (mean[-1] - mean[-1000]) / 1000
        print(
            f"{name:24s}  t=2000 {mean[1999]:7.1f}  "
            f"t={T} {mean[-1]:7.1f} ± {stderr[-1]:5.1f}  "
            f"slope {slope:.4f}"
        )
        curves.append((name, kwargs, color, mean, stderr))

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), sharex=True)
    for ax in axes:
        ax.set_xlabel("Pulls")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Cumulative regret")
    axes[0].set_title(f"All policies, mean of {RUNS} runs")
    axes[1].set_title("Fixed ε versus UCB and Thompson")

    for name, kwargs, color, mean, stderr in curves:
        style = "--" if kwargs.get("epsilon") == 0.0 else "-"
        axes[0].plot(steps, mean, color=color, linestyle=style, label=name, linewidth=1.8)
        axes[0].fill_between(
            steps, mean - stderr, mean + stderr, color=color, alpha=0.15, linewidth=0
        )
        if name.startswith("random") or kwargs.get("epsilon") == 0.0:
            continue
        axes[1].plot(steps, mean, color=color, linestyle=style, label=name, linewidth=1.8)
        axes[1].fill_between(
            steps, mean - stderr, mean + stderr, color=color, alpha=0.15, linewidth=0
        )

    axes[0].legend(frameon=False, fontsize=8)
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = out_dir / "regret.png"
    fig.savefig(path, dpi=150)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
