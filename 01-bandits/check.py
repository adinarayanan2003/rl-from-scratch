"""Check each policy in agents.py against the regret it should reach.

    python check.py

A policy that still raises NotImplementedError is reported as TODO, so you
can build them one at a time. The ranges are for 2,000 pulls averaged over
50 runs, and they are wide enough to allow for seed noise.
"""

import numpy as np

import agents
import train

PULLS = 2_000
RUNS = 50

# (name, class, kwargs, lowest and highest acceptable mean regret)
SPECS = [
    ("random", "RandomAgent", {}, 700, 950),
    ("ε-greedy (ε = 0.1)", "EpsilonGreedy", {"epsilon": 0.1}, 80, 160),
    ("UCB", "UCB", {}, 140, 230),
    ("Thompson sampling", "ThompsonSampling", {}, 20, 50),
]


def check_running_mean():
    agent = agents.Agent(3, 0)
    rewards = [1.0, 0.0, 1.0, 1.0]
    for r in rewards:
        agent.update(1, r)
    got = float(agent.values[1])
    want = float(np.mean(rewards))
    untouched = float(agent.values[0])
    if abs(got - want) > 1e-9 or untouched != 0.0:
        return f"FAIL  values[1] is {got:.4f}, expected {want:.4f}"
    return "ok"


def check_policy(cls_name, kwargs, low, high):
    cls = getattr(agents, cls_name)
    finals = []
    for i in range(RUNS):
        curve = train.run_once(cls, bandit_seed=i, agent_seed=10_000 + i, **kwargs)
        finals.append(curve[-1])
    mean = float(np.mean(finals))
    verdict = "ok" if low <= mean <= high else "FAIL"
    return f"{verdict:4s}  regret {mean:6.1f}, expected {low} to {high}"


def main():
    train.T = PULLS
    rows = [("running mean in update()", check_running_mean, ())]
    for name, cls_name, kwargs, low, high in SPECS:
        rows.append((name, check_policy, (cls_name, kwargs, low, high)))
    for name, fn, args in rows:
        try:
            result = fn(*args)
        except NotImplementedError:
            result = "TODO"
        print(f"{name:26s}  {result}")


if __name__ == "__main__":
    main()
