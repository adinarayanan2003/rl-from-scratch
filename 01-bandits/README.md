# 01 — Bandits

RL with one state. Every later algorithm is this problem plus time.

**Done when**

- [ ] ε-greedy, UCB, and Thompson sampling are implemented by you, plus a random baseline, and `python check.py` reports `ok` on every line.
- [x] A regret plot shows UCB and Thompson beating a fixed ε over many runs.
- [x] `notes.md` says why a constant ε never stops exploring, in one paragraph.

**Build**

A stationary 10-armed Bernoulli bandit. The agent does not see the true means. Track cumulative regret against the best arm. The saved comparison uses 8,000 pulls: at 2,000, textbook UCB is still behind ε = 0.1, and the crossing comes later. That timing is part of the result, written up in `notes.md`.

Keep the algorithms in `agents.py` and the environment in `env.py`. Average regret over enough seeds that the ordering is stable. Save the figure under `plots/`.

**Files**

```
env.py        bandit, seedable
agents.py     random, epsilon-greedy, UCB, Thompson. Skeleton to fill in
check.py      tests each policy against the regret it should reach
solution/     the earlier agents.py. Open it after check.py passes
train.py      run the comparison, write the plot
plots/
notes.md
```

**Transfers forward**

Best-of-n over language samples is a bandit: each completed sample is an arm pull, and the reward arrives only after the sample exists. UCB's optimism is the same instinct as exploring an uncertain action.

**Read**

Sutton and Barto, chapter 2.
