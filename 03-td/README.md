# 03 — TD control

The model is hidden. The agent only sees `(s, a, r, s')`. This is the project that makes the rest of the repo make sense.

**Done when**

- [ ] First-visit Monte Carlo, SARSA, and Q-learning all learn on the same environment.
- [ ] The learning code does not import the transition matrix.
- [ ] On a cliff-style reward, SARSA and Q-learning settle on different policies, and `notes.md` says which one is on-policy and why.
- [ ] `notes.md` contains the TD error you actually coded.

**Build**

Reuse the slippery grid from project 2, exposed only as a step interface. Add a cliff variant: a short high-reward path next to a large negative reward, and a longer safe path.

ε-greedy exploration. Discount `0.99`. Plot return against episodes for all three methods, averaged over seeds.

**Files**

```
env.py            step interface only
mc.py
sarsa.py
q_learning.py
train.py
plots/
notes.md
```

**Transfers forward**

The TD error is the ancestor of the advantage. SARSA versus Q-learning is the first time on-policy and off-policy give different answers. LLM post-training mostly stayed on-policy because the action space is a vocabulary and offline updates overestimate unseen tokens. You will hit that again in project 7.

**Read**

Sutton and Barto, chapters 5 and 6.
