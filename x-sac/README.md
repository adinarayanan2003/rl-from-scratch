# Side quest — SAC

Entropy-regularized off-policy control. Do this after project 6. It does not block project 7.

**Done when**

- [ ] SAC learns a continuous environment, Pendulum or similar.
- [ ] `notes.md` says what the entropy bonus is a KL toward, and how that relates to the KL toward `π_ref` in project 9.

**Build**

A Gaussian policy, two Q-functions, a replay buffer, and an entropy term with a target entropy. The double Q is there to stop the overestimation you already saw a relative of in project 7.

**Files**

```
sac.py
train.py
plots/
notes.md
```

**Why it can wait**

Language post-training stayed on-policy. The action space is the vocabulary, and a replayed token distribution goes stale fast. The idea worth keeping is the entropy term.
