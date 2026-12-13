# 07 — Offline

A fixed dataset is not the same object as on-policy rollouts. This is the wall DPO runs into.

Budget: one week. This project exists to show one effect, not to build a full offline RL method.

**Done when**

- [ ] A mediocre behavior policy generates a logged dataset.
- [ ] Behavior cloning imitates it.
- [ ] Naive off-policy Q-learning on that log prefers actions the data barely contains, and the values look too good.
- [ ] One conservative penalty removes that optimism.
- [ ] `notes.md` names an action your DPO-style learner could never discover, because the log never showed it.

**Build**

Use the slippery grid from project 2, with tabular Q-values. No network. Collect transitions from an ε-greedy policy that is only okay, not optimal. Freeze the dataset.

The conservative update can be simple. A penalty on Q-values of actions whose behavior probability is near zero is enough. Do not implement full CQL. The plot that matters is: naive Q overestimates, the penalized Q does not, measured on a held-out set of states.

**Files**

```
collect.py          roll out the behavior policy, save the log
offline.py          behavior cloning, naive Q, penalized Q
train.py
plots/
notes.md
```

**Transfers forward**

Preference pairs are a logged dataset of two actions per prompt. Optimizing them cannot leave the support of those pairs. Online RL in projects 9 and 11 can, because it samples new responses.

**Read**

The CQL paper's introduction, for the overestimation picture. Implement the penalty you can explain, and say in the notes if it is simpler than CQL.
