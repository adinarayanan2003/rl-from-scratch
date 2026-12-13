# 02 — MDP

Planning when the transition model is known. Policy iteration and value iteration should agree.

**Done when**

- [ ] Both algorithms reach the same values on a slippery grid, within a tolerance you write down.
- [ ] The greedy policy is better than "walk toward the goal and ignore the slip."
- [ ] `notes.md` contains the Bellman optimality equation, written before you check a book, and the sentence: a token prefix is a state, the next token is an action, the reward arrives at the end of the string.

**Build**

A small grid with walls, a goal, a penalty cell, and four actions. With probability `p` the agent moves as intended. Otherwise it slips to a neighboring direction. Discount `0.99`.

The agent is allowed to read `P(s' | s, a)` and `R`. That privilege goes away in the next project.

**Files**

```
gridworld.py           model, reward, transitions
policy_iteration.py
value_iteration.py
train.py               run both, print the policies, save a value heatmap
plots/
notes.md
```

**Transfers forward**

A\* and CEM assume a model, just as these two algorithms do. Language generation is the same formalism with a different state: the prefix.

**Read**

Sutton and Barto, chapters 3 and 4.
