# Side quest — MCTS

Search with a learned prior and a learned value. Do this after project 6. It does not block project 7.

**Done when**

- [ ] MCTS, guided by a small network, beats a shallow rollout or a random player on a game you can finish in a few seconds. Tic-tac-toe is enough.
- [ ] `notes.md` says what the search is doing that project 11's group sampling is not.

**Build**

Self-play on tic-tac-toe, or a one-player puzzle with a known win condition. The network predicts a policy over legal moves and a value. MCTS uses those as prior and leaf evaluation. Train the network on the visit counts and the backed-up outcome.

AlphaZero-scale training is not the goal. A few hundred games where the tree clearly helps is the goal.

**Files**

```
game.py
mcts.py
net.py
train.py
plots/
notes.md
```

**Why it can wait**

Current language RL samples a group of completions and grades them. It does not expand a tree at training time. Search comes back at inference, and in agents that plan. This folder is that other branch of RL.
