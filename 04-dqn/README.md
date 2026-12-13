# 04 — DQN

Q-learning with a neural network. The useful outcome is a run that diverges, and a sentence about why.

**Done when**

- [ ] DQN solves CartPole-v1 from scratch: replay buffer, target network, squared TD loss. No Stable-Baselines.
- [ ] A second run removes the target network or the replay buffer and the curve falls apart.
- [ ] `notes.md` names the deadly triad: function approximation, bootstrapping, and off-policy updates.

**Build**

Gymnasium `CartPole-v1`. A small MLP is enough. ε decays. The target network is a delayed copy of the online network. The loss is the squared difference between `r + γ max_a' Q_target(s', a')` and `Q(s, a)`, with the target side stopped from receiving gradient.

Plot episode return for the stable run and the broken run on the same axes.

**Files**

```
replay.py
dqn.py
train.py
plots/
notes.md
```

**Transfers forward**

Language RL barely uses Q-networks. It uses the lesson: bootstrapping from your own predictions is unstable once the function is a neural net. PPO and GRPO avoid a learned max over the vocabulary for that reason.

**Read**

The DQN Nature paper is enough. Skip Rainbow unless the diverged run is still unexplained after you have written the note.
