# 05 — REINFORCE

The policy gradient. A baseline is the whole trick, and it shows up later as RLOO and then as GRPO.

**Done when**

- [ ] Vanilla REINFORCE learns CartPole, with a plot that shows the variance across seeds.
- [ ] A learned state-value baseline reduces that variance.
- [ ] A leave-one-out baseline, computed across a group of episodes in the batch, also reduces it.
- [ ] `notes.md` shows, in one line of expectation, that subtracting a baseline does not bias the gradient.

**Build**

A categorical policy, an MLP, on CartPole. Return-to-go as the weight on `log π(a|s)`. No PPO clip yet.

For the leave-one-out baseline, treat a batch of episodes as the group. The advantage of episode `i` is its return minus the mean of the other episodes' returns. That estimator is RLOO. GRPO does the same arithmetic inside one prompt.

**Files**

```
policy.py
reinforce.py      vanilla and learned baseline
rloo.py           leave-one-out baseline
train.py
plots/
notes.md
```

**Transfers forward**

Project 11's advantage is this baseline, moved from "across episodes" to "across samples of one prompt," and the reward becomes right-or-wrong instead of a CartPole return.

**Read**

Sutton and Barto, chapter 13, through the baseline. Stop before natural policy gradient.
