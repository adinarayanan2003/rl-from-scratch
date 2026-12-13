# 08 — Reward model

A learned score for "which response is better," and a demonstration that the score can be gamed.

**Done when**

- [ ] A Bradley-Terry model trained on preference pairs agrees with held-out labels well above chance.
- [ ] When the hidden labeler secretly prefers longer answers, you can raise predicted reward by making answers longer without raising the true objective.
- [ ] `notes.md` has the loss `−log σ(r(y+) − r(y−))` and one example of the hack.

**Build**

Synthetic pairs, not a human dataset. A prompt is a short specification, such as a target sum or a required format. Two candidate strings are labeled by a rule you wrote. Train `r(prompt, response)` with the Bradley-Terry loss. Keep a separate true objective that the labeler only partly reflects.

The policy is not trained here. This project ends at the reward model. Project 9 will optimize it.

The model can be a small MLP over bag-of-tokens features, or the tiny decoder's hidden state. Save the checkpoint. Project 9 and project 10 should be able to load the pairs, and project 9 should be able to load the reward model.

**Files**

```
data.py            generate pairs from a hidden rule
reward_model.py
train.py
hack.py            search for a response that scores high and is actually worse
plots/
notes.md
data/              generated pairs, gitkeep only until you generate them
```

**Transfers forward**

InstructGPT's reward model is this loss at scale. Length bias, sycophancy, and format exploitation are this hack at scale. Verifiable rewards in project 11 exist because a checker is harder to game than a learned score.

**Read**

InstructGPT, the reward-model section. The Bradley-Terry model is the likelihood they maximize.
