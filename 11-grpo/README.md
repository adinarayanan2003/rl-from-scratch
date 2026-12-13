# 11 — GRPO

On-policy RL without a critic. The reward is a program, not a model.

**Done when**

- [ ] GRPO on arithmetic beats the SFT checkpoint on held-out problems.
- [ ] You have logged a batch of groups whose advantages are all zero, because every sample in the group was right or every sample was wrong.
- [ ] Entropy falls on longer answers in an unfixed run.
- [ ] The same code, with a wider upper clip, those empty groups dropped, and a token-level loss, trains more stably than the unfixed run.
- [ ] `notes.md` writes the group advantage `(r − mean) / std` and says which of the three fixes targets which failure.

**Build**

Reuse the tiny decoder. Prompts are arithmetic the program can grade exactly. Reward is 1 or 0. There is no reward model and no value network.

For each prompt, sample a group of 8 completions. The advantage of a completion is its reward standardized inside the group. Weight `log π` by that advantage and clip the probability ratio, as in PPO.

Then make the failures visible before fixing them.

- Drop groups where the rewards are identical. They contribute a zero advantage and only add noise.
- Use an asymmetric clip, with a higher ceiling than floor, so the policy can still increase probability on rare correct samples.
- Average the loss over tokens, not over sequences, so a long chain does not shrink the gradient just by being long.

Keep SFT, unfixed GRPO, and fixed GRPO as separate curves: accuracy, entropy, and the fraction of groups dropped.

**Files**

```
tasks.py           prompt generator and exact checker
grpo.py            group advantage, clip, token-level loss
train.py
plots/
notes.md
```

**Transfers forward**

This is the reasoning stack: sample a group, grade with a checker, update from the group-relative advantage. Project 12 asks the question this project ignores, which is which token inside a correct answer actually mattered.

**Read**

DeepSeekMath, the GRPO section. DAPO for clip-higher, dynamic sampling, and the token-level loss. DeepSeek-R1 for why the reward is a verifier.
