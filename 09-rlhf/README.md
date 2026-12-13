# 09 — RLHF

PPO against a reward model, tied to a frozen reference policy by a KL penalty.

**Done when**

- [ ] The decoder from `07b-decoder` is supervised-finetuned, then frozen as `π_ref`.
- [ ] PPO raises reward while the KL to `π_ref` stays bounded.
- [ ] A second run either lets the KL grow without a useful penalty, or games the reward model the way project 8 predicted.
- [ ] `notes.md` compares KL-in-the-reward with KL-in-the-loss on the same task.

**Build**

Load the decoder from `07b-decoder`. Do not write a second one. The task should be checkable and close to project 8's pairs, so the reward model has something true to learn.

The reward used by PPO is the reward-model score minus `β log(π / π_ref)`, in one run. In the other, the KL is a term on the loss instead of a shift of the reward. Log both the score and the KL every update. The run you keep is the one where the score rises and the KL plateaus.

Start from the PPO you wrote in project 6. Sequence-level reward is acceptable here. Token credit is project 12.

**Files**

```
model.py           imports the decoder from 07b-decoder
sft.py
ppo_kl.py
train.py
plots/
notes.md
```

**Transfers forward**

This is the InstructGPT loop. Project 10 deletes the reward model and the online samples under a specific assumption. Project 11 deletes the critic and replaces the learned reward with a checker. Both deletions are meaningful only if this loop has already run.

**Read**

InstructGPT, the RL section. Track where they put the KL.
