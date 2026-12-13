# 07b — Decoder

The policy for every project after this one. Train it with plain next-token prediction before any RL touches it.

This folder was added on 2026-12-08. The original plan assumed the decoder already existed by project 8. The name is `07b` so that the references to "project 8" through "project 12" in the other folders stay correct.

**Done when**

- [ ] A decoder-only transformer is written in plain PyTorch: token and position embeddings, causal self-attention, MLP, residuals, layer norm. No `nn.Transformer`, no Hugging Face.
- [ ] Next-token cross-entropy on held-out strings falls and then flattens, and greedy samples answer most held-out prompts correctly.
- [ ] A mask test passes: changing the token at position `t+1` leaves the logits at positions `≤ t` unchanged.
- [ ] `sample()` returns the tokens and the log-probability of each one, and the sum matches a separate forward pass over the same string to within `1e-4`.
- [ ] `notes.md` has the cross-entropy loss, and one sentence on how it relates to a policy gradient whose advantage is 1 on every dataset token.

**Build**

A character-level vocabulary: digits, `+`, `=`, and the padding, start and end tokens. The data is arithmetic strings a program generates, such as `12+7=19`. Project 11 grades the same kind of string, and project 8's prompts are close to it.

Two to four layers, a model width near 128, a few million parameters at most. It should train in minutes on this laptop.

The log-probability check is the part the later projects depend on. PPO's ratio, the DPO loss, and the GRPO update all multiply or compare the log-probability of a token the model already sampled. If sampling and scoring disagree, every one of those losses is wrong, and nothing will tell you.

For the failure, remove the causal mask. Training loss drops to almost zero and the samples are useless. Keep that curve.

**Files**

```
data.py            generate strings, encode, decode
model.py           the decoder
train.py           next-token training, loss curve
sample.py          sampling with per-token log-probabilities, and the two tests
plots/
notes.md
```

**Transfers forward**

Project 9 loads this checkpoint twice: once frozen as `π_ref`, once as the policy PPO updates. Projects 10, 11 and 12 reuse the same model code.

**Read**

Vaswani et al., *Attention Is All You Need*, section 3. Read nanoGPT's `model.py` after yours works, and write down what it does that yours does not.
