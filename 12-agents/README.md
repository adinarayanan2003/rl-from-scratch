# 12 — Credit and agents

Two milestones, and both are required. The first is about which token deserved the reward. The second is an episode that lasts more than one answer.

**Done when**

- [ ] On a multi-step trace with reward only at the end, a sequence-level advantage gives every token the same weight, and a prefix Monte Carlo estimate does not.
- [ ] A two-tool environment is solved often enough to be clearly above a no-tool baseline: a calculator, and a lookup table.
- [ ] `notes.md` says why a terminal reward is a weak credit signal on a long trace, and what the state is at turn two.

## Milestone A — prefix credit

Generate problems that need a short worked solution, not just a final number. Grade only the final answer, the way project 11 did.

Train once with the sequence advantage copied onto every token. Then estimate a value at an intermediate prefix by sampling several completions from that prefix and averaging their rewards. Use that as a token-level baseline. Compare accuracy and how sharp the per-token advantages are. The interesting plot is a single trace with both advantage assignments written under the tokens.

## Milestone B — tools

An episode is several turns. The policy may emit a tool call. The environment returns the tool result as the next observation. Tools are a calculator and a frozen lookup table of a few dozen facts. The reward is 1 when the final answer is correct, else 0.

The no-tool baseline sees the same questions and cannot call anything. The state at turn two includes the tool result. If your implementation forgets that, the second turn is just another isolated string.

**Files**

```
traces.py          worked-solution task and final-answer checker
credit.py          sequence advantage versus prefix Monte Carlo
tools_env.py       calculator, lookup, multi-turn step
train.py
plots/
notes.md
```

**Transfers forward**

New agent papers differ on whether the reward is checked, judged, or both, and on whether credit is per token, per turn, or per episode. You already have the three axes from the plan. This folder is where the third one stops being abstract.

**Read**

VinePPO for the idea of Monte Carlo value estimates from intermediate prefixes. One agent-RL system writeup is enough for the tool loop. NeMo Gym or an equivalent multi-turn environment note. Read it after the toy works, and write down which piece the toy left out.
