# 06 — PPO

The update that RLHF still uses. First on CartPole, then on a string, so credit assignment happens along a sequence.

**Done when**

- [ ] Clipped PPO with GAE learns CartPole.
- [ ] The same update learns a string MDP whose reward depends on the whole string.
- [ ] `notes.md` explains the probability ratio, what the clip refuses to do, and where GAE(λ) sits between a Monte Carlo return and a one-step TD error.

**Build**

CartPole first, so a bug in the clip or in GAE shows up on a problem you already know.

Then a string MDP. Vocabulary of about twenty tokens, episodes of at most eight tokens, reward only at the end. Pick a rule you can check in code, such as "the digits sum to a target" or "the string is a palindrome." The state is the prefix. The action is the next token. Discount `0.99`.

One implementation of clipped PPO should train both, behind an environment interface.

**Files**

```
ppo.py              clip, GAE, update
envs/cartpole.py
envs/string_mdp.py
train.py
plots/
notes.md
```

**Transfers forward**

Project 9 puts a KL penalty and a reward model around this update. The ratio `π_new / π_old` and the clip stay. If those two lines are fuzzy here, RLHF will be an exercise in running someone else's trainer.

**Read**

Schulman et al., the GAE note and the PPO paper. Implement from those, not from a library.
