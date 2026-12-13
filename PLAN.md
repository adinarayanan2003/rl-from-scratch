# Plan: RL, then LLM post-training

Thirteen projects, in order. The first half is there so you can derive and debug an RL algorithm. The second half is the post-training stack used for chat models and for reasoning models: a reward model, PPO with a KL penalty, direct preference optimization, then group-relative policy optimization on a reward a program can check.

About six months of evenings. The budget for each project is under Pace. Each project is one folder. The definition of done is in that folder's README, and the running log goes in `notes.md`.

## The skill this is building

Every method here is a policy gradient, including the ones that look like a classification loss. A new paper is placed on three axes:

1. Where the prompts come from.
2. Whether responses are a fixed dataset or freshly sampled.
3. What number multiplies the log-probability in the gradient.

That number is an advantage. Classical RL learns it with a critic. GRPO replaces the critic with a group of samples from the same prompt. DPO folds the reward model and the KL constraint into a closed form, and then never samples a new response. Being able to place a paper on these axes is the bar for "past the tutorials."

Generation is an MDP from project 2 onward. The state is the token prefix. The action is the next token. A preference label or a math checker is a reward delivered at the end of the string.

## How to work

- NumPy and PyTorch only, through project 11. Libraries that already implement PPO or GRPO are for after you have matched their loss on the toy.
- Discount `0.99` wherever a continuing or episodic MDP has a discount, so curves can be compared.
- From project 8 on, the policy is the decoder you write in `07b-decoder`: a few million parameters, two to four layers. Do not start from a 7B checkpoint. The point is the update, not the scale.
- Each `notes.md` gets the equation written out, a learning curve, and one failure you caused: divergence, a hacked reward, a dead KL, or a batch whose advantages are all zero.
- Check the box here when the folder's "done when" list is true, then set "Current project" in the root README.

## Status

- [ ] [01-bandits](01-bandits/) — explore versus exploit. The first version was written for you. Rebuild `agents.py` by hand.
- [ ] [02-mdp](02-mdp/) — Bellman backups with a known model
- [ ] [03-td](03-td/) — Monte Carlo, SARSA, Q-learning
- [ ] [04-dqn](04-dqn/) — replay, target network, deadly triad
- [ ] [05-reinforce](05-reinforce/) — score function and baselines
- [ ] [06-ppo](06-ppo/) — clipped PPO and GAE, including a string MDP
- [ ] [07-offline](07-offline/) — behavior cloning and a conservative update, one week
- [ ] [07b-decoder](07b-decoder/) — a tiny transformer trained on next-token prediction
- [ ] [08-reward-model](08-reward-model/) — Bradley-Terry, then a length hack
- [ ] [09-rlhf](09-rlhf/) — PPO-KL on a tiny decoder
- [ ] [10-dpo](10-dpo/) — DPO and SimPO
- [ ] [11-grpo](11-grpo/) — GRPO, then the DAPO stability tricks
- [ ] [12-agents](12-agents/) — prefix credit, then a tool environment. Both milestones.

Skipped in this pass: [x-sac](x-sac/) and [x-mcts](x-mcts/). The folders stay as a pointer for later.

## Pace

Revised 2026-12-08. The coding is the fast part. The time goes to the math and to the projects where the hard ideas are.

| Projects | Budget |
| --- | --- |
| 01, 02, 03, 04 | one week each |
| 05, 06 | two to three weeks each |
| 07 | one week, and stop there |
| 07b | one week |
| 08 | one week |
| 09, 10, 11 | three weeks each |
| 12 | three to four weeks, both milestones |

That is about 25 weeks. If a one-week project runs over, write down what is unfinished in its `notes.md` and move on.

## Phase 1 — Foundations (projects 1–3)

You leave this phase able to write a Bellman backup and implement Q-learning without a reference. Read Sutton and Barto, chapters 2 through 6, next to the code.

**01-bandits.** A 10-armed bandit. Implement ε-greedy, UCB, and Thompson sampling, and plot regret. This is RL with one state. Best-of-n sampling later is the same problem: a bandit over completed samples.

**02-mdp.** A slippery grid. Implement policy iteration and value iteration until they agree. A\* and CEM assume this setting, a known model. The transfer is the sentence above: prefix, token, terminal reward.

**03-td.** Hide the model. The agent only sees `(s, a, r, s')`. Implement first-visit Monte Carlo, SARSA, and Q-learning. This project is the hinge of the first half. The TD error is the ancestor of every advantage estimator later, and the SARSA versus Q-learning gap is on-policy versus off-policy.

## Phase 2 — A policy you can train (projects 4–6)

DQN is here so bootstrapping with a function approximator fails in your hands once. The main line is the policy gradient. Read the GAE note and the PPO paper with project 6.

**04-dqn.** DQN from scratch on CartPole: replay buffer, target network, TD loss. Then remove one of those stabilizers and keep the diverged curve. The deadly triad is function approximation, bootstrapping, and off-policy data together.

**05-reinforce.** REINFORCE, then a learned baseline, then a leave-one-out baseline across a group of episodes. A baseline lowers variance and does not bias the gradient. The leave-one-out version is RLOO. GRPO is the same move, with the group taken inside one prompt instead of across unrelated episodes.

**06-ppo.** Clipped surrogate and GAE on CartPole, then on a string MDP whose episodes are a few tokens long and whose reward is whether the string matches a rule. You should be able to say what the probability ratio is doing, what the clip is refusing to do, and how GAE(λ) sits between a full return and a one-step TD error. This is the last classical project, and the second environment is already language-shaped.

After this you can train a policy. Two side quests live in `x-sac` and `x-mcts`. They are skipped in this pass. They cover breadth that post-training will not force on you: entropy-regularized off-policy control, and search with a learned value. The entropy bonus is a KL toward a uniform policy, which is the same kind of object as the KL toward a reference model in project 9.

## Phase 3 — Alignment (projects 7–10)

This is still how chat models are aligned. The order is the argument: offline data first, so you feel the wall, then a learned reward, then the online RL loop, then the closed form that deletes the loop.

Read InstructGPT and the DPO paper. SimPO is included so you see a preference loss that does not keep a reference model in memory.

**07-offline.** One week, on the slippery grid from project 2, with tabular values only. Log data from a mediocre policy. Behavior-clone it. Then run a naive off-policy value update and watch it prefer actions the dataset barely contains. Add one conservative penalty so those actions stop looking better than they are. DPO cannot invent a behavior that was never in the pairs. This project is that fact on a small MDP.

**07b-decoder.** Write a decoder-only transformer in plain PyTorch and train it on next-token prediction over arithmetic strings. Check that the log-probability returned while sampling matches a separate forward pass. Every project after this one reuses the model, and every loss after this one is built from those log-probabilities.

**08-reward-model.** Preference pairs labeled by a hidden rule. Train a Bradley-Terry reward model, `σ(r(y+) − r(y−))`. Then change the hidden rule so it secretly likes length, and show that you can raise reward without raising the true objective.

**09-rlhf.** Take the decoder from `07b-decoder`, supervised-finetune it, freeze it as the reference, and run PPO. Put the KL penalty in the reward in one run and in the loss in another. Keep a run where the KL grows without bound or the policy games the reward model. Reward should rise while the KL stays bounded in the run you keep.

**10-dpo.** Write the derivation in `notes.md` before training: under Bradley-Terry and a KL constraint, the optimal policy implies the DPO classification loss. Train DPO on the same pairs as project 8. Train SimPO, which uses average log-probability as the implicit reward and drops the reference model. State one behavior your DPO policy cannot learn because no pair demonstrated it.

## Phase 4 — Reasoning and agents (projects 11–12)

Verifiable rewards replace the learned reward model when a program can check the answer. This is the shift behind DeepSeek-R1-style training. Read DeepSeekMath for GRPO, and DAPO for the four stability tricks. The survey to keep next to new papers is Wang et al., *Reinforcement Learning for LLM Post-Training*, arXiv:2407.16216, revised April 2026.

**11-grpo.** A tiny decoder on arithmetic a program grades with 0 or 1. For each prompt, sample a group, set the advantage to the group's z-score, and update with a clipped policy gradient. No critic. Then cause the two failures this algorithm is known for: groups that are all correct or all wrong, so every advantage is zero, and entropy collapse on longer outputs. Fix them on the same code with a wider upper clip, by dropping groups that have no learning signal, and with a token-level loss instead of a sequence-level loss.

**12-agents.** Two milestones in one folder, and both are required. The tool environment is the part closest to the agent work you already do. First, a multi-step solution trace with reward only on the final answer. A sequence-level advantage assigns the same credit to every token. Estimate a token-level value by sampling completions from intermediate prefixes, and compare. Second, a two-tool environment, calculator plus a small lookup, where an episode is several turns and the reward is task success. One turn is not one episode.

## Reading

Read these with the projects, not as a separate course.

| When | Read |
| --- | --- |
| Projects 1–3 | Sutton and Barto, chapters 2–6 |
| Project 6 | Schulman et al., GAE note and the PPO paper |
| Project 7b | Vaswani et al., *Attention Is All You Need*, section 3 |
| Projects 8–10 | InstructGPT (Ouyang et al.), DPO (Rafailov et al.), SimPO |
| Project 11 | DeepSeekMath (GRPO), DAPO, DeepSeek-R1 for the verifiable-reward setup |
| After project 12 | Wang et al., arXiv:2407.16216, as a map of new papers |

TRL, verl, and OpenRLHF are the systems to read once project 11's toy loss matches the formula. They are not the way to learn the formula.

## What "expert" means here

After project 6 you can implement and debug PPO. After project 10 you can explain when preference optimization is the closed form of RLHF and when it is stuck with the data it was given. After project 12 you can take a new reasoning or agent paper and say which advantage it uses, whether it samples on policy, whether the reward is learned or checked, and whether credit is per token or per sequence.
