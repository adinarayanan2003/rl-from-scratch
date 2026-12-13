# RL

A project sequence from tabular RL to the current LLM post-training stack: reward models, PPO with a KL penalty, direct preference optimization, then group-relative RL on a verifiable reward.

The map is [PLAN.md](PLAN.md). Each numbered folder is one project. Open that folder's `README.md` for what to build, and `notes.md` for the equation, runs, and the failure you caused.

## Resume here

Current project: **01-bandits**. The first version of `agents.py` was written for you and now sits in `01-bandits/solution/`. Rebuild it by hand until `python check.py` passes, then go to 02-mdp.

1. Read the project README.
2. Implement it in that folder.
3. Fill in `notes.md` before leaving: the equation, one learning curve, one failure.
4. Check the box in [PLAN.md](PLAN.md) and move the line above to the next folder.

Projects 1–3 need NumPy and Matplotlib. From project 4 on, use PyTorch. Do not install TRL, verl, or OpenRLHF until project 11 is done and you can match the toy loss yourself.

`python3` on this machine is 3.8, which is too old for current NumPy. The virtualenv in `.venv` was created with Python 3.12.

```bash
~/.local/share/uv/python/cpython-3.12.9-macos-aarch64-none/bin/python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Layout

| Folder | Project |
| --- | --- |
| [01-bandits](01-bandits/) | Explore versus exploit |
| [02-mdp](02-mdp/) | Known-model planning |
| [03-td](03-td/) | Learning from transitions |
| [04-dqn](04-dqn/) | Bootstrapping with a network |
| [05-reinforce](05-reinforce/) | Policy gradient and baselines |
| [06-ppo](06-ppo/) | Clipped PPO and GAE |
| [07-offline](07-offline/) | Fixed datasets |
| [07b-decoder](07b-decoder/) | The tiny transformer every later project trains |
| [08-reward-model](08-reward-model/) | Bradley-Terry rewards |
| [09-rlhf](09-rlhf/) | PPO with a KL penalty |
| [10-dpo](10-dpo/) | Closed-form preference optimization |
| [11-grpo](11-grpo/) | Group-relative RL, verifiable rewards |
| [12-agents](12-agents/) | Token credit and tool use |
| [x-sac](x-sac/) | Side quest, skipped in this pass. Entropy-regularized control |
| [x-mcts](x-mcts/) | Side quest, skipped in this pass. Search plus a learned value |

Side quests are real RL, and they do not block the main sequence. They are skipped in this pass. The pace for each project is in [PLAN.md](PLAN.md).
