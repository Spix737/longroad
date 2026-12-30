"""Trains the nets of the Longroad agents, in PyTorch.

- `python -m longroad_train.imitate`: a first policy and critic, from the games of any agent.
- `python -m longroad_train.ppo`: makes them stronger by self-play.
- `python -m longroad_train.luck`: a net that tells how lucky a duel was.
- `python -m longroad_train.values`: the value nets of Apex for three and four players.

`README.md` in this folder says how to use them, `../docs/training.md` how they work.
"""
