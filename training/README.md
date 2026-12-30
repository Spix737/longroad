# Trainers

The programs that made the nets in [`weights/`](../weights), in PyTorch. The games are played by the
engine, on all cores, and the nets go back and forth in memory.

```sh
pip install numpy
pip install longroad --no-index --find-links https://github.com/Spix737/longroad/releases/expanded_assets/v0.1.0
pip install torch
cd training
```

| Command | What it does |
|---|---|
| `python -m longroad_train.ppo runs/mine` | Makes the duel policy stronger by self-play. Goes on from the shipped nets. |
| `python -m longroad_train.imitate runs/first --agent apex` | Teaches fresh nets to play like an agent. A start for `ppo`, or for nets of another size. |
| `python -m longroad_train.values runs/values` | Trains the value nets of Apex, for two to four players. |
| `python -m longroad_train.luck runs/luck` | Trains the net that says how lucky a game was. |

Every command has `--help` and writes its nets as `.safetensors` files into the folder of the run. `ppo`
and `values` go on where they were when they are started again. Agents load a net by its path:

```sh
longroad match policy:net=runs/mine/policy.safetensors policy --duel --sets 1000
```

A GPU helps with all of them. On a processor alone, small nets still learn in minutes:
[docs/training.md](../docs/training.md) has that example, the recipe behind each trainer, what to
expect, and how to train a net of your own design.

The tests: `python -m pytest`, with `pip install pytest` first.
