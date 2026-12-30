# Examples

Small programs to start from. Copy one and change it.

| File | What it shows | How well it plays |
|---|---|---|
| [`python/bot.py`](python/bot.py) | A bot with rules of its own. Plain Python, nothing to install. | 96% against three `random`, 21% against three `greedy` |
| [`javascript/bot.mjs`](javascript/bot.mjs) | The same for Node, on one page. | 78% against three `random`, 6% against three `greedy` |
| [`python/search_bot.py`](python/search_bot.py) | A bot that looks ahead with the engine: it tries its moves in games that could be going on. | 7 of 8 games against three `greedy` |
| [`python/learn.py`](python/learn.py) | A net that learns from games against itself in three minutes, with PyTorch. | see its first lines |
| [`python/gym_env.py`](python/gym_env.py) | An environment for [Gymnasium](https://gymnasium.farama.org), for learners that you already have. | 85% in short duels against `random`, after a few minutes with MaskablePPO |
| [`own_agent.rs`](../crates/longroad/examples/own_agent.rs) | An agent in Rust that looks one move ahead. | 25.5% against three `greedy` |

A game has four players here, so 25% is what an equal player wins.

## Let a bot play

A bot is any program that reads questions from its input and writes moves to its output, one line
each. The command line tool starts it and plays with it. From the folder of the bot:

```sh
longroad check "bot:python bot.py"                      # does it answer everything correctly?
longroad match "bot:python bot.py" greedy --sets 50     # how good is it?
longroad serve --bot mine="bot:python bot.py"           # play against it in the browser
```

`python bot.py` and `node bot.mjs` read [`geometry.json`](geometry.json), which says which corners
and edges belong to which hex. It is the same for every game, and `longroad geometry` prints it.

With the Python package, a bot is a function from a question to a move, and there is no program to
start:

```python
import longroad


def bot(question):
    return question["legal"][0]


print(longroad.match(bot, "random", sets=50)["win_rate"])
```

More about it: [bots](../docs/bots.md), [what is in a question](../docs/protocol.md),
[the Python package](../docs/python.md), [measuring](../docs/evaluation.md).
