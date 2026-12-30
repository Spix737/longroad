# Longroad

A fast simulator and strong agents for the classic board game of settlements, roads and trading that
most people know as CATAN, with everything it takes to build a better agent.

**[Play against them in your browser](https://spix737.github.io/longroad/)**, free and without an
account, or [download the program](https://github.com/Spix737/longroad/releases/latest) for Windows,
macOS and Linux.

<a href="https://spix737.github.io/longroad/">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/table-dark.png">
    <img src="docs/images/table-light.png" alt="A game against three copies of Apex. The board is in the middle, with three suggested moves below it. At the side are the cards that every player probably holds and everybody's chance of winning.">
  </picture>
</a>

Longroad began as one person's attempt to build the best player of this game. It is public so that
others can take it further, and need not begin by writing a simulator.

- **A simulator in Rust** that plays about 10,000 random games a second on one core. It never shows an
  agent a card that the agent could not know, and the same seed gives the same game on every system.
- **Agents to beat.** For four players [Apex](docs/agents.md#apex) plans whole turns, trades, and wins
  82% of its games against three copies of Catanatron's strongest bot. For two, a graph net that
  learned from 28 million games against itself, with a search on top.
- **[Bots in any language](docs/bots.md).** A bot reads a line and writes a line. In Python it is a
  function.
- **[Measuring that you can trust](docs/evaluation.md).** Everybody plays with the same dice, luck is
  taken out of the results, and a test stops when the answer is clear.
- **[Training](docs/training.md)** by self-play in PyTorch, on an ordinary PC with one graphics card.
- **[What worked and what did not](docs/ideas.md)**, and what is still to try.

## Start here

**Play on your own computer.** Download the [latest release](https://github.com/Spix737/longroad/releases/latest),
unpack it and start `longroad`. Your browser opens the table. [More about playing](docs/play.md)

**Write a bot.** This one builds what it can, and otherwise moves at random. Save it as `my_bot.py`:

```python
import json, random, sys

for line in sys.stdin:
    legal = json.loads(line)["legal"]
    builds = [move for move in legal if move.startswith(("road ", "settlement", "city", "buy"))]
    print(random.choice(builds or legal), flush=True)
```

Then see how it does, and play against it:

```sh
longroad match "bot:python my_bot.py" random        # 25%: no worse than the three others
longroad match "bot:python my_bot.py" greedy        # below 1%: there is something to do
longroad serve --bot mine="bot:python my_bot.py"
```

[More about bots](docs/bots.md) and [better ones to start from](examples)

**Use it from Python**, for Python 3.10 and newer:

```sh
pip install numpy
pip install longroad --no-index --find-links https://github.com/Spix737/longroad/releases/expanded_assets/v0.1.0
```

```python
import longroad

game = longroad.Game("classic", seed=1)
apex = longroad.Agent("apex")
while not game.over:
    game.play(apex.choose(game))
print(game.winner, game.link())       # watch it in the browser
```

[More about Python](docs/python.md)

**Train a net** that beats random play in minutes, and then a good one: [training](docs/training.md).

## How strong are they?

Elo, from tables at which every agent met all the others:

| Agent | Four players | Two players |
|---|---|---|
| `search` | | 906 |
| `policy` | | 774 |
| `apex` | 554 | 284 |
| `race` | 239 | 82 |
| `greedy` | 0 | 0 |
| `random` | never won | never won |

[Results](docs/results.md) has the details, and says how to add your bot.

## Documentation

| | |
|---|---|
| [Play](docs/play.md) | The website and the program |
| [Rules](docs/rules.md) | The game, and where the rules leave a choice |
| [Agents](docs/agents.md) | How each of them thinks |
| [Bots](docs/bots.md), [their format](docs/protocol.md) | Write one in any language |
| [Python](docs/python.md) | The package |
| [Training](docs/training.md) | Nets of your own |
| [Measuring](docs/evaluation.md) | Is it better? |
| [Results](docs/results.md) | Who is best, and what each part is worth |
| [Ideas](docs/ideas.md) | What to try next, what worked, what failed |
| [How it is built](docs/architecture.md) | The code, building and testing it |
| [Catanatron](integrations/catanatron) | Its bots here, and these agents there |

## Take part

Questions, ideas and results go into the
[discussions](https://github.com/Spix737/longroad/discussions), and mistakes into the
[issues](https://github.com/Spix737/longroad/issues). [Contributing](CONTRIBUTING.md) says how to send
changes. If you beat the agents here, with a program or in person, please tell everybody.

## Licence

The code is under the [MIT licence](LICENSE): use it as you like. So are the nets, except for three:
`duel-policy`, `duel-critic` and `duel-luck` are under
[CC BY-NC 4.0](weights/LICENSE-CC-BY-NC-4.0.txt), **not for commercial use**, because they began with
the [HexN Duel Corpus](https://huggingface.co/datasets/brsm/hexn-duel-corpus), which is under that
licence. [The nets](weights/README.md) says what that means, and how to do without them.

CATAN is a trademark of CATAN GmbH. This is an independent project: CATAN GmbH and CATAN Studio have
nothing to do with it, and nothing of theirs is in it.
