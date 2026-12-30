# Catanatron

[Catanatron](https://github.com/bcollazo/catanatron) is a well-known simulator of the same game in
Python. Many bots have been measured against its alpha-beta player. This folder is one file,
[`longroad_catanatron.py`](longroad_catanatron.py), that connects the two programs both ways:

- players of Catanatron, also your own, play at Longroad's table;
- agents of Longroad play at Catanatron's table.

## Install

You need Python 3.11 or newer, and Catanatron from its source. The version on PyPI (3.2.1) is too
old for this.

```sh
pip install numpy
pip install longroad --no-index --find-links https://github.com/Spix737/longroad/releases/expanded_assets/v0.1.1
pip install "git+https://github.com/bcollazo/catanatron.git@41ba0db5bc9d95b13a32e1ed7710094382a3b87a"
```

That commit (version 3.3.0) is the one that the tests here run with. A newer one may work too.

## Catanatron's players at Longroad's table

```sh
longroad match apex "bot:python longroad_catanatron.py AB:2" --sets 25
longroad match "bot:python longroad_catanatron.py F" greedy --duel
longroad serve --bot alphabeta="bot:python longroad_catanatron.py AB:2"
```

What follows the file name is what `catanatron-play --players` takes: `AB:2` is alpha-beta with
depth 2, `F` the value function, `W` weighted random. For a player of your own, add
`--code my_players.py`, like at Catanatron's command line. The last command lets you play against
it in the browser.

In Python it is a function like any other bot:

```python
import longroad
from longroad_catanatron import CatanatronBot

print(longroad.match("apex", CatanatronBot("AB:2"), sets=5)["win_rate"])
```

The players get a `Game` of Catanatron that looks like the position, and choose from the moves that
both programs allow. Two things are different from home for them:

- **They do not see hidden cards.** Catanatron hands its players the whole game. Here the cards
  that a seat may not know are dealt at random before every decision.
- **They refuse offers of trades**, because Catanatron's own players cannot judge them. Give the
  program `--trades` if yours can.

## Longroad's agents at Catanatron's table

```sh
catanatron-play --code longroad_catanatron.py --players LR:apex,AB:2,AB:2,AB:2 --num 100
```

`LR` is an agent of Longroad, and what follows is its name with options, as `longroad agents` lists
them, for example `LR:race:beam=2`. `LR:policy` and `LR:search` are for two players. In Python:

```python
from catanatron import Color, Game
from catanatron.players.minimax import AlphaBetaPlayer
from longroad_catanatron import LongroadPlayer

game = Game([LongroadPlayer(Color.RED, "apex"), AlphaBetaPlayer(Color.BLUE)])
print(game.play())
```

They know only what a player at the table would know. They make no offers there.

## Where the rules differ

The board, its numbering and nearly all rules are the same. In tests the two programs play the
same games move by move, and differ only here:

| | Longroad | Catanatron 3.3.0 |
|---|---|---|
| Roads that end at somebody else's building | They count for the longest road. Nobody can build on past the building. | They do not count. Their owner may build on past the building if the road was there first. |
| Longest road is cut, and two others are equal | Nobody has it. | The first of them gets it. |
| The bank is short of a resource | A player who is alone in the claim gets what is left. | Nobody gets any. |
| Year of plenty when the bank does not have both cards | Any other pair, and a single card only if the bank has one card in all. | One of the two. |
| Friendly robber | Counts open points. Your own hexes are closed too. | Counts hidden points too. Your own hexes are open. |
| Discarding | Begins with the player who rolled. | Begins with the first seat. |
| Winning | In your own turn only. | Also in somebody else's turn. |
| A game without a winner | A draw after 600 turns. | Ends after 1000 turns. |

[The rules of Longroad](../../docs/rules.md) are the official ones, apart from what that page lists.

## How strong they are

| Match | Table | Games | Wins |
|---|---|---|---|
| `apex` against three `AB:2` | Longroad's, 4 players | 1,000 | 82.1% ± 2.5 |
| `apex` against three `AB:2` | Catanatron's, 4 players | 200 | 82.5% ± 5.3 |

25% is what an equal player wins. Nearly all of the time goes to Catanatron's players: a decision
of `AB:2` takes up to a second, one of `apex` about 3 thousandths of a second.

Longroad starts bots with `PYTHONHASHSEED=0`, because some decisions of Catanatron depend on the
order of Python's sets. So the same match always has the same result. Set it yourself for
`catanatron-play`.

## Licence

The files in this folder are under Longroad's MIT licence, and call Catanatron as a library without
containing any of it. Catanatron itself is under the GPL 3.0. If you pass on a program that
contains both, the GPL applies to the whole.

The tests: `python -m pytest`, with `pip install pytest` first.
