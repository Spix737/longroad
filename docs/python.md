# The Python package

```sh
pip install numpy
pip install longroad --no-index --find-links https://github.com/Spix737/longroad/releases/expanded_assets/v0.1.0
```

It needs Python 3.10 or newer on Windows, macOS or Linux, and brings the engine and all agents along.
The only other package it needs is NumPy. To build it from the source, see
[Building it all](architecture.md#building).

This page is a tour. Every class and function has a docstring, and the types are declared, so your
editor can complete and check them.

## Games

```python
import longroad

game = longroad.Game("duel", seed=7)        # or "classic", or a dictionary like longroad.CLASSIC
game.legal                                  # ['settlement 0', 'settlement 1', ...]
game.play("settlement 40")                  # by its text, or by its place in game.legal
game.seat, game.turn, game.over             # who decides now, turns finished, whether it is over
game.position(seat=0)                       # what seat 0 sees; without a seat, all cards are open
```

A setup and a seed fix the board, the dice and the cards. The same seed is the same game here, on
the command line and in the browser. [Formats](protocol.md) describes positions and moves.

For a game with other rules, change the dictionary:

```python
short = longroad.DUEL | {"rules": longroad.DUEL["rules"] | {"vp_to_win": 8}}
three = {"players": 3}
```

`game.link()` is a link that shows the game in the browser, and `Game.from_code` takes such a link
or its last part.

## Agents

```python
bot = longroad.Agent("policy")
while not game.over:
    game.play(bot.choose(game))
print(game.winner, game.link())
```

`longroad.agents()` lists the agents with their options, which follow the name:
`"search:seconds=0.5,threads=4"`. An agent sees only what its seat may see.

Wherever an agent is wanted, a function will do as well. It gets [a question](protocol.md#questions)
and returns a move, or the place of one in the list of legal moves.

## Looking ahead

```python
game = longroad.Game("classic", seed=7)
ahead = game.copy()
ahead.play("settlement 10")
ahead.play_out("greedy", times=100)         # an array with the winner of each game
```

A game knows all cards and the dice to come, and so does its copy. For a search that does not peek,
start from what a seat may know:

- `game.deal(seat, seed)` is a game that could be this one, as far as that seat knows, with other
  dice. `Game.from_question(question, seed)` makes the same from a question.
- `play_out(..., seat=0)` deals anew for every playout.
- `game.outcomes(move)` lists what a move leaves to chance, with probabilities, and
  `game.play(move, chance=x)` plays it with one of these outcomes.

## Matches

```python
result = longroad.match("apex", "greedy", sets=100)
result["win_rate"], result["adjusted"], result["elo"]
```

Every set is one seed, played once with the candidate in each seat. `adjusted` is the result without
luck. [Measuring](evaluation.md) says what that means. Matches run on all cores unless you say
`threads=4`, but functions in Python take turns: Python runs one at a time.

## Many games at once

For learners. All games wait for a decision, you answer all of them at once, and every game goes on
to its next decision:

```python
import numpy as np

env = longroad.VecEnv("duel", games=256, luck="usual")
rows = env.decisions("basic")               # context, board, moves, places, offsets: NumPy arrays
chosen = np.zeros(len(env), int)            # a choice for each game
after = env.step(chosen)                    # over, outcome, turns, luck
```

`luck="usual"` works in duels and reports how lucky each player was, to take it out of the outcomes.
[`examples/python/learn.py`](../examples/python/learn.py) learns to play this way, and
[training](training.md) explains the arrays. If your learner wants an environment of
[Gymnasium](https://gymnasium.farama.org) with a fixed list of actions, take
[`examples/python/gym_env.py`](../examples/python/gym_env.py).

## Nets

```python
net = longroad.Net("duel-policy")           # one of longroad.nets(), or a .safetensors file
arrays = net.arrays()                       # the parameters, with PyTorch's names
...                                         # change them, or train them
mine = longroad.Net.from_arrays(arrays, net.notes)
longroad.add_net("mine", mine)
longroad.match("policy:net=mine", "policy", "duel")
```

The notes say which kind of net it is, for how many players, by whom and under which licence. Change
them with the net.

[`training/longroad_train/nets.py`](../training/longroad_train/nets.py) has the same nets in PyTorch.
