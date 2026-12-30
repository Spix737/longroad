# Results

How strong the agents are, what their parts are worth, how fast it all is, and how to
[add a bot of yours](#add-yours).

Next to every number is the command that it comes from. The same command plays the same games on
your computer. ± is the 95% interval. Win rates are
[without luck](evaluation.md#where-the-accuracy-comes-from), except in very uneven matches, where
simply counting is surer.

## Four players

10 points, ordinary dice, and trades between the players.

| Agent | Elo | Against three `apex` | Against three `race` |
|---|---|---|---|
| `apex` | 578 ± 30 | 25% | 63.0% ± 2.3 |
| `race` | 327 ± 33 | 10.1% ± 1.7 | 25% |
| `race:beam=2,depth=2` | 255 ± 33 | 5.0% ± 1.3 | 16.6% ± 1.6 |
| `greedy` | 0 | 0.7% ± 0.5 | 7.0% ± 1.4 |
| `random` | never won | 0% | 0% |

25% would be equal. The Elo comes from tables at which all of them met, with `greedy` at 0. The other
columns come from matches:

```sh
longroad ladder apex race race:beam=2,depth=2 random greedy --tables 1000
longroad match greedy apex --sets 250 --seed 1000000
```

### Against Catanatron

[Catanatron](https://github.com/bcollazo/catanatron) is the best-known open simulator of this game,
and `AB:2` the strongest of its bots.

| One `apex` against three `AB:2` | Games | Won |
|---|---|---|
| at Longroad's table | 1,000 | 81.9% ± 2.1 |
| at Catanatron's, by its rules | 200 | 82.5% ± 5.3 |

[Catanatron](../integrations/catanatron) has the commands, and says how the two tables differ.

## Two players

15 points, balanced dice and no trades: the rules of online duels.

| Agent | Elo | Against `policy` | Against `apex` |
|---|---|---|---|
| `search` | 767 ± 40 | 67.7% ± 3.2 | 94.0% ± 3.5 |
| `policy` | 638 ± 31 | 50% | 93.0% ± 1.5 |
| `policy:net=duel-free` | 487 ± 27 | 29.5% ± 2.0 | 80.9% ± 2.2 |
| `apex` | 253 ± 22 | 7.0% ± 1.5 | 50% |
| `race` | 39 ± 20 | 2.7% ± 1.0 | 23.0% ± 2.4 |
| `greedy` | 0 | 2.0% ± 0.9 | 22.4% ± 2.5 |
| `random` | −867 ± 111 | 0.7% ± 0.4 | 1.4% ± 0.5 |

```sh
longroad ladder policy policy:net=duel-free apex race random greedy --duel --tables 5000
longroad match apex policy --duel --sets 500 --seed 1000000
longroad match search policy --duel --sets 200
```

`search` is too slow for the ladder. Its Elo is that of `policy`, and what it won by in their match.

## What the parts are worth

Take something away from an agent, and let the rest of it play against the whole.

**Apex**, against three whole ones. At 25% the part would be worth nothing.

| Without | Won | Elo | Command |
|---|---|---|---|
| trading with the others | 8.6% ± 1.4 | −220 | `longroad match apex:trade.offers=0,trade.accept_margin=1 apex --sets 250` |
| its nets | 10.9% ± 1.7 | −173 | `longroad match apex:four= apex --sets 250` |
| counting the others' cards | 18.1% ± 1.8 | −72 | the program below |
| three of its four nets | 21.6% ± 1.0 | −33 | `longroad match apex:four=apex-four-1 apex --sets 1000` |
| looking at the next player's turn | 24.1% ± 1.0 | −9 | `longroad match apex:lookahead=0 apex --sets 1000` |

Trading is worth at least as much as all the nets, although Apex does it in the simplest way. The
look ahead takes nearly half of the time and hardly helps.

```python
import longroad

apex = longroad.Agent("apex")

def blind(question):
    """Apex without counting cards: it knows how many everybody holds, and not which."""
    for player in question["position"]["players"]:
        player["expected"] = [0] * 5
    return apex.answer(question)

print(longroad.match(blind, "apex", sets=250, seed=9000))
```

**Search**, against the policy that it searches with. At 50% it would be worth nothing.

| It searches | Won | Elo | Command |
|---|---|---|---|
| always | 67.7% ± 3.2 | +129 | `longroad match search policy --duel --sets 200` |
| only the first two settlements and roads | 58.7% ± 3.2 | +61 | `longroad match search:main.moves=1 policy --duel --sets 200` |
| only what comes after them | 58.6% ± 3.1 | +60 | `longroad match search:opening.moves=1 policy --duel --sets 200` |

The first two settlements are worth as much as everything after them, for less than a tenth of the
time.

## Speed

On a Ryzen 5 9600X, an ordinary processor with six cores:

| | |
|---|---|
| Games of random moves, four players | 10,000 a second on one core, 75,000 on all |
| The same in Catanatron 3.3.0, in Python | 55 a second on one core |
| A decision of `policy` | 0.07 ms |
| A decision of `apex` | 2.9 ms |
| A decision of `search` | 0.4 s |
| Self-play for training, in duels | 420 games a second on all cores |

`longroad bench` measures your computer.

## Other strong programs

There are others, and [HexN](https://hexn.brsm.dev) is probably the strongest of all. We have no
reliable numbers on how the agents here would do against it.

## Add yours

Play it against two of the agents, at a table for four or in duels:

```sh
longroad match "bot:python my_bot.py" apex --sets 250 --seed 1000000
longroad match "bot:python my_bot.py" race --sets 250 --seed 1000000
```

```sh
longroad match "bot:python my_bot.py" policy --duel --sets 500 --seed 1000000
longroad match "bot:python my_bot.py" apex --duel --sets 500 --seed 1000000
```

The seed gives everybody the same boards and dice as in the tables above. Please do not use it while
you work on the bot. If the bot is slow, play fewer sets.

Then add a row in a pull request, or start a
[discussion](https://github.com/Spix737/longroad/discussions) if you would rather not. Say what both
commands printed and how others can run the bot. If it is not public, say that.

| Bot | By | Table | Won against `apex` | Won against `race` or `policy` | Time for a decision |
|---|---|---|---|---|---|
| Yours? | | | | | |
