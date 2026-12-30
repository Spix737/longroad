# Results

How strong the agents are, what their parts are worth, how fast it all is, and how to
[add a bot of yours](#add-yours).

Next to every number is the command that it comes from. The same command plays the same games on
your computer. ± is the 95% interval, and win rates are
[without luck](evaluation.md#where-the-accuracy-comes-from).

## Four players

10 points, ordinary dice, and trades between the players.

| Agent | Elo | Against three `apex` | Against three `race` |
|---|---|---|---|
| `apex` | {ladder4:apex} | 25% | {four_apex_race} |
| `race` | {ladder4:race} | {four_race_apex} | 25% |
| `race:beam=2,depth=2` | {ladder4:race:beam=2,depth=2} | {four_racebeam2depth2_apex} | {four_racebeam2depth2_race} |
| `greedy` | {ladder4:greedy} | {four_greedy_apex} | {four_greedy_race} |
| `random` | 0 | {four_random_apex} | {four_random_race} |

25% would be equal. The first column comes from tables at which all of them met, the others from
matches:

```sh
longroad ladder apex race race:beam=2,depth=2 greedy random --tables 500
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
| `search` | {ladder2:search} | 67.7% ± 3.2 | {duel_search_apex} |
| `policy` | {ladder2:policy} | 50% | {duel_policy_apex} |
| `policy:net=duel-free` | {ladder2:policy:net=duel-free} | {duel_policynetduel-free_policy} | {duel_policynetduel-free_apex} |
| `apex` | {ladder2:apex} | {duel_apex_policy} | 50% |
| `race` | {ladder2:race} | {duel_race_policy} | {duel_race_apex} |
| `greedy` | {ladder2:greedy} | {duel_greedy_policy} | {duel_greedy_apex} |
| `random` | 0 | {duel_random_policy} | {duel_random_apex} |

```sh
longroad ladder search policy policy:net=duel-free apex race greedy random --duel --tables 300
longroad match apex policy --duel --sets 500 --seed 1000000
longroad match search policy --duel --sets 200
```

## What the parts are worth

Take something away from an agent, and let the rest of it play against the whole.

**Apex**, against three whole ones. At 25% the part would be worth nothing.

| Without | Won | Elo | Command |
|---|---|---|---|
| trading with the others | 8.6% ± 1.4 | −220 | `longroad match apex:trade.offers=0,trade.accept_margin=1 apex` |
| its nets | {nonets} | {nonets:elo} | `longroad match apex:four= apex` |
| counting the others' cards | 18.1% ± 1.8 | −72 | the program below |
| three of its four nets | 21.6% ± 1.0 | −33 | `longroad match apex:four=apex-four-1 apex --sets 1000` |
| looking at the next player's turn | 24.1% ± 1.0 | −9 | `longroad match apex:lookahead=0 apex --sets 1000` |

Even with its simple trading, a player who does not trade has no chance among those who do. The look
ahead costs half of the time and hardly helps.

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
| only what comes after them | {middle} | {middle:elo} | `longroad match search:opening.moves=1 policy --duel --sets 200` |

## Speed

On a Ryzen 5 9600X, an ordinary processor with six cores:

| | |
|---|---|
| Games of random moves, four players | {speed:random1} a second on one core, {speed:random12} on all |
| A decision of `policy` | {speed:policy} ms |
| A decision of `apex` | {speed:apex} ms |
| A decision of `search` | {speed:search} s |
| Self-play for training, in duels | {speed:selfplay} games a second on all cores |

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
