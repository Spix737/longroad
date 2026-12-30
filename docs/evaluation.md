# Measuring

Is my bot better than before? In a game full of dice that is hard to say. A change that wins 51 of
100 games instead of 50 is worth having, but in 100 games you will not see it. This page is about
seeing it anyway.

## Three commands

**How strong is it?** `match` plays the bot against copies of one opponent:

```
$ longroad match policy policy:net=duel-free --duel --sets 500
703 wins, 0 draws in 1000 games, in 3.9 s
win rate         70.3% ± 2.8  (50% would be equal)
without luck     69.8% ± 2.1  (as sure as 1.9 times as many games)
Elo difference   +145  (+129 to +163)
```

**Is it better?** `test` plays until that is clear, and no longer:

```
$ longroad test policy policy:net=duel-free --duel
is it +15 Elo or better, rather than +0 or worse? (wrong 5 times in 100)
63 wins, 0 draws in 96 games, in 0.4 s
...
yes: policy is better
```

**Who is where?** `ladder` seats several agents at mixed tables and rates them all:

```sh
longroad ladder apex race "bot:python my_bot.py" greedy
```

The last one named gets Elo 0. An agent that never wins gets no rating, because nobody can say how
far below the others it is. So give the ladder small steps.

All of them take `--duel`, `--players`, and the [rules](rules.md) of the table. Python has the first
one as `longroad.match`.

## Reading the numbers

**± is the 95% interval.** If you did everything again with other dice, the true strength would lie
inside it 95 times out of 100. Two bots whose intervals overlap may well be equally strong.

**Elo** turns a win rate into a distance, and works for any number of players: a player of strength
g wins with probability g / (g + the others' strengths), and Elo is 400 log10 g. At a table for four,
25% is 0 Elo, 40% is about +120, and 50% about +190. In duels it is the usual Elo.

**The opponents matter.** A win rate says how a bot does against that opponent, by those rules, and
nothing else. A bot can gain against `greedy` and lose against `apex`. Before you believe in a
change, measure it against two different opponents.

## Where the accuracy comes from

**Everybody gets the same luck.** A *set* is one seed, played once with the candidate in each seat:
two games in a duel, four at a table for four. Board, dice and cards are the same in all of them. A
board that favours the first seat then favours nobody. The error is worked out from whole sets,
because the games in one are not independent.

**The luck is taken out.** After every roll, card drawn and card stolen, a judge compares the
position with the average of all that could have come. The difference is luck. A game in which the
dice gave you 30% of a win counts as 0.7 of a win and not as a whole one. Here is the important part:
these differences are zero on average *whatever the judge thinks of the positions*. A bad judge
takes out less noise, but it cannot favour anyone. In duels this is worth about twice as many games.
At a table for four it is about 1.3 times as many.

`--judge none` turns it off, and `--judge` with the file of a net uses another judge.

**`test` stops early.** It is a sequential probability ratio test, as chess engines use: after every
set it asks how much likelier the results are if the bot is `--high` Elo better than if it is
`--low` better, and stops when the evidence is strong enough. Large differences need a few games,
and small ones thousands. You may look at it at any time, which you must not do with a `match`: if
you stop a match when the numbers look good, they will always look good.

## How many games?

This is the ± of the win rate for two bots of about the same strength, with the luck taken out:

| Games | Duel | Four players |
|---|---|---|
| 100 | ± 7 | ± 7.5 |
| 1,000 | ± 2.2 | ± 2.4 |
| 10,000 | ± 0.7 | ± 0.8 |
| 100,000 | ± 0.2 | ± 0.2 |

On one core, `greedy` plays about 3,000 games a second and `policy` about 70 duels. So 10,000 games
are a matter of minutes for quick agents. For slow ones, use `test`.

## How we fooled ourselves

All of these happened to us, and most of them cost days or weeks.

**The opponent saw hidden cards.** For months our yardstick was a player whose look-ahead copied the
whole game, the next development card included. It bought cards when the next one was a point. Here
an agent gets an observation in which hidden cards are made up, and tests hold the agents to it.

**The table changed.** A net trained at a table with trades played at one without, and went from 87%
to 4%. A number belongs to an opponent, a setup and a version of the rules. When you compare two
bots, measure both again, side by side.

**The dice were wrong.** Our first version of the balanced dice was not that of the online tables, and
for weeks nets learned to play for dice that do not exist. Check the rules before you train.

**The same hundred games.** On one set of a hundred boards, a long training run looked like it went
nowhere. On eight such sets it had gained 7.5 points. Confirm on seeds that you have not used before,
with `--seed`, whether the news is good or bad.

**One opponent.** Another way to choose the first settlements won one of our nets 8 more games in 100
against one opponent, and none against another.

**Only equal opponents.** We fitted the numbers of `race` to games between equals, and tested it in
such games. Nobody saw that it stopped building once it was far ahead, because it took the lead for
the win. A match against `random` shows it at once: a quarter of the duels never ended. What cured
that won 5 more games in 100 against its equals too. So play somebody weak now and then, and look at
the draws.

**Results that did not repeat.** Python goes through sets in another order every time it starts. 48
of 800 games against a Python bot ended differently from one run to the next. Longroad starts bots
with `PYTHONHASHSEED=0`, and `longroad check` tells you whether yours repeats itself.

**More time to think.** A slower bot is often stronger only because it is slower. Compare at equal
time, and say what a decision costs: `longroad check` prints it.
