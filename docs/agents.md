# The agents

| Agent | Players | How it plays | Time for a decision |
|---|---|---|---|
| `random` | 2-4 | Any legal move, but nine times in ten something to build if it can. | |
| `greedy` | 2-4 | Builds the most valuable thing it can pay for. | about a microsecond |
| `race` | 2-4 | Plans whole turns by the race calculus. No nets. | 1.1 ms |
| `apex` | 2-4 | The same with value nets, and a look at the next turn. The strongest for three and four. | 2.9 ms |
| `policy` | 2 | Plays the first thought of a graph net. | 0.07 ms |
| `search` | 2 | The same net, and plays its ideas out. The strongest for two. | about 0.4 s |

The times are for one core of a Ryzen 5 9600X. [Results](results.md) says how strong they are.

An agent is written as its name with options: `apex:beam=12`, `search:seconds=2,threads=8`.
`longroad agents` lists them with their usual values.

None of them sees more than a player at the table would. None learns during a game.

## `greedy`

A page of rules: build a city, a settlement, a road towards the next good place, or buy a card; trade
with the bank only to complete one of them; rob whoever is ahead. It never trades with players. It is
quick, and a good first opponent for a new bot.

## `race`

It asks one question about a position: *who finishes first?* Every player is an economy that races to
the last point. For each of them it works out

1. how many cards of each kind a roll brings, what the bank takes for the others, and what is in the
   hand or probably in it;
2. a schedule: buy whatever promises the most points soonest, again and again, with the exact time
   until each thing can be paid;
3. from that the expected number of rolls to the end, with a spread around it;
4. everybody's chance to finish first.

In its turn it searches over whole turns, up to five actions deep, and plays the turn after which its
chance is best. It offers a trade when that helps it and, as far as it can tell, somebody else too.
The numbers in it were fitted to the results of games, and are all options:
[`eval/race.rs`](../crates/longroad/src/eval/race.rs).

## `apex`

The race calculus is a good guess and has its blind spots. Apex corrects it with four small nets that
read 80 numbers about each player, most of them from the race calculus, and say how likely each of
them is to win. The nets learned from games that went on from thousands of positions, once for each
move that Apex considered there ([training](training.md#the-value-nets-of-apex)).

It also looks further than `race`: its four best plans are judged again after the next player's turn,
for all eleven sums of the dice. And in the setup it plays the rest of the draft out in its head, with
the nets choosing for everybody.

`apex:four=NET+NET` plays with other nets, and `apex:four=` with none.

## `policy`

A graph net looks at the board as what it is: hexes, corners and edges that touch each other. In
three rounds each of them hears from its neighbours, and then every legal move gets a score. It has
300,000 parameters, and learned by playing tens of millions of duels against itself
([training](training.md#how-the-self-play-trainer-works)).
[`net/graph.rs`](../crates/longroad/src/net/graph.rs) describes it exactly.

It plays the move with the highest score. `policy:temperature=1` draws moves by their probability
instead, which makes games more varied and the play a little weaker. `policy:net=duel-free` uses an
older net, which is free for any use.

## `search`

The policy knows good moves and does not check them. `search` does. It takes the policy's twelve
favourites and lets them race:

1. It deals a world: the cards that it cannot see, drawn at random from what is possible.
2. It tries every favourite in the same world with the same dice. The policy plays on for both
   sides, and after 4, 8 and 12 turns a second net, the critic, says how good the position is. What
   the dice did on the way is taken out.
3. It repeats that with more worlds. Moves that are clearly behind drop out.
4. When one move is left, or after 256 worlds, it plays the best one. The policy's favourite stands
   unless another one is clearly better.

In the setup it looks further ahead, up to 32 turns.

`seconds` limits the time for a decision, and `threads` spreads it over several cores. Many more
worlds (`main.worlds`) add little: what the search can find out is limited by the policy that plays
it out.

The website runs the same search in your browser, on as many workers as your computer has cores to
spare.

## Bots

`bot:COMMAND` is a program of yours, in any language: [write a bot](bots.md).
