# Training

The nets that Longroad's agents use were made with the four programs in [`training/`](../training).
This page says what each one does, what to expect from it, and how to train something of your own.

| Net | Used by | Trainer |
|---|---|---|
| `duel-policy`: scores every legal move | `policy`, `search` | `longroad_train.ppo` |
| `duel-critic`: the chance to win when all cards are open | `search`, the trainer | `longroad_train.ppo` |
| `apex-four-1` to `-4`, `apex-two-1` to `-4`: everybody's chance to win | `apex` | `longroad_train.values` |
| `duel-luck`: how lucky a roll, a card or a theft was | matches and training | `longroad_train.luck` |

Install the package and PyTorch, and run everything from the folder `training`:

```sh
pip install numpy
pip install longroad --no-index --find-links https://github.com/Spix737/longroad/releases/expanded_assets/v0.1.1
pip install torch        # with CUDA if you have such a GPU: https://pytorch.org/get-started
cd training
```

## A first run, on a processor, in twenty minutes

```sh
python -m longroad_train.imitate runs/first --agent apex --games 1200 --rate 0.4 --width 32 --rounds 2
python -m longroad_train.ppo runs/small --policy runs/first/policy.safetensors \
    --critic runs/first/critic.safetensors --iterations 60 --games 1024 --measure-every 20 --sets 400
```

The first command plays 1,200 duels between two `apex` and teaches a small net their moves. It
foretells about 60% of the moves in games it has not seen. The second lets that net play itself.
This is what it did on four slow threads:

| Iterations | Minutes | Wins against the net it started from |
|---|---|---|
| 20 | 5 | 67% |
| 40 | 11 | 78% |
| 60 | 16 | 85% |

It is not a good player yet: it won 18% of its games against `apex`. But you have seen the whole
way, and the way to a good one is the same with more games, a bigger net and more time.

To start from nothing, imitate the agent `random`.

## A net for tables of four

`--setup classic` trains for four players, and a setup as JSON such as `'{"players": 3}'` for any
other game:

```sh
python -m longroad_train.imitate runs/four --agent race --setup classic \
    --games 1200 --rate 0.4 --width 32 --rounds 2
python -m longroad_train.ppo runs/four-ppo --setup classic --policy runs/four/policy.safetensors \
    --critic runs/four/critic.safetensors --iterations 30 --games 256 --lr 8e-4 \
    --measure-every 10 --sets 100
```

This is all that we have tried, and it took seven and eleven minutes on three slow threads. After the
first command the net won 16% ± 3 of its games against three `race`, and 32% ± 4 after the second.
On a ladder with the other agents it is level with `race`, and needs 0.03 ms for a move instead of
1.1. `apex` is still far better than both. What a larger net makes of more games, nobody knows yet.

## Going on from the duel agent

```sh
python -m longroad_train.ppo runs/mine
```

An iteration plays 8,192 duels and learns from them while the next ones are played. On a PC with a
Ryzen 5 9600X and a GTX 1070 that takes a little over 20 seconds. The processor is what limits it:
the graphics card is done after 14.

The nets we ship came out of a chain of such runs. The last one had 3,408 iterations, that is 28
million games, in 20 hours on that computer, and won 51.2% of 80,000 games against the net it
started from. That is what progress looks like at this level, so measure with many games:

```sh
longroad test policy:net=runs/mine/policy.safetensors policy --duel --low 0 --high 5
```

`longroad test` plays until it is clear whether the new net is better
([how that works](evaluation.md)). What the log says while it runs:

- **won X of Y against rivals**: a fifth of the games are against older versions. In duels it should
  be above half. At a table for four a quarter would be equal, and a young net wins fewer: it draws
  its moves by chance, while the first version always plays its favourite.
- **KL**: how far an iteration moved the policy. In the run that made our nets it was around 0.001.
  It drops after the first 100 steps, when the optimiser changes from Adam to SOAP. Small nets may
  learn faster with a larger `--lr`. An iteration that goes beyond `--most-kl` is cut short.
- **entropy**: how undecided the policy is. It should fall slowly and never to 0.
- **critic explains**: the share of the outcomes that the critic foresees.
- **against the first policy**: every 100 iterations, in 4,000 games. The numbers in between say
  little about strength.

Ctrl+C stops, and the same command goes on.

## How the self-play trainer works

It is proximal policy optimisation, as in many textbooks, with some changes.

**The only reward is the outcome.** Rewards for points or buildings teach a policy to collect them.

**Luck is taken out.** Most of what decides a game is dice. After each roll, card drawn and card
stolen, the net `duel-luck` says how much better or worse than average the outcome was. The sum of
that is taken away from the outcome that the policy learns from. It is zero on average, so the
policy learns the same thing, from outcomes with much less noise. In our test the same games taught
1.7 times as much. `--luck none` turns it off. At larger tables it is off, and `--luck apex` turns it
on. There the games take twice as long, and in [a short run](#a-net-for-tables-of-four) it made no
difference.

**The critic sees all cards**, the policy only its own and what is public. That is no peeking: the
critic is used only in training and in searches, where the cards are known or made up.

**Most decisions teach nothing**, because the right move is clear. Playing is cheap and learning is
expensive, so the decisions are drawn twice: first by how undecided the policy was, then by how hard
each would push the policy. One that was kept with probability q counts 1/q, so what the policy
learns stays the same on average. `--keep 0.5` is the share that the second draw leaves.

**The games are played by rounded nets.** Their parameters are bytes, and self-play is a third faster.
A rounded policy prefers another move in one decision of 200. That does no harm, because every
decision is weighed by how much likelier the learning policy is to make it than the one that played.

**The optimiser is SOAP** ([Vyas et al., 2024](https://arxiv.org/abs/2409.11321)). Together with the
critic that sees all cards it won 50.4% of 200,000 games against Adam with a critic that does not,
after the same 160 iterations.

**The learning rate falls at the end**, to an eighth over the last fifth of the run. Our last run
stood still for hundreds of iterations and gained again as soon as the rate fell. The nets that are
saved are running means of the weights.

**Rivals from the past** play a fifth of the games: the last ten snapshots and the first policy.

**The policy reads "full", the critic "hidden".** These are the names of
[encodings of the position](#what-a-net-reads).

## The value nets of Apex

```sh
python -m longroad_train.values runs/values --players 4 --start apex-four-1 apex-four-2 apex-four-3 apex-four-4
```

`apex` needs a judge of positions: how likely is each player to win? In every round it plays 9,000
games against copies of itself and other agents. At some decisions each of the moves it considers is
tried, and the game goes on from there. After 16 turns the present nets judge the outcome. Four nets
of different shapes learn from these labels, and their mean is better than each of them. An `apex`
with the new nets then meets one with the old, and the better one plays the next round. Without
`--start` the first round is played by the agent `race`, which needs no nets.

A round takes roughly one to two hours on 12 threads, nearly all of it for playing.

## The luck net

```sh
python -m longroad_train.luck runs/luck
```

A policy plays itself, the critic judges every outcome of every chance event, and a small net learns
to say the same from one look at the position before. It is 20 times as fast as the critic. You need
a new one only if your players value things very differently, or if you change the rules.

## A net of your own

`policy` and `search` can run any graph net of the shape in
[`net/graph.rs`](../crates/longroad/src/net/graph.rs), with other sizes too:
`longroad_train.nets.GraphNet` is the same net in PyTorch, and `to_engine()` makes the engine's from
it. For anything else, write your own loop and let your player join as
[a bot](bots.md):

- `longroad.VecEnv` is many games side by side. It asks for one decision a game and gives back who
  won and how much luck there was. [`examples/python/learn.py`](../examples/python/learn.py) is a
  whole learner with it, on one page.
- `longroad.demos` gives the decisions of any agent, `longroad.self_play` those of a graph net with
  advantages, `longroad.labels` positions with everybody's chances. Their options are
  [below](#options-of-the-data-functions).

### What a net reads

`longroad.encoding()` describes all of it, and the comments in
[`net/encode.rs`](../crates/longroad/src/net/encode.rs) say what every number is. A decision becomes

- `context`: the numbers that are not on the map, such as hands, points, bank and dice;
- `board`: a few bytes for each of the 19 hexes, 54 corners and 72 edges;
- `moves`: 42 numbers for each legal move, and `places`: where on the map it acts.

There are four levels of detail. `basic` says who owns what and how fast everybody could win. `odds`
adds what the next roll is likely to pay, and where everybody can build. `full` adds distances,
longest roads and whom the robber would hurt. `hidden` adds the cards that the others really hold,
which is for critics only. The first three contain nothing that the player may not know.

The engine and PyTorch give the same numbers for the same net. A test holds them to it.

### Options of the data functions

`self_play(keep={...})` says which decisions come back. The usual values are in brackets.

| Option | Meaning |
|---|---|
| `least` (0.1), `scale` (3) | The first draw keeps a decision with probability `least + scale * sqrt(1 - sum of p²)`, where p are the policy's probabilities of the moves. |
| `share` (0.5) | How much of that the second draw leaves. 1 keeps all. |
| `share_least` (0.025) | The smallest probability in the second draw. |
| `entropy` (0.003) | The weight of the entropy bonus in your loss, which the second draw takes into account. |
| `critic_rows` (200,000) | Rows for the critic, drawn evenly. |

`labels(rates={...})` says what is looked at:

| Option | Meaning |
|---|---|
| `playouts` (1) | From every position. |
| `horizon` (16) | Turns after which a playout is cut and the `judge` says who is ahead. 0 plays to the end. |
| `before_roll` (0.1) | The share of positions before a roll that are played on from. |
| `main` (0.1), `main_late` (0.25), `late_points` (7) | The share of the learner's decisions in the main phase whose moves are compared. `main_late` holds from the moment somebody has `late_points` points. |
| `setup` (0.5), `robber` (0.3) | The same in the setup and for the robber. |
| `moves` ([8, 8, 6]) | Moves compared at most: in the main phase, in the setup, for the robber. |

## What we have tried

Many ideas did not work, or not for us. [Ideas](ideas.md) lists them with what we measured, next to
what we would try next.
