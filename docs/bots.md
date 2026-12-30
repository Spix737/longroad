# Write a bot

A bot gets a position and a list of moves, and answers with one of them. That is all. It never has to
know the rules, because it is only offered legal moves, and it never sees more than a player at the
table would.

There are three ways to write one:

| | How | Speed |
|---|---|---|
| [In any language](#in-any-language) | A program that reads questions and writes moves, a line each | 100 games in a second or two, for a simple bot |
| [In Python](#in-python) | A function | about the same |
| [In Rust](#in-rust) | A type with the trait `Agent` | whole matches in the time of a few moves |

## In any language

This is a whole bot:

```python
import json, sys

for line in sys.stdin:
    question = json.loads(line)
    print(question["legal"][0], flush=True)
```

It always takes the first move and will not win a game, but it plays. Save it as `my_bot.py`, and
see whether it answers correctly, how it does, and what it is like to play against:

```sh
longroad check "bot:python my_bot.py"
longroad match "bot:python my_bot.py" random --sets 50
longroad serve --bot mine="bot:python my_bot.py"
```

The words after `bot:` are the command that starts your program. [`examples/`](../examples) has
better bots to start from, in Python and JavaScript, and [the format of a question](protocol.md)
says what every field means.

Things to know:

- **Answers go to standard output, one line for each question**, and must be flushed. Print
  everything else to standard error; it appears in your terminal.
- **A program plays one seat of one game at a time**, and is kept for the next game. A match on eight
  threads starts eight copies. `question["game"]` changes with every game, if you want to remember
  something.
- **Offers of trades are not in `legal`**, because there are too many. In the phase `main`, while
  `position["offers_left"]` is above 0, you may answer something like `offer 1wood for 1ore`. When
  somebody else makes an offer, you are asked to `accept` or `reject`.
- **If you use random numbers, seed them from `question["game"]`.** Then the same match gives the
  same result again, and you can repeat a game that went wrong.
- **There is no time limit.** `longroad check` says how long your bot thinks.

## In Python

```sh
pip install numpy
pip install longroad --no-index --find-links https://github.com/Spix737/longroad/releases/expanded_assets/v0.1.1
```

With the [package](python.md), a bot is a function from the same question to a move:

```python
import longroad

CORNERS = longroad.geometry()["hex_vertices"]
WORTH = {"knight": 4, "buy": 3, "road": 2, "bank": 1}

def bot(question):
    numbers = question["board"]["numbers"]

    def value(move):
        kind, *rest = move.split()
        if kind in ("settlement", "city"):
            # The hexes around it, by how often their numbers are rolled.
            return 10 + sum(6 - abs(7 - n) for n, corners in zip(numbers, CORNERS) if n and int(rest[0]) in corners)
        return WORTH.get(kind, 0)

    return max(question["legal"], key=value)

result = longroad.match(bot, "random", sets=50)
print(result["wins"], "of", result["games"])
```

It won 127 of 200 games against three random players, where 50 would be even.

And it can look ahead with the engine. `Game.from_question` makes a game that could be the one going
on, with the hidden cards dealt at random. You can try moves in it, let quick agents play it to its
end, and see who wins:

```python
def search(question):
    me = question["position"]["me"]

    def chance(move):
        game = longroad.Game.from_question(question)
        game.play(move)
        if game.over:
            return game.winner == me
        return (game.play_out("greedy", 64) == me).mean()

    return max(question["legal"], key=chance)
```

These few lines won 19 of 32 games against three `greedy`, where 8 would be even. [`examples/python/search_bot.py`](../examples/python/search_bot.py)
does it with many deals of the hidden cards.

## In Rust

[`own_agent.rs`](../crates/longroad/examples/own_agent.rs) is a complete agent of about 40 lines that
tries every move and judges the position after it:

```sh
cargo run --release -p longroad --example own_agent
```

An agent gets an [`Observation`](../crates/longroad/src/game/observe.rs): a full `State`, in which
everything that this seat may not know is made up. So you can copy it and play on in it without ever
peeking. A game of random moves takes about 0.1 milliseconds.

To make your agent part of the program, with a name and options, add it to
[`agents/spec.rs`](../crates/longroad/src/agents/spec.rs).

## Is it any good?

Climb the ladder: `random`, `greedy`, `race`, `apex`, and in duels then `policy` and `search`.

```sh
longroad match "bot:python my_bot.py" race              # how strong is it?
longroad test  "bot:python my_bot.py" "bot:python my_old_bot.py"   # is it better than before?
longroad ladder "bot:python my_bot.py" race greedy random
```

`match` takes luck out of the result, and `test` stops as soon as the answer is clear.
[Measuring](evaluation.md) explains what the numbers mean and how not to fool yourself.

To find out why your bot loses, play against it with `longroad serve`, and open the review after the
game: it shows the moves that cost most.

If your bot beats one of ours, we would love to see it: [results](results.md) says how to add it.

## Bots from elsewhere

Players for [Catanatron](https://github.com/bcollazo/catanatron) can sit at Longroad's table
[without any change](../integrations/catanatron). And if you have a simulator or a website of your
own, `longroad bot AGENT` lets [Longroad's agents play there](protocol.md#asking-the-agents).
