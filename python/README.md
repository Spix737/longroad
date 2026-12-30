# Longroad

A fast simulator of the classic board game of roads, settlements and trading, strong agents that
play it, and the tools to find out whether yours is better.

```python
import longroad

def bot(question):
    """The simplest bot there is: it always takes the first legal move."""
    return question["legal"][0]

print(longroad.match(bot, "random", sets=50)["win_rate"])
print(longroad.match("apex", "greedy", sets=50)["win_rate"])
```

- **Fast**: the engine is written in Rust and plays about 10,000 games of random moves a second on
  one core.
- **Strong**: `apex` for three and four players, and `search`, a graph net with a search, for two.
- **Fair**: agents see only what a player at the table would see.
- **Good at measuring**: the same dice for both sides, and results without the luck.
- **Made for learning**: many games side by side as NumPy arrays, and trainers in PyTorch in the
  repository.

Play against the agents in your browser: [spix737.github.io/longroad](https://spix737.github.io/longroad/).
Everything else is in [the repository](https://github.com/Spix737/longroad), with
[a tour of this package](https://github.com/Spix737/longroad/blob/main/docs/python.md).

The code is under the MIT licence. The nets of the two-player agents, `duel-policy`, `duel-critic`
and `duel-luck`, are for non-commercial use (CC BY-NC 4.0): see
[weights](https://github.com/Spix737/longroad/tree/main/weights).

This is a fan project. It has nothing to do with CATAN GmbH or CATAN Studio, and CATAN is their
trademark.
