# The nets

| File | Used by | What it is | Numbers | Licence |
|---|---|---|---|---|
| `duel-policy` | `policy`, `search` | Chooses moves in duels. | 301,925 | CC BY-NC 4.0 |
| `duel-critic` | `search` | Says who is winning a duel. Sees the hidden cards. | 445,787 | CC BY-NC 4.0 |
| `duel-luck` | `search`, matches | Says how lucky a roll, card or theft was. | 113,865 | CC BY-NC 4.0 |
| `duel-free` | on request | An older and smaller policy for duels. | 107,421 | MIT |
| `apex-four-1` to `-4` | `apex` | Say who is winning, for three and four players. | 19,000 to 54,000 each | MIT |
| `apex-two-1` to `-4` | `apex` | The same for two. | 19,000 to 54,000 each | MIT |

**The three nets under CC BY-NC 4.0 are not for commercial use.** The program uses them in duels unless
told otherwise. Without them: `policy:net=duel-free` plays, and `--judge none` or `--judge apex`
measures. `apex` never uses them.

## Where they come from

**`duel-policy`, `duel-critic`, `duel-luck`.** A graph net first learned to imitate the
[HexN Duel Corpus](https://huggingface.co/datasets/brsm/hexn-duel-corpus): 105,000 duels between strong
programs, published by brsm under CC BY-NC 4.0, among them games of catanrl-v2 by mcrco. Then it
learned by playing itself and its earlier versions: 28 million games in the last and longest run, on
one PC. The critic and the luck net learned from such games too. Because of how this line began, its
nets carry the corpus's licence and this credit. If you share them, or nets that you trained from
them, do the same.

**`duel-free`.** The best net of our own earlier line, which never saw a game of others. `policy` beats
it in 70 of 100 duels.

**`apex-four`, `apex-two`.** Small nets on top of the race calculus. They learned in rounds: the agent
plays, and thousands of positions are played on after every move it considered there, many times,
with the same dice for each. The nets learn which of these moves won how often, and the next round
begins with them. The four-player nets had eight rounds, the last ones with 9,000 games and 800,000
positions each. The opponents were earlier versions, variants with other habits, and a player that
follows the value function of [Catanatron](https://github.com/bcollazo/catanatron).

## What they cannot do

- They know the two games on the [rules page](../docs/rules.md), and will misjudge others.
- They have only met programs. People play differently.
- `duel-policy` picks moves and does not check them. It overlooks things, most often in the first two
  settlements.
- `duel-critic` needs to know the hidden cards. In a real game it can only be asked about guesses, as
  `search` does.

## The format

[Safetensors](https://huggingface.co/docs/safetensors), with the names that PyTorch gives the
parameters. The header says what kind of net it is, for how many players, and its licence. Any
safetensors library reads them, and so does this one:

```python
net = longroad.Net("duel-policy")
net.notes       # {'author': …, 'kind': 'graph', 'license': 'CC-BY-NC-4.0', 'players': '2'}
net.arrays()    # the numbers, by PyTorch's names
```

`training/longroad_train/nets.py` has the same nets in PyTorch, and
[`net/graph.rs`](../crates/longroad/src/net/graph.rs) describes them in words. To use a file of your
own, give its path wherever a name is allowed: `policy:net=runs/mine/policy.safetensors`.

This folder is also a small crate, `longroad-weights`, which carries the files into the program and
the Python package.
