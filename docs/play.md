# Play

## In the browser

**[spix737.github.io/longroad](https://spix737.github.io/longroad/)** is free and needs no account.
The agents run inside your browser, so nothing about your games leaves your computer. Any browser
from the last few years will do, also on a phone.

There are two games:

- **Two players**: to 15 points, with the rules that online tables use one on one: even dice, a
  friendly robber, nine cards before a seven costs you half, and no trades with the opponent.
- **Four players**: to 10 points by the rules of the box, with trades.

[Rules](rules.md) has the details.

| | Two players | Four players |
|---|---|---|
| Easy | `greedy`: a few simple rules | `greedy` |
| Medium | `apex`: the four-player agent, away from home | `race`: plans whole turns by how fast they win |
| Hard | `policy`: a graph net that plays its first thought | `apex`: plans, trades and value nets |
| Hardest | `search`: the same net, and it plays its ideas out before it moves | |

### At the table

- **Hint** says what the strongest agent would play, and how good your other moves are.
- **Take back** undoes your last move. Games with hints or moves taken back do not count for your
  rating.
- The bar of **chances** shows how likely everybody is to win, by what you can know. It can be
  turned off in the settings, and so can **counting cards**.
- Keys: `Space` roll, `R` road, `S` settlement, `C` city, `D` development card, `T` trade, `E` end
  the turn, `H` hint, `Escape` put away.
- If you close the page, you can go on with your last game later.

### After the game

- **Luck**: how much the dice, the cards drawn and the thefts gave or took. You can lose a game that
  you played better.
- **Review**: go through the game move by move, with the chances at every point. For duels it also
  looks for the decisions that cost you most.
- **A link** to the game, for others. The whole game is in the link itself.
- **Your rating**, once you have a few games. Luck is taken out of it, so it settles sooner than one
  from wins and losses. It is on the scale of the levels, where the easiest one is 0.

## On your own computer

The same thing as one program, faster, and with your own bots at the table.

1. Download the file for your system from the
   [latest release](https://github.com/Spix737/longroad/releases/latest) and unpack it.
2. Double-click it, or start it in a terminal. Your browser opens the table.

The first time, your system may ask whether you trust a program that it does not know, because it is
not signed:

- **Windows**: "More info", then "Run anyway".
- **macOS**: run `xattr -d com.apple.quarantine longroad` in the folder once.
- **Linux**: `chmod +x longroad`, if it does not start.

If you have Rust, `cargo install --git https://github.com/Spix737/longroad longroad-cli` builds the
program, without the website in it. [Building it all](architecture.md#building) says how to get
that in.

```sh
longroad serve                                          # play in the browser
longroad serve --bot mine="bot:python my_bot.py"        # with your own bot as an opponent
longroad serve --bot deep="search:seconds=20,threads=8" # with any agent and its options
longroad serve --host 0.0.0.0                           # let others in your network play too
```

With `--bot` the new name appears among the opponents. `longroad agents` lists the agents and what
can be set.

Without a browser, `longroad play apex apex race greedy` plays one game and shows it, and
`longroad replay` shows a game move by move from its link or its file.

## Your own copy of the website

The site is a folder of files without a server behind it. `npm run build` in [`web/`](../web) makes
it, and any web space can hold it. See [Building it all](architecture.md#building).
