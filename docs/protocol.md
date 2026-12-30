# Formats

Longroad speaks JSON with everything outside of it: with bots, with other programs, with its own
website. This page describes

- [questions](#questions), which bots get for every decision, and [moves](#moves), their answers;
- [the numbers of places on the board](#places);
- [asking Longroad's agents](#asking-the-agents) from another program;
- [saved games](#games) and their codes;
- [sessions](#sessions), the requests behind the website.

For writing a bot, start with [bots](bots.md) and come back here to look things up.

## Order

Lists by resource are always **wood, brick, sheep, wheat, ore**. Lists by development card are
always **knight, victory point, road building, year of plenty, monopoly**. Hexes, corners, edges
and seats are numbers from 0. Seats are in the order of their turns, and seat 0 begins.

## Questions

A bot gets one line of JSON for every decision, and answers with one line. This is a question from
a game for four, shortened where it says `…`:

```json
{
  "version": 1,
  "game": "1/1",
  "setup": {
    "board": "standard",
    "players": 4,
    "rules": {"vp_to_win": 10, "discard_limit": 7, "friendly_vp": 0, "balanced_dice": false,
              "max_turns": 600, "max_proposals": 3}
  },
  "board": {
    "resources": ["brick", "wood", "ore", "wood", "brick", "wood", "desert", "sheep", "…"],
    "numbers": [6, 2, 5, 4, 11, 5, 0, 10, "…"],
    "harbours": [{"vertices": [25, 26], "trades": "ore"}, {"vertices": [38, 39], "trades": "any"}, "…"]
  },
  "position": {
    "me": 1, "phase": "robber", "to_move": 1, "turn_player": 1, "turn": 13,
    "winner": null, "over": false,
    "last_roll": 7, "has_rolled": true, "card_played": false, "free_roads": 0,
    "robber": 0,
    "players": [
      {"points": 3, "cards": 3, "hand": null, "expected": [0.0, 0.0, 0.0, 2.0, 1.0],
       "development": 0, "development_hand": null, "bought": null, "playable": null,
       "played": [0, 0, 0, 0, 0],
       "settlements": [13, 17, 41], "cities": [], "roads": [15, 51, 52], "road_length": 2,
       "rates": [4, 4, 4, 4, 4], "to_discard": 0},
      {"points": 2, "cards": 5, "hand": [1, 3, 1, 0, 0], "expected": [1.0, 3.0, 1.0, 0.0, 0.0],
       "development": 0, "development_hand": [0, 0, 0, 0, 0], "bought": [0, 0, 0, 0, 0],
       "playable": [0, 0, 0, 0, 0], "played": [0, 0, 0, 0, 0],
       "settlements": [0, 6], "cities": [], "roads": [4, 9], "road_length": 1,
       "rates": [4, 4, 4, 4, 4], "to_discard": 0},
      "…"
    ],
    "longest_road": null, "largest_army": null,
    "bank": [18, 13, 18, 12, 16], "deck": 25, "unseen": [14, 5, 2, 2, 2],
    "offer": null, "offers_left": 3,
    "odds": [0.028, 0.056, 0.083, 0.111, 0.139, 0.167, 0.139, 0.111, 0.083, 0.056, 0.028],
    "dice": null
  },
  "legal": ["robber 1", "robber 2 3", "robber 2 2", "robber 3 2", "…"]
}
```

| Field | What it is |
|---|---|
| `version` | Of this format. It changes only when old bots would no longer understand it. New fields can appear at any time. |
| `game` | The same for all questions of one seat in one game, for bots that remember something. |
| `setup` | The number of players and the [rules](rules.md) of this table. |
| `board` | Resources and numbers of the 19 hexes, the desert with number 0, and the nine harbours with the resource that each trades 2 for 1, or `any` for 3 for 1. |
| `position` | What the seat sees. See below. |
| `legal` | All legal moves, except offers to other players, which are too many to list. |

There is no list of what happened before. What the public record says about the others' hands is
worked out for you, in `expected`.

### The position

| Field | What it is |
|---|---|
| `me`, `to_move` | The seat that sees this, and the one that must decide. In a question they are the same. |
| `turn_player`, `turn` | Whose turn it is, and how many turns are over. Others than that player discard and answer offers. |
| `phase` | `setup settlement`, `setup road`, `before the roll`, `main`, `discard`, `robber`, `road building`, `trade answers`, `trade choice` or `over`. |
| `last_roll`, `has_rolled` | The sum of the last roll, and whether it was in this turn. |
| `card_played` | A development card has been played in this turn. |
| `free_roads` | Roads that a road building card still pays for. |
| `robber` | The hex it is on. |
| `players` | See below. |
| `longest_road`, `largest_army` | The seats that have them, or `null`. |
| `bank` | Its resource cards. |
| `deck`, `unseen` | Development cards left to buy, and all those by kind that this seat has not seen: in the deck, and hidden in other hands. |
| `offer` | An open offer: what the player whose turn it is gives (`give`) and gets (`get`), and who has `accepted`. |
| `offers_left` | Offers that the player may still make in this turn. |
| `odds` | Of the sums 2 to 12 in the next roll. |
| `dice` | For balanced dice, what they remember: cards `left` of each sum, the `recent` sums with the newest first, the `sevens` of each seat, and how many sevens in a row (`run`) one seat (`run_seat`) rolled. All of it is public. |
| `winner`, `over` | Set at the end. A game that is over without a winner is a draw. |

### A player

| Field | What it is |
|---|---|
| `points` | Victory points. Your own include your hidden ones. |
| `cards`, `hand` | The number of resource cards, and which. `null`: hidden from you. |
| `expected` | The hand by resource that the public record suggests, with fractions. Exact until somebody steals. |
| `development`, `development_hand` | The number of unplayed development cards, and which. |
| `bought`, `playable` | Of your cards: those bought this turn, and those you may play now. |
| `played` | Development cards played, by kind. |
| `settlements`, `cities`, `roads` | Their corners and edges. |
| `road_length` | Of the longest road. |
| `rates` | Cards that the bank takes for one, by resource. |
| `to_discard` | Cards still to discard. |

## Moves

A bot answers with the text of a move, or with its place in `legal`, from 0.

| Move | Meaning |
|---|---|
| `roll`, `end` | Roll the dice. End the turn. |
| `settlement 12`, `city 12` | On a corner. |
| `road 30` | On an edge. |
| `buy` | A development card. |
| `knight`, `roadbuilding` | Play the card. Then come the robber, or two free roads. |
| `plenty wood ore`, `plenty wood` | Year of plenty: two cards, or one if the bank has no more. |
| `monopoly wheat` | |
| `bank wood ore` | Trade with the bank or a harbour: give wood, at your best rate, and get one ore. |
| `robber 7 2`, `robber 7` | Move the robber to hex 7 and steal from seat 2, or from nobody. |
| `discard sheep` | One card at a time. |
| `offer 1wood+1brick for 1ore` | Offer a trade to everybody. Possible in the phase `main` while there are `offers_left`, although `legal` does not list it. |
| `accept`, `reject` | Answer an offer. |
| `trade 2`, `cancel` | Trade with seat 2, one of those who have accepted, or with nobody. |

A move that is not legal counts as a fault, and the first move in `legal` is played instead.
`longroad match` and `longroad check` say how many faults a bot has made. An answer that is no move
at all, or a bot that stops, ends the match with an error. There is no time limit.

## Places

`longroad geometry` prints where everything is. It is the same for every game:

| Field | What it is |
|---|---|
| `hexes`, `vertices`, `harbours` | The centres of the hexes, the corners, and the harbours, which lie in the sea, as `[x, y]`. y goes down, and the sides of a hex have length 1. |
| `edges` | The two corners of every edge. |
| `hex_vertices` | The six corners of every hex, clockwise from the top. |

[`examples/geometry.json`](../examples/geometry.json) is a copy. In Python it is
`longroad.geometry()`.

## Asking the agents

It also works the other way round. `longroad bot AGENT` reads questions in this format and writes
the agent's moves, so your program can play against Longroad's agents, or ask them for advice:

```sh
longroad bot apex < questions.jsonl
```

In Python that is `longroad.Agent("apex").answer(question)`, and `longroad.Game.from_question` makes
a game from a question that you can play on. Your program need not fill in everything:

- `version`, `game` and `legal` may be missing. Without `legal`, everything that the rules allow is
  considered.
- In the position these are needed: `me`, `phase`, `to_move`, `turn_player`, `turn`, `has_rolled`,
  `card_played`, `robber`, `players`, `longest_road`, `largest_army`, `bank`, `deck`.
- For each player these are needed: `cards`, `development`, `played`, `settlements`, `cities`,
  `roads`, and for the seat that decides also `hand` and `development_hand`.
- `expected` is worth filling in. Without it an agent guesses from the buildings, and `apex` is
  about 70 Elo weaker at a table for four.

A question that cannot be true of a game is refused with the reason, for example when the bank and
the players do not have 95 resource cards together. The Catanatron
[connection](../integrations/catanatron) is a complete example.

## Games

A game is its setup, its seed and its moves. The seed fixes the board, the dice, the development
cards and what is stolen, on every computer.

```json
{
  "setup": {"board": "standard", "players": 4, "rules": {"vp_to_win": 10}},
  "seed": 7,
  "seats": ["apex", "greedy", "greedy", "greedy"],
  "moves": ["settlement 40", "road 57", "…"]
}
```

Rules that are left out are those of the classic game.

`longroad play … --json` prints one, and `longroad replay FILE.json` shows it. The same game as a
short text is its **code**, which is what the links of the website contain. `longroad replay` takes
codes and links too, and Python has `game.code()` and `Game.from_code`.

The code is base64 without padding and with `-` and `_`. Its bytes are:

1. the version, 1;
2. the setup: 0 for the classic game, 1 for the duel, or 255, a length and the setup as JSON;
3. the seed;
4. the length of the seats' names, and the names with line feeds between them;
5. the number of moves;
6. for every move with a choice, its place in the list of possible moves. An offer that is not in
   the list is the length of the list and ten bytes, what is given and what is wanted.

Numbers are in groups of seven bits, the lowest first, with the eighth bit set in all but the last
(LEB128).

## Sessions

The website and `longroad serve` drive their games with JSON requests. So can a user interface of
your own: in Python through `longroad.Session().ask({...})`, in Rust through
`protocol::Session`, in the browser through the WebAssembly module, and over HTTP from
`longroad serve`, with `POST /api/session/NAME` and any NAME for a game. (The server answers only
pages that it served itself and programs on this computer.)

```python
session = longroad.Session()
session.ask({"do": "new", "setup": longroad.DUEL, "seed": 5, "seats": ["human", "policy"]})
session.ask({"do": "view", "seat": 0})
session.ask({"do": "play", "move": "settlement 40", "seat": 0})
```

| `do` | Fields | What it does |
|---|---|---|
| `new` | `setup`, `seed`, `seats` | Starts a game. A seat is `human` or an agent. |
| `open` | `game`, `seats`? | Goes on with a saved game or a code. |
| `view` | `seat`, `at`? | What a seat sees. `null` is a spectator who sees everything. |
| `think` | | The bot to move chooses a move, which is not played yet. |
| `play` | `move`, `seat` | Plays a move, and answers with what `seat` saw of it. |
| `events` | `seat`, `from` | What `seat` saw of all moves from a number on. |
| `undo` | `keep`, `seat` | Takes back all moves but the first `keep`. |
| `chances` | `seat`, `at`? | Everybody's chance to win, as far as `seat` can know. |
| `advise` | `at`?, `also`?, `seconds`? | The best agent's opinion of the moves, best first. |
| `luck` | `at` | What chance gave each seat with one move. |
| `save` | | The game, and its code. |
| `geometry` | | The places on the board. |
| `search`, `step`, `jobs`, `run`, `take` | | A search in small steps, which the website spreads over several workers. See [`session.rs`](../crates/longroad/src/protocol/session.rs). |

`at` asks about the position after so many moves instead of the present one. Every answer is
`{"ok": …}` or `{"error": "what is wrong"}`; in Python, an error is an exception.
