# Rules

Longroad plays the well-known game of settlements, roads and trading on a board of 19 hexes, for two
to four players, by its official rules in English. This page has the game in short, and then
everything that the rules of the box leave open or that we do differently.

## The game in short

Each hex gives one resource: wood, brick, sheep, wheat or ore. The desert gives nothing. Every turn
begins with two dice. Each hex with that number pays one card to every settlement on its corners, and
two to every city. With the cards you build:

| | Cost | Points |
|---|---|---|
| Road | wood, brick | |
| Settlement | wood, brick, sheep, wheat | 1 |
| City, in place of a settlement | 2 wheat, 3 ore | 2 |
| Development card | sheep, wheat, ore | see below |

- Settlements stand at least two edges apart, and on your own road.
- With a **7** nobody gets cards. Whoever holds more than seven loses half of them. Then the player
  whose turn it is moves the robber to another hex, which pays nothing while it is there, and steals
  a card at random from somebody next to it.
- You trade four equal cards with the bank for one, three at a harbour with 3:1, and two of its kind
  at a harbour with a resource. You can also offer trades to the other players.
- Development cards: 14 **knights** (move the robber), 5 **victory points**, and two each of **road
  building** (two free roads), **year of plenty** (two cards from the bank) and **monopoly** (all
  cards of one kind from everybody). You can play one in a turn, also before the dice, but not one
  that you bought in the same turn.
- The **longest road** of at least five and the **largest army** of at least three knights give two
  points each, to one player.
- At the start everybody places two settlements with a road, in turn and then in reverse. The second
  one pays a card for each of its hexes.
- Whoever has ten points in their own turn wins.

## Two players: the duel

The rules of the box are for three and four. For two we use what online tables use:

- **15 points** to win.
- A seven halves hands of more than **nine** cards.
- **Friendly robber**: it cannot go to a hex that touches somebody with two or fewer open points,
  yourself included, unless no other hex is left.
- **Balanced dice**: sums come from a deck of the 36 rolls of two dice, which is shuffled again when
  twelve are left. Each of the last five rolls makes the same sum 34% less likely. Sevens are spread
  between the two players: who has had more than their share of them rolls fewer. All of this is
  public, and good players count it.
- **No trades** between the players. Whatever helps one of two hurts the other.

## What the rules leave open

- **Discarding** goes card by card, one player after the other, beginning with the one who rolled.
- **A short bank**: if it cannot pay everybody a resource, nobody gets any of it. If only one player
  is owed, they get what is left.
- **Year of plenty** gives one card if the bank has only one left.
- **Longest road**: a road is broken by somebody else's building on it. When the longest road is
  broken and several others are then equally long, nobody has the card until one is longer.
- **The robber** must move, and must steal if there is somebody with cards.
- **Offers** go to everybody at once. The others answer in turn, and the player picks one of those who
  accept, or nobody. There are no counter-offers, and three offers a turn at most.
- **A game without an end** is a draw after 600 turns. Among good players that does not happen.

## Changing the rules

All of these are options, in the program (`--points 12`), in Python (a dictionary) and in
[JSON](protocol.md):

| Rule | Classic | Duel | |
|---|---|---|---|
| `vp_to_win` | 10 | 15 | Points to win, 3 to 22. |
| `discard_limit` | 7 | 9 | A seven halves larger hands. |
| `friendly_vp` | 0 | 2 | The friendly robber protects players with this many open points. 0 turns it off. |
| `balanced_dice` | no | yes | |
| `max_proposals` | 3 | 0 | Offers in a turn. |
| `max_turns` | 600 | 600 | Then it is a draw. |

And so is the way boards are made. Resources and harbours are always shuffled. The kinds differ in
where the numbers go:

| Board | Numbers |
|---|---|
| `standard` | By the seed, the spiral from a random corner, or at random with no 6 or 8 next to each other. |
| `spiral` | The spiral of the rules, always from the same corner. |
| `balanced` | At random, with no 6 or 8 next to each other. |
| `random` | At random. |
| `mixed` | By the seed, one of the last three. |

The agents were trained for the two games above. They will play others, but not as well.

## Not included

Five and six players, other maps and the expansions.
