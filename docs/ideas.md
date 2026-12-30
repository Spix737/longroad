# Ideas

What is worth trying, what helped so far, and what did not. If you try something, please tell
everybody how it went, above all if it failed: open a
[discussion](https://github.com/Spix737/longroad/discussions), and add it here.

## Worth trying

Roughly in the order in which we would try them.

**A graph net for four players.** What made the duel agent strong, a graph net that learns from itself
and a search on top, has hardly been tried at a table for four. Our one attempt took 18 minutes on a
processor and is already level with `race`, at a fortieth of the time for a move
([how](training.md#a-net-for-tables-of-four)). The one to beat is `apex`.

**A search for four players.** [`search`](../crates/longroad/src/search/mod.rs) counts what one side
wins as what the other side loses. With four it needs a value for every seat, and a policy to play
the others.

**Trading.** Our agents offer one card for one, twice a turn at most, and make no counter-offers.
[Results](results.md#what-the-parts-are-worth) says what even that is worth. Better questions: what is
an offer worth to the others, what does it give away, and when is it wise to accept nothing?

**Openings in duels.** The first two settlements are where the policy is weakest: searching nothing
but them is worth [9 points](results.md#what-the-parts-are-worth), as much as searching all the rest.
A net that judges the board after a placement did better in our tests than one that picks the place.

**Moves that the policy never tries.** We played on from 500 decisions after every legal move. In 37%
of them some move was better than the policy's favourite, and most of what there was to gain lay in
moves that it plays less than once in a thousand times. Self-play learns about a move by playing it,
so it will not find these. What will?

**A better race calculus.** Its numbers were fitted to games for four up to 10 points. There `race`,
which has nothing else, is far better than `greedy`, and in duels up to 15 points it is hardly better
at all. A fit to duels could change that. It would help `apex` too, whose nets read what the calculus
says. We found out late that the calculus gave a leader far too much credit
([`lead_cap`](../crates/longroad/src/eval/race.rs)). `race` is 5 points better without this mistake,
and the nets of `apex` still read the old numbers, because they learned with them.

**Duels that never end.** 16 of 1,000 duels of `policy` against `random` are undecided after 600
turns. It has 11 to 14 of 15 points and lacks one resource, and for hundreds of turns it does not
play the year of plenty in its hand. `greedy` wins from there. `policy` learned from games against
itself, and none of them came to this. What else has it not seen, that a person will show it?

**Knowing the opponent.** In playouts the opponent plays like the agent itself. When we gave the
search the opponent's true policy, it won 4.5 more games in 100. With one that was slightly wrong
it lost 3.5. A search that learns how its opponent plays *and knows how sure it is* could have the
first without the second.

**Larger nets.** Our graph nets are small enough for an old graphics card. One of twice the width was
0.8 points better after a short training, at 1.7 times the cost. We do not know where that ends.

**Faster playouts.** A search spends nearly all of its time in the policy's forward pass, 0.07 ms a
move. A smaller net for the playouts, nets rounded to bytes as in self-play, or many worlds in one
batch on a graphics card would each buy more worlds, or deeper ones.

**Endgames.** In the last turns of a game the chance to win can be calculated instead of sampled.

**Games against people.** All of our numbers come from games between programs. Whoever plays the
agents seriously will find habits that no program punishes. Every finished game has a link to its
replay. Please send the ones that you won.

**Language models at the table.** The [question a bot gets](protocol.md) is readable text. How well do
language models play it, and what do they agree to when others make an offer?

**More of the game.** Five and six players, other maps, and the expansions. The board is one table
of neighbours in [`game/topology.rs`](../crates/longroad/src/game/topology.rs).

## What helped

Points are percentage points of games won in duels unless it says otherwise, and ± is one standard
error. We measured this with the older engine that this one grew out of.

**A graph net instead of a flat one: +13.6.** Both learned from the same games. This was the largest
step of all.

**Taking the luck out of the training.** The result of a game is mostly dice. When each roll's luck is
taken out of it, the learner sees what its decisions did. From the same start and with the same
games, a net learned 1.7 times as much.

**Beginning with somebody else's games: +4.5.** A net that first imitated the
[HexN Duel Corpus](https://huggingface.co/datasets/brsm/hexn-duel-corpus), 105,000 duels of other
strong programs, was that much better than our own line, which knew only itself. All that `policy`
learned afterwards started there.

**A critic that sees everything.** Only the policy has to do without the hidden cards. The critic is
used in training, where they are known.

**A learning rate that falls.** Our last net made no progress for hundreds of iterations at a constant
rate, and gained as soon as the rate fell.

**Learning from the unclear moves.** Most moves in a game are obvious. The trainer draws the
examples by how much they can still teach, and corrects for the draw. That left a third of the noise,
with half of the examples.

**Growing a net.** A wider net that imitated 60,000 games of the old one was as good as it (49.5%),
and could learn on from there.

**Search over all moves, as a race.** The search tries every good move in the same worlds with the
same dice, drops the ones that fall behind, and lets a critic judge the positions a few turns
later. Three versions, each against the one before: +7.4, +5.7, +5.9 ± 1.0.

**Value nets that learn from alternatives.** The nets of Apex saw thousands of positions played on once
for *each* move that was considered there. Nets that only saw how games ended knew who was ahead,
and not which move was better.

**Four nets instead of one** for Apex. Eight were no better than four.

**Two equally strong policies that learned in different ways**, one from itself and one from others,
with their probabilities multiplied: +2.0 and +2.6 over the better of the two, for twice the time.
Pairs of unequal strength gained nothing, and neither did a search with both.

**Playing the setup to its end** before judging it: +2.5 at a table for four, +2.9 in duels.

**Hidden cards that fit what is known.** When a search makes up the other hands, they should agree
with everything that has been seen: +1.1 at a table for four.

## What did not

Most of these are good ideas. Perhaps we did them badly.

**Teaching the policy to play like the search.** We tried it in five ways, in two projects: with the
search's choices, with its values for every legal move, and with openings only. At best the net kept
its strength.

**One net that learns from two.** The pair above was 2.6 points better than one net. A net that learned
to play like the pair was not: −0.04.

**A net that remembers the game.** The public record of who can hold which cards is worked out exactly.
Nets with a memory of their own guessed worse than that. In a duel, knowing the opponent's hidden
cards for certain is worth only 1.0 ± 0.7 points, so there is little to gain.

**A richer encoding.** Another 200 numbers about each position: 50.09% ± 0.09 against the net without
them. The net finds out by itself.

**Many more worlds.** From 64 to 1,024 worlds the search found 8% more, for sixteen times the work.

**Searching the rest of the turn** instead of one move at a time: +2.9 ± 3.2 for three times the
work.

**Several critics** and the mean of their answers: no gain.

**Rewards along the way.** Points for victory points, in the form that provably does not change what
is best: no gain.

**A net twice as wide, trained for a short time.** In an earlier project it was no better. See above:
with more training it was.

**The rules on a graphics card.** We ported an earlier engine to JAX. On a GTX 1070 it was 18 times
slower than one processor core: the game branches too much.
