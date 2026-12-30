"""A player that learns from games against itself, on one page: a start for learners of your own.

    pip install torch
    python learn.py

docs/python.md says how to install longroad.

The game is a short one, to five points. After three minutes on a processor the player wins about
95 of 100 games against random moves, and 35 against the agent "greedy". It knows its hand and what
a move brings, but does not see the map, which is in rows["board"]. training/ has the learners that
do, and play well.
"""

import time

import longroad
import numpy as np
import torch
from torch import nn

SETUP = longroad.DUEL | {"rules": longroad.DUEL["rules"] | {"vp_to_win": 5}}
GAMES, STEPS, ROUNDS, WIDTH = 256, 200, 40, 128


class Player(nn.Module):
    """Scores the legal moves, and guesses the outcome of the game."""

    def __init__(self, context, move):
        super().__init__()
        self.look = nn.Sequential(nn.Linear(context, WIDTH), nn.ReLU(), nn.Linear(WIDTH, WIDTH), nn.ReLU())
        self.score = nn.Sequential(nn.Linear(WIDTH + move, WIDTH), nn.ReLU(), nn.Linear(WIDTH, 1))
        self.value = nn.Linear(WIDTH, 1)

    def forward(self, rows):
        """The log probability of every move, one line a decision, and the values."""
        context, moves, offsets = (torch.as_tensor(rows[k]) for k in ("context", "moves", "offsets"))
        line = torch.repeat_interleave(torch.arange(len(context)), offsets.diff())
        place = torch.arange(len(moves)) - offsets[line]
        seen = self.look(context)
        scores = torch.full((len(context), int(offsets.diff().max())), -1e9)
        scores = scores.index_put((line, place), self.score(torch.cat([seen[line], moves], 1)).squeeze(1))
        return scores.log_softmax(1), self.value(seen).squeeze(1)


def play(env, player, games, luck):
    """`STEPS` decisions in every game, and the results of the games that ended."""
    every, played, results = np.arange(GAMES), [], {}
    for _ in range(STEPS):
        rows, seats = env.decisions("basic"), env.seats
        with torch.no_grad():
            odds, _ = player(rows)
            chosen = odds.exp().multinomial(1).squeeze(1)
        played.append((rows, chosen, odds[every, chosen], games.copy(), seats, luck[every, seats].copy()))
        after = env.step(chosen.numpy())
        luck += after["luck"]
        for i in np.flatnonzero(after["over"]):
            # What luck gave does not count. It would hide what the moves were worth.
            results[games[i]] = after["outcome"][i] - luck[i]
            games[i], luck[i] = games.max() + 1, 0
    return played, results


def learn(player, optimizer, played, results):
    """Proximal policy optimisation, one step of the games at a time."""
    for t in torch.randperm(len(played)):
        rows, chosen, before, games, seats, luck = played[t]
        # Luck up to the decision is part of the position: only what came after is left out.
        known = [i for i, game in enumerate(games) if game in results]
        target = torch.tensor([results[games[i]][seats[i]] + luck[i] for i in known], dtype=torch.float32)
        odds, value = player(rows)
        ratio = (odds[known, chosen[known]] - before[known]).exp()
        gain = target - value[known].detach()
        policy_loss = -torch.minimum(ratio * gain, ratio.clamp(0.8, 1.2) * gain).mean()
        entropy = -(odds.exp() * odds).sum(1).mean()
        loss = policy_loss + (value[known] - target).square().mean() - 0.01 * entropy
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(player.parameters(), 1.0)
        optimizer.step()


def bot(player):
    """The learned player as a function from questions to moves."""

    def choose(question):
        rows = longroad.Game.from_question(question).encode(detail="basic")
        with torch.no_grad():
            return int(player(rows)[0].argmax())

    return choose


def main():
    torch.manual_seed(1)
    env = longroad.VecEnv(SETUP, GAMES, luck="usual")
    rows, start = env.decisions("basic"), time.time()
    player = Player(rows["context"].shape[1], rows["moves"].shape[1])
    optimizer = torch.optim.Adam(player.parameters(), 1e-3)
    games, luck = np.arange(GAMES), np.zeros((GAMES, 2), np.float32)
    for i in range(1, ROUNDS + 1):
        played, results = play(env, player, games, luck)
        learn(player, optimizer, played, results)
        if i % 5 == 0:
            won = [longroad.match(bot(player), x, SETUP, sets=50, judge=None)["wins"] for x in ("random", "greedy")]
            so_far = f"{games.max()} games, {time.time() - start:.0f} s"
            print(f"{so_far}: wins {won[0]} of 100 against random, {won[1]} against greedy", flush=True)


if __name__ == "__main__":
    main()
