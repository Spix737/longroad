"""Longroad as a Gymnasium environment, for learners that want a fixed list of actions.

    pip install gymnasium
    python gym_env.py

docs/python.md says how to install longroad. You have one seat, and an agent plays the others. An
action is a place in `env.moves`, the list of all moves that exist, and `env.action_masks()` says
which of them are possible now. MaskablePPO of sb3-contrib asks for the masks by that name:

    pip install sb3-contrib

    from gym_env import SHORT, Longroad
    from sb3_contrib import MaskablePPO

    model = MaskablePPO("MlpPolicy", Longroad("random", SHORT), verbose=1)
    model.learn(50_000)

In a few minutes it learns to win 85 of 100 of these short duels against random moves. Whole games
are much harder: at a table for four it was still worse than random moves after three times as long.
For those there is longroad.VecEnv, which plays many games at once, describes every possible move and
takes out the luck. See learn.py, and training/ for the learners that play well.
"""

import time

import gymnasium
import longroad
import numpy as np

RESOURCES = ["wood", "brick", "sheep", "wheat", "ore"]
SHORT = longroad.DUEL | {"rules": longroad.DUEL["rules"] | {"vp_to_win": 5}}


def all_moves(players):
    """Every move at a table of this size. Of the offers to others, only one card for one."""
    pairs = [(a, b) for a in RESOURCES for b in RESOURCES if a != b]
    return [
        *("roll", "end", "buy", "knight", "roadbuilding"),
        *(f"settlement {i}" for i in range(54)),
        *(f"city {i}" for i in range(54)),
        *(f"road {i}" for i in range(72)),
        *(f"robber {i}" for i in range(19)),
        *(f"robber {i} {seat}" for i in range(19) for seat in range(players)),
        *(f"bank {a} {b}" for a, b in pairs),
        *(f"plenty {a} {b}" for i, a in enumerate(RESOURCES) for b in RESOURCES[i:]),
        *(f"{card} {a}" for card in ("plenty", "monopoly", "discard") for a in RESOURCES),
        *("accept", "reject", "cancel"),
        *(f"trade {seat}" for seat in range(players)),
        *(f"offer 1{a} for 1{b}" for a, b in pairs),
    ]


class Longroad(gymnasium.Env):
    """`opponent` is the name of an agent, or a function from questions to moves. `setup` is
    "classic", "duel" or a dictionary of your own."""

    def __init__(self, opponent="greedy", setup="classic", detail="basic"):
        self.opponent, self.setup, self.detail = longroad.Agent(opponent), setup, detail
        self.game, self.seat = longroad.Game(setup), 0
        self.players = self.game.setup["players"]
        self.moves = all_moves(self.players)
        self.place = {move: i for i, move in enumerate(self.moves)}
        self.action_space = gymnasium.spaces.Discrete(len(self.moves))
        self.observation_space = gymnasium.spaces.Box(-np.inf, np.inf, self._look().shape, np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.game = longroad.Game(self.setup, int(self.np_random.integers(2**32)))
        self.seat = int(self.np_random.integers(self.players))
        self._others()
        return self._look(), {}

    def step(self, action):
        """The reward is 1 for a won game, -1 for a lost one, and 0 before the end."""
        self.game.play(self.moves[action])
        self._others()
        winner = self.game.winner
        reward = 0.0 if winner is None else 1.0 if winner == self.seat else -1.0
        return self._look(), reward, self.game.over, False, {}

    def action_masks(self):
        mask = np.zeros(len(self.moves), bool)
        mask[[self.place[move] for move in self.game.legal]] = True
        if self.game.may_offer:
            hand = self.game.position(self.seat)["players"][self.seat]["hand"]
            for a, have in zip(RESOURCES, hand):
                if have:
                    mask[[self.place[f"offer 1{a} for 1{b}"] for b in RESOURCES if a != b]] = True
        return mask

    def _others(self):
        while not self.game.over and self.game.seat != self.seat:
            self.game.play(self.opponent.choose(self.game))

    def _look(self):
        rows = self.game.encode(self.seat, self.detail)
        return np.concatenate([rows["context"], rows["board"]], axis=None, dtype=np.float32)


if __name__ == "__main__":
    env, steps, results, start = Longroad(), 0, [], time.time()
    while len(results) < 100:
        env.reset(seed=len(results))
        over = False
        while not over:
            # Any possible move. env.action_space.sample(mask) does the same.
            _, reward, over, _, _ = env.step(np.random.choice(np.flatnonzero(env.action_masks())))
            steps += 1
        results.append(reward)
    print(f"{results.count(1)} of 100 games won, {steps / (time.time() - start):,.0f} steps a second")
