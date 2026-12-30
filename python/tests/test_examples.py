"""The programs in examples/ still run."""

import shutil
import sys
from pathlib import Path

import longroad
import numpy as np
import pytest

EXAMPLES = Path(__file__).parents[2] / "examples"


def bot(program, file):
    return f'bot:"{program}" "{(EXAMPLES / file).as_posix()}"'


def test_python_bot():
    result = longroad.match(bot(Path(sys.executable).as_posix(), "python/bot.py"), "random", sets=5, threads=2)
    assert result["wins"] >= 15
    assert result["illegal"]["candidate"] == 0


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
def test_javascript_bot():
    result = longroad.match(bot("node", "javascript/bot.mjs"), "random", sets=10, threads=2)
    assert result["wins"] >= 20
    assert result["illegal"]["candidate"] == 0


def test_search_bot(monkeypatch):
    monkeypatch.syspath_prepend(EXAMPLES / "python")
    import search_bot

    monkeypatch.setattr(search_bot, "WORLDS", 2)
    game = longroad.Game("duel", seed=1)
    while not game.over and game.turn < 8:
        game.play(search_bot.search(game.question()))
    assert game.position()["players"][0]["points"] >= 2


@pytest.mark.parametrize("setup", ["classic", "duel", {"players": 3}])
def test_gym_env(monkeypatch, setup):
    pytest.importorskip("gymnasium")
    monkeypatch.syspath_prepend(EXAMPLES / "python")
    from gym_env import Longroad

    env = Longroad("greedy", setup)
    random = np.random.default_rng(1)

    def play(seed):
        """What was seen and won in a game of random moves. All moves that the mask allows are legal."""
        looks, over = [env.reset(seed=seed)[0]], False
        while not over:
            look, reward, over, _, _ = env.step(random.choice(np.flatnonzero(env.action_masks())))
            looks.append(look)
        assert all(look in env.observation_space for look in looks)
        return np.array(looks), reward

    assert {play(seed)[1] for seed in range(20)} <= {-1, 0, 1}
    # The same seed and moves are the same game.
    random = np.random.default_rng(2)
    looks, reward = play(3)
    random = np.random.default_rng(2)
    again = play(3)
    assert np.array_equal(looks, again[0]) and reward == again[1]


def test_learner(monkeypatch, capsys):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(EXAMPLES / "python")
    import learn

    match = longroad.match
    monkeypatch.setattr(longroad, "match", lambda *players, sets, **options: match(*players, sets=1, **options))
    monkeypatch.setattr(learn, "GAMES", 16)
    monkeypatch.setattr(learn, "ROUNDS", 5)
    learn.main()
    assert "of 100 against random" in capsys.readouterr().out
