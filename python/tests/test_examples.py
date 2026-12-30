"""The programs in examples/ still run."""

import shutil
import sys
from pathlib import Path

import longroad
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
