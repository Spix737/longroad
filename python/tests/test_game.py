import copy
import json
from pathlib import Path

import longroad
import numpy as np
import pytest

GOLDEN = Path(__file__).parents[2] / "crates/longroad-cli/tests/golden.jsonl"


def play(game, agents):
    """Plays to the end, with one agent a seat."""
    while not game.over:
        game.play(agents[game.seat].choose(game))
    return game


@pytest.mark.parametrize("line", GOLDEN.read_text().splitlines())
def test_the_same_seed_is_the_same_game_as_on_the_command_line(line):
    want = longroad.Game.from_code(json.loads(line)["code"])
    names = json.loads(line)["play"].split(" --")[0].split()
    # Seats with the same agent share it.
    agents = {name: longroad.Agent(name) for name in names}
    game = play(longroad.Game(want.setup, want.seed), [agents[name] for name in names])
    assert game.moves == want.moves
    assert (game.winner, game.turn) == (want.winner, want.turn)
    assert longroad.Game.from_code(game.link()).moves == game.moves


def test_a_game_from_the_first_move_on():
    game = longroad.Game({"players": 3, "rules": {"vp_to_win": 5}}, seed=3)
    assert game.setup["rules"]["discard_limit"] == 7
    assert game.legal == [f"settlement {v}" for v in range(54)]
    assert (game.seat, game.turn, game.winner, game.over) == (0, 0, None, False)
    event = game.play("settlement 20")
    assert event["by"] == 0 and event["move"] == "settlement 20"
    before = copy.deepcopy(game)
    game.play(0)
    assert game.moves == ["settlement 20", before.legal[0]] and before.moves == ["settlement 20"]
    with pytest.raises(ValueError, match="not legal"):
        game.play("roll")
    with pytest.raises(ValueError):
        game.play("fly 3")
    with pytest.raises(IndexError):
        game.play(1000)
    with pytest.raises(TypeError):
        game.play(None)


def to_the_dice(seed=1, setup="classic"):
    game = longroad.Game(setup, seed)
    bot = longroad.Agent("greedy")
    while "roll" not in game.legal:
        game.play(bot.choose(game))
    return game


def test_chance_can_be_chosen():
    game = to_the_dice()
    outcomes = game.outcomes("roll")
    assert [x for x, _ in outcomes] == list(range(2, 13))
    assert sum(p for _, p in outcomes) == pytest.approx(1)
    assert game.code()
    for x, _ in outcomes:
        after = game.copy()
        assert after.play("roll", chance=x)["roll"] == x
    with pytest.raises(ValueError, match="do not lead here"):
        after.code()
    with pytest.raises(ValueError, match="no outcome"):
        game.play("roll", chance=13)


def test_deals_keep_what_the_seat_knows():
    game = longroad.Game("classic", 5)
    bot = longroad.Agent("greedy")
    while game.turn < 45 and not game.over:
        game.play(bot.choose(game))
    hands = set()
    for seat in range(4):
        for seed in range(20):
            other = game.deal(seat, seed)
            assert other.position(seat) == game.position(seat)
            hands.add(json.dumps([p["hand"] for p in other.position()["players"]]))
    assert len(hands) > 4, "hidden cards are dealt anew"
    assert game.position(0)["players"][1]["hand"] is None


@pytest.mark.parametrize("setup", ["duel", "classic"])
def test_a_question_is_a_game_to_look_ahead_in(setup):
    game, bot = longroad.Game(setup, 8), longroad.Agent("greedy")
    while not game.over:
        question = game.question()
        assert question["legal"] == game.legal and question["position"] == game.position(game.seat)
        other = longroad.Game.from_question(question, seed=len(game.moves))
        assert other.question() | {"game": ""} == question | {"game": ""}
        ahead = other.copy()
        for _ in range(20):
            if not ahead.over:
                ahead.play(ahead.legal[-1])
        game.play(bot.choose(game))
    with pytest.raises(ValueError, match="is over"):
        game.question()
    with pytest.raises(ValueError, match="no seed|do not lead here"):
        other.code()


def test_playouts():
    game = to_the_dice(setup="duel")
    one = game.play_out("greedy", 40, seed=2, threads=1)
    assert one.shape == (40,) and set(one) <= {-1, 0, 1} and len(set(one)) > 1
    assert (game.play_out(["greedy", "greedy"], 40, seed=2, threads=3) == one).all()
    assert game.play_out("greedy", 40, seed=2, seat=1).shape == (40,)
    assert np.mean(game.play_out(["policy", "random"], 40) == 0) > 0.8
    with pytest.raises(ValueError, match="agents for"):
        game.play_out(["greedy"], 1)


def test_sessions_answer_requests():
    session = longroad.Session()
    opened = session.ask({"do": "new", "setup": longroad.DUEL, "seed": 4, "seats": ["human", "greedy"]})
    assert opened["seats"] == ["human", "greedy"] and len(opened["board"]["numbers"]) == 19
    table = session.ask({"do": "play", "move": "settlement 10", "seat": 0})
    assert table["moves"] == 1
    with pytest.raises(ValueError, match="roll"):
        session.ask({"do": "play", "move": "roll", "seat": 0})
    with pytest.raises(ValueError):
        session.ask({"do": "fly"})


def test_the_board_is_described():
    where = longroad.geometry()
    assert len(where["hexes"]) == 19 and len(where["vertices"]) == 54 and len(where["edges"]) == 72
    board = longroad.Game(seed=1).board
    assert sorted(board["resources"]).count("desert") == 1
    edges = [set(x) for x in where["edges"]]
    assert all(set(h["vertices"]) in edges for h in board["harbours"])
