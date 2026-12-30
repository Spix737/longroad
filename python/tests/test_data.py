import ast
from pathlib import Path

import longroad
import numpy as np
import pytest

CODES = longroad.encoding()


def check_rows(rows, detail, players=2):
    n = len(rows["context"])
    assert rows["context"].shape == (n, CODES["context_len"][detail][players - 2])
    assert rows["board"].shape == (n, CODES["board_len"]) and rows["board"].dtype == np.uint8
    if "offsets" in rows:
        assert rows["offsets"].shape == (n + 1,) and rows["offsets"][0] == 0
        assert rows["moves"].shape == (rows["offsets"][-1], CODES["move_len"])
        assert rows["places"].shape == (rows["offsets"][-1],)
        assert -1 <= rows["places"].min() and rows["places"].max() < 145
    return n


@pytest.mark.parametrize("players", [2, 3, 4])
def test_environments(players):
    env = longroad.VecEnv({"players": players}, 10, seed=3, threads=3)
    rng = np.random.default_rng(1)
    ended = 0
    for step in range(1500):
        if step % 300 == 0:
            for detail in ("basic", "odds", "full"):
                rows = env.decisions(detail)
                assert check_rows(rows, detail, players) == 10
            assert check_rows(env.positions(), "hidden", players) == 10
            for i, seat in enumerate(env.seats):
                game = env.game(i)
                assert game.seat == seat and game.choices == env.choices(i)
                alone = game.encode(detail="full")
                a, b = rows["offsets"][i : i + 2]
                assert (alone["context"][0] == rows["context"][i]).all() and (
                    alone["board"][0] == rows["board"][i]
                ).all()
                assert (alone["moves"] == rows["moves"][a:b]).all() and (alone["places"] == rows["places"][a:b]).all()
        moved = env.step([rng.integers(len(env.choices(i))) for i in range(10)])
        assert moved["outcome"].shape == (10, players)
        assert (moved["outcome"][~moved["over"]] == 0).all()
        for x in moved["outcome"][moved["over"]]:
            assert sorted(x) in ([-1] * (players - 1) + [1], [0] * players)
        ended += moved["over"].sum()
    assert ended > 0
    with pytest.raises(ValueError):
        env.step([0] * 9)
    with pytest.raises(ValueError):
        env.step([1000] * 10)
    with pytest.raises(IndexError):
        env.game(10)


def test_rows_show_no_hidden_card():
    """Whatever the others hold, the row is the same if the seat cannot tell."""
    game = longroad.Game("classic", 11)
    bot = longroad.Agent("greedy")
    while game.turn < 50 and not game.over:
        game.play(bot.choose(game))
    for seat in range(4):
        row = game.encode(seat)
        for seed in range(5):
            other = game.deal(seat, seed).encode(seat)
            assert all((row[k] == other[k]).all() for k in row)


def test_an_opponent_and_luck():
    env = longroad.VecEnv("duel", 8, seed=1, opponent="greedy", luck="usual")
    luck, ended = np.zeros((8, 2)), 0
    for _ in range(400):
        rows = env.decisions()
        chosen = [
            int(np.argmax(x)) for x in np.split(longroad.Net("duel-policy").read(rows)["logits"], rows["offsets"][1:-1])
        ]
        moved = env.step(chosen)
        luck += moved["luck"]
        ended += moved["over"].sum()
    assert np.allclose(luck.sum(1), 0, atol=1e-2) and abs(luck).max() > 0.1 and ended > 0


def test_a_net_reads_what_its_agent_reads():
    net, bot = longroad.Net("duel-policy"), longroad.Agent("policy")
    game = longroad.Game("duel", 21)
    while not game.over:
        move = bot.choose(game)
        if len(game.legal) > 1:
            assert move == game.choices[int(np.argmax(net.read(game.encode())["logits"]))]
        game.play(move)


def test_nets_go_round():
    for name in longroad.nets():
        net = longroad.Net(name)
        again = longroad.Net.from_arrays(net.arrays(), net.notes)
        assert again.to_bytes() == net.to_bytes() == longroad.Net(net.to_bytes()).to_bytes()
    rows = longroad.VecEnv("duel", 4).decisions("basic")
    with pytest.raises(ValueError, match="needs the detail"):
        longroad.Net("duel-policy").read(rows)
    with pytest.raises(ValueError):
        longroad.Net("nothing")
    with pytest.raises(KeyError):
        longroad.Net("duel-policy").read({})


def test_added_nets_and_files(tmp_path):
    longroad.add_net("mine", longroad.Net("duel-free"))
    longroad.Net("duel-free").save(tmp_path / "x.safetensors")
    result = longroad.match("policy:net=mine", f"policy:net={(tmp_path / 'x.safetensors').as_posix()}", "duel", sets=2)
    assert result["wins"] == 2, "both nets are the same, so every seed is won once"


def test_demos():
    moves, positions = longroad.demos("greedy", games=6, rate=0.5, detail="odds", threads=2)
    n = check_rows(moves, "odds")
    assert n == check_rows(positions, "hidden") > 50
    assert (moves["chosen"] < np.diff(moves["offsets"])).all()
    assert set(moves["outcome"]) <= {-1, 0, 1} and (positions["target"] == moves["outcome"]).all()


def test_self_play():
    keep = {"critic_rows": 300, "share": 1.0}
    batch = longroad.self_play(
        "duel-policy",
        "duel-critic",
        games=12,
        luck="duel-luck",
        rivals=[("greedy", 1), ("policy", 2)],
        self_share=0.5,
        keep=keep,
        threads=2,
    )
    policy, critic, stats = batch["policy"], batch["critic"], batch["stats"]
    assert check_rows(policy, "full") == stats["kept"] < stats["decisions"]
    assert 200 < check_rows(critic, "hidden") < 400
    assert (policy["weight"] >= 1).all() and (policy["log_prob"] <= 0).all()
    assert sum(games for _, games in stats["rivals"]) > 0
    # What the net says now is what it said when it played.
    logits = longroad.Net("duel-policy").read(policy)["logits"]
    for i in range(0, len(policy["chosen"]), 7):
        x = logits[policy["offsets"][i] : policy["offsets"][i + 1]].astype(float)
        assert x[policy["chosen"][i]] - np.log(np.exp(x - x.max()).sum()) - x.max() == pytest.approx(
            policy["log_prob"][i], abs=1e-4
        )
    # Rounded nets say nearly the same.
    policy = longroad.self_play("duel-policy", "duel-critic", games=8, rounded=True)["policy"]
    exact = longroad.Net("duel-policy").read(policy)["logits"]
    starts = policy["offsets"][:-1]
    exact -= np.repeat(np.logaddexp.reduceat(exact, starts), np.diff(policy["offsets"]))
    off = np.abs(exact[starts + policy["chosen"]] - policy["log_prob"])
    assert np.median(off) < 0.02 and off.mean() < 0.1
    with pytest.raises(ValueError, match="unknown field"):
        longroad.self_play("duel-policy", "duel-critic", games=1, keep={"shares": 1})


def test_four_players_can_learn_too():
    """There is no net for four players yet, but everything is ready for one."""
    rows, positions = longroad.demos("greedy", "classic", games=2)
    assert check_rows(rows, "full", 4) and check_rows(positions, "hidden", 4)


def test_labels():
    rows = longroad.labels(
        "race",
        [["learner"] * 4, ["learner", "greedy", "race", "greedy"]],
        games=2,
        rates={"playouts": 2, "horizon": 4, "main": 0.05},
    )
    n = len(rows["me"])
    assert rows["features"].shape == (n, 4, CODES["features"]) and n > 50
    assert np.allclose(rows["target"].sum(1), 1)
    chances = longroad.Net("apex-four-1").read(rows)["chances"]
    assert chances.shape == (n, 4) and np.allclose(chances.sum(1), 1, atol=1e-5)
    with pytest.raises(ValueError, match="needs 4 seats"):
        longroad.labels("race", [["learner"] * 3], games=1)


def test_events():
    rows = longroad.events("duel-policy", "duel-critic", games=4, threads=2)
    n = len(rows["kinds"])
    assert rows["outcomes"].shape == (n, CODES["max_outcomes"], CODES["outcome_len"])
    assert np.allclose(rows["odds"].sum(1), 1, atol=1e-5)

    def spread(x):
        return x - (x * rows["odds"]).sum(1, keepdims=True)

    want, got = spread(rows["values"]), spread(longroad.Net("duel-luck").read(rows)["values"])
    assert (rows["odds"] * (want - got) ** 2).sum() < 0.5 * (rows["odds"] * want**2).sum()


def test_the_stubs_are_complete():
    tree = ast.parse((Path(longroad.__file__).parent / "__init__.pyi").read_text())
    stubs = {x.name: x for x in tree.body if isinstance(x, (ast.ClassDef, ast.FunctionDef))}
    for name in longroad.__all__:
        x = getattr(longroad, name)
        if isinstance(x, type):
            listed = {y.name for y in stubs[name].body if isinstance(y, ast.FunctionDef)}
            own = {y for y in vars(x) if not y.startswith("_")}
            assert listed - {"__init__", "__len__"} == own, name
        elif callable(x):
            assert name in stubs
            assert [y.arg for y in stubs[name].args.args + stubs[name].args.kwonlyargs] == [
                y.strip().split("=")[0]
                for y in x.__text_signature__.strip("()").split(",")
                if y.strip() not in ("*", "/", "")
            ]
