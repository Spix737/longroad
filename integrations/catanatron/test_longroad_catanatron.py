"""The two programs must allow the same moves, and the moves must do the same, except where
README.md says that their rules differ."""

import json
import pickle
import random
import subprocess
import sys
from pathlib import Path

import longroad
import longroad_catanatron as adapter
import pytest
from catanatron.game import Game
from catanatron.models.enums import RESOURCES, ActionRecord, ActionType
from catanatron.models.player import RandomPlayer
from catanatron.players.weighted_random import WeightedRandomPlayer
from longroad_catanatron import CARDS, COLORS, CatanatronBot, LongroadPlayer, game_from, question_from, text


def setup(players, **rules):
    return {"players": players, "rules": longroad.CLASSIC["rules"] | {"max_proposals": 0} | rules}


SETUPS = [setup(2), setup(3), setup(4), setup(4, vp_to_win=12, discard_limit=9), setup(2, friendly_vp=2, vp_to_win=15)]
EDGES = longroad.geometry()["edges"]


def roads_to_others(position):
    """Roads that end at the buildings of other players. They count for the longest road, but
    Catanatron leaves them out."""
    return [
        road
        for player in position["players"]
        for road in player["roads"]
        for other in position["players"]
        if other is not player and set(EDGES[road]) & {*other["settlements"], *other["cities"]}
    ]


def differences(theirs, ours):
    """What is not the same in two positions, of all that Catanatron tells."""
    plain = lambda x: sorted(x) if isinstance(x, (list, tuple)) else x
    # Games made by `game_from` have no record of earlier moves.
    out = {key for key in set(theirs) - {"players", "last_roll"} if list_of(theirs[key]) != list_of(ours[key])}
    for i, (them, us) in enumerate(zip(theirs["players"], ours["players"])):
        out |= {f"{key} of {i}" for key in set(them) - {"bought"} if plain(them[key]) != plain(us[key])}
    return out


def list_of(x):
    return list(x) if isinstance(x, (list, tuple)) else x


def outcome(action, chance):
    """What chance decided, as Catanatron records it."""
    match action.action_type:
        case ActionType.ROLL:
            return chance // 2, chance - chance // 2
        case ActionType.MOVE_ROBBER:
            return RESOURCES[chance]
        case ActionType.BUY_DEVELOPMENT_CARD:
            return CARDS[chance]


@pytest.mark.parametrize("seed", range(10))
def test_moves_are_the_same_and_do_the_same(seed):
    rng, rules = random.Random(seed), SETUPS[seed % len(SETUPS)]
    game, player = longroad.Game(rules, seed), longroad.Agent("greedy" if seed % 2 else "random")
    while not game.over and len(game.moves) < 600:
        question, deal = game.question(), len(game.moves)
        theirs, ours = game_from(question, deal), longroad.Game.from_question(question, deal)
        playable = {text(action): action for action in adapter.generate_playable_actions(theirs.state)}
        different = set(playable) ^ set(question["legal"])
        if rules["rules"]["friendly_vp"]:
            different = {move for move in different if not move.startswith("robber")}
        assert not different

        # Try any move, with the same luck in both programs.
        move = rng.choice([move for move in question["legal"] if move in playable])
        chances = ours.outcomes(move)
        chance = rng.choices([x for x, _ in chances], [p for _, p in chances])[0] if chances else None
        ours.play(move, chance)
        theirs.execute(
            playable[move],
            action_record=ActionRecord(playable[move], outcome(playable[move], chance)) if chances else None,
        )
        if not ours.over:
            assert theirs.winning_color() is None
            after, here = question_from(theirs)["position"], ours.position(ours.seat)
            different = differences(after, here)
            if roads_to_others(here):
                different -= {"longest_road"}
            if "discard" in (after["phase"], here["phase"]):
                # The players discard in another order.
                different &= {"bank", "robber", "deck", "turn", "turn_player"}
            assert not different, move
        game.play(player.choose(game))


@pytest.mark.parametrize("seed", range(20))
def test_games_of_catanatron_are_possible(seed):
    kind = [WeightedRandomPlayer, RandomPlayer][seed % 2]
    game = Game([kind(color) for color in COLORS[: 2 + seed % 3]], seed=seed)
    while game.winning_color() is None and game.state.num_turns < 1000:
        question = question_from(game)
        legal = longroad.Game.from_question(question | {"legal": []}).legal
        position = question["position"]
        others = {
            v for i, p in enumerate(position["players"]) if i != position["me"] for v in p["settlements"] + p["cities"]
        }
        for move in set(question["legal"]) ^ set(legal):
            # Catanatron lets roads go on behind the buildings of others.
            assert move in question["legal"] and move.startswith("road ")
            assert others & set(EDGES[int(move.split()[1])])
        game.play_tick()


def test_a_short_bank():
    """A year of plenty for two cards when the bank does not have both: Catanatron gives one."""
    game, bot = longroad.Game(setup(2), 1), longroad.Agent("greedy")
    while game.turn < 20 or game.question()["position"]["phase"] != "main":
        game.play(bot.choose(game))
    question = game.question()
    position = question["position"]
    me, other = position["players"][position["me"]], position["players"][1 - position["me"]]
    me |= {"hand": [1, 0, 0, 0, 0], "cards": 1, "development_hand": [0, 0, 0, 1, 0], "development": 1, "bought": None}
    other |= {"cards": 38, "expected": [0, 0, 0, 19, 19], "development": 0}
    played = sum(me["played"]) + sum(other["played"])
    position |= {"bank": [18, 19, 19, 0, 0], "deck": 24 - played, "card_played": False}
    ours = longroad.Game.from_question(question | {"legal": []}).legal
    theirs = game_from(question | {"legal": ours})
    playable = {text(action) for action in adapter.generate_playable_actions(theirs.state)}
    assert set(ours) < playable and playable - set(ours) == {"plenty wood", "plenty brick", "plenty sheep"}


def test_players_of_catanatron_play_here():
    result = longroad.match(CatanatronBot("F"), "random", setup(3), sets=3, threads=1, judge=None)
    assert result["win_rate"]["value"] > 0.8 and result["illegal"] == {"candidate": 0, "opponent": 0}
    with pytest.raises(ValueError, match="Catanatron has no player"):
        longroad.match(CatanatronBot("Q"), "random", sets=1)


def test_offers_are_refused():
    phases = set()

    def trader(question):
        position = question["position"]
        phases.add(position["phase"])
        hand = position["players"][position["me"]]["hand"]
        if position["phase"] == "main" and position["offers_left"] and any(hand):
            give = next(i for i, n in enumerate(hand) if n)
            return f"offer 1{RESOURCES[give].lower()} for 1{RESOURCES[give - 1].lower()}"
        return question["legal"][-1]

    longroad.match(CatanatronBot("W"), trader, setup(2, max_proposals=3), sets=2, threads=1, judge=None)
    assert "main" in phases and "trade choice" not in phases


def test_agents_of_longroad_play_there():
    wins = 0
    for seed in range(6):
        players = [LongroadPlayer(COLORS[0], "race", "beam=1"), *(RandomPlayer(color) for color in COLORS[1:])]
        wins += Game(players, seed=seed).play() == COLORS[0]
    assert wins >= 5
    assert LongroadPlayer(COLORS[0]).agent == "apex"


@pytest.mark.parametrize("seed", range(4))
def test_agents_count_cards_there(seed, monkeypatch):
    twins = []
    monkeypatch.setattr(adapter, "_agent", lambda spec: longroad.Agent("greedy"))
    players = [LongroadPlayer(color) for color in COLORS[: 2 + seed % 3]]
    game = Game(players, seed=seed)
    while game.winning_color() is None and game.state.num_turns < 200:
        player, state = game.state.current_player(), game.state
        action = player.decide(game, game.playable_actions)
        question = question_from(game)
        player.count_cards(game, question["position"])
        twins.append(player.twin is not None)
        for i, seen in enumerate(question["position"]["players"]):
            assert sum(seen["expected"]) == pytest.approx(seen["cards"], abs=1e-3)
            if len(players) == 2 or i == question["position"]["me"]:
                assert seen["expected"] == [state.player_state[f"P{i}_{r}_IN_HAND"] for r in RESOURCES]
        assert pickle.loads(pickle.dumps(player)).agent == "apex"
        game.execute(action)
    assert all(twins)


def test_the_program_answers_line_by_line(tmp_path):
    (tmp_path / "mine.py").write_text(
        "from catanatron.cli.cli_players import register_cli_player\n"
        "from catanatron.models.player import Player\n"
        "class Last(Player):\n"
        "    def decide(self, game, playable_actions):\n"
        "        print('thinking')\n"
        "        return playable_actions[-1]\n"
        "register_cli_player('LAST', Last)\n"
    )
    questions = [longroad.Game(rules, 5).question() for rules in SETUPS]
    command = [sys.executable, Path(adapter.__file__), "LAST", "--code", tmp_path / "mine.py"]
    asked = "".join(json.dumps(question) + "\n" for question in questions)
    answers = subprocess.run(command, input=asked, capture_output=True, text=True, check=True).stdout.splitlines()
    assert len(answers) == len(questions)
    assert all(answer in question["legal"] for answer, question in zip(answers, questions))
