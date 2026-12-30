import longroad
import pytest


def first(question):
    return 0


def test_a_function_is_a_bot():
    seen = []

    def bot(question):
        seen.append(question)
        return question["legal"][-1]

    result = longroad.match(bot, "greedy", sets=3, threads=2)
    assert (result["sets"], result["games"], result["players"]) == (3, 12, 4)
    assert result["illegal"] == {"candidate": 0, "opponent": 0}
    question = seen[0]
    assert question["version"] == 1 and question["position"]["me"] == question["position"]["to_move"]
    assert len({q["game"] for q in seen}) == 12


def test_results_do_not_depend_on_threads():
    one = longroad.match("race", "greedy", "duel", sets=6, seed=5, threads=1)
    assert one == longroad.match("race", "greedy", "duel", sets=6, seed=5, threads=4)
    assert 0 <= one["win_rate"]["value"] <= 1 and one["elo"]["low"] < one["elo"]["value"] < one["elo"]["high"]
    assert longroad.match("race", "greedy", "duel", sets=6, seed=5, judge=None)["adjusted"] is None


def test_a_bot_that_fails_says_so():
    def broken(question):
        raise KeyError("oh no")

    with pytest.raises(KeyError, match="oh no"):
        longroad.match(broken, "greedy", sets=4, threads=2)
    with pytest.raises(TypeError, match="a move is"):
        longroad.match(lambda question: None, "greedy", sets=1)
    with pytest.raises(RuntimeError, match="has stopped"):
        longroad.match("bot:python -c pass", "greedy", sets=1)
    assert longroad.match(lambda question: "road 71", "greedy", sets=1)["illegal"]["candidate"] > 0


def test_progress_and_mistakes():
    calls = []
    longroad.match(first, "random", sets=3, progress=lambda *x: calls.append(x))
    assert [x[0] for x in calls] == [1, 2, 3]
    with pytest.raises(ValueError, match="there is no agent"):
        longroad.match("aplex", "greedy")
    with pytest.raises(ValueError, match="there is no option"):
        longroad.match("apex:bean=3", "greedy")
    with pytest.raises(ValueError, match="games of 2"):
        longroad.match("policy", "greedy")
    with pytest.raises(TypeError):
        longroad.match(3, "greedy")


def test_agents_are_listed():
    kinds = longroad.agents()
    assert {"random", "greedy", "race", "apex", "policy", "search"} <= set(kinds)
    for name, about in kinds.items():
        assert about["about"]
        if name != "bot":
            options = ",".join(f"{k}={v}" for k, v in about["options"].items())
            bot = longroad.Agent(f"{name}:{options}" if options else name)
            assert bot.choose(longroad.Game("duel", 1)).startswith("settlement")


@pytest.mark.parametrize("name", ["random", "greedy", "race"])
def test_an_agent_plays_the_same_game_again(name):
    agent = longroad.Agent(name)

    def play(moves):
        game = longroad.Game("classic", seed=5)
        while not game.over and len(game.moves) < moves:
            game.play(agent.choose(game))
        return game.moves

    whole = play(10_000)
    # Also after a game that was given up, whether early or late.
    for moves in (3, 200):
        assert play(moves) == whole[:moves]
    assert play(10_000) == whole


def test_agents_answer_questions_from_elsewhere():
    asked = []

    def bot(question):
        asked.append(question)
        return question["legal"][-1]

    longroad.match(bot, "greedy", "duel", sets=1, judge=None)
    policy = longroad.Agent("policy")
    for question in asked[:200]:
        answer = policy.answer(question)
        assert answer in question["legal"]
        assert longroad.Agent("policy").answer(question) == answer
    # A simulator that knows less leaves out what it does not know.
    question = next(q for q in asked if q["position"]["phase"] == "main")
    for key in ("unseen", "odds", "dice", "offers_left"):
        del question["position"][key]
    assert longroad.Agent("apex").answer(question) in question["legal"]
    question["position"]["deck"] += 1
    with pytest.raises(ValueError, match="development cards, and there are 25"):
        policy.answer(question)
    with pytest.raises(ValueError, match="missing field `setup`"):
        policy.answer({"board": question["board"]})
