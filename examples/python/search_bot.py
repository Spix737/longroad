"""A bot that looks ahead with the engine: it tries every move in games that could be going on,
lets the quick agent "greedy" play them to their ends, and takes the move that wins most often.

    python search_bot.py                                    plays a short match
    longroad match "bot:python search_bot.py play" greedy   the same from the command line

docs/python.md says how to install longroad.
"""

import json
import sys

import longroad
import numpy as np

WORLDS, TIMES = 16, 4


def search(question):
    moves = question["legal"]
    me = question["position"]["me"]
    wins = np.zeros(len(moves))
    for world in range(WORLDS):
        # The cards that this seat cannot see are dealt anew in every world. All moves are tried
        # in the same worlds with the same dice, so that luck does not decide between them.
        now = longroad.Game.from_question(question, seed=world)
        for i, move in enumerate(moves):
            ahead = now.copy()
            ahead.play(move)
            winners = [ahead.winner] if ahead.over else ahead.play_out("greedy", TIMES, seed=world, threads=1)
            wins[i] += np.mean(np.equal(winners, me))
    return moves[int(wins.argmax())]


if __name__ == "__main__":
    if sys.argv[1:] == ["play"]:
        for line in sys.stdin:
            print(search(json.loads(line)), flush=True)
    else:
        result = longroad.match(search, "greedy", "duel", sets=5)
        print(f"won {100 * result['win_rate']['value']:.0f}% of {result['games']} duels against greedy")
