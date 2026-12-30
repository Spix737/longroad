"""A bot that needs no library. It gives every legal move a number and plays the highest.

    longroad match "bot:python bot.py" random
    longroad serve --bot mine="bot:python bot.py"

For every decision the program gets one line of JSON and answers with one line, the move. What is
in it is described in docs/protocol.md.
"""

import json
import sys
from pathlib import Path

PIPS = {2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 5, 9: 4, 10: 3, 11: 2, 12: 1}
RESOURCES = ["wood", "brick", "sheep", "wheat", "ore"]
SETTLEMENT, CITY = [1, 1, 1, 1, 0], [0, 0, 0, 2, 3]

# Where everything is, the same for every game: `longroad geometry` prints it.
GEOMETRY = json.loads((Path(__file__).parent.parent / "geometry.json").read_text())
HEXES_AT = [[h for h, corners in enumerate(GEOMETRY["hex_vertices"]) if v in corners] for v in range(54)]


def pips(board, vertex):
    """How often the hexes around a vertex pay, in 36 rolls, by resource."""
    out = dict.fromkeys(RESOURCES, 0)
    for h in HEXES_AT[vertex]:
        if board["resources"][h] != "desert":
            out[board["resources"][h]] += PIPS[board["numbers"][h]]
    return out


def place_value(question, vertex):
    """Pips, and something extra for resources that my other buildings do not have."""
    position, board = question["position"], question["board"]
    me = position["players"][position["me"]]
    have = {r for v in me["settlements"] + me["cities"] for r, n in pips(board, v).items() if n}
    here = pips(board, vertex)
    return sum(here.values()) + sum(2 for r, n in here.items() if n and r not in have)


def missing(hand, cost):
    return [max(0, c - h) for h, c in zip(hand, cost)]


def value(question, move):
    position, board = question["position"], question["board"]
    seat = position["me"]
    me, hand = position["players"][seat], position["players"][seat]["hand"]
    # The next thing to save for.
    goal = CITY if me["settlements"] and sum(missing(hand, CITY)) <= sum(missing(hand, SETTLEMENT)) else SETTLEMENT

    match move.split():
        case ["city", v]:
            return 200 + place_value(question, int(v))
        case ["settlement", v]:
            return 100 + place_value(question, int(v))
        case ["road", e]:
            # Towards free places, but only as long as there is none to build on.
            taken = {v for p in position["players"] for v in p["settlements"] + p["cities"]}
            near = lambda v: {u for edge in GEOMETRY["edges"] if v in edge for u in edge}
            free = [v for v in GEOMETRY["edges"][int(e)] if not near(v) & taken]
            mine = {v for road in me["roads"] for v in GEOMETRY["edges"][road] if not near(v) & taken}
            if mine and position["phase"] == "main":
                return -1
            return 20 + max((place_value(question, v) for v in free), default=0)
        case ["bank", give, get]:
            # Only what is left over, for something that is missing.
            left = hand[RESOURCES.index(give)] - goal[RESOURCES.index(give)]
            useful = missing(hand, goal)[RESOURCES.index(get)] > 0
            return 50 if useful and left >= me["rates"][RESOURCES.index(give)] else -1
        case ["buy"]:
            return 10
        case ["knight"]:
            # When the robber sits on one of my hexes.
            return 60 if any(position["robber"] in HEXES_AT[v] for v in me["settlements"] + me["cities"]) else 5
        case ["robber", h, *_]:
            # Where it costs the others most.
            harm = 0
            for i, player in enumerate(position["players"]):
                here = [v for v in player["settlements"] + 2 * player["cities"] if int(h) in HEXES_AT[v]]
                harm += len(here) * (-3 if i == seat else 1 + player["points"] / 5)
            return harm * PIPS.get(board["numbers"][int(h)], 0)
        case ["discard", r]:
            return hand[RESOURCES.index(r)] - goal[RESOURCES.index(r)]
        case ["monopoly", r]:
            others = [p["expected"] for i, p in enumerate(position["players"]) if i != seat]
            return 8 * sum(expected[RESOURCES.index(r)] for expected in others) - 20
        case ["plenty", *cards]:
            return 70 if all(missing(hand, goal)[RESOURCES.index(r)] for r in cards) else -1
        case ["roadbuilding"]:
            return 6
        case ["roll"] | ["reject"]:
            return 1
        case _:
            return 0


if __name__ == "__main__":
    for line in sys.stdin:
        question = json.loads(line)
        print(max(question["legal"], key=lambda move: value(question, move)), flush=True)
