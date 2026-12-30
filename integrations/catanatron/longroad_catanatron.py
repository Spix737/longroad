"""Catanatron's players at Longroad's table, and Longroad's agents at Catanatron's.

A player of Catanatron is a bot for Longroad:

    longroad match apex "bot:python longroad_catanatron.py AB:2"

And an agent of Longroad is a player for Catanatron:

    catanatron-play --code longroad_catanatron.py --players LR:apex,AB:2,AB:2,AB:2 --num 10

Both work from Python too, with `CatanatronBot` and `LongroadPlayer`. README.md says what to
install, and where the rules of the two programs differ.
"""

import argparse
import importlib.util
import json
import math
import random
import sys
import zlib
from functools import lru_cache

import longroad
from catanatron.cli.cli_players import CLI_PLAYERS, register_cli_player
from catanatron.game import Game
from catanatron.models.actions import generate_playable_actions
from catanatron.models.board import STATIC_GRAPH, longest_acyclic_path
from catanatron.models.enums import CITY, RESOURCES, ROAD, SETTLEMENT, ActionPrompt, ActionType, NodeRef
from catanatron.models.map import BASE_MAP_TEMPLATE, PORT_DIRECTION_TO_NODEREFS, CatanMap, initialize_tiles
from catanatron.models.player import Color, Player
from catanatron.state_functions import get_largest_army, get_longest_road_color

if not hasattr(ActionType, "DISCARD_RESOURCE"):
    raise ImportError("this version of Catanatron is too old: README.md says how to install a newer one")

COLORS = list(Color)
"""The colour of each seat."""

CARDS = ["KNIGHT", "VICTORY_POINT", "ROAD_BUILDING", "YEAR_OF_PLENTY", "MONOPOLY"]
"""Development cards, in Longroad's order."""

# ---------------------------------------------------------------- places on the board


def _places():
    """Longroad's hexes, vertices and edges under Catanatron's names: coordinates, node ids and
    pairs of node ids."""
    board, tiles = longroad.geometry(), CatanMap.from_template(BASE_MAP_TEMPLATE).land_tiles
    centre = {(round(math.sqrt(3) * (x + z / 2), 2), round(1.5 * z, 2)): (x, y, z) for x, y, z in tiles}
    hexes = [centre[round(x, 2) + 0.0, round(y, 2) + 0.0] for x, y in board["hexes"]]
    nodes = {}
    for coordinate, corners in zip(hexes, board["hex_vertices"]):
        # Both lists go clockwise from the top.
        nodes.update(zip(corners, (tiles[coordinate].nodes[corner] for corner in NodeRef)))
    edges = [tuple(sorted((nodes[a], nodes[b]))) for a, b in board["edges"]]
    return hexes, [nodes[v] for v in range(len(nodes))], edges


def _harbour(port):
    """The two vertices from which a port can be used."""
    return [NODE[port.nodes[corner]] for corner in PORT_DIRECTION_TO_NODEREFS[port.direction]]


HEXES, NODES, EDGES = _places()
HEX, NODE, EDGE = ({name: i for i, name in enumerate(names)} for names in (HEXES, NODES, EDGES))


def text(action, colors=COLORS):
    """An action of Catanatron as a move of Longroad."""
    kind, value = action.action_type, action.value
    match kind:
        case ActionType.BUILD_SETTLEMENT:
            return f"settlement {NODE[value]}"
        case ActionType.BUILD_CITY:
            return f"city {NODE[value]}"
        case ActionType.BUILD_ROAD:
            return f"road {EDGE[tuple(sorted(value))]}"
        case ActionType.MOVE_ROBBER:
            hex, victim = f"robber {HEX[value[0]]}", value[1]
            return hex if victim is None else f"{hex} {colors.index(victim)}"
        case ActionType.DISCARD_RESOURCE:
            return f"discard {value.lower()}"
        case ActionType.PLAY_MONOPOLY:
            return f"monopoly {value.lower()}"
        case ActionType.PLAY_YEAR_OF_PLENTY:
            return " ".join(["plenty", *(card.lower() for card in sorted(value, key=RESOURCES.index))])
        case ActionType.MARITIME_TRADE:
            return f"bank {value[0].lower()} {value[4].lower()}"
        case ActionType.OFFER_TRADE:
            return f"offer {_cards(value[:5])} for {_cards(value[5:10])}"
        case ActionType.CONFIRM_TRADE:
            return f"trade {colors.index(value[10])}"
        case _:
            return PLAIN[kind]


PLAIN = {
    ActionType.ROLL: "roll",
    ActionType.END_TURN: "end",
    ActionType.BUY_DEVELOPMENT_CARD: "buy",
    ActionType.PLAY_KNIGHT_CARD: "knight",
    ActionType.PLAY_ROAD_BUILDING: "roadbuilding",
    ActionType.ACCEPT_TRADE: "accept",
    ActionType.REJECT_TRADE: "reject",
    ActionType.CANCEL_TRADE: "cancel",
}


def _cards(counts):
    return "+".join(f"{n}{resource.lower()}" for n, resource in zip(counts, RESOURCES) if n)


# ---------------------------------------------------------------- from Longroad to Catanatron

PROMPTS = {
    "setup settlement": ActionPrompt.BUILD_INITIAL_SETTLEMENT,
    "setup road": ActionPrompt.BUILD_INITIAL_ROAD,
    "discard": ActionPrompt.DISCARD,
    "robber": ActionPrompt.MOVE_ROBBER,
    "trade answers": ActionPrompt.DECIDE_TRADE,
    "trade choice": ActionPrompt.DECIDE_ACCEPTEES,
}
"""In all other phases Catanatron asks for PLAY_TURN."""


@lru_cache(64)
def _map(board):
    board = json.loads(board)
    order = [HEX[coordinate] for coordinate in BASE_MAP_TEMPLATE.topology if coordinate in HEX]
    resources = [None if board["resources"][h] == "desert" else board["resources"][h].upper() for h in order]
    numbers = [board["numbers"][h] for h in order if board["numbers"][h]]
    trades = {
        frozenset(h["vertices"]): None if h["trades"] == "any" else h["trades"].upper() for h in board["harbours"]
    }
    ports = [
        trades[frozenset(_harbour(port))] for port in CatanMap.from_template(BASE_MAP_TEMPLATE).ports_by_id.values()
    ]
    # Catanatron takes the tiles from the ends of these lists.
    return CatanMap.from_tiles(
        initialize_tiles(BASE_MAP_TEMPLATE, numbers[::-1], ports[::-1], resources[::-1], "random")
    )


def game_from(question, seed=None):
    """The question as a game of Catanatron, in which it is the same seat's turn to decide.

    Its players see all cards. So that they do not know more than they may, the cards that are
    hidden from the seat are dealt at random, by `seed`. `playable_actions` are the legal moves
    of the question."""
    seed = zlib.crc32(json.dumps(question, sort_keys=True).encode()) if seed is None else seed
    rules, position = question["setup"]["rules"], longroad.Game.from_question(question, seed).position()
    colors = COLORS[: len(position["players"])]
    players = [Player(color) for color in colors]
    game = Game(
        players,
        seed=seed,
        discard_limit=rules["discard_limit"],
        friendly_robber=rules["friendly_vp"] > 0,
        vps_to_win=rules["vp_to_win"],
        catan_map=_map(json.dumps(question["board"], sort_keys=True)),
    )
    state = game.state
    # Catanatron has drawn lots for the seats.
    state.players, state.colors = players, tuple(colors)
    state.color_to_index = {color: i for i, color in enumerate(colors)}
    state.resource_freqdeck = list(position["bank"])
    state.development_listdeck = [card for card, n in zip(CARDS, position["unseen"]) for _ in range(n)]
    random.shuffle(state.development_listdeck)
    _pieces(state, position)
    for i, player in enumerate(position["players"]):
        _player(state, i, player, position)

    phase, n = position["phase"], len(colors)
    placed = sum(len(player["roads"]) for player in position["players"])
    # Catanatron counts the setup too, in which the last player goes twice in a row.
    state.num_turns = placed - (placed >= n) if phase.startswith("setup") else position["turn"] + 2 * n - 2
    state.current_player_index, state.current_turn_index = position["to_move"], position["turn_player"]
    state.current_prompt = PROMPTS.get(phase, ActionPrompt.PLAY_TURN)
    state.is_initial_build_phase = phase.startswith("setup")
    state.is_discarding = phase == "discard"
    state.discard_counts = [player["to_discard"] for player in position["players"]]
    state.is_moving_knight = phase == "robber"
    state.is_road_building = phase == "road building"
    state.free_roads_available = position["free_roads"]
    if offer := position["offer"]:
        state.is_resolving_trade = True
        state.current_trade = (*offer["give"], *offer["get"], position["turn_player"])
        state.acceptees = tuple(i in offer["accepted"] for i in range(n))

    legal = set(question["legal"])
    playable = generate_playable_actions(state)
    game.playable_actions = [action for action in playable if text(action) in legal]
    if not game.playable_actions:
        raise RuntimeError(f"the two programs do not agree on a single move: {sorted(legal)} and {playable}")
    return game


def _pieces(state, position):
    board = state.board
    board.robber_coordinate = HEXES[position["robber"]]
    for color, player in zip(state.colors, position["players"]):
        settlements = [NODES[v] for v in player["settlements"]]
        roads = [EDGES[e] for e in player["roads"]]
        # In the setup a road starts from the settlement that has none, which Catanatron expects
        # at the end of the list.
        settlements.sort(key=lambda node: not any(node in road for road in roads))
        cities = [NODES[v] for v in player["cities"]]
        pieces = state.buildings_by_color[color]
        pieces[SETTLEMENT], pieces[CITY], pieces[ROAD] = settlements, cities, roads
        board.buildings |= {node: (color, SETTLEMENT) for node in settlements}
        board.buildings |= {node: (color, CITY) for node in cities}
        board.roads |= {road: color for a, b in roads for road in [(a, b), (b, a)]}
    for node in board.buildings:
        board.board_buildable_ids -= {node, *STATIC_GRAPH.neighbors(node)}
    for color in state.colors:
        own = state.buildings_by_color[color]
        left = {*own[SETTLEMENT], *own[CITY], *(node for road in own[ROAD] for node in road)}
        # Roads may end at the buildings of others, but not go on from there.
        ends = {node for node in left if board.is_enemy_node(node, color)}
        left -= ends
        while left:
            network = board.dfs_walk(min(left), color)
            length = len(longest_acyclic_path(board, network, color))
            board.road_lengths[color] = max(board.road_lengths[color], length)
            board.connected_components[color].append(network - ends)
            left -= network
    holder, longest = position["longest_road"], max(board.road_lengths.values(), default=0)
    if holder is not None:
        board.road_color = state.colors[holder]
        board.road_length = board.road_lengths[board.road_color]
    elif longest >= 5:
        # Nobody holds it because of a tie. It takes a longer road to get it.
        board.road_length = longest


def _player(state, i, player, position):
    color, turn = state.colors[i], position["turn_player"] == i
    pieces = state.buildings_by_color[color]
    road, army = position["longest_road"] == i, position["largest_army"] == i
    points = len(pieces[SETTLEMENT]) + 2 * len(pieces[CITY]) + 2 * road + 2 * army
    values = {
        "VICTORY_POINTS": points,
        "ACTUAL_VICTORY_POINTS": points + player["development_hand"][CARDS.index("VICTORY_POINT")],
        "ROADS_AVAILABLE": 15 - len(pieces[ROAD]),
        "SETTLEMENTS_AVAILABLE": 5 - len(pieces[SETTLEMENT]),
        "CITIES_AVAILABLE": 4 - len(pieces[CITY]),
        "HAS_ROAD": road,
        "HAS_ARMY": army,
        "HAS_ROLLED": turn and position["has_rolled"],
        "HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN": turn and position["card_played"],
        "LONGEST_ROAD_LENGTH": state.board.road_lengths[color],
    }
    values |= {f"{resource}_IN_HAND": n for resource, n in zip(RESOURCES, player["hand"])}
    for card, held, bought, played in zip(CARDS, player["development_hand"], player["bought"], player["played"]):
        values[f"{card}_IN_HAND"], values[f"PLAYED_{card}"] = held, played
        if card != "VICTORY_POINT":
            values[f"{card}_OWNED_AT_START"] = held > bought
    for name, value in values.items():
        key = f"P{i}_{name}"
        if key not in state.player_state:
            raise RuntimeError(f"this version of Catanatron has no {key}")
        state.player_state[key] = value


class CatanatronBot:
    """A player of Catanatron as a bot for Longroad: a function from questions to moves.

    `player` is what Catanatron's command line takes, like "AB:2", or a function that makes a
    player of a colour. Catanatron's own players cannot judge offers of trades and say no to all
    of them. With `trades` the player is asked."""

    def __init__(self, player="AB:2", trades=False):
        self.player, self.trades = player, trades
        self.__name__ = player if isinstance(player, str) else player.__name__
        self.seats = {}

    def __call__(self, question):
        position = question["position"]
        if position["phase"] == "trade answers" and not self.trades:
            return "reject"
        game, key = game_from(question), (question["game"], position["me"])
        if key not in self.seats:
            self.seats = {} if len(self.seats) >= 1000 else self.seats
            self.seats[key] = self.sit_down(COLORS[position["me"]])
        player = self.seats[key]
        game.state.players[position["me"]] = player
        return text(player.decide(game, game.playable_actions))

    def sit_down(self, color):
        if not isinstance(self.player, str):
            return self.player(color)
        code, *options = self.player.split(":")
        for known in CLI_PLAYERS:
            if known.code == code:
                return known.import_fn(color, *options)
        raise ValueError(f"Catanatron has no player {code!r}, only {', '.join(p.code for p in CLI_PLAYERS)}")


# ---------------------------------------------------------------- from Catanatron to Longroad

PHASES = {prompt: phase for phase, prompt in PROMPTS.items()}


@lru_cache(64)
def _board(catan_map):
    tiles = [catan_map.land_tiles[coordinate] for coordinate in HEXES]
    return {
        "resources": [(tile.resource or "desert").lower() for tile in tiles],
        "numbers": [tile.number or 0 for tile in tiles],
        "harbours": [
            {"vertices": _harbour(port), "trades": (port.resource or "any").lower()}
            for port in catan_map.ports_by_id.values()
        ],
    }


def question_from(game, playable_actions=None):
    """What a game of Catanatron looks like for the player who must decide, as a question for an
    agent of Longroad. `playable_actions` are the moves to choose from, usually all."""
    state = game.state
    me, turn, n = state.current_player_index, state.current_turn_index, len(state.colors)
    has_rolled, setup = state.player_state[f"P{turn}_HAS_ROLLED"], state.is_initial_build_phase
    if state.current_prompt != ActionPrompt.PLAY_TURN:
        phase = PHASES[state.current_prompt]
    elif state.is_road_building:
        phase = "road building"
    else:
        phase = "main" if has_rolled else "before the roll"
    rolls = (record.result for record in reversed(state.action_records) if record.action.action_type == ActionType.ROLL)
    last_roll = next(rolls, None)
    trading = phase in ("trade answers", "trade choice")
    position = {
        "me": me,
        "phase": phase,
        "to_move": me,
        "turn_player": turn,
        "turn": 0 if setup else state.num_turns - 2 * (n - 1),
        "last_roll": last_roll and sum(last_roll),
        "has_rolled": has_rolled,
        "card_played": state.player_state[f"P{turn}_HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN"],
        "free_roads": state.free_roads_available,
        "robber": HEX[state.board.robber_coordinate],
        "players": [_seen(state, i, i == me) for i in range(n)],
        "longest_road": _seat(state, get_longest_road_color(state)),
        "largest_army": _seat(state, get_largest_army(state)[0]),
        "bank": state.resource_freqdeck,
        "deck": len(state.development_listdeck),
        "offer": {
            "give": state.current_trade[:5],
            "get": state.current_trade[5:10],
            "accepted": [i for i, yes in enumerate(state.acceptees) if yes],
        }
        if trading
        else None,
    }
    rules = {
        "vp_to_win": game.vps_to_win,
        "discard_limit": state.discard_limit,
        "friendly_vp": 2 if state.friendly_robber else 0,
        "balanced_dice": False,
        "max_proposals": 0,
    }
    actions = game.playable_actions if playable_actions is None else playable_actions
    return {
        "version": 1,
        "game": f"{game.id}/{me}",
        "setup": {"players": n, "rules": longroad.CLASSIC["rules"] | rules},
        "board": _board(state.board.map),
        "position": position,
        "legal": [text(action, state.colors) for action in actions],
    }


def _seat(state, color):
    return None if color is None else state.color_to_index[color]


def _seen(state, i, open):
    """A player as others see them, or as they see themselves."""
    color = state.colors[i]
    value = lambda name: state.player_state[f"P{i}_{name}"]
    hand = [value(f"{resource}_IN_HAND") for resource in RESOURCES]
    cards = [value(f"{card}_IN_HAND") for card in CARDS]
    pieces = state.buildings_by_color[color]
    seen = {
        "cards": sum(hand),
        "development": sum(cards),
        "played": [value(f"PLAYED_{card}") for card in CARDS],
        "settlements": [NODE[node] for node in pieces[SETTLEMENT]],
        "cities": [NODE[node] for node in pieces[CITY]],
        "roads": [EDGE[tuple(sorted(road))] for road in pieces[ROAD]],
        "to_discard": state.discard_counts[i],
    }
    if open:
        seen |= {"hand": hand, "development_hand": cards, "bought": _bought(state, color)}
    return seen


def _bought(state, color):
    """The development cards that a player has bought in the current turn."""
    bought = [0] * len(CARDS)
    for action, result in reversed(state.action_records):
        if action.action_type == ActionType.END_TURN:
            break
        if action.action_type == ActionType.BUY_DEVELOPMENT_CARD and action.color == color:
            bought[CARDS.index(result)] += 1
    return bought


def _chance(action, result):
    """What chance decided in a record of Catanatron, as Longroad counts it."""
    match action.action_type:
        case ActionType.ROLL:
            return sum(result)
        case ActionType.MOVE_ROBBER:
            return None if result is None else RESOURCES.index(result)
        case ActionType.BUY_DEVELOPMENT_CARD:
            return CARDS.index(result)


@lru_cache(None)
def _agent(spec):
    return longroad.Agent(spec)


class LongroadPlayer(Player):
    """An agent of Longroad, like "apex" or "race:beam=2". See `longroad agents`."""

    def __init__(self, color, *agent):
        super().__init__(color)
        # The command line takes what follows LR apart at every colon.
        self.agent = ":".join(agent) or "apex"
        self.reset_state()

    def reset_state(self):
        self.twin, self.game, self.seen = None, None, 0

    def __getstate__(self):
        # Catanatron saves games with their players.
        return self.__dict__ | {"twin": None}

    def __repr__(self):
        return f"{super().__repr__()}({self.agent})"

    def decide(self, game, playable_actions):
        question = question_from(game, playable_actions)
        self.count_cards(game, question["position"])
        if self.twin is None:
            self.twin = longroad.Game.from_question(question)
        if len(playable_actions) == 1:
            return playable_actions[0]
        actions = {text(action, game.state.colors): action for action in playable_actions}
        return actions[_agent(self.agent).answer(question)]

    def count_cards(self, game, position):
        """Fills in what this player can expect in the hands of the others. A twin of the game, in
        which Longroad plays the same moves, keeps count."""
        records, me = game.state.action_records, position["me"]
        if self.game != game.id or len(records) < self.seen:
            self.reset_state()
        new, self.game, self.seen = records[self.seen :], game.id, len(records)
        if self.twin is None:
            return
        try:
            for action, result in new:
                self.twin.play(text(action, game.state.colors), _chance(action, result))
        except ValueError:
            # A move that Longroad does not allow. What was expected before it is still a good
            # guess.
            pass
        seen = self.twin.position(me)
        for player, twin in zip(position["players"], seen["players"]):
            player["expected"] = twin["expected"]
        cards = [player["cards"] for player in position["players"]]
        if seen["bank"] != list(position["bank"]) or [player["cards"] for player in seen["players"]] != cards:
            self.twin = None


register_cli_player("LR", LongroadPlayer)


# ---------------------------------------------------------------- the program for Longroad


def main():
    about = (
        "Plays at Longroad's table with a player of Catanatron: reads questions from standard input and writes moves."
    )
    parser = argparse.ArgumentParser(description=about)
    parser.add_argument("player", help="as for catanatron-play, like AB:2, or F for the value function")
    parser.add_argument("--code", help="a Python file with players of your own, as for catanatron-play")
    parser.add_argument(
        "--trades", action="store_true", help="ask the player about offers of trades too, instead of refusing them"
    )
    args = parser.parse_args()
    if args.code:
        module = importlib.util.spec_from_file_location("players", args.code)
        module.loader.exec_module(importlib.util.module_from_spec(module))
    bot = CatanatronBot(args.player, args.trades)
    # Whatever players print must not get between the answers.
    answers, sys.stdout = sys.stdout, sys.stderr
    for question in sys.stdin:
        print(bot(json.loads(question)), file=answers, flush=True)


if __name__ == "__main__":
    main()
