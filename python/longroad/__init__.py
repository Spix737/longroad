"""A fast simulator, strong agents and an evaluation toolkit for a classic board game.

>>> import longroad
>>> game = longroad.Game("duel", seed=7)
>>> bot = longroad.Agent("policy")
>>> while not game.over:
...     game.play(bot.choose(game))
>>> game.winner, game.link()

Measure a bot of your own, a function that chooses one of the legal moves:

>>> def last(question):
...     return question["legal"][-1]
>>> longroad.match(last, "greedy", sets=50)

The documentation is at https://github.com/Spix737/longroad/tree/main/docs.
"""

from ._core import (
    CLASSIC,
    DUEL,
    Agent,
    Game,
    Net,
    Session,
    VecEnv,
    __version__,
    add_net,
    agents,
    demos,
    encoding,
    events,
    geometry,
    labels,
    match,
    nets,
    self_play,
)

__all__ = [
    "CLASSIC",
    "DUEL",
    "Agent",
    "Game",
    "Net",
    "Session",
    "VecEnv",
    "__version__",
    "add_net",
    "agents",
    "demos",
    "encoding",
    "events",
    "geometry",
    "labels",
    "match",
    "nets",
    "self_play",
]
