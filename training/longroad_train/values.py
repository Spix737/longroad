"""Trains the value nets of Apex, which say how likely each seat is to win, in rounds.

    python -m longroad_train.values runs/values --rounds 3

In a round, an Apex plays at tables with copies of itself and other agents. At some of its
decisions every move it considers is tried, and the game goes on from there several times over:
how often each seat wins is the label. Four nets learn from the labels of all rounds, and an
Apex with the new nets meets one with the best nets so far. The better one plays the next round.

The folder gets `nets-ROUND-1..4.safetensors` and the rows of every round. Ctrl+C stops, and
the same command goes on with the round that was not finished.
"""

import argparse
import copy
import pathlib
import time

import longroad
import numpy as np
import torch

from .common import Log, pick_device, save
from .nets import ValueNet, spread

# The nets of the shipped agent. Their mean is better than each of them. The first two also read
# a code of the other seats, the others judge every seat by its own numbers.
COMMITTEE = (
    {"encoder": (128, 64), "head": (64,), "dropout": 0.1},
    {"encoder": (128, 64), "head": (64,), "dropout": 0.1},
    {"encoder": (), "head": (256, 128), "dropout": 0.2},
    {"encoder": (), "head": (128, 64), "dropout": 0.1},
)


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=pathlib.Path, help="the folder of this run")
    p.add_argument("--players", type=int, default=4, choices=[2, 3, 4])
    p.add_argument(
        "--start",
        nargs="*",
        default=[],
        metavar="NET",
        help="value nets to start from, like apex-four-1 (without any, the first round is played by the agent race)",
    )
    p.add_argument("--rivals", nargs="*", default=["race"], metavar="AGENT", help="who else sits at the tables")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--games", type=int, default=9000, help="games a round")
    p.add_argument("--playouts", type=int, default=1, help="from every position")
    p.add_argument("--horizon", type=int, default=16, help="turns after which the nets judge a playout, 0 for never")
    p.add_argument("--seed", type=int, default=1, help="of the first game")
    p.add_argument("--epochs", type=int, default=40, help="at most")
    p.add_argument("--patience", type=int, default=4, help="epochs without progress before a net is done")
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--sets", type=int, default=500, help="sets of the match after a round")
    p.add_argument("--threads", type=int, help="for the games")
    p.add_argument("--device")
    return p.parse_args(argv)


def apex(players, nets, *options):
    """An Apex with these nets, by name. Without nets it is the agent race."""
    kind = "two" if players == 2 else "four"
    return "apex:" + ",".join([f"{kind}={'+'.join(nets)}", *options]) if nets else "race"


def surprise(net, rows, j):
    """The log loss of the labels of rows `j`."""
    return -(rows["target"][j] * net(rows["features"][j], rows["race"][j], rows["players"][j])).sum(1)


def seats(rows):
    """Which of the four seats of each row exist."""
    return torch.arange(4, device=rows["players"].device) < rows["players"].unsqueeze(1)


def fit(net, rows, unseen, a, log):
    """Trains until the games it has not seen are foretold no better, and returns the best net."""
    for x, value in zip((net.mean, net.std), spread(rows["features"][seats(rows)].cpu().numpy())):
        x.copy_(torch.from_numpy(value))
    optimizer = torch.optim.Adam(net.parameters(), a.lr, weight_decay=1e-5)
    n, best, after = len(rows["race"]), (np.inf, None), 0
    for epoch in range(1, a.epochs + 1):
        net.train()
        for j in torch.randperm(n, device=rows["race"].device).split(a.batch):
            optimizer.zero_grad(set_to_none=True)
            surprise(net, rows, j).mean().backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            loss = float(
                torch.cat([surprise(net, unseen, j) for j in torch.arange(len(unseen["race"])).split(65536)]).mean()
            )
        if loss < best[0] - 1e-5:
            best, after = (loss, copy.deepcopy(net)), epoch
        if epoch - after == a.patience:
            break
    size = sum(p.numel() for p in net.parameters())
    log.say(f"  a net of {size} parameters: log loss {best[0]:.4f} after {after} epochs")
    return best[1]


def main(argv=None):
    a = arguments(argv)
    device = pick_device(a.device)
    a.run.mkdir(parents=True, exist_ok=True)
    log = Log(a.run / "log.jsonl")
    setup = {**(longroad.DUEL if a.players == 2 else longroad.CLASSIC), "players": a.players}
    best = a.start
    for number in range(1, a.rounds + 1):
        start = time.time()
        names = [f"nets-{number}-{k + 1}" for k in range(len(COMMITTEE))]
        files, data, verdict = (
            [a.run / f"{x}.safetensors" for x in names],
            a.run / f"rows-{number}.npz",
            a.run / f"round-{number}.txt",
        )
        if not data.exists():
            # One net and no lookahead are much quicker than the whole agent, and nearly as good.
            learner = apex(a.players, best[:1], "lookahead=0")
            tables = [["learner"] * a.players]
            tables += [["learner"] * k + [r] * (a.players - k) for r in a.rivals for k in {1, a.players // 2}]
            log.say(f"round {number}: {a.games} games of {learner}")
            rows = longroad.labels(
                learner,
                tables,
                setup,
                judge=apex(a.players, best[:1]),
                games=a.games,
                seed=a.seed + (number - 1) * a.games,
                rates={"playouts": a.playouts, "horizon": a.horizon},
                threads=a.threads,
            )
            part = a.run / "rows.part.npz"
            np.savez(part, **{k: rows[k] for k in ("features", "race", "target", "players", "game")})
            part.replace(data)
        if not all(x.exists() for x in files):
            rounds = [np.load(a.run / f"rows-{k + 1}.npz") for k in range(number)]
            rows = {k: np.concatenate([x[k] for x in rounds]) for k in rounds[0].files}
            # One game in ten tells how good a net is.
            apart = rows["game"] % 10 == 0
            seen, unseen = (
                {k: torch.from_numpy(rows[k][at]).to(device) for k in ("features", "race", "target", "players")}
                for at in (~apart, apart)
            )
            race = unseen["race"].masked_fill(~seats(unseen), -1e9).log_softmax(1)
            alone = float(-(unseen["target"] * race).sum(1).mean())
            log.say(
                f"learning from {len(seen['race'])} positions; the race calculus alone has a log loss of {alone:.4f}"
            )
            for k, (shape, file) in enumerate(zip(COMMITTEE, files)):
                torch.manual_seed(k)
                save(fit(ValueNet(**shape).to(device), seen, unseen, a, log), file)
        for name, file in zip(names, files):
            longroad.add_net(name, longroad.Net(file))
        if not verdict.exists():
            out = longroad.match(
                apex(a.players, names),
                apex(a.players, best),
                setup,
                sets=max(2, a.sets),
                seed=a.seed + 10**9,
                judge=None,
                threads=a.threads,
            )
            rate = out["win_rate"]
            log.say(
                f"round {number}: wins {100 * rate['value']:.1f}% ± {196 * rate['error']:.1f} against "
                f"{apex(a.players, best)}, where {100 / a.players:.0f}% is level; {(time.time() - start) / 60:.0f} min"
            )
            log.write(round=number, against=best or "race", win_rate=rate)
            verdict.write_text("better" if rate["value"] > 1 / a.players else "worse")
        if verdict.read_text() == "better":
            best = names
    kind = "two" if a.players == 2 else "four"
    log.say(
        f"the best agent is apex:{kind}="
        + "+".join(str(a.run / f"{x}.safetensors") if x.startswith("nets-") else x for x in best)
        if best
        else "no round was better than the agent race"
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("stopped; the same command goes on")
