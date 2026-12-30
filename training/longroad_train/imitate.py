"""Teaches fresh nets to play like an agent: a policy its moves, a critic the outcomes of its games.

    python -m longroad_train.imitate runs/first --agent apex --games 2000

plays the games, learns from them, and writes `policy.safetensors` and `critic.safetensors` to
the folder. They are a start for `longroad_train.ppo`, which makes them stronger than the agent
they come from. To start from nothing, imitate the agent `random`.
"""

import argparse
import copy
import math
import pathlib
import time

import longroad
import torch

from .common import Average, Log, careful_step, cosine, fast_mode, pick_device, pick_setup, save, value_loss
from .nets import GraphNet, Rows, log_softmax


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=pathlib.Path, help="the folder for the nets")
    p.add_argument("--agent", default="apex", help="who is imitated, see `longroad agents`")
    p.add_argument("--setup", type=pick_setup, default="duel", help='"duel", "classic" or JSON')
    p.add_argument("--games", type=int, default=2000)
    p.add_argument("--rate", type=float, default=0.5, help="the share of decisions that become rows")
    p.add_argument("--seed", type=int, default=1, help="of the first game")
    p.add_argument("--detail", default="full", choices=["basic", "odds", "full"], help="how much the policy reads")
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--threads", type=int, help="for the games")
    p.add_argument("--device")
    return p.parse_args(argv)


def policy_loss(net, batch):
    """The surprise at the moves played, and whether they were the net's favourites."""
    logits = net.logits(net.nodes(batch), batch)
    logs = log_softmax(logits, batch["row"], len(batch))
    chosen = batch["start"] + batch["chosen"]
    best = torch.full((len(batch),), -torch.inf, device=logits.device).scatter_reduce(0, batch["row"], logits, "amax")
    return -logs[chosen], (logits[chosen] == best).float()


def critic_loss(net, batch):
    """The log loss, and the squared error."""
    raw = net.raw_value(net.nodes(batch))
    return value_loss(raw, batch["target"]), (raw.tanh() - batch["target"]).square()


def fit(net, loss, rows, unseen, a, device, log):
    """Goes over the rows up to `a.epochs` times and returns the averaged net, as it was when it
    did best in games it had not seen. A critic soon knows the outcomes of its games by heart."""
    net, mean = fast_mode(net.to(device), device), Average(net.to(device), 0.999)
    optimizer = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-4)
    steps, done = a.epochs * max(1, len(rows) // a.batch), 0
    best = (math.inf, 0, None)
    for epoch in range(a.epochs):
        start = time.time()
        for j in torch.randperm(len(rows)).tensor_split(steps // a.epochs):
            optimizer.param_groups[0]["lr"] = a.lr * cosine(done / steps) * min(1.0, (done + 1) / 100)
            optimizer.zero_grad(set_to_none=True)
            batch = rows.take(j).to(device)
            loss(net, batch)[0].mean().backward()
            careful_step(optimizer)
            mean.add(net)
            done += 1
        with torch.no_grad():
            sums = [
                torch.stack([x.sum() for x in loss(mean.net, unseen.take(j).to(device))])
                for j in torch.arange(len(unseen)).split(a.batch)
            ]
        first, second = (torch.stack(sums).sum(0) / len(unseen)).tolist()
        log.say(f"  epoch {epoch + 1}: {first:.4f}, {second:.4f} on games it has not seen; {time.time() - start:.0f} s")
        log.write(net="policy" if loss is policy_loss else "critic", epoch=epoch + 1, loss=first, second=second)
        if first < best[0]:
            best = (first, epoch, copy.deepcopy(mean.net))
        elif epoch - best[1] == 2:
            break
    return best[2]


def main(argv=None):
    a = arguments(argv)
    device = pick_device(a.device)
    a.run.mkdir(parents=True, exist_ok=True)
    log = Log(a.run / "log.jsonl")
    players = longroad.Game(a.setup).setup["players"]
    log.say(f"playing {a.games} games of {a.agent}")
    options = {"rate": a.rate, "detail": a.detail, "threads": a.threads}
    seen = longroad.demos(a.agent, a.setup, games=a.games, seed=a.seed, **options)
    # Rows of one game are alike, so the nets are judged by other games, not by other rows.
    others = longroad.demos(a.agent, a.setup, games=max(1, a.games // 20), seed=a.seed + a.games, **options)
    torch.manual_seed(a.seed)
    policy = GraphNet(players, a.detail, a.width, a.rounds)
    critic = GraphNet(players, "hidden", a.width, a.rounds, policy=None, value=(256, 128))
    for net, name, loss, rows, unseen, said in (
        (policy, "policy", policy_loss, seen[0], others[0], "log loss and share of moves foretold"),
        (critic, "critic", critic_loss, seen[1], others[1], "log loss and squared error"),
    ):
        net.fit(rows)
        log.say(f"the {name} learns from {len(rows['context'])} rows: {said}")
        save(fit(net, loss, Rows(rows), Rows(unseen), a, device, log), a.run / f"{name}.safetensors")
    log.say(f"wrote {a.run / 'policy.safetensors'} and {a.run / 'critic.safetensors'}")


if __name__ == "__main__":
    main()
