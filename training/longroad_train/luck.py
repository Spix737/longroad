"""Trains a net that says how lucky the dice, cards drawn and cards stolen of a duel were.

    python -m longroad_train.luck runs/luck

lets a policy play itself, asks a critic about every outcome of every chance event, and teaches a
small net to say the same from one look at the position before. The net is 20 times as fast as
the critic. Whatever it learns, the luck it finds is zero on average, so results adjusted by it
stay true: what it misses stays in them as noise.
"""

import argparse
import pathlib
import time

import longroad
import torch

from .common import Log, careful_step, cosine, pick_device, save
from .nets import LuckNet, spread

KINDS = ("rolls", "cards drawn", "cards stolen")


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=pathlib.Path, help="the folder for the net")
    p.add_argument("--policy", default="duel-policy", help="who plays: a name from longroad.nets() or a file")
    p.add_argument("--critic", default="duel-critic")
    p.add_argument("--games", type=int, default=2000)
    p.add_argument("--rate", type=float, default=1.0, help="the share of chance events that become rows")
    p.add_argument("--seed", type=int, default=1, help="of the first game")
    p.add_argument("--context", type=int, nargs="+", default=[256, 128], help="hidden sizes")
    p.add_argument("--head", type=int, nargs="+", default=[96, 48])
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--threads", type=int, help="for the games")
    p.add_argument("--device")
    return p.parse_args(argv)


def variance(x, odds):
    """Of `x` over the outcomes of each event. The luck of an outcome is what it is worth above
    the mean, so a net need not know what a position is worth, only what sets outcomes apart."""
    mean = (odds * x).sum(1, keepdim=True)
    return (odds * (x - mean).square()).sum(1)


def main(argv=None):
    a = arguments(argv)
    device = pick_device(a.device)
    a.run.mkdir(parents=True, exist_ok=True)
    log = Log(a.run / "log.jsonl")
    log.say(f"playing {a.games} games")
    options = {"rate": a.rate, "threads": a.threads}
    rows, unseen = (
        {
            k: torch.from_numpy(x)
            for k, x in longroad.events(
                longroad.Net(a.policy), longroad.Net(a.critic), games=n, seed=s, **options
            ).items()
        }
        for n, s in ((a.games, a.seed), (max(1, a.games // 20), a.seed + a.games))
    )
    torch.manual_seed(a.seed)
    net = LuckNet(a.context, a.head)
    for x, value in zip(
        (net.context_mean, net.context_std), spread(rows["context"][:, : len(net.context_mean)].numpy())
    ):
        x.copy_(torch.from_numpy(value))
    net.to(device)

    def errors(rows, j):
        context, outcomes, odds, values = (
            rows[k][j].to(device).float() for k in ("context", "outcomes", "odds", "values")
        )
        return variance(net(context[:, : len(net.context_mean)], outcomes) - values, odds), variance(values, odds)

    def judge():
        with torch.no_grad():
            left, all = (
                torch.cat(x).cpu()
                for x in zip(*(errors(unseen, j) for j in torch.arange(len(unseen["odds"])).split(4096)))
            )
        parts = [
            f"{name} {100 * (1 - float(left[at].sum() / all[at].sum())):.1f}%"
            for k, name in enumerate(KINDS)
            if (at := unseen["kinds"] == k).any()
        ]
        whole = 1 - float(left.sum() / all.sum())
        return whole, f"explains {100 * whole:.1f}% of the luck ({', '.join(parts)})"

    optimizer = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-4)
    n = len(rows["odds"])
    each = max(1, n // a.batch)
    log.say(f"learning from {n} events")
    for epoch in range(a.epochs):
        start = time.time()
        for step, j in enumerate(torch.randperm(n).tensor_split(each), epoch * each):
            optimizer.param_groups[0]["lr"] = a.lr * cosine(step / (a.epochs * each)) * min(1.0, (step + 1) / 200)
            optimizer.zero_grad(set_to_none=True)
            errors(rows, j)[0].mean().backward()
            careful_step(optimizer)
        whole, text = judge()
        log.say(f"  epoch {epoch + 1}: {text}; {time.time() - start:.0f} s")
        log.write(epoch=epoch + 1, explained=whole)
    save(net, a.run / "luck.safetensors")
    log.say(f"wrote {a.run / 'luck.safetensors'}")


if __name__ == "__main__":
    main()
