"""Makes a policy stronger by letting it play against itself.

    python -m longroad_train.ppo runs/mine

goes on from the nets of the duel agent. It is proximal policy optimisation with some changes
that `docs/training.md` explains. What it needs: a GPU helps a lot, games use all CPU cores, and
the defaults take about 6 GB of memory.

The folder gets `policy.safetensors` and `critic.safetensors` after every iteration, `log.jsonl`,
snapshots and the state of the training. Ctrl+C stops, and the same command goes on.
"""

import argparse
import json
import pathlib
import time
from concurrent.futures import ThreadPoolExecutor

import longroad
import numpy as np
import torch

from .common import Average, Log, careful_step, cosine, fast_mode, pick_device, pick_setup, save, value_loss
from .nets import GraphNet, Rows, log_softmax
from .soap import Soap


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=pathlib.Path, help="the folder of this run")
    p.add_argument(
        "--policy", default="duel-policy", help="the net to start from: a name from longroad.nets() or a file"
    )
    p.add_argument("--critic", default="duel-critic")
    p.add_argument("--setup", type=pick_setup, default="duel", help='"duel", "classic" or JSON')
    p.add_argument("--iterations", type=int, default=2000)
    p.add_argument("--games", type=int, default=8192, help="games an iteration")
    p.add_argument("--seed", type=int, default=1_000_000_000, help="of the first game")
    p.add_argument(
        "--luck",
        help='who takes the luck out of the training: a luck net, "apex" for any number of players, or "none". '
        "Usually it is duel-luck in duels, and nobody else",
    )
    p.add_argument("--lam", type=float, default=0.8, help="lambda of the advantages")
    p.add_argument("--critic-lam", type=float, default=0.89, help="lambda of the critic's targets")
    p.add_argument("--keep", type=float, default=0.5, help="the share of decisions in the second draw")
    p.add_argument("--lr", type=float, default=2.4e-4, help="the learning rate of the policy")
    p.add_argument("--critic-lr", type=float, default=2e-4)
    p.add_argument("--last-lr", type=float, default=1 / 8, help="the part of both that is left at the end")
    p.add_argument("--falling", type=float, default=0.2, help="the share of the run, at its end, in which they fall")
    p.add_argument("--steps", type=int, default=10, help="steps of the policy an iteration")
    p.add_argument("--critic-rows", type=int, default=200_000, help="rows an iteration that the critic learns from")
    p.add_argument("--critic-batch", type=int, default=8192)
    p.add_argument("--critic-memory", type=int, default=8, help="iterations whose rows the critic draws from")
    p.add_argument("--piece", type=int, default=4096, help="rows on the GPU at a time")
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--entropy", type=float, default=0.003)
    p.add_argument(
        "--most-kl", type=float, default=0.02, help="an iteration that moves the policy further than this is cut short"
    )
    p.add_argument("--average", type=float, default=0.97, help="how much of the averaged policy stays, each iteration")
    p.add_argument("--critic-average", type=float, default=0.9)
    p.add_argument("--self-share", type=float, default=0.8, help="the share of games against itself")
    p.add_argument("--snapshot-every", type=int, default=25)
    p.add_argument("--snapshots", type=int, default=10, help="how many of the last ones play as rivals")
    p.add_argument("--measure-every", type=int, default=100, help="iterations between matches against the first policy")
    p.add_argument("--sets", type=int, default=2000, help="sets of such a match")
    p.add_argument("--threads", type=int, help="for the games")
    p.add_argument("--device")
    return p.parse_args(argv)


class Trainer:
    def __init__(self, a):
        self.a, self.device = a, pick_device(a.device)
        (a.run / "snapshots").mkdir(parents=True, exist_ok=True)
        self.log = Log(a.run / "log.jsonl")
        self.policy, self.critic = (
            fast_mode(GraphNet.from_engine(x).to(self.device), self.device) for x in (a.policy, a.critic)
        )
        if self.policy.policy is None or self.critic.value is None:
            raise SystemExit("the policy needs a net with a policy, and the critic one with a value")
        # What else a net can do would take part in nothing and only keep the optimiser waiting.
        self.policy.value = self.critic.policy = None
        duel = longroad.Game(a.setup).setup["players"] == 2
        self.luck = {None: "duel-luck" if duel else None, "none": None}.get(a.luck, a.luck)
        self.optimizer, self.critic_optimizer = Soap(self.policy, a.lr), Soap(self.critic, a.critic_lr)
        self.mean, self.critic_mean = Average(self.policy, a.average), Average(self.critic, a.critic_average)
        self.memory = []
        self.done, self.hours = 0, 0.0
        self.parts = {
            "policy": self.policy,
            "critic": self.critic,
            "optimizer": self.optimizer,
            "critic_optimizer": self.critic_optimizer,
            "mean": self.mean,
            "critic_mean": self.critic_mean,
        }
        longroad.add_net("first", self.policy.to_engine())
        if (a.run / "state.pt").exists():
            state = torch.load(a.run / "state.pt", map_location=self.device, weights_only=True)
            for name, part in self.parts.items():
                part.load_state_dict(state[name])
            self.done, self.hours = state["done"], state["hours"]
            self.log.say(f"going on after iteration {self.done}")
        for i in self.snapshots():
            longroad.add_net(f"snapshot-{i}", longroad.Net(a.run / f"snapshots/{i}.safetensors"))
        (a.run / "settings.json").write_text(json.dumps(vars(a), indent=1, default=str))

    def snapshots(self):
        """The iterations whose policies are rivals now."""
        every = self.a.snapshot_every
        return [i for i in range(every, self.done + 1, every)][-self.a.snapshots :]

    def play(self, i):
        """The games of iteration `i`, by the nets as they are now."""
        a = self.a
        rivals = ["policy:net=first"] + [f"policy:net=snapshot-{k},temperature=1" for k in self.snapshots()]
        nets = self.policy.to_engine(), self.critic_mean.net.to_engine()
        keep = {"share": a.keep, "entropy": a.entropy, "critic_rows": a.critic_rows}

        def go():
            start = time.time()
            seed = a.seed + i * a.games
            out = longroad.self_play(
                *nets,
                a.setup,
                games=a.games,
                seed=seed,
                self_share=a.self_share,
                rivals=[(r, 1.0) for r in rivals],
                lam=a.lam,
                critic_lam=a.critic_lam,
                luck=self.luck,
                keep=keep,
                rounded=True,
                threads=a.threads,
            )
            return out, time.time() - start

        return self.player.submit(go)

    def learn_policy(self, rows, spread):
        a = self.a
        n, mean_weight = len(rows), rows["weight"].mean()
        rows["advantage"] /= spread
        # The policy that played these games is one iteration old. The clip range is around the
        # one of now, and importance weights make up for the difference.
        with torch.no_grad():
            rows["before"] = torch.cat(
                [self.log_probs(rows.take(j))[0] for j in torch.arange(n, device=self.device).split(a.piece)]
            )
        rows["importance"] = (rows["before"] - rows["log_prob"]).exp().clamp(max=2)
        sums, steps = dict.fromkeys(("entropy", "kl"), 0.0), 0
        for j in torch.randperm(n, device=self.device).tensor_split(a.steps):
            self.optimizer.zero_grad(set_to_none=True)
            kl = 0.0
            for k in j.split(a.piece):
                batch = rows.take(k)
                chosen, entropy = self.log_probs(batch)
                x, advantage = chosen - batch["before"], batch["advantage"]
                ratio = x.exp()
                gain = batch["importance"] * torch.minimum(
                    ratio * advantage, ratio.clamp(1 - a.clip, 1 + a.clip) * advantage
                )
                share = batch["weight"] / (mean_weight * len(j))
                (-(share * (gain + a.entropy * entropy)).sum()).backward()
                kl += float((share * (ratio - 1 - x)).detach().sum())
                sums["entropy"] += float((share * entropy).detach().sum()) / a.steps
            sums["kl"] = max(sums["kl"], kl)
            if kl > a.most_kl:
                break
            steps += careful_step(self.optimizer)
        return {**sums, "steps": steps}

    def log_probs(self, batch):
        """Of the moves played, and the entropies."""
        logs = log_softmax(self.policy.logits(self.policy.nodes(batch), batch), batch["row"], len(batch))
        entropy = torch.zeros(len(batch), device=logs.device).index_add(0, batch["row"], -logs.exp() * logs)
        return logs[batch["start"] + batch["chosen"]], entropy

    def learn_critic(self, rows, i):
        a, net, rng = self.a, self.critic, np.random.default_rng(i)
        # Rows of one game are alike, so a critic learns the games by heart before the rows.
        # Drawing from the games of several iterations helps.
        self.memory = [*self.memory, rows][-a.critic_memory :]
        loss_sum, steps, tries = 0.0, 0, max(1, a.critic_rows // a.critic_batch)
        for _ in range(tries):
            counts = np.bincount(rng.integers(len(self.memory), size=a.critic_batch), minlength=len(self.memory))
            picks = [np.sort(rng.integers(len(m["target"]), size=c)) for m, c in zip(self.memory, counts)]
            batch = Rows(
                {
                    k: np.concatenate([m[k][j] for m, j in zip(self.memory, picks)])
                    for k in ("context", "board", "target")
                },
                self.device,
            )
            self.critic_optimizer.zero_grad(set_to_none=True)
            for k in torch.arange(len(batch), device=self.device).split(
                a.critic_batch if self.device.type == "cuda" else a.piece
            ):
                piece = batch.take(k)
                loss = value_loss(net.raw_value(net.nodes(piece)), piece["target"]).sum() / len(batch)
                loss.backward()
                loss_sum += float(loss.detach()) / tries
            steps += careful_step(self.critic_optimizer)
        return {"critic_loss": loss_sum, "critic_steps": steps}

    def learn(self, i, batch):
        a = self.a
        part = cosine((i / a.iterations - (1 - a.falling)) / max(a.falling, 1e-9), 1.0, a.last_lr)
        self.optimizer.param_groups[0]["lr"] = a.lr * part * min(1.0, (i + 1) / 10)
        self.critic_optimizer.param_groups[0]["lr"] = a.critic_lr * part
        torch.manual_seed(i)
        out = {"lr": a.lr * part, "rows": len(batch["policy"]["chosen"])}
        out.update(self.learn_policy(Rows(batch["policy"], self.device), batch["stats"]["spread"]))
        out.update(self.learn_critic(batch["critic"], i))
        self.mean.add(self.policy)
        self.critic_mean.add(self.critic)
        return out

    def measure(self):
        """A match of the averaged policy against the first one."""
        longroad.add_net("now", self.mean.net.to_engine())
        out = longroad.match(
            "policy:net=now",
            "policy:net=first",
            self.a.setup,
            sets=max(2, self.a.sets),
            seed=1,
            threads=self.a.threads,
        )
        best = out["adjusted"]
        self.log.say(
            f"against the first policy: {100 * best['value']:.2f}% ± {196 * best['error']:.2f} ({out['games']} games)"
        )
        return best

    def save(self):
        run = self.a.run
        save(self.mean.net, run / "policy.safetensors")
        save(self.critic_mean.net, run / "critic.safetensors")
        if self.done % self.a.snapshot_every == 0:
            save(self.policy, run / f"snapshots/{self.done}.safetensors")
            longroad.add_net(f"snapshot-{self.done}", self.policy.to_engine())
        state = {name: part.state_dict() for name, part in self.parts.items()}
        torch.save({**state, "done": self.done, "hours": self.hours}, run / "state.part")
        (run / "state.part").replace(run / "state.pt")

    def run(self):
        a = self.a
        with ThreadPoolExecutor(1) as self.player:
            ahead = None
            while self.done < a.iterations:
                i, start = self.done, time.time()
                batch, played = (ahead or self.play(i)).result()
                # The next games go on while the nets learn from these.
                ahead = self.play(i + 1) if i + 1 < a.iterations else None
                learning = time.time()
                row = self.learn(i, batch)
                stats, learned = batch["stats"], time.time() - learning
                del batch
                self.done += 1
                self.hours += (time.time() - start) / 3600
                self.save()
                rivals = np.sum(stats["rivals"], 0)
                row.update(
                    iteration=i,
                    turns=stats["turns"],
                    explained=stats["explained"],
                    not_first=stats["not_first"],
                    rivals=rivals.tolist(),
                    played_s=played,
                    learned_s=learned,
                    hours=self.hours,
                )
                if self.done % a.measure_every == 0 or self.done == a.iterations:
                    ahead and ahead.result()
                    row["against_first"] = self.measure()
                self.log.write(**row)
                self.log.say(
                    f"{self.done:5}: {row['rows']} rows, played {played:.1f} s, learned {learned:.1f} s; "
                    f"won {rivals[0]} of {rivals[1]} against rivals; "
                    f"entropy {row['entropy']:.3f}, KL {row['kl']:.5f}, critic explains {100 * row['explained']:.1f}%"
                )


def main(argv=None):
    trainer = Trainer(arguments(argv))
    try:
        trainer.run()
    except KeyboardInterrupt:
        trainer.log.say(f"stopped after iteration {trainer.done}; the same command goes on from there")


if __name__ == "__main__":
    main()
