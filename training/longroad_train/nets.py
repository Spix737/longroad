"""The nets. Each is the same function as its counterpart in the engine, and its parameters have
the same names, so nets go back and forth with `from_engine` and `to_engine`."""

import longroad
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .trunk import Trunk

CODES = longroad.encoding()
WHERE = longroad.geometry()
KINDS = ("hex", "vertex", "edge")
COUNT = {"hex": 19, "vertex": 54, "edge": 72}


def layers(*sizes, end=False):
    """Linear layers with ReLUs between them, and one after the last if `end`."""
    out = []
    for a, b in zip(sizes, sizes[1:]):
        out += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*(out if end else out[:-1]))


def sizes(arrays, name):
    """The hidden sizes of the layers `name` in a net's arrays."""
    shapes = [x.shape for k, x in arrays.items() if k.startswith(name + ".") and k.endswith("weight")]
    return [s[0] for s in shapes[:-1]]


def spread(x):
    """Mean and standard deviation of the columns. What hardly varies is not scaled up."""
    std = x.std(0)
    return x.mean(0), np.where(std < 0.01, 1, std).astype(np.float32)


def normal(x, mean, std):
    """What never varied has a deviation of 0, and is not scaled."""
    return (x - mean) / torch.where(std > 0, std, 1)


class Net(nn.Module):
    """What all nets have in common: the way to the engine and back."""

    kind = ""
    notes = {}

    @classmethod
    def from_engine(cls, net):
        """`net` is a `longroad.Net`, or a name or file for one."""
        net = net if isinstance(net, longroad.Net) else longroad.Net(net)
        if net.kind != cls.kind:
            raise ValueError(f"this is a {net.kind} net, not a {cls.kind} net")
        arrays = net.arrays()
        out = cls.like(arrays, net.notes)
        # Notes go along, the licence among them: a net that is trained on is made from the old.
        out.notes = net.notes
        out.load_state_dict({k: torch.from_numpy(x.copy()) for k, x in arrays.items()})
        return out

    def to_engine(self):
        arrays = {k: x.detach().cpu().float().numpy() for k, x in self.state_dict().items()}
        return longroad.Net.from_arrays(arrays, {**self.notes, **self.own_notes()})

    def own_notes(self):
        return {"kind": self.kind}


class Rows(dict):
    """Rows from the engine as tensors on one device, by name."""

    def __init__(self, arrays, device="cpu"):
        super().__init__({k: x if torch.is_tensor(x) else torch.from_numpy(x).to(device) for k, x in arrays.items()})

    def __len__(self):
        return len(self["context"])

    def take(self, j):
        """The rows `j`. Their moves are packed one after the other: `row` says which of the
        rows each belongs to, and `start` where each row's moves begin."""
        out = {k: self[k][j] for k in self if k not in ("offsets", "moves", "places")}
        if "offsets" in self:
            first = self["offsets"][j]
            count = self["offsets"][j + 1] - first
            start = count.cumsum(0) - count
            row = torch.repeat_interleave(torch.arange(len(j), device=j.device), count)
            at = torch.arange(len(row), device=j.device) - start[row] + first[row]
            out.update(row=row, start=start, moves=self["moves"][at], places=self["places"][at].long())
        return Batch(out)


class Batch(Rows):
    def __init__(self, tensors):
        dict.__init__(self, tensors)

    def to(self, device):
        return Batch({k: x.to(device, non_blocking=True) for k, x in self.items()})


def log_softmax(logits, row, rows):
    """The logs of the moves' probabilities. The logits of all rows are packed, see `Rows.take`."""
    top = torch.full((rows,), -torch.inf, device=logits.device).scatter_reduce(0, row, logits.detach(), "amax")
    x = logits - top[row]
    return x - torch.zeros(rows, device=x.device).index_add(0, row, x.exp()).log()[row]


class GraphNet(Net):
    """A policy or a critic, or both. crates/longroad/src/net/graph.rs describes the net."""

    kind = "graph"

    def __init__(self, players=2, detail="full", width=64, rounds=3, context=(192,), policy=(96,), value=None):
        """`context`, `policy` and `value` are the hidden sizes of these parts; without a policy
        or a value they are None. A critic reads the detail "hidden"."""
        super().__init__()
        self.players, self.width = players, width
        reads = CODES["context_len"][detail][players - 2]
        fields = CODES["fields"][detail]
        # How each field of the board becomes inputs: a table with a row for every byte.
        self.fields = {}
        inputs = {}
        for kind, known in zip(KINDS, fields):
            self.fields[kind] = known
            inputs[kind] = 0
            for i, (_, rule, n) in enumerate(CODES[f"{kind}_fields"][:known]):
                self.register_buffer(f"table_{kind}_{i}", field_table(rule, n), persistent=False)
                inputs[kind] += int(n) + 2 if rule == "number" else 1 if rule == "times" else int(n)
        self.odds_at = CODES["odds_at"][players - 2]
        self.context = layers(reads, *context, width)
        self.embed = nn.ModuleDict({kind: nn.Linear(inputs[kind], width) for kind in KINDS})
        hears = {"vertex": 4, "hex": 3, "edge": 3, "global": 4}
        self.rounds = nn.ModuleList(
            nn.ModuleDict({kind: layers(n * width, width, width) for kind, n in hears.items()}) for _ in range(rounds)
        )
        self.register_buffer("context_mean", torch.zeros(reads))
        self.register_buffer("context_std", torch.ones(reads))
        self.policy = self.value = None
        if policy is not None:
            self.policy = layers(2 * width + CODES["move_len"], *policy, 1)
            self.register_buffer("move_mean", torch.zeros(CODES["move_len"]))
            self.register_buffer("move_std", torch.ones(CODES["move_len"]))
        if value is not None:
            self.value = layers(4 * width + reads, *value, 1)
            # No opinion until it has learned something.
            nn.init.zeros_(self.value[-1].weight)
            nn.init.zeros_(self.value[-1].bias)
        for name, x in adjacency().items():
            self.register_buffer(name, x, persistent=False)
        # How the rounds are worked out: see `nodes`.
        self.mode = "fast"

    @classmethod
    def like(cls, arrays, notes):
        """A net of the same shape as the engine's."""
        players = int(notes["players"])
        reads = arrays["context.0.weight"].shape[1]
        inputs = [arrays[f"embed.{kind}.weight"].shape[1] for kind in KINDS]
        for detail in ("basic", "odds", "full", "hidden"):
            net = cls(
                players,
                detail,
                arrays["embed.hex.weight"].shape[0],
                len({k.split(".")[1] for k in arrays if k.startswith("rounds.")}),
                sizes(arrays, "context"),
                sizes(arrays, "policy") if "policy.0.weight" in arrays else None,
                sizes(arrays, "value") if "value.0.weight" in arrays else None,
            )
            if net.context[0].in_features == reads and [net.embed[kind].in_features for kind in KINDS] == inputs:
                return net
        raise ValueError("the net reads something that this version does not know")

    def own_notes(self):
        return {"kind": self.kind, "players": str(self.players)}

    def fit(self, rows):
        """Sets the normalisation of a fresh net by some rows of the kind it will read."""
        n = len(self.context_mean)
        for name, x in [("context", rows["context"][:, :n])] + ([("move", rows["moves"])] if self.policy else []):
            mean, std = spread(np.asarray(x))
            getattr(self, f"{name}_mean").copy_(torch.from_numpy(mean))
            getattr(self, f"{name}_std").copy_(torch.from_numpy(std))

    def features(self, batch):
        """The inputs of all nodes of each kind: [nodes, rows, inputs]."""
        out, at = {}, 0
        for kind in KINDS:
            n, fields = COUNT[kind], len(CODES[f"{kind}_fields"])
            codes = batch["board"][:, at : at + n * fields].view(-1, n, fields).permute(2, 1, 0).long()
            at += n * fields
            parts = []
            for i in range(self.fields[kind]):
                if CODES[f"{kind}_fields"][i][1] == "number":
                    # The odds of the hex's number, in the next roll and by the dice cards left.
                    column = (codes[i] - 2).clamp(min=0).t()
                    on = (codes[i] > 0) * (7.2 / CODES["odds_scale"])
                    parts += [
                        (batch["context"][:, k : k + 11].gather(1, column).t() * on).unsqueeze(-1) for k in self.odds_at
                    ]
                parts.append(F.embedding(codes[i], getattr(self, f"table_{kind}_{i}")))
            out[kind] = torch.cat(parts, -1)
        return out

    def nodes(self, batch):
        """The rows of the nodes after the last round: the global one, the means of the vertices,
        edges and hexes, and the ones at the moves' places."""
        c = normal(batch["context"][:, : len(self.context_mean)], self.context_mean, self.context_std)
        g, x = self.context(c), self.features(batch)
        places = batch.get("places") if self.policy is not None else None
        if self.mode == "plain":
            return (c, *self.plain_rounds(g, x, places, batch))
        # The same with a backward pass written by hand: twice as fast on a GPU, and with "half"
        # in 16 bits.
        adjacent = (self.vertex_hexes, self.vertex_edges, self.hex_vertices, self.edge_vertices)
        weights = [w for kind in ("vertex", "edge", "hex") for w in (self.embed[kind].weight, self.embed[kind].bias)]
        for r in self.rounds:
            layers = [r[kind][i] for kind in ("vertex", "hex", "edge", "global") for i in (0, 2)]
            weights += [w for layer in layers for w in (layer.weight, layer.bias)]
        gather = None
        if places is not None:
            gather = []
            for first, n in ((0, 54), (54, 72), (126, 19)):
                at = ((places >= first) & (places < first + n)).nonzero().squeeze(1)
                gather.append(((places[at] - first) * len(g) + batch["row"][at], at))
            gather.append(len(places))
        inputs = tuple(x[kind].flatten(0, 1) for kind in ("vertex", "edge", "hex"))
        return (c, *Trunk.apply(adjacent, self.mode == "half", inputs, gather, g, *weights))

    def plain_rounds(self, g, x, places, batch):
        v, e, h = (self.embed[kind](x[kind]) for kind in ("vertex", "edge", "hex"))

        def mean(adjacent, x):
            return (adjacent @ x.flatten(1)).view(len(adjacent), *x.shape[1:])

        def hear(update, own, *others):
            return own + update(torch.cat([own, *others, g.expand_as(own)], -1))

        for r in self.rounds:
            v = hear(r["vertex"], v, mean(self.vertex_hexes, h), mean(self.vertex_edges, e))
            h = hear(r["hex"], h, mean(self.hex_vertices, v))
            e = hear(r["edge"], e, mean(self.edge_vertices, v))
            g = g + r["global"](torch.cat([g, v.mean(0), e.mean(0), h.mean(0)], -1))
        there = None
        if places is not None:
            there = torch.cat([v, e, h])[places.clamp(min=0), batch["row"]] * (places >= 0).unsqueeze(1)
        return g, v.mean(0), e.mean(0), h.mean(0), there

    def logits(self, nodes, batch):
        """One for each move of the batch."""
        moves = normal(batch["moves"], self.move_mean, self.move_std)
        return self.policy(torch.cat([nodes[1][batch["row"]], moves, nodes[5]], -1)).squeeze(-1)

    def raw_value(self, nodes):
        """The value before its tanh: half the log of the odds to win."""
        c, g, v, e, h = nodes[:5]
        return self.value(torch.cat([g, v, e, h, c], -1)).squeeze(-1)

    def forward(self, batch):
        """The logits of the moves and the value, None for what the net does not have."""
        nodes = self.nodes(batch)
        return (
            None if self.policy is None else self.logits(nodes, batch),
            None if self.value is None else self.raw_value(nodes).tanh(),
        )


def field_table(rule, n):
    """What each byte of a field stands for. The two odds of a hex's number come before it."""
    if rule == "times":
        return torch.arange(256.0).unsqueeze(1) * n
    n = int(n)
    if rule == "one_of":
        return torch.eye(n)
    if rule == "one_or_none":
        return torch.cat([torch.zeros(1, n), torch.eye(n)])
    table = torch.zeros(13, n)
    for i, number in enumerate(CODES["numbers"]):
        table[number, i] = 1
    return table


def adjacency():
    """Matrices that take means over the neighbours of all nodes of a kind."""
    vertex_hexes, vertex_edges = torch.zeros(54, 19), torch.zeros(54, 72)
    for h, around in enumerate(WHERE["hex_vertices"]):
        vertex_hexes[around, h] = 1
    for e, ends in enumerate(WHERE["edges"]):
        vertex_edges[ends, e] = 1
    pairs = {
        "vertex_hexes": vertex_hexes,
        "vertex_edges": vertex_edges,
        "hex_vertices": vertex_hexes.t(),
        "edge_vertices": vertex_edges.t(),
    }
    return {name: x / x.sum(1, keepdim=True) for name, x in pairs.items()}


class ValueNet(Net):
    """Every seat's chance of winning, for Apex. crates/longroad/src/eval/value.rs describes it:
    each seat gets a score from its own numbers and, with an encoder, from the mean code of the
    others, plus a multiple of the log of its chance by the race calculus."""

    kind = "value"

    def __init__(self, encoder=(128, 64), head=(64,), dropout=0.0):
        super().__init__()
        n = CODES["features"]
        self.encoder = layers(n, *encoder, end=True) if encoder else None
        self.head = layers(2 * encoder[-1] if encoder else n, *head, 1)
        self.drop = nn.Dropout(dropout)
        self.prior = nn.Parameter(torch.tensor(1.0))
        self.register_buffer("mean", torch.zeros(n))
        self.register_buffer("std", torch.ones(n))
        with torch.no_grad():
            # At first it says what the race calculus says.
            self.head[-1].weight.mul_(0.1)
            self.head[-1].bias.zero_()

    @classmethod
    def like(cls, arrays, notes):
        encoder = [x.shape[0] for k, x in arrays.items() if k.startswith("encoder.") and k.endswith("weight")]
        return cls(encoder, sizes(arrays, "head"))

    def run(self, part, x):
        for layer in part:
            x = layer(x)
            if isinstance(layer, nn.ReLU):
                x = self.drop(x)
        return x

    def forward(self, features, race, players):
        """The logs of the chances: [rows, 4]. Seats that do not exist have none."""
        there = torch.arange(4, device=players.device) < players.unsqueeze(1)
        x = normal(features, self.mean, self.std)
        if self.encoder is not None:
            codes = self.run(self.encoder, x) * there.unsqueeze(-1)
            others = (codes.sum(1, keepdim=True) - codes) / (players.view(-1, 1, 1) - 1)
            x = torch.cat([codes, others], -1)
        score = self.prior * race + self.run(self.head, x).squeeze(-1)
        return score.masked_fill(~there, -1e9).log_softmax(-1)


class LuckNet(Net):
    """How good each outcome of a chance event is, from one look at the position before it."""

    kind = "luck"

    def __init__(self, context=(256, 128), head=(96, 48)):
        super().__init__()
        reads = CODES["context_len"]["odds"][0]
        self.context = layers(reads, *context, end=True)
        self.from_context = nn.Linear(context[-1], head[0])
        self.from_outcome = nn.Linear(CODES["outcome_len"], head[0])
        self.head = layers(*head, 1)
        self.register_buffer("context_mean", torch.zeros(reads))
        self.register_buffer("context_std", torch.ones(reads))

    @classmethod
    def like(cls, arrays, notes):
        context = [x.shape[0] for k, x in arrays.items() if k.startswith("context.") and k.endswith("weight")]
        return cls(context, [arrays["from_context.weight"].shape[0], *sizes(arrays, "head")])

    def own_notes(self):
        return {"kind": self.kind, "players": "2"}

    def forward(self, context, outcomes):
        """[events, context] and [events, outcomes, numbers] to [events, outcomes]."""
        x = self.context(normal(context, self.context_mean, self.context_std))
        return self.head(F.relu(self.from_context(x).unsqueeze(1) + self.from_outcome(outcomes))).squeeze(-1)
