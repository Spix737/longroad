"""What the trainers share."""

import copy
import json
import math
import time

import torch
import torch.nn.functional as F


def pick_device(name=None):
    return torch.device(name or ("cuda" if torch.cuda.is_available() else "cpu"))


def pick_setup(text):
    """A setup by name, or in JSON: '{"players": 3}' is the classic game for three."""
    return json.loads(text) if text.startswith("{") else text


def fast_mode(net, device):
    """The quickest way for a graph net to learn on this device, see `GraphNet.nodes`."""
    net.mode = "half" if device.type == "cuda" else "fast"
    return net


def save(net, path):
    """Writes a net in one go: whoever reads the file never finds half of one."""
    part = path.with_suffix(".part")
    net.to_engine().save(part)
    part.replace(path)


def careful_step(optimizer, limit=1.0):
    """A step with gradients of at most this norm. If one is not finite there is no step, and the
    answer is False: 16-bit numbers overflow on a rare row, and such a step would ruin the net."""
    params = [p for g in optimizer.param_groups for p in g["params"]]
    norm = torch.nn.utils.clip_grad_norm_(params, limit)
    if not math.isfinite(float(norm)):
        return False
    optimizer.step()
    return True


def value_loss(raw, target):
    """The log loss of the chance to win, (1 + v) / 2 with v = tanh(raw), one for each row.

    A target without luck can lie beyond 1 or -1. There the log loss has no floor, and a critic
    that recognises such a row could gain without end: so opinions above 99.97% cost extra."""
    return (
        F.binary_cross_entropy_with_logits(2 * raw, (1 + target) / 2, reduction="none")
        + 0.5 * F.relu(raw.abs() - 4).square()
    )


def cosine(done, start=1.0, end=0.0):
    """From `start` to `end` as `done` goes from 0 to 1."""
    return end + (start - end) * 0.5 * (1 + math.cos(math.pi * min(1.0, max(0.0, done))))


class Average:
    """The running mean of a net's weights, which plays better than the last ones."""

    def __init__(self, net, keep):
        self.net, self.keep, self.n = copy.deepcopy(net).requires_grad_(False), keep, 0

    @torch.no_grad()
    def add(self, net):
        self.n += 1
        keep = min(self.keep, self.n / (self.n + 9))
        for mean, x in zip(self.net.parameters(), net.parameters()):
            mean.lerp_(x, 1 - keep)

    def state_dict(self):
        return {"net": self.net.state_dict(), "n": self.n}

    def load_state_dict(self, state):
        self.net.load_state_dict(state["net"])
        self.n = state["n"]


class Log:
    """Says things, and writes rows of numbers to a file, one JSON object a line."""

    def __init__(self, path):
        self.path, self.start = path, time.time()

    def say(self, text):
        print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)

    def write(self, **row):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
