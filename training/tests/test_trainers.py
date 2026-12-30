"""Every trainer runs from beginning to end at a tiny size, and its nets play."""

import json

import longroad
import torch
from longroad_train import imitate, luck, ppo, values
from longroad_train.common import Average, careful_step, value_loss
from longroad_train.soap import Soap
from torch import nn


def run(trainer, folder, options, **files):
    """Starts a trainer as from the command line."""
    files = (x for name, path in files.items() for x in (f"--{name}", str(path)))
    trainer.main([str(folder), *options.split(), *files, "--threads", "2", "--device", "cpu"])


def nets(folder):
    return {name: folder / f"{name}.safetensors" for name in ("policy", "critic")}


def lines(folder):
    return [json.loads(x) for x in (folder / "log.jsonl").read_text().splitlines()]


def test_imitation_then_self_play(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    run(imitate, first, "--agent greedy --games 20 --width 16 --rounds 1 --epochs 3 --batch 128")
    of_policy = [x for x in lines(first) if x["net"] == "policy"]
    assert of_policy[-1]["loss"] < of_policy[0]["loss"], "it must learn something"
    sizes = "--games 16 --critic-rows 256 --critic-batch 128 --steps 2 --piece 256 --sets 2"
    often = "--snapshot-every 1 --snapshots 2 --measure-every 2"
    run(ppo, second, f"{sizes} {often} --iterations 2", **nets(first))
    # The same command with more iterations goes on where it stopped.
    run(ppo, second, f"{sizes} {often} --iterations 3", **nets(first))
    log = lines(second)
    assert [x["iteration"] for x in log] == [0, 1, 2]
    assert all(x["steps"] == 2 for x in log)
    assert "against_first" in log[1] and "against_first" in log[2]
    assert sorted(x.stem for x in (second / "snapshots").iterdir()) == ["1", "2", "3"]
    out = longroad.match(f"policy:net={second / 'policy.safetensors'}", "random", "duel", sets=2, threads=2)
    assert out["illegal"] == {"candidate": 0, "opponent": 0}


def test_self_play_with_four_players(tmp_path):
    first, second, third = (tmp_path / x for x in ("first", "second", "third"))
    small = "--width 16 --rounds 1 --epochs 1 --batch 64"
    run(imitate, first, f"--agent random --setup classic --games 2 --rate 0.1 {small}")
    sizes = "--games 4 --critic-rows 128 --critic-batch 64 --steps 1 --sets 1"
    run(ppo, second, f"--setup classic --iterations 1 {sizes}", **nets(first))
    # Without the luck, the critic has something else to learn from the same games.
    run(ppo, third, f"--setup classic --iterations 1 {sizes} --luck apex", **nets(first))
    assert lines(second)[0]["critic_loss"] != lines(third)[0]["critic_loss"]


def test_a_luck_net(tmp_path):
    run(luck, tmp_path, "--policy duel-free --games 4 --epochs 1 --batch 128 --context 16 --head 16 8")
    net = longroad.Net(tmp_path / "luck.safetensors")
    assert net.kind == "luck"
    out = longroad.match("greedy", "random", "duel", sets=2, judge=net, threads=2)
    assert out["adjusted"] is not None


def test_rounds_of_value_nets(tmp_path):
    options = "--games 10 --horizon 2 --epochs 1 --sets 1"
    run(values, tmp_path, f"{options} --rounds 1")
    # What is done is not done again.
    before = (tmp_path / "rows-1.npz").stat().st_mtime_ns
    run(values, tmp_path, f"{options} --rounds 2")
    assert (tmp_path / "rows-1.npz").stat().st_mtime_ns == before
    assert [x["round"] for x in lines(tmp_path)] == [1, 2]
    assert longroad.Net(tmp_path / "nets-2-4.safetensors").kind == "value"


def test_soap_finds_its_way_where_adam_does_not():
    """A least-squares problem whose inputs are strongly correlated."""
    torch.manual_seed(0)
    x = torch.randn(4096, 12) @ torch.diag(torch.logspace(0, -1.5, 12)) @ torch.linalg.qr(torch.randn(12, 12))[0]
    y = x @ torch.randn(12, 3) * 3

    def left_over(make):
        torch.manual_seed(1)
        net = nn.Linear(12, 3)
        optimizer = make(net)
        for i in range(600):
            j = torch.randint(4096, (256,))
            optimizer.param_groups[0]["lr"] = 0.1 * (1 - i / 600)
            optimizer.zero_grad()
            (net(x[j]) - y[j]).square().mean().backward()
            optimizer.step()
        return float((net(x) - y).square().mean().detach())

    adam = left_over(lambda net: torch.optim.Adam(net.parameters(), eps=1e-6))
    soap = left_over(lambda net: Soap(net, wait=20, every=10))
    assert soap < adam / 100


def test_soap_is_adam_while_it_waits():
    nets = []
    for make in (lambda net: torch.optim.Adam(net.parameters(), 0.01, eps=1e-6), lambda net: Soap(net, 0.01, wait=100)):
        torch.manual_seed(1)
        net = nn.Sequential(nn.Linear(5, 7), nn.ReLU(), nn.Linear(7, 2))
        optimizer = make(net)
        for i in range(20):
            torch.manual_seed(i)
            optimizer.zero_grad()
            net(torch.randn(16, 5)).square().sum().backward()
            optimizer.step()
        nets.append(net)
    for a, b in zip(*(net.parameters() for net in nets)):
        torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-5)


def test_a_step_that_is_not_finite_is_left_out():
    net = nn.Linear(2, 1)
    optimizer = torch.optim.SGD(net.parameters(), 1.0)
    before = net.weight.detach().clone()
    net.weight.grad, net.bias.grad = torch.tensor([[float("inf"), 0.0]]), torch.zeros(1)
    assert not careful_step(optimizer)
    assert torch.equal(net.weight, before)


def test_averages_and_losses():
    net = nn.Linear(1, 1)
    mean = Average(net, 0.9)
    with torch.no_grad():
        net.weight += 1
    mean.add(net)
    assert torch.allclose(mean.net.weight, net.weight - 0.1)
    # The best answer to a target is the target.
    raw = torch.linspace(-3, 3, 601)
    best = raw[value_loss(raw, torch.full_like(raw, 0.5)).argmin()]
    assert abs(float(best.tanh()) - 0.5) < 0.01
