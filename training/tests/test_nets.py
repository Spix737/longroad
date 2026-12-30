"""The PyTorch nets must be the same functions as the engine's, and both ways to work out the
rounds must have the same gradients."""

import longroad
import numpy as np
import pytest
import torch
from longroad_train.nets import GraphNet, LuckNet, Rows, ValueNet, log_softmax


def positions(players=2, detail="hidden", games=3):
    setup = "duel" if players == 2 else "classic"
    decisions, _ = longroad.demos("greedy", setup, games=games, rate=0.1, detail=detail)
    return decisions


def every(rows):
    return torch.arange(len(rows["context"]))


@pytest.mark.parametrize("name", ["duel-policy", "duel-critic", "duel-free"])
@pytest.mark.parametrize("mode", ["fast", "plain"])
def test_a_graph_net_reads_like_the_engine(name, mode):
    rows = positions()
    net = GraphNet.from_engine(name)
    net.mode = mode
    logits, value = net(Rows(rows).take(every(rows)))
    said = longroad.Net(name).read(rows)
    for mine, key in ((logits, "logits"), (value, "value")):
        assert (mine is None) == (key not in said)
        if mine is not None:
            np.testing.assert_allclose(mine.detach().numpy(), said[key], atol=2e-4)


@pytest.mark.parametrize("players", [2, 3, 4])
@pytest.mark.parametrize("detail", ["basic", "odds", "full", "hidden"])
def test_a_fresh_net_goes_to_the_engine_and_back(players, detail):
    torch.manual_seed(1)
    setup = {**longroad.CLASSIC, "players": players} if players > 2 else longroad.DUEL
    rows, _ = longroad.demos("random", setup, games=1, rate=0.05, detail=detail)
    net = GraphNet(players, detail, width=16, rounds=2, context=(24,), policy=(12,), value=(20, 8))
    net.fit(rows)
    torch.nn.init.normal_(net.value[-1].weight)
    there = net.to_engine()
    said = there.read(rows)
    logits, value = net(Rows(rows).take(every(rows)))
    np.testing.assert_allclose(logits.detach().numpy(), said["logits"], atol=2e-4)
    np.testing.assert_allclose(value.detach().numpy(), said["value"], atol=2e-4)
    back = GraphNet.from_engine(there)
    assert all(torch.equal(a, b) for a, b in zip(net.state_dict().values(), back.state_dict().values()))


def test_both_ways_have_the_same_gradients():
    rows = positions()
    batch = Rows(rows).take(every(rows))
    grads = []
    for mode in ("plain", "fast"):
        torch.manual_seed(3)
        net = GraphNet(2, "hidden", width=16, rounds=3, context=(24,), policy=(12,), value=(20,))
        net.fit(rows)
        net.double()
        torch.nn.init.normal_(net.value[-1].weight)
        net.mode = mode
        doubled = type(batch)({k: x.double() if x.is_floating_point() else x for k, x in batch.items()})
        nodes = net.nodes(doubled)
        (net.logits(nodes, doubled).square().mean() + net.raw_value(nodes).square().mean()).backward()
        grads.append({k: p.grad for k, p in net.named_parameters()})
    for k, g in grads[0].items():
        torch.testing.assert_close(g, grads[1][k], rtol=1e-4, atol=1e-6, msg=k)


def test_probabilities_of_packed_moves():
    logits = torch.tensor([1.0, 2.0, 3.0, 500.0, 499.0])
    row = torch.tensor([0, 0, 0, 1, 1])
    got = log_softmax(logits, row, 2)
    want = torch.cat([logits[:3].log_softmax(0), logits[3:].log_softmax(0)])
    torch.testing.assert_close(got, want)


@pytest.mark.parametrize("name", ["apex-four-1", "apex-four-3", "apex-two-2"])
def test_a_value_net_reads_like_the_engine(name):
    players = 2 if "two" in name else 4
    setup = "duel" if players == 2 else "classic"
    rows = longroad.labels("greedy", setup=setup, games=1, rates={"playouts": 1, "horizon": 1, "main": 0.05})
    net = ValueNet.from_engine(name).eval()
    said = longroad.Net(name).read(rows)["chances"]
    mine = net(*(torch.from_numpy(rows[k]) for k in ("features", "race", "players"))).exp().detach().numpy()
    np.testing.assert_allclose(mine[:, :players], said[:, :players], atol=1e-4)
    back = ValueNet.from_engine(net.to_engine())
    assert all(torch.equal(a, b) for a, b in zip(net.state_dict().values(), back.state_dict().values()))


def test_the_luck_net_reads_like_the_engine():
    rows = longroad.events("duel-policy", "duel-critic", games=1, rate=0.3)
    net = LuckNet.from_engine("duel-luck")
    said = longroad.Net("duel-luck").read(rows)["values"]
    mine = net(torch.from_numpy(rows["context"]), torch.from_numpy(rows["outcomes"]).float()).detach().numpy()
    real = rows["odds"] > 0
    np.testing.assert_allclose(mine[real], said[real], atol=1e-4)


def test_notes_stay_with_a_net():
    assert GraphNet.from_engine("duel-policy").to_engine().notes == longroad.Net("duel-policy").notes
