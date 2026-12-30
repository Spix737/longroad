"""The rounds of a graph net as one function with a backward pass written by hand.

A GPU spends most of the time of such a net moving node rows through its memory: those of 4,096
positions are some 150 MB. Written by hand, a step adds into the output of a matrix product
instead of making a new tensor for every sum, only what the backward pass needs is kept, and the
rows of all nodes never leave the function. With `half` they are 16-bit numbers, while weights
and their gradients stay 32-bit. All in all it takes half the time of `GraphNet.plain_rounds`.

`tests/test_nets.py` compares results and gradients of both.
"""

import torch

threshold_backward = torch.ops.aten.threshold_backward

# With 16 bits, gradients are multiplied so that the largest that comes in is about this. Inside
# the backward pass they grow to 40 times that, now and then to more, and 65,504 is the limit.
SCALE = 32.0


def outer(d, x):
    """The gradient `d^T x` of a weight, in 32 bits: a 16-bit sum over all nodes of a batch would
    lose its small terms."""
    if d.dtype == torch.float32:
        return d.t() @ x
    out = 0
    for i in range(0, len(d), 1 << 17):
        out = out + d[i : i + (1 << 17)].float().t() @ x[i : i + (1 << 17)].float()
    return out


class Trunk(torch.autograd.Function):
    """`forward(adjacent, half, inputs, gather, g, *weights)` gives the global row, the mean rows
    of vertices, edges and hexes, and the rows at the places of moves, or None.

    - `adjacent`: matrices for the means over neighbours: hexes of a vertex, edges of a vertex,
      vertices of a hex, vertices of an edge.
    - `inputs`: of vertices, edges and hexes, [nodes * batch, inputs].
    - `gather`: None, or for vertices, edges and hexes the rows wanted (among [nodes * batch])
      and where in the result they go, and the length of the result.
    - `weights`: weight and bias of the embeddings of vertices, edges and hexes, then of the two
      layers of vertices, hexes, edges and the global node, round after round.
    """

    @staticmethod
    def forward(ctx, adjacent, half, inputs, gather, g, *weights):
        kind = torch.float16 if half else torch.float32
        B, W = g.shape
        VH, VE, HV, EV = (a.to(kind) for a in adjacent)
        fv, fe, fh = (x.to(kind) for x in inputs)
        nv, nh, ne = VH.shape[0], VH.shape[1], VE.shape[1]
        w = [x.to(kind) for x in weights]
        g = g.to(kind)
        v, e, h = (torch.addmm(b, x, m.t()) for x, m, b in ((fv, w[0], w[1]), (fe, w[2], w[3]), (fh, w[4], w[5])))
        saved, rounds = [], []
        for r in range(6, len(w), 16):
            p = w[r : r + 16]
            rounds.append(p)
            (vw, vb, vw2, vb2), (hw, hb, hw2, hb2), (ew, eb, ew2, eb2), (gw, gb, gw2, gb2) = (
                p[0:4],
                p[4:8],
                p[8:12],
                p[12:16],
            )
            g0 = g
            # Vertices hear [v, mean of hexes, mean of edges, g]. What all nodes hear alike is
            # multiplied once, and hexes are multiplied before the mean, for there are fewer.
            alike = torch.addmm(vb, g, vw[:, 3 * W :].t()).view(1, -1)
            hx = h @ vw[:, W : 2 * W].t()
            u = torch.addmm(alike, VH, hx.view(nh, -1)).view(-1, W)
            me = (VE @ e.view(ne, -1)).view(-1, W)
            u.addmm_(me, vw[:, 2 * W : 3 * W].t()).addmm_(v, vw[:, :W].t()).clamp_(min=0)
            v0, uv = v, u
            v = (v + vb2).addmm_(u, vw2.t())
            # Hexes hear [h, mean of vertices, g].
            alike = torch.addmm(hb, g, hw[:, 2 * W :].t()).view(1, -1)
            mv = (HV @ v.view(nv, -1)).view(-1, W)
            u = alike.repeat(nh, 1).view(-1, W).addmm_(mv, hw[:, W : 2 * W].t()).addmm_(h, hw[:, :W].t()).clamp_(min=0)
            h0, uh = h, u
            h = (h + hb2).addmm_(u, hw2.t())
            # Edges hear [e, mean of vertices, g].
            alike = torch.addmm(eb, g, ew[:, 2 * W :].t()).view(1, -1)
            vx = v @ ew[:, W : 2 * W].t()
            u = torch.addmm(alike, EV, vx.view(nv, -1)).view(-1, W).addmm_(e, ew[:, :W].t()).clamp_(min=0)
            e0, ue = e, u
            e = (e + eb2).addmm_(u, ew2.t())
            # The global node hears [g, mean of all v, mean of all e, mean of all h].
            x = torch.cat([g, v.view(nv, B, W).mean(0), e.view(ne, B, W).mean(0), h.view(nh, B, W).mean(0)], 1)
            u = torch.addmm(gb, x, gw.t()).clamp_(min=0)
            g = (g + gb2).addmm_(u, gw2.t())
            saved.append((g0, v0, me, uv, h0, mv, uh, e0, ue, v, x, u))
        there = None
        if gather is not None:
            *wanted, count = gather
            there = v.new_zeros(count, W)
            for rows, (i, at) in zip((v, e, h), wanted):
                there.index_copy_(0, at, rows.index_select(0, i))
            there = there.float()
        ctx.state = (saved, rounds, (VH, VE, HV, EV), (fv, fe, fh), gather, (B, W, nv, ne, nh, kind))
        # The means after the last round are in what the global node heard.
        x = x.float()
        return g.float(), x[:, W : 2 * W], x[:, 2 * W : 3 * W], x[:, 3 * W :], there

    @staticmethod
    def backward(ctx, dg, dmv, dme, dmh, dn):
        saved, rounds, (VH, VE, HV, EV), inputs, gather, (B, W, nv, ne, nh, kind) = ctx.state
        ctx.state = None
        scale = 1.0
        into = [dg, dmv, dme, dmh] + ([] if gather is None else [dn])
        if kind == torch.float16:
            top = torch.stack([x.abs().max() for x in into]).max().clamp(min=1e-20)
            scale = torch.exp2(torch.floor(torch.log2(SCALE / top)))
            into = [(x * scale).to(kind) for x in into]
        else:
            into[0] = into[0].clone()
        dg, dmv, dme, dmh = into[:4]
        dv, de, dh = (
            (d / n).unsqueeze(0).expand(n, B, W).reshape(-1, W).contiguous()
            for d, n in ((dmv, nv), (dme, ne), (dmh, nh))
        )
        if gather is not None:
            for d, (i, at) in zip((dv, de, dh), gather[:3]):
                d.index_add_(0, i, into[4].index_select(0, at))
        grads = []
        full = torch.float32
        for p, (g0, v0, me, uv, h0, mv, uh, e0, ue, v1, x, ug) in zip(reversed(rounds), reversed(saved)):
            (vw, _, vw2, _), (hw, _, hw2, _), (ew, _, ew2, _), (gw, _, gw2, _) = p[0:4], p[4:8], p[8:12], p[12:16]
            # The global node.
            second = [outer(dg, ug), dg.sum(0, dtype=full)]
            d = threshold_backward(dg @ gw2, ug, 0)
            of_g = [outer(d, x), d.sum(0, dtype=full), *second]
            dx = d @ gw
            dg = dg.add_(dx[:, :W])
            dv.view(nv, B, W).add_(dx[:, W : 2 * W], alpha=1.0 / nv)
            de.view(ne, B, W).add_(dx[:, 2 * W : 3 * W], alpha=1.0 / ne)
            dh.view(nh, B, W).add_(dx[:, 3 * W :], alpha=1.0 / nh)
            # Edges.
            second = [outer(de, ue), de.sum(0, dtype=full)]
            d = de @ ew2
            d = threshold_backward.grad_input(d, ue, 0, grad_input=d)
            sent = (EV.t() @ d.view(ne, -1)).view(-1, W)
            alike = d.view(ne, B, W).sum(0)
            of_e = [torch.cat([outer(d, e0), outer(sent, v1), outer(alike, g0)], 1), alike.sum(0, dtype=full), *second]
            de.addmm_(d, ew[:, :W])
            dv.addmm_(sent, ew[:, W : 2 * W])
            dg.addmm_(alike, ew[:, 2 * W :])
            # Hexes.
            second = [outer(dh, uh), dh.sum(0, dtype=full)]
            d = dh @ hw2
            d = threshold_backward.grad_input(d, uh, 0, grad_input=d)
            alike = d.view(nh, B, W).sum(0)
            of_h = [torch.cat([outer(d, h0), outer(d, mv), outer(alike, g0)], 1), alike.sum(0, dtype=full), *second]
            dh.addmm_(d, hw[:, :W])
            dv.view(nv, -1).addmm_(HV.t(), (d @ hw[:, W : 2 * W]).view(nh, -1))
            dg.addmm_(alike, hw[:, 2 * W :])
            # Vertices.
            second = [outer(dv, uv), dv.sum(0, dtype=full)]
            d = dv @ vw2
            d = threshold_backward.grad_input(d, uv, 0, grad_input=d)
            sent = (VH.t() @ d.view(nv, -1)).view(-1, W)
            alike = d.view(nv, B, W).sum(0)
            of_v = [
                torch.cat([outer(d, v0), outer(sent, h0), outer(d, me), outer(alike, g0)], 1),
                alike.sum(0, dtype=full),
                *second,
            ]
            dv.addmm_(d, vw[:, :W])
            de.view(ne, -1).addmm_(VE.t(), (d @ vw[:, 2 * W : 3 * W]).view(nv, -1))
            dh.addmm_(sent, vw[:, W : 2 * W])
            dg.addmm_(alike, vw[:, 3 * W :])
            grads = of_v + of_h + of_e + of_g + grads
        embeddings = [x for d, f in zip((dv, de, dh), inputs) for x in (outer(d, f), d.sum(0, dtype=full))]
        out = [dg.float(), *embeddings, *grads]
        if kind == torch.float16:
            out = [x / scale for x in out]
        return (None, None, None, None, *out)
