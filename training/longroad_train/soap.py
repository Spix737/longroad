"""SOAP (Vyas and others 2024, arXiv 2409.11321): Adam, for every linear layer in the axes in
which the coordinates of its gradient are least correlated."""

import torch


def axes(x):
    """Eigenvalues and eigenvectors. In 64 bits and on one thread: beside games on every core,
    several threads would wait for each other."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return torch.linalg.eigh(x.double().cpu())
    finally:
        torch.set_num_threads(threads)


class Soap(torch.optim.Optimizer):
    """Weight and bias of a layer are one matrix. Its axes are the eigenvectors of the running
    means of `g g'` and `g' g`, new ones every `every` steps. For the first `wait` steps, in which
    these means are measured, they are the plain ones, and that is Adam."""

    def __init__(self, model, lr=2e-4, betas=(0.9, 0.999), eps=1e-6, every=20, wait=100):
        pairs = [(m.weight, m.bias) for m in model.modules() if isinstance(m, torch.nn.Linear)]
        if sum(w.numel() + b.numel() for w, b in pairs) != sum(p.numel() for p in model.parameters()):
            raise ValueError("every parameter must belong to a linear layer with a bias")
        super().__init__([p for pair in pairs for p in pair], dict(lr=lr, betas=betas, eps=eps, every=every, wait=wait))

    @staticmethod
    def fresh(w):
        a, b = w.shape[0], w.shape[1] + 1

        def zeros(*shape):
            return torch.zeros(*shape, device=w.device)

        return {
            "steps": 0,
            "mean": zeros(a, b),
            "square": zeros(a, b),
            "left": zeros(a, a),
            "right": zeros(b, b),
            "QL": torch.eye(a, device=w.device),
            "QR": torch.eye(b, device=w.device),
        }

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            (b1, b2), params = group["betas"], group["params"]
            for w, b in zip(params[::2], params[1::2]):
                if w.grad is None:
                    continue
                s = self.state[w]
                if not s:
                    s.update(self.fresh(w))
                g = torch.cat([w.grad, b.grad[:, None]], 1).float()
                s["steps"] += 1
                n = int(s["steps"])
                s["left"].lerp_(g @ g.T, 1 - b2)
                s["right"].lerp_(g.T @ g, 1 - b2)
                turned = s["QL"].T @ g @ s["QR"]
                s["mean"].lerp_(g, 1 - b1)
                s["square"].mul_(b2).addcmul_(turned, turned, value=1 - b2)
                if n == group["wait"] or n > group["wait"] and n % group["every"] == 0:
                    (el, ql), (er, qr) = (axes(x / (1 - b2**n)) for x in (s["left"], s["right"]))
                    ql, qr = ql.float().to(g.device), qr.float().to(g.device)
                    if n == group["wait"]:
                        # The squares in the first axes, as if both sides were independent.
                        el, er = el.clamp(min=0), er.clamp(min=0)
                        s["square"] = (
                            (el[:, None] * er[None] / el.sum().clamp(min=1e-300) * (1 - b2**n)).float().to(g.device)
                        )
                    else:
                        # From the old axes, as if the coordinates there were uncorrelated.
                        s["square"] = (ql.T @ s["QL"]) ** 2 @ s["square"] @ (s["QR"].T @ qr) ** 2
                    s["QL"], s["QR"] = ql, qr
                d = (
                    (s["QL"].T @ s["mean"] @ s["QR"])
                    / (1 - b1**n)
                    / ((s["square"] / (1 - b2**n)).sqrt() + group["eps"])
                )
                d = s["QL"] @ d @ s["QR"].T
                w.sub_(d[:, :-1], alpha=group["lr"])
                b.sub_(d[:, -1], alpha=group["lr"])
