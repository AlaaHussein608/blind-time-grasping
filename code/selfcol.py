"""Self-collision network in plain numpy, for the MPPI rollouts (plan Step 4.17).

  net = SelfCollisionNet("selfcol_net.npz")
  d_hat = net(q)             # q (N, 7) -> predicted minimum distance between the robot links [m], (N,)
  penalty wherever d_hat - net.eps_self < 0        (Eq. 17)

  python3 selfcol.py         forward-pass time on this machine for one MPPI solve (15000 configurations)
"""

import numpy as np


def features(q):
    """STORM's input encoding: [sin q, cos q] (N, 14), float32."""
    return np.hstack([np.sin(q), np.cos(q)]).astype(np.float32)


def forward(Ws, bs, q):
    """MLP forward pass, q (N, 7) -> (N,) minimum link distance [m]."""
    h = features(q)
    for W, b in zip(Ws[:-1], bs[:-1]):
        h = h @ W
        h += b
        np.maximum(h, 0.0, out=h)                        # ReLU in place: a third faster than np.maximum(h @ W + b, 0)
    return (h @ Ws[-1] + bs[-1])[:, 0]


class SelfCollisionNet:
    def __init__(self, path="selfcol_net.npz"):
        z = np.load(path)
        n = int(z["n_layers"])
        self.Ws = [z[f"W{i}"] for i in range(n)]
        self.bs = [z[f"b{i}"] for i in range(n)]
        self.eps_self = float(z["eps_self"])
        self.arch = str(z["arch"])
        self.pairs = list(z["pairs"])

    def __call__(self, q):
        return forward(self.Ws, self.bs, q)


if __name__ == "__main__":
    import sys
    import time

    if sys.argv[1:] in (["-h"], ["--help"]):
        print(__doc__)
        sys.exit(0)

    net = SelfCollisionNet()
    Q = np.random.default_rng(0).uniform(-2.8, 2.8, (15000, 7))
    net(Q)
    t0 = time.perf_counter()
    for _ in range(50):
        net(Q)
    print(f"network '{net.arch}', eps_self {net.eps_self * 1e3:.1f} mm; "
          f"forward pass on 15000 configurations: {(time.perf_counter() - t0) / 50 * 1e3:.1f} ms")
