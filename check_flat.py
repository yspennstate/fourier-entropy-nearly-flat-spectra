"""Finite checks of the reflection lemma, the stability inequality and the example.

Frequencies are bit masks. Run: python check_flat.py
"""
import itertools
import math
import random

import numpy as np

C0 = (1 + math.e) * math.log(2)


def walsh(values):
    """Integer Walsh sums: out[s] = sum_x g(x) (-1)^{s.x}."""
    out = np.array(values, dtype=np.int64)
    step = 1
    while step < len(out):
        for start in range(0, len(out), 2 * step):
            a = out[start:start + step].copy()
            b = out[start + step:start + 2 * step].copy()
            out[start:start + step] = a + b
            out[start + step:start + 2 * step] = a - b
        step *= 2
    return out


def exponents(sums, n):
    """d(s) with g^(s) = odd * 2^-d(s), on the support."""
    out = {}
    for s, v in enumerate(sums.tolist()):
        if v:
            two = (v & -v).bit_length() - 1
            out[s] = n - two
    return out


def parity(x):
    return bin(x).count("1") & 1


def check_reflection(trials=4000, seed=1):
    rng = random.Random(seed)
    tested = 0
    for _ in range(trials):
        n = rng.randint(3, 8)
        kind = rng.choice((1, 1, 3))
        values = [rng.choice((-kind, -1, 1, kind)) if rng.random() < .9 else 0 for _ in range(1 << n)]
        sums = walsh(values)
        d = exponents(sums, n)
        if not d:
            continue
        m = rng.randint(0, 2)
        rows = [rng.getrandbits(n) for _ in range(m)]
        y = [rng.getrandbits(1) for _ in range(m)]
        for k in range(m, n + 2):
            fiber = [s for s in d if d[s] > k and all(parity(s & r) == v for r, v in zip(rows, y))]
            for t in range((k - m) // 2 + 1):
                low = sum(1 for s in fiber if bin(s).count("1") <= t)
                high = sum(1 for s in fiber if bin(s).count("1") > k - m - t)
                assert low <= high, (n, values, rows, y, k, t)
                tested += 1
    return tested


def stability(values, n, nu=None):
    sums = walsh(values)
    d = exponents(sums, n)
    support = sorted(d)
    if nu is None:
        total = float(sum(int(sums[s]) ** 2 for s in support))
        nu = {s: int(sums[s]) ** 2 / total for s in support}
    big_d = sum(nu[s] * d[s] for s in nu)
    big_j = sum(nu[s] * bin(s).count("1") for s in nu)
    gap = math.log2(len(support)) - sum(-w * math.log2(w) for w in nu.values() if w > 0)
    if big_d <= 2 * big_j + 1e-12:
        return 0.0
    return (big_d - 2 * big_j) ** 2 / (4 * C0 * big_d * max(gap, 1e-300))


def check_stability(seed=2):
    worst = 0.0
    for code in range(1 << 16):                      # every sign on four bits
        values = [1 if code >> x & 1 else -1 for x in range(16)]
        worst = max(worst, stability(values, 4))
    rng = random.Random(seed)
    for _ in range(3000):                            # random integer functions, random laws
        n = rng.randint(3, 8)
        values = [rng.choice((-3, -1, 0, 0, 1, 3)) for _ in range(1 << n)]
        support = [s for s, v in enumerate(walsh(values).tolist()) if v]
        if not support:
            continue
        light = min(support, key=lambda s: bin(s).count("1"))
        weights = {s: rng.random() ** 4 + (5.0 if s == light else 0.0) for s in support}
        total = sum(weights.values())
        worst = max(worst, stability(values, n, {s: w / total for s, w in weights.items()}))
    return worst


def check_example():
    """The separating example with address length 1, two gate bits and a bent function on four bits,
    computed from the truth table and compared with the closed formulas."""
    d, k, n = 1, 2, 4
    bits = 2 + d + 1 + k + n                          # data, address, y, gate, u
    values = []
    for x in range(1 << bits):
        data, z, y = x & 3, x >> 2 & 1, x >> 3 & 1
        gate, u = x >> 4 & 3, x >> 6 & 15
        if gate == 0:
            bent = (u & u >> 1 & 1) ^ (u >> 2 & u >> 3 & 1)
            values.append((-1) ** (y ^ bent))
        else:
            values.append((-1) ** (data >> z & 1))
    p = (walsh(values) / float(1 << bits)) ** 2
    entropy = float(-sum(v * math.log2(v) for v in p if v > 0))
    influence = float(sum(p[s] * bin(s).count("1") for s in range(1 << bits)))
    delta = 2.0 ** -k
    main = (1 - delta) ** 2 * (2 * d - 2 * math.log2(1 - delta))
    extensions = delta * (1 - delta) * (2 * d + 2 * k)
    other = delta * (n + 2 * k)
    formula_i = (1 - delta) * (1 + d / 2) + delta * (1 + n / 2) + k * delta
    assert abs(entropy - (main + extensions + other)) < 1e-9
    assert abs(influence - formula_i) < 1e-9
    return entropy, influence


def example_by_formula(d):
    k = d * d
    n = 2.0 ** k
    delta = 2.0 ** -k
    entropy = ((1 - delta) ** 2 * (2 * d - 2 * math.log2(1 - delta))
               + delta * (1 - delta) * (2 * d + 2 * k) + 1 + 2 * k * delta)   # delta * n = 1
    influence = (1 - delta) * (1 + d / 2) + delta + 0.5 + k * delta
    return entropy - 2 * d - 1, entropy / influence


def check_parameters(steps=3000):
    """Section 3: at the chosen parameters the lower bound for Gamma/D exceeds 1 - 3 eta."""
    smallest = float("inf")
    for i in range(1, steps + 1):
        eta = i / (3 * steps)
        x0 = eta ** 2 / (4 * math.log(4 / eta))
        lam = 2 / eta * math.log(4 / eta)
        bound = (1 - eta) * math.log2((1 + math.exp(-lam * x0)) / (1 + math.exp(-lam * (eta - x0))))
        assert x0 < eta / 2 and bound >= 1 - 1.58 * eta > 1 - 3 * eta, eta
        smallest = min(smallest, (bound - (1 - 3 * eta)) / eta)
    return smallest


if __name__ == "__main__":
    print("parameters of section 3, smallest margin divided by eta: %.3f" % check_parameters())
    print("reflection lemma, inequalities tested:", check_reflection())
    print("stability, largest ratio of left side to right side: %.4f" % check_stability())
    print("example d=1 (entropy, influence) from the truth table, equal to the formulas: %.6f %.6f" % check_example())
    for d in (3, 5, 7, 20):
        excess, ratio = example_by_formula(d)
        print("example d=%d: H - (2d+1) = %.6f, H/I = %.4f" % (d, excess, ratio))
