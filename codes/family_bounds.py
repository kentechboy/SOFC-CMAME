"""Interval test for the 512-interval existence bound, with four free dispersions."""

from itertools import product
from multiprocessing import Pool

import numpy as np
import pandas as pd
from flint import ctx, arb

from companion import witness
from dispersion_box import problem
from verify_coupled import HERE, DATA, E, R, T0, SCALE, ZERO, ONE, A, H, TOTAL, up


def auxiliary(case, grid):
    v = np.exp(-case[-1][-2] * grid)
    for _ in range(8):
        v, _ = witness(case, grid, v, True)
    return v


def cover():
    # Multiples of 0.01, in the order A,N,H,W.
    knots = ((0.5, 1, 2), (0.25, 1, 4), (0.25, 0.5, 1, 2, 4), (0.5, 2))
    assert all(
        (b[0], b[-1]) == e and all(l < r for l, r in zip(b, b[1:]))
        for b, e in zip(knots, ((0.5, 2), (0.25, 4), (0.25, 4), (0.5, 2)))
    )
    return list(product(*[list(zip(b, b[1:])) for b in knots]))


FEEDS = [10, 12, 15, 18, 22, 27, 33, 40, 50, 62, 76, 94, 116, 144, 175, 200]


def test(row):
    ctx.prec = 128
    name, temp, box = row
    node, fields, _, grid, _ = problem(name, temp, box, 448, trial_builder=auxiliary)
    p = list(map(arb, DATA[name]["selected"]["parameters"]))
    K = (p[7] + 120000 / R * (1 / T0 - 1 / (arb(temp) + arb("273.15")))).exp()
    c = (arb(".40") + p[12].exp()) / SCALE
    # All powers and exponents are decimal constants carried as balls.
    X = list(map(arb, grid))
    widths = [y - x for x, y in zip(X, X[1:])]
    d = [(arb(l) / 100, arb(u) / 100) for l, u in box]
    large = arb(max(b for a, b in box[:3])) / 100
    lam = [large / l for l, r in d[:3]]
    # Corner bound on |D/d_i-D/d_A|.
    delta = [large * (abs(1 / l - 1 / d[0][1]).max(abs(1 / r - 1 / d[0][0]))) for l, r in d[1:3]]
    dh = d[2][1]
    Z = [x + dh * (1 - ((x - 1) / dh).exp()) for x in X[1:]]
    S = arb("0.000008")

    def check(left, right):
        U = fields(left, right)
        a = left[0]
        z = c / a
        load = K / a
        ga = lng = base = ZERO
        data = []
        hmin = tmin = ONE
        for i, (dx, zh) in enumerate(zip(widths, Z)):
            u = (U[0][0][i + 1] - lam[0] * S).max(ZERO)
            top = (U[0][1][i] + lam[0] * S).min(ONE)
            n = (1 - U[1][1][i] - (lam[1] + delta[0]) * S).max(ZERO) / 2
            h = 3 * (1 - U[2][1][i] - (lam[2] + delta[1]) * S) / 2 - z * zh
            t = u + n + h
            assert h > 0 and t > 0
            den = h + E * t
            H1 = -H * (1 + E) / den - TOTAL / t
            N1 = -H * E / den - TOTAL / t
            rate = load * top**A * den**H * t**TOTAL
            lng += dx * z * H1
            ga += dx * rate * (3 * delta[1] * H1 + delta[0] * N1) / 2
            mass = ONE + S
            for k in range(3):
                mass = mass.min(1 - U[k][0][i + 1] + (lam[k] + 1) * S)
            # If G is the primitive defect, F(x)=integral_0^x f is
            # 1-pi+G <= 1-W_i+S. Also F(1)<=1+S, by clipping.
            # The log-rate derivative turns a field perturbation into
            # a multiple of f. Use a positive secant through S=8e-6.
            gain = ((3 * delta[1] * H1 + delta[0] * N1) / 2 * S).expm1() / S
            data.append((mass, gain))
            base = base.max(rate)
            hmin = hmin.min(h)
            tmin = tmin.min(t)
        # Discrete summation by parts with the nonincreasing majorant.
        tail = parts = ZERO
        for mass, gain in reversed(data):
            peak = gain.max(tail)
            parts += mass * (peak - tail)
            tail = peak
        return [up(lng), up(ga), up(base), -up(-hmin), -up(-tmin), up(parts)]

    results = []
    previous = None
    for feed in FEEDS:
        right = node(feed)
        if previous is not None and feed > FEEDS[0]:
            start, left = previous
            bounds = check(left, right)
            endpoints = [value for interval in box for value in interval]
            results.append([name, temp, *endpoints, start, feed, left[1][1], right[2][1], *bounds])
        previous = feed, right
    return results


COLS = (
    "model temp a0 a1 n0 n1 h0 h1 w0 w1 q0 q1 slow shigh growth gain fmax hmin tmin parts".split()
)


def validate(df):
    keys = []
    for model, temp, box in jobs():
        endpoints = [value for interval in box for value in interval]
        keys.extend([model, temp, *endpoints, lo, hi] for lo, hi in zip(FEEDS, FEEDS[1:]))
    assert df[COLS[:12]].values.tolist() == keys and len(keys) == 960
    assert FEEDS[0] == 10 and FEEDS[-1] == 200 and all(a < b for a, b in zip(FEEDS, FEEDS[1:]))
    assert df.hmin.min() > 11000000 and df.tmin.min() > 380000000
    assert df.parts.max() < 99570000000 and df.growth.max() < 245000000
    assert df.fmax.max() < 400 * 10**9
    # Bounds in the construction, rounded up only after the inequalities.
    V = arb(4001).log() + arb(3) / 2
    delta = arb("1.100008") * V * (2 * V / 512).exp() / 512**2
    defect = delta * 3 / 20
    assert delta < arb("0.00004271") and defect < arb("0.00000641")
    # Lifting a negative outlet to zero costs at most one extra defect.
    assert defect * 102 + delta / 4 < arb("0.000665")
    print(
        "Uniform enclosure verified",
        len(df),
        "boxes, shape constant",
        delta,
        "defect",
        defect,
        "chord bound",
        defect * 102 + delta / 4,
    )
    print("Direct and cumulative gain:", df.gain.max(), df.parts.max())


def jobs():
    return list(product(DATA, (700, 800), cover()))


if __name__ == "__main__":
    with Pool(12) as pool:
        rows = []
        for k, part in enumerate(pool.imap(test, jobs(), chunksize=1)):
            rows.extend(part)
            print(
                k,
                len(rows),
                min(r[-3] for r in part),
                max(r[-6] for r in part),
                max(r[-1] for r in part),
                flush=True,
            )
    df = pd.DataFrame(rows, columns=COLS)
    validate(df)
    df.to_csv(HERE / "family_bounds.csv", index=False)
