"""Continuous-feed checks for cell 5 at 800 C. Voltages in integer nV."""

from multiprocessing import Pool

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from continuous_feed import HERE, arb, R, T0, F, experiment, outward, current
from dispersion_box import KNOTS, boxes, feeds

NAME = "countertransport"
S = R * T0 / (2 * F)
COEF = (44030, 132518, 34176)  # microvolts, fixed after rounding


def shift(left, right, j, coef=COEF):
    # Enclose the correction on a feed interval with exact dyadic endpoints.
    a, b, c = [arb(int(x)) / 10**6 for x in coef]
    l, r = arb(float(left)) / 100, arb(float(right)) / 100

    def phi(x):
        return a - b * (j - arb(11) / 40) + S * x.log() - c * x

    z = phi(l).union(phi(r))
    if not (S / c < l or S / c > r):
        z = z.union(phi(S / c))
    return outward(z)


def nominal(i, correction=shift):
    """First enclose the peak, then bisect near the two leftmost crossings."""
    node, between = experiment(NAME, 800, (1, 1, 1), i, 1024)
    p, leaves = {}, []

    def limit(l, r, x, y):
        z = between(x, y)
        if z is None:
            return None
        return tuple(a + b for a, b in zip(z, correction(l, r, current(i))))

    def sample(q):
        x = node(q)
        p[q] = limit(q, q, x, x)
        assert p[q][0] > 0
        return x

    def peak():
        return max(v[0] for v in p.values())

    def split(l, r, x, y, test):
        z = limit(l, r, x, y)
        if z is None or test(l, r, z[1]):
            assert r - l > 1 / 2048
            m = (l + r) / 2
            mid = sample(m)
            split(l, m, x, mid, test)
            split(m, r, mid, y, test)
        else:
            leaves.append((l, r, *z))

    initial = [10, 20, 50, 60, 100, 145, 200]
    v = list(map(sample, initial))
    for l, r, x, y in zip(initial, initial[1:], v, v[1:]):
        split(
            l,
            r,
            x,
            y,
            lambda l, r, h: (
                (h > peak() + 20000 and r - l > 1 / 64) or (h >= peak() and r - l > 0.5)
            ),
        )
    peak_hi = max(row[3] for row in leaves)
    for pct in (95, 99):

        def test(l, r, h):
            if 100 * h < pct * peak() or r - l <= 1 / 32:
                return False
            return not any(t <= l and 100 * z[0] >= pct * peak_hi for t, z in p.items())

        old, leaves = leaves, []
        for l, r, lo, hi in old:
            if test(l, r, hi):
                split(l, r, node(l), node(r), test)
            else:
                leaves.append((l, r, lo, hi))
    assert all(x[1] == y[0] for x, y in zip(leaves, leaves[1:]))
    print(i, len(leaves), "intervals", peak(), max(r[3] for r in leaves), flush=True)
    return [(i, l, r, *p[l], *p[r], lo, hi) for l, r, lo, hi in leaves]


def summarize(rows):
    out = []
    for i, g in rows.groupby("index"):
        assert g.q0.iloc[0] == 10 and g.q1.iloc[-1] == 200
        assert np.array_equal(g.q1.to_numpy()[:-1], g.q0.to_numpy()[1:])
        assert (g.lo <= g.hi).all() and (g.lo > 0).all()
        assert (g.lo <= g[["hi0", "hi1"]].min(axis=1)).all()
        assert (g.hi >= g[["lo0", "lo1"]].max(axis=1)).all()
        p = dict(zip(g.q0, g.lo0))
        p[200] = g.lo1.iloc[-1]
        low, high = max(p.values()), g.hi.max()
        possible = g[g.hi >= low]
        line = [i, low, high, possible.q0.min(), possible.q1.max()]
        for pct in (95, 99):
            qlo = g.q0[100 * g.hi >= pct * low].min()
            qhi = min(q for q, v in p.items() if 100 * v >= pct * high)
            assert 0 <= qhi - qlo < 0.25
            line.extend([qlo, qhi])
        print("Nominal", line)
        out.append(line)
    return out


def continuous_box():
    """Same dispersion and current for both feeds. A single competitor rejects a band."""
    g = pd.read_csv(HERE / "box_cover.csv.gz").query("model==@NAME and temp==800")
    q = np.array(feeds(NAME))
    n = len(list(boxes(NAME, 800)))
    nodes = g[g.q0 == g.q1].sort_values(["box", "q0"])
    cells = g[g.q0 < g.q1].sort_values(["box", "q0"])
    assert n == 144 and (g[["offset_lo", "offset_hi"]] == 0).all().all()
    for frame, a, b in [(nodes, q, q), (cells, q[:-1], q[1:])]:
        assert np.array_equal(frame.box, np.repeat(np.arange(n), len(a)))
        assert np.array_equal(frame.q0, np.tile(a, n)) and np.array_equal(frame.q1, np.tile(b, n))

    def lines(frame, side):
        return frame[[f"{side}{k}" for k in KNOTS]].to_numpy(np.int64).reshape(n, -1, 41)

    lo, hi, cap = lines(nodes, "L"), lines(nodes, "H"), lines(cells, "H")
    floor = lines(cells, "L")
    assert (hi >= lo).all() and (cap >= lo[:, 1:]).all() and (cap >= lo[:, :-1]).all()
    i60, i100, i145, i200 = [list(q).index(f) for f in (60, 100, 145, 200)]
    rows = []
    # In comparisons the common term D enters with weight 1-eta.
    for family in ["main", "range"]:
        if family == "main":
            num = COEF[0] * 160000 + COEF[1] * 1000 * (44 - np.arange(24, 65))
            dmin, dmax = num // 160, -((-num) // 160)
            costs = [COEF[2]]
        else:
            dmin, dmax = 27000000, 62000000
            costs = [34100, 34900]
        peaks = []
        for c in costs:
            v = np.array([shift(x, x, 0, (0, 0, c)) for x in q])
            w = np.array([shift(l, r, 0, (0, 0, c)) for l, r in zip(q, q[1:])])
            low, high, ceiling = lo + v[:, 0, None], hi + v[:, 1, None], cap + w[:, 1, None]
            assert (low + dmin > 0).all() and (floor + w[:, 0, None] + dmin > 0).all()
            peaks.append((low, high, ceiling))
        # These node comparisons hold for any cost between the two extremes.
        advantage = min((l[:, i145] - u[:, [i100, i200]].max(1)).min() for l, u, _ in peaks)
        assert advantage > 0
        print(family, "145 minus better of 100 and 200, lower mV", advantage / 1e6)
        for pct in [95, 99]:
            # Both comparisons keep the same feed, cost and subbox on both sides.
            good = (
                np.minimum.reduce(
                    [100 * l - pct * h.max(axis=1, keepdims=True) for l, u, h in peaks]
                )
                + (100 - pct) * dmin
            )
            bad = (
                np.maximum.reduce([100 * h - pct * l[:, i145 : i145 + 1] for l, u, h in peaks])
                + (100 - pct) * dmax
            )
            vs100 = (
                np.maximum.reduce([100 * u[:, i60] - pct * l[:, i100] for l, u, h in peaks])
                + (100 - pct) * dmax
            )
            vs145 = (
                np.maximum.reduce([100 * u[:, i60] - pct * l[:, i145] for l, u, h in peaks])
                + (100 - pct) * dmax
            )
            assert (good.min(axis=(0, 2)) >= 0).any() and (bad[:, 0] < 0).all()
            for k in range(40):
                strip = slice(k, k + 2)
                reject = bad[:, :, strip].max(axis=(0, 2))
                accept = good[:, :, strip].min(axis=(0, 2))
                a, b = np.flatnonzero(reject >= 0)[0], np.flatnonzero(accept >= 0)[0]
                assert 0 < a < b
                rows.append(
                    (
                        family,
                        pct,
                        k + 24,
                        q[a],
                        q[b],
                        reject[:a].max(),
                        accept[b],
                        good[:, i60, strip].min(),
                        vs145[:, strip].max(),
                        vs100[:, strip].max(),
                    )
                )
            print(family, pct, "margin at 60 mV vs 145,100", vs145.max() / 1e8, vs100.max() / 1e8)
            for t in (0, 24, 40):
                print(
                    "k", t + 24, "margin mV", good[:, i60, t].min() / 1e8, vs145[:, t].max() / 1e8
                )
    stats = pd.DataFrame(
        rows,
        columns="family pct k lower upper reject pass_margin m60_lo m60_hi m60_vs100_hi".split(),
    )
    assert (stats.reject < 0).all() and (stats.pass_margin >= 0).all()
    assert (stats[stats.pct == 99].m60_vs100_hi < 0).all() and (
        stats[stats.pct == 95].m60_lo > 0
    ).all()
    print(
        stats.groupby(["family", "pct"])
        .agg(
            {
                "lower": ["min", "max"],
                "upper": ["min", "max"],
                "m60_lo": "min",
                "m60_hi": "max",
                "m60_vs100_hi": "max",
            }
        )
        .to_string()
    )
    stats.to_csv(HERE / "plateau_box.csv", index=False)

    # Sensitivity to a change of log scale after refitting at 20 and 200.
    def f(x):
        return (x / 20).log() - (x - 20) / 180 * arb(10).log()

    perturb = 100 * S * abs(f(arb(60)) - arb(".99") * f(arb(100)))
    assert perturb < arb(".0311") and 100 * S * f(arb(100)) > arb("2.709")
    # A and C are rounded to 0.001 mV in each fit. B is unchanged.
    assert perturb + arb(".0004") < arb(".032")
    print("10% scale perturbation before rounding (mV)", perturb, 100 * S * f(arb(100)))


if __name__ == "__main__":
    continuous_box()
    with Pool(3, initializer=threadpool_limits, initargs=(1,)) as pool:
        rows = pool.map(nominal, [0, 60, 100])
    cover = pd.DataFrame(sum(rows, []), columns="index q0 q1 lo0 hi0 lo1 hi1 lo hi".split())
    cover.to_csv(HERE / "plateau_nominal.csv", index=False)
    summarize(cover)
