"""Cell 5, 800 C. Compare state histories with the same dispersion and load."""

from itertools import product
from multiprocessing import Pool

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from plateau_bounds import arb, S, COEF, NAME, KNOTS, feeds, HERE, nominal, summarize, outward

# D, intercept and slope of the difference (early minus main), in microvolt units.
D, E0, E1 = 5786, -1407, 52710


def correction(l, r, j, mode, d=D):
    # Split at every kink. The feed endpoints in sccm are dyadic.
    a, b, c = [arb(k) / 10**6 for k in COEF]
    t = j - arb(11) / 40
    cost = c + t * d / 10**6
    offset = a - b * t + t * d * 11 / 10**7
    h = (E0 + j * E1) / 10**6
    if mode == "common":
        offset += h
    elif mode == "mixed":
        assert not any(l < x < r for x in [50, 100])
        if l >= 100:
            offset += 2 * h
            cost += h
        elif l >= 50:
            offset -= h
            cost -= 2 * h
    elif mode == "local":
        h = 40 * j / 1000
        assert not any(l < x < r for x in [50, 60, 100])
        if 50 <= l < 60:
            offset -= 5 * h
            cost -= 10 * h
        elif 60 <= l < 100:
            offset += 5 * h / 2
            cost += 5 * h / 2
    else:
        assert mode == "main"
    x, y = arb(float(l)) / 100, arb(float(r)) / 100

    def phi(z):
        return offset + S * z.log() - cost * z

    z = phi(x).union(phi(y))
    if cost > 0 and not (S / cost < x or S / cost > y):
        z = z.union(phi(S / cost))
    return outward(z)


def point_case(task):
    mode, i = task
    return [(mode, *v) for v in nominal(i, lambda l, r, j: correction(l, r, j, mode))]


def five_feeds():
    q = [10, 20, 50, 100, 200]
    g = pd.read_csv(HERE / "voltage_grid.csv").query("model==@NAME and temp==800")
    g = g.sort_values(["rn", "rh", "rw", "index", "flow"])
    assert np.array_equal(g.flow, np.tile(q, 1111))
    assert np.array_equal(g["index"], np.tile(np.repeat(np.arange(101), 5), 11))
    for mode in ("main", "common", "mixed"):
        z = np.array([[correction(f, f, arb(60 + i) / 400, mode) for f in q] for i in range(101)])
        lo = g.lo.to_numpy().reshape(11, 101, 5) + z[:, :, 0]
        hi = g.hi.to_numpy().reshape(11, 101, 5) + z[:, :, 1]
        print(
            mode,
            "G2 at 0.40, nV",
            (lo[:, -1, 4] - hi[:, -1, 3]).min(),
            (hi[:, -1, 4] - lo[:, -1, 3]).max(),
        )
        assert (lo[:, -1, 3] > hi[:, -1, 4]).all()
        for pct, idx in [(95, 2), (99, 3)]:
            if pct == 95 and mode == "mixed":
                print(
                    "Mixed 95, lower margin at 50 (nV x 100)",
                    (100 * lo[:, :, 2] - 95 * hi.max(2)).min(),
                )
            assert (100 * lo[:, :, idx] >= pct * hi.max(2)).all()
            assert (100 * hi[:, :, :idx].max(2) < pct * lo.max(2)).all()


def box_test():
    df = (
        pd.read_csv(HERE / "box_cover.csv.gz")
        .query("model==@NAME and temp==800")
        .sort_values(["box", "q0"])
    )
    q = feeds(NAME)
    nodes, cells = df[df.q0 == df.q1], df[df.q0 < df.q1]
    assert (df[["offset_lo", "offset_hi"]] == 0).all().all()
    for f, x, y in [(nodes, q, q), (cells, q[:-1], q[1:])]:
        assert np.array_equal(f.box, np.repeat(np.arange(144), len(x)))
        assert np.array_equal(f.q0, np.tile(x, 144)) and np.array_equal(f.q1, np.tile(y, 144))

    def lines(f, side):
        return f[[f"{side}{k}" for k in KNOTS]].to_numpy(np.int64).reshape(144, -1, 41)

    lo, hi = lines(nodes, "L"), lines(nodes, "H")
    floor, ceil = lines(cells, "L"), lines(cells, "H")
    i60 = q.index(60)
    rows = []
    strips = []
    for mode, d in product(["main", "common", "mixed", "local"], [D, 2000, 9000]):
        if mode == "local" and d != D:
            continue

        def adj(x, y):
            return np.array(
                [[correction(l, r, arb(k) / 160, mode, d) for k in KNOTS] for l, r in zip(x, y)]
            )

        v = adj(q, q)
        w = adj(q[:-1], q[1:])
        low, high, top = lo + v[:, :, 0], hi + v[:, :, 1], ceil + w[:, :, 1]
        assert (
            (floor + w[:, :, 0] > 0).all()
            and (top >= low[:, :-1]).all()
            and (top >= low[:, 1:]).all()
        )
        for pct in [95, 99]:
            good = 100 * low - pct * top.max(axis=1, keepdims=True)
            # Use a single witness throughout a strip for every rejected interval.
            comp = 100 if mode == "mixed" else 145
            bad = 100 * top - pct * low[:, q.index(comp) : q.index(comp) + 1]
            m = good[:, i60]
            u = 100 * high[:, i60] - pct * low[:, q.index(145)]
            u100 = 100 * high[:, i60] - pct * low[:, q.index(100)]
            if d == D:
                print(
                    mode,
                    pct,
                    "60 mV",
                    m.min() / 1e8,
                    u.max() / 1e8,
                    u100.max() / 1e8,
                    [
                        (round(m[:, k].min() / 1e8, 4), round(u[:, k].max() / 1e8, 4))
                        for k in (0, 24, 40)
                    ],
                )
            if d == D and pct == 99:
                for k in range(40):
                    s = slice(k, k + 2)
                    strips.append(
                        [mode, k + 24, m[:, s].min(), min(u[:, s].max(), u100[:, s].max())]
                    )
            if mode == "local":
                if pct == 99:
                    assert u[:, 0].max() < -396000000 and m[:, -1].min() > 458000000
                continue
            assert m.min() > 0 if pct == 95 else u.max() < 0
            # A common sufficient feed needs a test at one and the same node.
            upper = (52 if mode == "mixed" else 38) if pct == 95 else 95
            if d == D and pct == 99:
                upper = 90
            assert good[:, q.index(upper)].min() > 0
            if pct == 99:
                assert u.max() < -679000000
                assert bad[:, : q.index(72)].max() < 0
            else:
                assert m.min() > 980000000
            for k in range(40):
                s = slice(k, k + 2)
                reject = bad[:, :, s].max(axis=(0, 2))
                admit = good[:, :, s].min(axis=(0, 2))
                i = np.flatnonzero(reject >= 0)[0]
                b = np.flatnonzero(admit >= 0)[0]
                assert 0 < i < b
                rows.append(
                    [
                        mode,
                        d,
                        pct,
                        k + 24,
                        q[i],
                        q[b],
                        reject[:i].max(),
                        admit[b],
                        m[:, s].min(),
                        u[:, s].max(),
                        u100[:, s].max(),
                    ]
                )
    pd.DataFrame(strips, columns=["mode", "k", "low", "high"]).to_csv(
        HERE / "history_margin.csv", index=False
    )
    table = pd.DataFrame(
        rows,
        columns="mode d pct k lower upper reject pass_margin m60_lo m60_vs145_hi m60_vs100_hi".split(),
    )
    print(
        table.groupby(["mode", "d", "pct"]).agg(
            {
                "lower": "min",
                "upper": "max",
                "m60_lo": "min",
                "m60_vs145_hi": "max",
                "m60_vs100_hi": "max",
            }
        )
    )
    table.to_csv(HERE / "history_box.csv", index=False)


if __name__ == "__main__":
    five_feeds()
    with Pool(4, initializer=threadpool_limits, initargs=(1,)) as pool:
        result = pool.map_async(
            point_case, list(product(["main", "common", "mixed"], [0, 60, 100]))
        )
        box_test()
        cover = pd.DataFrame(
            sum(result.get(), []), columns="mode index q0 q1 lo0 hi0 lo1 hi1 lo hi".split()
        )
    for mode, block in cover.groupby("mode"):
        print(mode)
        summarize(block)
    cover.to_csv(HERE / "history_nominal.csv", index=False)
