"""Verified terminal voltage and least discrete feed for unequal dispersion."""

from multiprocessing import Pool

from flint import arb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from coupled_bounds import HERE, RATIOS, profile_name, model, reference
from verify_coupled import DATA, R, T0, SCALE, E, H, TOTAL, ZERO, ONE, defect, up
from verify_choices import distance, outward, F

TRIPLES = RATIOS + [(1, 0.5, 1), (1, 2, 1), (1, 1, 0.5), (1, 1, 2)]
FEEDS = [10, 20, 50, 100, 200]
# 640 voltage subintervals even on the shortest block (1/64 grid spacing).
SLICES = 640
TICKS = 64 * SLICES


def current(i):
    return arb(60 + i) / 400


def profile(case, n):
    """Sample the collocation flux approximately uniformly in x+1-J."""
    fine, _ = reference(case)
    t = np.unique(np.r_[fine.x, np.linspace(0, 1, n + 1)])
    x = np.interp(np.linspace(0, 2 - fine(1)[3], n + 1), t + 1 - fine(t)[3], t)
    x[0], x[-1] = 0.0, 1.0
    flux = fine(x)[3]
    flux[0] = 1.0
    return x, np.minimum.accumulate(np.maximum(0.0, flux))


def moments(name, temp, flow, ratios, x, pflux, err, j, sharp=True):
    """Return a voltage evaluator for any subinterval of j."""
    X, P = list(map(arb, x)), list(map(arb, pflux))
    a = arb(flow) / 100
    p = list(map(arb, DATA[name]["selected"]["parameters"]))
    tf = arb(temp) + arb("273.15")
    d = [arb(di) / 100 for di in (1, *ratios)]
    c = (j + p[12].exp()) / SCALE
    cap = 3 * a + c.upper()
    k = (
        (p[7] + 120000 / R * (1 / T0 - 1 / (tf - p[11] * a))).exp()
        * a ** arb("-.31")
        * (3 * a / 2 + E * cap) ** H
        * cap**TOTAL
    )
    length = distance(k)

    def clip(v, e):
        return (v.lower() - e).max(ZERO).union((v.upper() + e).min(ONE))

    def osc(v):
        return v.upper() - v.lower()

    ubar = hbar = wbar = lbar = consumption = ZERO
    v = [P[-1]] * 3
    o = [ONE, ONE]
    for i in range(len(X) - 2, -1, -1):
        dx = X[i + 1] - X[i]
        slope = (P[i + 1] - P[i]) / dx
        l = [
            P[i] + di * slope + (y - P[i + 1] - di * slope) * (-dx / di).exp()
            for di, y in zip(d, v)
        ]
        b = [X[i] + di * (1 - ((X[i] - 1) / di).exp()) for di in d[2:]]
        if X[i] >= length:
            u, n, g = um, nm, gm = [ZERO] * 3
        else:
            u, n, g = [clip(vi.union(li), ei) for vi, li, ei in zip(v, l, err)]
            um, nm, gm = [
                clip((P[i] + P[i + 1]) / 2 + di * (vi - li) / dx, ei)
                for vi, li, di, ei in zip(v, l, d, err)
            ]
        zh, zw = [v1.union(l1) for v1, l1 in zip(o, b)]
        mh, mw = [(X[i] + X[i + 1]) / 2 + di * (v1 - l1) / dx for v1, l1, di in zip(o, b, d[2:])]
        h = 3 * a * (1 - g) / 2 - c * zh
        t = a * (u + (1 - n) / 2) + h + c * zw
        assert h > 0 and zw > 0 and t > 0
        # Factor c out of water before averaging and evaluating the logarithm.
        if sharp:
            produced = 3 * a * (1 - gm) / 2
            hm = produced - c * mh
            tm = a * (um + (1 - nm) / 2) + produced + c * (mw - mh)
            assert hm > 0 and mw > 0 and tm > 0

            # Covariance concerns the whole numerator h. Subtract the
            # consumption part of its mean separately at the queried load.
            def fraction(z, zm):
                rad = osc(z / t) * osc(t) / (4 * tm)
                return zm / tm + (-rad).union(rad)

            hy, wy = fraction(h, produced), fraction(zw, mw)
            consumption += dx * mh / tm
            if name == "original":
                bias = (-((osc(h) / h.lower()) ** 2) / 8).union((osc(zw) / zw.lower()) ** 2 / 8)
                L = hm.log() - mw.log() + bias
        else:
            um, hy, wy = u, h / t, zw / t
            if name == "original":
                L = (h / zw).log()
        ubar += dx * um
        hbar += dx * hy
        wbar += dx * wy
        if name == "original":
            lbar += dx * L
        v, o = l, b
    t = tf - p[11] * a * (1 - ubar)
    assert t > 0
    inv = 100000 / R * (1 / t - 1 / T0)
    j0 = (p[0] - p[1] * inv + p[8]).exp()
    res = (p[2] + p[3] * inv).exp()
    JD = p[6].exp() * (t / T0) ** arb(".75")
    assert hbar - c * consumption > j / JD
    base = arb("1.253") - arb(".00024516") * t - p[4] - p[9] - (p[5] + p[10]) * (t - T0) / 100

    def voltage(load):
        c0 = (load + p[12].exp()) / SCALE
        loss = load / JD
        yh = hbar - c0 * consumption
        if name == "original":
            psi = lbar - c0.log() + (1 - loss / yh).log()
        else:
            psi = ((yh - loss) / (c0 * wbar + loss)).log()
        V = (
            base
            + R * t / (2 * F) * (psi + arb(".21").log() / 2 - 2 * (load / (2 * j0)).asinh())
            - load * res
        )
        assert V > 0
        return outward(V)

    return voltage


def limits(box, percent):
    """Sharp feed endpoints over a positive rectangular voltage enclosure."""
    lo, hi = zip(*box)
    assert min(lo) > 0

    def first(a, b):
        return next(
            i for i in range(5) if 100 * max(a[: i + 1]) >= percent * max(b[i + 1 :], default=0)
        )

    return first(hi, lo), first(lo, hi)


def moved():
    rows = []
    df = pd.read_csv(HERE / "verified_coupled.csv").query("n==512 and r>0")
    with np.load(HERE / "coupled_faces.npz") as z:
        for r in df.itertuples(index=False):
            key = r.model, r.temp, r.flow, (r.rn, r.rh, r.rw)
            x, p = z[profile_name(*key, 512, 0.25)]
            err = [arb(e) / 10**9 for e in (r.EA, r.EN, r.EH)]
            for sharp in (False, True):
                lo, hi = moments(*key, x, p, err, current(60), sharp)(current(60))
                rows.append([*key[:3], *key[3], int(sharp), lo, hi])
    pd.DataFrame(rows, columns="model temp flow rn rh rw means lo hi".split()).to_csv(
        HERE / "voltage_moved.csv", index=False
    )


def enclose(key, l, r, n):
    ratios = key[-1]
    x, q = profile(model(*key, (120 + l + r) / 800), n)
    j = current(l).union(current(r))
    S, _, _ = defect(*key, x, q, j, n)
    err = [S * arb(max(1, *ratios[:2])) / di for di in (1, *ratios[:2])]
    f = moments(*key, x, q, err, j)
    return f, up(S)


def critical(box):
    # Only candidates for the maximum on either side of an undecided split.
    active = set()
    for percent in (95, 99):
        a, b = limits(box, percent)
        for i in range(a, b):
            for indices in (range(i + 1), range(i + 1, 5)):
                best = max(box[k][0] for k in indices)
                active.update(k for k in indices if box[k][1] >= best)
    return active


def run(args):
    name, temp, ratios, left = args
    right = left + 20
    key = [name, temp, *ratios]
    rows = []
    cache = {}

    def get(k, l, r, n):
        if (k, l, r, n) not in cache:
            cache[k, l, r, n] = enclose((name, temp, FEEDS[k], ratios), l, r, n)
        return cache[k, l, r, n]

    # Each entry gives the length in grid spacings and the reconstruction size.
    levels = [(20, 1024), (4, 1024), (1, 1024), (0.25, 2048), (0.0625, 4096), (0.015625, 8192)]
    coarse = [get(k, left, right, 1024) for k in range(5)]
    windows = []

    def cover(l, level, profiles):
        size = levels[level][0]
        step = int(size * TICKS / SLICES)
        first = int(l * TICKS)
        count = 1 if level + 1 == len(levels) else int(size / levels[level + 1][0])
        for m in range(count):
            block = []
            active = set()
            span = (SLICES // count) * step
            for s in range(first + m * span, first + (m + 1) * span, step):
                start = arb(60 * TICKS + s)
                j = (start / (400 * TICKS)).union((start + step) / (400 * TICKS))
                box = [f(j) for f, _ in profiles]
                bounds = [FEEDS[k] for p in (95, 99) for k in limits(box, p)]
                if bounds[0] != bounds[1] or bounds[2] != bounds[3]:
                    active.update(critical(box))
                block.append([*key, s, *bounds, s + step])
            if active and level + 1 < len(levels):
                width, n = levels[level + 1]
                a = l + m * width
                refined = profiles.copy()
                for k in sorted(active):
                    refined[k] = get(k, a, a + width, n)
                cover(a, level + 1, refined)
            else:
                for row in block:
                    if windows and windows[-1][6:10] == row[6:10]:
                        windows[-1][-1] = row[-1]
                    else:
                        windows.append(row)

    cover(left, 0, coarse)
    for i in range(left, right + int(right == 100)):
        box = [f(current(i)) for f, _ in coarse]
        origin = [(left, right, 1024, S) for _, S in coarse]
        a = min(left + 16, i // 4 * 4)
        for l, r, n in [(a, a + 4, 1024), (i, i, 2048), (i, i, 8192)]:
            active = critical(box)
            if not active:
                break
            for k in sorted(active):
                f, S = get(k, l, r, n)
                lo, hi = f(current(i))
                assert max(lo, box[k][0]) <= min(hi, box[k][1])
                box[k] = [lo, hi]
                origin[k] = l, r, n, S
        if i == 60:
            for k in (3, 4):
                f, S = get(k, i, i, 4096)
                box[k] = f(current(i))
                origin[k] = i, i, 4096, S
        for k, v in enumerate(box):
            rows.append([*key, i, FEEDS[k], *origin[k], *v])
    print(key, left, "profiles", len(cache), flush=True)
    return rows, windows


if __name__ == "__main__":
    moved()
    jobs = []
    for temp in (700, 800):
        for ratios in TRIPLES:
            for model_name in DATA:
                jobs.extend((model_name, temp, ratios, start) for start in range(0, 100, 20))
    with Pool(3, initializer=threadpool_limits, initargs=(1,)) as pool:
        results = list(pool.imap(run, jobs))
    keys = "model temp rn rh rw "
    df = pd.DataFrame(
        [row for rows, _ in results for row in rows],
        columns=(keys + "index flow left right n S lo hi").split(),
    )
    df.to_csv(HERE / "voltage_grid.csv", index=False)
    windows = pd.DataFrame(
        [row for _, w in results for row in w],
        columns=(keys + "step lo95 hi95 lo99 hi99 end").split(),
    )
    fields = windows.drop(columns=["step", "end"])
    groups = fields.ne(fields.shift()).any(axis=1).cumsum()
    result = windows.groupby(groups).first()
    result["end"] = windows.groupby(groups).end.max()
    result.to_csv(HERE / "feed_intervals.csv", index=False)
