"""Continuous current and feed. A chord on each current strip encloses voltage."""

from multiprocessing import Pool

import numpy as np
import pandas as pd
from flint import arb

from verify_coupled import A as ALPHA, E, H, TOTAL

from threadpoolctl import threadpool_limits

from continuous_feed import (
    HERE,
    transport,
    FEEDS,
    TRIPLES,
    DATA,
    R,
    T0,
    F,
    SCALE,
    ZERO,
    up,
    outward,
)

# The knots k/160 are exact rational loads in A/cm^2.
DEN = 160


def osc(x):
    return x.upper() - x.lower()


def reaction_gap(low, high, mesh, p, tf, j0, j1):
    # theta runs from zero to one between the two trial fluxes.
    a, s0, _, V0, J0 = low
    _, s1, _, V1, J1 = high
    c = (j0.union(j1) + p[12].exp()) / SCALE
    dc = (j1 - j0) / SCALE
    da = [y - x for x, y in zip(J0, J1)]
    Ea = 120000 / R
    pref = (p[7] + Ea / T0).exp() * a ** arb("-.31")
    gap = ZERO
    for i, (dx, _, zh, _, zw, _) in enumerate(mesh):
        l, _, r = V0[i]
        L, _, v = V1[i]
        u, b, g = [x.union(y).union(z).union(w) for x, y, z, w in zip(l, r, L, v)]
        u = u.nonnegative_part()
        h = 3 * a * (1 - g) / 2 - c * zh
        t = a * (u + (1 - b) / 2) + h.max(ZERO) + c * zw
        T = tf - p[11] * a * (1 - u)
        assert t > 0 and T > 0
        m = h.max(ZERO) + E * t
        phi = pref * (-Ea / T).exp() * u.upper() ** ALPHA * m**H * t**TOTAL
        bound = phi.upper()
        if u > 0 and h > 0:
            # T_d applied to the flux difference is a weighted average
            # of its right trace and the differences on this segment.
            segment = da[i].union(da[i + 1])
            du, db, dg = [segment.union(y - x) for x, y in zip(r, v)]
            dh = -3 * a * dg / 2 - dc * zh
            dt = a * (du - db / 2) + dh + dc * zw
            dT = p[11] * a * du
            x, y, z = du / u, (dh + E * dt) / m, dt / t
            log1 = Ea * dT / T**2 + ALPHA * x + H * y + TOTAL * z
            log2 = -2 * Ea * dT**2 / T**3 - ALPHA * x**2 - H * y**2 - TOTAL * z**2
            curve = (bound * abs(log1**2 + log2) / 8).upper()
            if curve.is_finite():
                bound = bound.min(curve)
        assert bound.is_finite() and bound >= 0
        gap += dx * bound
    return (s0.max(s1) + gap).upper()


def block(name, temp, ratios, start, end, n):
    loads = [arb(k) / DEN for k in range(start, end + 1)]
    j = loads[0].union(loads[-1])
    trial, panels, mesh = transport(name, temp, ratios, j, n)
    p = list(map(arb, DATA[name]["selected"]["parameters"]))
    tf = arb(temp) + arb("273.15")
    shift = p[12].exp()
    oxygen = arb(".21").log() / 2

    def vertex(q):
        l, r = trial(q, loads[0]), trial(q, loads[-1])
        s = reaction_gap(l, r, mesh, p, tf, loads[0], loads[-1])
        return l[0], s, (l[0], s, *l[2:]), (r[0], s, *r[2:]), l[1], r[1]

    def strip(left, right):
        for l, r in zip(panels(left[2], right[2]), panels(left[3], right[3])):
            yield (*l[:5], *(x.union(y) for x, y in zip(l[5:], r[5:])))

    def enclose(left, right):
        inva = (1 / right[0]).union(1 / left[0])
        rate = inva / SCALE
        z = (j + shift) * rate
        z0 = ((loads[0] + loads[-1]) / 2 + shift) * rate
        U = A = B = C = L = K = ZERO
        for dx, zh, mh, zw, mw, u, b, g, um, bm, gm in strip(left, right):
            h = 3 * (1 - g) / 2 - z * zh
            prod = 3 * (1 - gm) / 2
            hm = prod - z * mh
            t = u + (1 - b) / 2 + 3 * (1 - g) / 2 + z * (zw - zh)
            tm = um + (1 - bm) / 2 + prod + z * (mw - mh)
            if not (h > 0 and hm > 0 and t > 0 and tm > 0):
                return None

            # Concentrations are normalized by a. Leave z=(j+I_b)/(a*SCALE)
            # outside the panel means wherever the load dependence is explicit.
            def fraction(x, m):
                r = osc(x / t) * osc(t) / (4 * tm)
                return m / tm + (-r).union(r)

            U += dx * um
            A += dx * fraction(h, prod)
            B += dx * mh / tm
            if name == "original":
                bias = (-((osc(h) / h.lower()) ** 2) / 8).union((osc(zw) / zw.lower()) ** 2 / 8)
                L += dx * ((prod - z0 * mh).log() - mw.log() + bias)
                K += dx * mh / hm
            else:
                C += dx * fraction(zw, mw)
        t = tf - p[11] * left[0].union(right[0]) * (1 - U)
        if not t > 0:
            return None
        inv = 100000 / R * (1 / t - 1 / T0)
        j0 = (p[0] - p[1] * inv + p[8]).exp()
        res = (p[2] + p[3] * inv).exp()
        d = 1 / (p[6].exp() * (t / T0) ** arb(".75"))
        factor = R * t / (2 * F)
        base = arb("1.253") - arb(".00024516") * t - p[4] - p[9] - (p[5] + p[10]) * (t - T0) / 100
        H = A - z * B
        if not (H > j * d and z * C + j * d > 0):
            return None
        # Curvature with the interval coefficients frozen. The transport
        # solution need not have a derivative in either control variable.
        psi2 = -(((B * rate + d) / (H - j * d)) ** 2)
        if name == "original":
            psi2 += (1 / (j + shift)) ** 2 + (B * rate / H) ** 2
        else:
            psi2 += ((C * rate + d) / (z * C + j * d)) ** 2
        second = factor * (psi2 + 2 * j / ((2 * j0) ** 2 + j * j) ** arb("1.5"))
        bias = (-second).union(ZERO) / (8 * DEN**2)

        def bounds(x):
            zx = (x + shift) * rate
            y = A - zx * B
            if name == "original":
                psi = (
                    L
                    - K * ((x - (loads[0] + loads[-1]) / 2) * rate)
                    - zx.log()
                    + (1 - x * d / y).log()
                )
            else:
                psi = ((y - x * d) / (zx * C + x * d)).log()
            v = base + factor * (psi + oxygen - 2 * (x / (2 * j0)).asinh()) - x * res
            return outward(v + bias)

        limits = np.array([bounds(x) for x in loads], dtype=np.int64)
        if limits[:, 0].min() <= 0:
            return None
        return limits

    return vertex, enclose


def run(job):
    name, temp, ratios, start, n = job
    end = start + 20
    vertex, enclose = block(name, temp, ratios, start, end, n)
    key = [name, temp, *ratios, start, n]
    points = {}
    leaves = []
    rows = []
    best = np.zeros((21, 2), dtype=np.int64)

    def node(q):
        x = vertex(q)
        if q not in points:
            w = enclose(x, x)
            assert w is not None, (job, q)
            points[q] = w
            np.maximum(best, w, out=best)
            rows.append([*key, q, q, up(x[4]), up(x[5]), up(x[1]), *w.ravel().tolist()])
        return x

    initial = [node(q) for q in FEEDS]
    k = np.arange(start + 1, end + 1)

    def split(l, r, x, y, need, stop):
        w = enclose(x, y)
        # j times each upper chord increases if its right derivative is positive.
        valid = w is not None and (w[1:, 1] + k * np.diff(w[:, 1]) > 0).all()
        if not valid or (r - l > stop and need(l, w[:, 1])):
            assert r - l > 2**-12, (job, l, r)
            m = (l + r) / 2
            v = node(m)
            split(l, m, x, v, need, stop)
            split(m, r, v, y, need, stop)
        else:
            leaves.append((l, r, w))

    def peak(q, u):
        return (u > best[:, 1] + 150000).any()

    for i in range(4):
        split(FEEDS[i], FEEDS[i + 1], initial[i], initial[i + 1], peak, 1 / 8)
    count = len(leaves)
    top = np.max([w[:, 1] for _, _, w in leaves], axis=0)
    for pct in (95, 99):
        # Use a single passing feed at both ends of each current strip.
        passing = np.full(20, 200.0)
        for q, w in points.items():
            ok = 100 * w[:, 0] >= pct * top
            passing[ok[1:] & ok[:-1]] = np.minimum(q, passing[ok[1:] & ok[:-1]])

        def need(q, u):
            possible = 100 * u >= pct * best[:, 0]
            return ((q < passing) & (possible[1:] | possible[:-1])).any()

        old = leaves
        leaves = []
        for l, r, w in old:
            if r - l > 0.25 and need(l, w[:, 1]):
                split(l, r, node(l), node(r), need, 0.25)
            else:
                leaves.append((l, r, w))
    for l, r, w in leaves:
        rows.append([*key, l, r, 0, 0, 0, *w.ravel().tolist()])
    print(name, temp, ratios, start, n, count, len(leaves), flush=True)
    return rows


def tighten(job, rows):
    # Limit the vertical distance between voltage chords even far from a target.
    name, temp, ratios, start, n = job
    k = np.arange(start + 1, start + 21)
    vertex, enclose = block(name, temp, ratios, start, start + 20, n)
    key = [name, temp, *ratios, start, n]
    out = []

    def narrow(w):
        return (w[:, 1] - w[:, 0]).max() <= 2000000

    def refine(a, b, x, y, w):
        if w is not None and narrow(w) and (w[1:, 1] + k * np.diff(w[:, 1]) > 0).all():
            out.append([*key, a, b, 0, 0, 0, *w.ravel().tolist()])
            return
        assert b - a > 2**-12, (job, a, b)
        m = (a + b) / 2
        v = vertex(m)
        z = enclose(v, v)
        assert z is not None and narrow(z)
        out.append([*key, m, m, up(v[4]), up(v[5]), up(v[1]), *z.ravel().tolist()])
        refine(a, m, x, v, enclose(x, v))
        refine(m, b, v, y, enclose(v, y))

    previous = None
    for row in rows:
        a, b = row[7:9]
        w = np.array(row[12:], dtype=np.int64).reshape(21, 2)
        if a == b or narrow(w):
            out.append(row)
        else:
            # Adjacent intervals share an expensive transport solve.
            left = previous[1] if previous is not None and a == previous[0] else vertex(a)
            right = vertex(b)
            refine(a, b, left, right, w)
            previous = b, right
    return out


def solve(job):
    return tighten(job, run(job))


columns = "model temp rn rh rw start n q0 q1 S0 S1 S".split() + [
    f"{s}{i}" for i in range(21) for s in ("lo", "hi")
]


def jobs():
    for i in (6, 5, 4, 3, 0, 1, 2, 7, 8, 9, 10):
        for name in DATA:
            for temp in (700, 800):
                for start in (24, 44):
                    yield name, temp, TRIPLES[i], start, {6: 1024, 5: 640}.get(i, 512)


if __name__ == "__main__":
    with Pool(12, initializer=threadpool_limits, initargs=(1,)) as pool:
        rows = pool.map(solve, jobs(), chunksize=1)
    pd.DataFrame([r for case in rows for r in case], columns=columns).to_csv(
        HERE / "joint_cover.csv.gz", index=False
    )
