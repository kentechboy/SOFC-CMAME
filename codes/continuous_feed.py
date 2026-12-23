"""Global voltage maximum and least qualifying feed over a closed flow interval."""

from multiprocessing import Pool

import numpy as np
import pandas as pd
from flint import arb
from threadpoolctl import threadpool_limits

from coupled_bounds import HERE, model, reference
from coupled_voltage import TRIPLES, FEEDS, current
from verify_coupled import defect, up, DATA, R, T0, E, H, TOTAL, ZERO, ONE, SCALE
from verify_choices import F, distance, outward


def transport(name, temp, ratios, j, n):
    p = list(map(arb, DATA[name]["selected"]["parameters"]))
    tf = arb(temp) + arb("273.15")
    d = [arb(di) / 100 for di in (1, *ratios)]
    species = (1, *ratios[:2])
    largest = species.index(max(species))
    lam = [arb(max(species)) / di for di in species]
    c = (j + p[12].exp()) / SCALE
    grid = np.linspace(0.0, 1.0, n + 1) ** 2.5
    X = list(map(arb, grid))

    # Z=T_d x and its exact panel mean, with the binary grid held fixed.
    def source(di):
        return [x + di * (1 - ((x - 1) / di).exp()) for x in X]

    Zh, Zw = map(source, d[2:])
    mesh = []
    for i, l in enumerate(X[:-1]):
        r = X[i + 1]
        dx = r - l

        def both(z, di):
            return z[i].union(z[i + 1]), (l + r) / 2 + di * (z[i + 1] - z[i]) / dx

        mesh.append((dx, [(-dx / di).exp() for di in d[:3]], *both(Zh, d[2]), *both(Zw, d[3])))

    def vertex(q, load=j):
        # All bisections have dyadic endpoints in sccm.
        a = arb(float(q)) / 100
        sol, _ = reference(model(name, temp, q, ratios, float(load)))
        raw = sol(grid)[3]
        raw[0] = 1.0
        raw = np.minimum.accumulate(np.maximum(raw, 0.0))
        S = defect(name, temp, q, ratios, grid, raw, load, n)[0]
        cap = 3 * a + c.upper()
        k = (
            (p[7] + 120000 / R * (1 / T0 - 1 / (tf - p[11] * a))).exp()
            * a ** arb("-.31")
            * (3 * a / 2 + E * cap) ** H
            * cap**TOTAL
        )
        length = distance(k)
        J = list(map(arb, raw))
        v = [J[-1]] * 3
        data = []
        for i in range(n - 1, -1, -1):
            dx, decay = mesh[i][:2]
            slope = (J[i + 1] - J[i]) / dx
            l = [
                J[i] + di * slope + (y - J[i + 1] - di * slope) * b for di, y, b in zip(d, v, decay)
            ]
            avg = [(J[i] + J[i + 1]) / 2 + di * (y - z) / dx for di, y, z in zip(d, v, l)]
            data.append((l, avg, v))
            v = l
        return a, S, length, data[::-1], J

    def panels(left, right):
        _, sl, _, vl, _ = left
        _, sr, er, vr, _ = right
        elo = [b * sl + (b - 1) * sr for b in lam]
        ehi = [b * sr + (b - 1) * sl for b in lam]

        def fields(L, R):
            # U_i = lambda_i Y - (lambda_i-1) T_i Y. Y increases with Q.
            diff = R[largest] - L[largest]
            low = [(y - b * diff - e).lower().max(ZERO) for y, b, e in zip(R, lam, elo)]
            high = [(y + b * diff + e).upper().min(ONE) for y, b, e in zip(L, lam, ehi)]
            return low, high

        lower = fields(vl[0][0], vr[0][0])
        for i, (dx, _, zh, mh, zw, mw) in enumerate(mesh):
            # Downstream of the upper feed support, Y and all U_i vanish.
            if X[i] >= er:
                u, b, g = um, bm, gm = [ZERO] * 3
            else:
                # Each physical U_i is nonincreasing along the channel.
                end = fields(vl[i][2], vr[i][2])
                u, b, g = [l.union(h) for l, h in zip(end[0], lower[1])]
                um, bm, gm = [l.union(h) for l, h in zip(*fields(vl[i][1], vr[i][1]))]
                lower = end
            yield dx, zh, mh, zw, mw, u, b, g, um, bm, gm

    return vertex, panels, mesh


def experiment(name, temp, ratios, index, n):
    j = current(index)
    p = list(map(arb, DATA[name]["selected"]["parameters"]))
    tf = arb(temp) + arb("273.15")
    c = (j + p[12].exp()) / SCALE
    vertex, panels, _ = transport(name, temp, ratios, j, n)

    def between(left, right, terms=False):
        al, ar = left[0], right[0]
        a = al.union(ar)
        z = (c / ar).union(c / al)

        def osc(v):
            return v.upper() - v.lower()

        us = hs = ws = ls = ZERO
        for dx, zh, mh, zw, mw, u, b, g, um, bm, gm in panels(left, right):
            # Normalize all gas rates by a before applying the mean bounds.
            h = 3 * (1 - g) / 2 - z * zh
            hm = 3 * (1 - gm) / 2 - z * mh
            if not (h > 0 and hm > 0):
                return None
            r = u + (1 - b) / 2
            rm = um + (1 - bm) / 2
            w, wm = z * zw, z * mw
            t = r + h + w
            tm = rm + hm + wm
            if not (t > 0 and tm > 0):
                return None

            def fraction(y, other, ym, rest):
                part = y / (y + other)
                rad = osc(part) * osc(t) / (4 * tm)
                lo = ym.lower() / (ym.lower() + rest.upper())
                hi = ym.upper() / (ym.upper() + rest.lower())
                return (lo - rad).union(hi + rad)

            us += dx * um
            hs += dx * fraction(h, r + w, hm, rm + wm)
            if name == "original":
                bias = (-((osc(h) / h.lower()) ** 2) / 8).union((osc(zw) / zw.lower()) ** 2 / 8)
                ls += dx * (hm.log() - mw.log() + bias)
            else:
                ws += dx * fraction(w, r + h, wm, rm + hm)
        t = tf - p[11] * a * (1 - us)
        if not t > 0:
            return None
        inv = 100000 / R * (1 / t - 1 / T0)
        j0 = (p[0] - p[1] * inv + p[8]).exp()
        res = (p[2] + p[3] * inv).exp()
        loss = j / (p[6].exp() * (t / T0) ** arb(".75"))
        if not (hs > loss and ws + loss > 0):
            return None
        psi = (
            ls - z.log() + (1 - loss / hs).log()
            if name == "original"
            else ((hs - loss) / (ws + loss)).log()
        )
        base = arb("1.253") - arb(".00024516") * t - p[4] - p[9] - (p[5] + p[10]) * (t - T0) / 100
        voltage = (
            base
            + R * t / (2 * F) * (psi + arb(".21").log() / 2 - 2 * (j / (2 * j0)).asinh())
            - j * res
        )
        if terms:
            assert name == "countertransport" and voltage > 0
            gas = R * t / (2 * F)
            return [
                *outward(voltage),
                *outward(gas * (hs - loss).log()),
                *outward(-gas * (ws + loss).log()),
            ]
        return outward(voltage) if voltage > 0 else None

    return vertex, between


def verify(job):
    name, temp, ratios, index, n = job
    vertex, between = experiment(*job)
    points = {}

    def node(q):
        v = vertex(q)
        if q not in points:
            lo, hi = between(v, v)
            points[q] = lo, hi, up(v[1])
        return v

    leaves = []
    initial = [node(q) for q in FEEDS]

    def split(l, r, x, y, need, stop):
        z = between(x, y)
        if z is None or (r - l > stop and need(l, z[1])):
            assert r - l > 2**-14, (job, l, r, z)
            m = (l + r) / 2
            v = node(m)
            split(l, m, x, v, need, stop)
            split(m, r, v, y, need, stop)
        else:
            leaves.append((l, r, *z))

    def peak():
        return max(v[0] for v in points.values())

    limit = {512: 60000, 768: 70000, 1024: 100000, 1536: 50000}[n]
    for k in range(len(FEEDS) - 1):
        split(
            FEEDS[k],
            FEEDS[k + 1],
            initial[k],
            initial[k + 1],
            lambda q, u: u > peak() + limit,
            1 / 128 if n == 1536 else 1 / 32,
        )
    peak_count = len(leaves)
    peak_upper = max(g[3] for g in leaves)
    cutoff = 1 / 64 if n == 1536 else 1 / 16
    for pct in (95, 99):
        old = leaves
        leaves = []

        def need(q, u):
            if 100 * u < pct * peak():
                return False
            return not any(t <= q and 100 * v[0] >= pct * peak_upper for t, v in points.items())

        for g in old:
            l, r, _, u = g
            if need(l, u) and r - l > cutoff:
                split(l, r, node(l), node(r), need, cutoff)
            else:
                leaves.append(g)
    key = [name, temp, *ratios, index, n]
    out = []
    for l, r, vl, vh in leaves:
        out.append([*key, l, r, *points[l], *points[r], vl, vh])
    m = max(row[3] for row in leaves)
    bounds = []
    for pct in (95, 99):
        lower = min(l for l, r, lo, hi in leaves if 100 * hi >= pct * peak())
        upper = min((q for q, v in points.items() if 100 * v[0] >= pct * m), default=200)
        bounds.extend((lower, upper))
    print(
        *key,
        len(leaves),
        peak_count,
        "peak (uV)",
        peak() / 1000,
        (m - peak()) / 1000,
        "flows",
        *bounds,
        flush=True,
    )
    return out


columns = "model temp rn rh rw index n a b lo_a hi_a S_a lo_b hi_b S_b lo hi".split()


def jobs():
    main = []
    for i in (6, 5, 4, 3, 0, 1, 2, 7, 8, 9, 10):
        for t in (700, 800):
            for k in DATA:
                n = {5: 768, 6: 1024}.get(i, 512)
                if i == 6 and t == 700 and k == "original":
                    n = 1536
                main.append((k, t, TRIPLES[i], 60, n))
    return main + [("countertransport", 700, (1, 0.5, 1), 50, 512)]


if __name__ == "__main__":
    with Pool(6, initializer=threadpool_limits, initargs=(1,)) as pool:
        rows = pool.map(verify, jobs(), chunksize=1)
    pd.DataFrame([r for case in rows for r in case], columns=columns).to_csv(
        HERE / "continuous_cells.csv", index=False
    )
