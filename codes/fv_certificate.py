"""A priori comparison of the actual SG fluxes with the continuous solution."""

from itertools import product
from multiprocessing import Pool

import numpy as np
import pandas as pd
from flint import ctx, arb

from verify_coupled import DATA, HERE, E, R, T0, SCALE, ZERO, ONE, up
from family_bounds import auxiliary, cover, FEEDS
from dispersion_box import problem

N = 512
I = range(3)
OTHER = ((1, 2), (0, 2), (0, 1))

# Integer knots from the original binary64 expm1 grading in the paper.
# Row stop-1 includes x=1. The data, in units of 2**(-40), define the grids.
KNOTS = np.load(HERE / "fv_knots.npy", mmap_mode="r")


def mesh(stop):
    assert 1 <= stop <= 1024
    return KNOTS[int(stop) - 1] / 2**40


def envelope(name, t, box, q0, q1):
    node, fields, _, grid, _ = problem(name, t, box, 448, trial_builder=auxiliary)
    # Only the fast profile at q0 and the slow profile at q1 enter the enclosure.
    U = fields(node(q0, 0), node(q1, 1))
    d, D = [[arb(x) / 100 for x in side] for side in zip(*box)]
    p = list(map(arb, DATA[name]["selected"]["parameters"]))
    tf = arb(t) + arb("273.15")
    a, b = arb(q0) / 100, arb(q1) / 100
    z = (arb(".4") + p[12].exp()) / SCALE / a
    cool = p[11] * b
    g = 120000 * cool / (R * (tf - cool) ** 2)
    k = (p[7] + 120000 / R * (1 / T0 - 1 / tf)).exp() / a
    k0 = (p[7] + 120000 / R * (1 / T0 - 1 / (tf - cool))).exp() / b
    al, be = arb(".69"), arb(".31")
    H, T = arb(".39"), arb(".30")
    km = k0 / (arb("1.5") + E * (3 + z)) ** H / (3 + z) ** T
    C = 2 * (1 + al) * km * D[0]
    front = (1 + (1 + C).sqrt() + C * (1 / C.sqrt()).asinh()) / (2 * km * be)
    stop = min(1024, int((front * 1045).upper().ceil().unique_fmpz()))

    def data(x):
        assert x[0] == 0 and x[-1] == 1 and len(x) == N + 1 and np.all(np.diff(x) > 0)
        lo = np.maximum(np.searchsorted(grid, x, side="right") - 1, 0)
        hi = np.minimum(np.searchsorted(grid, x, side="left"), len(grid) - 1)
        X = list(map(arb, x))
        cells = []
        grad = []
        # Upper envelopes for the exact solution and slopes on a field tube.
        rad = arb(".0018")
        for i, s in enumerate(X):
            end = min(N, i + 1)
            u, n, h = [U[j][0][hi[end]].lower() for j in I]
            v, w, y = [U[j][1][lo[i]].upper() for j in I]
            if s >= front:
                v = w = y = ZERO
            water = z * (X[end] + D[2] * (1 - ((X[end] - 1) / D[2]).exp()))
            gas = 3 * (1 - y) / 2 - water
            total = u + (1 - w) / 2 + gas
            den = gas + E * total
            assert gas > rad * 2 and total > 0
            if i < N:
                K = k / den**H / total**T
                cells.append((v, u, K, K * v**al, den, total))
            v = (v + rad).min(ONE)
            u = (u - rad).max(ZERO)
            den -= rad * (arb("1.5") + 3 * E)
            total -= 3 * rad
            assert den > 0 and total > 0
            K = k / den**H / total**T
            f = K * v**al
            gn = H * E / den + T / total
            gh = gn + H / den
            top = [al * K / u**be + g * f if u > 0 else None, f * gn / 2, 3 * f * gh / 2]
            # All lower slopes may vanish at a clipped endpoint.
            m = km * u**al
            ma = km * (al - v * gn).max(ZERO) / v**be if u > 0 and v < 1 else ZERO
            mn = m * T / 2 / (3 + z) if n > rad and w + rad < 1 else ZERO
            mh = (
                3 * m / 2 * (H / (arb("1.5") + E * (3 + z)) + T / (3 + z))
                if h > rad and y + rad < 1
                else ZERO
            )
            grad.append(
                (
                    [ma.lower(), mn.lower(), mh.lower()],
                    [q.upper() if q is not None else None for q in top],
                )
            )
        # Derivative estimates remain finite when the ammonia field vanishes.
        tailK = tailF = tailG = ZERO
        S = [None] * N
        for i in reversed(range(N)):
            v, u, K, F, den, total = cells[i]
            tailK = tailK.max(K)
            tailF = tailF.max(F)
            c = (2 * tailK / ((1 + al) * d[0])).sqrt()
            m = (c * v ** arb(".845")).min(tailF)
            t1 = c * v ** arb(".535")
            t2 = c * c * v ** arb(".38")
            if u > 0:
                t1 = t1.min(m / u**be)
                t2 = t2.min(m * m / u ** (1 + be))
            dh = (3 * tailF / 2).max(z)
            dt = 2 * tailF + z
            da = g * m + H * (dh + E * dt) / den + T * dt / total
            G = al * K * t1 + F * da
            tailG = tailG.max(G)
            end = X[i + 1] - 1
            dec = [(end / r).exp() for r in D]
            second = [(tailF / d[j]).min(tailG + dec[j] * cells[-1][3] / d[j]) for j in I]
            h2 = 3 * second[2] / 2 + z * dec[2] / d[2]
            t_2 = second[0] + second[1] / 2 + h2 + z * dec[3] / d[3]
            a2 = (
                g * (second[0] + 2 * cool * m * m / (tf - cool))
                + H * ((h2 + E * t_2) / den + ((dh + E * dt) / den) ** 2)
                + T * (t_2 / total + (dt / total) ** 2)
            )
            term = (K * v ** arb(".38")).max(t1) / d[0]
            if u > 0:
                term = term.min(second[0] / u**be)
            L = al * K * (be * t2 + term + 2 * t1 * da) + F * (da**2 + a2)
            S[i] = [v.upper() for v in (F, G, L)]
        return check(X, d, D, grad, S)

    return stop, data


def check(X, d, D, grad, S):
    # E_i = beta_i - v_i . e_(i+1) after elimination from the inlet.
    h = [b - a for a, b in zip(X, X[1:])]
    v0 = v1 = [ZERO] * 3
    beta = interp = ZERO
    rows = []
    for i in range(N + 1):
        l = h[i - 1] if i else ZERO
        r = h[i] if i < N else ZERO
        w = (l + r) / 2
        G = S[min(i, N - 1)][1]
        L0 = S[i - 1][2] if i else ZERO
        L1 = S[i][2] if i < N else ZERO
        cost = (abs(r * r - l * l) * G / 8 + (l**3 * L0 + r**3 * L1) / 48 + arb("1e-9")).upper()
        interp = interp.max(w**2 * G.max(S[max(0, i - 1)][1]) / 8)
        a0, a1 = grad[i]
        al = [w * t for t in a0]
        ah = [w * t if t is not None else None for t in a1]
        if i == N:
            outlet = (beta + cost) / (1 + sum(v0) + sum(al))
            break
        F = S[i][0]
        R0 = [(-r / d[j]).exp() for j in I]
        R1 = [(-r / D[j]).exp() for j in I]
        b = [
            (r * r * (F / (12 * d[j]) + G / 24 * ((r / d[j]) / (1 - R0[j])).min(arb(3))))
            .min(r * F / 2)
            .upper()
            for j in I
        ]
        kl = [v0[j] + al[j] for j in I]
        kh = [v1[j] + ah[j] if ah[j] is not None else None for j in I]
        lower = [kl[j] * (1 - R1[j]) for j in I]
        upper = [kh[j] * (1 - R0[j]) if kh[j] is not None else None for j in I]
        base = (beta + cost + sum(s * t for s, t in zip(lower, b))) / (1 + sum(lower))
        inc = ZERO
        for j in I:
            wt = (upper[j] - lower[j]) / (1 + upper[j]) if upper[j] is not None else ONE
            inc += wt * (b[j] - base).max(ZERO)
        beta = base.max(max(b)).min(base + inc).upper()
        v0 = []
        v1 = []
        for j in I:
            rest = OTHER[j]
            mn = (
                ZERO
                if any(upper[k] is None for k in rest)
                else kl[j] * R0[j] / (1 + kl[j] * (1 - R0[j]) + sum(upper[k] for k in rest))
            )
            mx = (
                R1[j] / (1 - R1[j])
                if kh[j] is None
                else kh[j] * R1[j] / (1 + kh[j] * (1 - R1[j]) + sum(lower[k] for k in rest))
            )
            v0.append(mn.lower())
            v1.append(mx.upper())
        rows.append((beta, v0, v1, R0, R1, b, cost, ah))
    e = [outlet.upper()] * 3
    bound = field = outlet.upper()
    tail = cost + sum(ah[j] * e[j] for j in (1, 2))
    for beta, vl, vh, R0, R1, b, cost, ah in reversed(rows):
        # Form all three exclusions before overwriting any downstream field.
        skip = [beta + sum(vh[k] * e[k] for k in OTHER[j]) for j in I]
        flux = (skip[0] + vh[0] * e[0]).min(skip[0].max(tail)).upper()
        bound = bound.max(flux)
        for j in I:
            z = b[j] + flux.min(skip[j] - vl[j] * e[j])
            e[j] = (R0[j] * e[j] + (1 - R0[j]) * z).max(R1[j] * e[j] + (1 - R1[j]) * z).upper()
            field = field.max(e[j])
        tail = cost + sum(ah[j] * e[j] for j in (1, 2)) + b[0].max(flux.min(tail))
    return [up(t) for t in (field, bound, interp, bound + interp)]


def roots():
    return list(product(DATA, (700, 800), cover(), zip(FEEDS, FEEDS[1:])))


def run(job):
    name, t, box, q = job
    ctx.prec = 128
    stop, calc = envelope(name, t, box, *q)
    endpoints = [value for interval in box + (q,) for value in interval]
    return [name, t, *endpoints, stop, *calc(mesh(stop))]


def divide(job):
    name, t, box, q = job
    sides = box + (q,)
    scores = [s * (b - a) / (a + b) for s, (a, b) in zip((1.35, 0.31, 1.0, 0.0, 4.5), sides)]
    j = int(np.argmax(scores))
    a, b = sides[j]
    m = (a + b) / 2
    for part in ((a, m), (m, b)):
        new = sides[:j] + (part,) + sides[j + 1 :]
        yield (name, t, new[:4], new[4])


def accepted(row):
    return row[-4] < 1800000 and row[-1] < 650000


COLUMNS = "model temp a0 a1 n0 n1 h0 h1 w0 w1 q0 q1 stop field faces interpolation total".split()


def validate(df):
    # Workers finish out of order, so traverse the tree by box coordinates.
    assert (df.field < 1800000).all() and (df.total < 650000).all()
    assert (df.faces + df.interpolation - df.total).isin([0, 1]).all()
    assert df.stop.between(1, 1024).all()
    keys = set(map(tuple, df.iloc[:, :12].values))
    assert len(keys) == len(df) and len(roots()) == 960

    def visit(job, depth):
        name, t, box, q = job
        endpoints = [value for interval in box + (q,) for value in interval]
        key = (name, t, *endpoints)
        if key in keys:
            keys.remove(key)
            return
        assert depth < 16
        for child in divide(job):
            visit(child, depth + 1)

    for root in roots():
        visit(root, 0)
    assert not keys


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    jobs = roots()
    passed = []
    with Pool(10, initializer=threadpool_limits, initargs=(1,)) as pool:
        while jobs:
            nxt = []
            for job, row in zip(jobs, pool.imap(run, jobs)):
                if accepted(row):
                    passed.append(row)
                else:
                    nxt.extend(divide(job))
            print("tested", len(jobs), "retained", len(passed), "remaining", len(nxt), flush=True)
            jobs = nxt
    df = pd.DataFrame(passed, columns=COLUMNS)
    validate(df)
    print(df.iloc[:, -4:].max())
    df.to_csv(HERE / "fv_certificate.csv", index=False)
