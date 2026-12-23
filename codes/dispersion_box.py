"""Interval enclosures for four independently varying constant dispersions."""

from itertools import product
from multiprocessing import Pool

import numpy as np
import pandas as pd
from flint import arb
from threadpoolctl import threadpool_limits

from coupled_bounds import HERE, model, reference
from verify_coupled import DATA, R, T0, SCALE, A, E, H, TOTAL, ZERO, ONE, defect, up
from verify_choices import F, outward

BOX = ((0.5, 2), (0.25, 4), (0.25, 4), (0.5, 2))
N = 448
KNOTS = list(range(24, 65))


def problem(name, temp, box, n=N, trial_builder=None):
    p = list(map(arb, DATA[name]["selected"]["parameters"]))
    tf = arb(temp) + arb("273.15")
    loads = [arb(i) / 160 for i in KNOTS]
    shift = p[12].exp()
    c0, c1 = [(j + shift) / SCALE for j in (loads[0], loads[-1])]
    D = arb(max(v for l, v in box[:3])) / 100
    grid = np.linspace(0.0, 1.0, n + 1) ** 2
    X = list(map(arb, grid))
    dx = [r - l for l, r in zip(X, X[1:])]

    def source(x, d):
        return x + d * (1 - ((x - 1) / d).exp())

    dl, du = [[arb(r) / 100 for r in side] for side in zip(*box)]
    zh = [(source(x, dl[2]), source(x, du[2])) for x in X]
    zw = [(source(x, dl[3]), source(x, du[3])) for x in X]

    def weights(d):
        return [(-w / d).exp() for w in dx]

    ed = weights(D)

    # k=0 gives a larger sink (smaller Y), with the opposite hydrogen source.
    def trial(q, k):
        da, rn, rh, rw = [r[k] for r in box]
        ratio = (rn, rh, rw)
        h = box[2][1 - k]
        jw, jh = (loads[0], loads[-1]) if k == 0 else (loads[-1], loads[0])
        case = model(name, temp, q, ratio, float(jh), (da, h, float(jw)))
        if trial_builder is None:
            sol, _ = reference(case)
            raw = sol(grid)[3]
        else:
            raw = trial_builder(case, grid)
        raw[0] = 1
        raw = np.minimum.accumulate(np.maximum(raw, 0))
        s = defect(name, temp, q, ratio, grid, raw, jh, n, (da, h, jw))[0]
        J = list(map(arb, raw))
        y = [J[-1]] * (n + 1)
        for i in reversed(range(n)):
            b = D * (J[i + 1] - J[i]) / dx[i]
            y[i] = J[i] + b + (y[i + 1] - J[i + 1] - b) * ed[i]
        assert s.is_finite() and s >= 0
        if k == 0:
            y = [(v - s).lower().max(ZERO) for v in y]
        else:
            y = [(v + s).upper().min(ONE) for v in y]
        return y, up(s)

    def node(q, side=None):
        return (
            arb(float(q)) / 100,
            trial(q, 0) if side != 1 else None,
            trial(q, 1) if side != 0 else None,
        )

    def average(J, d):
        # Lower: take downstream value, upper: upstream.
        a, b = J
        V, W = a.copy(), b.copy()
        for i in reversed(range(n)):
            V[i] = (a[i + 1] + d[1][i] * (V[i + 1] - a[i + 1])).lower().max(ZERO)
            W[i] = (b[i] + d[0][i] * (W[i + 1] - b[i])).upper().min(ONE)
        return V, W

    ew = [(weights(l), weights(h)) for l, h in zip(dl[:3], du[:3])]
    # Weighted averages over spacings of several lengths enclose endpoint fluxes.
    steps = [
        [(i, i + k, ((X[i] - X[i + k]) / D).exp()) for i in range(n + 1 - k)]
        for k in [4, 12, 32, 64, 128]
        if k <= n
    ]

    def fields(left, right):
        al, (lo, _), _ = left
        ar, _, (hi, _) = right
        J = (lo.copy(), [ONE] * (n + 1))
        J[0][0] = ONE
        bottom, top = J
        for step in steps:
            for i, k, b in step:
                bottom[i] = bottom[i].max(((lo[i] - b * hi[k]) / (1 - b)).lower())
                top[k] = top[k].min(((hi[i] - b * lo[k]) / (1 - b)).upper())
        for i in range(n):
            top[i + 1] = top[i + 1].min(top[i])
            bottom[n - 1 - i] = bottom[n - 1 - i].max(bottom[n - i])
        U = [average(J, es) for es in ew]
        k1, k0 = [(p[7] + 120000 / R / T0).exp() * a ** arb("-.31") for a in (al, ar)]

        def rate(a, k, u, b, g, oh, ow):
            if u.is_zero():
                return ZERO
            h = (3 * a * (1 - g) / 2 - oh).max(ZERO)
            t = a * (u + (1 - b) / 2) + h + ow
            return (
                k
                * (-120000 / R / (tf - p[11] * a * (1 - u))).exp()
                * u**A
                * (h + E * t) ** H
                * t**TOTAL
            )

        for _ in range(2):
            (u, v), (b, e), (g, h) = U
            mn = [
                rate(ar, k0, u[i + 1], b[i + 1], g[i + 1], c0 * zh[i][0], c1 * zw[i + 1][1]).lower()
                for i in range(n)
            ]
            mx = [
                rate(al, k1, v[i], e[i], h[i], c1 * zh[i + 1][1], c0 * zw[i][0]).upper()
                for i in range(n)
            ]
            # Integrate the exponential tail backwards, then the mass balance forwards.
            a, z = J
            f = G = ZERO
            a[n], z[n] = a[n].max(lo[n]), z[n].min(hi[n])
            for i in reversed(range(1, n)):
                f = (ed[i] * f + (1 - ed[i]) * D * mn[i]).lower()
                G = (ed[i] * G + (1 - ed[i]) * D * mx[i]).upper()
                a[i] = a[i].max((lo[i] + f).lower()).max(a[i + 1])
                z[i] = z[i].min((hi[i] + G).upper())
            for i, w in enumerate(dx):
                a[i + 1] = a[i + 1].max((a[i] - w * mx[i]).lower())
                z[i + 1] = z[i + 1].min((z[i] - w * mn[i]).upper())
                assert z[i + 1] >= a[i + 1]
            U = [average(J, es) for es in ew]
            for lower, _ in U:
                for i in range(n):
                    lower[i] = lower[i].max(lo[i])
        return (*U, J)

    inv2 = R / (2 * F)
    oxygen = arb(".21").log() / 2
    # Remove a common, dispersion-dependent offset before comparing feeds.
    logw = ZERO
    if name == "original":
        logw = sum(w * zw[i][0].log().union(zw[i + 1][1].log()) for i, w in enumerate(dx))
    offset = outward(-inv2 * tf * logw)

    def voltage(left, right, U):
        # Use the monotonicity of each fraction BEFORE taking its axial mean.
        al, ar = left[0], right[0]
        jf, jl = loads[0], loads[-1]
        j = jf.union(jl)
        mid = (jf + jl) / 2
        (u, v), (b, e), (g, h), _ = U
        am = sum(w * u[i + 1] for i, w in enumerate(dx)).union(
            sum(w * v[i] for i, w in enumerate(dx))
        )
        t = tf - p[11] * al.union(ar) * (1 - am)
        assert t > 0
        inv = 100000 / R * (1 / t - 1 / T0)
        j0 = (p[0] - p[1] * inv + p[8]).exp()
        res = (p[2] + p[3] * inv).exp()
        d = 1 / (p[6].exp() * (t / T0) ** arb(".75"))
        factor = inv2 * t
        base = arb("1.253") - arb(".00024516") * t - p[4] - p[9] - (p[5] + p[10]) * (t - T0) / 100
        base += inv2 * (tf - t) * logw
        result = []
        minh = ONE
        for k, a in enumerate((al, ar)):
            rho = 1 / (SCALE * a)
            z = rho * (j + shift)
            z0 = rho * (mid + shift)
            A0 = B = C = L = K = ZERO
            for i, w in enumerate(dx):
                P = 3 * (1 - (g[i + 1] if k else h[i])) / 2
                Bh = u[i + 1] + (1 - e[i]) / 2 if k else v[i] + (1 - b[i + 1]) / 2
                Bw = v[i] + (1 - b[i + 1]) / 2 if k else u[i + 1] + (1 - e[i]) / 2
                mh = zh[i + 1 - k][1 - k]
                mw = zw[i + 1 - k][1 - k]
                gas = P - z * mh
                assert gas > 0, (name, temp, box, i, al, ar, gas)
                minh = min(minh, gas.lower())
                total = P + Bh + z * (mw - mh)
                A0 += w * P / total
                B += w * mh / total
                if name == "original":
                    L += w * (P - z0 * mh).log()
                    K += w * mh / gas
                else:
                    C += w * mw / (P + Bw + z * (mw - mh))
            y = A0 - z * B
            assert y > j * d and z * C + j * d > 0
            psi2 = -(((B * rho + d) / (y - j * d)) ** 2)
            if name == "original":
                psi2 += (1 / (j + shift)) ** 2 + (B * rho / y) ** 2
            else:
                psi2 += ((C * rho + d) / (z * C + j * d)) ** 2
            second = factor * (psi2 + 2 * j / ((2 * j0) ** 2 + j * j) ** arb("1.5"))
            bias = (-second).union(ZERO) / (8 * 160**2)

            def value(x):
                zx = (x + shift) * rho
                yh = A0 - zx * B
                if name == "original":
                    psi = L - K * ((x - mid) * rho) - zx.log() + (1 - x * d / yh).log()
                else:
                    psi = ((yh - x * d) / (zx * C + x * d)).log()
                return outward(
                    base + factor * (psi + oxygen - 2 * (x / (2 * j0)).asinh()) - x * res + bias
                )[k]

            result.append([value(x) for x in loads])
        estimates = np.array(result, dtype=np.int64).T
        assert (estimates[:, 0] > 0).all() and (estimates[:, 0] <= estimates[:, 1]).all()
        return estimates, -up(-minh)

    return node, fields, voltage, grid, offset


def boxes(name, temp):
    # Endpoints in units of 0.01, including those of all earlier tests.
    a = (0.5, 1, 1.5, 2)
    b = (0.25, 1, 4)
    h = (0.25, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4)
    w = (0.5, 2) if name == "original" else ((0.5, 1, 1.5, 2) if temp == 800 else (0.5, 1, 2))
    return product(*(list(zip(s, s[1:])) for s in (a, b, h, w)))


def feeds(name):
    if name == "countertransport":
        return (
            [10, 10.5, 11, 11.5, 12, 12.5, 13, 13.5, 14, 14.5, 15, 15.5, 16, 17, 18, 20, 25, 30]
            + list(range(32, 81, 2))
            + list(range(85, 201, 5))
        )
    return (
        [10, 12, 15, 20, 25, 30, 40]
        + list(range(45, 86, 2))
        + [90, 100, 110, 120, 130, 140, 145, 150]
        + list(range(152, 201, 2))
    )


def jobs():
    for name, temp in [
        ("countertransport", 800),
        ("original", 700),
        ("countertransport", 700),
        ("original", 800),
    ]:
        for idx, box in enumerate(boxes(name, temp)):
            yield name, temp, idx, box


def run(job):
    name, temp, idx, box = job
    node, fields, voltage, _, offset = problem(name, temp, box)
    rows = []

    def record(l, r, left, right):
        state = fields(left, right)
        width = []
        for a, b in state:
            assert all(ZERO <= lo <= hi <= ONE for lo, hi in zip(a, b))
            width.append(up(max((b[i] - a[i + 1]).upper() for i in range(N))))
        w, h = voltage(left, right, state)
        assert h > 0 and (w[1:, 1] + np.arange(25, 65) * np.diff(w[:, 1]) + offset[0] > 0).all()
        rows.append(
            [name, temp, idx, l, r, left[1][1], right[2][1], *width, h, *offset, *w.ravel()]
        )

    previous = None
    for feed in feeds(name):
        state = node(feed)
        record(feed, feed, state, state)
        if previous is not None:
            prior_feed, prior_state = previous
            record(prior_feed, feed, prior_state, state)
        previous = feed, state
    print(name, temp, idx, flush=True)
    return rows


KEY = "model temp box".split()
HEAD = KEY + " q0 q1 Slo Shi UA UN UH J hmin offset_lo offset_hi".split()
COLS = HEAD + [f"{k}{i}" for i in KNOTS for k in ("L", "H")]
if __name__ == "__main__":
    with Pool(12, initializer=threadpool_limits, initargs=(1,)) as pool:
        data = pool.map(run, jobs(), chunksize=1)
    pd.DataFrame([r for case in data for r in case], columns=COLS).to_csv(
        HERE / "box_cover.csv.gz", index=False
    )
