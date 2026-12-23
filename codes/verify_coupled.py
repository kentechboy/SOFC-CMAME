"""Outward upper bounds for the continuous, unregularized coupled problem."""

from multiprocessing import Pool

from flint import arb, ctx
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from coupled_bounds import HERE, FLOWS, RATIOS, GRIDS, profile_name

from profiles import profiles

ctx.prec = 96

DATA = profiles(str)
E, R, T0 = arb(750) / 101325, arb("8.314462618"), arb("1073.15")
SCALE = 2 * arb("96485.33212") * 100 / (60 * 22414)
ZERO, ONE = arb(0), arb(1)
A, H, TOTAL = arb(".69"), arb("-.39"), arb("-.30")


def up(t):
    return int((t * 10**9).upper().ceil().unique_fmpz())


def defect(name, temp, flow, ratios, x, raw, current, subdivisions, corner=None, counts=None):
    """The same trial flux is valid at every load in the input current ball."""
    assert x[0] == 0 and x[-1] == 1 and np.all(np.diff(x) > 0)
    assert raw[0] == 1 and raw[-1] >= 0 and np.all(np.diff(raw) <= 0)
    # Pass binary64 coordinates to Arb without decimal rounding.
    X, J = list(map(arb, x)), list(map(arb, raw))
    d = [arb(v) / 100 for v in (1, *ratios)]
    p = list(map(arb, DATA[name]["selected"]["parameters"]))
    a, tf = arb(float(flow)) / 100, arb(temp) + arb("273.15")
    c = (current + p[12].exp()) / SCALE
    scale = a ** arb("-.31")
    dz, cw = d[2], c
    if corner is not None:
        da, zh, jw = corner
        d[0], dz, cw = arb(da) / 100, arb(zh) / 100, (jw + p[12].exp()) / SCALE

    def oxidation(s, di, src):
        return src * (s + di * (1 - ((s - 1) / di).exp()))

    def rate(u, b, g, oh, ow):
        if u.is_zero():
            return ZERO
        h = (3 * a * (1 - g) / 2 - oh).max(ZERO)
        total = a * (u + (1 - b) / 2) + h + ow
        T = tf - p[11] * a * (1 - u)
        k = (p[7] + 120000 / R * (1 / T0 - 1 / T)).exp()
        return k * scale * u**A * (h + E * total) ** H * total**TOTAL

    def mean_bounds(dx, qr, slope, v, lhs, oh, ow, ph, pw, right, low, high):
        # Trapezoid mean error <= dx * osc(rate derivative) / 8.
        u, b, g = [l.union(r) for l, r in zip(lhs, v)]
        h = 3 * a * (1 - g) / 2 - ph.union(oh)
        if not (u > 0 and h > 0):
            return low, high
        du, db, dg = [
            ((l - qr + dx * slope) / di).union((r - qr) / di) for l, r, di in zip(lhs, v, d)
        ]
        doh, dow = [
            ((l - src * (right - dx)) / di).union((r - src * right) / di)
            for l, r, di, src in ((ph, oh, dz, c), (pw, ow, d[3], cw))
        ]
        dh = -3 * a * dg / 2 - doh
        t = a * (u + (1 - b) / 2) + h + pw.union(ow)
        dt = a * (du - db / 2) + dh + dow
        T = tf - p[11] * a * (1 - u)
        if not (t > 0 and T > 0):
            return low, high
        df = low.union(high) * (
            (A / u + 120000 * p[11] * a / (R * T * T)) * du
            + H * (dh + E * dt) / (h + E * t)
            + TOTAL * dt / t
        )
        mid = (rate(*lhs, ph, pw) + rate(*v, oh, ow)) / 2
        error = dx * (df.upper() - df.lower()) / 8
        return low.max((mid - error).lower()), high.min((mid + error).upper())

    # Enclose each species by its endpoints, since J and T_i J decrease.
    panels = []
    v = [J[-1]] * 3
    oh, ow = c, cw
    for i in range(len(J) - 2, -1, -1):
        size = X[i + 1] - X[i]
        m = 1 + int(subdivisions * (raw[i] - raw[i + 1])) if counts is None else int(counts[i])
        width = size / m
        slope = (J[i + 1] - J[i]) / size
        decay = [(-width / di).exp() for di in d[:3]]
        for l in range(m, 0, -1):
            right = X[i] + width * l
            qr = J[i] + width * l * slope
            lhs = [
                qr - width * slope + di * slope + (y - qr - di * slope) * b
                for di, b, y in zip(d, decay, v)
            ]
            prev_h, prev_w = oxidation(right - width, dz, c), oxidation(right - width, d[3], cw)
            lo = [s.lower().max(ZERO) for s in v]
            hi = [s.upper().min(ONE) for s in lhs]
            low = rate(*lo, prev_h, ow).lower()
            high = rate(*hi, oh, prev_w).upper()
            ml, mh = mean_bounds(width, qr, slope, v, lhs, oh, ow, prev_h, prev_w, right, low, high)
            assert low <= ml <= mh <= high
            panels.append((width, slope, lo, hi, prev_h, oh, prev_w, ow, low, high, ml, mh))
            v, oh, ow = lhs, prev_h, prev_w
    # The integral up to any interior point lies between the two linear
    # continuations of the endpoint bounds with slopes slope+low/high.
    L = U = glo = ghi = ZERO
    for width, slope, *_, low, high, ml, mh in reversed(panels):
        glo = glo.min(L + width * (slope + low))
        ghi = ghi.max(U + width * (slope + high))
        L = (L + width * (slope + ml)).lower()
        U = (U + width * (slope + mh)).upper()
        glo, ghi = glo.min(L), ghi.max(U)
    S = (ghi - glo).upper()
    return S, panels, rate


def verify(args):
    name, temp, flow, ratios, n, power = args
    with np.load(HERE / "coupled_faces.npz") as data:
        x, raw = data[profile_name(*args)]
    assert len(x) == n + 2
    S, panels, rate = defect(name, temp, flow, ratios, x, raw, arb(".3"), 8192)
    p = list(map(arb, DATA[name]["selected"]["parameters"]))
    a, tf = arb(int(flow)) / 100, arb(temp) + arb("273.15")
    c = (arb(".3") + p[12].exp()) / SCALE
    scale = a ** arb("-.31")
    lam = [arb(max(1, *ratios[:2])) / q for q in (1, *ratios[:2])]
    dn, dh = (abs(r - lam[0]) * S for r in lam[1:])
    correction, hydrogen, reacted = ZERO, 3 * a / 2, ZERO
    cap = 3 * a + c
    kmin = (
        (p[7] + 120000 / R * (1 / T0 - 1 / (tf - p[11] * a))).exp()
        * scale
        * (3 * a / 2 + E * cap) ** H
        * cap**TOTAL
    )
    for width, _, lo, hi, h0, h1, w0, w1, low, high, _, _ in panels:
        hydrogen = hydrogen.min(3 * a * (1 - hi[2] - lam[2] * S) / 2 - h1)
        reacted += width * (lo[0] - lam[0] * S).lower().max(ZERO) ** A
        if dn.is_zero() and dh.is_zero():
            continue
        top = rate(hi[0], (hi[1] + dn).min(ONE), (hi[2] + dh).min(ONE), h1, w0)
        bot = rate(lo[0], (lo[1] - dn).max(ZERO), (lo[2] - dh).max(ZERO), h0, w1)
        # At fixed ammonia, only the two denominator factors change.
        hmin = (3 * a * (1 - hi[2] - dh) / 2 - h1).max(ZERO)
        tmin = a * (lo[0] + (1 - hi[1] - dn).max(ZERO) / 2) + hmin + w0
        delta_h = 3 * a * dh / 2
        delta_t = a * dn / 2 + delta_h
        lip = top * (-H * (delta_h + E * delta_t) / (hmin + E * tmin) - TOTAL * delta_t / tmin)
        correction += width * lip.min((top - low).max(high - bot))
    B = S + correction
    margin = 3 * a * kmin * reacted / 2 - c
    assert S > 0 and B.is_finite() and margin.is_finite()
    return [
        name,
        temp,
        int(flow),
        *ratios,
        n,
        power,
        len(panels),
        up(S),
        up(B),
        *[up((r * S).min(B)) for r in lam],
        -up(-hydrogen),
        -up(-margin),
    ]


if __name__ == "__main__":
    rows = [
        (k, t, q, r, n, power)
        for k in DATA
        for t in (700, 800)
        for q in FLOWS
        for r in RATIOS
        for n, power in GRIDS
    ]
    with Pool(3, initializer=threadpool_limits, initargs=(1,)) as pool:
        data = list(pool.imap(verify, rows))
    df = pd.DataFrame(
        data, columns="model temp flow rn rh rw n r panels S B EA EN EH h_lower supply".split()
    )
    df.to_csv(HERE / "verified_coupled.csv", index=False)
    u = df.query("n==512 and r==0")
    assert len(u) == 140 and u.supply.min() > 0
    assert (df[["EA", "EN", "EH"]].max(axis=1) <= df.B).all()
    for power in (0, 0.25):
        f = df.query("n==512 and r==@power")
        print(
            "r =",
            power,
            "verified below 0.001:",
            (f.B <= 10**6).sum(),
            "unequal only:",
            ((f.B <= 10**6) & ((f.rn != 1) | (f.rh != 1))).sum(),
        )
    print(
        df.groupby(["rn", "rh"]).agg(
            {"S": "max", "B": ["min", "max"], "h_lower": "min", "supply": "min"}
        )
    )
