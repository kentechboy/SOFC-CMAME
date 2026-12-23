"""Enclose the quartic feed test using decimal parameters and exact dyadic spline coefficients."""

from flint import arb, fmpq, ctx
from threadpoolctl import threadpool_limits

from depletion import solve, physical

from profiles import NUMERICAL, profiles

ctx.prec = 96

ROOT = NUMERICAL
DATA = profiles(str)
D, A, E = arb(".01"), arb(".69"), arb(750) / 101325
R, F, T0 = arb("8.314462618"), arb("96485.33212"), arb("1073.15")
SCALE = 2 * F * 100 / (60 * 22414)
N, M = 64, 4096
X = [arb(i) / M for i in range(M + 1)]
Z = [x + D - D * ((x - 1) / D).exp() for x in X]


def bezier(c):
    # Insert each interior knot three more times, using rational arithmetic.
    knots = [0] * 4 + list(range(N + 1)) + [N] * 4
    b = [fmpq(*float(t).as_integer_ratio()) for t in c]
    assert all(1 >= u >= v >= 0 for u, v in zip(b, b[1:]))
    for k in range(1, N):
        for s in range(1, 4):
            last = knots.index(k) + s - 1
            new = []
            for i in range(last - 3, last - s + 1):
                w = fmpq(k - knots[i], knots[i + 4] - knots[i])
                new.append((1 - w) * b[i - 1] + w * b[i])
            b[last - 3 : last - s] = new
            knots.insert(last + 1, k)
    assert len(b) == 4 * N + 1
    return list(map(arb, b))


def subdivide(b, count):
    if count == 1:
        yield b
        return
    left, right = [b[0]], [b[-1]]
    while len(b) > 1:
        b = [(v + w) / 2 for v, w in zip(b, b[1:])]
        left.append(b[0])
        right.append(b[-1])
    yield from subdivide(left, count // 2)
    yield from subdivide(right[::-1], count // 2)


def distance(k):
    beta, mu = 1 - A, (1 + A) / 2
    C = 4 * D * mu * k
    l, h = arb(0), arb(1)
    for _ in range(60):
        w = (l + h) / 2
        supply = w + D * 2 * k * w**A / (1 + (1 + C * w ** (-beta)).sqrt())
        if supply > 1:
            h = w
        elif supply < 1:
            l = w
        else:
            break
    t = h ** (beta / 2)
    return (t * t + t * (t * t + C).sqrt() + C * (t / C.sqrt()).asinh()) / (2 * k * beta)


def enclose(name, q, index):
    params = DATA[name]["selected"]["parameters"]
    j = arb(60 + index) / 400
    raw = solve(physical(list(map(float, params)), q, float(j)), N)[0]
    assert raw.k == 4 and list(raw.t) == [0.0] * 4 + [k / N for k in range(N + 1)] + [1.0] * 4
    controls = bezier(raw.c)
    p = list(map(arb, params))
    a = arb(q) / 100
    z = [(j + p[12].exp()) * t / SCALE for t in Z]

    def activity(chi):
        return (p[7] + 120000 / R * (1 / T0 - 1 / (T0 - p[11] * chi))).exp()

    k = activity(a) / a * (arb("1.5") + 2 * E) ** arb("-.39") * arb(2) ** arb("-.30")
    length = distance(k)
    scale = a ** arb("-.31")

    def sink(i, v):
        if v.is_zero():
            return arb(0)
        chi = a * (1 - v)
        h = (3 * chi / 2 - z[i]).max(arb(0)) + E * (a + chi)
        return activity(chi) * scale * h ** arb("-.39") * (a + chi) ** arb("-.30") * v**A

    lower, upper, glo, ghi = arb(0), arb(0), arb(0), arb(0)
    endpoints = []
    for s in range(N):
        for b in subdivide(controls[4 * s : 4 * s + 5], M // N):
            i = len(endpoints)
            # Degree elevation of the cubic derivative to degree four.
            diffs = [arb(0)] + [v - w for v, w in zip(b, b[1:])] + [arb(0)]
            fl = [b[k] + D * M * (k * diffs[k] + (4 - k) * diffs[k + 1]) for k in range(5)]
            upper += sink(i + 1, b[0]) / M
            glo = glo.min(min(f.lower() for f in fl) + lower.lower() - 1).lower()
            ghi = ghi.max(max(f.upper() for f in fl) + upper.upper() - 1).upper()
            lower += sink(i, b[4]) / M
            endpoints.append((b[4], b[0]))
    glo = glo.min(controls[-1] + lower - 1)
    ghi = ghi.max(controls[-1] + upper - 1)
    B = (ghi - glo).upper()
    assert len(endpoints) == M
    xm, hm, wm, lm = arb(0), arb(0), arb(0), arb(0)
    for i, (vmin, vmax) in enumerate(endpoints):
        ul = (vmin - B).max(arb(0))
        uh = (vmax + B).min(arb(1))
        if X[i] >= length:
            ul = uh = arb(0)
        cl, ch = a * (1 - uh), a * (1 - ul)
        yl, yh = (3 * cl / 2 - z[i + 1]) / (a + cl), (3 * ch / 2 - z[i]) / (a + ch)
        wl, wh = z[i] / (a + ch), z[i + 1] / (a + cl)
        assert yl > 0 and wl > 0
        xm += cl.union(ch)
        hm += yl.union(yh)
        wm += wl.union(wh)
        if name == "original":
            lm += (yl / wh).log().union((yh / wl).log())
    h, w = hm / M, wm / M
    t = T0 - p[11] * xm / M
    inv = 100000 / R * (1 / t - 1 / T0)
    j0 = (p[0] - p[1] * inv + p[8]).exp()
    res = (p[2] + p[3] * inv).exp()
    loss = j / (p[6].exp() * (t / T0) ** arb(".75"))
    assert h > loss
    psi = lm / M + (1 - loss / h).log() if name == "original" else ((h - loss) / (w + loss)).log()
    base = arb("1.253") - arb(".00024516") * t - p[4] - p[9] - (p[5] + p[10]) * (t - T0) / 100
    voltage = (
        base + R * t / (2 * F) * (psi + arb(".21").log() / 2 - 2 * (j / (2 * j0)).asinh()) - j * res
    )
    assert voltage > 0
    return voltage


def outward(v):
    # Integer lower and upper limits in nanovolts, rounded outwards.
    u = v * 10**9
    return [int(u.lower().floor().unique_fmpz()), int(u.upper().ceil().unique_fmpz())]


def check(case):
    name, index = case
    flows = [10, 20, 50, 100, 200]
    voltages = [enclose(name, q, index) for q in flows]
    rows = []
    for percent in (95, 99):
        eta = arb(percent) / 100
        margins = []
        for i, v in enumerate(voltages):
            others = voltages[:i] + voltages[i + 1 :]
            best = others[0]
            for y in others[1:]:
                best = best.max(y)
            margins.append(v - eta * best)
        choice = next(
            (flows[i] for i, v in enumerate(margins) if v >= 0 and all(u < 0 for u in margins[:i])),
            None,
        )
        rows.append(
            [
                name,
                index,
                percent,
                choice,
                [outward(v) for v in voltages],
                [outward(v) for v in margins],
            ]
        )
    return rows


if __name__ == "__main__":
    from multiprocessing import Pool

    with Pool(3, initializer=threadpool_limits, initargs=(1,)) as pool:
        results = pool.map(check, [(name, i) for name in DATA for i in range(101)])
    import csv

    with (ROOT / "verified_choices.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["model", "index", "pct", "choice", "feed", "v_lo", "v_hi", "margin_lo", "margin_hi"]
        )
        for pair in results:
            for name, index, pct, choice, v, m in pair:
                for q, bounds, gap in zip((10, 20, 50, 100, 200), v, m):
                    w.writerow([name, index, pct, choice, q, *bounds, *gap])
    from collections import Counter

    print(Counter(tuple(r[i] for i in (0, 2, 3)) for pair in results for r in pair))
