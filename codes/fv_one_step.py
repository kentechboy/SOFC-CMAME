"""Verify the finite-volume equations and a single comparison step on certified grids."""

from fractions import Fraction
from multiprocessing import Pool

import numpy as np
import pandas as pd
from flint import ctx, arb
from threadpoolctl import threadpool_limits

from coupled_bounds import model, fv
from companion import witness, curve, enclose
from family_points import cases
from fv_certificate import mesh, N, validate
from verify_coupled import HERE, DATA, E, R, T0, SCALE, A, H, TOTAL, ZERO, ONE


def equations(job, x):
    _, name, t, q, j, da, dn, dh, dw = job
    d = [arb(v) / 100 for v in (da, dn, dh, dw)]
    a = arb(q) / 100
    par = list(map(arb, DATA[name]["selected"]["parameters"]))
    c = (arb(str(j)) + par[12].exp()) / SCALE
    tf = arb(t) + arb("273.15")
    k = par[7] + 120000 / R / T0
    X = list(map(arb, x))
    r = [[(-(b - a) / di).exp() for di in d[:3]] for a, b in zip(X, X[1:])]
    w = [(X[min(i + 1, N)] - X[max(0, i - 1)]) / 2 for i in range(N + 1)]

    def source(i, di):
        return c * (X[i] + di * (1 - ((X[i] - 1) / di).exp()))

    oh = [source(i, d[2]) for i in range(N + 1)]
    ow = [source(i, d[3]) for i in range(N + 1)]

    def step(i, face, v):
        if i == N:
            v = [face] * 3
        else:
            v = [(1 - e) * face + e * b for e, b in zip(r[i], v)]
        u, b, g = [s.max(ZERO).min(ONE) for s in v]
        h = (3 * a * (1 - g) / 2 - oh[i]).max(ZERO)
        total = a * (u + (1 - b) / 2) + h + ow[i]
        f = (
            ZERO
            if u.is_zero()
            else (k - 120000 / R / (tf - par[11] * a * (1 - u))).exp()
            * a ** arb("-.31")
            * u**A
            * (h + E * total) ** H
            * total**TOTAL
        )
        return face + w[i] * f, v

    return step


def shoot(step):
    # The outlet root can be much smaller than a binary64 subnormal.
    # Start at the first tail index that brackets unit inflow with a tiny jump.
    def trace(m, s):
        v = [ZERO] * 3
        p = [ZERO] * (N + 2)
        p[m] = s
        for i in reversed(range(m)):
            p[i], v = step(i, p[i + 1], v)
        return p

    jump = ONE / (2**32)
    left, right = 0, N + 1
    if trace(right, jump)[0] < 1:
        lo, hi = jump, ONE
    else:
        while right - left > 1:
            mid = (left + right) // 2
            if trace(mid, jump)[0] < 1:
                left = mid
            else:
                right = mid
        lo, hi = ZERO, jump
    while True:
        s = (lo + hi) / 2
        p = trace(right, s)
        if abs(p[0] - 1) < arb("1e-11"):
            p[0] = ONE
            return np.minimum.accumulate(np.array(p, dtype=float)), right
        if p[0] < 1:
            lo = s
        elif p[0] > 1:
            hi = s
        else:
            raise ArithmeticError("Repeat the shot at higher precision")


def residual(step, p):
    assert len(p) == N + 2 and p[0] == 1 and p[-1] >= 0 and np.all(np.diff(p) <= 0)
    v = None
    worst = ZERO
    for i in reversed(range(N + 1)):
        left, v = step(i, arb(p[i + 1]), v)
        worst = worst.max(abs(left - arb(p[i])))
    return int((worst * 10**15).upper().ceil().unique_fmpz())


def limited_weight(p, C):
    # Bernstein control points of the linear flux, evaluated as balls.
    dist = ZERO
    P = list(map(arb, p))
    for i, coeff in enumerate(C):
        for k, v in enumerate(coeff):
            dist = dist.max(abs(arb(v) - ((3 - k) * P[i] + k * P[i + 1]) / 3))
    units = int((dist * 10**9).upper().ceil().unique_fmpz())
    return Fraction(350000, max(350000, units)), units


def solve_flux(job, stop):
    """Limit the cubic correction on the faces of the finite-volume solution."""
    ctx.prec = 128
    _, name, t, q, j, da, dn, dh, dw = job
    case = model(name, t, q, (dn, dh, dw), j, (da, dh, j))
    x = mesh(stop)
    step = equations(job, x)
    try:
        faces, p, clip, iterations = fv(case, N, 0.25, x)
        imbalance = residual(step, p)
    except (RuntimeError, np.linalg.LinAlgError):
        imbalance = 1000001
    if imbalance > 1000000:
        faces = np.r_[0.0, (x[1:] + x[:-1]) / 2, 1.0]
        while True:
            try:
                p, start = shoot(step)
                imbalance = residual(step, p)
                if imbalance <= 1000000:
                    break
            except ArithmeticError:
                # Near depletion the outlet root may need more bits to bracket.
                pass
            ctx.prec *= 2
            step = equations(job, x)
        iterations, clip = -start, 0.0
        ctx.prec = 128
    assert np.array_equal(faces[1:-1], (x[1:] + x[:-1]) / 2)
    assert imbalance <= 1000000, (job, imbalance)
    values, slopes = witness(case, faces, p, True)
    cubic = curve(faces, values, slopes)
    if not np.isfinite(cubic).all():
        cubic = curve(faces, p, np.zeros_like(p))
    weight, units = limited_weight(p, cubic)
    return faces, p, cubic, weight, (iterations, clip, imbalance, units)


def one(job, index, stop, limit):
    _, name, t, q, j, da, dn, dh, dw = job
    faces, p, cubic, weight, (iterations, clip, imbalance, units) = solve_flux(job, stop)
    row = (name, t, q, dn, dh, dw, N, 0.25)
    values = enclose(row, faces, p, cubic, da, arb(str(j)))
    _, _, distance, _, B, _, lower, upper = values[8:]
    assert units == distance and weight * distance <= 350000
    raw = min(limit, upper)
    corrected = min(limit + min(350000, distance), B + max(0, distance - 350000))
    assert lower <= raw and corrected < 1000000
    return [*job, index, stop, iterations, clip, imbalance, *values[8:], limit, raw, corrected]


def locate(table, job):
    # The first closed box wins a shared boundary. Dispersions multiply 0.01.
    _, name, t, q, j, da, dn, dh, dw = job
    assert 0.15 <= j <= 0.40 and 0.5 <= dw <= 2
    g = table
    hit = (
        (g.model == name)
        & (g.temp == t)
        & (g.q0 <= q)
        & (g.q1 >= q)
        & (g.a0 <= da)
        & (g.a1 >= da)
        & (g.n0 <= dn)
        & (g.n1 >= dn)
        & (g.h0 <= dh)
        & (g.h1 >= dh)
    )
    assert hit.any()
    row = g.loc[hit].iloc[0]
    return job, row.name, row.stop, row.total


def tests(table):
    for job in cases():
        yield locate(table, job)
    for i, b in table.iterrows():
        j = round(0.15 + 0.25 * ((i * 37) % 128 + 0.5) / 128, 10)
        dw = 0.5 + 1.5 * ((i * 53) % 128 + 0.5) / 128
        job = (
            "box",
            b.model,
            b.temp,
            (b.q0 + b.q1) / 2,
            j,
            (b.a0 + b.a1) / 2,
            (b.n0 + b.n1) / 2,
            (b.h0 + b.h1) / 2,
            dw,
        )
        yield job, i, b.stop, b.total


def solve(args):
    return one(*args)


COLS = "set model temp Q j da dn dh dw box stop steps clip residual panels dist_lo dist_hi S B face lower upper uniform raw corrected".split()
if __name__ == "__main__":
    table = pd.read_csv(HERE / "fv_certificate.csv")
    validate(table)
    data = []
    with Pool(10, initializer=threadpool_limits, initargs=(1,)) as pool:
        for row in pool.imap(solve, tests(table)):
            data.append(row)
            if len(data) % 128 == 0:
                print(len(data), max(x[-1] for x in data), flush=True)
    df = pd.DataFrame(data, columns=COLS)
    assert len(df) == len(table) + 1024 and df["box"].nunique() == len(table)
    print(df.groupby("set")[["steps", "residual", "dist_hi", "B", "raw", "corrected"]].max())
    print("Limited steps", sum(df.dist_hi > 350000))
    df.to_csv(HERE / "fv_one_step.csv", index=False)
