"""Enclose the error of the original piecewise linear flux on its own faces."""

from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from flint import arb, ctx

from coupled_bounds import ALPHA, model, reconstruct
from verify_coupled import HERE, DATA, ZERO, ONE, E, R, T0, A, H, TOTAL, SCALE, profile_name, up


# Machine arithmetic selects a cubic. The interval calculation checks it on the same faces.
def witness(case, x, p, correct):
    d, coeff, rate, _ = case
    V = reconstruct(x, p, d, x)
    if not correct:
        return p, rate(x, V)
    y = np.vstack((V, p)).T

    def values(s, u):
        w = u[:, :3].T.clip(0, 1)
        k, dk = coeff(s, w)
        f = w[0] ** ALPHA * k
        grad = dk * w[0] ** ALPHA
        grad[0] += ALPHA * k * np.maximum(w[0], 1e-15) ** (ALPHA - 1)
        A = np.zeros((len(s), 4, 4))
        A[:, :3, :3] = np.diag(1 / d)
        A[:, :3, 3] = -1 / d
        A[:, 3, :3] = -grad.T
        return np.column_stack(((u[:, :3] - u[:, 3, None]) / d, -f)), A

    dx = np.diff(x)[:, None]
    I = np.eye(4)
    f, A = values(x, y)
    m = (y[:-1] + y[1:]) / 2 + dx / 8 * (f[:-1] - f[1:])
    g, B = values((x[:-1] + x[1:]) / 2, m)
    r = np.diff(y, axis=0) - dx / 6 * (f[:-1] + 4 * g + f[1:])
    t = dx[:, :, None]
    L = -I - t / 6 * (A[:-1] + 4 * B @ (0.5 * I + t / 8 * A[:-1]))
    R = I - t / 6 * (A[1:] + 4 * B @ (0.5 * I - t / 8 * A[1:]))
    N = len(x)
    rows = np.arange(4 * (N - 1))[:, None]
    cols = np.repeat(4 * np.arange(N - 1), 4)[:, None] + np.arange(8)
    i, j = np.broadcast_arrays(rows, cols)
    mat = coo_matrix(
        (np.concatenate((L, R), axis=2).ravel(), (i.ravel() + 1, j.ravel())), shape=(4 * N, 4 * N)
    )
    mat = mat.tolil()
    mat[0, 3] = 1
    mat[-3:, -4:-1] = np.eye(3)
    mat[-3:, -1] = -1
    delta = spsolve(mat.tocsc(), -np.r_[0, r.flatten(), np.zeros(3)]).reshape(-1, 4)
    z = y + delta
    J = z[:, 3].copy()
    J[0] = 1
    J = np.minimum.accumulate(np.maximum(J, 0))
    J[J < 1e-14] = 0
    s = rate(x, z[:, :3].T)
    return J, s


def curve(x, J, s):
    h = np.diff(x)
    r = np.minimum(1, 3 * (J[:-1] - J[1:]) / np.maximum(1.0e-300, h * (s[1:] + s[:-1])))
    c1 = np.clip(J[:-1] - h * s[:-1] * r / 3, J[1:], J[:-1])
    c2 = np.clip(J[1:] + h * s[1:] * r / 3, J[1:], c1)
    return np.column_stack((J[:-1], c1, c2, J[1:]))


def distribute(p):
    old = 1 + (-8192 * np.diff(p)).astype(int)
    m = old.sum() - len(old)
    w = np.cbrt(p)
    return 1 + np.diff(np.rint(m * (w[0] - w) / (w[0] - w[-1])).astype(int))


def check(row, bits=128, shift=True, correct=True):
    ctx.prec = bits
    name, temp, flow, rn, rh, rw, n, power = row
    key = (name, temp, flow, (rn, rh, rw))
    with np.load(HERE / "coupled_faces.npz") as data:
        x, p = data[profile_name(*key, n, power)]
    assert len(x) == n + 2
    C = curve(x, *witness(model(*key), x, p, correct))
    return enclose(row, x, p, C, 1, arb(".3"), shift)


def enclose(row, x, p, C, ra, current, shift=True):
    name, temp, flow, rn, rh, rw, n, power = row
    assert x[0] == 0 and x[-1] == 1 and np.all(np.diff(x) > 0) and len(x) == len(C) + 1
    assert len(x) == len(p) and p[0] == 1 and np.all(np.diff(p) <= 0) and p[-1] >= 0
    assert C[0, 0] == 1 and C[-1, -1] >= 0 and np.all(np.diff(C.ravel()) <= 0)
    assert np.array_equal(C[1:, 0], C[:-1, -1])
    X, P = list(map(arb, x)), list(map(arb, p))
    d = [arb(v) / 100 for v in (ra, rn, rh)]
    a, tf = arb(flow) / 100, arb(temp) + arb("273.15")
    dwat = arb(rw) / 100
    par = list(map(arb, DATA[name]["selected"]["parameters"]))
    c = (current + par[12].exp()) / SCALE
    k0 = par[7] + 120000 / R / T0
    scale = a ** arb("-.31")
    cool = par[11] * a

    def rate(v, oh, ow):
        u, b, g = v
        h = (3 * a * (1 - g) / 2 - oh).max(ZERO)
        t = a * (u + (1 - b) / 2) + h + ow
        if u.is_zero():
            return ZERO
        return (
            (k0 - 120000 / R / (tf - cool * (1 - u))).exp()
            * scale
            * u**A
            * (h + E * t) ** H
            * t**TOTAL
        )

    # D=G-G(1) is integrated right to left. Its oscillation equals S
    # because the inlet value of the cubic is exactly one.
    dl = dr = lower = upper = ZERO
    distlo = disthi = ZERO
    v = [arb(C[-1, -1])] * 3
    oh = ow = c
    panels = []
    inlet = []
    counts = distribute(p) if shift else 1 + (-8192 * np.diff(p)).astype(int)
    for i in range(len(p) - 2, -1, -1):
        b0, b1, b2, b3 = map(arb, C[i])
        b = (b0, b1, b2, b3)
        for k in range(4):
            dif = abs(b[k] - ((3 - k) * P[i] + k * P[i + 1]) / 3)
            disthi = disthi.max(dif.upper())
            if k in (0, 3):
                distlo = distlo.max(dif.lower())
        length = X[i + 1] - X[i]
        count = int(counts[i])
        dx = length / count
        # Backward exponential average of a cubic via its exact polynomial particular solution.
        a1 = 3 * (b1 - b0) / length
        a2 = 3 * (b2 - 2 * b1 + b0) / length**2
        a3 = (b3 - 3 * b2 + 3 * b1 - b0) / length**3
        left_slope = a1
        right_slope = 3 * (b3 - b2) / length
        mid_slope = 3 * (b2 - b1) / length
        slope = left_slope.union(right_slope).union(mid_slope)
        dec = [(-dx / di).exp() for di in d]

        def tail(u):
            return [
                di * (a1 + u * (2 * a2 + 3 * u * a3) + di * (2 * a2 + 6 * (di + u) * a3))
                for di in d
            ]

        old = tail(length)
        jr = b3
        for j in range(count - 1, -1, -1):
            u = dx * j
            l = X[i] + u
            jl = b0 + u * (a1 + u * (a2 + u * a3)) if j else b0
            new = tail(u)
            vl = [jl + y + (w - jr - t) * e for y, w, t, e in zip(new, v, old, dec)]
            lo = [w.lower().max(ZERO) for w in v]
            hi = [w.upper().min(ONE) for w in vl]
            hl, wl = [c * (l + di * (1 - ((l - 1) / di).exp())) for di in (d[2], dwat)]
            fl = rate(lo, hl, ow).lower()
            fh = rate(hi, oh, wl).upper()
            fmin, fmax = fl, fh
            panels.append((dx, lo, hi, oh, wl))
            if i == 0:
                inlet.append((dx, hi, oh, wl))
            nh = 3 * a * (1 - hi[2]) / 2 - oh
            if lo[0] > 0 and nh > 0:
                # Transport derivatives average the right derivative and the local cubic slope.
                z = [q.union(r) for q, r in zip(lo, hi)]
                dz = []
                for di, r, e in zip(d, v, dec):
                    w = (r - jr) / di
                    dz.append(w.union(w * e + (1 - e) * slope))
                dh = 3 * a * (-dz[2]) / 2 - ((hl - c * l) / d[2]).union((oh - c * (l + dx)) / d[2])
                dw = ((wl - c * l) / dwat).union((ow - c * (l + dx)) / dwat)
                h = 3 * a * (1 - z[2]) / 2 - hl.union(oh)
                t = a * (z[0] + (1 - z[1]) / 2) + h + wl.union(ow)
                dt = a * (dz[0] - dz[1] / 2) + dh + dw
                T = tf - cool * (1 - z[0])
                if z[0] > 0 and h > 0 and t > 0 and T > 0:
                    df = fl.union(fh) * (
                        (A / z[0] + 120000 * cool / (R * T * T)) * dz[0]
                        + H * (dh + E * dt) / (h + E * t)
                        + TOTAL * dt / t
                    )
                    mid = (rate(vl, hl, wl) + rate(v, oh, ow)) / 2
                    er = dx * (df.upper() - df.lower()) / 8
                    fmin = fl.max((mid - er).lower())
                    fmax = fh.min((mid + er).upper())
            assert fmin <= fmax
            # Enclose every interior increment using the derivative range on this panel.
            du = u.union(u + dx)
            dp = a1 + du * (2 * a2 + du * 3 * a3)
            lower = lower.min(dl - dx * (dp.upper() + fh).max(ZERO))
            upper = upper.max(dr - dx * (dp.lower() + fl).min(ZERO))
            dl = (dl + jl - jr - dx * fmax).lower()
            dr = (dr + jl - jr - dx * fmin).upper()
            v, old, jr, oh, ow = vl, new, jl, hl, wl
    S = (upper - lower).upper()
    lam = arb(max(ra, rn, rh)) / ra
    dn, dh = [lam * abs(1 - d[0] / di) * S for di in d[1:]]
    corr = ZERO
    for dx, lo, hi, oh, wl in panels:
        top = rate([hi[0], (hi[1] + dn).min(ONE), (hi[2] + dh).min(ONE)], oh, wl)
        hmin = (3 * a * (1 - hi[2] - dh) / 2 - oh).max(ZERO)
        tmin = a * (lo[0] + (1 - hi[1] - dn).max(ZERO) / 2) + hmin + wl
        dt = a * (dn + 3 * dh) / 2
        corr += dx * top * (-H * (3 * a * dh / 2 + E * dt) / (hmin + E * tmin) - TOTAL * dt / tmin)
    B = (S + corr).upper()
    # The common inflow is exact. Restrict the integrated balance to
    # the first interior face for a second lower bound on the original error.
    used = ZERO
    for dx, hi, oh, wl in inlet:
        high = [(y + lam * d[0] / di * S).min(ONE) for y, di in zip(hi, d)]
        used += dx * rate(high, oh, wl)
    front = (ONE - P[1] - used).lower().max(ZERO)
    assert sum(counts) == len(panels) and min(counts) > 0 and B.is_finite()
    return [
        *row,
        len(panels),
        -up(-distlo),
        up(disthi),
        up(S),
        up(B),
        -up(-front),
        -up(-(distlo - B).max(front)),
        up(disthi + B),
    ]


KEYS = "model temp flow rn rh rw n r".split()


def pair(row):
    original = check(row, shift=False)
    redistributed = check(row)
    assert original[:11] == redistributed[:11]
    return original + redistributed[11:]


if __name__ == "__main__":
    table = pd.read_csv(HERE / "verified_coupled.csv").query("n==512 and (rn!=1 or rh!=1)")
    rows = list(table[KEYS].itertuples(index=False, name=None))
    names = "panels dist_lo dist_hi S0 B0 face0 lower0 upper0 S B face lower upper".split()
    with Pool(5) as pool:
        values = []
        for k, v in enumerate(pool.imap(pair, rows), 1):
            values.append(v)
            if k % 20 == 0:
                print("Verified", k, flush=True)
    df = pd.DataFrame(values, columns=KEYS + names)
    assert len(df) == 240 and np.array_equal(df.panels, table.panels)
    assert (df.lower <= df.upper).all() and (df.lower0 <= df.upper0).all()
    df.to_csv(HERE / "companion.csv", index=False)
    print(df.groupby(["r", "rn", "rh"])[["upper0", "upper"]].agg(lambda t: (t <= 1e6).sum()))
    print(df.groupby("r")[["upper0", "upper"]].max())
