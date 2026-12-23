"""Dual volumes, polynomial face fluxes and integrated nodal reaction."""

import numpy as np
from scipy.linalg import solve_banded
from scipy.interpolate import BPoly

from depletion import finite_volume, solve


def redistribute(x, u, n, r):
    h = np.diff(x)
    slope = np.abs(np.diff(u) / h) ** r
    mass = h * (1 + slope / (h @ slope))
    t = np.r_[0.0, np.cumsum(mass)]
    return np.interp(np.linspace(0.0, t[-1], n + 1), t, x)


def polynomials(x, d):
    n = len(x) - 1
    ix = (np.arange(n) - 2).clip(0, n - 4)[:, None] + np.arange(5)
    h = np.diff(x)
    t = (x[ix] - x[:-1, None]) / h[:, None]
    V = t[:, :, None] ** np.arange(5)
    # Replace the most distant sample in an end interval by the boundary condition.
    V[0, -1] = [1.0, -d / h[0], 0.0, 0.0, 0.0]
    V[-1, 0] = np.arange(5)
    C = np.linalg.inv(V)
    b = C[0, :, -1].copy()
    C[0, :, -1] = C[-1, :, 0] = 0.0
    return ix, C, b


def weights(x, d, tail):
    n = len(x) - 1
    faces = np.r_[0.0, (x[1:] + x[:-1]) / 2, 1.0]

    # Local coordinate on each stencil. The columns map nodal samples to powers.
    def stencil(i, x0):
        ix = i.clip(0, n - 4)[:, None] + np.arange(5)
        scale = x[ix[:, -1]] - x[ix[:, 0]]
        V = ((x[ix] - x0[:, None]) / scale[:, None])[:, :, None] ** np.arange(5)
        return ix, scale, np.linalg.inv(V)

    iface, C, b = polynomials(x, d)
    power = np.arange(5)
    op = 0.5**power - (d / np.diff(x))[:, None] * power * 0.5 ** (power - 1)
    A = np.einsum("ij,ijk->ik", op, C)
    inlet = op[0] @ b
    cell, w, B = stencil(np.arange(n + 1) - 2, x)
    deg = np.arange(1, 6)
    ends = (faces[1:] - x) / w
    starts = (faces[:-1] - x) / w
    integral = w[:, None] * (ends[:, None] ** deg - starts[:, None] ** deg) / deg
    W = np.einsum("ij,ijk->ik", integral, B)
    if tail is not None:
        # Use a shared exponential flux and lumped source near and after undershoots.
        col = np.arange(tail, n)
        l = 1 / (-np.expm1(-np.diff(x)[tail:] / d))
        A[tail:] = 0.0
        A[col, col - iface[tail:, 0]] = l
        A[col, col + 1 - iface[tail:, 0]] = 1 - l
        if tail == 0:
            inlet = 0.0
        col = np.arange(tail, n + 1)
        W[tail:] = 0.0
        W[col, col - cell[tail:, 0]] = np.diff(faces)[tail:]
    L = np.zeros((9, n + 1))
    S = np.zeros_like(L)
    i = np.arange(n)[:, None]
    L[4 + i - iface, iface] += A
    L[5 + i - iface, iface] -= A
    L[4, -1] += 1.0
    S[4 + np.arange(n + 1)[:, None] - cell, cell] = W
    return iface, A, cell, W, L, S, inlet


def high_order(P, x, initial, tail=None):
    alpha, d, K, *_ = P
    iface, A, cell, W, L, S, inlet = weights(x, d, tail)
    z = initial**alpha
    for it in range(40):
        u = np.sign(z) * np.abs(z) ** (1 / alpha)
        du = np.abs(z) ** (1 / alpha - 1) / alpha
        k, dk = K(x, u)
        F = np.r_[1.0, (A * u[iface]).sum(axis=1), u[-1]]
        F[1] += inlet
        r = np.diff(F) + (W * (k * z)[cell]).sum(axis=1)
        if abs(r).sum() < 1.0e-10:
            return u, F, it, abs(r).sum()
        z += solve_banded((4, 4), L * du + S * (k + dk * z * du), -r)
    raise RuntimeError("FV4 iteration limit")


def profile(x, u, d):
    ix, C, b0 = polynomials(x, d)
    a = np.einsum("ijk,ik->ji", C, u[ix])
    a[:, 0] += b0
    b = np.array(
        [
            a[0],
            a[0] + a[1] / 4,
            a[0] + a[1] / 2 + a[2] / 6,
            a[0] + 3 * a[1] / 4 + a[2] / 2 + a[3] / 4,
            u[1:],
        ]
    )
    b[0] = u[:-1]
    return BPoly(b.clip(0, 1), x), b.min()


def spline_profile(x, v):
    y = v(x)
    h = np.diff(x)
    b0, b4 = y[:-1], y[1:]
    b1 = b0 + h * v(x[:-1], 1) / 4
    b3 = b4 - h * v(x[1:], 1) / 4
    b2 = (16 * v((x[:-1] + x[1:]) / 2) - b0 - b4 - 4 * (b1 + b3)) / 6
    b = np.array([b0, b1, b2, b3, b4])
    assert b.min() > -1.0e-12 and b.max() < 1 + 1.0e-12
    return BPoly(b.clip(0, 1), x)


def compute(P, method, n, r, mesh=None, pilot=None):
    if mesh is not None:
        x = mesh
        X, U = pilot
    elif r:
        X, U = finite_volume(P, 128)[:2]
        x = redistribute(X, U, n, r)
    else:
        x = np.linspace(0, 1, n + 1)
    if method in ("FV4", "hybrid"):
        initial = np.interp(x, X, U) if r or mesh is not None else finite_volume(P, n)[1]
        u, F, it, res = high_order(P, x, initial)
        tail = len(x) - 1
        if method == "hybrid":
            while u.min() < -1.0e-15:
                first = np.flatnonzero(u < -1.0e-15)[0]
                tail = max(0, min(first - 2, tail - 1))
                u, F, steps, res = high_order(P, x, initial, tail)
                it += steps
                if tail == 0:
                    break
        v, minimum = profile(x, u, P[1])
        return (
            v,
            dict(
                variables=n + 1,
                iterations=it,
                end="residual",
                residual=res,
                tail=tail,
                min_node=u.min(),
                min_control=minimum,
            ),
            u,
            F,
        )
    v, info = solve(P, n, mesh=x, pilot=(X, U)) if r or mesh is not None else solve(P, n)
    return spline_profile(x, v), info, None, None
