"""Steady fractional sinks. The unknown u is the fraction of inlet fuel left."""

import numpy as np
from scipy.optimize import brentq
from scipy.linalg import solve_banded
from scipy.interpolate import BSpline
from numpy.polynomial.legendre import leggauss

from cell_precracking_r16 import R, EA_CR, TREF, CURRENT_SCALE


def barrier(alpha, delta, k, m):
    beta = 1 - alpha
    C = 4 * delta * m * k

    def D(y):
        return 2 * k * y ** (alpha + beta / 2) / (y ** (beta / 2) + np.sqrt(y**beta + C))

    y0 = brentq(lambda u: u + delta * D(u) - 1, 0.0, 1.0)
    v = y0 ** (beta / 2)
    return (v * v + v * np.sqrt(v * v + C) + C * np.arcsinh(v / np.sqrt(C))) / (2 * k * beta)


def physical(p, Q, j, delta=0.01, temperature=TREF):
    a = Q / 100
    J = (j + np.exp(p[12])) / CURRENT_SCALE
    eps = 750 / 101325

    def oxidation(x):
        return J * (x + delta - delta * np.exp((x - 1) / delta))

    def K(x, u):
        q = a * (1 - u)
        h = 1.5 * q - oxidation(x)
        den = np.maximum(h, 0.0) + eps * (a + q)
        T = temperature - p[11] * q
        k = (
            np.exp(p[7] + EA_CR / R * (1 / TREF - 1 / T))
            * a ** (-0.31)
            * den ** (-0.39)
            * (a + q) ** (-0.30)
        )
        return k, k * a * (
            p[11] * EA_CR / R / T**2 + 0.39 * (1.5 * (h > 0) + eps) / den + 0.30 / (a + q)
        )

    kmin = (
        np.exp(p[7] + EA_CR / R * (1 / TREF - 1 / (temperature - p[11] * a)))
        / a
        * (1.5 + 2 * eps) ** (-0.39)
        * 2 ** (-0.30)
    )
    kmax = np.exp(p[7] + EA_CR / R * (1 / TREF - 1 / temperature)) / a * eps ** (-0.39)
    return 0.69, delta, K, kmin, kmax


def designed(alpha, delta, front):
    if front is None:
        c = 0.55 / (1 + 2 * delta)

        def exact(x):
            return 1 + c * (x * x - 2 * x - 2 * delta)

        def K(x, u):
            return 2 * c * (delta + 1 - x) / exact(x) ** alpha, 0.0

        return (alpha, delta, K, 2 * c * delta, 2 * c * (1 + delta) / 0.45**alpha), exact
    p = 2 / (1 - alpha)
    A = 1 / (front**p + delta * p * front ** (p - 1))

    def exact(x):
        return A * np.maximum(front - x, 0.0) ** p

    def K(x, u):
        return A ** (1 - alpha) * p * (delta * (p - 1) + np.maximum(front - x, 0.0)), 0.0

    return (alpha, delta, K, float(K(1.0, 0.0)[0]), float(K(0.0, 0.0)[0])), exact


def source(problem, x, u):
    alpha, _, K, *_ = problem
    k, dk = K(x, u)
    y = np.maximum(u, 0.0)
    return k * y**alpha, dk * y**alpha + alpha * k * np.maximum(y, 1e-14) ** (alpha - 1)


def finite_volume(problem, N):
    """Exponentially fitted face flux; nonlinear tridiagonal Newton in u**alpha."""
    alpha, d, K, *_ = problem
    x = np.linspace(0.0, 1.0, N + 1)
    w = np.full(N + 1, 1.0 / N)
    w[[0, -1]] *= 0.5
    left = 1 / (-np.expm1(-1 / (N * d)))
    right = left - 1
    diag = np.full(N + 1, left + right)
    diag[[0, -1]] = left
    if N > 128:
        xc, uc, _, coarse_steps = finite_volume(problem, N // 2)
        z = np.interp(x, xc, uc) ** alpha
    else:
        z = np.ones(N + 1)
        coarse_steps = 0
    for iteration in range(100):
        u = z ** (1 / alpha)
        du = z ** (1 / alpha - 1) / alpha
        k, dk = K(x, u)
        flux = np.r_[1.0, left * u[:-1] - right * u[1:], u[-1]]
        residual = np.diff(flux) + w * k * z
        if abs(residual).sum() < 1e-10:
            return x, u, flux, iteration + coarse_steps
        bands = np.array(
            [
                np.r_[0.0, -right * du[1:]],
                diag * du + w * (k + z * dk * du),
                np.r_[-left * du[:-1], 0.0],
            ]
        )
        dz = solve_banded((1, 1), bands, -residual)
        z = np.clip(z + dz, 0.0, 1.0)
    raise RuntimeError("FV Newton did not converge")


def basis(N, p, order, mesh=None):
    grid = np.linspace(0, 1, N + 1) if mesh is None else mesh
    knots = np.r_[np.zeros(p), grid, np.ones(p)]
    b = BSpline(knots, np.eye(N + p), p)
    x = np.array([knots[i + 1 : i + p + 1].mean() for i in range(1, N + p - 1)])
    t, w = leggauss(order)
    if mesh is not None:
        h = np.diff(grid)[:, None]
        return b, x, (grid[:-1, None] + 0.5 * h * (1 + t)).ravel(), (0.5 * h * w).ravel()
    return b, x, ((np.arange(N)[:, None] + 0.5 * (1 + t)) / N).ravel(), np.tile(0.5 * w / N, N)


def solve(problem, N, reduce=True, p=4, order=16, mesh=None, pilot=None):
    alpha, d, K, lo, hi = problem
    ell = barrier(alpha, d, lo, (1 + alpha) / 2)
    b, x, t, w = basis(N, p, order, mesh)
    size = N + p
    m = size
    if reduce and ell < 1:
        # Only coefficients with full support downstream of the bound are zeroed.
        i = np.searchsorted(b.t[:size], ell)
        if i <= size - 2:
            m = int(i)
    k = p * d * N if mesh is None else p * d / mesh[1]
    b0 = np.zeros(size)
    b0[0] = 1 / (1 + k)
    bt = b(t)

    def F(c):
        return c[-1] - 1 + w @ source(problem, t, bt @ c)[0]

    if F(b0) > 0:
        raise ValueError("infeasible mesh")
    releases = 0
    while m < size:
        cap = np.ones(size)
        cap[m:] = 0.0
        if F(cap) >= 0:
            break
        m += 1
        releases += 1
        if m == size - 1:
            m = size
    M = np.eye(size)[:, 1 : m if m < size else size - 1]
    M[0, 0] = k / (1 + k)
    if m == size:
        M[-1, -1] = 1
    # Avoid evaluating reaction derivatives on the inactive region.
    active = b(x)[:, :m].sum(axis=1) > 0
    x = x[active]
    active = bt[:, :m].sum(axis=1) > 0
    t, w, bt = t[active], w[active], bt[active]
    L = -d * b(x, 2) + b(x, 1)
    scales = np.maximum(np.linalg.norm(L, axis=1), 1.0)
    B = b(x)
    LT = L @ M
    BT = B @ M
    GT = bt @ M

    def obj(z):
        c = b0 + M @ z
        res = (L @ c + source(problem, x, B @ c)[0]) / scales
        return 0.5 * res @ res

    def con(z):
        c = b0 + M @ z
        return c[-1] - 1 + w @ source(problem, t, bt @ c)[0]

    def jac(z):
        return M[-1] + (w * source(problem, t, bt @ (b0 + M @ z))[1]) @ GT

    xf, uf = finite_volume(problem, N)[:2] if pilot is None else pilot
    greville = np.array([b.t[i + 1 : i + p + 1].mean() for i in range(size)])
    z0 = np.interp(greville[1 : 1 + M.shape[1]], xf, uf)

    def project(z):
        value = con(z)
        if abs(value) < 2e-13:
            return z
        other = np.zeros_like(z) if value > 0 else np.ones_like(z)
        step = brentq(lambda s: con(z + s * (other - z)), 0.0, 1.0, xtol=1e-15)
        return z + step * (other - z)

    z = project(z0)
    updates = 0
    for _ in range(60):
        c = b0 + M @ z
        s, g = source(problem, x, B @ c)
        r = (L @ c + s) / scales
        D = (LT + g[:, None] * BT) / scales[:, None]
        j = jac(z)
        target = D @ z - r
        rhs = j @ z - con(z)
        k0 = len(z)
        while True:
            A = D[:, :k0]
            h = j[:k0]
            block = np.block([[A.T @ A, h[:, None]], [h[None, :], np.zeros((1, 1))]])
            sol = np.linalg.solve(block, np.r_[A.T @ target, rhs])[:-1]
            if min(sol) >= -1e-15 or k0 == 1:
                break
            k0 -= 1
        candidate = np.zeros_like(z)
        candidate[:k0] = sol.clip(0, 1)
        update = project(candidate) - z
        if np.max(abs(update)) < 1e-10:
            break
        for step in 2.0 ** (-np.arange(12)):
            trial = project(z + step * update)
            if obj(trial) < 0.5 * r @ r:
                z = trial
                updates += 1
                break
        else:
            break
    c = b0 + M @ z
    return BSpline(b.t, c, p), dict(
        variables=len(z),
        iterations=updates,
        releases=releases,
        reduced=m < size,
        bound=ell,
        balance=abs(con(z)),
        max_rise=max(0.0, np.diff(c).max()),
        step=np.max(abs(update)),
        end=("small" if np.max(abs(update)) < 1e-10 else "limit" if updates == 60 else "descent"),
    )


def errors(problem, spline, N, exact, order=64):
    _, d, *_ = problem
    z, w = leggauss(order)
    x = ((np.arange(N)[:, None] + 0.5 * (1 + z)) / N).ravel()
    w = np.tile(0.5 * w / N, N)
    u = spline(x)
    s = source(problem, x, u)[0]
    rw = w * (-d * spline(x, 2) + spline(x, 1) + s)
    b0 = spline(0.0) - d * spline(0.0, 1) - 1
    b1 = spline(1.0, 1)
    # Recurrence for the signed downstream convolution, including both endpoints.
    y = np.r_[0.0, x, 1.0]
    tail = np.zeros_like(y)
    tail[-1] = d * b1
    wt = np.r_[0.0, rw, 0.0]
    for i in range(len(y) - 2, -1, -1):
        tail[i] = np.exp((y[i] - y[i + 1]) / d) * (wt[i + 1] + tail[i + 1])
    v = b0 + np.cumsum(wt) + tail
    estimate = np.ptp(np.r_[0.0, v])
    lower = spline(y) - v + min(0.0, v.min())
    upper = np.maximum(0.0, spline(y) - v + max(0.0, v.max()))
    alpha, _, _, kmin, kmax = problem
    beta = 1 - alpha
    C = 2 * d * (1 + alpha) * kmin
    t = upper ** (beta / 2)
    length = (t * t + t * np.sqrt(t * t + C) + C * np.arcsinh(t / np.sqrt(C))) / (2 * kmin * beta)
    left = max(y[lower > 0], default=0.0)
    right = min(barrier(alpha, d, kmin, (1 + alpha) / 2), np.min(y + length))
    # Positive comparison with a solution-dependent lower bound on the secant.
    # Between quadrature nodes Ld=0, and each node carries a lumped reaction.
    plain_left, plain_right = left, right
    v0 = spline(y)
    radius = np.maximum(v0 - lower, upper - v0)
    face = 1 / (-np.expm1(-np.diff(y) / d))
    ab = np.array(
        [np.r_[0.0, 1 - face], np.r_[face, 1.0] + np.r_[0.0, face - 1], np.r_[-face, 0.0]]
    )
    rhs = np.r_[abs(b0), np.abs(rw), d * abs(b1)]
    for _ in range(8):
        # A floor on the upper majorant only weakens the secant lower bound.
        rho = np.clip(u + radius[1:-1], 1.0e-15, 1.0)
        m = alpha * problem[2](x, np.zeros_like(u))[0] * rho ** (alpha - 1)
        system = ab.copy()
        system[1, 1:-1] += w * m
        radius = np.minimum(radius, solve_banded((1, 1), system, rhs))
    left = max(left, max(y[v0 > radius], default=0.0))
    t = (v0 + radius) ** (beta / 2)
    length = (t * t + t * np.sqrt(t * t + C) + C * np.arcsinh(t / np.sqrt(C))) / (2 * kmin * beta)
    right = min(right, np.min(y + length))
    e = spline(y) - exact(y)
    return dict(
        point_gap=np.max(abs(e) - radius),
        left=left,
        right=right,
        plain_left=plain_left,
        plain_right=plain_right,
        tight=radius.max(),
        sup=np.max(abs(e)),
        l2=np.sqrt(w @ (e[1:-1] ** 2)),
        estimate=estimate,
        absolute=abs(b0) + d * abs(b1) + np.abs(rw).sum(),
        inventory=abs(spline(1.0) - 1 + w @ s),
        local=np.max(abs(rw.reshape(N, order).sum(axis=1))),
    )
