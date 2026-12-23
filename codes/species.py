"""Species balances and voltage transfer across temperatures."""

import numpy as np
import pandas as pd
from scipy.integrate import solve_bvp
from threadpoolctl import threadpool_limits

from output_bounds import PARAMS, HERE, FLOWS, GRID
from cell_precracking_r16 import TREF, R, F, CURRENT_SCALE, EA_CR
from depletion import barrier

D = 0.01
EPS = 750 / 101325
RULES = {m: np.polynomial.legendre.leggauss(m) for m in (6, 12)}


def coupled(p, counter, Q, j, temp, rh, rw, prior=None, tight=False):
    a, tf = Q / 100, temp + 273.15
    c = (j + np.exp(p[12])) / CURRENT_SCALE
    dh, dw = D * rh, D * rw

    def water(x, d=dw):
        return c * (x + d - d * np.exp((x - 1) / d))

    def activity(T):
        return np.exp(p[7] + EA_CR / R * (1 / TREF - 1 / T))

    # Normalized NH3 rate, normalized NH3 flux, dimensional-scale H2 rate.
    def rhs(x, y, jac=False):
        u, J, h = y
        chi = a * (1 - u)
        total = a * u + 0.5 * chi + h + water(x)
        pos = np.maximum(u, 0.0)
        power = eps**0.69 * np.expm1(0.69 * np.log1p(pos / eps)) + 0.69 * eps ** (
            -0.31
        ) * np.minimum(u, 0.0)
        k = (
            activity(tf - p[11] * chi)
            * a ** (-0.31)
            * (np.maximum(h, 0.0) + EPS * total) ** (-0.39)
            * total ** (-0.30)
        )
        if jac:
            T = tf - p[11] * chi
            den = np.maximum(h, 0.0) + EPS * total
            lu = a * (p[11] * EA_CR / (R * T**2) - 0.195 * EPS / den - 0.15 / total)
            lh = -0.39 * ((h > 0) + EPS) / den - 0.30 / total
            M = np.zeros((3, 3, len(x)))
            M[0, 0], M[0, 1] = 1 / D, -1 / D
            M[1, 0] = -k * (0.69 * (pos + eps) ** (-0.31) + lu * power)
            M[1, 2] = -k * lh * power
            M[2, 1], M[2, 2] = 1.5 * a / dh, 1 / dh
            return M
        return np.vstack(((u - J) / D, -k * power, (h - 1.5 * a * (1 - J) + c * x) / dh))

    def ends(l, r):
        return np.array([l[1] - 1.0, r[0] - r[1], r[2] - 1.5 * a * (1 - r[1]) + c])

    if prior is None:
        x = np.linspace(0, 1, 201)
        g = activity(tf) / a
        u = np.exp(-g * x) / (1 + D * g)
        y = np.vstack((u, (1 + D * g) * u, 1.5 * a * (1 - u) - water(x, D)))
    else:
        x, y = prior.x, prior.y
    for eps, tol in [(1.0e-14, 1.0e-8)] if tight else [(1.0e-8, 1.0e-5), (1.0e-12, 1.0e-6)]:
        sol = solve_bvp(
            rhs,
            ends,
            x,
            y,
            fun_jac=lambda t, v: rhs(t, v, True),
            tol=tol,
            bc_tol=1e-10,
            max_nodes=30000,
        )
        if not sol.success:
            raise RuntimeError((Q, j, temp, rh, rw, sol.message))
        x, y = sol.x, sol.y
    t, w = RULES[12 if tight else 6]
    z = (x[:-1, None] + np.diff(x)[:, None] * (1 + t) / 2).ravel()
    w = (np.diff(x)[:, None] * w / 2).ravel()
    u, J, h = sol.sol(z)
    chi = a * (1 - u)
    total = a * u + 0.5 * chi + h + water(z)
    yh, yw = h / total, water(z) / total
    T = tf - p[11] * (w @ chi)
    inv = (1 / T - 1 / TREF) * 1.0e5 / R
    j0 = np.exp(p[0] - p[1] * inv + p[8])
    resistance = np.exp(p[2] + p[3] * inv)
    loss = j / (np.exp(p[6]) * (T / TREF) ** 0.75)
    assert min(h.min(), w @ yh - loss) > 0 and u.min() >= -1.0e-9 and u.max() <= 1.0
    if counter:
        psi = np.log((w @ yh - loss) / (w @ yw + loss))
    else:
        psi = w @ np.log(yh / yw) + np.log1p(-loss / (w @ yh))
    V = (
        1.253
        - 0.00024516 * T
        + R * T / (2 * F) * (psi + 0.5 * np.log(0.21) - 2 * np.arcsinh(j / (2 * j0)))
        - p[4]
        - p[9]
        - (p[5] + p[10]) * (T - TREF) / 100
        - j * resistance
    )
    cap = 2.5 * a + c
    k = activity(tf - p[11] * a) * a ** (-0.31) * (1.5 * a + EPS * cap) ** (-0.39) * cap ** (-0.30)
    v = sol.sol(np.linspace(0, 1, 4001))
    return (
        sol,
        dict(
            V=V,
            nodes=len(x),
            outlet=y[0, -1],
            length=barrier(0.69, D, k, 0.845),
            min_u=u.min(),
            min_h=h.min(),
            min_head=w @ yh - loss,
            residual=max(sol.rms_residuals),
            integral=abs(y[0, -1] - 1 - w @ rhs(z, np.vstack((u, J, h)))[1]),
            hydrogen_gap=max(abs(h - 1.5 * chi + water(z, D))),
            water_mean=w @ yw,
            mean_ammonia=w @ u,
        ),
        v,
    )


def run():
    rows = []
    for name in PARAMS:
        p = PARAMS[name]["selected"]["parameters"]
        for temp in (800, 700):
            for q in FLOWS:
                for idx, j in enumerate(GRID):
                    # Use the full current grid at 700 C and three loads for the stress test.
                    stress = idx in (0, 60, 100)
                    if not stress and temp == 800:
                        continue
                    cases = [(1, 1)]
                    if stress:
                        cases += [(0.5, 1), (2, 1), (1, 0.5), (1, 2), (0.5, 2), (2, 0.5)]
                    base = None
                    for rh, rw in cases:
                        args = (p, name == "countertransport", q, j, temp, rh, rw)
                        solution, first, raw = coupled(*args, base)
                        if base is None:
                            base = solution
                        _, final, refined = coupled(*args, solution, True)
                        rows.append(
                            dict(
                                model=name,
                                temp=temp,
                                flow=q,
                                index=idx,
                                j=j,
                                rh=rh,
                                rw=rw,
                                gap_V=abs(final["V"] - first["V"]),
                                gap_u=max(abs(raw[0] - refined[0])),
                                gap_J=max(abs(raw[1] - refined[1])),
                                **final,
                            )
                        )
                print(name, temp, q, len(rows), flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(HERE / "species.csv", index=False)
    print(frame[["gap_V", "gap_u", "gap_J", "integral", "residual"]].max())


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
