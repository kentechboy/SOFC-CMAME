"""Check Proposition on flux exponents by quadrature and residual reconstruction."""

import csv
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq


def check(m, gamma):
    a, b = 0.001 / m, 0.001 * m ** (-2 / (1 - gamma))
    x = np.array([0.0, a / 2, a, a + 0.003, a + 0.027, a + 0.03, 1.0])
    q = np.array([0.0, m, 0.5, 0.5, 0.5, 0.5, 0.5])
    g = np.array([0.0, 0.0, 0.0, -1.0, -1.0, 0.0, 0.0])

    def val(v, t):
        i = min(len(x) - 2, x.searchsorted(t, side="right") - 1)
        u = (t - x[i]) / (x[i + 1] - x[i])
        return v[i] + (v[i + 1] - v[i]) * u * u * (3 - 2 * u)

    def err(t, d):
        # Integrate P/b directly to avoid subtracting nearly equal fields.
        return quad(
            lambda r: np.exp((t - r) / d) * (val(q, r) + val(g, r)) / d,
            t,
            1.0,
            points=x[x > t],
            epsabs=1e-12,
        )[0] + 0.5 * np.exp((t - 1) / d)

    nodes, weights = np.polynomial.legendre.leggauss(8)
    prim, signs = [0.0], []
    for i, (l, r) in enumerate(zip(x, x[1:])):
        change = 0.0
        for u, w in zip((nodes + 1) / 2, weights / 2):
            t = l + (r - l) * u
            if t < a:
                e1, e2 = err(t, 0.01), err(t, 0.2)
                signs.append((e1, e2))
                dq = 6 * u * (1 - u) * (q[i + 1] - q[i]) / (r - l)

                # Excess rate over 0.4, in coordinates (z-U)/b, scaled by b.
                def rate(z1, z2):
                    return max(dq, 0) * np.clip((e1 - z1) / e1, 0, 1) + max(-dq, 0) * np.clip(
                        z2 / e2, 0, 1
                    )

                change += (r - l) * w * (rate(e1, e2) - rate(0.0, 0.0))
        prim.append(prim[-1] + change)
    G = q + g + prim
    assert np.max(abs(G - g)) < 1e-11
    max1, min2 = max(t[0] for t in signs), min(t[1] for t in signs)
    assert max1 < -0.06 and min2 > 0.35
    return [gamma, m, b * np.ptp(G), b * max(abs(q + g)), max1, min2, abs(b * G[-1])]


def scalar(n):
    h, p = 1 / n, 4

    def balance(b):
        inlet = quad(
            lambda z: np.sqrt(1 - b + b * z**p / (1 + p)), 0.0, 1.0, epsabs=1e-13, epsrel=1e-13
        )[0]
        return 4 * (h * inlet + (1 - h) * np.sqrt(1 - b)) - b

    b = brentq(balance, 0.5, 1, xtol=1.0e-15)
    assert abs(balance(b)) < 1.0e-12
    return 1 - 8 * h / b


if __name__ == "__main__":
    with (Path(__file__).resolve().parents[1] / "data" / "numerical" / "sharpness.csv").open(
        "w", newline=""
    ) as out:
        w = csv.writer(out)
        w.writerow(
            [
                "gamma",
                "m",
                "S",
                "flux_error",
                "sample_max_e1_over_S",
                "sample_min_e2_over_S",
                "balance_error",
            ]
        )
        for gamma in [0.0, 0.5, 0.69]:
            rows = [check(2**i, gamma) for i in range(1, 6)]
            w.writerows(rows)
            slope = np.polyfit(np.log([r[2] for r in rows]), np.log([r[3] for r in rows]), 1)[0]
            assert abs(slope - (1 + gamma) / 2) < 1.0e-12
            print("gamma, flux slope", gamma, slope)
    for n in [128, 1024, 8192]:
        print("scalar N, lower bound on both ratios", n, scalar(n))
