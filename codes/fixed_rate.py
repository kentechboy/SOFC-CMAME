"""Fixed monotone rates in Proposition 5. Work in errors relative to J and U."""

from pathlib import Path
import csv

import numpy as np
from scipy.special import exp1
from scipy.optimize import brentq
from scipy.integrate import quad
from numpy.polynomial.legendre import leggauss

x0, xf, w, h, kappa = 0.2, 0.8, 0.02, 1.0e-3, 4.0e-4
d = (0.01, 0.2)


def bump_average(x, di):
    t = 2 * np.pi * di / w
    return (
        np.exp((x - 0.21) / di)
        * (1 - np.exp(-w / di))
        * t
        * t
        / (2 * (1 + t * t))
        * (np.exp(-0.05 / di) - 0.5)
    )


def check(gamma):
    nu = 2 * gamma / (1 - gamma)
    power = max(2, int(np.ceil(nu + 1)))
    # J=(1-x/xf)^power until the front. All trial perturbations are supported
    # before .28, where p stays positive and at least J/2. The cutoff is one.
    assert -bump_average(x0 - h, d[0]) > kappa / d[0] and bump_average(x0 - h, d[1]) > 0
    assert power / xf * (1 - 0.28 / xf) ** (power - 1) > kappa + np.pi * h * h / w
    assert (1 - 0.28 / xf) ** power > 2 * h * h

    def psi(t):
        return (t / h) ** nu if gamma else 1 / np.log(np.e * h / t)

    def primitive(t, j):
        # Integral of s^j psi(s) on [0,t].
        if gamma:
            return t ** (j + 1) * (t / h) ** nu / (nu + j + 1)
        with np.errstate(divide="ignore"):
            return (np.e * h) ** (j + 1) * exp1((j + 1) * np.log(np.e * h / np.asarray(t)))

    def mass(a):
        return 2 * (primitive(a, 1) - primitive(a, 2) / a)

    def pulse(t, a):
        return (primitive(a, 0) - primitive(t, 0)) - (primitive(a, 1) - primitive(t, 1)) / a

    nodes, weights = leggauss(56)
    t = ((nodes + 1) / 2) ** 6
    wt = weights * 3 * ((nodes + 1) / 2) ** 5

    def field_error(y, di, a):
        # y=x-x0. Avoid cancellation in T_d(p-J). The weight is exponential.
        if a == 0:
            return 0.0
        v = mass(a) * bump_average(x0 + y, di)

        def piece(l, r, sign):
            u = l + (r - l) * t
            return (r - l) * np.dot(wt, pulse(u, a) * np.exp((y - sign * u) / di)) / di

        if y < 0:
            v += kappa * piece(0, min(-y, a), -1)
        if y < a:
            v += kappa * piece(max(y, 0), a, 1)
        return v

    def rate_change(y, shift):
        # The fixed law receives position and signed change of one field only.
        sign = -1 if y < 0 else 1
        di = d[int(y >= 0)]
        if sign * shift <= 0:
            return 0.0
        if sign * shift >= sign * field_error(y, di, h):
            z = h
        else:
            z = brentq(
                lambda u: sign * (field_error(y, di, u) - shift), 0, h, xtol=1.0e-25, rtol=2.0e-14
            )
        return sign * kappa * psi(abs(y)) * max(1 - abs(y) / z, 0.0)

    rows = []
    for i in range(7):
        a = 1.0e-4 * 2 ** (-i)
        b = mass(a)

        # Independent adaptive quadrature for the input of the inverse map.
        def signal(y, di):
            def integrate(l, r):
                if l >= r:
                    return 0.0
                return quad(
                    lambda u: pulse(abs(u) * a, a) / b * a * np.exp((y - u * a) / di),
                    l,
                    r,
                    epsabs=1e-13,
                    epsrel=1e-12,
                )[0]

            return b * (
                bump_average(x0 + y, di)
                + kappa / di * (integrate(max(-1.0, y / a), 0) + integrate(max(y / a, 0), 1))
            )

        changes = []
        for sign, di in [(-1, d[0]), (1, d[1])]:
            z = [rate_change(y, signal(y, di)) for y in sign * a * t]
            changes.append(a * np.dot(wt, z))
            assert rate_change(sign * 2 * a, signal(sign * 2 * a, di)) == 0
        peak = kappa * pulse(0.0, a)
        assert peak > b and abs(peak + changes[0]) < 1.0e-8 * b
        # G extrema follow from the two lobes of g. The independently
        # integrated pulse must cancel before either lobe, to roundoff.
        rem = sum(changes)
        assert abs(rem) < 1.0e-8 * b
        S = (rem + b) - (rem - 0.5 * b)
        rows.append(
            [gamma, power, a, b, S, peak, peak / S, abs(rem) / S, abs(peak + changes[0]) / S]
        )
    slope = np.polyfit(np.log([r[4] for r in rows]), np.log([r[5] for r in rows]), 1)[0]
    if gamma:
        assert abs(slope - (1 + gamma) / 2) < 1.0e-11
    print("gamma, slope, ratios", gamma, slope, rows[0][6], rows[-1][6])
    return rows


if __name__ == "__main__":
    with (Path(__file__).resolve().parents[1] / "data" / "numerical" / "fixed_rate.csv").open(
        "w", newline=""
    ) as stream:
        out = csv.writer(stream)
        out.writerow(
            "gamma power a b S flux_error error_over_S end_defect_over_S center_defect_over_S".split()
        )
        for gamma in [0.0, 0.2, 0.5, 0.69]:
            out.writerows(check(gamma))
