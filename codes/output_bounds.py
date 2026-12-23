"""Feed intervals from reconstructed profiles in floating point without directed rounding."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from depletion import physical, solve, finite_volume, source, barrier
from cell_precracking_r16 import TREF, R, F, CURRENT_SCALE
from crossings import FLOWS, GRID, margins

from profiles import NUMERICAL, profiles

HERE = NUMERICAL
PARAMS = profiles()


def panel_data(profile, d, n, method, m):
    """Return the left and right values of v and bounds on v - delta v'."""
    x = np.linspace(0.0, 1.0, n * m + 1)
    h = 1 / (n * m)
    if method == "linear":
        nodes, u = profile
        y = np.interp(x, nodes, u)
        shift = np.repeat(-d * n * np.diff(u), m)
        lo = np.minimum(y[1:], y[:-1]) + shift
        hi = np.maximum(y[1:], y[:-1]) + shift
    else:
        v = profile
        assert (np.diff(v.c) <= 0).all()
        y = v(x)
        dy = v(x, 1)
        flux, slope = y - d * dy, dy - d * v(x, 2)
        mid = x[:-1] + h / 2
        fm = v(mid) - d * v(mid, 1)
        b0, b4 = flux[:-1], flux[1:]
        b1, b3 = b0 + h * slope[:-1] / 4, b4 - h * slope[1:] / 4
        b2 = (16 * fm - b0 - b4 - 4 * (b1 + b3)) / 6
        controls = np.array([b0, b1, b2, b3, b4])
        lo, hi = controls.min(axis=0), controls.max(axis=0)
    assert y.min() >= 0 and y.max() <= 1
    return x, y, lo, hi


def defect(problem, x, y, lo, hi):
    h = 1 / (len(x) - 1)
    f_lo = source(problem, x[:-1], np.minimum(y[1:], y[:-1]))[0]
    f_hi = source(problem, x[1:], np.maximum(y[1:], y[:-1]))[0]
    assert np.all(f_lo <= f_hi + 1e-12)
    lower = h * np.r_[0.0, np.cumsum(f_lo)]
    upper = h * np.r_[0.0, np.cumsum(f_hi)]
    g_min = min(0.0, (lo - 1 + lower[:-1]).min(), y[-1] - 1 + lower[-1])
    g_max = max(0.0, (hi - 1 + upper[1:]).max(), y[-1] - 1 + upper[-1])
    return g_max - g_min


def terminal(p, q, j, counter, x, y, error, length):
    """Interval extension of temperature, composition and voltage."""
    a = q / 100
    d = 0.01
    z = (j + np.exp(p[12])) / CURRENT_SCALE * (x + d - d * np.exp((x - 1) / d))
    u_lo = np.maximum(0.0, np.minimum(y[1:], y[:-1]) - error)
    u_hi = np.minimum(1.0, np.maximum(y[1:], y[:-1]) + error)
    u_hi[x[:-1] >= length] = 0.0
    assert np.all(u_lo <= u_hi)
    xl, xh = a * (1 - u_hi), a * (1 - u_lo)
    hl, hh = (1.5 * xl - z[1:]) / (a + xl), (1.5 * xh - z[:-1]) / (a + xh)
    wl, wh = z[:-1] / (a + xh), z[1:] / (a + xl)
    T = TREF - p[11] * np.array([xh.mean(), xl.mean()])
    inv = (1 / T - 1 / TREF) * 1e5 / R
    j0 = np.exp(p[0] - p[1] * inv + p[8])
    resistance = np.exp(p[2] + p[3] * inv)
    loss = j / (np.exp(p[6]) * (T / TREF) ** 0.75)
    assert min(hl.min(), wl.min(), hl.mean() - loss[0]) > 0
    if counter:
        psi = np.log(
            [
                (hl.mean() - loss[0]) / (wh.mean() + loss[0]),
                (hh.mean() - loss[1]) / (wl.mean() + loss[1]),
            ]
        )
    else:
        psi = np.array([np.log(hl / wh).mean(), np.log(hh / wl).mean()])
        psi += np.log1p(-loss / np.array([hl.mean(), hh.mean()]))
    base = 1.253 - 0.00024516 * T - p[4] - p[9] - (p[5] + p[10]) * (T - TREF) / 100
    combined = psi + 0.5 * np.log(0.21) - 2 * np.arcsinh(j / (2 * j0))
    products = np.outer(T, combined) * R / (2 * F)
    return (
        base.min() + products.min() - j * resistance.max(),
        base.max() + products.max() - j * resistance.min(),
    )


def group(name, j, n, method):
    p = PARAMS[name]["selected"]["parameters"]
    rows = []
    for q in FLOWS:
        prob = physical(p, q, j)
        a, d, _, k, _ = prob
        length = barrier(a, d, k, (1 + a) / 2)
        profile = solve(prob, n)[0] if method == "quartic" else finite_volume(prob, n)[:2]
        for panels in (1024, 4096):
            x, y, lo, hi = panel_data(profile, d, n, method, panels // n)
            err = defect(prob, x, y, lo, hi)
            for use_length in (False, True):
                low, high = terminal(
                    p, q, j, name == "countertransport", x, y, err, length if use_length else 1.0
                )
                rows.append(
                    dict(
                        model=name,
                        j=j,
                        method=method,
                        n=n,
                        panels=panels,
                        support=use_length,
                        flow=q,
                        defect=err,
                        low=low,
                        high=high,
                    )
                )
    for i in range(4):
        subset = rows[i::4]
        for eta in [0.95, 0.99]:
            lower, upper, choice = margins(
                [r["low"] for r in subset], [r["high"] for r in subset], eta
            )
            tag = str(int(100 * eta))
            for k, row in enumerate(subset):
                row["lower" + tag] = lower[k]
                row["upper" + tag] = upper[k]
                row["choice" + tag] = FLOWS[choice] if choice is not None else np.nan
    return rows


if __name__ == "__main__":
    rows = []
    with threadpool_limits(limits=1):
        for name in PARAMS:
            for method, n in [("quartic", 64), ("linear", 128), ("linear", 256)]:
                for j in GRID:
                    rows.extend(group(name, j, n, method))
                print(name, method, n, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "output_bounds.csv", index=False)
    for key, g in df.groupby(["method", "n", "panels", "support", "model"]):
        print(
            key,
            "largest width (mV)",
            1000 * (g.high - g.low).max(),
            "resolved",
            g[["choice95", "choice99"]].count().values // len(FLOWS),
        )
