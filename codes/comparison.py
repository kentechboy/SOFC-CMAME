"""Accuracy and elapsed time on identical transport problems. Single thread."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
from time import perf_counter_ns
import platform
import sys

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from threadpoolctl import threadpool_limits, threadpool_info

from benchmark import p, H, physical, reference, TREF, solve, designed
from depletion import source
from output_bounds import FLOWS
from volume4 import compute


def diagnostics(P, v, local=False, count=32):
    # Composite Gauss integration. Include both traces at each element boundary.
    t, w = np.polynomial.legendre.leggauss(8)
    h = np.diff(v.x) / count
    starts = (v.x[:-1, None] + h[:, None] * np.arange(count)).ravel()
    width = np.repeat(h, count)
    q = starts[:, None] + width[:, None] * (1 + t) / 2
    z = q.ravel()
    mass = source(P, z, v(z))[0].reshape(q.shape) @ w * width / 2
    total = np.r_[0.0, np.cumsum(mass)]
    pts = v.x[:-1, None] + np.diff(v.x)[:, None] * np.linspace(0.0, 1.0, count + 1)
    flux = v(pts) - P[1] * v(pts, 1)
    flux[:, -1] = v.c[-1] - 4 * P[1] * np.diff(v.c, axis=0)[-1] / np.diff(v.x)
    G = flux - 1 + total[np.arange(len(h))[:, None] * count + np.arange(count + 1)]
    net = total[-1] + v.c[-1, -1] - 1
    estimate = np.ptp(np.r_[0.0, G.ravel(), net])
    if local:
        # Include the adjacent trace on each side and exterior boundary values.
        both = np.column_stack((np.r_[0.0, G[:-1, -1]], G, np.r_[G[1:, 0], net]))
        return estimate, abs(net), np.ptp(both, axis=1)
    return estimate, abs(net)


def errors(ref, P, v, u, F):
    d = P[1]

    def error(points):
        y, flux = ref(points)
        val = v(points)
        return np.max(abs(val - y)), np.max(abs(val - d * v(points, 1) - flux))

    # A fixed grid plus both one-sided traces. Check by halving the sample spacing.
    x = v.x
    b = v.c[-1] - 4 * d * (v.c[-1] - v.c[-2]) / np.diff(x)
    y, J = ref(x)
    left = np.max(abs(b - J[1:]))
    eu, ej = error(x)
    result = {}
    for m in (16384, 32768):
        e1, e2 = error(np.linspace(0.0, 1.0, m + 1))
        result[f"u{m}"] = max(e1, eu)
        result[f"J{m}"] = max(e2, ej, left)
    if F is not None:
        result["node"] = max(abs(u - y))
        result["face"] = max(abs(F - ref(np.r_[0.0, (x[1:] + x[:-1]) / 2, 1.0])[1]))
    return result


def reference_chem(P, q):
    v, _ = solve(P, 128)
    initial = BSpline(v.t, (1 - v.c) * q / 100, 4)
    ref = reference(TREF, q / 100, 0.3, p, initial, [])[0]

    def values(x):
        y, dy = ref.sol(x) * 100 / q
        return y, y - P[1] * dy

    return values


def smooth_case():
    d, alpha = 0.05, 0.69
    A = 1 / (1 + 2 * d * (1 - np.exp(-2)))

    def values(x):
        u = A * (np.exp(-2 * x) + 2 * x * np.exp(-2))
        return u, u + 2 * d * A * (np.exp(-2 * x) - np.exp(-2))

    def K(x, u):
        return 2 * A * ((1 + 2 * d) * np.exp(-2 * x) - np.exp(-2)) / values(x)[0] ** alpha, 0.0

    return (alpha, d, K, 4 * d * A * np.exp(-2), 10.0), values


def evaluate(P, ref, method, n, r):
    v, info, u, F = compute(P, method, n, r)
    estimate, net = diagnostics(P, v)
    return dict(
        method=method,
        N=n,
        r=r,
        **info,
        **errors(ref, P, v, u, F),
        indicator=estimate,
        mass_error=net,
        hmin=min(np.diff(v.x)),
        hmax=max(np.diff(v.x)),
    )


def manufactured():
    P, ref = smooth_case()
    rows = [
        dict(alpha=0.69, d=0.05, front="none", **evaluate(P, ref, "FV4", n, 0))
        for n in (16, 32, 64, 128, 256)
    ]
    for alpha in (0.4, 0.69, 0.8):
        for d in (0.005, 0.05):
            for front in (0.217, 0.483, 0.821):
                P, exact = designed(alpha, d, front)
                nu = 2 / (1 - alpha)

                def values(x):
                    u = exact(x)
                    J = u + d * nu * np.maximum(front - x, 0.0) ** (nu - 1) / (
                        front**nu + d * nu * front ** (nu - 1)
                    )
                    return u, J

                for method in ("spline", "FV4"):
                    for r in (0, 0.25):
                        rows.extend(
                            dict(alpha=alpha, d=d, front=front, **evaluate(P, values, method, n, r))
                            for n in (32, 64, 128)
                        )
    pd.DataFrame(rows).to_csv(H / "comparison_exact.csv", index=False)


def benchmark():
    print(
        platform.system(),
        platform.machine(),
        sys.version.split()[0],
        [(z["internal_api"], z["version"], z["num_threads"]) for z in threadpool_info()],
    )
    rng = np.random.default_rng(1742)
    rows, times = [], []
    for q in FLOWS:
        P = physical(p, q, 0.30)
        ref = reference_chem(P, q)
        jobs = []
        for method in ("spline", "FV4", "hybrid"):
            for r in (0.25,) if method == "hybrid" else (0, 0.25, 0.5, 1.0):
                for n in (16, 32, 64, 128, 256, 512):
                    if n > 128 and (r or method == "spline" and n > 256):
                        continue
                    try:
                        result = evaluate(P, ref, method, n, r)
                    except ValueError as ex:
                        if str(ex) != "infeasible mesh":
                            raise
                        result = dict(method=method, r=r, N=n, end="infeasible")
                    rows.append(dict(flow=q, **result))
                    if result["end"] != "infeasible":
                        jobs.append((method, n, r))
        for rep in range(7):
            rng.shuffle(jobs)
            for method, n, r in jobs:
                t0 = perf_counter_ns()
                v = compute(P, method, n, r)[0]
                t1 = perf_counter_ns()
                diagnostics(P, v)
                t2 = perf_counter_ns()
                times.append(
                    dict(
                        flow=q,
                        method=method,
                        N=n,
                        r=r,
                        rep=rep,
                        solve_ms=(t1 - t0) / 1.0e6,
                        check_ms=(t2 - t1) / 1.0e6,
                        total_ms=(t2 - t0) / 1.0e6,
                    )
                )
        print(q, len(jobs), flush=True)
    pd.DataFrame(rows).to_csv(H / "comparison.csv", index=False)
    pd.DataFrame(times).to_csv(H / "comparison_times.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        manufactured()
        benchmark()
