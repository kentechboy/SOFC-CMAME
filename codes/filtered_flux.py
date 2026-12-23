"""Outward flux estimates using the downstream averages of the mass defect."""

from multiprocessing import Pool

from flint import arb, ctx
import numpy as np
import pandas as pd

from verify_coupled import HERE, ZERO, ONE, E, H, TOTAL, defect, profile_name, up


def average_ranges(panels, d):
    # Each panel carries the lower and upper rates, then bounds on their mean.
    low = high = ZERO
    ranges = []
    for width, slope, *_, f0, f1, m0, m1 in reversed(panels):
        a = low.min(low + width * (slope + f0)).lower()
        b = high.max(high + width * (slope + f1)).upper()
        ranges.append((a, b))
        low = (low + width * (slope + m0)).lower()
        high = (high + width * (slope + m1)).upper()
    Z = [(low, high)] * 3
    left = right = ZERO
    boxes = []
    for panel, (a, b) in zip(panels, reversed(ranges)):
        # Within a panel each average lies between its right endpoint and
        # a convex mixture of that endpoint with the panel range of G.
        box = []
        for i, (l, h) in enumerate(Z):
            r = (-panel[0] / d[i]).exp()
            lo = (r * l + (1 - r) * a).lower()
            hi = (r * h + (1 - r) * b).upper()
            Z[i] = lo, hi
            box.append((l.min(lo), h.max(hi)))
            left = left.min(box[-1][0])
            right = right.max(box[-1][1])
        boxes.append(box)
    return left.lower(), right.upper(), boxes, ranges


def verify(row, subdivisions=8192, counts=None):
    name, temp, flow, rn, rh, rw, n, power, oldS, oldB = row
    ratios = rn, rh, rw
    with np.load(HERE / "coupled_faces.npz") as data:
        x, p = data[profile_name(name, temp, flow, ratios, n, power)]
    S, panels, rate = defect(name, temp, flow, ratios, x, p, arb(".3"), subdivisions, counts=counts)
    if subdivisions == 8192 and counts is None:
        assert up(S) == oldS
    d = [arb(r) / 100 for r in (1, rn, rh)]
    a = arb(flow) / 100
    lam = arb(max(1, rn, rh))
    l, h, boxes, ranges = average_ranges(panels, d)
    spread = (h - l).upper().min(S)
    offset = (lam - 1) * spread
    result = maximum = minimum = total = ZERO
    plus = minus = ZERO
    for panel, z, (gl, gh) in zip(reversed(panels), reversed(boxes), ranges):
        width, _, lo, hi, h0, h1, w0, w1, f0, f1, _, _ = panel
        lower, upper = [], []
        for i in (1, 2):
            t = d[0] / d[i]
            cap = abs(lam * (1 - t)) * spread
            x0 = (1 - t) * (l - offset)
            x1 = (1 - t) * (h + offset)
            # r_i lies in Z_i - t Z_A - (1-t) [l-offset,h+offset].
            lower.append((t * z[0][1] - z[i][0] + x0.max(x1)).max(ZERO).min(cap).upper())
            upper.append((z[i][1] - t * z[0][0] - x0.min(x1)).max(ZERO).min(cap).upper())

        def lipschitz(dn, dh, top, hmin, tmin):
            delta_h = 3 * a * dh / 2
            delta_t = a * dn / 2 + delta_h
            return top * (-H * (delta_h + E * delta_t) / (hmin + E * tmin) - TOTAL * delta_t / tmin)

        top = rate(hi[0], (hi[1] + lower[0]).min(ONE), (hi[2] + lower[1]).min(ONE), h1, w0)
        bot = rate(lo[0], (lo[1] - upper[0]).max(ZERO), (lo[2] - upper[1]).max(ZERO), h0, w1)
        hmin = (3 * a * (1 - hi[2] - lower[1]) / 2 - h1).max(ZERO)
        tmin = a * (lo[0] + (1 - hi[1] - lower[0]).max(ZERO) / 2) + hmin + w0
        rise = width * (top - f0).min(lipschitz(*lower, top, hmin, tmin)).upper()
        drop = width * (f1 - bot).min(lipschitz(*upper, top, hmin, tmin)).upper()
        assert rise >= 0 and drop >= 0
        # Directed oscillations. Include interior pairs and the exterior zero.
        minimum = minimum.min(gl + plus)
        maximum = maximum.max(gh - minus)
        plus += rise
        minus += drop
        result = result.max(gh + plus - minimum).max(maximum - gl + minus)
        total += rise.max(drop)
    return [*row, up(spread), up(S + total), up(result)]


if __name__ == "__main__":
    ctx.prec = 96
    keys = "model temp flow rn rh rw n r S B".split()
    table = pd.read_csv(HERE / "verified_coupled.csv").query("n==512 and (rn!=1 or rh!=1)")
    with Pool(4) as pool:
        rows = list(table[keys].itertuples(index=False, name=None))
        vals = pool.map(verify, rows)
        fine = pool.starmap(verify, [(row, 16384) for row in rows])
    df = pd.DataFrame(vals, columns=keys + ["filtered_S", "integral_B", "directed_B"])
    df["fine_B"] = [v[-1] for v in fine]
    assert (df.directed_B <= df.integral_B).all() and (df.integral_B <= df.B).all()
    df.to_csv(HERE / "filtered_flux.csv", index=False)
    print(
        df.groupby(["r", "rn", "rh"])[["B", "integral_B", "directed_B", "fine_B"]].agg(
            lambda a: (a <= 1e6).sum()
        )
    )
    print(
        df.groupby("r")[["B", "integral_B", "directed_B", "fine_B"]].agg(lambda a: (a <= 1e6).sum())
    )
