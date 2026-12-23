"""Test the sensitivity floor of the local analytic estimate on the 20 hard profiles."""

from multiprocessing import Pool

import numpy as np
import pandas as pd
from flint import ctx, arb

from companion import KEYS, check, distribute
from verify_coupled import HERE, ZERO, E, H, TOTAL, defect, profile_name, up
from filtered_flux import average_ranges, verify


def diagnose(row):
    ctx.prec = 96
    name, temp, flow, rn, rh, rw, n, power, oldS, _ = row
    ratios = rn, rh, rw
    with np.load(HERE / "coupled_faces.npz") as data:
        x, p = data[profile_name(name, temp, flow, ratios, n, power)]
    S, panels, rate = defect(name, temp, flow, ratios, x, p, arb(".3"), 8192)
    assert up(S) == oldS and len(panels) == sum(distribute(p))
    d = [arb(r) / 100 for r in (1, rn, rh)]
    a = arb(flow) / 100
    lam = arb(max(1, rn, rh))
    l, h, boxes, _ = average_ranges(panels, d)
    spread = (h - l).upper().min(S)
    integral = high = low = ZERO
    coeff = abs(1 - d[0] / d[2]) * (2 * lam - 1)
    cap = abs(lam * (1 - d[0] / d[2])) * spread
    for panel, z in zip(panels, boxes):
        width, _, lo, hi, h0, h1, w0, w1, *_ = panel
        for aa, bb in z:
            high = high.max(aa)
            low = low.min(bb)
        # Count only panels on which the H argument cannot clip or hit the kink.
        if not (lo[2] > cap and 3 * a * (1 - hi[2] - cap) / 2 > h1):
            continue
        bot = rate(lo[0], lo[1], lo[2] - cap, h0, w1)
        hmax = 3 * a * (1 - lo[2] + cap) / 2 - h0
        tmax = a * (hi[0] + (1 - lo[1]) / 2) + hmax + w1
        integral += width * 3 * a / 2 * bot * (-H * (1 + E) / (hmax + E * tmax) - TOTAL / tmax)
    sl = (high - low).lower()
    floor = (coeff * sl * integral / 2).lower()
    # Compare the same panel budget and locations, varying the estimator.
    direct = verify(row, counts=distribute(p))[-1]
    cubic_only = check(row[:8], correct=False)[-1]
    return [*row[:8], -up(-sl), -up(-integral), -up(-floor), direct, cubic_only]


if __name__ == "__main__":
    old = pd.read_csv(HERE / "filtered_flux.csv").query("r==.25 and rh==.25")
    with Pool(4) as pool:
        values = pool.map(diagnose, old[KEYS + ["S", "B"]].itertuples(index=False, name=None))
    df = pd.DataFrame(
        values,
        columns=KEYS + ["s_lo", "integral_lo", "floor", "local_redistributed", "uncorrected"],
    )
    assert (df.floor <= df.local_redistributed).all() and len(df) == 20
    df.to_csv(HERE / "hydrogen_gap.csv", index=False)
    print(df[["floor", "local_redistributed", "uncorrected"]].agg(["min", "median", "max"]))
    print("Local floors above tolerance", sum(df.floor > 1e6))
