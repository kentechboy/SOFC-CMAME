"""Pointwise check of the unchanged FV scheme at boundary and interior settings."""

from itertools import product
from multiprocessing import Pool

import numpy as np
import pandas as pd
from flint import ctx, arb
from threadpoolctl import threadpool_limits

from coupled_bounds import model, fv, HERE, PARAMS
from companion import witness, curve, enclose


def evaluate(job):
    ctx.prec = 128
    _tag, name, t, Q, j, da, dn, dh, dw = job
    case = model(name, t, Q, (dn, dh, dw), j, (da, dh, j))
    x, p, clip, iterations = fv(case, 512, 0.25)
    assert len(x) == 514
    cubic = curve(x, *witness(case, x, p, True))
    row = (name, t, Q, dn, dh, dw, 512, 0.25)
    values = enclose(row, x, p, cubic, da, arb(str(j)))
    # Exercise the second branch even when the original FV flux passes.
    mesh = np.linspace(0.0, 1.0, 513) ** 2
    v = np.exp(-case[-1][-2] * mesh)
    for step in range(44):
        y, s = witness(case, mesh, v, True)
        if abs(y - v).max() < 1.0e-11:
            break
        v = y
    cubic = curve(mesh, y, s)
    quadratic_grid = enclose(row, mesh, y, cubic, da, arb(str(j)))
    return [*job, iterations, clip, *values[8:], step + 1, *quadratic_grid[8:]]


def cases():
    for name, t in product(PARAMS, (700, 800)):
        for vals in product(
            (10, 20, 50, 100, 150, 200), (0.15, 0.40), (0.5, 2), (0.25, 4), (0.25, 4), (0.5, 2)
        ):
            yield ("edge", name, t, *vals)
        rng = np.random.default_rng(37)
        points = np.column_stack([rng.permutation(64) for _ in range(6)])
        for q, j, a, n, h, w in (points + 0.5) / 64:
            yield (
                "inside",
                name,
                t,
                10 + 190 * q,
                round(0.15 + 0.25 * j, 10),
                0.5 + 1.5 * a,
                0.25 + 3.75 * n,
                0.25 + 3.75 * h,
                0.5 + 1.5 * w,
            )


if __name__ == "__main__":
    with Pool(12, initializer=threadpool_limits, initargs=(1,)) as pool:
        data = []
        for r in pool.imap(evaluate, cases()):
            data.append(r)
            if len(data) % 64 == 0:
                print(len(data), max(y[-10] for y in data), max(y[-1] for y in data), flush=True)
    df = pd.DataFrame(
        data,
        columns="set model temp Q j da dn dh dw steps clip panels dist_lo dist_hi S B face lower upper steps2 panels2 dist_lo2 dist_hi2 S2 B2 face2 lower2 upper2".split(),
    )
    assert len(df) == 1024 and (df.lower <= df.upper).all() and (df.lower2 <= df.upper2).all()
    assert df.upper.max() <= 1000000 and df.upper2.max() <= 1000000
    for suffix in ("", "2"):
        S = df["S" + suffix]
        limit = df["dist_hi" + suffix] + 101 * S
        assert S.max() <= 8000 and limit.max() < 1000000
        print(
            "Largest defect, uniform test and direct bound",
            S.max(),
            limit.max(),
            df["upper" + suffix].max(),
        )
    df.to_csv(HERE / "family_points.csv", index=False)
    print(df.nlargest(6, "upper").to_string(index=False))
    print(df.groupby("set")[["upper", "upper2", "S2", "dist_hi2", "steps2"]].max())
