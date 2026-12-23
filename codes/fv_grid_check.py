"""Hold the equations fixed and test the box estimate on the original pilot grids."""

from itertools import islice
from multiprocessing import Pool

import pandas as pd
from threadpoolctl import threadpool_limits
from flint import ctx

from coupled_bounds import model, finite_volume, redistribute
from fv_certificate import envelope, N, HERE
from fv_one_step import tests, mesh, shoot, equations, residual


def pilot(arg):
    job, k, bounds = arg
    _tag, name, t, q, j, a, n, h, w = job
    ctx.prec = 128
    case = model(name, t, q, (n, h, w), j, (a, h, j))
    x, u, _, _ = finite_volume(case[-1], 128)
    x = redistribute(x, u, N, 0.25)
    box = (
        (bounds.a0, bounds.a1),
        (bounds.n0, bounds.n1),
        (bounds.h0, bounds.h1),
        (bounds.w0, float(bounds.w1)),
    )
    stop, evaluate = envelope(name, t, box, bounds.q0, bounds.q1)
    assert stop == bounds.stop
    return [*job, k, *evaluate(x), bounds.total]


if __name__ == "__main__":
    df = pd.read_csv(HERE / "fv_certificate.csv")
    sel = [(job, k, df.loc[k]) for job, k, _, _ in islice(tests(df), 1024)]
    with Pool(8, initializer=threadpool_limits, initargs=(1,)) as pool:
        results = pool.map(pilot, sel, chunksize=2)
    out = pd.DataFrame(
        results,
        columns="set model temp Q j da dn dh dw box field faces interpolation total graded".split(),
    )
    ok = (out.field < 1800000) & (out.total < 1000000)
    print("The sweep certifies", ok.sum(), "of", len(out), "pilot grids at 1e-3")
    print(
        "Interpolation budget alone exceeds tolerance in", sum(out.interpolation > 1000000), "tests"
    )
    out.to_csv(HERE / "fv_grid_check.csv", index=False)

    earlier = pd.read_csv(HERE / "family_points.csv")
    graded = pd.read_csv(HERE / "fv_one_step.csv")
    paired = graded.iloc[: len(out)]
    assert out.iloc[:, :9].equals(earlier.iloc[:, :9]) and out.iloc[:, :9].equals(
        paired.iloc[:, :9]
    )
    assert (out.graded == paired.uniform).all()
    print("Disjoint intervals by hydrogen dispersion")
    print(
        pd.DataFrame(dict(graded=paired.upper < earlier.lower, pilot=earlier.upper < paired.lower))
        .groupby(paired.dh < 1)
        .sum()
    )
    print("Correction provably better", sum(graded.corrected < graded.lower))
    # Exercise shooting separately even when every Newton solve passed.
    ctx.prec = 128
    shots = []
    for ix in range(0, 1024, 64):
        job, _, b = sel[ix]
        step = equations(job, mesh(b.stop))
        p, start = shoot(step)
        eta = residual(step, p)
        assert eta <= 1000000
        shots.append((start, eta))
    print(
        "Fallback checks, maximum imbalance in 1e-15 units",
        len(shots),
        max(eta for start, eta in shots),
    )
