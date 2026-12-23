"""Repeat the grid certificates at 160-bit precision."""

from multiprocessing import Pool

import numpy as np
import pandas as pd
from flint import ctx
from threadpoolctl import threadpool_limits

import fv_certificate as fc

D = fc.HERE


def check(row):
    ctx.prec = 160
    model, temp, a0, a1, n0, n1, h0, h1, w0, w1, q0, q1, stop, _, _, _, _ = row
    box = ((a0, a1), (n0, n1), (h0, h1), (w0, w1))
    mesh_stop, evaluate = fc.envelope(model, temp, box, q0, q1)
    assert mesh_stop == stop
    return evaluate(fc.mesh(stop))


if __name__ == "__main__":
    archived = pd.read_csv(fc.HERE / "fv_certificate.csv")
    fc.validate(archived)
    print("Validated", len(archived))
    results = []
    with Pool(6, initializer=threadpool_limits, initargs=(1,)) as pool:
        rows = archived.itertuples(index=False, name=None)
        for count, result in enumerate(pool.imap(check, rows), start=1):
            results.append(result)
            if count % 500 == 0:
                print(count, max(row[-1] for row in results), flush=True)

    checked = archived.copy()
    checked.iloc[:, -4:] = np.array(results)
    fc.validate(checked)
    checked.to_csv(D / "extra160.csv", index=False)
    diff = checked.iloc[:, -4:] - archived.iloc[:, -4:]
    print(diff.abs().agg(["max", "sum"]))
    assert checked.equals(archived)
    print("All 160-bit rows agree.")
