"""Verify two common operating points and a change of sign at 60 sccm."""

from functools import lru_cache
from multiprocessing import Pool

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from dispersion_box import HERE, KNOTS, boxes, feeds, problem

NAME, TEMP = "countertransport", 800
BOXES = list(boxes(NAME, TEMP))
Q = feeds(NAME)
CELLS = list(zip(Q, Q[1:]))
PAIR = [(f"L{i}", f"H{i}") for i in KNOTS]
COLS = ["box", "tree", "free", "all", "low", "nfree", "nall", "test_low"]


def check(task):
    idx, base = task
    v = {
        (r.q0, r.q1): np.array([[getattr(r, l), getattr(r, h)] for l, h in PAIR])
        for r in base.itertuples()
    }
    assert (base.offset_lo == 0).all() and (base.offset_hi == 0).all()
    rows = []

    def split(tree, box, free, common, low):
        if tree == 1:

            def lookup(l, r):
                return v[l, r]
        else:
            node, fields, voltage, _, _ = problem(NAME, TEMP, box, n=704)
            trial = lru_cache(None)(node)

            @lru_cache(None)
            def lookup(l, r):
                a, b = trial(l), trial(r)
                w, _ = voltage(a, b, fields(a, b))
                # The upper power chord product increases up to the right end.
                assert (w[1:, 1] + np.arange(25, 65) * np.diff(w[:, 1]) > 0).all()
                return w

        # Exclude 60 at the low current using a single admissible competitor.
        reject = 99 * lookup(200, 200)[0, 0] - 100 * lookup(60, 60)[0, 1] if low else None
        free_gap = {k: 100 * lookup(60, 60)[-1, 0] - 99 * lookup(*CELLS[k])[-1, 1] for k in free}
        all_gap = {
            k: (100 * lookup(70, 70)[:, 0] - 99 * lookup(*CELLS[k])[:, 1]).min() for k in common
        }
        rows.append(
            [
                idx,
                tree,
                min(free_gap.values(), default=0),
                min(all_gap.values(), default=0),
                reject if low else 0,
                len(free),
                len(common),
                int(low),
            ]
        )
        if tree != 1:
            lookup.cache_clear()
            trial.cache_clear()
        low = low and reject <= 0
        free = [k for k, m in free_gap.items() if m <= 0]
        common = [k for k, m in all_gap.items() if m <= 0]
        if not (low or free or common):
            return
        axis = (2, 1, 0, 3)[(tree.bit_length() - 1) % 4]
        a, b = box[axis]
        mid = (a + b) / 2
        for side, seg in enumerate(((a, mid), (mid, b))):
            child = box[:axis] + (seg,) + box[axis + 1 :]
            split(2 * tree + side, child, free, common, low)

    all_cells = list(range(len(CELLS)))
    split(1, BOXES[idx], all_cells, all_cells, True)
    print("test", idx, len(rows), max(r[1].bit_length() for r in rows), flush=True)
    return rows


if __name__ == "__main__":
    df = pd.read_csv(HERE / "box_cover.csv.gz")
    jobs = df[(df.model == NAME) & (df.temp == TEMP)].groupby("box")
    with Pool(12, initializer=threadpool_limits, initargs=(1,)) as pool:
        results = pool.map(check, jobs, chunksize=1)
    pd.DataFrame([row for g in results for row in g], columns=COLS).to_csv(
        HERE / "box_refined.csv", index=False
    )
