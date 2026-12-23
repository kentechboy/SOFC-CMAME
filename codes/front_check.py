"""Check numerical front brackets independently of the nonlinear stop."""

import pandas as pd

from depletion import designed, solve, errors

from profiles import NUMERICAL

here = NUMERICAL


def check():
    totals = []
    for row in pd.read_csv(here / "exact_front.csv").dropna(subset=["front"]).itertuples():
        problem, exact = designed(row.alpha, row.dispersion, row.front)
        spline, info = solve(problem, row.N)
        for order in (64, 128, 256, 512):
            error = errors(problem, spline, row.N, exact, order=order)
            in_channel = error["right"] <= 1.0
            if in_channel:
                assert error["left"] <= row.front <= error["right"]
            totals.append(
                (
                    row.front,
                    row.alpha,
                    row.dispersion,
                    row.N,
                    order,
                    info["end"],
                    in_channel,
                    error["point_gap"],
                    error["left"],
                    error["right"],
                )
            )
    df = pd.DataFrame(
        totals, columns="front alpha dispersion N order stop in_channel gap left right".split()
    )
    print(df.groupby("order").agg({"in_channel": "sum", "gap": "max"}))
    print(df[df.order == 64].stop.value_counts())
    df.to_csv(here / "front_check.csv", index=False)


if __name__ == "__main__":
    check()
