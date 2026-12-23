"""Check the complete feed covering and compare it to direct midpoint solves."""

from multiprocessing import Pool

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from continuous_feed import HERE, TRIPLES, experiment, model, reference, up
from coupled_bounds import PARAMS, R, TREF, CURRENT_SCALE
from cell_precracking_r16 import F

nodes, weights = np.polynomial.legendre.leggauss(12)


def midpoint(row):
    name, temp, rn, rh, rw, index, _, left, right = row[:9]
    q, j = (left + right) / 2, (60 + index) / 400
    solution, _ = reference(model(name, temp, q, (rn, rh, rw), j))
    return mean_voltage(solution, name, temp, q, j, rh, rw)


def mean_voltage(sol, name, temp, q, j, rh, rw):
    dx = np.diff(sol.x)[:, None] / 2
    x = (sol.x[:-1, None] + dx * (nodes + 1)).ravel()
    weights_flat = (dx * weights).ravel()
    u, b, g = sol(x)[:3]
    p = PARAMS[name]["selected"]["parameters"]
    a = q / 100
    c = (j + np.exp(p[12])) / CURRENT_SCALE

    def source(d):
        return c * (x + d * (1 - np.exp((x - 1) / d)))

    hydrogen = 1.5 * a * (1 - g) - source(0.01 * rh)
    water = source(0.01 * rw)
    total = a * (u + (1 - b) / 2) + hydrogen + water
    temperature = temp + 273.15 - p[11] * a * (1 - weights_flat @ u)
    inv_temp = 1e5 / R * (1 / temperature - 1 / TREF)
    j0 = np.exp(p[0] - p[1] * inv_temp + p[8])
    loss = j / (np.exp(p[6]) * (temperature / TREF) ** 0.75)
    mean_h2 = weights_flat @ (hydrogen / total)
    assert hydrogen.min() > 0 and mean_h2 > loss
    psi = (
        weights_flat @ np.log(hydrogen / water) + np.log1p(-loss / mean_h2)
        if name == "original"
        else np.log((mean_h2 - loss) / (weights_flat @ (water / total) + loss))
    )
    return (
        1.253
        - 0.00024516 * temperature
        + R * temperature / (2 * F) * (psi + 0.5 * np.log(0.21) - 2 * np.arcsinh(j / (2 * j0)))
        - p[4]
        - p[9]
        - (p[5] + p[10]) * (temperature - TREF) / 100
        - j * np.exp(p[2] + p[3] * inv_temp)
    )


def extra():
    rows = []
    for index, ratios in [(60, r) for r in TRIPLES] + [(50, (1, 0.5, 1))]:
        vertex, between = experiment("countertransport", 700, ratios, index, 4096)
        qs = [96] if index == 60 else [10, 10 + 1 / 4096, 10 + 1 / 32, 96, 100]
        values = {q: vertex(q) for q in qs}
        cells = [(q, q) for q in qs]
        if index == 50:
            cells.append((10, 10 + 1 / 4096))
        for a, b in cells:
            x, y = values[a], values[b]
            rows.append([*ratios, index, a, b, up(x[1]), up(y[1]), *between(x, y)])
    return pd.DataFrame(rows, columns="rn rh rw index a b S_a S_b lo hi".split())


def check(df, witness):
    prior = pd.read_csv(HERE / "voltage_grid.csv")
    keys = "model temp rn rh rw index".split()
    results = []
    for key, g in df.groupby(keys):
        assert g.a.iloc[0] == 10 and g.b.iloc[-1] == 200 and (g.a < g.b).all()
        for field in ("", "lo_", "hi_", "S_"):
            assert np.array_equal(g[field + "b"].values[:-1], g[field + "a"].values[1:])
        assert (g.lo > 0).all() and (g.lo <= g.hi).all()
        for side in ("a", "b"):
            assert (g["lo_" + side] > 0).all() and (g["lo_" + side] <= g["hi_" + side]).all()
            assert (g.lo <= g["hi_" + side]).all() and (g["lo_" + side] <= g.hi).all()
        points = {v.a: (v.lo_a, v.hi_a) for v in g.itertuples()}
        points[200] = (g.lo_b.iloc[-1], g.hi_b.iloc[-1])
        previous = prior[(prior[keys] == list(key)).all(axis=1)]
        assert len(previous) == 5
        for v in previous.itertuples():
            l, h = points[v.flow]
            assert max(l, v.lo) <= min(h, v.hi)
        name, temp, rn, rh, rw, i = key
        Mlo = max(l for l, h in points.values())
        Mhi = g.hi.max()
        assert 0 < Mlo <= Mhi
        result = [*key, g.n.iloc[0], len(g), Mlo, Mhi]
        for pct in (95, 99):
            left = g.loc[100 * g.hi >= pct * Mlo, "a"].min()
            right = min(q for q, (l, h) in points.items() if 100 * l >= pct * Mhi)
            assert left <= right
            if i == 50 and pct == 95:
                w = witness.query("index==50")
                x = w[w.a < w.b].iloc[0]
                v = w[w.a == w.b].set_index("a")
                assert previous[previous.flow != 100].hi.max() < v.lo[100]
                assert 100 * v.lo[10] >= 95 * v.hi[100]
                assert 100 * x.hi < 95 * v.lo[96]
                assert 100 * v.lo[10 + 1 / 32] >= 95 * Mhi
                left, right = max(left, x.b), min(right, 10 + 1 / 32)
            result.extend([left, right])
        if i == 60 and name == "countertransport" and temp == 700:
            trial = witness.query("index==60 and rn==@rn and rh==@rh and rw==@rw").iloc[0]
            assert trial.lo > previous.hi.max()
        results.append(result)
    return pd.DataFrame(results, columns=keys + "n cells peak_lo peak_hi l95 u95 l99 u99".split())


if __name__ == "__main__":
    cells = pd.read_csv(HERE / "continuous_cells.csv")
    with threadpool_limits(1):
        w = extra()
    summary = check(cells, w)
    w.to_csv(HERE / "continuous_witness.csv", index=False)
    summary.to_csv(HERE / "continuous_summary.csv", index=False)
    with Pool(6, initializer=threadpool_limits, initargs=(1,)) as pool:
        volts = pool.map(midpoint, cells.itertuples(index=False, name=None), chunksize=8)
    assert pd.Series(volts).mul(1.0e9).between(cells.lo, cells.hi).all()
    cells.iloc[:, :9].assign(volts=volts).to_csv(HERE / "continuous_midpoints.csv", index=False)
    print(len(cells), "midpoint voltages enclosed.")
