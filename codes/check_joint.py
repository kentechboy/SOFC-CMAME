"""Compare minimum feeds at fixed, shared and freely chosen loads."""

from multiprocessing import Pool

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from joint_voltage import HERE, DEN, jobs, block
from check_continuous import midpoint
from continuous_feed import transport, up, FEEDS, experiment, TRIPLES

from flint import arb

KEY = "model temp rn rh rw".split()
LO = [f"lo{i}" for i in range(21)]
HI = [f"hi{i}" for i in range(21)]


def prepare(g):
    start = int(g.start.iloc[0])
    nodes = g[g.q0 == g.q1].sort_values("q0")
    intervals = g[g.q0 < g.q1].sort_values("q0")
    q = nodes.q0.to_numpy()
    assert len(nodes) + len(intervals) == len(g) and q[0] == 10 and q[-1] == 200
    assert (
        (np.diff(q) > 0).all()
        and np.array_equal(intervals.q0, q[:-1])
        and np.array_equal(intervals.q1, q[1:])
    )
    assert (nodes.S >= nodes[["S0", "S1"]].max(axis=1)).all()
    L, U = nodes[LO].to_numpy(), nodes[HI].to_numpy()
    B, H = intervals[LO].to_numpy(), intervals[HI].to_numpy()
    assert ((0 < L) & (L <= U)).all() and ((0 < B) & (B <= H)).all()
    for side in (slice(1, None), slice(None, -1)):
        assert ((B <= U[side]) & (L[side] <= H)).all()
    assert (H[:, 1:] + np.arange(start + 1, start + 21) * np.diff(H, axis=1) > 0).all()
    return start, q, L, U, B, H


def local(data, pct):
    start, q, L, _, _, H = data
    peak = H.max(axis=0)
    rows = []
    for i in range(20):
        node_lo = L[:, i : i + 2]
        cell_hi = H[:, i : i + 2]
        # One competitor must rule out a feed interval at both ends.
        outside = np.zeros(len(cell_hi), dtype=bool)
        for competitor in node_lo[(node_lo >= node_lo.max(axis=0)).any(axis=1)]:
            outside |= (100 * cell_hi < pct * competitor).all(axis=1)
        sufficient = (100 * node_lo >= pct * peak[i : i + 2]).all(axis=1)
        lower = q[:-1][~outside].min()
        upper = q[sufficient].min() if sufficient.any() else 200.0
        # Discarding the common load gives the rectangle-only comparison.
        node_min = node_lo.min(axis=1)
        cell_max = cell_hi.max(axis=1)
        low = q[:-1][100 * cell_max >= pct * node_min.max()].min()
        passes = 100 * node_min >= pct * cell_max.max()
        high = q[passes].min() if passes.any() else 200.0
        assert low <= lower <= upper <= high
        rows.append(
            [start + i, pct, lower, upper, low, high, int(sufficient.any()), int(passes.any())]
        )
    return rows


def optimize(blocks, key, n, certs):
    # Integers below represent power density in units of 1/(DEN*10^9) W/cm^2.
    lower = max((s + 20) * L[:, -1].max() for s, q, L, U, B, H in blocks)
    upper = max((s + 20) * H[:, -1].max() for s, q, L, U, B, H in blocks)
    assert lower <= upper
    out = [lower, upper]
    for pct in (95, 99):
        candidates = []
        witnesses = []
        fixed = 10.0
        common = 10.0
        for s, q, L, _, _, H in blocks:
            candidates.extend(q[:-1][100 * (s + 20) * H[:, -1] >= pct * lower])
            witnesses.extend(q[100 * (s + 20) * L[:, -1] >= pct * upper])
            # A single feed must qualify at every current knot.
            for i in range(21):
                fixed = max(fixed, q[:-1][100 * H[:, i] >= pct * L[:, i].max()].min())
            passing = (100 * L >= pct * H.max(axis=0)).all(axis=1)
            common = max(common, min(q[passing]))
        for s, q, L, _, _, H in blocks:
            if common in q:
                lower_v = L[q == common][0]
            else:
                m, t, *r = key
                trial, enclose = block(m, int(t), tuple(map(float, r)), s, s + 20, n)
                v = trial(common)
                lower_v = enclose(v, v)[:, 0]
            assert (100 * lower_v >= pct * H.max(axis=0)).all(), (key, s, pct, common)
            certs.append([*key, s, pct, common, *lower_v])
        assert min(candidates) <= min(witnesses) and fixed <= common
        out.extend([min(candidates), min(witnesses), fixed, common])
    return out


def check(df):
    bands = []
    summary = []
    certs = []
    prior = pd.read_csv(HERE / "voltage_grid.csv")
    flow = pd.read_csv(HERE / "continuous_summary.csv")
    for key, g in df.groupby(KEY):
        blocks = [prepare(group) for _, group in g.groupby("start")]
        assert [b[0] for b in blocks] == [24, 44]
        old = prior[(prior[KEY] == list(key)).all(axis=1)]
        assert len(old) == 505
        for s, q, L, U, B, H in blocks:
            for v in old.itertuples():
                # j=(60+index)/400, so 5 times the offset in knots is integral.
                div, rem = divmod(2 * (60 + v.index) - 5 * s, 5)
                if div < 0 or div > 20 or (div == 20 and rem):
                    continue
                a = np.searchsorted(q, v.flow)
                assert q[a] == v.flow
                j = min(20, div + 1)
                assert (5 - rem) * L[a, div] + rem * L[a, j] <= 5 * v.hi
                assert (5 - rem) * U[a, div] + rem * U[a, j] >= 5 * v.lo
            for pct in (95, 99):
                bands.extend([*key, *line] for line in local((s, q, L, U, B, H), pct))
        summary.append([*key, *optimize(blocks, key, int(g.n.iloc[0]), certs)])
    b = pd.DataFrame(
        bands, columns=KEY + "k pct lo hi plain_lo plain_hi pass_test plain_pass".split()
    )
    for row in flow.itertuples(index=False, name=None):
        match = b[(b[KEY] == list(row[:5])).all(axis=1)]
        knot = 2 * (60 + row[5]) / 5
        for i, pct in enumerate((95, 99)):
            pairs = match[(match.k <= knot) & (match.k + 1 >= knot) & (match.pct == pct)]
            assert len(pairs) == 2
            assert (pairs.lo <= row[11 + 2 * i]).all() and (pairs.hi >= row[10 + 2 * i]).all()
    cols = "Plo Phi free95_lo free95_hi fixed95_lo fixed95_hi free99_lo free99_hi fixed99_lo fixed99_hi".split()
    return (
        b,
        pd.DataFrame(summary, columns=KEY + cols),
        pd.DataFrame(certs, columns=KEY + ["start", "pct", "q"] + LO),
    )


def one_profile(job):
    # The trial flux uses the midpoint current, but the rate spans the whole interval.
    m, t, r, s, n = job
    j = (arb(s) / DEN).union(arb(s + 20) / DEN)
    trial, _, _ = transport(m, t, r, j, n)
    return [[m, t, *r, s, n, q, up(trial(q)[1])] for q in FEEDS]


def compare_defects(df):
    with Pool(6, initializer=threadpool_limits, initargs=(1,)) as pool:
        rows = pool.map(one_profile, jobs(), chunksize=1)
    keys = KEY + ["start", "n", "q0"]
    mid = pd.DataFrame([v for g in rows for v in g], columns=keys + ["mid_S"])
    d = mid.merge(
        df[(df.q0 == df.q1) & df.q0.isin(FEEDS)][keys + ["S"]], on=keys, validate="one_to_one"
    )
    assert len(d) == 440
    return d


def water_terms():
    data = []
    for ratios in TRIPLES:
        for i in (0, 100):
            vertex, between = experiment("countertransport", 800, ratios, i, 1024)
            for q in (60, 200):
                v = vertex(q)
                data.append([*ratios, i, q, *between(v, v, terms=True)])
    return pd.DataFrame(
        data, columns="rn rh rw index flow lo hi hydrogen_lo hydrogen_hi water_lo water_hi".split()
    )


def testpoint(args):
    key, s, a, b, i, lo, hi = args
    j = (s + i + 0.5) / DEN
    volts = midpoint((*key, 400 * j - 60, None, a, b))
    assert lo <= 2e9 * volts <= hi, (args, volts)
    return [*key, s + i, a, b, volts]


def trials(df):
    for fields, g in df[df.q0 < df.q1].groupby(KEY + ["start"]):
        for k, r in enumerate(g.sort_values("q0").itertuples(index=False)):
            i = k % 20
            low = getattr(r, LO[i]) + getattr(r, LO[i + 1])
            high = getattr(r, HI[i]) + getattr(r, HI[i + 1])
            yield fields[:-1], fields[-1], r.q0, r.q1, i, low, high


if __name__ == "__main__":
    df = pd.read_csv(HERE / "joint_cover.csv.gz", float_precision="round_trip")
    assert set(df[KEY + ["start", "n"]].itertuples(index=False, name=None)) == {
        (m, t, *r, s, n) for m, t, r, s, n in jobs()
    }
    bands, summary, certs = check(df)
    certs.to_csv(HERE / "joint_fixed.csv", index=False)
    bands.to_csv(HERE / "joint_bands.csv", index=False)
    summary.to_csv(HERE / "joint_summary.csv", index=False)
    compare_defects(df).to_csv(HERE / "joint_defect.csv", index=False)
    water_terms().to_csv(HERE / "joint_terms.csv", index=False)
    with Pool(8, initializer=threadpool_limits, initargs=(1,)) as pool:
        values = pool.map(testpoint, trials(df), chunksize=8)
    pd.DataFrame(values, columns=KEY + ["k", "q0", "q1", "volts"]).to_csv(
        HERE / "joint_checks.csv", index=False
    )
    print(len(values), "interior voltages enclosed")
