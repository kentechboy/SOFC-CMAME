"""Check the dispersion boxes against direct solves at interior points."""

from dispersion_box import (
    HERE,
    KEY,
    BOX,
    KNOTS,
    N,
    Pool,
    threadpool_limits,
    pd,
    np,
    problem,
    jobs,
    feeds,
    run,
    COLS,
    reference,
    model,
)
from refine_box import BOXES, NAME, TEMP, CELLS
from check_continuous import mean_voltage
from verify_coupled import DATA, arb, SCALE, up

L = [f"L{k}" for k in KNOTS]
H = [f"H{k}" for k in KNOTS]


def inspect(g, m, t):
    p = g[g.q0 == g.q1].sort_values("q0")
    c = g[g.q0 < g.q1].sort_values("q0")
    q = p.q0.to_numpy()
    assert np.array_equal(q, feeds(m))
    assert (
        len(g) == len(p) + len(c) and np.array_equal(c.q0, q[:-1]) and np.array_equal(c.q1, q[1:])
    )
    assert (g.hmin > 0).all() and (g[["Slo", "Shi", "UA", "UN", "UH", "J"]] > 0).all().all()
    assert g.offset_lo.nunique() == g.offset_hi.nunique() == 1
    b, e = g.offset_lo.iloc[0], g.offset_hi.iloc[0]
    assert 0 <= b <= e
    assert (g[L].to_numpy() > 0).all() and (g[H].to_numpy() >= g[L].to_numpy()).all()
    low = p[L].to_numpy()
    top = c[H].to_numpy()
    assert (top[:, 1:] + np.arange(25, 65) * np.diff(top, axis=1) + b > 0).all()
    for k in (slice(1, None), slice(None, -1)):
        assert (c[L].to_numpy() <= p[H].to_numpy()[k]).all() and (top >= low[k]).all()
    return q, low, top, b, e


def sign_tests(tree):
    # Each unresolved comparison on a parent passes to both children.
    assert set(tree.box) == set(range(len(BOXES)))
    for _, g in tree.groupby("box"):
        r = {v.tree: v for v in g.itertuples()}
        assert len(r) == len(g) and r[1].nfree == r[1].nall == len(CELLS) and r[1].test_low == 1
        for i, v in r.items():
            if i > 1:
                assert i // 2 in r
            flags = [
                v.nfree > 0 and v.free <= 0,
                v.nall > 0 and v.all <= 0,
                v.test_low > 0 and v.low <= 0,
            ]
            for k in (2 * i, 2 * i + 1):
                assert (k in r) == any(flags)
                if k in r:
                    w = r[k]
                    assert flags == [w.nfree > 0, w.nall > 0, w.test_low > 0]
                    assert w.nfree <= v.nfree and w.nall <= v.nall
    print(
        "Refinement nodes, leaves, max bisections:",
        len(tree),
        (len(tree) + len(BOXES)) // 2,
        int(tree.tree.max()).bit_length() - 1,
    )


def optimize(df, tree):
    sign_tests(tree)
    old = pd.read_csv(HERE / "joint_summary.csv")
    assert set(df[KEY].itertuples(index=False, name=None)) == {(m, t, i) for m, t, i, _ in jobs()}
    bands = []
    overall = []
    for (m, t), g in df.groupby(["model", "temp"]):
        targets = {95: [], 99: []}
        prior = old[(old.model == m) & (old.temp == t)]
        assert len(prior) == 11
        for idx, v in g.groupby("box"):
            q, lo, hi, b, e = inspect(v, m, t)
            for pct in targets:
                # Each column refers to the same current in candidate and competitor.
                valid = 100 * lo - pct * hi.max(axis=0) + (100 - pct) * b >= 0
                possible = 100 * hi - pct * lo.max(axis=0) + (100 - pct) * e >= 0
                assert valid.all(axis=1).any() and possible.any(axis=0).all()
                for i in range(40):
                    ok = valid[:, i] & valid[:, i + 1]
                    # One lower chord must dominate at both ends for rejection.
                    pair = lo[:, i : i + 2]
                    bad = np.zeros(len(hi), dtype=bool)
                    for comp in pair[(pair >= pair.max(axis=0)).any(axis=1)]:
                        bad |= (100 * hi[:, i : i + 2] - pct * comp + (100 - pct) * e < 0).all(
                            axis=1
                        )
                    bands.append([m, t, idx, pct, 24 + i, q[:-1][~bad].min(), q[ok].min()])
                targets[pct].append(
                    (
                        q[:-1][possible[:, -1]].min(),
                        q[:-1][possible.argmax(axis=0)].max(),
                        valid[:, -1],
                        valid.all(axis=1),
                    )
                )
        for pct, values in targets.items():
            free, all_loads, pass_free, pass_all = zip(*values)
            # One witness, common to all dispersion boxes.
            uf = q[np.all(pass_free, axis=0)].min()
            ua = q[np.all(pass_all, axis=0)].min()
            lf = max(max(free), prior[f"free{pct}_lo"].max())
            la = max(max(all_loads), prior[f"fixed{pct}_lo"].max())
            f, a = (min(uf, 60), min(ua, 70)) if (m, t, pct) == (NAME, TEMP, 99) else (uf, ua)
            assert lf <= f <= a and lf <= la <= a
            overall.append([m, t, pct, lf, f, la, a, uf, ua])
    return (
        pd.DataFrame(bands, columns=KEY + " pct k lo hi".split()),
        pd.DataFrame(
            overall,
            columns="model temp pct free_lo free_hi all_lo all_hi base_free base_all".split(),
        ),
    )


def direct(name, temp, d, j, q):
    da, rn, rh, rw = d
    sol, _ = reference(model(name, temp, q, (rn, rh, rw), j, (da, rh, j)))
    return sol, mean_voltage(sol, name, temp, q, j, rh, rw)


def sample(job):
    m, t, idx, box = job
    node, fields, voltage, x, offset = problem(m, t, box)
    q = feeds(m)
    out = []
    for k, u in enumerate([10, 20, 50, 100, 200]):
        i = min(np.searchsorted(q, u, side="right") - 1, len(q) - 2)
        l, r = q[i : i + 2]
        s = (idx + 7 * k) % 40
        j = (24 + s + 0.5) / 160
        d = [a + (b - a) * (1 + (idx + 3 * k + z * 5) % 11) / 12 for z, (a, b) in enumerate(box)]
        ref, v = direct(m, t, d, j, (l + r) / 2)
        left, right = node(l), node(r)
        U = fields(left, right)
        y = ref((x[1:] + x[:-1]) / 2)
        slack = []
        negatives = 0
        for (a, b), z in zip(U, y):
            lower, upper = np.asarray(a[1:], float), np.asarray(b[:-1], float)
            slack.append(min((z - lower).min(), (upper - z).min()))
            negatives += int((z < 0).sum())
            assert (np.maximum(z, 0) >= lower).all() and (z <= upper).all()
        # Tiny oscillations near zero are possible in the regularized BVP solve.
        w, _ = voltage(left, right, U)
        lo, hi = w[s] + w[s + 1] + 2 * np.array(offset)
        assert lo <= 2e9 * v <= hi
        out.append([m, t, idx, l, r, 24 + s, *d, v, lo, hi, negatives, *slack])
    return out


def profiles(box):
    # Species flows and total fluxes are in units of F_* at 60 sccm and 800 C.
    node, fields, _, grid, _ = problem(NAME, TEMP, box)
    left = node(60)
    U = fields(left, left)
    a = left[0]
    shift = arb(DATA[NAME]["selected"]["parameters"][12]).exp()
    c0, c1 = [(arb(j) + shift) / SCALE for j in (".15", ".40")]

    def source(x, d):
        z = arb(d) / 100
        return x + z * (1 - ((x - 1) / z).exp())

    values = []
    for i in range(N):
        l, r = arb(float(grid[i])), arb(float(grid[i + 1]))
        u, b, g, J = [(p[i + 1], q[i]) for p, q in U]
        zh, zw = [(source(l, di), source(r, dj)) for di, dj in box[2:]]

        def rates(u, b, g, h, w):
            return [
                a * u[0],
                a * u[1],
                a * (1 - b[1]) / 2,
                a * (1 - b[0]) / 2,
                3 * a * (1 - g[1]) / 2 - c1 * h[1],
                3 * a * (1 - g[0]) / 2 - c0 * h[0],
                c0 * w[0],
                c1 * w[1],
            ]

        row = rates(u, b, g, zh, zw) + rates(J, J, J, (l, r), (l, r))
        values.append([up(v) if k % 2 else -up(-v) for k, v in enumerate(row)])
    return np.array(values)


def save_profiles(results):
    data = np.asarray(results)
    bounds = data.min(axis=0)
    bounds[:, 1::2] = data.max(axis=0)[:, 1::2]
    cols = [
        f"{k}_{v}_{s}" for k in ("n", "flux") for v in ("A", "N", "H", "W") for s in ("lo", "hi")
    ]
    pd.DataFrame(bounds, columns=cols).to_csv(HERE / "box_profiles.csv", index_label="panel")


def stats(df):
    c = df[df.q0 < df.q1].copy()
    c["U"] = c[["UA", "UN", "UH"]].max(axis=1)
    c["gap"] = (c[H].to_numpy() - c[L].to_numpy()).max(axis=1) + c.offset_hi - c.offset_lo
    print(len(c), len(c) * 40, "cells and strips")
    print(c.groupby(["model", "temp"])[["U", "J", "gap"]].agg(["median", "max"]).to_string())
    print("Worst subbox per feed interval, median over intervals")
    print(c.groupby(["model", "temp", "q0"])[["U", "J", "gap"]].max().median(), c.hmin.min())


if __name__ == "__main__":
    df = pd.read_csv(HERE / "box_cover.csv.gz")
    tree = pd.read_csv(HERE / "box_refined.csv")
    bands, summary = optimize(df, tree)
    assert (bands.lo <= bands.hi).all()
    bands.to_csv(HERE / "box_bands.csv", index=False)
    summary.to_csv(HERE / "box_summary.csv", index=False)
    print(summary.to_string(index=False))
    stats(df)
    with Pool(10, initializer=threadpool_limits, initargs=(1,)) as pool:
        plain = pool.map(run, [(m, t, -1, BOX) for m in df.model.unique() for t in (700, 800)])
        tests = pool.map(sample, jobs(), chunksize=1)
        save_profiles(pool.map(profiles, BOXES, chunksize=1))
    baseline = pd.DataFrame([r for case in plain for r in case], columns=COLS)
    baseline.to_csv(HERE / "box_unsplit.csv", index=False)
    stats(baseline)
    cols = KEY + " q0 q1 k ra rn rh rw volts lo2 hi2 negatives UA UN UH J".split()
    tests = pd.DataFrame([r for case in tests for r in case], columns=cols)
    tests.to_csv(HERE / "box_checks.csv", index=False)
    assert np.all(tests[["UA", "UN", "UH", "J"]].to_numpy() > -3e-12)
    print(tests.negatives.sum(), "negative reference values")
    print("Interior checks", len(tests), tests[["UA", "UN", "UH", "J"]].min())
