"""Reconstruct the operating margins and feed limits in Figure 6."""

from pathlib import Path
import csv
import gzip
from collections import defaultdict, Counter
from fractions import Fraction
from itertools import pairwise

root = Path(__file__).resolve().parent
folder = root.parents[1] / "data" / "numerical"


def read(name):
    compressed = name in ("joint_cover", "box_cover")
    suffix = ".csv.gz" if compressed else ".csv"
    path = folder / f"{name}{suffix}"
    reader = gzip.open if compressed else open
    with reader(path, "rt", newline="") as f:
        for r in csv.DictReader(f):
            if name != "box_refined" and (r["model"] != "countertransport" or r["temp"] != "800"):
                continue
            if name == "joint_cover" and tuple(map(float, (r["rn"], r["rh"], r["rw"]))) not in [
                (1, 1, 1),
                (0.25, 4, 2),
            ]:
                continue
            if name == "box_summary" and r["pct"] != "99":
                continue
            yield r


# Exact integer tests at the two ends of a current strip. Input in nV, output in 0.01 nV.
D = defaultdict(dict)
for r in read("joint_cover"):
    assert r["model"] == "countertransport" and r["temp"] == "800"
    idx = (float(r["rn"]), float(r["rh"]), float(r["rw"]), int(r["start"]))
    key = (float(r["q0"]), float(r["q1"]))
    assert key not in D[idx]
    D[idx][key] = r
witness = {}
data = []
for (rn, rh, rw, start), d in sorted(D.items()):
    q = sorted(a for a, b in d if a == b)
    cells = list(pairwise(q))
    assert q[0] == 10 and q[-1] == 200 and all(c in d for c in cells)
    assert all(int(r[f"lo{k}"]) <= int(r[f"hi{k}"]) for r in d.values() for k in range(21))
    if (rn, rh, rw) == (0.25, 4, 2):
        # A single admissible dispersion setting suffices for each lower limit.
        k = 0 if start == 24 else 20
        best = max(int(d[a, a][f"lo{k}"]) for a in q)
        bound = min(a for a, b in cells if 100 * int(d[a, b][f"hi{k}"]) >= 99 * best)
        witness[start + k] = bound
        continue
    assert (rn, rh, rw) == (1, 1, 1)
    peak = [max(int(d[cell][f"hi{k}"]) for cell in cells) for k in range(21)]
    at_200 = [int(d[200, 200][f"lo{k}"]) for k in range(21)]
    for a, b in cells:
        if a < 50 or b > 75:
            continue
        r = d[a, b]
        for k in range(20):
            low = min(100 * int(r[f"lo{i}"]) - 99 * peak[i] for i in (k, k + 1))
            high = max(100 * int(r[f"hi{i}"]) - 99 * at_200[i] for i in (k, k + 1))
            assert low <= high
            data.append(
                [
                    a,
                    b,
                    (start + k) / 160,
                    (start + k + 1) / 160,
                    low,
                    high,
                    "pass" if low >= 0 else "fail" if high < 0 else "open",
                ]
            )
assert witness == {24: 64.0625, 64: 53.125}
assert sum(Fraction(b - a) * Fraction(1, 160) for a, b, *_ in data) == Fraction(25, 4)
print("nominal cells", len(data), Counter(r[-1] for r in data))
for q in (60, 70):
    status = [r[-1] for r in sorted(data, key=lambda t: t[2]) if r[0] <= q < r[1]]
    assert len(status) == 40
    print(
        "fixed setting",
        q,
        [(k, status.count(k)) for k in set(status)],
        "".join(s[0] for s in status),
    )
    assert status == (
        ["pass"] * 40 if q == 70 else sorted(status, key={"fail": 0, "open": 1, "pass": 2}.get)
    )
with (root / "margins.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["q0", "q1", "j0", "j1", "lower_100nV", "upper_100nV", "status"])
    w.writerows(data)

# A child tests only the comparisons that its parent could not settle.
tree = defaultdict(dict)
for item in read("box_refined"):
    r = {k: int(v) for k, v in item.items()}
    assert r["tree"] not in tree[r["box"]]
    tree[r["box"]][r["tree"]] = r
base = defaultdict(dict)
for r in read("box_cover"):
    assert r["model"] == "countertransport" and r["temp"] == "800"
    assert int(r["offset_lo"]) == int(r["offset_hi"]) == 0
    base[int(r["box"])][float(r["q0"]), float(r["q1"])] = r
assert sorted(tree) == sorted(base) == list(range(144))
counts = Counter()
for i, nodes in tree.items():
    d = base[i]
    c = [x for x in d if x[0] < x[1]]
    assert len(c) == 66 and len(d) == 133
    initial = nodes[1]
    assert (initial["nfree"], initial["nall"], initial["test_low"]) == (66, 66, 1)
    assert initial["low"] == 99 * int(d[200, 200]["L24"]) - 100 * int(d[60, 60]["H24"])
    for target, q, ks in [("free", 60, [64]), ("all", 70, range(24, 65))]:
        gap = min(
            100 * int(d[q, q][f"L{k}"]) - 99 * int(d[cell][f"H{k}"]) for cell in c for k in ks
        )
        assert initial[target] == gap
    for n, r in nodes.items():
        assert n == 1 or n // 2 in nodes
        fail = []
        for test, k in [("free", "nfree"), ("all", "nall"), ("low", "test_low")]:
            assert 0 <= r[k] <= (1 if k == "test_low" else 66)
            if not r[k]:
                assert r[test] == 0
            fail.append(r[k] > 0 and r[test] <= 0)
        unresolved = any(fail)
        for child in (2 * n, 2 * n + 1):
            assert (child in nodes) == unresolved
            if child in nodes:
                for flag, k in zip(fail, ["nfree", "nall", "test_low"]):
                    assert (nodes[child][k] > 0) == flag and nodes[child][k] <= r[k]
        if not unresolved:
            counts["leaves"] += 1
        counts["nodes"] += 1
        counts["depth"] = max(counts["depth"], n.bit_length() - 1)
assert counts == {"nodes": 2012, "leaves": 1078, "depth": 7}
print("replayed all 144 roots, checked archived decisions and child coverage", dict(counts))
(summary,) = read("box_summary")
assert [float(summary[k]) for k in ("all_lo", "all_hi", "free_lo", "free_hi")] == [
    witness[24],
    70,
    witness[64],
    60,
]
print(
    "Full box, robust minimum feed at 0.15, 0.40 and all loads:",
    (witness[24], 70),
    (witness[64], 60),
    (witness[24], 70),
)
print("Guaranteed decrease between endpoint minima, sccm >=", witness[24] - 60)
with (root / "brackets.tex").open("w") as f:
    for tag, x in [("Low", witness[24]), ("High", witness[64])]:
        f.write(f"\\def\\{tag}Exact{{{x}}}\n")
        # Round the displayed lower endpoint down, even when the next digit is five.
        label = int(x * 100) / 100
        f.write(f"\\def\\{tag}Label{{{label:.2f}}}\n")
