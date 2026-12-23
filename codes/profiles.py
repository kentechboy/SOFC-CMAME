"""Load the original decimal coefficients without rounding them through floats."""
from pathlib import Path
import csv
NUMERICAL = Path(__file__).resolve().parents[1] / "data" / "numerical"

def profiles(convert=float):
    out = {}
    with (NUMERICAL / "finite_profiles.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            p = out.setdefault(row["model"], {"selected": {"parameters": []}})["selected"]["parameters"]
            assert len(p) == int(row["index"])
            p.append(convert(row["value"]))
    assert set(out) == {"original", "countertransport"}
    assert all(len(m["selected"]["parameters"]) == 13 for m in out.values())
    return out
