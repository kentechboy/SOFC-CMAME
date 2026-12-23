"""Read model coefficients as decimals before applying the requested conversion."""

import csv
from pathlib import Path

NUMERICAL = Path(__file__).resolve().parents[1] / "data" / "numerical"


def profiles(convert=float):
    models = {}
    with (NUMERICAL / "finite_profiles.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            model = models.setdefault(row["model"], {"selected": {"parameters": []}})
            params = model["selected"]["parameters"]
            assert len(params) == int(row["index"])
            params.append(convert(row["value"]))

    assert set(models) == {"original", "countertransport"}
    assert all(len(model["selected"]["parameters"]) == 13 for model in models.values())
    return models
