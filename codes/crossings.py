"""Voltage crossings in sweep order, including reversals of the current ramp."""

import numpy as np

GRID = np.linspace(0.15, 0.40, 101)
FLOWS = np.array([10.0, 20.0, 50.0, 100.0, 200.0])


def _intersections(j, v, target):
    for k, (left, right) in enumerate(zip(j[:-1], j[1:])):
        if left == right:
            # A flat segment can have two different voltages at the same current.
            if target == left:
                yield float(k), float(v[k])
                yield float(k + 1), float(v[k + 1])
        elif min(left, right) <= target <= max(left, right):
            weight = (target - left) / (right - left)
            yield k + weight, float(v[k] + weight * (v[k + 1] - v[k]))


def crossings(j, v, grid=GRID):
    j = np.asarray(j, float)
    v = np.asarray(v, float)
    output = []
    for target in grid:
        positions, voltages = [], []
        for pos, voltage in _intersections(j, v, target):
            # Adjacent segments share their endpoint.
            if not positions or abs(pos - positions[-1]) > 1e-10:
                positions.append(pos)
                voltages.append(voltage)

        if not positions:
            raise ValueError(f"No acquisition crossing at current {target}")
        values = np.array(voltages)
        output.append(
            {
                "current_A_cm2": float(target),
                "lower_V": float(values.min()),
                "upper_V": float(values.max()),
                "first_V": float(values[0]),
                "last_V": float(values[-1]),
                "crossings": len(positions),
                "positions": positions,
                "voltages": values.tolist(),
            }
        )
    return output


def margins(lower, upper, eta):
    lower = np.asarray(lower)
    upper = np.asarray(upper)
    assert np.all(lower > 0) and np.all(upper >= lower)

    # A feed competes only with the other feeds, never with its own upper limit.
    worst = np.array([v - eta * np.max(np.delete(upper, i)) for i, v in enumerate(lower)])
    best = np.array([upper[i] - eta * np.max(np.delete(lower, i)) for i in range(len(lower))])
    eligible = [i for i, gap in enumerate(worst) if gap >= 0 and np.all(best[:i] < 0)]
    minimum = eligible[0] if eligible else None
    return worst, best, minimum


def score_choice(lower, upper, chosen, eta):
    worst, best, minimum = margins(lower, upper, eta)
    i = int(chosen)
    return {
        "guaranteed": bool(worst[i] >= 0),
        "definite_failure": bool(best[i] < 0),
        "ambiguous": bool(worst[i] < 0 and best[i] >= 0),
        "worst_retained_ratio": float(lower[i] / max(lower[i], max(np.delete(upper, i)))),
        "minimum_certified": minimum is not None,
        "minimum_index": minimum,
        "exact_certified": minimum == i if minimum is not None else None,
        "excess_on_certified_sccm": max(0.0, FLOWS[i] - FLOWS[minimum])
        if minimum is not None
        else None,
    }
