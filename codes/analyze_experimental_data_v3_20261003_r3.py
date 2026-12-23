from pathlib import Path

import pandas as pd

COLS = {
    "Voltage(V)": "voltage_V",
    "Current(A)": "current_A",
    "Current_density(A cm-2)": "current_density_A_cm2",
    "Power_density(W cm-2)": "power_density_W_cm2",
}


def load_curve(path: Path):
    frame = pd.read_csv(path).rename(columns=COLS)
    if set(frame.columns) != set(COLS.values()):
        raise ValueError(f"Unexpected columns in {path}: {list(frame.columns)}")
    return (
        frame[list(COLS.values())]
        .apply(pd.to_numeric, errors="coerce")
        .dropna()
        .reset_index(drop=True)
    )
