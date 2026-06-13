"""HRIS data loader.

Loads employee records and calendar metadata. In production this layer would
read from a Google Sheets HRIS export and Typeform survey responses; for a
self-contained, reproducible run it generates synthetic-but-realistic data via
the bundled generators. If a CSV is dropped into ``data/`` (for example the
public IBM HR Analytics dataset) it is preferred automatically.
"""

from __future__ import annotations

import pandas as pd

from src.config import CONFIG, DATA_DIR
from data.synthetic_hris import generate_hris
from data.calendar_simulator import simulate_calendar


def load_hris(n_employees: int | None = None, seed: int = 42) -> pd.DataFrame:
    """Load the raw (pre-anonymization) HRIS dataframe.

    A ``data/hris.csv`` file, if present, takes priority over generated data so
    teams can plug in a real export without touching code.
    """
    csv_path = DATA_DIR / "hris.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path)

    n = n_employees or CONFIG.n_employees
    return generate_hris(n_employees=n, seed=seed)


def load_calendar(employees: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Load calendar co-attendance metadata for the given employees."""
    csv_path = DATA_DIR / "calendar.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path)

    return simulate_calendar(employees, n_meetings=max(2000, len(employees) * 3), seed=seed)
