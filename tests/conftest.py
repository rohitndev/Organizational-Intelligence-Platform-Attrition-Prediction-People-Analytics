"""Shared pytest fixtures and path setup."""

import sys
from pathlib import Path

import pytest

# ensure the project root is importable when running `pytest` from anywhere
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.synthetic_hris import generate_hris  # noqa: E402
from data.calendar_simulator import simulate_calendar  # noqa: E402


@pytest.fixture(scope="session")
def hris():
    return generate_hris(n_employees=120, seed=7)


@pytest.fixture(scope="session")
def calendar(hris):
    return simulate_calendar(hris, n_meetings=400, seed=7)
