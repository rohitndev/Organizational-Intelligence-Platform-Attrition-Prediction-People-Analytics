"""Calendar metadata simulator.

Organizational Network Analysis (ONA) is built from *calendar metadata only* —
who attended a meeting together, never the meeting content. This module
simulates that metadata: a list of meetings, each with a set of attendee
employee ids. Employees in the same department collaborate more often, and a
configurable fraction of employees are deliberately under-connected so the
isolation detector has signal to find.

No email bodies, subjects, or documents are ever generated or stored — strictly
co-attendance edges, consistent with the platform's privacy-first design.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_calendar(
    employees: pd.DataFrame,
    n_meetings: int = 4000,
    isolation_fraction: float = 0.12,
    seed: int = 42,
) -> pd.DataFrame:
    """Return a long-format dataframe of (meeting_id, employee_id) co-attendance."""
    rng = np.random.default_rng(seed)
    emp_ids = employees["employee_id"].to_numpy()
    dept_by_emp = dict(zip(employees["employee_id"], employees["department"]))

    # mark a fraction of employees as "isolated" -> rarely invited
    n_isolated = int(len(emp_ids) * isolation_fraction)
    isolated = set(rng.choice(emp_ids, size=n_isolated, replace=False))

    # group employees by department for realistic clustering
    by_dept: dict[str, list[str]] = {}
    for emp in emp_ids:
        by_dept.setdefault(dept_by_emp[emp], []).append(emp)
    departments = list(by_dept.keys())

    records: list[dict] = []
    for m in range(n_meetings):
        # most meetings are intra-department; some are cross-department
        if rng.random() < 0.8:
            dept = rng.choice(departments)
            pool = by_dept[dept]
        else:
            pool = list(emp_ids)

        size = int(np.clip(rng.poisson(4) + 2, 2, 9))
        if len(pool) < size:
            size = len(pool)

        # weight selection so isolated employees are rarely chosen
        weights = np.array([0.15 if e in isolated else 1.0 for e in pool], dtype=float)
        weights /= weights.sum()
        attendees = rng.choice(pool, size=size, replace=False, p=weights)

        meeting_id = f"MTG{m:06d}"
        for emp in attendees:
            records.append({"meeting_id": meeting_id, "employee_id": emp})

    return pd.DataFrame.from_records(records)


if __name__ == "__main__":  # pragma: no cover
    from synthetic_hris import generate_hris

    emps = generate_hris(50)
    cal = simulate_calendar(emps, n_meetings=200)
    print(cal.head())
    print(f"\nMeetings: {cal['meeting_id'].nunique()}, attendance rows: {len(cal)}")
