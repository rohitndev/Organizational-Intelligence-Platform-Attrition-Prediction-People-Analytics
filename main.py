"""Organizational Intelligence Platform — command-line entrypoint.

Runs the full People Analytics pipeline and prints a privacy-first summary to
the terminal. Examples:

    python main.py                 # full run with dashboards
    python main.py --no-dashboards # skip figure rendering (faster)
    python main.py --employees 500 # generate a 500-person synthetic org
    python main.py --show-brief Engineering   # print one coaching brief
"""

from __future__ import annotations

import argparse
import os
import sys

from src.config import CONFIG, OUTPUT_DIR


def _hr(char: str = "=") -> str:
    return char * 70


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Organizational Intelligence Platform: Attrition Prediction & People Analytics",
    )
    parser.add_argument("--employees", type=int, default=None, help="number of synthetic employees")
    parser.add_argument("--no-dashboards", action="store_true", help="skip dashboard rendering")
    parser.add_argument("--show-brief", type=str, default=None, help="print the coaching brief for a team")
    parser.add_argument("--quiet", action="store_true", help="suppress step-by-step logs")
    args = parser.parse_args(argv)

    if args.employees:
        os.environ["N_EMPLOYEES"] = str(args.employees)
        CONFIG.n_employees = args.employees

    from src.pipeline import run_pipeline  # imported late so env overrides apply

    print(_hr())
    print("  ORGANIZATIONAL INTELLIGENCE PLATFORM")
    print("  Attrition Prediction & People Analytics")
    print(_hr())

    result = run_pipeline(generate_dashboards=not args.no_dashboards, verbose=not args.quiet)

    # ---- Summary --------------------------------------------------------
    print("\n" + _hr())
    print("  RUN SUMMARY")
    print(_hr())
    conc = f"{result.concordance:.3f}" if result.concordance is not None else "n/a"
    rows = [
        ("Employees analyzed", result.n_employees),
        ("PII items removed", result.pii_removed),
        ("k-anon rows suppressed (group reports)", result.k_suppressed_rows),
        ("Warehouse backend", result.warehouse_backend),
        ("Sentiment engine", result.sentiment_engine),
        ("Topic engine", result.topic_engine),
        ("Survival model", result.cox_engine),
        ("Concordance index", conc),
        ("HR agent engine", result.agent_engine),
        ("Isolated employees (ONA)", result.isolated_count),
        ("High flight-risk employees", result.high_risk_count),
        ("Fairness bias flags", result.fairness_summary.get("bias_flags", 0)),
        ("Coaching briefs generated", len(result.briefs)),
    ]
    for label, value in rows:
        print(f"  {label:<42} : {value}")

    # ---- Org health table ----------------------------------------------
    if not result.org_health.empty:
        print("\n" + _hr("-"))
        print("  ORG HEALTH SCORE BY TEAM (k-anonymized, lower = needs attention)")
        print(_hr("-"))
        for _, r in result.org_health.iterrows():
            bar = "#" * int(r["org_health_score"] / 5)
            print(f"  {r['department']:<26} {r['org_health_score']:>5.1f}  {bar}")

    # ---- Discovered themes ---------------------------------------------
    if not result.themes.empty:
        print("\n" + _hr("-"))
        print("  TOP SURVEY THEMES (unsupervised)")
        print(_hr("-"))
        for _, r in result.themes.head(5).iterrows():
            print(f"  [{r['size']:>4} responses] {r['keywords']}")

    # ---- Optional single brief -----------------------------------------
    if args.show_brief:
        brief = result.briefs.get(args.show_brief)
        print("\n" + _hr())
        if brief:
            print(brief)
        else:
            print(f"  No brief for team '{args.show_brief}'. Available: {list(result.briefs)}")

    print("\n" + _hr())
    print(f"  Done. Artefacts written under: {OUTPUT_DIR}")
    print(f"  - Coaching briefs & audit log : {OUTPUT_DIR / 'reports'}")
    print(f"  - Dashboard figures           : {OUTPUT_DIR / 'figures'}")
    print(f"  - Interactive ONA network     : {OUTPUT_DIR / 'dashboards'}")
    print(f"  - Anonymized warehouse        : {OUTPUT_DIR / 'warehouse'}")
    print(_hr())
    return 0


if __name__ == "__main__":
    sys.exit(main())
