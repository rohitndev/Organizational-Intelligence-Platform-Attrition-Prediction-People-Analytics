"""Synthetic HRIS generator.

Produces a realistic, fully synthetic Human Resource Information System (HRIS)
export modelled on the structure of the public *IBM HR Analytics Attrition*
dataset (1,470 employees) but enriched with the extra signals this platform
needs: open-text survey responses, PII fields (to exercise the anonymizer), and
demographic quasi-identifiers (to exercise k-anonymity and the fairness audit).

The data is generated deterministically from a seed, so every run is
reproducible and the project requires **no external download** to operate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEPARTMENTS = ["Sales", "Research & Development", "Human Resources", "Engineering", "Customer Success"]
JOB_ROLES = {
    "Sales": ["Sales Executive", "Sales Representative", "Account Manager"],
    "Research & Development": ["Research Scientist", "Laboratory Technician", "Research Director"],
    "Human Resources": ["HR Specialist", "Recruiter", "HR Manager"],
    "Engineering": ["Software Engineer", "Data Engineer", "Engineering Manager"],
    "Customer Success": ["Support Specialist", "Customer Success Manager", "Onboarding Lead"],
}
GENDERS = ["Female", "Male"]
ETHNICITIES = ["Group A", "Group B", "Group C", "Group D"]
EDUCATION_FIELDS = ["Life Sciences", "Medical", "Marketing", "Technical Degree", "Other"]

FIRST_NAMES = ["Alex", "Priya", "Jordan", "Mei", "Sam", "Aisha", "Diego", "Lena", "Omar", "Nina",
               "Ravi", "Sofia", "Liam", "Yara", "Noah", "Zoe", "Ivan", "Tara", "Hugo", "Maya"]
LAST_NAMES = ["Patel", "Nguyen", "Garcia", "Kim", "Okafor", "Silva", "Haddad", "Rossi", "Cohen",
              "Mwangi", "Andersson", "Costa", "Khan", "Dubois", "Reyes", "Park", "Lopez", "Singh"]


# --------------------------------------------------------------------------- #
# Open-text survey response templates (4 engagement dimensions).
# These feed the BERT sentiment + BERTopic theme-discovery pipeline.
# --------------------------------------------------------------------------- #
SURVEY_POSITIVE = [
    "My manager genuinely supports my growth and trusts me with meaningful work.",
    "I feel included in team decisions and my ideas are valued here.",
    "There are clear paths for promotion and I am learning a lot every quarter.",
    "Work-life balance is respected and I rarely feel burned out.",
    "Leadership communicates transparently and I trust where the company is heading.",
]
SURVEY_NEGATIVE = [
    "My manager micromanages everything and I no longer trust their decisions.",
    "I feel isolated from the team and my contributions go unnoticed.",
    "There is no growth path here; I have been in the same role for years.",
    "I am constantly overloaded and completely burned out by the workload.",
    "Compensation feels unfair compared to the market and it is demotivating.",
    "Decisions are made without us and inclusion is just a slogan, not reality.",
]
SURVEY_NEUTRAL = [
    "The role is fine overall, some good weeks and some difficult ones.",
    "I have mixed feelings about growth but my manager is generally reasonable.",
    "Workload is manageable most of the time, occasionally heavy near deadlines.",
]


def _make_email(first: str, last: str, idx: int) -> str:
    return f"{first.lower()}.{last.lower()}{idx}@example-corp.com"


def _make_phone(rng: np.random.Generator) -> str:
    return f"+1-{rng.integers(200, 999)}-{rng.integers(200, 999)}-{rng.integers(1000, 9999)}"


def _make_ssn(rng: np.random.Generator) -> str:
    return f"{rng.integers(100, 999)}-{rng.integers(10, 99)}-{rng.integers(1000, 9999)}"


def generate_hris(n_employees: int = 1470, seed: int = 42) -> pd.DataFrame:
    """Return a synthetic HRIS dataframe with ``n_employees`` rows."""
    rng = np.random.default_rng(seed)

    rows = []
    for i in range(1, n_employees + 1):
        first = rng.choice(FIRST_NAMES)
        last = rng.choice(LAST_NAMES)
        dept = rng.choice(DEPARTMENTS, p=[0.32, 0.30, 0.08, 0.18, 0.12])
        role = rng.choice(JOB_ROLES[dept])
        gender = rng.choice(GENDERS)
        ethnicity = rng.choice(ETHNICITIES, p=[0.4, 0.3, 0.2, 0.1])
        age = int(np.clip(rng.normal(37, 9), 18, 60))
        job_level = int(rng.integers(1, 6))
        tenure_months = int(np.clip(rng.gamma(shape=2.0, scale=24), 1, 480))
        monthly_income = int(np.clip(rng.normal(3000 + job_level * 2500, 1500), 1200, 20000))
        distance_from_home = int(np.clip(rng.exponential(8), 1, 40))
        overtime = bool(rng.random() < 0.28)
        num_companies = int(np.clip(rng.poisson(2), 0, 9))
        years_since_promotion = int(np.clip(rng.poisson(2), 0, 15))
        job_satisfaction = int(rng.integers(1, 5))
        work_life_balance = int(rng.integers(1, 5))

        # ----- latent attrition propensity (drives the survival label) -----
        risk = (
            0.9 * overtime
            + 0.04 * distance_from_home
            + 0.20 * (job_level == 1)
            + 0.15 * num_companies
            + 0.25 * years_since_promotion
            + 0.30 * (4 - job_satisfaction)
            + 0.30 * (4 - work_life_balance)
            - 0.00010 * monthly_income
            - 0.010 * tenure_months
        )
        prob_attrition = 1 / (1 + np.exp(-(risk - 2.2)))
        attrition = int(rng.random() < prob_attrition)

        # survey sentiment correlates (inversely) with attrition risk
        if attrition or rng.random() < prob_attrition:
            survey_text = rng.choice(SURVEY_NEGATIVE)
        elif rng.random() < 0.6:
            survey_text = rng.choice(SURVEY_POSITIVE)
        else:
            survey_text = rng.choice(SURVEY_NEUTRAL)

        # response quarter for trend tracking
        quarter = rng.choice(["2025-Q1", "2025-Q2", "2025-Q3", "2025-Q4"])

        rows.append(
            {
                "employee_id": f"EMP{i:05d}",
                # --- PII (will be stripped by the anonymizer at ingestion) ---
                "name": f"{first} {last}",
                "email": _make_email(first, last, i),
                "phone": _make_phone(rng),
                "ssn": _make_ssn(rng),
                # --- quasi-identifiers / covariates -------------------------
                "department": dept,
                "job_role": role,
                "job_level": job_level,
                "gender": gender,
                "ethnicity": ethnicity,
                "age": age,
                "education_field": rng.choice(EDUCATION_FIELDS),
                "tenure_months": tenure_months,
                "monthly_income": monthly_income,
                "pay_band": min(5, max(1, monthly_income // 4000 + 1)),
                "distance_from_home": distance_from_home,
                "overtime": int(overtime),
                "num_companies_worked": num_companies,
                "years_since_promotion": years_since_promotion,
                "job_satisfaction": job_satisfaction,
                "work_life_balance": work_life_balance,
                # --- survival analysis labels ------------------------------
                "duration_months": tenure_months,
                "attrition": attrition,
                # --- open-text survey response -----------------------------
                "survey_quarter": quarter,
                "survey_response": survey_text,
            }
        )

    df = pd.DataFrame(rows)
    # add an age band quasi-identifier used by k-anonymity / fairness
    df["age_band"] = pd.cut(
        df["age"], bins=[17, 25, 35, 45, 55, 65], labels=["18-25", "26-35", "36-45", "46-55", "56-65"]
    ).astype(str)
    return df


if __name__ == "__main__":  # pragma: no cover - manual smoke test
    sample = generate_hris(20)
    print(sample.head())
    print(f"\nAttrition rate: {sample['attrition'].mean():.1%}")
