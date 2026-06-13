"""Privacy guarantees: PII removal and k-anonymity enforcement."""

from src.ingestion import PIIAnonymizer, KAnonymityEnforcer


def test_pii_columns_are_dropped(hris):
    anon = PIIAnonymizer(pii_columns=["name", "email", "phone", "ssn"]).anonymize(hris)
    for col in ("name", "email", "phone", "ssn"):
        assert col not in anon.columns, f"{col} leaked into anonymized output"


def test_employee_ids_are_pseudonymized(hris):
    anonymizer = PIIAnonymizer()
    anon = anonymizer.anonymize(hris)
    assert anon["employee_id"].str.startswith("ANON-").all()
    # deterministic: same input id -> same pseudonym
    first_id = hris["employee_id"].iloc[0]
    assert anonymizer.pseudonymize_id(first_id) == anonymizer.pseudonymize_id(first_id)


def test_free_text_pii_is_scrubbed():
    anonymizer = PIIAnonymizer()
    scrubbed = anonymizer.scrub_text("Reach me at john.doe@example.com or +1-555-123-4567")
    assert "john.doe@example.com" not in scrubbed
    assert "555-123-4567" not in scrubbed


def test_k_anonymity_suppresses_small_groups(hris):
    enforcer = KAnonymityEnforcer(k=5, quasi_identifiers=["department", "gender", "age_band"])
    safe = enforcer.enforce(hris)
    sizes = safe.groupby(["department", "gender", "age_band"], observed=True).size()
    assert (sizes >= 5).all(), "a group smaller than k survived enforcement"


def test_safe_aggregate_never_exposes_small_groups(hris):
    enforcer = KAnonymityEnforcer(k=5, quasi_identifiers=["department"])
    agg = enforcer.safe_aggregate(hris, by=["department"], value_cols=["monthly_income"])
    assert (agg["group_size"] >= 5).all()
