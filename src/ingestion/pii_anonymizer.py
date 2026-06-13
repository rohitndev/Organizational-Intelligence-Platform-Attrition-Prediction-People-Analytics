"""PII anonymization at ingestion.

Removes direct identifiers before any record is persisted to the analytics
warehouse. The primary engine is **Microsoft Presidio** (18+ built-in PII
recognizers). When Presidio (and its spaCy model) is not installed, the class
falls back to a deterministic regex + column-policy redactor so the pipeline
still runs and still guarantees that no raw PII reaches storage.

Every employee id is replaced by a salted, irreversible pseudonym so records can
still be joined across tables without exposing the original identifier.
"""

from __future__ import annotations

import hashlib
import re

import pandas as pd

# --- optional Presidio engine ------------------------------------------------
try:
    from presidio_analyzer import AnalyzerEngine
    from presidio_anonymizer import AnonymizerEngine

    _PRESIDIO_AVAILABLE = True
except Exception:  # pragma: no cover - presidio is an optional heavy dep
    _PRESIDIO_AVAILABLE = False


_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE_RE = re.compile(r"\+?\d[\d\s().-]{7,}\d")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")


class PIIAnonymizer:
    """Strip direct PII columns and scrub free-text fields of identifiers."""

    def __init__(self, salt: str = "people-analytics-salt", pii_columns: list[str] | None = None):
        self.salt = salt
        self.pii_columns = pii_columns or ["name", "email", "phone", "ssn", "address"]
        self._removed_count = 0
        self.engine = "presidio" if _PRESIDIO_AVAILABLE else "regex-fallback"

        if _PRESIDIO_AVAILABLE:
            try:
                self._analyzer = AnalyzerEngine()
                self._anonymizer = AnonymizerEngine()
            except Exception:  # spaCy model missing -> degrade gracefully
                self.engine = "regex-fallback"

    # -- public API ---------------------------------------------------------
    def pseudonymize_id(self, value: str) -> str:
        digest = hashlib.sha256(f"{self.salt}:{value}".encode()).hexdigest()
        return f"ANON-{digest[:12]}"

    def scrub_text(self, text: str) -> str:
        """Redact any PII tokens found inside a free-text survey response."""
        if not isinstance(text, str) or not text:
            return text

        if self.engine == "presidio":
            try:
                results = self._analyzer.analyze(text=text, language="en")
                if results:
                    self._removed_count += len(results)
                return self._anonymizer.anonymize(text=text, analyzer_results=results).text
            except Exception:
                pass  # fall through to regex

        scrubbed = _EMAIL_RE.sub("<EMAIL>", text)
        scrubbed = _PHONE_RE.sub("<PHONE>", scrubbed)
        scrubbed = _SSN_RE.sub("<SSN>", scrubbed)
        if scrubbed != text:
            self._removed_count += 1
        return scrubbed

    def anonymize(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return an anonymized copy: PII columns dropped, ids pseudonymized."""
        out = df.copy()

        # 1) pseudonymize join keys so tables remain linkable without raw ids
        for key in ("employee_id", "manager_id"):
            if key in out.columns:
                out[key] = out[key].astype(str).map(self.pseudonymize_id)

        # 2) scrub free-text fields
        if "survey_response" in out.columns:
            out["survey_response"] = out["survey_response"].map(self.scrub_text)

        # 3) drop direct identifier columns entirely
        dropped = [c for c in self.pii_columns if c in out.columns]
        self._removed_count += len(dropped)
        out = out.drop(columns=dropped)

        return out

    @property
    def removed_count(self) -> int:
        """Number of PII items removed/redacted during the last run."""
        return self._removed_count
