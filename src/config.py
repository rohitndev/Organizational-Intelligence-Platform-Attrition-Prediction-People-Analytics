"""Central configuration for the People Analytics platform.

All paths, model parameters, and cloud toggles are resolved here so the rest of
the codebase reads configuration from a single, predictable place. Environment
variables (optionally loaded from a local ``.env`` file) override the defaults,
which keeps secrets and cloud settings out of the source tree.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional: load variables from a local .env file if python-dotenv exists
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - dotenv is optional
    pass


# --------------------------------------------------------------------------- #
# Filesystem layout
# --------------------------------------------------------------------------- #
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "output"
WAREHOUSE_DIR = OUTPUT_DIR / "warehouse"     # anonymized local "warehouse"
REPORTS_DIR = OUTPUT_DIR / "reports"         # coaching reports, audit log
FIGURES_DIR = OUTPUT_DIR / "figures"         # plots for the dashboards
DASHBOARD_DIR = OUTPUT_DIR / "dashboards"    # pyvis / html artefacts

for _d in (DATA_DIR, OUTPUT_DIR, WAREHOUSE_DIR, REPORTS_DIR, FIGURES_DIR, DASHBOARD_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _flag(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class PrivacyConfig:
    """Privacy-first defaults applied across every report."""

    k_anonymity_threshold: int = int(os.getenv("K_ANONYMITY_THRESHOLD", "5"))
    pii_fields: list[str] = field(
        default_factory=lambda: ["name", "email", "phone", "ssn", "address"]
    )
    quasi_identifiers: list[str] = field(
        default_factory=lambda: ["department", "gender", "age_band", "job_level"]
    )


@dataclass
class ModelConfig:
    """Survival / risk model hyper-parameters."""

    flight_risk_horizon_days: int = 90
    cox_penalizer: float = 0.1
    random_state: int = 42


@dataclass
class CloudConfig:
    """Cloud connectivity.

    Every cloud integration is **optional**. When the relevant credentials are
    absent the platform automatically falls back to local storage / local
    inference, so the full pipeline still runs end-to-end offline.
    """

    # Storage warehouse -- GCP BigQuery (primary) ----------------------------
    use_bigquery: bool = _flag("USE_BIGQUERY", False)
    gcp_project_id: str | None = os.getenv("GOOGLE_CLOUD_PROJECT")
    bigquery_dataset: str = os.getenv("BIGQUERY_DATASET", "people_analytics")

    # Storage warehouse -- AWS S3 (alternative) ------------------------------
    use_s3: bool = _flag("USE_S3", False)
    aws_bucket: str | None = os.getenv("AWS_BUCKET")
    aws_region: str = os.getenv("AWS_REGION", "us-east-1")

    # HR Intelligence Agent LLM -- Groq --------------------------------------
    groq_api_key: str | None = os.getenv("GROQ_API_KEY")
    groq_model: str = os.getenv("GROQ_MODEL", "mixtral-8x7b-32768")

    @property
    def groq_enabled(self) -> bool:
        return bool(self.groq_api_key)


@dataclass
class Config:
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    cloud: CloudConfig = field(default_factory=CloudConfig)
    n_employees: int = int(os.getenv("N_EMPLOYEES", "1470"))
    random_state: int = 42


CONFIG = Config()
