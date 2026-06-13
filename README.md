# Organizational Intelligence Platform: Attrition Prediction & People Analytics

*Social Eagle*

```text
💡 Click "⋮≡" at top right to show the table of contents.
```

## **Project Overview**

![project-overview](./screenshots/project-overview.jpeg)

This is an **end-to-end People Analytics platform** for HR and organizational
leaders that predicts employee attrition *before* it happens and turns raw HR
signals into confidential, evidence-based manager coaching — while keeping
individual data private at every step.

**The platform was built to demonstrate the full lifecycle of a privacy-first
people-analytics product** — from ingesting HRIS exports, survey responses, and
calendar metadata, through PII anonymization and k-anonymity enforcement, to
survival modelling, survey NLP, organizational network analysis, fairness
auditing, and an LLM-powered HR Intelligence Agent. It combines four techniques
that rarely appear together:

- **Cox Proportional Hazard survival analysis** to model *time-to-resign* (a 90-day
  flight-risk window), not just *who* will resign.
- **BERT sentiment + BERTopic** to score open-text survey responses on manager
  trust, growth, inclusion, and burnout, and to surface emerging concern themes.
- **Organizational Network Analysis (ONA)** built from calendar *metadata only*,
  to detect collaboration isolation — a leading attrition indicator.
- **A LangChain HR Intelligence Agent** that synthesizes all of the above into a
  confidential manager coaching brief with specific intervention steps.

## **Table of Contents**:

*(latest revised: June 2026)*
1. [Setting up Local Environment](#1-setting-up-local-environment)
    - 1.1 [Clone and Create the Virtual Environment](#11-clone-and-create-the-virtual-environment)
    - 1.2 [Installing Dependencies (Core + Optional)](#12-installing-dependencies-core--optional)
    - 1.3 [Configuration and Environment Variables](#13-configuration-and-environment-variables)
2. [**Cloud Infrastructure and Authentication**](#2-cloud-infrastructure-and-authentication)
    - 2.1 [GCP BigQuery Warehouse](#21-gcp-bigquery-warehouse)
    - 2.2 [AWS S3 Alternative Backend](#22-aws-s3-alternative-backend)
    - 2.3 [Groq API for the HR Intelligence Agent](#23-groq-api-for-the-hr-intelligence-agent)
    - 2.4 [Graceful Fallback Design](#24-graceful-fallback-design)
3. [Data Ingestion and Privacy Pipeline](#3-data-ingestion-and-privacy-pipeline)
    - 3.1 [HRIS, Surveys, and Calendar Metadata](#31-hris-surveys-and-calendar-metadata)
    - 3.2 [PII Anonymization with Presidio](#32-pii-anonymization-with-presidio)
    - 3.3 [k-Anonymity Enforcement](#33-k-anonymity-enforcement)
    - 3.4 [Anonymized Analytics Warehouse](#34-anonymized-analytics-warehouse)
    - 3.5 [Privacy Audit Log](#35-privacy-audit-log)
4. [Running the Platform and Visualization](#4-running-the-platform-and-visualization)
    - 4.1 [Running the Pipeline](#41-running-the-pipeline)
    - 4.2 [Dashboards and ONA Network Visualization](#42-dashboards-and-ona-network-visualization)
    - 4.3 [Power BI / Looker Studio Dashboard](#43-power-bi--looker-studio-dashboard)
5. [Models and Intelligence](#5-models-and-intelligence)
    - 5.1 [Cox PH Survival and 90-Day Flight Risk](#51-cox-ph-survival-and-90-day-flight-risk)
    - 5.2 [BERT Survey Sentiment (Four Dimensions)](#52-bert-survey-sentiment-four-dimensions)
    - 5.3 [BERTopic Theme Discovery](#53-bertopic-theme-discovery)
    - 5.4 [Organizational Network Analysis (ONA)](#54-organizational-network-analysis-ona)
    - 5.5 [Org Health Score](#55-org-health-score)
    - 5.6 [Fairness Audit](#56-fairness-audit)
    - 5.7 [HR Intelligence Agent](#57-hr-intelligence-agent)
6. [**Productionization, MLOps and CI/CD**](#6-productionization-mlops-and-cicd)
    - 6.1 [Project Structure](#61-project-structure)
    - 6.2 [Unit, Privacy, and Fairness Tests](#62-unit-privacy-and-fairness-tests)
    - 6.3 [Model Tracking and Retraining](#63-model-tracking-and-retraining)
    - 6.4 [CI/CD Workflow](#64-cicd-workflow)
7. [Conclusion](#7-conclusion)
8. [Appendix](#8-appendix)
    - 8.1 [Designs Gallery](#81-designs-gallery)

Datasets: [IBM HR Analytics Attrition Dataset - Kaggle](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset), [Employee Satisfaction Index Dataset - Kaggle](https://www.kaggle.com/datasets/ayushtankha/70k-job-applicants-data-human-resource) — plus the bundled synthetic HRIS and calendar-metadata generators (no download required to run).

## Prerequisites:

- Python (`>=3.9,<3.13`) with `venv`
- (Optional) A GCP account with BigQuery enabled — for the cloud warehouse
- (Optional) An AWS account with an S3 bucket — alternative cloud warehouse
- (Optional) A [Groq API key](https://console.groq.com/) — for the LLM HR agent
- (Optional) `make`

*All cloud credentials are kept out of the repo via `.env` and `.gitignore`.*

## 1. Setting up Local Environment

Clone this repository and use it as the root working directory. The platform is
fully runnable **offline** — it ships with synthetic data generators, and every
cloud/heavy ML component degrades gracefully to a local implementation, so you
get a complete end-to-end run with just the core dependencies.

### 1.1 Clone and Create the Virtual Environment

The project uses Python's built-in `venv` for an isolated, reproducible
environment.

```bash
# clone
git clone https://github.com/<your-account>/organizational-intelligence-platform.git
cd organizational-intelligence-platform

# create and activate a virtual environment
python -m venv venv

# Windows (PowerShell)
./venv/Scripts/Activate.ps1
# Windows (cmd)
venv\Scripts\activate.bat
# macOS / Linux
source venv/bin/activate
```

### 1.2 Installing Dependencies (Core + Optional)

Install the **core** dependencies — this is all you need for a complete run:

```bash
pip install -r requirements.txt
```

The [requirements.txt](./requirements.txt) covers pandas, scikit-learn,
NetworkX, lifelines, matplotlib, and pyvis. Optionally, install the
production-grade engines from [requirements-optional.txt](./requirements-optional.txt)
to upgrade individual stages (Presidio, HuggingFace BERT, BERTopic, Aequitas,
LangChain + Groq, BigQuery/S3 clients):

```bash
# optional — upgrades stages from their built-in fallbacks to full engines
pip install -r requirements-optional.txt

# Presidio additionally needs a spaCy language model
python -m spacy download en_core_web_lg
```

***Note:*** The platform auto-detects which engines are installed. Each stage
prints the engine it used (e.g. `Sentiment engine: bert` vs
`lexicon-fallback`), so you always know what ran.

### 1.3 Configuration and Environment Variables

All configuration lives in [src/config.py](./src/config.py) and is overridable
via environment variables (loaded from a local `.env` file). Copy the template
to get started:

```bash
cp .env.example .env
```

The `.env` template ([.env.example](./.env.example)) exposes:

```bash
# Synthetic data
N_EMPLOYEES=1470

# Privacy
K_ANONYMITY_THRESHOLD=5

# GCP BigQuery warehouse (primary)
USE_BIGQUERY=false
GOOGLE_CLOUD_PROJECT=<your-gcp-project>
BIGQUERY_DATASET=people_analytics

# AWS S3 warehouse (alternative)
USE_S3=false
AWS_BUCKET=<your-bucket>
AWS_REGION=us-east-1

# HR Intelligence Agent (Groq / Mixtral)
GROQ_API_KEY=<your-groq-key>
GROQ_MODEL=mixtral-8x7b-32768
```

***Note:*** With **none** of these set, the platform still runs fully — it writes
to a local parquet warehouse and uses template-based coaching. The variables
only switch on the cloud / LLM integrations.

## 2. Cloud Infrastructure and Authentication

The platform is **cloud-connectable but cloud-optional**. The architecture
targets GCP BigQuery as the anonymized analytics warehouse, AWS S3 as an
alternative backend, and Groq (Mixtral) for the HR Intelligence Agent. The
storage backend is selected automatically from configuration in
[src/storage/warehouse.py](./src/storage/warehouse.py), and the LLM client in
[src/agent/groq_client.py](./src/agent/groq_client.py).

![authentication-overview](./screenshots/authentication-overview.jpeg)

### 2.1 GCP BigQuery Warehouse

BigQuery is the primary anonymized warehouse. To enable it:

1. Create a GCP project and enable the BigQuery API.
2. Authenticate locally with Application Default Credentials (ADC):

```bash
# interactive login (human-in-the-loop)
gcloud auth application-default login

# set the active project
gcloud config set project <your-gcp-project>
```

3. Set the environment variables and install the client:

```bash
# in .env
USE_BIGQUERY=true
GOOGLE_CLOUD_PROJECT=<your-gcp-project>
BIGQUERY_DATASET=people_analytics
```

```bash
pip install pandas-gbq google-cloud-bigquery
```

On the next run, the anonymized tables (`employee_scores`, `org_health`,
`survey_themes`, `fairness_report`) are written to BigQuery instead of local
parquet. Only **anonymized** data ever leaves the machine.

### 2.2 AWS S3 Alternative Backend

For teams on AWS, the same anonymized tables can be written to S3 as parquet:

```bash
# in .env
USE_S3=true
AWS_BUCKET=<your-bucket>
AWS_REGION=us-east-1
```

```bash
pip install s3fs
```

AWS credentials are read from the standard AWS credential chain
(`AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`, profile, or instance role), so
no secrets are hard-coded. See [src/storage/warehouse.py](./src/storage/warehouse.py).

### 2.3 Groq API for the HR Intelligence Agent

The HR Intelligence Agent uses Groq's Mixtral model (via LangChain) to draft the
coaching narrative. Provide a key to enable it:

```bash
# in .env
GROQ_API_KEY=<your-groq-key>
GROQ_MODEL=mixtral-8x7b-32768
```

```bash
pip install langchain langchain-groq groq
```

When a key is present, the agent engine reports `groq-mixtral`; otherwise it uses
the evidence-based template engine. See [src/agent/hr_agent.py](./src/agent/hr_agent.py).

### 2.4 Graceful Fallback Design

Every external integration is wrapped so a missing credential or library never
breaks the run:

| Stage | Cloud / heavy engine | Local fallback |
| --- | --- | --- |
| Warehouse | GCP BigQuery / AWS S3 | Local parquet (`output/warehouse/`) |
| PII removal | Microsoft Presidio | Deterministic regex redactor |
| Sentiment | HuggingFace BERT | Lexicon-based scorer |
| Topics | BERTopic | TF-IDF + KMeans |
| Survival | lifelines Cox PH | Logistic-regression hazard surrogate |
| Fairness | Aequitas | Four-fifths disparity calculator |
| HR agent | LangChain + Groq (Mixtral) | Evidence-based templates |

This is what makes the project **"connect to the cloud if available, run locally
if not"** — the design goal called out in the architecture.

## 3. Data Ingestion and Privacy Pipeline

The ingestion layer turns raw HR signals into an **anonymized** analytics-ready
dataset. Privacy controls are applied *before* anything is persisted.

![data-flow](./screenshots/data-flow.jpeg)

### 3.1 HRIS, Surveys, and Calendar Metadata

The loader ([src/ingestion/hris_loader.py](./src/ingestion/hris_loader.py))
reads three sources. In production these are a Google Sheets HRIS export and
Typeform survey responses; for a self-contained run they are generated by
[data/synthetic_hris.py](./data/synthetic_hris.py) and
[data/calendar_simulator.py](./data/calendar_simulator.py). Drop a real
`data/hris.csv` (e.g. the IBM HR dataset) in and it is used automatically.

- **HRIS records** — tenure, pay band, job level, overtime, satisfaction, plus
  demographic quasi-identifiers.
- **Open-text survey responses** — used by the sentiment + theme NLP.
- **Calendar metadata** — *co-attendance only* (who shared a meeting), never the
  meeting content, consistent with the privacy-first design.

### 3.2 PII Anonymization with Presidio

Direct identifiers are removed at the ingestion boundary by
[src/ingestion/pii_anonymizer.py](./src/ingestion/pii_anonymizer.py):

- Columns `name`, `email`, `phone`, `ssn`, `address` are **dropped**.
- Join keys (`employee_id`, `manager_id`) are replaced with salted, irreversible
  SHA-256 pseudonyms so tables stay linkable without exposing the original id.
- Free-text survey responses are scrubbed of emails / phones / SSNs (Presidio's
  18+ recognizers when installed, regex otherwise).

![privacy-layer](./screenshots/privacy-layer.jpeg)

### 3.3 k-Anonymity Enforcement

Any group-level report must satisfy **k-anonymity (k ≥ 5)**: every combination of
quasi-identifiers (department, gender, age band, job level) must contain at least
5 individuals, or the group is suppressed. See
[src/ingestion/k_anonymity.py](./src/ingestion/k_anonymity.py) and the full
[k-anonymity specification](./docs/k_anonymity_spec.md).

```python
from src.ingestion import KAnonymityEnforcer

enforcer = KAnonymityEnforcer(k=5)
safe = enforcer.safe_aggregate(df, by=["department"], value_cols=["monthly_income"])
# groups with fewer than 5 members are dropped entirely — never rounded or noised
```

### 3.4 Anonymized Analytics Warehouse

Only anonymized tables are persisted, via
[src/storage/warehouse.py](./src/storage/warehouse.py). The backend is BigQuery,
S3, or local parquet depending on configuration (see
[Section 2.4](#24-graceful-fallback-design)). Tables written each run:
`employee_scores`, `org_health`, `survey_themes`, `fairness_report`.

### 3.5 Privacy Audit Log

Every data access, PII-removal confirmation, and k-anonymity suppression event is
recorded as an append-only JSON line by
[src/privacy/audit_log.py](./src/privacy/audit_log.py), producing the evidence
trail described in the [privacy design document](./docs/privacy_design.md):

```json
{"timestamp": "2026-06-05T...", "action": "pii_removal", "detail": "PII removed via presidio", "items_removed": 5}
{"timestamp": "2026-06-05T...", "action": "k_anonymity", "detail": "...", "suppressed_groups": 12}
```

## 4. Running the Platform and Visualization

### 4.1 Running the Pipeline

Run the full workflow with a single command. The orchestrator is
[src/pipeline.py](./src/pipeline.py), driven by the CLI in
[main.py](./main.py):

```bash
# full run with dashboards
python main.py

# faster run on a smaller synthetic org, no figures
python main.py --employees 400 --no-dashboards

# print one team's confidential coaching brief
python main.py --show-brief Engineering
```

The run prints a privacy-first summary to the terminal — engines used,
flight-risk counts, isolation counts, fairness flags, and a per-team Org Health
Score.

![pipeline-terminal](./screenshots/pipeline-terminal.jpeg)

### 4.2 Dashboards and ONA Network Visualization

Dashboard artefacts are generated by
[dashboards/visualize.py](./dashboards/visualize.py) into `output/figures/` and
an interactive ONA network into `output/dashboards/ona_network.html` (pyvis).
The figures include the Cox survival curve, the flight-risk heatmap, the
sentiment trends, the theme chart, and the fairness chart.

![ona-network](./screenshots/ona-network.jpeg)

### 4.3 Power BI / Looker Studio Dashboard

The anonymized warehouse tables in `output/warehouse/*.parquet` connect directly
to **Power BI** or **Looker Studio** for the HR-facing dashboard (flight-risk
heatmap by department, ONA visualization, and sentiment trend by quarter).

To connect a parquet table in Power BI: `Get Data` → search `Parquet` →
`Connect` → enter `file:///D:/.../output/warehouse/employee_scores.parquet`.

![powerbi-dashboard](./screenshots/powerbi-dashboard.jpeg)

## 5. Models and Intelligence

### 5.1 Cox PH Survival and 90-Day Flight Risk

The core model ([src/models/cox_model.py](./src/models/cox_model.py)) is a Cox
Proportional Hazard survival model (lifelines). It is trained on tenure
(duration) and attrition (event) using covariates that blend HRIS features, ONA
isolation, and survey sentiment, and produces a **90-day flight-risk
probability** per employee plus a Low/Medium/High band.

- Survival analysis models *time-to-resign*, enabling intervention weeks before a
  predicted departure.
- Per-employee relative hazard is scaled by the population base rate to produce
  an interpretable, well-spread 90-day risk score.
- A logistic-regression hazard surrogate is used automatically if lifelines is
  unavailable.

A typical run reports a **concordance index ≈ 0.81**.

![cox-survival-curve](./screenshots/cox-survival-curve.jpeg)

### 5.2 BERT Survey Sentiment (Four Dimensions)

[src/nlp/sentiment.py](./src/nlp/sentiment.py) scores each open-text response on
four attrition-driving dimensions — **manager trust, growth, inclusion, and
burnout** — oriented so higher always means healthier. The primary engine is a
HuggingFace BERT sentiment model, with a transparent lexicon scorer as fallback.

![sentiment-trends](./screenshots/sentiment-trends.jpeg)

### 5.3 BERTopic Theme Discovery

[src/nlp/topic_model.py](./src/nlp/topic_model.py) performs unsupervised theme
discovery to surface emerging concerns (e.g. a growing "compensation
unfairness" cluster). BERTopic is the primary engine; a TF-IDF + KMeans model is
the fallback. Trends are tracked quarter-over-quarter by
[src/nlp/theme_tracker.py](./src/nlp/theme_tracker.py).

![bertopic-themes](./screenshots/bertopic-themes.jpeg)

### 5.4 Organizational Network Analysis (ONA)

ONA is built from calendar co-attendance metadata only:

- [src/ona/graph_builder.py](./src/ona/graph_builder.py) builds a weighted
  collaboration graph (NetworkX).
- [src/ona/centrality.py](./src/ona/centrality.py) computes degree, betweenness,
  and eigenvector centrality (betweenness is k-sampled on large graphs for speed).
- [src/ona/isolation.py](./src/ona/isolation.py) combines these into an
  `isolation_score`; peripheral employees are flagged — a leading attrition
  indicator that often beats engagement surveys alone.

### 5.5 Org Health Score

[src/models/flight_risk.py](./src/models/flight_risk.py) combines flight risk,
sentiment, and ONA isolation into a single team-level **Org Health Score**
(0–100). Every team aggregate passes through the k-anonymity enforcer, so no team
smaller than `k` is ever exposed.

![flight-risk-heatmap](./screenshots/flight-risk-heatmap.jpeg)

### 5.6 Fairness Audit

[src/models/fairness.py](./src/models/fairness.py) audits whether high-risk
flagging rates differ across protected attributes (gender, age band, ethnicity)
using the **four-fifths rule**. Aequitas is the primary engine; a transparent
disparity calculator is the fallback. Any group below the 0.8 disparity ratio is
surfaced for human review.

![fairness-audit](./screenshots/fairness-audit.jpeg)

### 5.7 HR Intelligence Agent

[src/agent/hr_agent.py](./src/agent/hr_agent.py) synthesizes flight risk, ONA
isolation, and sentiment themes into a **confidential, evidence-based manager
coaching brief** per team — built only from k-anonymized signals. With a Groq key
it uses Mixtral via LangChain; otherwise it composes from the evidence-based
templates in [src/agent/templates.py](./src/agent/templates.py).

<details><summary>Example coaching brief (template engine)</summary>
<p>

```text
CONFIDENTIAL — Manager Coaching Brief
=====================================
Team: Engineering
Anonymized cohort reference: COHORT-729BB48D
Prepared by: HR Intelligence Agent (data-driven, individual data not exposed)

Summary
-------
Team 'Engineering' shows an average 90-day flight risk of 52% with 36% of
members in the high-risk band ...

Recommended interventions
-------------------------
1. Schedule a confidential stay-conversation within the next two weeks ...
```

</p>
</details>

![coaching-brief](./screenshots/coaching-brief.jpeg)

## 6. Productionization, MLOps and CI/CD

![mlops-architecture](./screenshots/mlops-architecture.jpeg)

### 6.1 Project Structure

The repository follows a clean, modular layout — one package per concern, with a
single orchestrator and a thin CLI:

```text
organizational-intelligence-platform/
├── src/
│   ├── config.py                  # central config, cloud toggles, paths
│   ├── pipeline.py                # end-to-end orchestrator
│   ├── ingestion/                 # HRIS loader, Presidio PII anonymizer, k-anonymity
│   ├── nlp/                       # BERT sentiment, BERTopic themes, theme tracker
│   ├── ona/                       # NetworkX graph builder, centrality, isolation
│   ├── models/                    # Cox PH model, flight-risk/org-health, fairness
│   ├── agent/                     # LangChain HR agent, templates, Groq client
│   ├── storage/                   # BigQuery / S3 / local parquet warehouse
│   └── privacy/                   # append-only privacy audit log
├── data/                          # synthetic HRIS + calendar generators
├── dashboards/                    # plots + pyvis ONA visualization
├── tests/                         # privacy, model, and fairness tests
├── docs/                          # privacy design, k-anonymity spec, ethics
├── output/                        # generated artefacts (warehouse, figures, reports)
├── main.py                        # CLI entrypoint
├── requirements.txt               # core dependencies
├── requirements-optional.txt      # optional production engines
├── .env.example                   # configuration template
├── README.md
└── LICENSE
```

### 6.2 Unit, Privacy, and Fairness Tests

The test suite ([tests/](./tests/)) covers the guarantees that matter most:

- [tests/test_privacy.py](./tests/test_privacy.py) — PII columns are dropped,
  ids are pseudonymized, free-text PII is scrubbed, and k-anonymity suppresses
  small groups.
- [tests/test_models.py](./tests/test_models.py) — ONA isolation scores are in
  range, flight risk is a valid probability, the survival curve is monotonic, and
  Org Health respects k-anonymity.
- [tests/test_fairness.py](./tests/test_fairness.py) — sentiment dimensions and
  the fairness report have the expected structure.

```bash
pytest -q
# 13 passed
```

### 6.3 Model Tracking and Retraining

The architecture provisions **MLflow** for tracking the Cox model's concordance
index and retraining history, with a monthly Cloud Scheduler retrain on new
attrition events. The Cox model exposes `concordance_` after `fit()` so it can be
logged to any tracking backend.

### 6.4 CI/CD Workflow

The intended CI/CD (GitHub Actions) runs the test suite — including the
**privacy and fairness tests** — on every pull request, and can deploy the
dashboard / refresh the warehouse on merge. Because the full pipeline runs
offline with the core dependencies, CI needs no cloud credentials to validate
behaviour.

**Suggested GitHub Topics:** `people-analytics`, `survival-analysis`,
`organizational-network-analysis`, `hr-analytics`, `bert`, `privacy-ai`.

## 7. Conclusion

From this project, we built:

- **A privacy-first ingestion layer** — Presidio PII removal and k-anonymity (k ≥ 5)
  applied before any data is stored, with an append-only audit trail.
- **A Cox Proportional Hazard survival model** that predicts a 90-day flight-risk
  window per employee, enabling proactive retention.
- **A survey NLP stack** — BERT sentiment across four engagement dimensions and
  BERTopic theme discovery with quarter-over-quarter tracking.
- **Organizational Network Analysis** from calendar metadata to detect
  collaboration isolation.
- **An Org Health Score and a fairness audit** to keep team insights actionable
  and unbiased.
- **An HR Intelligence Agent** that turns all signals into a confidential,
  evidence-based manager coaching brief.
- **A cloud-connectable, cloud-optional design** — BigQuery / S3 / Groq when
  available, full local fallbacks when not.

***Thank you for reading — happy, responsible people analytics.***

## 8. Appendix

### 8.1 Designs Gallery

- Platform Overview
![Platform Overview](./screenshots/project-overview.jpeg)
- High-Level Architecture
![High-Level Architecture](./screenshots/architecture.jpeg)
- Cloud Services Authentication
![Cloud Services Authentication](./screenshots/authentication-overview.jpeg)
- Data Flow Overview
![Data Flow Overview](./screenshots/data-flow.jpeg)
- Privacy Layer (Presidio + k-Anonymity)
![Privacy Layer](./screenshots/privacy-layer.jpeg)
- MLOps, CI/CD and Monitoring
![MLOps Architecture](./screenshots/mlops-architecture.jpeg)
- Power BI HR Dashboard
![Power BI HR Dashboard](./screenshots/powerbi-dashboard.jpeg)

**References:**
- Survival Analysis
    - [lifelines — Cox Proportional Hazard Model](https://lifelines.readthedocs.io/en/latest/Survival%20Regression.html#cox-s-proportional-hazard-model)
    - [Concordance Index — lifelines](https://lifelines.readthedocs.io/en/latest/lifelines.utils.html#lifelines.utils.concordance_index)
- Privacy
    - [Microsoft Presidio — PII detection & anonymization](https://microsoft.github.io/presidio/)
    - [k-Anonymity — original paper (Sweeney, 2002)](https://dataprivacylab.org/dataprivacy/projects/kanonymity/kanonymity.pdf)
- Survey NLP
    - [HuggingFace Transformers — Sentiment Analysis](https://huggingface.co/docs/transformers/tasks/sequence_classification)
    - [BERTopic — Documentation](https://maartengr.github.io/BERTopic/index.html)
- Organizational Network Analysis
    - [NetworkX — Centrality](https://networkx.org/documentation/stable/reference/algorithms/centrality.html)
- Fairness
    - [Aequitas — Bias and Fairness Audit Toolkit](http://aequitas.dssg.io/)
    - [The Four-Fifths Rule](https://en.wikipedia.org/wiki/Disparate_impact#The_80%25_rule)
- HR Intelligence Agent
    - [LangChain — Documentation](https://python.langchain.com/docs/introduction/)
    - [Groq — API Documentation](https://console.groq.com/docs/quickstart)
- Cloud
    - [GCP BigQuery — pandas-gbq](https://googleapis.dev/python/pandas-gbq/latest/index.html)
    - [AWS S3 — s3fs](https://s3fs.readthedocs.io/en/latest/)
