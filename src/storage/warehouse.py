"""Anonymized analytics warehouse.

Persists anonymized tables to the configured backend:

* **GCP BigQuery** — set ``USE_BIGQUERY=true`` + ``GOOGLE_CLOUD_PROJECT`` (and
  install ``pandas-gbq``). Primary warehouse per the architecture.
* **AWS S3** — set ``USE_S3=true`` + ``AWS_BUCKET`` (and install ``s3fs``).
  Alternative cloud backend.
* **Local parquet** — the default; always works offline. Tables land in
  ``output/warehouse/``.

The backend is chosen automatically from configuration; if a cloud write fails
(missing credentials / library) the warehouse degrades gracefully to local
parquet so the pipeline never breaks.
"""

from __future__ import annotations

import pandas as pd

from src.config import CONFIG, WAREHOUSE_DIR


class Warehouse:
    def __init__(self):
        cloud = CONFIG.cloud
        if cloud.use_bigquery and cloud.gcp_project_id:
            self.backend = "bigquery"
        elif cloud.use_s3 and cloud.aws_bucket:
            self.backend = "s3"
        else:
            self.backend = "local-parquet"
        self.written: dict[str, str] = {}

    def write(self, table_name: str, df: pd.DataFrame) -> str:
        """Persist ``df`` as ``table_name``; return the location written to."""
        location = self._write_cloud(table_name, df)
        if location is None:
            location = self._write_local(table_name, df)
            if self.backend != "local-parquet":
                # cloud was requested but unavailable -> note the fallback
                self.backend = "local-parquet (fallback)"
        self.written[table_name] = location
        return location

    # -- backends -----------------------------------------------------------
    def _write_cloud(self, table_name: str, df: pd.DataFrame) -> str | None:
        cloud = CONFIG.cloud
        if self.backend == "bigquery":
            try:
                import pandas_gbq

                dest = f"{cloud.bigquery_dataset}.{table_name}"
                pandas_gbq.to_gbq(df, dest, project_id=cloud.gcp_project_id, if_exists="replace")
                return f"bigquery://{cloud.gcp_project_id}/{dest}"
            except Exception:
                return None
        if self.backend == "s3":
            try:
                import s3fs  # noqa: F401

                uri = f"s3://{cloud.aws_bucket}/people_analytics/{table_name}.parquet"
                df.to_parquet(uri, index=False)
                return uri
            except Exception:
                return None
        return None

    def _write_local(self, table_name: str, df: pd.DataFrame) -> str:
        path = WAREHOUSE_DIR / f"{table_name}.parquet"
        try:
            df.to_parquet(path, index=False)
        except Exception:
            # pyarrow/fastparquet not present -> CSV is always available
            path = WAREHOUSE_DIR / f"{table_name}.csv"
            df.to_csv(path, index=False)
        return str(path)
