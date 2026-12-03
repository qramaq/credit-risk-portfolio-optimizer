"""ETL ingestion into DuckDB with PII masking, security audit, and DQ gate."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from data_pipeline.dq_engine import evaluate_data_quality
from data_pipeline.generator import generate_synthetic_datasets
from data_pipeline.security import audit_duckdb_no_raw_pii, mask_pii_dataframe
from metadata.catalog_loader import resolve_project_path


def run_ingestion(
    catalog: dict[str, Any],
    run_id: str,
    hist_raw: pd.DataFrame | None = None,
    app_raw: pd.DataFrame | None = None,
    enforce_dq_gate: bool = True,
    duckdb_path: Path | None = None,
) -> dict[str, Any]:
    """Generate/load datasets, hash PII, write DuckDB dw_* tables, audit PII, and run DQ gate."""
    if hist_raw is None or app_raw is None:
        gen_hist, gen_app = generate_synthetic_datasets(catalog)
        hist_raw = gen_hist if hist_raw is None else hist_raw
        app_raw = gen_app if app_raw is None else app_raw

    hist_masked, salt_source = mask_pii_dataframe(hist_raw, catalog)
    app_masked, _ = mask_pii_dataframe(app_raw, catalog)

    ingested_at = datetime.now(timezone.utc).isoformat()
    hist_masked["ingested_at"] = ingested_at
    hist_masked["batch_id"] = run_id
    app_masked["ingested_at"] = ingested_at
    app_masked["batch_id"] = run_id

    db_file = duckdb_path or resolve_project_path(catalog["project"]["duckdb_path"])
    db_file.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(db_file))
    try:
        con.register("_hist_df", hist_masked)
        con.execute("CREATE OR REPLACE TABLE dw_loans_historical AS SELECT * FROM _hist_df")
        con.unregister("_hist_df")

        con.register("_app_df", app_masked)
        con.execute("CREATE OR REPLACE TABLE dw_loan_applications AS SELECT * FROM _app_df")
        con.unregister("_app_df")

        pii_audit_df = audit_duckdb_no_raw_pii(con, catalog, run_id=run_id, salt_source=salt_source)
        dq_result = evaluate_data_quality(con, catalog, run_id=run_id, enforce_gate=enforce_dq_gate)
    finally:
        con.close()

    return {
        "duckdb_path": str(db_file),
        "historical_rows": len(hist_masked),
        "application_rows": len(app_masked),
        "pii_audit": pii_audit_df,
        "dq_result": dq_result,
    }
