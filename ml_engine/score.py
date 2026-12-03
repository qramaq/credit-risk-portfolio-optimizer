"""Batch PD scoring and economic valuation for 400 new loan applications."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd

from metadata.catalog_loader import resolve_project_path
from optimizer.economics import compute_loan_economics


def assign_risk_grade(pd_score: float, catalog: dict[str, Any]) -> str:
    """Map predicted probability of default (PD) to risk grades A-E per data_catalog.yaml."""
    grades: dict[str, float] = catalog["modeling"]["risk_grades"]
    for grade in ["A", "B", "C", "D", "E"]:
        if pd_score < float(grades[grade]):
            return grade
    return "E"


def score_new_applications(
    con: duckdb.DuckDBPyConnection,
    catalog: dict[str, Any],
    run_id: str,
    model_path: Path | None = None,
) -> pd.DataFrame:
    """Predict PD for all rows in dw_loan_applications and persist ml_application_scores."""
    artifact_path = model_path or resolve_project_path(catalog["project"]["model_path"])
    if not artifact_path.exists():
        raise FileNotFoundError(f"Champion model artifact not found: {artifact_path}")

    bundle = joblib.load(artifact_path)
    pipeline = bundle["pipeline"]
    model_name = str(bundle["model_name"])
    feature_cols: list[str] = list(bundle["feature_cols"])

    app_df = con.execute("SELECT * FROM dw_loan_applications ORDER BY application_id").fetchdf()
    X_app = app_df[feature_cols].copy()

    pd_scores = np.clip(pipeline.predict_proba(X_app)[:, 1], 1e-6, 0.999999)

    scored_df = pd.DataFrame({
        "application_id": app_df["application_id"],
        "run_id": run_id,
        "model_name": model_name,
        "pd_score": np.round(pd_scores, 6),
        "risk_grade": [assign_risk_grade(float(p), catalog) for p in pd_scores],
        "collateral_type": app_df["collateral_type"],
        "loan_amount_idr": app_df["loan_amount_idr"].astype(float),
        "tenor_months": app_df["tenor_months"].astype(int),
        "interest_rate_annual": app_df["interest_rate_annual"].astype(float),
    })

    scored_df = compute_loan_economics(scored_df, catalog)
    scored_df["scored_at"] = datetime.now(timezone.utc).isoformat()

    persist_cols = [
        "application_id",
        "run_id",
        "model_name",
        "pd_score",
        "risk_grade",
        "lgd_rate",
        "net_interest_income_idr",
        "opex_cost_idr",
        "expected_loss_idr",
        "expected_net_profit_idr",
        "raroc_pct",
        "scored_at",
    ]
    persist_df = scored_df[persist_cols].copy()

    con.register("_app_scores_df", persist_df)
    con.execute("CREATE OR REPLACE TABLE ml_application_scores AS SELECT * FROM _app_scores_df")
    con.unregister("_app_scores_df")
    return persist_df
