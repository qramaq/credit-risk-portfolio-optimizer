"""Shared read-only DuckDB query layer and PII-safe payload serializer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from metadata.catalog_loader import load_catalog, resolve_project_path
from ml_engine.preprocessing import build_preprocessor, get_feature_lists


def _to_python_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert DataFrame to JSON-safe Python primitive records."""
    records: list[dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        clean: dict[str, Any] = {}
        for k, v in row.items():
            if pd.isna(v):
                clean[k] = None
            elif hasattr(v, "item"):
                clean[k] = v.item()
            else:
                clean[k] = v
        records.append(clean)
    return records


def assert_no_raw_pii_keys(payload: Any, catalog: dict[str, Any]) -> None:
    """Recursively verify zero raw PII field names appear in API or snapshot payloads."""
    forbidden = set(catalog["security"]["pii_columns"])

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            leaked = forbidden.intersection(node.keys())
            if leaked:
                raise ValueError(f"Raw PII key(s) forbidden in serving payload: {sorted(leaked)}")
            for val in node.values():
                _walk(val)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(payload)


def get_duckdb_path(catalog: dict[str, Any], duckdb_path: Path | None = None) -> Path:
    db_file = duckdb_path or resolve_project_path(catalog["project"]["duckdb_path"])
    if not db_file.exists():
        raise FileNotFoundError(f"DuckDB warehouse not found: {db_file}")
    return db_file


def load_overview_payload(
    catalog: dict[str, Any] | None = None,
    duckdb_path: Path | None = None,
    runtime_mode: str = "LIVE_FASTAPI",
) -> dict[str, Any]:
    """Load all 7 governance, ML, and optimization mart tables from DuckDB (read-only)."""
    cfg = catalog or load_catalog()
    db_file = get_duckdb_path(cfg, duckdb_path)

    con = duckdb.connect(str(db_file), read_only=True)
    try:
        exec_df = con.execute("SELECT * FROM mart_executive_summary LIMIT 1").fetchdf()
        frontier_df = con.execute(
            "SELECT * FROM mart_efficient_frontier ORDER BY point_order"
        ).fetchdf()
        alloc_df = con.execute(
            "SELECT * FROM mart_portfolio_allocation ORDER BY application_id"
        ).fetchdf()
        scores_df = con.execute(
            "SELECT * FROM ml_application_scores ORDER BY application_id"
        ).fetchdf()
        dq_df = con.execute(
            "SELECT * FROM gov_dq_scorecard ORDER BY dimension"
        ).fetchdf()
        pii_df = con.execute(
            "SELECT * FROM gov_pii_audit_log ORDER BY table_name"
        ).fetchdf()
        model_df = con.execute(
            "SELECT * FROM gov_model_registry ORDER BY is_champion DESC, model_name"
        ).fetchdf()
    finally:
        con.close()

    exec_records = _to_python_records(exec_df)
    executive_summary = exec_records[0] if exec_records else {}

    dq_records = _to_python_records(dq_df)
    for rec in dq_records:
        raw_details = rec.get("details_json")
        rec["details"] = json.loads(raw_details) if isinstance(raw_details, str) else {}

    model_records = _to_python_records(model_df)
    for rec in model_records:
        raw_imp = rec.get("feature_importance_json")
        raw_hp = rec.get("hyperparams_json")
        rec["feature_importance"] = json.loads(raw_imp) if isinstance(raw_imp, str) else {}
        rec["hyperparams"] = json.loads(raw_hp) if isinstance(raw_hp, str) else {}

    payload = {
        "runtime_mode": runtime_mode,
        "catalog_policy": {
            "project": {
                "name": cfg["project"]["name"],
                "version": cfg["project"]["version"],
            },
            "optimization": cfg["optimization"],
            "economics": cfg["economics"],
            "risk_grades": cfg["modeling"]["risk_grades"],
            "features_domains": cfg["features"]["domains"],
        },
        "executive_summary": executive_summary,
        "efficient_frontier": _to_python_records(frontier_df),
        "portfolio_allocation": _to_python_records(alloc_df),
        "application_scores": _to_python_records(scores_df),
        "dq_scorecard": dq_records,
        "pii_audit_log": _to_python_records(pii_df),
        "model_registry": model_records,
    }
    assert_no_raw_pii_keys(payload, cfg)
    return payload


def load_scoring_candidates(
    catalog: dict[str, Any] | None = None,
    duckdb_path: Path | None = None,
) -> pd.DataFrame:
    """Load 400 scored loan candidates joined with application attributes (read-only)."""
    cfg = catalog or load_catalog()
    db_file = get_duckdb_path(cfg, duckdb_path)

    con = duckdb.connect(str(db_file), read_only=True)
    try:
        df = con.execute(
            """
            SELECT
                a.application_id,
                a.nik_hash,
                a.loan_segment,
                a.collateral_type,
                a.credit_score_slik,
                a.dti_ratio,
                a.loan_amount_idr,
                a.tenor_months,
                a.interest_rate_annual,
                s.pd_score,
                s.risk_grade,
                s.lgd_rate,
                s.net_interest_income_idr,
                s.opex_cost_idr,
                s.expected_loss_idr,
                s.expected_net_profit_idr,
                s.raroc_pct
            FROM dw_loan_applications a
            INNER JOIN ml_application_scores s
                ON a.application_id = s.application_id
            ORDER BY a.application_id
            """
        ).fetchdf()
    finally:
        con.close()
    return df


def extract_client_scoring_model(
    catalog: dict[str, Any] | None = None,
    duckdb_path: Path | None = None,
) -> dict[str, Any]:
    """Export calibrated Logistic Regression coefficients for Static Vercel client-side scoring."""
    cfg = catalog or load_catalog()
    db_file = get_duckdb_path(cfg, duckdb_path)
    numeric_cols, categorical_cols = get_feature_lists(cfg)
    feature_cols = numeric_cols + categorical_cols
    target_col = str(cfg["modeling"]["target_column"])

    con = duckdb.connect(str(db_file), read_only=True)
    try:
        hist_df = con.execute("SELECT * FROM dw_loans_historical ORDER BY loan_id").fetchdf()
    finally:
        con.close()

    lr_cfg = cfg["modeling"]["logistic_regression"]
    pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numeric_cols, categorical_cols, scale_numeric=True)),
            (
                "classifier",
                LogisticRegression(
                    max_iter=int(lr_cfg["max_iter"]),
                    C=float(lr_cfg["C"]),
                    random_state=int(cfg["project"]["random_seed"]),
                ),
            ),
        ]
    )
    pipe.fit(hist_df[feature_cols], hist_df[target_col].astype(int))

    pre = pipe.named_steps["preprocessor"]
    num_pipe = pre.named_transformers_["num"]
    cat_pipe = pre.named_transformers_["cat"]
    imputer_num = num_pipe.named_steps["imputer"]
    scaler = num_pipe.named_steps["scaler"]
    ohe = cat_pipe.named_steps["encoder"]
    clf = pipe.named_steps["classifier"]

    feature_names = list(pre.get_feature_names_out())
    coefs = clf.coef_[0].tolist()
    coef_map = {name: round(float(val), 8) for name, val in zip(feature_names, coefs)}

    return {
        "model_name": "LogisticRegression_ClientSnapshot",
        "note": "Calibrated logistic scorecard extracted from dw_loans_historical for 100% static browser inference.",
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "numeric_medians": {c: float(m) for c, m in zip(numeric_cols, imputer_num.statistics_)},
        "numeric_means": {c: float(m) for c, m in zip(numeric_cols, scaler.mean_)},
        "numeric_scales": {c: float(s) for c, s in zip(numeric_cols, scaler.scale_)},
        "categorical_categories": {
            c: [str(v) for v in cats]
            for c, cats in zip(categorical_cols, ohe.categories_)
        },
        "intercept": round(float(clf.intercept_[0]), 8),
        "coefficients": coef_map,
    }
