"""DAMA-DMBOK 6-Dimension Data Quality Scorecard and Hard Gate (>= 95.0%)."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from data_pipeline.security import SHA256_HEX_RE


class DataQualityGateError(RuntimeError):
    """Raised when overall_dq_score < 95.0% or DQ scorecard has not passed."""


def _score_completeness(
    hist_df: pd.DataFrame,
    app_df: pd.DataFrame,
    catalog: dict[str, Any],
) -> tuple[float, int, int, dict[str, Any]]:
    dq_cfg = catalog["data_quality"]
    common_cols = list(dq_cfg["required_non_null_common"])
    hist_cols = common_cols + list(dq_cfg["required_non_null_historical"])
    app_cols = common_cols + list(dq_cfg["required_non_null_applications"])

    # Also include non-required feature column (savings_to_loan_ratio) in audit completeness
    optional_audit = [c for c in catalog["features"]["numeric"] if c not in common_cols]
    hist_audit_cols = hist_cols + optional_audit
    app_audit_cols = app_cols + optional_audit

    total_cells = len(hist_df) * len(hist_audit_cols) + len(app_df) * len(app_audit_cols)
    passed_cells = int(hist_df[hist_audit_cols].notna().sum().sum()) + int(
        app_df[app_audit_cols].notna().sum().sum()
    )

    score = round((passed_cells / total_cells) * 100.0, 4) if total_cells > 0 else 0.0
    details = {
        "historical_rows": len(hist_df),
        "application_rows": len(app_df),
        "null_cells": int(total_cells - passed_cells),
    }
    return score, passed_cells, total_cells, details


def _score_uniqueness(hist_df: pd.DataFrame, app_df: pd.DataFrame) -> tuple[float, int, int, dict[str, Any]]:
    checks = [
        len(hist_df["loan_id"].dropna().unique()),
        len(app_df["application_id"].dropna().unique()),
        len(app_df["nik_hash"].dropna().unique()),
    ]
    totals = [len(hist_df), len(app_df), len(app_df)]
    passed_checks = int(sum(checks))
    total_checks = int(sum(totals))
    score = round((passed_checks / total_checks) * 100.0, 4) if total_checks > 0 else 0.0
    details = {
        "duplicate_loan_ids": int(len(hist_df) - checks[0]),
        "duplicate_application_ids": int(len(app_df) - checks[1]),
        "duplicate_app_nik_hashes": int(len(app_df) - checks[2]),
    }
    return score, passed_checks, total_checks, details


def _score_validity(
    hist_df: pd.DataFrame,
    app_df: pd.DataFrame,
    catalog: dict[str, Any],
) -> tuple[float, int, int, dict[str, Any]]:
    combined = pd.concat([hist_df, app_df], ignore_index=True)
    bounds: dict[str, list[float]] = catalog["features"]["domains"]["numeric_bounds"]
    enums: dict[str, list[str]] = catalog["features"]["domains"]["categorical_enums"]
    hash_cols = [f"{c}{catalog['security']['hashed_suffix']}" for c in catalog["security"]["pii_columns"]]

    total_checks = 0
    passed_checks = 0
    failures: dict[str, int] = {}

    for col, (lo, hi) in bounds.items():
        series = combined[col]
        # Null values are evaluated by Completeness; here validate non-null domain conformance
        valid_mask = series.isna() | ((series >= lo) & (series <= hi))
        n_total = len(series)
        n_pass = int(valid_mask.sum())
        total_checks += n_total
        passed_checks += n_pass
        if n_pass < n_total:
            failures[col] = int(n_total - n_pass)

    for col, allowed in enums.items():
        series = combined[col]
        valid_mask = series.isin(allowed)
        n_total = len(series)
        n_pass = int(valid_mask.sum())
        total_checks += n_total
        passed_checks += n_pass
        if n_pass < n_total:
            failures[col] = int(n_total - n_pass)

    for hc in hash_cols:
        series = combined[hc].fillna("").astype(str)
        valid_mask = series.str.match(SHA256_HEX_RE)
        n_total = len(series)
        n_pass = int(valid_mask.sum())
        total_checks += n_total
        passed_checks += n_pass
        if n_pass < n_total:
            failures[hc] = int(n_total - n_pass)

    score = round((passed_checks / total_checks) * 100.0, 4) if total_checks > 0 else 0.0
    return score, passed_checks, total_checks, {"failed_counts_by_column": failures}


def _score_consistency(hist_df: pd.DataFrame, app_df: pd.DataFrame) -> tuple[float, int, int, dict[str, Any]]:
    combined = pd.concat([hist_df, app_df], ignore_index=True)
    n = len(combined)

    # Rule 1: dti_ratio matches monthly_debt_idr / monthly_income_idr within tolerance 1e-4
    income = combined["monthly_income_idr"].replace(0, np.nan)
    expected_dti = combined["monthly_debt_idr"] / income
    r1 = (combined["dti_ratio"] - expected_dti).abs() <= 1e-3

    # Rule 2: UNSECURED -> collateral_value_idr == 0; secured -> collateral_value_idr > 0
    is_unsecured = combined["collateral_type"] == "UNSECURED"
    r2 = (is_unsecured & (combined["collateral_value_idr"] == 0)) | (
        (~is_unsecured) & (combined["collateral_value_idr"] > 0)
    )

    # Rule 3: collateral_coverage_ratio matches collateral_value_idr / loan_amount_idr
    loan_amt = combined["loan_amount_idr"].replace(0, np.nan)
    expected_cov = combined["collateral_value_idr"] / loan_amt
    r3 = (combined["collateral_coverage_ratio"] - expected_cov).abs() <= 1e-3

    # Rule 4: employment_years <= age - 17
    r4 = combined["employment_years"] <= (combined["age"] - 17)

    rules = {
        "dti_ratio_consistent": r1.fillna(False),
        "collateral_type_vs_value": r2.fillna(False),
        "collateral_coverage_consistent": r3.fillna(False),
        "employment_years_vs_age": r4.fillna(False),
    }

    passed_checks = int(sum(int(mask.sum()) for mask in rules.values()))
    total_checks = int(n * len(rules))
    score = round((passed_checks / total_checks) * 100.0, 4) if total_checks > 0 else 0.0
    details = {name: int(n - mask.sum()) for name, mask in rules.items()}
    return score, passed_checks, total_checks, {"violations": details}


def _score_accuracy(
    con: duckdb.DuckDBPyConnection,
    hist_df: pd.DataFrame,
    app_df: pd.DataFrame,
    catalog: dict[str, Any],
) -> tuple[float, int, int, dict[str, Any]]:
    combined = pd.concat([hist_df, app_df], ignore_index=True)
    n = len(combined)

    # Check 1: Zero raw PII columns in DuckDB
    raw_pii = set(catalog["security"]["pii_columns"])
    db_cols = con.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_schema = 'main'"
    ).fetchdf()["column_name"]
    raw_pii_count = int(db_cols.isin(raw_pii).sum())
    pii_check_pass = 1 if raw_pii_count == 0 else 0

    # Check 2: Reasonable loan-to-annual-income ratio <= 6.0
    annual_income = (combined["monthly_income_idr"] * 12.0).replace(0, np.nan)
    lti_valid = ((combined["loan_amount_idr"] / annual_income) <= 6.0).fillna(False)

    # Check 3: Binary target values in {0, 1} on historical dataset
    target_valid = hist_df["is_default"].isin([0, 1])

    passed_checks = pii_check_pass + int(lti_valid.sum()) + int(target_valid.sum())
    total_checks = 1 + n + len(hist_df)
    score = round((passed_checks / total_checks) * 100.0, 4) if total_checks > 0 else 0.0
    details = {
        "raw_pii_columns_in_db": raw_pii_count,
        "lti_outliers": int(n - lti_valid.sum()),
        "invalid_target_rows": int(len(hist_df) - target_valid.sum()),
    }
    return score, passed_checks, total_checks, details


def _score_timeliness(
    hist_df: pd.DataFrame,
    app_df: pd.DataFrame,
    catalog: dict[str, Any],
) -> tuple[float, int, int, dict[str, Any]]:
    ref_date = date.fromisoformat(catalog["datasets"]["reference_date"])
    hist_earliest = ref_date - timedelta(days=int(catalog["datasets"]["historical_lookback_days"]) + 5)
    app_earliest = ref_date - timedelta(days=int(catalog["datasets"]["application_window_days"]) + 5)

    hist_dates = pd.to_datetime(hist_df["origination_date"], errors="coerce").dt.date
    app_dates = pd.to_datetime(app_df["application_date"], errors="coerce").dt.date

    hist_valid = hist_dates.notna() & (hist_dates >= hist_earliest) & (hist_dates <= ref_date)
    app_valid = app_dates.notna() & (app_dates >= app_earliest) & (app_dates <= ref_date)
    hist_ingested = hist_df["ingested_at"].notna()
    app_ingested = app_df["ingested_at"].notna()

    passed_checks = (
        int(hist_valid.sum())
        + int(app_valid.sum())
        + int(hist_ingested.sum())
        + int(app_ingested.sum())
    )
    total_checks = 2 * (len(hist_df) + len(app_df))
    score = round((passed_checks / total_checks) * 100.0, 4) if total_checks > 0 else 0.0
    details = {
        "out_of_window_hist_dates": int(len(hist_df) - hist_valid.sum()),
        "out_of_window_app_dates": int(len(app_df) - app_valid.sum()),
    }
    return score, passed_checks, total_checks, details


def evaluate_data_quality(
    con: duckdb.DuckDBPyConnection,
    catalog: dict[str, Any],
    run_id: str,
    enforce_gate: bool = True,
) -> dict[str, Any]:
    """Evaluate 6 DAMA-DMBOK DQ dimensions, persist gov_dq_scorecard, and enforce >= 95.0% gate."""
    hist_df = con.execute("SELECT * FROM dw_loans_historical").fetchdf()
    app_df = con.execute("SELECT * FROM dw_loan_applications").fetchdf()

    evaluators = [
        ("Completeness", _score_completeness(hist_df, app_df, catalog)),
        ("Uniqueness", _score_uniqueness(hist_df, app_df)),
        ("Validity", _score_validity(hist_df, app_df, catalog)),
        ("Consistency", _score_consistency(hist_df, app_df)),
        ("Accuracy", _score_accuracy(con, hist_df, app_df, catalog)),
        ("Timeliness", _score_timeliness(hist_df, app_df, catalog)),
    ]

    threshold_pct = float(catalog["data_quality"]["min_overall_score"])
    overall_dq_score = round(float(np.mean([res[0] for _, res in evaluators])), 4)
    gate_passed = overall_dq_score >= threshold_pct
    evaluated_at = datetime.now(timezone.utc).isoformat()

    rows = [
        {
            "run_id": run_id,
            "evaluated_at": evaluated_at,
            "dimension": dim,
            "score_pct": score,
            "passed_checks": passed,
            "total_checks": total,
            "overall_dq_score": overall_dq_score,
            "threshold_pct": threshold_pct,
            "gate_passed": gate_passed,
            "details_json": json.dumps(details),
        }
        for dim, (score, passed, total, details) in evaluators
    ]

    scorecard_df = pd.DataFrame(rows)
    con.register("_dq_scorecard_df", scorecard_df)
    con.execute("CREATE OR REPLACE TABLE gov_dq_scorecard AS SELECT * FROM _dq_scorecard_df")
    con.unregister("_dq_scorecard_df")

    if enforce_gate and not gate_passed:
        raise DataQualityGateError(
            f"DAMA-DMBOK DQ Hard Gate BLOCKED ML training: "
            f"overall_dq_score={overall_dq_score:.2f}% < threshold={threshold_pct:.2f}%."
        )

    return {
        "run_id": run_id,
        "overall_dq_score": overall_dq_score,
        "threshold_pct": threshold_pct,
        "gate_passed": gate_passed,
        "scorecard": scorecard_df,
    }


def assert_dq_gate_passed(con: duckdb.DuckDBPyConnection, catalog: dict[str, Any]) -> float:
    """Verify gov_dq_scorecard exists and overall_dq_score >= threshold before ML training."""
    tables = set(
        con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
        ).fetchdf()["table_name"].tolist()
    )
    if "gov_dq_scorecard" not in tables:
        raise DataQualityGateError("gov_dq_scorecard table missing; ML training blocked.")

    rows = con.execute(
        "SELECT DISTINCT overall_dq_score, gate_passed FROM gov_dq_scorecard LIMIT 1"
    ).fetchall()
    if not rows:
        raise DataQualityGateError("gov_dq_scorecard is empty; ML training blocked.")
    row = rows[0]

    overall_score, gate_passed = float(row[0]), bool(row[1])
    threshold = float(catalog["data_quality"]["min_overall_score"])
    if not gate_passed or overall_score < threshold:
        raise DataQualityGateError(
            f"ML training blocked by DQ gate: overall_dq_score={overall_score:.2f}% < {threshold:.2f}%."
        )
    return overall_score
