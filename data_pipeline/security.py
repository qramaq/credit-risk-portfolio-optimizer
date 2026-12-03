"""DAMA-DMBOK Data Security: Salted SHA-256 PII masking and DuckDB zero-raw-PII auditing."""

from __future__ import annotations

import hashlib
import os
import re
from datetime import datetime, timezone
from typing import Any

import duckdb
import pandas as pd


SHA256_HEX_RE = re.compile(r"^[a-f0-9]{64}$")


class SecurityComplianceError(RuntimeError):
    """Raised when raw PII leaks into DuckDB or hash formatting fails verification."""


def normalize_pii_value(col_name: str, value: Any) -> str:
    """Deterministically normalize PII values prior to salted SHA-256 hashing."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        raise SecurityComplianceError(f"Cannot hash null PII value in column '{col_name}'.")

    raw = str(value).strip()
    if not raw:
        raise SecurityComplianceError(f"Cannot hash empty PII value in column '{col_name}'.")

    if col_name == "full_name":
        return " ".join(raw.lower().split())
    if col_name == "phone_number":
        digits = re.sub(r"\D", "", raw)
        if digits.startswith("0"):
            digits = "62" + digits[1:]
        elif not digits.startswith("62"):
            digits = "62" + digits
        return digits
    if col_name == "nik":
        return re.sub(r"\s+", "", raw)
    return raw


def get_pii_salt(catalog: dict[str, Any]) -> tuple[str, str]:
    """Retrieve PII hashing salt from environment variable or deterministic catalog fallback."""
    sec_cfg = catalog["security"]
    env_var = sec_cfg["salt_env_var"]
    env_val = os.environ.get(env_var)
    if env_val:
        return env_val, f"env:{env_var}"
    return str(sec_cfg["default_dev_salt"]), "catalog:default_dev_salt"


def salted_sha256(col_name: str, value: Any, salt: str) -> str:
    """Compute column-scoped salted SHA-256 hex digest."""
    normalized = normalize_pii_value(col_name, value)
    payload = f"{salt}|{col_name}|{normalized}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def mask_pii_dataframe(df: pd.DataFrame, catalog: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    """Replace raw PII columns with salted SHA-256 hash columns and drop raw PII."""
    sec_cfg = catalog["security"]
    pii_cols: list[str] = list(sec_cfg["pii_columns"])
    suffix: str = str(sec_cfg["hashed_suffix"])
    salt, salt_source = get_pii_salt(catalog)

    masked = df.copy()
    for col in pii_cols:
        if col not in masked.columns:
            raise SecurityComplianceError(f"Expected PII column '{col}' missing from input DataFrame.")
        hash_col = f"{col}{suffix}"
        masked[hash_col] = [salted_sha256(col, val, salt) for val in masked[col].tolist()]

    # Drop all raw PII columns before any persistence layer sees the DataFrame
    masked = masked.drop(columns=pii_cols)

    # Reorder so hash columns sit cleanly near identifiers
    front_cols = [c for c in ["loan_id", "application_id", "applicant_id"] if c in masked.columns]
    hash_cols = [f"{c}{suffix}" for c in pii_cols]
    other_cols = [c for c in masked.columns if c not in front_cols and c not in hash_cols]
    return masked[front_cols + hash_cols + other_cols], salt_source


def audit_duckdb_no_raw_pii(
    con: duckdb.DuckDBPyConnection,
    catalog: dict[str, Any],
    run_id: str,
    salt_source: str,
    table_names: list[str] | None = None,
) -> pd.DataFrame:
    """Audit all DuckDB tables for zero raw PII columns and 100% valid 64-hex SHA-256 hashes."""
    sec_cfg = catalog["security"]
    raw_pii_cols = set(sec_cfg["pii_columns"])
    suffix = str(sec_cfg["hashed_suffix"])
    expected_hash_cols = [f"{c}{suffix}" for c in sec_cfg["pii_columns"]]

    all_cols_df = con.execute(
        """
        SELECT table_name, column_name
        FROM information_schema.columns
        WHERE table_schema = 'main'
        """
    ).fetchdf()

    raw_leaks = all_cols_df[all_cols_df["column_name"].isin(raw_pii_cols)]
    if not raw_leaks.empty:
        leaked = raw_leaks.to_dict(orient="records")
        raise SecurityComplianceError(f"Raw PII column(s) detected in DuckDB: {leaked}")

    target_tables = table_names or ["dw_loans_historical", "dw_loan_applications"]
    audited_at = datetime.now(timezone.utc).isoformat()
    audit_records: list[dict[str, Any]] = []

    for tbl in target_tables:
        tbl_cols = set(all_cols_df.loc[all_cols_df["table_name"] == tbl, "column_name"].tolist())
        missing_hashes = [hc for hc in expected_hash_cols if hc not in tbl_cols]
        if missing_hashes:
            raise SecurityComplianceError(f"Missing masked PII column(s) {missing_hashes} in '{tbl}'.")

        hash_df = con.execute(f"SELECT {', '.join(expected_hash_cols)} FROM {tbl}").fetchdf()
        total_cells = len(hash_df) * len(expected_hash_cols)
        valid_cells = 0
        for hc in expected_hash_cols:
            valid_cells += int(hash_df[hc].astype(str).str.match(SHA256_HEX_RE).sum())

        valid_pct = round((valid_cells / total_cells) * 100.0, 4) if total_cells > 0 else 0.0
        passed = valid_pct == 100.0

        audit_records.append({
            "run_id": run_id,
            "audited_at": audited_at,
            "table_name": tbl,
            "masked_columns": ", ".join(expected_hash_cols),
            "raw_pii_columns_found": 0,
            "hash_format_valid_pct": valid_pct,
            "salt_source": salt_source,
            "audit_passed": passed,
        })
        if not passed:
            raise SecurityComplianceError(
                f"Invalid SHA-256 hash format detected in '{tbl}' (valid={valid_pct}%)."
            )

    audit_df = pd.DataFrame(audit_records)
    con.register("_pii_audit_df", audit_df)
    con.execute("CREATE OR REPLACE TABLE gov_pii_audit_log AS SELECT * FROM _pii_audit_df")
    con.unregister("_pii_audit_df")
    return audit_df
