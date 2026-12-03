"""Automated audit suite enforcing all 4 rules of dama-credit-risk-auditor."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import duckdb
import numpy as np
import openpyxl
import pandas as pd
import pytest

from data_pipeline.dq_engine import DataQualityGateError
from data_pipeline.generator import generate_synthetic_datasets
from data_pipeline.ingest import run_ingestion
from metadata.catalog_loader import load_catalog, resolve_project_path
from ml_engine.preprocessing import split_train_test
from ml_engine.train_evaluate import train_and_evaluate_models
from pipeline.run_all import run_all


SHA256_RE = re.compile(r"^[a-f0-9]{64}$")


@pytest.fixture(scope="module")
def catalog():
    return load_catalog()


@pytest.fixture(scope="module")
def pipeline_result(catalog):
    return run_all(run_id="RUN-AUDIT-TEST")


def test_rule1_pii_masking_and_dq_scorecard(pipeline_result, catalog):
    """Rule 1: Zero raw PII in DuckDB, 100% SHA-256 hashes, 6 DQ dims >= 95.0%."""
    db_path = Path(pipeline_result["duckdb_path"])
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        cols_df = con.execute(
            "SELECT table_name, column_name FROM information_schema.columns WHERE table_schema = 'main'"
        ).fetchdf()
        raw_pii = set(catalog["security"]["pii_columns"])
        assert cols_df["column_name"].isin(raw_pii).sum() == 0

        for tbl in ["dw_loans_historical", "dw_loan_applications"]:
            hashes = con.execute(
                f"SELECT nik_hash, full_name_hash, phone_number_hash FROM {tbl}"
            ).fetchdf()
            for hc in ["nik_hash", "full_name_hash", "phone_number_hash"]:
                assert hashes[hc].astype(str).str.match(SHA256_RE).all()

        dq_df = con.execute("SELECT * FROM gov_dq_scorecard").fetchdf()
        assert len(dq_df) == 6
        assert set(dq_df["dimension"]) == set(catalog["data_quality"]["dimensions"])
        assert float(dq_df["overall_dq_score"].iloc[0]) >= 95.0
        assert bool(dq_df["gate_passed"].all())
    finally:
        con.close()


def test_rule1_negative_dq_gate_blocks_ml_training(tmp_path: Path, catalog):
    """Rule 1 negative test: overall_dq_score < 95.0% MUST block ML training."""
    hist_df, app_df = generate_synthetic_datasets(catalog)
    corrupted = hist_df.copy()
    # Corrupt 30% of rows across multiple dimensions to push overall DQ below 95.0%
    corrupt_n = int(len(corrupted) * 0.30)
    corrupted.loc[: corrupt_n - 1, "age"] = 999
    corrupted.loc[: corrupt_n - 1, "credit_score_slik"] = 99
    corrupted.loc[: corrupt_n - 1, "monthly_income_idr"] = np.nan
    corrupted.loc[: corrupt_n - 1, "loan_id"] = "DUP-LOAN-ID"

    temp_db = tmp_path / "corrupted_credit.duckdb"
    with pytest.raises(DataQualityGateError):
        run_ingestion(
            catalog=catalog,
            run_id="RUN-BAD-DQ",
            hist_raw=corrupted,
            app_raw=app_df,
            enforce_dq_gate=True,
            duckdb_path=temp_db,
        )

    # Even if ingestion persisted the scorecard without enforcing gate, ML trainer MUST block
    con = duckdb.connect(str(temp_db))
    try:
        with pytest.raises(DataQualityGateError):
            train_and_evaluate_models(con, catalog, run_id="RUN-BAD-DQ", model_path=tmp_path / "m.joblib")
    finally:
        con.close()


def test_rule2_crisp_dm_zero_leakage_and_model_comparison(pipeline_result, catalog):
    """Rule 2: Stratified 80/20 split, LR vs LightGBM on identical test set, LightGBM wins."""
    db_path = Path(pipeline_result["duckdb_path"])
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        hist_df = con.execute("SELECT * FROM dw_loans_historical ORDER BY loan_id").fetchdf()
        X_train, X_test, y_train, y_test = split_train_test(hist_df, catalog)
        assert len(X_train) == 1280
        assert len(X_test) == 320
        assert abs(y_train.mean() - y_test.mean()) < 0.01

        reg_df = con.execute("SELECT * FROM gov_model_registry").fetchdf()
        assert len(reg_df) == 2
        assert set(reg_df["model_name"]) == {"LogisticRegression_Baseline", "LightGBM_Champion"}
        assert (reg_df["train_rows"] == 1280).all()
        assert (reg_df["test_rows"] == 320).all()

        lr_row = reg_df[reg_df["model_name"] == "LogisticRegression_Baseline"].iloc[0]
        lgb_row = reg_df[reg_df["model_name"] == "LightGBM_Champion"].iloc[0]
        assert bool(lgb_row["is_champion"]) is True
        assert bool(lr_row["is_champion"]) is False
        assert float(lgb_row["test_roc_auc"]) > float(lr_row["test_roc_auc"])
        assert float(lgb_row["test_roc_auc"]) > 0.75
    finally:
        con.close()


def test_rule3_milp_constraints_and_efficient_frontier(pipeline_result, catalog):
    """Rule 3: Hard constraints (Rp 50B cap, <=3.5% NPL) and monotonic 8-point Efficient Frontier."""
    db_path = Path(pipeline_result["duckdb_path"])
    max_cap = float(catalog["optimization"]["max_capital_idr"])
    max_npl = float(catalog["optimization"]["max_npl_rate"])

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        alloc_df = con.execute("SELECT * FROM mart_portfolio_allocation").fetchdf()
        assert len(alloc_df) == 400
        assert set(alloc_df["allocation_weight"].unique()).issubset({0.0, 1.0})

        total_alloc = float(alloc_df["allocated_capital_idr"].sum())
        assert 0.0 < total_alloc <= max_cap

        weighted_npl = float((alloc_df["allocated_capital_idr"] * alloc_df["pd_score"]).sum() / total_alloc)
        assert weighted_npl <= max_npl + 1e-7

        ef_df = con.execute("SELECT * FROM mart_efficient_frontier ORDER BY point_order").fetchdf()
        assert len(ef_df) == 8
        assert list(ef_df["max_npl_cap"]) == [pytest.approx(p) for p in catalog["optimization"]["frontier_npl_points"]]
        assert int(ef_df["is_active_policy"].sum()) == 1

        # Every frontier point respects its capital & NPL bounds and shows monotonic profit
        assert (ef_df["total_allocated_idr"] <= max_cap + 1.0).all()
        assert (ef_df["achieved_weighted_npl"] <= ef_df["max_npl_cap"] + 1e-7).all()
        profits = ef_df["total_expected_profit_idr"].to_numpy()
        assert np.all(np.diff(profits) >= -1e-2)
        assert profits[-1] > profits[0]
    finally:
        con.close()


def test_rule4_excel_integrity_and_duckdb_reconciliation(pipeline_result, catalog):
    """Rule 4: OpenPyXL loads cleanly and matches DuckDB numbers 100% with zero raw PII."""
    excel_path = Path(pipeline_result["excel_path"])
    assert excel_path.exists()

    wb = openpyxl.load_workbook(excel_path, data_only=False)
    expected_sheets = {
        "Executive_Summary",
        "Approved_Portfolio",
        "All_Scored_Applications",
        "Efficient_Frontier",
        "Governance_&_Model_Audit",
    }
    assert expected_sheets.issubset(set(wb.sheetnames))

    # Ensure zero raw PII columns in Excel headers
    raw_pii = set(catalog["security"]["pii_columns"])
    for sheet_name in ["Approved_Portfolio", "All_Scored_Applications"]:
        ws = wb[sheet_name]
        headers = {ws.cell(row=3, column=c).value for c in range(1, ws.max_column + 1)}
        assert raw_pii.isdisjoint(headers)

    con = duckdb.connect(str(pipeline_result["duckdb_path"]), read_only=True)
    try:
        exec_row = con.execute("SELECT * FROM mart_executive_summary LIMIT 1").fetchdf().iloc[0]
        ws_exec = wb["Executive_Summary"]
        excel_kpis = {
            ws_exec.cell(row=r, column=1).value: ws_exec.cell(row=r, column=2).value
            for r in range(5, 22)
        }
        assert excel_kpis["Overall DQ Score (%)"] == pytest.approx(float(exec_row["overall_dq_score"]))
        assert excel_kpis["Approved Loans Count"] == int(exec_row["approved_loans"])
        assert excel_kpis["Total Allocated Capital (IDR)"] == pytest.approx(float(exec_row["total_allocated_idr"]))
        assert excel_kpis["Achieved Weighted NPL"] == pytest.approx(float(exec_row["achieved_weighted_npl"]))
        assert excel_kpis["Total Expected Net Profit (IDR)"] == pytest.approx(float(exec_row["total_expected_profit_idr"]))
        assert excel_kpis["Total Expected Loss (IDR)"] == pytest.approx(float(exec_row["total_expected_loss_idr"]))

        # Reconcile row counts on Approved_Portfolio and Efficient_Frontier
        ws_app = wb["Approved_Portfolio"]
        assert ws_app.max_row - 3 == int(exec_row["approved_loans"])

        ws_ef = wb["Efficient_Frontier"]
        ef_db = con.execute("SELECT * FROM mart_efficient_frontier ORDER BY point_order").fetchdf()
        assert ws_ef.max_row - 3 == len(ef_db)
        for i, db_row in enumerate(ef_db.itertuples(index=False), start=4):
            assert ws_ef.cell(row=i, column=6).value == int(db_row.approved_loans)
            assert ws_ef.cell(row=i, column=7).value == pytest.approx(float(db_row.total_allocated_idr))
            assert ws_ef.cell(row=i, column=11).value == pytest.approx(float(db_row.total_expected_profit_idr))
    finally:
        con.close()


def test_skill_relocated_cleanly():
    """Verify SKILL.md was moved from root to .agent/skills/dama-credit-risk-auditor/SKILL.md."""
    assert not resolve_project_path("SKILL.md").exists()
    assert resolve_project_path(".agent/skills/dama-credit-risk-auditor/SKILL.md").exists()
