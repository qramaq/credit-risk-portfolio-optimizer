"""Automated tests for FastAPI endpoints and Static Vercel snapshot artifacts."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import openpyxl
import pytest
from fastapi.testclient import TestClient

from app.api import app
from app.build_static_snapshot import build_static_snapshot
from app.data_service import assert_no_raw_pii_keys
from metadata.catalog_loader import load_catalog, resolve_project_path


client = TestClient(app)


@pytest.fixture(scope="module")
def catalog():
    return load_catalog()


@pytest.fixture(scope="module")
def snapshot_res():
    return build_static_snapshot()


def test_api_overview_returns_all_tables_and_zero_raw_pii(catalog):
    res = client.get("/api/overview")
    assert res.status_code == 200
    body = res.json()

    assert body["runtime_mode"] == "LIVE_FASTAPI"
    assert len(body["efficient_frontier"]) == 8
    assert len(body["portfolio_allocation"]) == 400
    assert len(body["application_scores"]) == 400
    assert len(body["dq_scorecard"]) == 6
    assert len(body["pii_audit_log"]) == 2
    assert len(body["model_registry"]) == 2
    assert body["executive_summary"]["dq_gate_passed"] is True
    assert_no_raw_pii_keys(body, catalog)


def test_api_simulate_portfolio_default_and_custom(catalog):
    # Default active policy (Rp 50B, 3.5% NPL) must match mart_executive_summary
    res_def = client.post(
        "/api/simulate-portfolio",
        json={"max_capital_idr": 50_000_000_000, "max_npl_rate": 0.035},
    )
    assert res_def.status_code == 200
    def_body = res_def.json()
    assert def_body["summary"]["approved_loans"] == 164
    assert def_body["summary"]["total_allocated_idr"] <= 50_000_000_000
    assert def_body["summary"]["achieved_weighted_npl"] <= 0.035 + 1e-7
    assert_no_raw_pii_keys(def_body, catalog)

    # Custom tighter simulation (Rp 25B, 2.0% NPL)
    res_custom = client.post(
        "/api/simulate-portfolio",
        json={"max_capital_idr": 25_000_000_000, "max_npl_rate": 0.020},
    )
    assert res_custom.status_code == 200
    cust_body = res_custom.json()
    assert cust_body["summary"]["total_allocated_idr"] <= 25_000_000_000
    assert cust_body["summary"]["achieved_weighted_npl"] <= 0.020 + 1e-7
    assert cust_body["summary"]["total_expected_profit_idr"] < def_body["summary"]["total_expected_profit_idr"]


def test_api_score_borrower_valid_and_out_of_domain():
    valid_payload = {
        "age": 36,
        "employment_years": 9,
        "employment_status": "PERMANENT",
        "monthly_income_idr": 28_000_000,
        "monthly_debt_idr": 6_500_000,
        "credit_score_slik": 755,
        "num_existing_loans": 1,
        "past_due_30d_count": 0,
        "savings_to_loan_ratio": 0.35,
        "province_tier": "TIER_1_METRO",
        "loan_segment": "KPR_MORTGAGE",
        "collateral_type": "PROPERTY",
        "collateral_value_idr": 650_000_000,
        "loan_amount_idr": 450_000_000,
        "tenor_months": 48,
        "interest_rate_annual": 0.095,
    }
    res = client.post("/api/score-borrower", json=valid_payload)
    assert res.status_code == 200
    body = res.json()
    assert 0.0 < body["pd_score"] < 1.0
    assert body["risk_grade"] in {"A", "B", "C", "D", "E"}
    assert body["lgd_rate"] == pytest.approx(0.25)
    assert "expected_net_profit_idr" in body
    assert "raroc_pct" in body

    # Invalid SLIK score outside [300, 850] must return HTTP 422
    bad_payload = dict(valid_payload)
    bad_payload["credit_score_slik"] = 999
    bad_res = client.post("/api/score-borrower", json=bad_payload)
    assert bad_res.status_code == 422


def test_api_export_excel_default_and_dynamic():
    res_default = client.get("/api/export-excel")
    assert res_default.status_code == 200
    wb_def = openpyxl.load_workbook(BytesIO(res_default.content), data_only=False)
    assert "Executive_Summary" in wb_def.sheetnames
    assert "Approved_Portfolio" in wb_def.sheetnames

    res_dyn = client.get("/api/export-excel?max_capital_idr=30000000000&max_npl_rate=0.025")
    assert res_dyn.status_code == 200
    wb_dyn = openpyxl.load_workbook(BytesIO(res_dyn.content), data_only=False)
    assert "Simulated_Summary" in wb_dyn.sheetnames
    assert wb_dyn["Simulated_Summary"].cell(row=2, column=1).value == 30_000_000_000


def test_static_vercel_snapshot_and_ui_files(snapshot_res, catalog):
    data_json_path = Path(snapshot_res["data_json_path"])
    excel_copy_path = Path(snapshot_res["excel_copy_path"])
    index_html_path = resolve_project_path("app/site/index.html")
    vercel_json_path = resolve_project_path("vercel.json")

    assert data_json_path.exists()
    assert excel_copy_path.exists()
    assert index_html_path.exists()
    assert vercel_json_path.exists()

    with data_json_path.open("r", encoding="utf-8") as handle:
        snapshot = json.load(handle)

    assert snapshot["runtime_mode"] == "STATIC_VERCEL"
    assert len(snapshot["application_scores"]) == 400
    assert len(snapshot["portfolio_allocation"]) == 400
    assert len(snapshot["efficient_frontier"]) == 8
    assert len(snapshot["dq_scorecard"]) == 6
    assert len(snapshot["pii_audit_log"]) == 2
    assert len(snapshot["model_registry"]) == 2
    assert "client_scoring_model" in snapshot
    assert_no_raw_pii_keys(snapshot, catalog)

    wb = openpyxl.load_workbook(excel_copy_path, data_only=False)
    assert "Executive_Summary" in wb.sheetnames

    html_text = index_html_path.read_text(encoding="utf-8")
    for marker in ["tab-portfolio", "tab-scoring", "tab-models", "tab-governance", "/api/overview", "./data.json"]:
        assert marker in html_text
