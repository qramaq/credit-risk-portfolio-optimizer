"""FastAPI backend for DAMA-DMBOK Credit Risk & Portfolio Optimization Engine."""

from __future__ import annotations

from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from openpyxl import Workbook
from pydantic import BaseModel, Field

from app.data_service import (
    assert_no_raw_pii_keys,
    load_overview_payload,
    load_scoring_candidates,
)
from metadata.catalog_loader import load_catalog, resolve_project_path
from ml_engine.score import assign_risk_grade
from optimizer.economics import compute_loan_economics
from optimizer.export_excel import _autosize_columns, _write_dataframe_table
from optimizer.portfolio_lp import _classify_rejection_reason, solve_portfolio_milp


SITE_DIR = Path(__file__).resolve().parent / "site"


@lru_cache(maxsize=1)
def get_catalog() -> dict[str, Any]:
    return load_catalog()


@lru_cache(maxsize=1)
def get_model_bundle() -> dict[str, Any]:
    catalog = get_catalog()
    model_path = resolve_project_path(catalog["project"]["model_path"])
    if not model_path.exists():
        raise FileNotFoundError(f"Champion model artifact not found: {model_path}")
    return joblib.load(model_path)


class SimulatePortfolioRequest(BaseModel):
    max_capital_idr: float = Field(
        default=50_000_000_000,
        ge=1_000_000_000,
        le=200_000_000_000,
        description="Maximum capital allocation budget in IDR",
    )
    max_npl_rate: float = Field(
        default=0.035,
        ge=0.005,
        le=0.10,
        description="Maximum weighted expected NPL rate (e.g. 0.035 for 3.5%)",
    )


class ScoreBorrowerRequest(BaseModel):
    age: int = Field(..., ge=21, le=65)
    employment_years: int = Field(..., ge=0, le=45)
    employment_status: Literal["PERMANENT", "CONTRACT", "SELF_EMPLOYED", "BUSINESS_OWNER"]
    monthly_income_idr: float = Field(..., ge=3_000_000, le=500_000_000)
    monthly_debt_idr: float = Field(..., ge=0, le=400_000_000)
    credit_score_slik: int = Field(..., ge=300, le=850)
    num_existing_loans: int = Field(..., ge=0, le=15)
    past_due_30d_count: int = Field(..., ge=0, le=12)
    savings_to_loan_ratio: float = Field(default=0.25, ge=0.0, le=5.0)
    province_tier: Literal["TIER_1_METRO", "TIER_2_URBAN", "TIER_3_REGIONAL"]
    loan_segment: Literal["KPR_MORTGAGE", "SME_WORKING_CAPITAL", "MULTI_PURPOSE", "AUTO_FINANCE"]
    collateral_type: Literal["PROPERTY", "VEHICLE", "DEPOSIT", "UNSECURED"]
    collateral_value_idr: float = Field(..., ge=0, le=10_000_000_000)
    loan_amount_idr: float = Field(..., ge=10_000_000, le=2_500_000_000)
    tenor_months: int = Field(..., ge=12, le=60)
    interest_rate_annual: float = Field(..., ge=0.06, le=0.30)


app = FastAPI(
    title="DAMA-DMBOK Credit Risk & Portfolio Optimization API",
    version="1.0.0",
    description="Real-time portfolio MILP simulator, CRISP-DM PD scoring, and governance telemetry.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _run_simulation_internal(
    max_capital_idr: float,
    max_npl_rate: float,
) -> tuple[dict[str, Any], pd.DataFrame]:
    catalog = get_catalog()
    opt_cfg = catalog["optimization"]
    candidates_df = load_scoring_candidates(catalog)

    sol = solve_portfolio_milp(
        candidates_df,
        max_capital_idr=float(max_capital_idr),
        max_npl_rate=float(max_npl_rate),
        integrality=int(opt_cfg["integrality"]),
        mip_rel_gap=float(opt_cfg["mip_rel_gap"]),
    )

    alloc_df = candidates_df.copy()
    alloc_df["allocation_weight"] = sol["weights"]
    alloc_df["allocated_capital_idr"] = np.round(
        alloc_df["loan_amount_idr"] * alloc_df["allocation_weight"], 2
    )
    alloc_df["decision"] = np.where(alloc_df["allocation_weight"] > 0.5, "APPROVED", "REJECTED")
    alloc_df["decision_reason"] = [
        "APPROVED_OPTIMAL_PORTFOLIO" if w > 0.5 else _classify_rejection_reason(row, max_npl_rate)
        for w, (_, row) in zip(sol["weights"], alloc_df.iterrows())
    ]
    alloc_df["target_max_capital_idr"] = float(max_capital_idr)
    alloc_df["target_max_npl_rate"] = float(max_npl_rate)

    approved_df = alloc_df[alloc_df["decision"] == "APPROVED"].copy()
    seg_breakdown = (
        approved_df.groupby("loan_segment", as_index=False)
        .agg(
            approved_count=("application_id", "count"),
            allocated_capital_idr=("allocated_capital_idr", "sum"),
            expected_net_profit_idr=("expected_net_profit_idr", "sum"),
        )
        .sort_values("allocated_capital_idr", ascending=False)
        .to_dict(orient="records")
        if not approved_df.empty
        else []
    )
    grade_breakdown = (
        approved_df.groupby("risk_grade", as_index=False)
        .agg(
            approved_count=("application_id", "count"),
            allocated_capital_idr=("allocated_capital_idr", "sum"),
            expected_net_profit_idr=("expected_net_profit_idr", "sum"),
        )
        .sort_values("risk_grade")
        .to_dict(orient="records")
        if not approved_df.empty
        else []
    )

    summary = {
        "max_capital_cap_idr": float(max_capital_idr),
        "max_npl_cap": float(max_npl_rate),
        "solver_status": sol["solver_status"],
        "total_applications_scored": int(len(alloc_df)),
        "approved_loans": sol["approved_loans"],
        "rejected_loans": int(len(alloc_df) - sol["approved_loans"]),
        "total_allocated_idr": sol["total_allocated_idr"],
        "capital_utilization_pct": sol["capital_utilization_pct"],
        "achieved_weighted_npl": sol["achieved_weighted_npl"],
        "total_expected_loss_idr": sol["total_expected_loss_idr"],
        "total_expected_profit_idr": sol["total_expected_profit_idr"],
        "portfolio_raroc_pct": sol["portfolio_raroc_pct"],
    }
    response = {
        "summary": summary,
        "segment_breakdown": seg_breakdown,
        "grade_breakdown": grade_breakdown,
        "allocation": alloc_df.to_dict(orient="records"),
    }
    assert_no_raw_pii_keys(response, catalog)
    return response, alloc_df


@app.get("/api/overview")
def api_overview() -> dict[str, Any]:
    """Return full governance, ML registry, scores, frontier, and active portfolio marts."""
    try:
        return load_overview_payload(get_catalog(), runtime_mode="LIVE_FASTAPI")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/simulate-portfolio")
def api_simulate_portfolio(req: SimulatePortfolioRequest) -> dict[str, Any]:
    """Re-solve SciPy HiGHS MILP allocation for user-supplied capital & NPL caps."""
    try:
        response, _ = _run_simulation_internal(req.max_capital_idr, req.max_npl_rate)
        return response
    except RuntimeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/score-borrower")
def api_score_borrower(req: ScoreBorrowerRequest) -> dict[str, Any]:
    """Score a new borrower profile using models/champion_model.joblib and compute loan economics."""
    catalog = get_catalog()
    bundle = get_model_bundle()
    pipeline = bundle["pipeline"]
    model_name = str(bundle["model_name"])
    feature_cols: list[str] = list(bundle["feature_cols"])

    collateral_val = 0.0 if req.collateral_type == "UNSECURED" else float(req.collateral_value_idr)
    dti_ratio = round(float(req.monthly_debt_idr) / float(req.monthly_income_idr), 6)
    coverage_ratio = round(collateral_val / float(req.loan_amount_idr), 6)
    emp_years = min(int(req.employment_years), max(0, int(req.age) - 17))

    row_dict: dict[str, Any] = {
        "age": int(req.age),
        "employment_years": emp_years,
        "employment_status": req.employment_status,
        "monthly_income_idr": float(req.monthly_income_idr),
        "monthly_debt_idr": float(req.monthly_debt_idr),
        "dti_ratio": dti_ratio,
        "credit_score_slik": int(req.credit_score_slik),
        "num_existing_loans": int(req.num_existing_loans),
        "past_due_30d_count": int(req.past_due_30d_count),
        "savings_to_loan_ratio": float(req.savings_to_loan_ratio),
        "province_tier": req.province_tier,
        "loan_segment": req.loan_segment,
        "collateral_type": req.collateral_type,
        "collateral_value_idr": collateral_val,
        "collateral_coverage_ratio": coverage_ratio,
        "loan_amount_idr": float(req.loan_amount_idr),
        "tenor_months": int(req.tenor_months),
        "interest_rate_annual": float(req.interest_rate_annual),
    }

    input_df = pd.DataFrame([row_dict])[feature_cols]
    pd_score = float(np.clip(pipeline.predict_proba(input_df)[:, 1][0], 1e-6, 0.999999))
    risk_grade = assign_risk_grade(pd_score, catalog)

    econ_input = pd.DataFrame([{
        "pd_score": pd_score,
        "collateral_type": req.collateral_type,
        "loan_amount_idr": float(req.loan_amount_idr),
        "tenor_months": int(req.tenor_months),
        "interest_rate_annual": float(req.interest_rate_annual),
    }])
    econ_row = compute_loan_economics(econ_input, catalog).iloc[0]

    max_npl = float(catalog["optimization"]["max_npl_rate"])
    exp_profit = float(econ_row["expected_net_profit_idr"])
    if exp_profit <= 0.0:
        recommendation = "DECLINE_NEGATIVE_PROFIT"
    elif pd_score <= max_npl:
        recommendation = "ELIGIBLE_CORE_LOW_RISK"
    elif pd_score <= max_npl * 2.0:
        recommendation = "ELIGIBLE_PORTFOLIO_CAP_DEPENDENT"
    else:
        recommendation = "DECLINE_HIGH_DEFAULT_RISK"

    return {
        "model_name": model_name,
        "scoring_engine": "LIVE_LIGHTGBM_JOBLIB",
        "derived_ratios": {
            "dti_ratio": dti_ratio,
            "collateral_coverage_ratio": coverage_ratio,
            "effective_employment_years": emp_years,
        },
        "pd_score": round(pd_score, 6),
        "risk_grade": risk_grade,
        "lgd_rate": float(econ_row["lgd_rate"]),
        "net_interest_income_idr": float(econ_row["net_interest_income_idr"]),
        "opex_cost_idr": float(econ_row["opex_cost_idr"]),
        "expected_loss_idr": float(econ_row["expected_loss_idr"]),
        "expected_net_profit_idr": exp_profit,
        "raroc_pct": float(econ_row["raroc_pct"]),
        "policy_recommendation": recommendation,
    }


@app.get("/api/export-excel")
def api_export_excel(
    max_capital_idr: float | None = Query(default=None, ge=1_000_000_000, le=200_000_000_000),
    max_npl_rate: float | None = Query(default=None, ge=0.005, le=0.10),
):
    """Download default optimal_loan_portfolio.xlsx or dynamic simulation workbook."""
    catalog = get_catalog()
    default_cap = float(catalog["optimization"]["max_capital_idr"])
    default_npl = float(catalog["optimization"]["max_npl_rate"])
    default_xlsx = resolve_project_path(catalog["project"]["excel_report_path"])

    is_default_policy = (
        (max_capital_idr is None or abs(max_capital_idr - default_cap) < 1.0)
        and (max_npl_rate is None or abs(max_npl_rate - default_npl) < 1e-6)
    )
    if is_default_policy and default_xlsx.exists():
        return FileResponse(
            path=str(default_xlsx),
            filename="optimal_loan_portfolio.xlsx",
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    sim_cap = float(max_capital_idr if max_capital_idr is not None else default_cap)
    sim_npl = float(max_npl_rate if max_npl_rate is not None else default_npl)
    try:
        sim_res, alloc_df = _run_simulation_internal(sim_cap, sim_npl)
    except RuntimeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    overview = load_overview_payload(catalog, runtime_mode="LIVE_FASTAPI")
    wb = Workbook()
    ws_sum = wb.active
    ws_sum.title = "Simulated_Summary"
    summary_df = pd.DataFrame([sim_res["summary"]])
    _write_dataframe_table(ws_sum, summary_df, start_row=1, start_col=1)
    _autosize_columns(ws_sum)

    ws_app = wb.create_sheet("Approved_Portfolio")
    approved_df = alloc_df[alloc_df["decision"] == "APPROVED"].copy().reset_index(drop=True)
    _write_dataframe_table(ws_app, approved_df, start_row=1, start_col=1)
    _autosize_columns(ws_app)

    ws_all = wb.create_sheet("All_Scored_Applications")
    _write_dataframe_table(ws_all, alloc_df, start_row=1, start_col=1)
    _autosize_columns(ws_all)

    ws_ef = wb.create_sheet("Efficient_Frontier")
    _write_dataframe_table(ws_ef, pd.DataFrame(overview["efficient_frontier"]), start_row=1, start_col=1)
    _autosize_columns(ws_ef)

    buffer = BytesIO()
    wb.save(buffer)
    buffer.seek(0)
    filename = f"simulated_portfolio_cap_{int(sim_cap // 1_000_000_000)}B_npl_{sim_npl * 100:.1f}pct.xlsx"
    return StreamingResponse(
        buffer,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/")
def serve_index():
    """Serve the Banking Control Tower single-page application."""
    index_file = SITE_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="app/site/index.html not found")
    return FileResponse(str(index_file), media_type="text/html")


@app.get("/data.json")
def serve_static_data_json():
    """Serve static snapshot JSON when previewing app/site assets locally."""
    data_file = SITE_DIR / "data.json"
    if not data_file.exists():
        raise HTTPException(status_code=404, detail="app/site/data.json not found")
    return FileResponse(str(data_file), media_type="application/json")


@app.get("/optimal_loan_portfolio.xlsx")
def serve_static_excel():
    """Serve static Excel copy when previewing app/site assets locally."""
    xlsx_file = SITE_DIR / "optimal_loan_portfolio.xlsx"
    if not xlsx_file.exists():
        raise HTTPException(status_code=404, detail="app/site/optimal_loan_portfolio.xlsx not found")
    return FileResponse(
        str(xlsx_file),
        filename="optimal_loan_portfolio.xlsx",
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
