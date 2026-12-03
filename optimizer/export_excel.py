"""Executive multi-sheet Excel exporter sourced 100% from DuckDB marts and governance tables."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from metadata.catalog_loader import resolve_project_path


_HEADER_FILL = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
_SUBHEADER_FILL = PatternFill(start_color="D9E2EC", end_color="D9E2EC", fill_type="solid")
_ACCENT_FILL = PatternFill(start_color="E6F4EA", end_color="E6F4EA", fill_type="solid")
_HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
_TITLE_FONT = Font(name="Calibri", size=14, bold=True, color="1B365D")
_SECTION_FONT = Font(name="Calibri", size=11, bold=True, color="1B365D")

_IDR_COLUMNS = {
    "loan_amount_idr",
    "expected_loss_idr",
    "expected_net_profit_idr",
    "allocated_capital_idr",
    "target_max_capital_idr",
    "max_capital_cap_idr",
    "total_allocated_idr",
    "total_expected_loss_idr",
    "total_expected_profit_idr",
    "marginal_profit_idr",
}

_PCT_COLUMNS = {
    "interest_rate_annual",
    "pd_score",
    "max_npl_cap",
    "achieved_weighted_npl",
    "target_max_npl_rate",
}

_PCT_100_COLUMNS = {
    "raroc_pct",
    "capital_utilization_pct",
    "portfolio_raroc_pct",
    "score_pct",
    "overall_dq_score",
    "threshold_pct",
    "hash_format_valid_pct",
}


def _apply_number_format(cell: Any, col_name: str, value: Any) -> None:
    if isinstance(value, bool) or value is None:
        return
    if col_name in _IDR_COLUMNS:
        cell.number_format = "#,##0"
    elif col_name in _PCT_COLUMNS:
        cell.number_format = "0.00%"
    elif col_name in _PCT_100_COLUMNS:
        cell.number_format = "0.00"
    elif col_name in {"cv_roc_auc_mean", "cv_roc_auc_std", "test_roc_auc", "test_pr_auc", "test_brier_score", "test_log_loss", "test_ks_statistic", "test_f1_score", "dti_ratio"}:
        cell.number_format = "0.0000"
    elif col_name in {"approved_loans", "credit_score_slik", "tenor_months", "point_order", "train_rows", "test_rows", "passed_checks", "total_checks", "raw_pii_columns_found"}:
        cell.number_format = "#,##0"


def _write_dataframe_table(ws: Any, df: pd.DataFrame, start_row: int = 1, start_col: int = 1) -> int:
    """Write DataFrame with exact unrounded numeric values and clean formatting."""
    headers = list(df.columns)
    for col_offset, col_name in enumerate(headers):
        cell = ws.cell(row=start_row, column=start_col + col_offset, value=col_name)
        cell.fill = _HEADER_FILL
        cell.font = _HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center")

    for row_offset, record in enumerate(df.itertuples(index=False, name=None), start=1):
        excel_row = start_row + row_offset
        for col_offset, (col_name, val) in enumerate(zip(headers, record)):
            # Preserve Python primitives cleanly (avoid numpy scalar issues in openpyxl)
            if pd.isna(val):
                clean_val = None
            elif hasattr(val, "item"):
                clean_val = val.item()
            else:
                clean_val = val
            cell = ws.cell(row=excel_row, column=start_col + col_offset, value=clean_val)
            _apply_number_format(cell, col_name, clean_val)

    return start_row + len(df)


def _autosize_columns(ws: Any, min_width: int = 12, max_width: int = 38) -> None:
    for col_cells in ws.columns:
        max_len = 0
        col_idx = col_cells[0].column
        for cell in col_cells:
            val_str = str(cell.value or "")
            if len(val_str) > max_len:
                max_len = len(val_str)
        ws.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 3, min_width), max_width)


def export_portfolio_report(
    con: duckdb.DuckDBPyConnection,
    catalog: dict[str, Any],
    report_path: Path | None = None,
) -> Path:
    """Export 5-sheet Excel executive workbook directly from DuckDB governance and mart tables."""
    out_path = report_path or resolve_project_path(catalog["project"]["excel_report_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    exec_df = con.execute("SELECT * FROM mart_executive_summary LIMIT 1").fetchdf()
    alloc_df = con.execute("SELECT * FROM mart_portfolio_allocation ORDER BY application_id").fetchdf()
    approved_df = alloc_df[alloc_df["decision"] == "APPROVED"].copy().reset_index(drop=True)
    frontier_df = con.execute("SELECT * FROM mart_efficient_frontier ORDER BY point_order").fetchdf()
    dq_df = con.execute("SELECT * FROM gov_dq_scorecard ORDER BY dimension").fetchdf()
    pii_df = con.execute("SELECT * FROM gov_pii_audit_log ORDER BY table_name").fetchdf()
    model_df = con.execute("SELECT * FROM gov_model_registry ORDER BY is_champion DESC, model_name").fetchdf()

    if exec_df.empty:
        raise RuntimeError("mart_executive_summary is empty; run portfolio optimization before Excel export.")

    summary = exec_df.iloc[0]
    frontier_df = frontier_df.copy()
    frontier_df["marginal_profit_idr"] = frontier_df["total_expected_profit_idr"].diff().fillna(0.0)

    wb = Workbook()

    # Sheet 1: Executive_Summary
    ws_exec = wb.active
    ws_exec.title = "Executive_Summary"
    ws_exec["A1"] = "DAMA-DMBOK Credit Risk & Optimal Loan Portfolio Executive Summary"
    ws_exec["A1"].font = _TITLE_FONT
    ws_exec["A2"] = f"Run ID: {summary['run_id']} | Generated At: {summary['generated_at']}"

    ws_exec["A4"] = "Metric"
    ws_exec["B4"] = "Value"
    ws_exec["C4"] = "Policy / Target"
    for col_letter in ["A", "B", "C"]:
        ws_exec[f"{col_letter}4"].fill = _HEADER_FILL
        ws_exec[f"{col_letter}4"].font = _HEADER_FONT

    kpi_rows = [
        ("Overall DQ Score (%)", float(summary["overall_dq_score"]), ">= 95.00%", "0.00"),
        ("DQ Hard Gate Passed", bool(summary["dq_gate_passed"]), "TRUE", None),
        ("Champion ML Model", str(summary["champion_model"]), "CRISP-DM Champion", None),
        ("Champion Test ROC-AUC", float(summary["champion_test_roc_auc"]), "Holdout 20% (n=320)", "0.0000"),
        ("Champion Test PR-AUC", float(summary["champion_test_pr_auc"]), "Holdout 20% (n=320)", "0.0000"),
        ("Champion Test Brier Score", float(summary["champion_test_brier_score"]), "Calibration (lower better)", "0.0000"),
        ("Champion Test KS Statistic", float(summary["champion_test_ks_statistic"]), "Separation power", "0.0000"),
        ("Total Applications Scored", int(summary["total_applications_scored"]), "400 New Applications", "#,##0"),
        ("Total Requested Capital (IDR)", float(summary["total_requested_capital_idr"]), "Pipeline Demand", "#,##0"),
        ("Approved Loans Count", int(summary["approved_loans"]), "Binary MILP (HiGHS)", "#,##0"),
        ("Rejected Loans Count", int(summary["rejected_loans"]), "Capital / Risk Filtered", "#,##0"),
        ("Total Allocated Capital (IDR)", float(summary["total_allocated_idr"]), f"<= {float(summary['max_capital_cap_idr']):,.0f}", "#,##0"),
        ("Capital Utilization (%)", float(summary["capital_utilization_pct"]), "Max 100.00%", "0.00"),
        ("Achieved Weighted NPL", float(summary["achieved_weighted_npl"]), f"<= {float(summary['max_npl_cap']):.2%}", "0.00%"),
        ("Total Expected Net Profit (IDR)", float(summary["total_expected_profit_idr"]), "Maximized Objective", "#,##0"),
        ("Total Expected Loss (IDR)", float(summary["total_expected_loss_idr"]), "PD x LGD x EAD", "#,##0"),
        ("Portfolio RAROC (%)", float(summary["portfolio_raroc_pct"]), "Expected Net Profit / Capital", "0.00"),
    ]

    for idx, (label, val, policy, num_fmt) in enumerate(kpi_rows, start=5):
        ws_exec.cell(row=idx, column=1, value=label)
        val_cell = ws_exec.cell(row=idx, column=2, value=val)
        if num_fmt:
            val_cell.number_format = num_fmt
        ws_exec.cell(row=idx, column=3, value=policy)

    # Embedded Frontier summary table & Chart on Executive_Summary
    ws_exec["E4"] = "Efficient Frontier Preview (NPL Cap vs Expected Net Profit)"
    ws_exec["E4"].font = _SECTION_FONT
    frontier_preview = frontier_df[
        ["max_npl_cap", "approved_loans", "total_allocated_idr", "achieved_weighted_npl", "total_expected_profit_idr"]
    ]
    end_preview_row = _write_dataframe_table(ws_exec, frontier_preview, start_row=5, start_col=5)

    chart = LineChart()
    chart.title = "Efficient Frontier: NPL Risk Cap vs Expected Net Profit (IDR)"
    chart.y_axis.title = "Expected Net Profit (IDR)"
    chart.x_axis.title = "Max NPL Cap"
    data_ref = Reference(ws_exec, min_col=9, min_row=5, max_row=end_preview_row)
    cats_ref = Reference(ws_exec, min_col=5, min_row=6, max_row=end_preview_row)
    chart.add_data(data_ref, titles_from_data=True)
    chart.set_categories(cats_ref)
    chart.width = 18
    chart.height = 10
    ws_exec.add_chart(chart, "E16")
    _autosize_columns(ws_exec)

    # Sheet 2: Approved_Portfolio
    ws_app = wb.create_sheet("Approved_Portfolio")
    ws_app["A1"] = "Optimal Approved Loan Portfolio (PII Masked with Salted SHA-256)"
    ws_app["A1"].font = _TITLE_FONT
    _write_dataframe_table(ws_app, approved_df, start_row=3, start_col=1)
    ws_app.freeze_panes = "A4"
    _autosize_columns(ws_app)

    # Sheet 3: All_Scored_Applications
    ws_all = wb.create_sheet("All_Scored_Applications")
    ws_all["A1"] = "All 400 Scored Loan Applications & MILP Allocation Decisions"
    ws_all["A1"].font = _TITLE_FONT
    _write_dataframe_table(ws_all, alloc_df, start_row=3, start_col=1)
    ws_all.freeze_panes = "A4"
    _autosize_columns(ws_all)

    # Sheet 4: Efficient_Frontier
    ws_ef = wb.create_sheet("Efficient_Frontier")
    ws_ef["A1"] = "Efficient Frontier Simulation (8 NPL Risk Caps: 1.5% - 5.0%)"
    ws_ef["A1"].font = _TITLE_FONT
    ef_end_row = _write_dataframe_table(ws_ef, frontier_df, start_row=3, start_col=1)
    for row_idx in range(4, ef_end_row + 1):
        if ws_ef.cell(row=row_idx, column=13).value is True:
            for col_idx in range(1, len(frontier_df.columns) + 1):
                ws_ef.cell(row=row_idx, column=col_idx).fill = _ACCENT_FILL
    _autosize_columns(ws_ef)

    # Sheet 5: Governance_&_Model_Audit
    ws_gov = wb.create_sheet("Governance_&_Model_Audit")
    ws_gov["A1"] = "DAMA-DMBOK Data Quality Scorecard (6 Dimensions, Hard Gate >= 95.0%)"
    ws_gov["A1"].font = _TITLE_FONT
    dq_end_row = _write_dataframe_table(ws_gov, dq_df, start_row=3, start_col=1)

    pii_title_row = dq_end_row + 2
    ws_gov.cell(row=pii_title_row, column=1, value="DAMA-DMBOK PII Masking Audit Log").font = _SECTION_FONT
    pii_end_row = _write_dataframe_table(ws_gov, pii_df, start_row=pii_title_row + 1, start_col=1)

    ml_title_row = pii_end_row + 2
    ws_gov.cell(row=ml_title_row, column=1, value="CRISP-DM Model Registry (Baseline Logistic Regression vs LightGBM)").font = _SECTION_FONT
    _write_dataframe_table(ws_gov, model_df, start_row=ml_title_row + 1, start_col=1)
    _autosize_columns(ws_gov)

    wb.save(out_path)
    return out_path
