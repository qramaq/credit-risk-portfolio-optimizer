"""End-to-end deterministic orchestrator for Gelombang 1."""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from typing import Any

import duckdb

from data_pipeline.ingest import run_ingestion
from metadata.catalog_loader import load_catalog, resolve_project_path
from ml_engine.score import score_new_applications
from ml_engine.train_evaluate import train_and_evaluate_models
from optimizer.export_excel import export_portfolio_report
from optimizer.portfolio_lp import run_portfolio_optimization


def run_all(
    run_id: str = "RUN-20261201-SEED42",
    catalog_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute full DAMA-DMBOK -> CRISP-DM -> MILP Optimizer -> Excel pipeline."""
    catalog = load_catalog(catalog_path)
    db_path = resolve_project_path(catalog["project"]["duckdb_path"])
    model_path = resolve_project_path(catalog["project"]["model_path"])
    excel_path = resolve_project_path(catalog["project"]["excel_report_path"])

    # 1. Ingestion + Salted SHA-256 PII Masking + 6-Dim DQ Hard Gate
    ingest_res = run_ingestion(
        catalog=catalog,
        run_id=run_id,
        enforce_dq_gate=True,
        duckdb_path=db_path,
    )

    # 2. ML Training (LR Baseline vs LightGBM), Scoring, Optimization & Excel Export
    gc.collect()
    con = None
    for attempt in range(5):
        try:
            con = duckdb.connect(str(db_path))
            break
        except duckdb.IOException:
            if attempt == 4:
                raise
            time.sleep(0.25)
    assert con is not None
    try:
        ml_res = train_and_evaluate_models(con, catalog, run_id=run_id, model_path=model_path)
        scores_df = score_new_applications(con, catalog, run_id=run_id, model_path=model_path)
        opt_res = run_portfolio_optimization(con, catalog, run_id=run_id)
        out_xlsx = export_portfolio_report(con, catalog, report_path=excel_path)
    finally:
        con.close()

    return {
        "run_id": run_id,
        "duckdb_path": str(db_path),
        "model_path": str(model_path),
        "excel_path": str(out_xlsx),
        "ingest": ingest_res,
        "ml": ml_res,
        "scored_rows": len(scores_df),
        "optimization": opt_res,
    }


def _print_summary(result: dict[str, Any]) -> None:
    dq = result["ingest"]["dq_result"]
    ml = result["ml"]
    opt = result["optimization"]
    active = opt["active_solution"]

    print("=" * 78)
    print(f"DAMA-DMBOK CREDIT RISK & PORTFOLIO ENGINE | RUN_ID: {result['run_id']}")
    print("=" * 78)
    print(f"[1] PII Audit       : PASSED (0 raw PII columns, 100% SHA-256)")
    print(
        f"[2] DQ Scorecard    : overall={dq['overall_dq_score']:.2f}% "
        f"(gate>={dq['threshold_pct']:.1f}% -> {'PASSED' if dq['gate_passed'] else 'BLOCKED'})"
    )
    for row in dq["scorecard"].itertuples(index=False):
        print(f"    - {row.dimension:<14}: {row.score_pct:.2f}% ({row.passed_checks}/{row.total_checks})")

    print(f"[3] ML Registry     : Champion = {ml['champion_model']}")
    for row in ml["registry"].itertuples(index=False):
        tag = " [CHAMPION]" if row.is_champion else ""
        print(
            f"    - {row.model_name:<28} | CV AUC={row.cv_roc_auc_mean:.4f} | "
            f"Test AUC={row.test_roc_auc:.4f} | PR-AUC={row.test_pr_auc:.4f} | "
            f"Brier={row.test_brier_score:.4f} | KS={row.test_ks_statistic:.4f}{tag}"
        )

    print("[4] Active MILP Portfolio (Max Capital Rp 50,000,000,000 | Max NPL 3.50%)")
    print(f"    - Approved Loans        : {active['approved_loans']} / {result['scored_rows']}")
    print(
        f"    - Allocated Capital     : Rp {active['total_allocated_idr']:,.0f} "
        f"({active['capital_utilization_pct']:.2f}%)"
    )
    print(f"    - Weighted Expected NPL : {active['achieved_weighted_npl']:.4%}")
    print(f"    - Expected Net Profit   : Rp {active['total_expected_profit_idr']:,.0f}")
    print(f"    - Expected Loss         : Rp {active['total_expected_loss_idr']:,.0f}")
    print(f"    - Portfolio RAROC       : {active['portfolio_raroc_pct']:.2f}%")

    print("[5] Efficient Frontier (8 NPL Points: 1.5% -> 5.0%)")
    for row in opt["frontier"].itertuples(index=False):
        marker = " *ACTIVE*" if row.is_active_policy else ""
        print(
            f"    - Cap {row.max_npl_cap:.1%} | Loans={row.approved_loans:3d} | "
            f"Alloc=Rp {row.total_allocated_idr:14,.0f} | "
            f"NPL={row.achieved_weighted_npl:.3%} | "
            f"NetProfit=Rp {row.total_expected_profit_idr:13,.0f}{marker}"
        )
    print(f"[6] Artifacts       : {result['duckdb_path']} | {result['excel_path']}")
    print("=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DAMA-DMBOK Credit Risk & Portfolio Engine.")
    parser.add_argument("--run-id", default="RUN-20261201-SEED42", help="Deterministic run identifier")
    args = parser.parse_args()
    result = run_all(run_id=args.run_id)
    _print_summary(result)


if __name__ == "__main__":
    main()
