"""Portfolio capital allocation optimization using SciPy linprog (HiGHS MILP)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import linprog


def solve_portfolio_milp(
    df_candidates: pd.DataFrame,
    max_capital_idr: float,
    max_npl_rate: float,
    integrality: int = 1,
    mip_rel_gap: float = 0.0,
) -> dict[str, Any]:
    """Solve binary MILP maximizing expected net profit under capital and NPL caps."""
    n = len(df_candidates)
    if n == 0:
        raise ValueError("Cannot optimize empty loan candidate dataset.")

    loan_amounts = df_candidates["loan_amount_idr"].to_numpy(dtype=float)
    pd_scores = df_candidates["pd_score"].to_numpy(dtype=float)
    expected_profits = df_candidates["expected_net_profit_idr"].to_numpy(dtype=float)
    expected_losses = df_candidates["expected_loss_idr"].to_numpy(dtype=float)

    # Objective: minimize -SUM(expected_net_profit_i * x_i)
    c = -expected_profits

    # Constraints:
    # 1) SUM(L_i * x_i) <= max_capital_idr
    # 2) SUM(L_i * (PD_i - max_npl_rate) * x_i) <= 0
    a_ub = np.vstack([
        loan_amounts,
        loan_amounts * (pd_scores - max_npl_rate),
    ])
    b_ub = np.array([max_capital_idr, 0.0], dtype=float)

    res = linprog(
        c=c,
        A_ub=a_ub,
        b_ub=b_ub,
        bounds=(0.0, 1.0),
        method="highs",
        integrality=np.full(n, int(integrality), dtype=int),
        options={"mip_rel_gap": float(mip_rel_gap)},
    )

    if not res.success or res.x is None:
        raise RuntimeError(
            f"MILP optimization failed for max_capital={max_capital_idr}, "
            f"max_npl={max_npl_rate:.4f}: {res.message}"
        )

    weights = np.rint(res.x).astype(float) if int(integrality) == 1 else np.clip(res.x, 0.0, 1.0)
    allocated = loan_amounts * weights
    total_allocated = float(allocated.sum())
    total_profit = float((expected_profits * weights).sum())
    total_el = float((expected_losses * weights).sum())
    weighted_npl = float((allocated * pd_scores).sum() / total_allocated) if total_allocated > 0 else 0.0
    approved_count = int((weights > 0.5).sum())

    # Strict post-solve hard constraint verification
    if total_allocated > max_capital_idr + 1.0:
        raise RuntimeError(
            f"Hard constraint violated: total_allocated={total_allocated:.2f} > {max_capital_idr:.2f}"
        )
    if weighted_npl > max_npl_rate + 1e-7:
        raise RuntimeError(
            f"Hard constraint violated: weighted_npl={weighted_npl:.6f} > {max_npl_rate:.6f}"
        )

    return {
        "weights": weights,
        "solver_status": "OPTIMAL",
        "approved_loans": approved_count,
        "total_allocated_idr": round(total_allocated, 2),
        "capital_utilization_pct": round((total_allocated / max_capital_idr) * 100.0, 4),
        "achieved_weighted_npl": round(weighted_npl, 6),
        "total_expected_loss_idr": round(total_el, 2),
        "total_expected_profit_idr": round(total_profit, 2),
        "portfolio_raroc_pct": round((total_profit / total_allocated) * 100.0, 4)
        if total_allocated > 0
        else 0.0,
    }


def _classify_rejection_reason(
    row: pd.Series,
    max_npl_rate: float,
) -> str:
    if float(row["expected_net_profit_idr"]) <= 0.0:
        return "REJECTED_NEGATIVE_EXPECTED_PROFIT"
    if float(row["pd_score"]) > max_npl_rate * 1.5:
        return "REJECTED_HIGH_PD_NPL_BUDGET"
    return "REJECTED_CAPITAL_OR_NPL_FRONTIER"


def run_portfolio_optimization(
    con: duckdb.DuckDBPyConnection,
    catalog: dict[str, Any],
    run_id: str,
) -> dict[str, Any]:
    """Run active MILP optimization (Rp 50B, <=3.5% NPL) and 8-point Efficient Frontier."""
    opt_cfg = catalog["optimization"]
    max_capital_idr = float(opt_cfg["max_capital_idr"])
    active_npl_cap = float(opt_cfg["max_npl_rate"])
    integrality = int(opt_cfg["integrality"])
    mip_rel_gap = float(opt_cfg["mip_rel_gap"])
    frontier_points = [float(p) for p in opt_cfg["frontier_npl_points"]]

    candidates_df = con.execute(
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

    # 1. Efficient Frontier simulation across 8 NPL caps (1.5% to 5.0%)
    frontier_rows: list[dict[str, Any]] = []
    active_solution: dict[str, Any] | None = None
    prev_profit = -1e18

    for idx, npl_cap in enumerate(frontier_points, start=1):
        sol = solve_portfolio_milp(
            candidates_df,
            max_capital_idr=max_capital_idr,
            max_npl_rate=npl_cap,
            integrality=integrality,
            mip_rel_gap=mip_rel_gap,
        )
        if sol["total_expected_profit_idr"] < prev_profit - 1e-2:
            raise RuntimeError(
                f"Efficient Frontier monotonicity violated at NPL cap {npl_cap:.3%}: "
                f"{sol['total_expected_profit_idr']:.2f} < {prev_profit:.2f}"
            )
        prev_profit = sol["total_expected_profit_idr"]

        is_active = abs(npl_cap - active_npl_cap) < 1e-6
        if is_active:
            active_solution = sol

        frontier_rows.append({
            "run_id": run_id,
            "point_order": idx,
            "max_npl_cap": round(npl_cap, 4),
            "max_capital_cap_idr": max_capital_idr,
            "solver_status": sol["solver_status"],
            "approved_loans": sol["approved_loans"],
            "total_allocated_idr": sol["total_allocated_idr"],
            "capital_utilization_pct": sol["capital_utilization_pct"],
            "achieved_weighted_npl": sol["achieved_weighted_npl"],
            "total_expected_loss_idr": sol["total_expected_loss_idr"],
            "total_expected_profit_idr": sol["total_expected_profit_idr"],
            "portfolio_raroc_pct": sol["portfolio_raroc_pct"],
            "is_active_policy": is_active,
        })

    if active_solution is None:
        active_solution = solve_portfolio_milp(
            candidates_df,
            max_capital_idr=max_capital_idr,
            max_npl_rate=active_npl_cap,
            integrality=integrality,
            mip_rel_gap=mip_rel_gap,
        )

    frontier_df = pd.DataFrame(frontier_rows)
    con.register("_frontier_df", frontier_df)
    con.execute("CREATE OR REPLACE TABLE mart_efficient_frontier AS SELECT * FROM _frontier_df")
    con.unregister("_frontier_df")

    # 2. Build mart_portfolio_allocation for active policy (<= 3.5% NPL, <= Rp 50B)
    alloc_df = candidates_df.copy()
    alloc_df["run_id"] = run_id
    alloc_df["allocation_weight"] = active_solution["weights"]
    alloc_df["allocated_capital_idr"] = np.round(
        alloc_df["loan_amount_idr"] * alloc_df["allocation_weight"], 2
    )
    alloc_df["decision"] = np.where(alloc_df["allocation_weight"] > 0.5, "APPROVED", "REJECTED")
    alloc_df["decision_reason"] = [
        "APPROVED_OPTIMAL_PORTFOLIO" if w > 0.5 else _classify_rejection_reason(row, active_npl_cap)
        for w, (_, row) in zip(active_solution["weights"], alloc_df.iterrows())
    ]
    alloc_df["target_max_capital_idr"] = max_capital_idr
    alloc_df["target_max_npl_rate"] = active_npl_cap

    alloc_cols = [
        "application_id",
        "run_id",
        "nik_hash",
        "loan_segment",
        "collateral_type",
        "credit_score_slik",
        "dti_ratio",
        "loan_amount_idr",
        "tenor_months",
        "interest_rate_annual",
        "pd_score",
        "risk_grade",
        "expected_loss_idr",
        "expected_net_profit_idr",
        "raroc_pct",
        "allocation_weight",
        "allocated_capital_idr",
        "decision",
        "decision_reason",
        "target_max_capital_idr",
        "target_max_npl_rate",
    ]
    alloc_mart_df = alloc_df[alloc_cols].copy()
    con.register("_alloc_df", alloc_mart_df)
    con.execute("CREATE OR REPLACE TABLE mart_portfolio_allocation AS SELECT * FROM _alloc_df")
    con.unregister("_alloc_df")

    # 3. Build single-row mart_executive_summary
    dq_rows = con.execute(
        "SELECT DISTINCT overall_dq_score, gate_passed FROM gov_dq_scorecard LIMIT 1"
    ).fetchall()
    champ_rows = con.execute(
        """
        SELECT model_name, test_roc_auc, test_pr_auc, test_brier_score, test_ks_statistic
        FROM gov_model_registry
        WHERE is_champion = TRUE
        LIMIT 1
        """
    ).fetchall()
    dq_row = dq_rows[0]
    champ_row = champ_rows[0]

    exec_summary_df = pd.DataFrame([
        {
            "run_id": run_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "overall_dq_score": float(dq_row[0]),
            "dq_gate_passed": bool(dq_row[1]),
            "champion_model": str(champ_row[0]),
            "champion_test_roc_auc": float(champ_row[1]),
            "champion_test_pr_auc": float(champ_row[2]),
            "champion_test_brier_score": float(champ_row[3]),
            "champion_test_ks_statistic": float(champ_row[4]),
            "total_applications_scored": int(len(alloc_mart_df)),
            "total_requested_capital_idr": round(float(alloc_mart_df["loan_amount_idr"].sum()), 2),
            "approved_loans": active_solution["approved_loans"],
            "rejected_loans": int(len(alloc_mart_df) - active_solution["approved_loans"]),
            "max_capital_cap_idr": max_capital_idr,
            "total_allocated_idr": active_solution["total_allocated_idr"],
            "capital_utilization_pct": active_solution["capital_utilization_pct"],
            "max_npl_cap": active_npl_cap,
            "achieved_weighted_npl": active_solution["achieved_weighted_npl"],
            "total_expected_loss_idr": active_solution["total_expected_loss_idr"],
            "total_expected_profit_idr": active_solution["total_expected_profit_idr"],
            "portfolio_raroc_pct": active_solution["portfolio_raroc_pct"],
        }
    ])

    con.register("_exec_summary_df", exec_summary_df)
    con.execute("CREATE OR REPLACE TABLE mart_executive_summary AS SELECT * FROM _exec_summary_df")
    con.unregister("_exec_summary_df")

    return {
        "active_solution": active_solution,
        "frontier": frontier_df,
        "allocation": alloc_mart_df,
        "executive_summary": exec_summary_df,
    }
