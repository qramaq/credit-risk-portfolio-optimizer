"""Loan-level economic valuation (NII, Opex, Expected Loss, Expected Net Profit, RAROC)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_amortized_interest_and_avg_balance(
    principal: np.ndarray,
    annual_rate: np.ndarray,
    tenor_months: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute scheduled annuity gross interest and average outstanding principal balance."""
    monthly_rate = annual_rate / 12.0
    n = tenor_months.astype(float)

    # Standard annuity payment formula: PMT = P * r / (1 - (1 + r)^-n)
    discount_factor = 1.0 - np.power(1.0 + monthly_rate, -n)
    pmt = np.where(monthly_rate > 0.0, principal * monthly_rate / discount_factor, principal / n)
    gross_interest = np.maximum(pmt * n - principal, 0.0)

    # Exact average principal balance across monthly amortization schedule
    avg_balance = np.zeros_like(principal, dtype=float)
    for idx in range(len(principal)):
        bal = float(principal[idx])
        r = float(monthly_rate[idx])
        payment = float(pmt[idx])
        months = int(tenor_months[idx])
        bal_sum = 0.0
        for _ in range(months):
            bal_sum += bal
            interest_part = bal * r
            principal_part = payment - interest_part
            bal = max(0.0, bal - principal_part)
        avg_balance[idx] = bal_sum / months

    return gross_interest, avg_balance


def compute_loan_economics(df: pd.DataFrame, catalog: dict[str, Any]) -> pd.DataFrame:
    """Attach LGD, NII, Opex, Expected Loss, Expected Net Profit, and RAROC to scored loans."""
    econ_cfg = catalog["economics"]
    cost_of_funds = float(econ_cfg["cost_of_funds_annual"])
    opex_rate = float(econ_cfg["opex_rate"])
    lgd_map: dict[str, float] = {k: float(v) for k, v in econ_cfg["lgd_by_collateral"].items()}

    out = df.copy()
    principal = out["loan_amount_idr"].to_numpy(dtype=float)
    annual_rate = out["interest_rate_annual"].to_numpy(dtype=float)
    tenor_months = out["tenor_months"].to_numpy(dtype=int)
    pd_arr = out["pd_score"].to_numpy(dtype=float)

    lgd_arr = out["collateral_type"].map(lgd_map).to_numpy(dtype=float)
    gross_interest, avg_balance = compute_amortized_interest_and_avg_balance(
        principal, annual_rate, tenor_months
    )
    funding_cost = avg_balance * cost_of_funds * (tenor_months.astype(float) / 12.0)
    nii = gross_interest - funding_cost
    opex_cost = principal * opex_rate * (tenor_months.astype(float) / 12.0)
    expected_loss = pd_arr * lgd_arr * principal
    expected_net_profit = (1.0 - pd_arr) * nii - expected_loss - opex_cost
    raroc_pct = np.where(principal > 0.0, (expected_net_profit / principal) * 100.0, 0.0)

    out["lgd_rate"] = np.round(lgd_arr, 4)
    out["net_interest_income_idr"] = np.round(nii, 2)
    out["opex_cost_idr"] = np.round(opex_cost, 2)
    out["expected_loss_idr"] = np.round(expected_loss, 2)
    out["expected_net_profit_idr"] = np.round(expected_net_profit, 2)
    out["raroc_pct"] = np.round(raroc_pct, 4)
    return out
