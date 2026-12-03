"""Deterministic synthetic Indonesian credit portfolio data generator."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd


_FIRST_NAMES = [
    "Adi", "Agus", "Andi", "Budi", "Citra", "Dewi", "Dian", "Eko", "Fajar", "Fitri",
    "Gita", "Hendra", "Indah", "Joko", "Kartika", "Lestari", "Maya", "Nugroho", "Putri", "Rahmat",
    "Rina", "Rizky", "Sari", "Surya", "Taufik", "Utami", "Wahyu", "Wulan", "Yudi", "Zulfikar",
]

_LAST_NAMES = [
    "Pratama", "Wijaya", "Kusuma", "Santoso", "Saputra", "Hidayat", "Nugraha", "Permana", "Siregar", "Nasution",
    "Halim", "Gunawan", "Susanto", "Purnama", "Kurniawan", "Hartono", "Wibowo", "Setiawan", "Mahendra", "Suharto",
]

_PROVINCE_PREFIXES = ["3171", "3173", "3273", "3374", "3578", "1271", "5171", "6471", "7371", "1671"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _generate_pii_columns(rng: np.random.Generator, count: int, offset: int) -> dict[str, list[str]]:
    """Generate unique realistic Indonesian NIK, full names, and phone numbers."""
    niks: list[str] = []
    names: list[str] = []
    phones: list[str] = []

    for idx in range(count):
        seq = offset + idx + 1
        prefix = _PROVINCE_PREFIXES[seq % len(_PROVINCE_PREFIXES)]
        dob_code = f"{10 + (seq % 20):02d}{1 + (seq % 12):02d}{75 + (seq % 25):02d}"
        nik = f"{prefix}{dob_code}{100000 + seq:06d}"
        first = _FIRST_NAMES[int(rng.integers(0, len(_FIRST_NAMES)))]
        last = _LAST_NAMES[int(rng.integers(0, len(_LAST_NAMES)))]
        # Vary casing/spacing slightly to exercise deterministic normalization before hashing
        name = f"  {first} {last}  " if idx % 17 == 0 else f"{first} {last}"
        phone = f"08{11 + (seq % 79):02d}{1000000 + seq * 37:07d}"[:12]

        niks.append(nik)
        names.append(name)
        phones.append(phone)

    return {"nik": niks, "full_name": names, "phone_number": phones}


def _generate_features(
    rng: np.random.Generator,
    count: int,
    catalog: dict[str, Any],
) -> pd.DataFrame:
    """Generate realistic correlated credit features within data_catalog.yaml bounds."""
    age = rng.integers(22, 61, size=count)
    max_emp = np.maximum(0, age - 19)
    raw_emp = np.round(rng.gamma(shape=2.6, scale=3.2, size=count)).astype(int)
    employment_years = np.clip(raw_emp, 0, np.minimum(max_emp, 38))

    employment_status = rng.choice(
        ["PERMANENT", "CONTRACT", "SELF_EMPLOYED", "BUSINESS_OWNER"],
        size=count,
        p=[0.50, 0.20, 0.16, 0.14],
    )
    province_tier = rng.choice(
        ["TIER_1_METRO", "TIER_2_URBAN", "TIER_3_REGIONAL"],
        size=count,
        p=[0.48, 0.34, 0.18],
    )
    loan_segment = rng.choice(
        ["KPR_MORTGAGE", "SME_WORKING_CAPITAL", "MULTI_PURPOSE", "AUTO_FINANCE"],
        size=count,
        p=[0.26, 0.30, 0.24, 0.20],
    )

    # Collateral depends realistically on loan_segment
    collateral_type = np.empty(count, dtype=object)
    for i, seg in enumerate(loan_segment):
        if seg == "KPR_MORTGAGE":
            collateral_type[i] = "PROPERTY"
        elif seg == "AUTO_FINANCE":
            collateral_type[i] = "VEHICLE"
        elif seg == "SME_WORKING_CAPITAL":
            collateral_type[i] = rng.choice(["PROPERTY", "DEPOSIT", "VEHICLE", "UNSECURED"], p=[0.45, 0.20, 0.15, 0.20])
        else:
            collateral_type[i] = rng.choice(["DEPOSIT", "UNSECURED", "VEHICLE"], p=[0.20, 0.65, 0.15])

    # Latent borrower credit quality factor z in [-2.5, +2.5] (higher = stronger borrower)
    quality_z = rng.normal(0.0, 1.0, size=count)

    # Monthly income (IDR) driven by segment, employment_status, province, and quality_z
    base_income = np.where(
        loan_segment == "KPR_MORTGAGE", 24_000_000,
        np.where(loan_segment == "SME_WORKING_CAPITAL", 32_000_000,
                 np.where(loan_segment == "AUTO_FINANCE", 17_000_000, 13_000_000)),
    )
    tier_mult = np.where(province_tier == "TIER_1_METRO", 1.25, np.where(province_tier == "TIER_2_URBAN", 1.0, 0.82))
    income_noise = np.exp(rng.normal(0.0, 0.35, size=count) + 0.18 * quality_z)
    monthly_income_idr = np.round(np.clip(base_income * tier_mult * income_noise, 4_000_000, 220_000_000) / 100_000) * 100_000

    # SLIK credit score (300..850) correlated with quality_z
    slik_raw = 655 + 78 * quality_z + rng.normal(0.0, 32.0, size=count)
    credit_score_slik = np.clip(np.round(slik_raw), 320, 845).astype(int)

    # Past due 30d count & existing loans inversely correlated with quality_z
    lam_pd30 = np.exp(-1.1 - 0.95 * quality_z)
    past_due_30d_count = np.clip(rng.poisson(lam_pd30), 0, 8).astype(int)
    num_existing_loans = np.clip(rng.poisson(np.exp(0.35 - 0.25 * quality_z)), 0, 8).astype(int)

    # Debt-to-income ratio (0.05..0.85)
    dti_raw = np.clip(0.30 - 0.08 * quality_z + 0.035 * num_existing_loans + rng.normal(0.0, 0.07, size=count), 0.05, 0.85)
    monthly_debt_idr = np.round((monthly_income_idr * dti_raw) / 50_000) * 50_000
    dti_ratio = np.round(monthly_debt_idr / monthly_income_idr, 6)

    # Loan amount sized so 400 applications sum to ~Rp 115-135B (> Rp 50B cap)
    seg_loan_mult = np.where(
        loan_segment == "KPR_MORTGAGE", 19.0,
        np.where(loan_segment == "SME_WORKING_CAPITAL", 14.5,
                 np.where(loan_segment == "AUTO_FINANCE", 10.5, 6.5)),
    )
    raw_loan = monthly_income_idr * seg_loan_mult * rng.uniform(0.65, 1.35, size=count)
    loan_amount_idr = np.round(np.clip(raw_loan, 25_000_000, 1_500_000_000) / 1_000_000) * 1_000_000

    # Tenor months by segment
    tenor_months = np.empty(count, dtype=int)
    for i, seg in enumerate(loan_segment):
        if seg == "KPR_MORTGAGE":
            tenor_months[i] = int(rng.choice([36, 48, 60], p=[0.2, 0.3, 0.5]))
        elif seg == "SME_WORKING_CAPITAL":
            tenor_months[i] = int(rng.choice([12, 24, 36], p=[0.3, 0.45, 0.25]))
        elif seg == "AUTO_FINANCE":
            tenor_months[i] = int(rng.choice([24, 36, 48], p=[0.25, 0.5, 0.25]))
        else:
            tenor_months[i] = int(rng.choice([12, 24, 36], p=[0.35, 0.45, 0.20]))

    # Collateral value and coverage ratio (consistent with collateral_type)
    cov_mult = np.where(
        collateral_type == "PROPERTY", rng.uniform(1.15, 1.85, size=count),
        np.where(collateral_type == "DEPOSIT", rng.uniform(1.00, 1.30, size=count),
                 np.where(collateral_type == "VEHICLE", rng.uniform(0.95, 1.35, size=count), 0.0)),
    )
    collateral_value_idr = np.where(
        collateral_type == "UNSECURED",
        0.0,
        np.round((loan_amount_idr * cov_mult) / 1_000_000) * 1_000_000,
    )
    collateral_coverage_ratio = np.round(collateral_value_idr / loan_amount_idr, 6)

    # Savings-to-loan ratio (with ~0.5% controlled NaN to test zero-leakage imputer while preserving >99% DQ)
    savings_to_loan_ratio = np.round(
        np.clip(np.exp(-1.5 + 0.45 * quality_z + rng.normal(0.0, 0.45, size=count)), 0.02, 2.50),
        4,
    ).astype(float)
    missing_mask = rng.random(count) < 0.005
    savings_to_loan_ratio[missing_mask] = np.nan

    # Risk-based annual interest rate (8.5% to 22.5%) so higher-risk loans carry higher yield
    unsecured_premium = np.where(collateral_type == "UNSECURED", 0.042, np.where(collateral_type == "VEHICLE", 0.014, 0.0))
    seg_rate_base = np.where(
        loan_segment == "KPR_MORTGAGE", 0.088,
        np.where(loan_segment == "SME_WORKING_CAPITAL", 0.122,
                 np.where(loan_segment == "AUTO_FINANCE", 0.112, 0.145)),
    )
    risk_premium = np.clip((700 - credit_score_slik) / 8500.0, -0.012, 0.045) + 0.018 * np.maximum(dti_ratio - 0.35, 0.0)
    interest_rate_annual = np.round(
        np.clip(seg_rate_base + unsecured_premium + risk_premium + rng.normal(0.0, 0.006, size=count), 0.075, 0.240),
        4,
    )

    df = pd.DataFrame({
        "age": age.astype(int),
        "employment_years": employment_years.astype(int),
        "employment_status": employment_status,
        "monthly_income_idr": monthly_income_idr.astype(float),
        "monthly_debt_idr": monthly_debt_idr.astype(float),
        "dti_ratio": dti_ratio.astype(float),
        "credit_score_slik": credit_score_slik.astype(int),
        "num_existing_loans": num_existing_loans.astype(int),
        "past_due_30d_count": past_due_30d_count.astype(int),
        "savings_to_loan_ratio": savings_to_loan_ratio,
        "province_tier": province_tier,
        "loan_segment": loan_segment,
        "collateral_type": collateral_type,
        "collateral_value_idr": collateral_value_idr.astype(float),
        "collateral_coverage_ratio": collateral_coverage_ratio.astype(float),
        "loan_amount_idr": loan_amount_idr.astype(float),
        "tenor_months": tenor_months.astype(int),
        "interest_rate_annual": interest_rate_annual.astype(float),
    })

    # Latent non-linear default log-odds (gives LightGBM realistic edge over linear Logistic Regression)
    slik_norm = (650.0 - df["credit_score_slik"].to_numpy()) / 100.0
    dti_arr = df["dti_ratio"].to_numpy()
    pd30_arr = df["past_due_30d_count"].to_numpy()
    sav_arr = np.nan_to_num(df["savings_to_loan_ratio"].to_numpy(), nan=0.22)
    cov_arr = df["collateral_coverage_ratio"].to_numpy()
    emp_arr = df["employment_years"].to_numpy()
    is_unsecured = (df["collateral_type"].to_numpy() == "UNSECURED").astype(float)
    is_contract_or_self = np.isin(df["employment_status"].to_numpy(), ["CONTRACT", "SELF_EMPLOYED"]).astype(float)

    # Non-linear interactions & threshold effects
    double_stress = ((df["credit_score_slik"].to_numpy() < 590) & (dti_arr > 0.42)).astype(float)
    repeat_delinquent_unsecured = ((pd30_arr >= 2) & (is_unsecured == 1.0)).astype(float)
    thin_buffer_high_dti = ((sav_arr < 0.14) & (dti_arr > 0.38)).astype(float)
    short_tenure_risk = (emp_arr < 2).astype(float)
    strong_coverage_shield = (cov_arr >= 1.35).astype(float)
    sweet_spot_prime = ((df["credit_score_slik"].to_numpy() >= 720) & (pd30_arr == 0) & (dti_arr < 0.32)).astype(float)

    logit_pd = (
        -3.15
        + 0.72 * slik_norm
        + 2.15 * np.maximum(dti_arr - 0.32, 0.0)
        + 0.42 * pd30_arr
        + 0.55 * is_unsecured
        + 0.35 * is_contract_or_self
        + 1.35 * double_stress
        + 1.15 * repeat_delinquent_unsecured
        + 0.85 * thin_buffer_high_dti
        + 0.60 * short_tenure_risk
        - 0.75 * strong_coverage_shield
        - 1.05 * sweet_spot_prime
        + 0.30 * np.square(np.maximum(slik_norm, 0.0))
        + rng.normal(0.0, 0.18, size=count)
    )
    true_pd = _sigmoid(logit_pd)
    return df, true_pd


def generate_synthetic_datasets(catalog: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate deterministic historical (1,600) and new application (400) credit datasets."""
    seed = int(catalog["project"]["random_seed"])
    rng = np.random.default_rng(seed)

    hist_rows = int(catalog["datasets"]["historical_rows"])
    app_rows = int(catalog["datasets"]["application_rows"])
    ref_date = date.fromisoformat(catalog["datasets"]["reference_date"])
    hist_lookback = int(catalog["datasets"]["historical_lookback_days"])
    app_window = int(catalog["datasets"]["application_window_days"])

    # Historical dataset (1,600 rows)
    hist_df, hist_pd = _generate_features(rng, hist_rows, catalog)
    hist_pii = _generate_pii_columns(rng, hist_rows, offset=0)
    hist_df.insert(0, "loan_id", [f"HIST-{i + 1:04d}" for i in range(hist_rows)])
    hist_df.insert(1, "applicant_id", [f"CUST-{i + 1:05d}" for i in range(hist_rows)])
    hist_df.insert(2, "nik", hist_pii["nik"])
    hist_df.insert(3, "full_name", hist_pii["full_name"])
    hist_df.insert(4, "phone_number", hist_pii["phone_number"])
    hist_df["is_default"] = (rng.random(hist_rows) < hist_pd).astype(int)
    hist_offsets = rng.integers(31, hist_lookback + 1, size=hist_rows)
    hist_df["origination_date"] = [
        (ref_date - timedelta(days=int(d))).isoformat() for d in hist_offsets
    ]

    # New application dataset (400 rows) - distinct PII & no target label
    app_df, _ = _generate_features(rng, app_rows, catalog)
    app_pii = _generate_pii_columns(rng, app_rows, offset=hist_rows)
    app_df.insert(0, "application_id", [f"APP-{i + 1:04d}" for i in range(app_rows)])
    app_df.insert(1, "applicant_id", [f"CUST-{hist_rows + i + 1:05d}" for i in range(app_rows)])
    app_df.insert(2, "nik", app_pii["nik"])
    app_df.insert(3, "full_name", app_pii["full_name"])
    app_df.insert(4, "phone_number", app_pii["phone_number"])
    app_offsets = rng.integers(0, app_window, size=app_rows)
    app_df["application_date"] = [
        (ref_date - timedelta(days=int(d))).isoformat() for d in app_offsets
    ]

    return hist_df, app_df
