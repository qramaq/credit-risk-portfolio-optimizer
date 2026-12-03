"""Zero-leakage CRISP-DM data splitting and scikit-learn ColumnTransformer builders."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def get_feature_lists(catalog: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Return ordered numeric and categorical feature column lists from data_catalog.yaml."""
    numeric_cols = list(catalog["features"]["numeric"])
    categorical_cols = list(catalog["features"]["categorical"])
    return numeric_cols, categorical_cols


def split_train_test(
    df: pd.DataFrame,
    catalog: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform deterministic 80/20 stratified train/test split PRIOR to any preprocessing."""
    numeric_cols, categorical_cols = get_feature_lists(catalog)
    feature_cols = numeric_cols + categorical_cols

    target_col = str(catalog["modeling"]["target_column"])
    test_size = float(catalog["modeling"]["test_size"])
    seed = int(catalog["project"]["random_seed"])
    use_stratify = bool(catalog["modeling"]["stratify"])

    X = df[feature_cols].copy()
    y = df[target_col].astype(int).copy()

    stratify_arg = y if use_stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=stratify_arg,
    )
    return X_train, X_test, y_train, y_test


def build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build an encapsulated ColumnTransformer (fit strictly on train folds/split only)."""
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    numeric_pipe = Pipeline(steps=num_steps)
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor
