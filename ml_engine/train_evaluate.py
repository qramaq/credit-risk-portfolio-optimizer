"""Deterministic CRISP-DM model training, comparison (LR vs LightGBM), and registry."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline

from data_pipeline.dq_engine import assert_dq_gate_passed
from metadata.catalog_loader import resolve_project_path
from ml_engine.preprocessing import build_preprocessor, get_feature_lists, split_train_test


def _compute_ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(np.abs(tpr - fpr)))


def _find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Select decision threshold using out-of-fold train predictions only (zero test leakage)."""
    best_thresh = 0.5
    best_f1 = -1.0
    for thresh in np.linspace(0.08, 0.65, 58):
        score = f1_score(y_true, (y_prob >= thresh).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thresh = float(thresh)
    return best_thresh


def _extract_top_feature_importances(
    fitted_pipe: Pipeline,
    top_k: int = 10,
) -> dict[str, float]:
    """Extract normalized top-k feature importances from a fitted sklearn Pipeline."""
    preprocessor = fitted_pipe.named_steps["preprocessor"]
    estimator = fitted_pipe.named_steps["classifier"]
    feature_names = list(preprocessor.get_feature_names_out())

    if hasattr(estimator, "feature_importances_"):
        raw_imp = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        raw_imp = np.abs(np.asarray(estimator.coef_[0], dtype=float))
    else:
        return {}

    total = float(raw_imp.sum())
    if total > 0:
        norm_imp = raw_imp / total
    else:
        norm_imp = raw_imp

    pairs = sorted(
        zip(feature_names, norm_imp.tolist()),
        key=lambda item: item[1],
        reverse=True,
    )[:top_k]
    return {name: round(float(val), 6) for name, val in pairs}


def _build_candidate_pipelines(catalog: dict[str, Any]) -> list[tuple[str, Pipeline, dict[str, Any]]]:
    numeric_cols, categorical_cols = get_feature_lists(catalog)
    seed = int(catalog["project"]["random_seed"])
    mod_cfg = catalog["modeling"]

    lr_params = {
        "max_iter": int(mod_cfg["logistic_regression"]["max_iter"]),
        "C": float(mod_cfg["logistic_regression"]["C"]),
        "random_state": seed,
    }
    lr_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numeric_cols, categorical_cols, scale_numeric=True)),
            ("classifier", LogisticRegression(**lr_params)),
        ]
    )

    lgb_cfg = mod_cfg["lightgbm"]
    lgb_params = {
        "n_estimators": int(lgb_cfg["n_estimators"]),
        "learning_rate": float(lgb_cfg["learning_rate"]),
        "max_depth": int(lgb_cfg["max_depth"]),
        "num_leaves": int(lgb_cfg["num_leaves"]),
        "min_child_samples": int(lgb_cfg["min_child_samples"]),
        "subsample": float(lgb_cfg["subsample"]),
        "subsample_freq": 1,
        "colsample_bytree": float(lgb_cfg["colsample_bytree"]),
        "reg_alpha": float(lgb_cfg["reg_alpha"]),
        "reg_lambda": float(lgb_cfg["reg_lambda"]),
        "random_state": seed,
        "deterministic": True,
        "force_col_wise": True,
        "n_jobs": 1,
        "verbose": -1,
    }
    lgb_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numeric_cols, categorical_cols, scale_numeric=False)),
            ("classifier", LGBMClassifier(**lgb_params)),
        ]
    )

    return [
        ("LogisticRegression_Baseline", lr_pipe, lr_params),
        ("LightGBM_Champion", lgb_pipe, lgb_params),
    ]


def train_and_evaluate_models(
    con: duckdb.DuckDBPyConnection,
    catalog: dict[str, Any],
    run_id: str,
    model_path: Path | None = None,
) -> dict[str, Any]:
    """Enforce DQ gate, run zero-leakage CRISP-DM comparison, and persist Champion model."""
    overall_dq = assert_dq_gate_passed(con, catalog)

    hist_df = con.execute("SELECT * FROM dw_loans_historical ORDER BY loan_id").fetchdf()
    X_train, X_test, y_train, y_test = split_train_test(hist_df, catalog)

    seed = int(catalog["project"]["random_seed"])
    cv_folds = int(catalog["modeling"]["cv_folds"])
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)

    candidates = _build_candidate_pipelines(catalog)
    trained_at = datetime.now(timezone.utc).isoformat()
    registry_records: list[dict[str, Any]] = []
    evaluated_pipelines: dict[str, Pipeline] = {}

    for model_name, pipe, params in candidates:
        # 5-fold CV strictly inside training split (zero test leakage)
        cv_auc_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
        oof_train_probs = cross_val_predict(
            pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1
        )[:, 1]
        opt_thresh = _find_optimal_f1_threshold(y_train.to_numpy(), oof_train_probs)

        # Fit strictly on X_train, evaluate on identical holdout X_test
        fitted_pipe = clone(pipe)
        fitted_pipe.fit(X_train, y_train)
        evaluated_pipelines[model_name] = fitted_pipe

        test_probs = fitted_pipe.predict_proba(X_test)[:, 1]
        test_preds = (test_probs >= opt_thresh).astype(int)

        test_roc_auc = float(roc_auc_score(y_test, test_probs))
        test_pr_auc = float(average_precision_score(y_test, test_probs))
        test_brier = float(brier_score_loss(y_test, test_probs))
        test_logloss = float(log_loss(y_test, test_probs))
        test_ks = _compute_ks_statistic(y_test.to_numpy(), test_probs)
        test_f1 = float(f1_score(y_test, test_preds, zero_division=0))
        top_imp = _extract_top_feature_importances(fitted_pipe, top_k=10)

        registry_records.append({
            "run_id": run_id,
            "trained_at": trained_at,
            "model_name": model_name,
            "is_champion": False,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "cv_roc_auc_mean": round(float(np.mean(cv_auc_scores)), 6),
            "cv_roc_auc_std": round(float(np.std(cv_auc_scores)), 6),
            "test_roc_auc": round(test_roc_auc, 6),
            "test_pr_auc": round(test_pr_auc, 6),
            "test_brier_score": round(test_brier, 6),
            "test_log_loss": round(test_logloss, 6),
            "test_ks_statistic": round(test_ks, 6),
            "test_f1_score": round(test_f1, 6),
            "decision_threshold": round(opt_thresh, 4),
            "hyperparams_json": json.dumps(params),
            "feature_importance_json": json.dumps(top_imp),
        })

    # Select champion by highest test_roc_auc, tie-breaker lowest test_brier_score
    champion_record = max(
        registry_records,
        key=lambda rec: (rec["test_roc_auc"], -rec["test_brier_score"]),
    )
    champion_name = str(champion_record["model_name"])
    for rec in registry_records:
        rec["is_champion"] = rec["model_name"] == champion_name

    registry_df = pd.DataFrame(registry_records)
    con.register("_model_registry_df", registry_df)
    con.execute("CREATE OR REPLACE TABLE gov_model_registry AS SELECT * FROM _model_registry_df")
    con.unregister("_model_registry_df")

    # Refit winning pipeline specification on all 1,600 historical rows for production scoring
    numeric_cols, categorical_cols = get_feature_lists(catalog)
    feature_cols = numeric_cols + categorical_cols
    X_full = hist_df[feature_cols].copy()
    y_full = hist_df[str(catalog["modeling"]["target_column"])].astype(int).copy()

    winning_template = dict((name, pipe) for name, pipe, _ in candidates)[champion_name]
    production_pipe = clone(winning_template)
    production_pipe.fit(X_full, y_full)

    out_model_path = model_path or resolve_project_path(catalog["project"]["model_path"])
    out_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "run_id": run_id,
            "model_name": champion_name,
            "feature_cols": feature_cols,
            "pipeline": production_pipe,
        },
        out_model_path,
    )

    return {
        "overall_dq_score": overall_dq,
        "champion_model": champion_name,
        "model_path": str(out_model_path),
        "registry": registry_df,
    }
