"""
Model definitions and hyper-parameter tuning for the Home Credit project.

Tuning uses the transformed training and validation data (preprocessor
fitted on the training set only). The final models are full pipelines
(preprocessing + model) so they can be refitted inside cross-validation
folds and explained with SHAP on the raw features.
"""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
from xgboost import XGBClassifier

from src.preprocessing import build_preprocessor


# Search spaces (as in the thesis)
LR_C_VALUES = [0.01, 0.1, 1.0]
RF_GRID = [
    dict(max_depth=8, min_samples_leaf=100),
    dict(max_depth=12, min_samples_leaf=50),
    dict(max_depth=16, min_samples_leaf=100),
    dict(max_depth=None, min_samples_leaf=200),
]
XGB_SPACE = {
    "max_depth": [3, 4, 5, 6],
    "learning_rate": [0.02, 0.05, 0.1],
    "min_child_weight": [1, 5, 20],
    "subsample": [0.7, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "reg_lambda": [1, 5, 20],
}
XGB_N_ITER = 8


def make_pipeline(model):
    """Preprocessing + model as one pipeline (refitted as a whole)."""
    return Pipeline([("prepare", build_preprocessor()), ("model", model)])


def validation_metrics(y_val, p):
    """Metrics used for tuning; ROC-AUC is the selection metric."""
    return {
        "val_roc_auc": roc_auc_score(y_val, p),
        "val_pr_auc": average_precision_score(y_val, p),
        "val_log_loss": log_loss(y_val, p),
    }


def tune_logistic_regression(Xtr, ytr, Xva, yva, c_values=LR_C_VALUES):
    rows = []
    for C in c_values:
        m = LogisticRegression(C=C, max_iter=2000).fit(Xtr, ytr)
        rows.append({"model": "Logistic Regression", "params": {"C": C},
                     **validation_metrics(yva, m.predict_proba(Xva)[:, 1])})
    best = max(rows, key=lambda r: r["val_roc_auc"])["params"]
    return best, rows


def tune_random_forest(Xtr, ytr, Xva, yva, random_state=42, grid=RF_GRID):
    rows = []
    for g in grid:
        m = RandomForestClassifier(n_estimators=300, max_features="sqrt", n_jobs=-1,
                                   random_state=random_state, **g).fit(Xtr, ytr)
        rows.append({"model": "Random Forest", "params": dict(g),
                     **validation_metrics(yva, m.predict_proba(Xva)[:, 1])})
    best = max(rows, key=lambda r: r["val_roc_auc"])["params"]
    return best, rows


def tune_xgboost(Xtr, ytr, Xva, yva, random_state=42, space=XGB_SPACE, n_iter=XGB_N_ITER):
    """Random search with early stopping on the validation set."""
    rows = []
    for g in ParameterSampler(space, n_iter=n_iter, random_state=random_state):
        m = XGBClassifier(n_estimators=2000, early_stopping_rounds=50, eval_metric="auc",
                          tree_method="hist", n_jobs=-1, random_state=random_state, **g)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        params = {**g, "n_estimators": int(m.best_iteration) + 1}
        rows.append({"model": "XGBoost", "params": params,
                     **validation_metrics(yva, m.predict_proba(Xva)[:, 1])})
    best = max(rows, key=lambda r: r["val_roc_auc"])["params"]
    return best, rows


def build_models(best_lr, best_rf, best_xgb, random_state=42):
    """The four final models as unfitted pipelines."""
    return {
        "Dummy Classifier": make_pipeline(DummyClassifier(strategy="prior")),
        "Logistic Regression": make_pipeline(LogisticRegression(max_iter=2000, **best_lr)),
        "Random Forest": make_pipeline(RandomForestClassifier(
            n_estimators=300, max_features="sqrt", n_jobs=-1, random_state=random_state, **best_rf)),
        "XGBoost": make_pipeline(XGBClassifier(
            tree_method="hist", n_jobs=-1, eval_metric="logloss", random_state=random_state, **best_xgb)),
    }


def tuning_table(*row_lists):
    """Combine tuning rows into one table, best first within each model."""
    rows = [r for lst in row_lists for r in lst]
    df = pd.DataFrame(rows)
    df["params"] = df["params"].astype(str)
    return df.sort_values(["model", "val_roc_auc"], ascending=[True, False]).reset_index(drop=True)
