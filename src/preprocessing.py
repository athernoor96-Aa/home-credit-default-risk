
"""
Preprocessing module for the Home Credit Default Risk project.

Defines the final model predictors, feature groups, stratified
data splits and leakage-safe preprocessing pipeline.
"""

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer, MissingIndicator
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    FunctionTransformer
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline



# 1. FINAL MODEL FEATURE SPECIFICATION


SELECTED_FEATURES = [
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
    "EMPLOYED_YEARS",
    "DAYS_EMPLOYED_ANOM",
    "CNT_FAM_MEMBERS",
    "CNT_CHILDREN",
    "CREDIT_INCOME_RATIO",
    "ANNUITY_INCOME_RATIO",
    "CREDIT_TERM",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
    "OCCUPATION_TYPE"
]



# 2. FEATURE GROUPS

SKEWED_FINANCIAL_COLS = [
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE"
]

CATEGORICAL_COLS = [
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
    "OCCUPATION_TYPE"
]

NUMERIC_COLS = [
    col for col in SELECTED_FEATURES
    if col not in SKEWED_FINANCIAL_COLS
    and col not in CATEGORICAL_COLS
]



# 3. FEATURE SPECIFICATION VALIDATION


def validate_feature_groups():
    """Validate feature groups against the final 19 predictors."""

    all_features = (
        SKEWED_FINANCIAL_COLS
        + NUMERIC_COLS
        + CATEGORICAL_COLS
    )

    assert len(SELECTED_FEATURES) == 19
    assert len(SKEWED_FINANCIAL_COLS) == 4
    assert len(NUMERIC_COLS) == 10
    assert len(CATEGORICAL_COLS) == 5
    assert len(set(all_features)) == 19
    assert set(all_features) == set(SELECTED_FEATURES)

    assert "CODE_GENDER" not in SELECTED_FEATURES
    assert "DAYS_BIRTH" not in SELECTED_FEATURES
    assert "TARGET" not in SELECTED_FEATURES
    assert "SK_ID_CURR" not in SELECTED_FEATURES

    return True



# 4. STRATIFIED TRAIN / VALIDATION / TEST SPLIT


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    random_state: int = 42
):
    """
    Create stratified 80/10/10 train, validation and test splits.

    The test set is held out from model development.
    """

    X_dev, X_test, y_dev, y_test = train_test_split(
        X,
        y,
        test_size=0.10,
        random_state=random_state,
        stratify=y
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_dev,
        y_dev,
        test_size=1 / 9,
        random_state=random_state,
        stratify=y_dev
    )

    return X_train, X_val, X_test, y_train, y_val, y_test



# 5. PREPROCESSING PIPELINES


def build_preprocessor():
    """
    Build the combined preprocessing transformer.

    Monetary: median imputation, log1p and standardisation.
    Numeric: median imputation and standardisation.
    Categorical: explicit missing category and one-hot encoding.
    Missing indicators: created for features missing in training.
    """

    monetary_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        (
            "log_transform",
            FunctionTransformer(
                np.log1p,
                feature_names_out="one-to-one"
            )
        ),
        ("scaler", StandardScaler())
    ])

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="Missing"
            )
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=0.005,
                sparse_output=False
            )
        )
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "monetary",
                monetary_pipeline,
                SKEWED_FINANCIAL_COLS
            ),
            (
                "numeric",
                numeric_pipeline,
                NUMERIC_COLS
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_COLS
            ),
            (
                "monetary_missing",
                MissingIndicator(
                    features="missing-only",
                    error_on_new=False
                ),
                SKEWED_FINANCIAL_COLS
            ),
            (
                "numeric_missing",
                MissingIndicator(
                    features="missing-only",
                    error_on_new=False
                ),
                NUMERIC_COLS
            )
        ],
        remainder="drop",
        verbose_feature_names_out=True
    )

    return preprocessor


# 6. FIT AND TRANSFORM WITHOUT DATA LEAKAGE


def fit_transform_datasets(
    preprocessor,
    X_train,
    X_val,
    X_test
):
    """
    Fit preprocessing on training data only.
    Transform validation and test using the fitted pipeline.
    """

    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)

    return (
        X_train_processed,
        X_val_processed,
        X_test_processed
    )
