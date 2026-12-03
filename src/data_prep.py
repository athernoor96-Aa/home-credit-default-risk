
"""
Data preparation functions for the Home Credit Default Risk project.

This module handles employment anomalies and creates
domain-informed financial and employment features.
"""

import numpy as np
import pandas as pd


def clean_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle the DAYS_EMPLOYED sentinel value (365243).

    Creates DAYS_EMPLOYED_ANOM as an indicator and replaces
    the sentinel value with NaN.
    """
    data = df.copy()

    if "DAYS_EMPLOYED" not in data.columns:
        raise ValueError(
            "Required column 'DAYS_EMPLOYED' is missing."
        )

    data["DAYS_EMPLOYED_ANOM"] = (
        data["DAYS_EMPLOYED"] == 365243
    ).astype(int)

    data["DAYS_EMPLOYED"] = (
        data["DAYS_EMPLOYED"].replace(365243, np.nan)
    )

    return data


def engineer_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create domain-informed features used in the final
    19-predictor model specification.
    """
    data = df.copy()

    required_columns = [
        "DAYS_EMPLOYED",
        "AMT_CREDIT",
        "AMT_INCOME_TOTAL",
        "AMT_ANNUITY"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Employment duration in years
    data["EMPLOYED_YEARS"] = (
        -data["DAYS_EMPLOYED"] / 365.25
    )

    # Credit amount relative to annual income
    data["CREDIT_INCOME_RATIO"] = (
        data["AMT_CREDIT"]
        / data["AMT_INCOME_TOTAL"].replace(0, np.nan)
    )

    # Loan annuity relative to annual income
    data["ANNUITY_INCOME_RATIO"] = (
        data["AMT_ANNUITY"]
        / data["AMT_INCOME_TOTAL"].replace(0, np.nan)
    )

    # Annuity relative to total credit amount
    data["CREDIT_TERM"] = (
        data["AMT_ANNUITY"]
        / data["AMT_CREDIT"].replace(0, np.nan)
    )

    # Replace infinite values with missing values
    data = data.replace([np.inf, -np.inf], np.nan)

    return data