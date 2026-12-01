"""Reusable, non-destructive data-audit functions for the Home Credit thesis."""
from pathlib import Path
import hashlib
import json
import pandas as pd

SENTINEL_DAYS_EMPLOYED = 365243
MONEY_COLUMNS = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY"]

def load_application_data(data_file: str | Path) -> pd.DataFrame:
    """Load the original CSV without modifying its values."""
    path = Path(data_file)
    if not path.exists():
        raise FileNotFoundError(
            f"Cannot find {path}. Download application_train.csv from Kaggle "
            "and place it in data/raw/."
        )
    return pd.read_csv(path)

def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def audit_dataset(df: pd.DataFrame, output_dir: str | Path) -> dict:
    """
    Run the complete audit represented in the original thesis notebook.
    The input dataframe is never edited. Tables are saved as CSV for traceability.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    results = {}

    # 1. Structure, columns and types
    results["shape"] = {"rows": int(df.shape[0]), "columns": int(df.shape[1])}
    pd.DataFrame({"column": df.columns, "dtype": df.dtypes.astype(str).values}).to_csv(
        out / "column_types.csv", index=False
    )
    df.describe(include="all").T.to_csv(out / "descriptive_statistics.csv")

    # 2. Numerical extreme-value investigation (retain all observations)
    numeric_existing = [c for c in MONEY_COLUMNS if c in df.columns]
    if numeric_existing:
        quantiles = df[numeric_existing].quantile([0.90, 0.95, 0.99, 0.999, 1.0]).T
        quantiles.to_csv(out / "monetary_quantiles.csv")
        if "AMT_INCOME_TOTAL" in df.columns:
            df.nlargest(10, "AMT_INCOME_TOTAL")[
                [c for c in ["SK_ID_CURR", "TARGET", *MONEY_COLUMNS, "NAME_INCOME_TYPE"] if c in df.columns]
            ].to_csv(out / "ten_largest_incomes.csv", index=False)

    # 3. Categorical unique values, including missing values
    categorical = df.select_dtypes(include=["object", "category"]).columns.tolist()
    cat_rows = []
    for col in categorical:
        values = df[col].value_counts(dropna=False)
        for value, count in values.items():
            cat_rows.append({
                "column": col,
                "value": "<MISSING>" if pd.isna(value) else str(value),
                "count": int(count),
                "n_unique_including_missing": int(df[col].nunique(dropna=False)),
            })
    pd.DataFrame(cat_rows).to_csv(out / "categorical_value_counts.csv", index=False)

    # 4. Special labels and DAYS_EMPLOYED sentinel relationship
    special = {}
    if "CODE_GENDER" in df:
        special["CODE_GENDER_counts"] = {str(k): int(v) for k, v in df["CODE_GENDER"].value_counts(dropna=False).items()}
    if {"DAYS_EMPLOYED", "ORGANIZATION_TYPE"}.issubset(df.columns):
        sentinel = df["DAYS_EMPLOYED"].eq(SENTINEL_DAYS_EMPLOYED)
        org_xna = df["ORGANIZATION_TYPE"].eq("XNA")
        special.update({
            "days_employed_sentinel_count": int(sentinel.sum()),
            "organization_type_xna_count": int(org_xna.sum()),
            "all_sentinel_rows_have_org_xna": bool(org_xna[sentinel].all()),
            "all_org_xna_rows_have_sentinel": bool(sentinel[org_xna].all()),
            "sentinel_organization_crosstab": pd.crosstab(sentinel, org_xna).to_dict(),
        })
        if "TARGET" in df:
            special["target_rate_by_sentinel"] = {
                str(bool(k)): {"rate": float(v["mean"]), "n": int(v["size"])}
                for k, v in df.groupby(sentinel)["TARGET"].agg(["mean", "size"]).iterrows()
            }
        pd.crosstab(sentinel, org_xna).to_csv(out / "sentinel_organization_crosstab.csv")
    if "NAME_FAMILY_STATUS" in df:
        special["NAME_FAMILY_STATUS_unknown_count"] = int(df["NAME_FAMILY_STATUS"].eq("Unknown").sum())
    results["special_values"] = special

    # 5. Target distribution
    if "TARGET" in df:
        counts = df["TARGET"].value_counts(dropna=False).sort_index()
        target_table = pd.DataFrame({
            "count": counts,
            "percentage": counts / len(df) * 100
        })
        target_table.to_csv(out / "target_distribution.csv")
        results["target_distribution"] = {
            str(k): {"count": int(v), "percentage": float(v / len(df) * 100)}
            for k, v in counts.items()
        }
        prevalence = float(df["TARGET"].mean())
        results["baseline"] = {
            "roc_auc": 0.5,
            "prevalence": prevalence,
            "brier_score_constant_prevalence": prevalence * (1 - prevalence),
        }

    # 6. Duplicate rows and application IDs
    results["duplicate_rows"] = int(df.duplicated().sum())
    if "SK_ID_CURR" in df:
        results["duplicate_application_ids"] = int(df["SK_ID_CURR"].duplicated().sum())

    # 7. Missingness across all columns
    missing_pct = (df.isna().mean() * 100).sort_values(ascending=False)
    missing_table = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_percentage": missing_pct,
    }).sort_values("missing_percentage", ascending=False)
    missing_table.to_csv(out / "missingness_all_columns.csv")
    results["missingness"] = {
        "columns_with_any_missing": int(df.isna().any().sum()),
        "columns_over_50_percent_missing": int((missing_pct > 50).sum()),
        "top_15": {str(k): float(v) for k, v in missing_pct.head(15).items()},
    }

    # Summary includes audit facts; raw data is not changed or cleaned here.
    (out / "audit_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
