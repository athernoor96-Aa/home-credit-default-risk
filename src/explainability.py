"""
SHAP explanations for the fitted model pipelines.

Each model is explained with its exact explainer (linear for logistic
regression, tree path-dependent for random forest, XGBoost's native
TreeSHAP). Every explanation is checked for additivity, and one-hot
columns and missing-value indicators are summed back to the original
feature.
"""

import numpy as np
import pandas as pd
import shap
import xgboost as xgb


def base_feature(col_name, cat_cols):
    """Map a transformed column name back to its original feature."""
    n = col_name.split("__", 1)[1]
    if n.startswith("missingindicator_"):
        n = n[len("missingindicator_"):]
    for c in cat_cols:
        if n.startswith(c + "_"):
            return c
    return n


def aggregate_shap(values, names, cat_cols):
    """Sum SHAP values of all columns that belong to the same original feature."""
    bases = pd.Index([base_feature(c, cat_cols) for c in names])
    return pd.DataFrame({f: values[:, np.where(bases == f)[0]].sum(axis=1) for f in pd.unique(bases)})


def explain_model(name, pipeline, X_sample, X_background):
    """SHAP values, base value, output unit and additivity error for one pipeline."""
    pre, model = pipeline.named_steps["prepare"], pipeline.named_steps["model"]
    Xs_t = pre.transform(X_sample)
    bg_t = pre.transform(X_background)
    names = pre.get_feature_names_out()

    if name == "Logistic Regression":
        ex = shap.LinearExplainer(model, shap.maskers.Independent(bg_t, max_samples=len(bg_t)))
        vals = np.asarray(ex.shap_values(Xs_t))
        base = float(np.ravel(ex.expected_value)[0])
        output, unit = model.decision_function(Xs_t), "log-odds"
    elif name == "Random Forest":
        ex = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
        sv = ex.shap_values(Xs_t, check_additivity=False)
        vals = np.asarray(sv[1] if isinstance(sv, list) else (sv[:, :, 1] if np.ndim(sv) == 3 else sv))
        ev = np.ravel(ex.expected_value)
        base = float(ev[1] if len(ev) > 1 else ev[0])
        output, unit = model.predict_proba(Xs_t)[:, 1], "probability"
    elif name == "XGBoost":
        dm = xgb.DMatrix(Xs_t, feature_names=[str(n) for n in names])
        booster = model.get_booster()
        contrib = booster.predict(dm, pred_contribs=True)
        vals, base = contrib[:, :-1], float(contrib[0, -1])
        output, unit = booster.predict(dm, output_margin=True), "log-odds"
    else:
        raise ValueError(f"No explainer defined for {name}")

    err = float(np.max(np.abs(base + vals.sum(axis=1) - output)))
    return {"values": vals, "base": base, "names": names, "Xs_t": Xs_t, "unit": unit, "additivity_error": err}


def explain_models(final_models, model_names, X_sample, X_background, cat_cols, tol=1e-3):
    """Explain several models; stop if any additivity check fails."""
    store = {}
    for n in model_names:
        res = explain_model(n, final_models[n], X_sample, X_background)
        if res["additivity_error"] >= tol:
            raise AssertionError(f"SHAP additivity check failed for {n}: {res['additivity_error']:.2e}")
        res["agg"] = aggregate_shap(res["values"], res["names"], cat_cols)
        store[n] = res
    return store


def global_importance(store, model_names):
    """Mean |SHAP| per original feature, and each feature's share of the total."""
    imp = pd.DataFrame({n: store[n]["agg"].abs().mean() for n in model_names})
    share = imp / imp.sum()
    share = share.loc[share.mean(axis=1).sort_values(ascending=False).index]
    return imp, share


def select_local_cases(p, y, cutoff):
    """Indices of five illustrative applicants around the operating point."""
    cases = {"Highest predicted risk": int(np.argmax(p)),
             "Lowest predicted risk": int(np.argmin(p)),
             "Borderline (closest to cut-off)": int(np.argmin(np.abs(p - cutoff)))}
    fn = np.where((y == 1) & (p < cutoff))[0]
    fp = np.where((y == 0) & (p >= cutoff))[0]
    if len(fn):
        cases["Missed default (false negative)"] = int(fn[np.argmax(p[fn])])
    if len(fp):
        cases["Wrongly flagged (false positive)"] = int(fp[np.argmax(p[fp])])
    return cases


def local_explanation(agg_row, raw_row, top=7):
    """Top contributions for one applicant: value, log-odds and odds multiplier."""
    contrib = agg_row.sort_values(key=np.abs, ascending=False).head(top)
    return pd.DataFrame({
        "applicant value": [raw_row[f] if f in raw_row.index else "-" for f in contrib.index],
        "log-odds": contrib.values.round(3),
        "odds x": np.exp(contrib.values).round(2),
    }, index=contrib.index)
