"""
Evaluation functions for the Home Credit project: cross-validation,
test performance with bootstrap intervals, business decision analysis,
fairness audit, calibration and statistical comparison of models.
"""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------

def cross_validate_models(models, X_dev, y_dev, n_folds=5, random_state=42):
    """Stratified k-fold CV of complete pipelines (preprocessing refitted per fold)."""
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision",
               "neg_log_loss": "neg_log_loss", "neg_brier": "neg_brier_score"}
    cv_raw, rows = {}, []
    for name, pipe in models.items():
        res = cross_validate(clone(pipe), X_dev, y_dev, cv=cv, scoring=scoring, n_jobs=1)
        cv_raw[name] = res
        rows.append({"Model": name,
                     "ROC-AUC": res["test_roc_auc"].mean(), "ROC-AUC SD": res["test_roc_auc"].std(ddof=1),
                     "PR-AUC": res["test_pr_auc"].mean(), "PR-AUC SD": res["test_pr_auc"].std(ddof=1),
                     "Log loss": -res["test_neg_log_loss"].mean(), "Brier": -res["test_neg_brier"].mean()})
    fold_auc = pd.DataFrame({n: r["test_roc_auc"] for n, r in cv_raw.items()})
    return pd.DataFrame(rows), fold_auc, cv_raw


# ---------------------------------------------------------------------------
# Test performance with bootstrap confidence intervals
# ---------------------------------------------------------------------------

def bootstrap_indices(n, n_boot=500, random_state=42):
    """One shared set of bootstrap resamples, reused by every analysis."""
    rng = np.random.default_rng(random_state)
    return rng.integers(0, n, size=(n_boot, n), dtype=np.int32)


def ci95(a):
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def test_performance(y, probs, boot_idx, naive_brier):
    """ROC-AUC and PR-AUC with bootstrap CIs, Brier, Brier skill and log loss."""
    y = np.asarray(y)
    boot_auc = {n: np.empty(len(boot_idx)) for n in probs}
    boot_ap = {n: np.empty(len(boot_idx)) for n in probs}
    for b, idx in enumerate(boot_idx):
        yb = y[idx]
        for n, p in probs.items():
            boot_auc[n][b] = roc_auc_score(yb, p[idx])
            boot_ap[n][b] = average_precision_score(yb, p[idx])
    rows = []
    for n, p in probs.items():
        brier = brier_score_loss(y, p)
        rows.append({"Model": n,
                     "ROC-AUC": roc_auc_score(y, p), "ROC-AUC 95% CI": "[%.4f, %.4f]" % ci95(boot_auc[n]),
                     "PR-AUC": average_precision_score(y, p), "PR-AUC 95% CI": "[%.4f, %.4f]" % ci95(boot_ap[n]),
                     "Brier": brier, "Brier skill": 1 - brier / naive_brier, "Log loss": log_loss(y, p)})
    return pd.DataFrame(rows), boot_auc


# ---------------------------------------------------------------------------
# Business decision analysis
# ---------------------------------------------------------------------------

FLAG_RATES = np.round(np.arange(0.01, 0.501, 0.01), 2)


def net_benefit_at_cutoff(y, amt, score, cutoff, lgd, margin):
    """Loss avoided on flagged defaulters minus margin lost on flagged good applicants."""
    flag = score >= cutoff
    saved = (lgd * amt)[flag & (y == 1)].sum()
    lost = (margin * amt)[flag & (y == 0)].sum()
    return saved - lost


def net_benefit_curve(y, amt, score, lgd, margin, rates=FLAG_RATES):
    """Net benefit per applicant for each flag rate (highest risk flagged first)."""
    return np.array([net_benefit_at_cutoff(y, amt, score, np.quantile(score, 1 - r), lgd, margin)
                     for r in rates]) / len(y)


def choose_operating_points(y_val, amt_val, val_prob, models, lgd, margin, rates=FLAG_RATES):
    """Flag rate and probability cut-off per model, chosen on the validation set."""
    curves = {n: net_benefit_curve(y_val, amt_val, val_prob[n], lgd, margin, rates) for n in models}
    flag_rate = {n: float(rates[int(np.argmax(curves[n]))]) for n in models}
    cutoff = {n: float(np.quantile(val_prob[n], 1 - flag_rate[n])) for n in models}
    recommended = max(models, key=lambda n: curves[n].max())
    return flag_rate, cutoff, curves, recommended


def operating_point_table(y, amt, test_prob, models, flag_rate, cutoff, val_curves, lgd, margin):
    """Business results on the test set at the cut-offs chosen on validation."""
    rows = []
    for n in models:
        flag = test_prob[n] >= cutoff[n]
        nb = net_benefit_at_cutoff(y, amt, test_prob[n], cutoff[n], lgd, margin) / len(y)
        rows.append({"Model": n, "flag rate (chosen on val)": flag_rate[n], "probability cut-off": cutoff[n],
                     "val net benefit / applicant": val_curves[n].max(),
                     "test share flagged": flag.mean(),
                     "default rate among flagged": y[flag].mean() if flag.any() else np.nan,
                     "defaults caught (recall)": flag[y == 1].mean(),
                     "lift vs base rate": y[flag].mean() / y.mean() if flag.any() else np.nan,
                     "default rate among approved": y[~flag].mean(),
                     "test net benefit / applicant": nb,
                     "test share flagged at p>=0.5": (test_prob[n] >= 0.5).mean()})
    return pd.DataFrame(rows)


def net_benefit_bootstrap(y, amt, score, cutoff, boot_idx, lgd, margin):
    """Bootstrap distribution of the test net benefit per applicant."""
    flag = score >= cutoff
    per_applicant = lgd * amt * ((y == 1) & flag) - margin * amt * ((y == 0) & flag)
    return per_applicant[boot_idx].sum(axis=1) / len(y)


def decile_table(y, score):
    """Applicants, defaults, default rate and lift per risk decile (1 = riskiest)."""
    d = pd.DataFrame({"score": score, "y": y})
    d["decile"] = 10 - pd.qcut(d["score"].rank(method="first"), 10, labels=False)
    t = d.groupby("decile").agg(applicants=("y", "size"), defaults=("y", "sum"),
                                default_rate=("y", "mean"), mean_score=("score", "mean"))
    t["lift"] = t["default_rate"] / np.mean(y)
    t["cum_share_of_defaults"] = t["defaults"].cumsum() / t["defaults"].sum()
    return t


def sensitivity_table(y_val, amt_val, score, lgd_values=(0.25, 0.45, 0.65),
                      margin_values=(0.02, 0.05, 0.10), rates=FLAG_RATES):
    """Optimal flag rate and net benefit for a grid of LGD and margin assumptions."""
    rows = []
    for lgd in lgd_values:
        for margin in margin_values:
            curve = net_benefit_curve(y_val, amt_val, score, lgd, margin, rates)
            rows.append({"LGD": lgd, "margin": margin, "optimal flag rate": rates[int(np.argmax(curve))],
                         "net benefit / applicant": curve.max()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Fairness audit
# ---------------------------------------------------------------------------

def group_metrics(y, flag, p):
    pos, neg = y == 1, y == 0
    return {"n": len(y), "base_rate": y.mean(), "selection_rate": flag.mean(),
            "fpr": flag[neg].mean() if neg.any() else np.nan,
            "fnr": (~flag[pos]).mean() if pos.any() else np.nan, "mean_pred": p.mean()}


def _status(point, lo, tol):
    if lo > tol:
        return "Robust exceedance"
    return "Uncertain" if point > tol else "Within tolerance"


def fairness_audit(y, test_prob, cutoff, audit_test, models, boot_idx,
                   attributes=("gender", "age_group"), min_group_n=100, gap_tolerance=0.05):
    """Group error rates and bootstrap intervals for the gaps between groups."""
    y = np.asarray(y)
    group_rows, gap_rows, suppressed = [], [], []
    for model in models:
        p = test_prob[model]
        flag = p >= cutoff[model]
        for attr in attributes:
            g = audit_test[attr].to_numpy(dtype=object)
            levels = [l for l in pd.unique(g) if pd.notna(l) and l != "nan"]
            keep = [l for l in levels if (g == l).sum() >= min_group_n]
            suppressed += [(attr, l, int((g == l).sum())) for l in levels if l not in keep]
            for l in keep:
                m = g == l
                group_rows.append({"model": model, "attribute": attr, "group": l,
                                   **group_metrics(y[m], flag[m], p[m])})
            boots = {k: np.empty(len(boot_idx)) for k in ["selection_rate", "fpr", "fnr"]}
            for b, idx in enumerate(boot_idx):
                gb, yb, fb, pb = g[idx], y[idx], flag[idx], p[idx]
                per = [group_metrics(yb[gb == l], fb[gb == l], pb[gb == l]) for l in keep]
                for k in boots:
                    vals = [d[k] for d in per if not np.isnan(d[k])]
                    boots[k][b] = (max(vals) - min(vals)) if len(vals) > 1 else np.nan
            sub = pd.DataFrame([r for r in group_rows if r["model"] == model and r["attribute"] == attr])
            for k in ["selection_rate", "fpr", "fnr"]:
                point = sub[k].max() - sub[k].min()
                lo, hi = np.nanpercentile(boots[k], [2.5, 97.5])
                gap_rows.append({"model": model, "attribute": attr, "metric": k, "gap": point,
                                 "ci_low": lo, "ci_high": hi,
                                 "status": _status(point, lo, gap_tolerance) if k != "selection_rate" else "(informational)"})
            gap_rows.append({"model": model, "attribute": attr, "metric": "disparate_impact_ratio",
                             "gap": (1 - sub["selection_rate"]).min() / (1 - sub["selection_rate"]).max(),
                             "ci_low": np.nan, "ci_high": np.nan,
                             "status": "(approval-rate ratio; 0.80 is the common rule of thumb)"})
    return pd.DataFrame(group_rows), pd.DataFrame(gap_rows), sorted(set(suppressed))


def proxy_test(Xtr_t, Xte_t, audit_train, audit_test, random_state=42):
    """Can the model inputs reconstruct gender or age band? (test ROC-AUC)"""
    sel_tr = audit_train["gender"].isin(["M", "F"]).to_numpy()
    sel_te = audit_test["gender"].isin(["M", "F"]).to_numpy()
    older = ["40-49", "50-59", "60+"]
    targets = [
        ("gender (male vs female)", audit_train["gender"] == "M", audit_test["gender"] == "M"),
        ("age 40+ vs under 40", audit_train["age_group"].isin(older), audit_test["age_group"].isin(older)),
    ]
    rows = []
    for label, t_tr, t_te in targets:
        clf = HistGradientBoostingClassifier(random_state=random_state)
        clf.fit(np.asarray(Xtr_t)[sel_tr], t_tr.to_numpy()[sel_tr])
        auc = roc_auc_score(t_te.to_numpy()[sel_te], clf.predict_proba(np.asarray(Xte_t)[sel_te])[:, 1])
        rows.append({"attribute reconstructed from model inputs": label, "test ROC-AUC": auc})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def ece_quantile(y, p, n_bins=10):
    """Expected calibration error over equal-frequency bins."""
    y, p = np.asarray(y), np.asarray(p)
    bins = pd.qcut(pd.Series(p).rank(method="first"), n_bins, labels=False).to_numpy()
    return sum((bins == b).mean() * abs(y[bins == b].mean() - p[bins == b].mean()) for b in range(n_bins))


def calibration_line(y, p):
    """Calibration intercept and slope (ideal: 0 and 1)."""
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    z = np.log(pc / (1 - pc)).reshape(-1, 1)
    m = LogisticRegression(C=1e10, max_iter=1000).fit(z, y)
    return float(m.intercept_[0]), float(m.coef_[0][0])


def calibration_table(y, test_prob, models, naive_brier):
    rows = []
    for n in models:
        p = test_prob[n]
        a, b = calibration_line(y, p)
        rows.append({"Model": n, "ECE (10 quantile bins)": ece_quantile(y, p),
                     "Calibration intercept": a, "Calibration slope": b,
                     "Mean predicted": p.mean(), "Observed rate": np.mean(y),
                     "Brier skill": 1 - brier_score_loss(y, p) / naive_brier})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Statistical comparison
# ---------------------------------------------------------------------------

def holm(pvals):
    """Holm step-down adjustment of p-values."""
    pvals = np.asarray(pvals, dtype=float)
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def significance_tests(cv_raw, boot_auc, y, test_prob, models, n_folds, n_boot):
    """Nadeau-Bengio corrected t-test on CV fold AUCs and paired bootstrap on test AUC."""
    pairs = list(combinations(models, 2))
    k = n_folds
    correction = 1 / k + 1 / (k - 1)
    rows_nb, rows_bs = [], []
    for a, b in pairs:
        d = cv_raw[a]["test_roc_auc"] - cv_raw[b]["test_roc_auc"]
        var = d.var(ddof=1)
        t = d.mean() / np.sqrt(correction * var) if var > 0 else np.inf
        rows_nb.append({"A": a, "B": b, "mean AUC diff (A-B)": d.mean(), "t (corrected)": t,
                        "p": 2 * stats.t.sf(abs(t), df=k - 1)})
        db = boot_auc[a] - boot_auc[b]
        p_b = max(2 * min((db <= 0).mean(), (db >= 0).mean()), 1 / n_boot)
        rows_bs.append({"A": a, "B": b,
                        "test AUC diff (A-B)": roc_auc_score(y, test_prob[a]) - roc_auc_score(y, test_prob[b]),
                        "95% CI low": np.percentile(db, 2.5), "95% CI high": np.percentile(db, 97.5),
                        "p": min(1.0, p_b)})
    sig_cv, sig_bs = pd.DataFrame(rows_nb), pd.DataFrame(rows_bs)
    sig_cv["p (Holm)"] = holm(sig_cv["p"].to_numpy())
    sig_bs["p (Holm)"] = holm(sig_bs["p"].to_numpy())
    return sig_cv, sig_bs
