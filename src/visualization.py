"""
Plots for the model comparison notebook. Each function returns the figure,
so the notebook decides whether to save and show it.
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve


def plot_roc_pr(y, probs):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for n, p in probs.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax[0].plot(fpr, tpr, label=f"{n} ({roc_auc_score(y, p):.3f})")
        pr, rc, _ = precision_recall_curve(y, p)
        ax[1].plot(rc, pr, label=n)
    ax[0].plot([0, 1], [0, 1], "k:", lw=1)
    ax[0].set(title="ROC curves (test)", xlabel="False positive rate", ylabel="True positive rate")
    ax[1].axhline(np.mean(y), color="k", ls=":", lw=1)
    ax[1].set(title="Precision-recall curves (test)", xlabel="Recall", ylabel="Precision")
    ax[0].legend(); ax[1].legend()
    fig.tight_layout()
    return fig


def plot_net_benefit_and_gains(rates, val_curves, flag_rate, y, score, model_name):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for n, curve in val_curves.items():
        ax[0].plot(rates * 100, curve, label=n)
        ax[0].plot(flag_rate[n] * 100, curve.max(), "o", color="k")
    ax[0].axhline(0, color="grey", ls=":")
    ax[0].set(title="Validation net benefit per applicant vs flag rate",
              xlabel="% of applicants flagged (highest risk first)", ylabel="Net benefit per applicant")
    ax[0].legend()
    order = np.argsort(-score)
    cum = np.cumsum(np.asarray(y)[order]) / np.sum(y)
    ax[1].plot(np.arange(1, len(y) + 1) / len(y) * 100, cum * 100, label=model_name)
    ax[1].plot([0, 100], [0, 100], "k:", label="random ranking")
    ax[1].set(title="Cumulative gains (test)", xlabel="% of applicants flagged", ylabel="% of defaulters captured")
    ax[1].legend()
    fig.tight_layout()
    return fig


def plot_fairness(groups, model_name):
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    metrics = [("selection_rate", "Selection (flag) rate"), ("fpr", "False positive rate"), ("fnr", "False negative rate")]
    for r, attr in enumerate(["gender", "age_group"]):
        sub = groups[(groups["model"] == model_name) & (groups["attribute"] == attr)]
        for c, (k, title) in enumerate(metrics):
            axes[r, c].bar(sub["group"].astype(str), sub[k], color=sns.color_palette("deep")[c])
            axes[r, c].set(title=f"{title} by {attr}", ylim=(0, max(0.05, sub[k].max() * 1.25)))
            axes[r, c].tick_params(axis="x", rotation=30)
    fig.suptitle(f"Fairness at the operating point - {model_name}")
    fig.tight_layout()
    return fig


def plot_calibration(y, probs):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for n, p in probs.items():
        frac, mean_p = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax[0].plot(mean_p, frac, "o-", label=n)
    lim = max(ax[0].get_xlim()[1], ax[0].get_ylim()[1])
    ax[0].plot([0, lim], [0, lim], "k:", label="perfect")
    ax[0].set(title="Reliability diagram (test, quantile bins)",
              xlabel="Mean predicted probability", ylabel="Observed default rate")
    ax[0].legend()
    for n, p in probs.items():
        ax[1].hist(p, bins=60, alpha=0.5, label=n, range=(0, 1))
    ax[1].set(title="Distribution of predicted probabilities (test)", xlabel="Predicted probability", ylabel="Applicants")
    ax[1].legend()
    fig.tight_layout()
    return fig


def plot_importance_share(share, top=12):
    fig, ax = plt.subplots(figsize=(9, 6))
    share.head(top)[::-1].plot.barh(ax=ax, width=0.8)
    ax.set(title="Share of total mean |SHAP| by original feature (validation sample)",
           xlabel="Share of total importance")
    fig.tight_layout()
    return fig


def plot_local_cases(cases_tables):
    """cases_tables: dict label -> (table, p, outcome)."""
    fig, axes = plt.subplots(1, len(cases_tables), figsize=(5.2 * len(cases_tables), 4.6))
    axes = np.atleast_1d(axes)
    for ax, (label, (table, p, outcome)) in zip(axes, cases_tables.items()):
        v = table["log-odds"].to_numpy()[::-1]
        ax.barh(table.index[::-1], v, color=["#c0392b" if x > 0 else "#2471a3" for x in v])
        ax.set(title=f"{label}\np={p:.3f}, outcome={outcome}", xlabel="SHAP (log-odds)")
    fig.tight_layout()
    return fig
