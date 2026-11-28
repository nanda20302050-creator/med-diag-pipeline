"""Generate evaluation & diagnostic figures for the winning benchmark model.

Outputs (Document 2, §3 + Tier 4 diagnostics) in a flat dark clinical palette:

    reports/confusion_matrix.png
    reports/roc_curve.png
    reports/feature_importance.png
    reports/calibration_curve.png
    reports/precision_recall_curve.png
    reports/learning_curve.png

Run:
    python src/generate_evaluation_plots.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, learning_curve

try:  # package-style import
    from .calibration import build_calibrated_pipeline
    from .config import load_config
    from .create_model_report import (
        get_feature_importance,
        select_best_result,
        train_all_models,
    )
    from .evaluate_model import evaluate_pipeline
    from .logger import get_logger
    from .preprocessing import RANDOM_STATE, load_and_split_data
    from .train_random_forest import build_pipeline as build_rf_pipeline
except ImportError:  # direct script execution
    from calibration import build_calibrated_pipeline
    from config import load_config
    from create_model_report import (
        get_feature_importance,
        select_best_result,
        train_all_models,
    )
    from evaluate_model import evaluate_pipeline
    from logger import get_logger
    from preprocessing import RANDOM_STATE, load_and_split_data
    from train_random_forest import build_pipeline as build_rf_pipeline

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"

# Document 4 clinical dark-mode tokens.
BG_BASE = "#0B0F14"
BG_SURFACE = "#131A22"
BORDER_SUBTLE = "#243040"
TEXT_PRIMARY = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
ACTION_PRIMARY = "#0EA5E9"
STATUS_SAFE = "#10B981"
STATUS_WARN = "#F59E0B"
STATUS_RISK = "#EF4444"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_BASE,
            "savefig.facecolor": BG_BASE,
            "axes.facecolor": BG_SURFACE,
            "axes.edgecolor": BORDER_SUBTLE,
            "axes.labelcolor": TEXT_MUTED,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.grid": False,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "text.color": TEXT_PRIMARY,
            "font.family": "DejaVu Sans",
            "figure.dpi": 110,
        }
    )


def plot_confusion(y_test, y_pred, model_name: str) -> Path:
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    matrix = confusion_matrix(y_test, y_pred)

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Survived (0)", "Deceased (1)"],
    )
    display.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")

    for text in display.text_.ravel():
        text.set_color(TEXT_PRIMARY)
        text.set_fontsize(15)
        text.set_fontweight("bold")

    ax.set_title(f"{model_name} — confusion matrix", loc="left", pad=14)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    for spine in ax.spines.values():
        spine.set_color(BORDER_SUBTLE)

    path = REPORTS_DIR / "confusion_matrix.png"
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor=BG_BASE)
    plt.close(fig)
    print(f"  [+] confusion_matrix.png       {path.stat().st_size / 1024:>6.1f} KB")
    return path


def plot_roc(y_test, y_proba, model_name: str) -> Path:
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc_score = roc_auc_score(y_test, y_proba)

    fig, ax = plt.subplots(figsize=(7.0, 5.6))
    ax.plot(
        fpr,
        tpr,
        color=ACTION_PRIMARY,
        linewidth=2.2,
        label=f"{model_name} (AUC = {auc_score:.4f})",
    )
    ax.plot(
        np.linspace(0, 1, 2),
        np.linspace(0, 1, 2),
        color=TEXT_MUTED,
        linestyle="--",
        linewidth=1.0,
        label="Chance (AUC = 0.5000)",
    )
    ax.fill_between(fpr, tpr, alpha=0.12, color=ACTION_PRIMARY)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(True, color=BORDER_SUBTLE, linewidth=0.6, alpha=0.8)
    ax.set_title(f"{model_name} — ROC curve", loc="left", pad=14)
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("True positive rate (sensitivity)")
    legend = ax.legend(loc="lower right", frameon=True)
    legend.get_frame().set_facecolor(BG_SURFACE)
    legend.get_frame().set_edgecolor(BORDER_SUBTLE)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    path = REPORTS_DIR / "roc_curve.png"
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor=BG_BASE)
    plt.close(fig)
    print(f"  [+] roc_curve.png              {path.stat().st_size / 1024:>6.1f} KB")
    return path


def plot_feature_importance(importance, model_name: str) -> Path:
    ordered = importance.sort_values("importance", ascending=True)
    colors = [
        STATUS_RISK if value >= ordered["importance"].max() * 0.5 else ACTION_PRIMARY
        for value in ordered["importance"]
    ]

    fig, ax = plt.subplots(figsize=(8.4, 6.0))
    bars = ax.barh(
        ordered["feature"],
        ordered["importance"],
        color=colors,
        height=0.62,
    )
    for bar, value in zip(bars, ordered["importance"]):
        ax.text(
            value + ordered["importance"].max() * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}",
            va="center",
            color=TEXT_PRIMARY,
            fontsize=9,
            fontfamily="monospace",
        )

    ax.set_xlim(0, ordered["importance"].max() * 1.18)
    ax.grid(True, axis="x", color=BORDER_SUBTLE, linewidth=0.6, alpha=0.8)
    ax.set_title(f"{model_name} — normalized feature importance", loc="left", pad=14)
    ax.set_xlabel("Normalized importance (sums to 1.0)")
    ax.set_ylabel("")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    path = REPORTS_DIR / "feature_importance.png"
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor=BG_BASE)
    plt.close(fig)
    print(f"  [+] feature_importance.png     {path.stat().st_size / 1024:>6.1f} KB")
    return path


def plot_calibration_curve(
    y_test,
    y_proba_raw,
    y_proba_cal,
    model_name: str,
) -> Path:
    prob_true_raw, prob_pred_raw = calibration_curve(y_test, y_proba_raw, n_bins=8, strategy="quantile")
    prob_true_cal, prob_pred_cal = calibration_curve(y_test, y_proba_cal, n_bins=8, strategy="quantile")
    brier_raw = brier_score_loss(y_test, y_proba_raw)
    brier_cal = brier_score_loss(y_test, y_proba_cal)

    fig, ax = plt.subplots(figsize=(7.0, 5.6))
    ax.plot([0, 1], [0, 1], linestyle="--", color=TEXT_MUTED, linewidth=1.0, label="Perfect calibration")
    ax.plot(
        prob_pred_raw,
        prob_true_raw,
        marker="o",
        color=STATUS_WARN,
        linewidth=1.8,
        label=f"Uncalibrated (Brier = {brier_raw:.4f})",
    )
    ax.plot(
        prob_pred_cal,
        prob_true_cal,
        marker="s",
        color=STATUS_SAFE,
        linewidth=2.2,
        label=f"Sigmoid calibrated (Brier = {brier_cal:.4f})",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(True, color=BORDER_SUBTLE, linewidth=0.6, alpha=0.8)
    ax.set_title(f"{model_name} — calibration reliability curve", loc="left", pad=14)
    ax.set_xlabel("Mean predicted mortality probability")
    ax.set_ylabel("Observed mortality fraction")
    legend = ax.legend(loc="upper left", frameon=True)
    legend.get_frame().set_facecolor(BG_SURFACE)
    legend.get_frame().set_edgecolor(BORDER_SUBTLE)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    path = REPORTS_DIR / "calibration_curve.png"
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor=BG_BASE)
    plt.close(fig)
    print(f"  [+] calibration_curve.png      {path.stat().st_size / 1024:>6.1f} KB")
    return path


def plot_precision_recall(y_test, y_proba, model_name: str) -> Path:
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    ap_score = average_precision_score(y_test, y_proba)
    baseline = float(np.mean(y_test))

    fig, ax = plt.subplots(figsize=(7.0, 5.6))
    ax.plot(
        recall,
        precision,
        color=STATUS_SAFE,
        linewidth=2.2,
        label=f"{model_name} (AP = {ap_score:.4f})",
    )
    ax.axhline(
        baseline,
        color=TEXT_MUTED,
        linestyle="--",
        linewidth=1.0,
        label=f"Cohort baseline ({baseline:.3f})",
    )
    ax.fill_between(recall, precision, alpha=0.10, color=STATUS_SAFE)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.grid(True, color=BORDER_SUBTLE, linewidth=0.6, alpha=0.8)
    ax.set_title(f"{model_name} — precision-recall curve", loc="left", pad=14)
    ax.set_xlabel("Recall (sensitivity)")
    ax.set_ylabel("Precision (positive predictive value)")
    legend = ax.legend(loc="lower left", frameon=True)
    legend.get_frame().set_facecolor(BG_SURFACE)
    legend.get_frame().set_edgecolor(BORDER_SUBTLE)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    path = REPORTS_DIR / "precision_recall_curve.png"
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor=BG_BASE)
    plt.close(fig)
    print(f"  [+] precision_recall_curve.png {path.stat().st_size / 1024:>6.1f} KB")
    return path


def plot_learning_curve_fig(X_train, y_train, feature_names: list[str]) -> Path:
    cfg = load_config()
    numeric = [f for f in feature_names if f in cfg["features"]["numeric"]]
    binary = [f for f in feature_names if f in cfg["features"]["binary"]]
    est = build_rf_pipeline(numeric, binary)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    train_sizes, train_scores, val_scores = learning_curve(
        est,
        X_train,
        y_train,
        cv=cv,
        scoring="roc_auc",
        train_sizes=np.linspace(0.25, 1.0, 6),
        n_jobs=1,
    )

    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    val_mean = val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    ax.plot(train_sizes, train_mean, "o-", color=ACTION_PRIMARY, linewidth=2.0, label="Training ROC-AUC")
    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.12, color=ACTION_PRIMARY)
    ax.plot(train_sizes, val_mean, "s-", color=STATUS_SAFE, linewidth=2.0, label="5-Fold CV ROC-AUC")
    ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.14, color=STATUS_SAFE)

    ax.set_ylim(0.55, 1.03)
    ax.grid(True, color=BORDER_SUBTLE, linewidth=0.6, alpha=0.8)
    ax.set_title("RandomForest — learning curve (5-fold stratified CV)", loc="left", pad=14)
    ax.set_xlabel("Training set size (patients)")
    ax.set_ylabel("ROC-AUC")
    legend = ax.legend(loc="lower right", frameon=True)
    legend.get_frame().set_facecolor(BG_SURFACE)
    legend.get_frame().set_edgecolor(BORDER_SUBTLE)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    path = REPORTS_DIR / "learning_curve.png"
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor=BG_BASE)
    plt.close(fig)
    print(f"  [+] learning_curve.png         {path.stat().st_size / 1024:>6.1f} KB")
    return path


def main() -> None:
    configure_style()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test, feature_names = load_and_split_data()
    pipelines = train_all_models(X_train, y_train)

    results = [
        evaluate_pipeline(pipeline, X_test, y_test, name)
        for name, pipeline in pipelines.items()
    ]

    best = select_best_result(results)
    best_pipeline = pipelines[best["model_name"]]
    importance = get_feature_importance(best_pipeline)

    cal_pipeline = build_calibrated_pipeline(best_pipeline, X_train, y_train)
    y_proba_cal = cal_pipeline.predict_proba(X_test)[:, 1]

    bar = "=" * 66
    print(bar)
    print("EVALUATION VISUALIZATIONS")
    print(bar)
    print(f"Model: {best['model_name']} (highest held-out ROC-AUC)")

    plot_confusion(y_test, best["y_pred"], best["model_name"])
    plot_roc(y_test, best["y_proba"], best["model_name"])
    plot_feature_importance(importance, best["model_name"])
    plot_calibration_curve(y_test, best["y_proba"], y_proba_cal, best["model_name"])
    plot_precision_recall(y_test, best["y_proba"], best["model_name"])
    plot_learning_curve_fig(X_train, y_train, feature_names)

    logger.info("Generated all 6 evaluation & diagnostic plots in %s", REPORTS_DIR)
    print(bar)
    print(f"All evaluation figures written to {REPORTS_DIR}")


if __name__ == "__main__":
    main()
