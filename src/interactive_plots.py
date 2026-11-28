"""Interactive dark-mode Plotly figure builders for app.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, learning_curve

# Document 4 color tokens
BG_BASE = "#0B0F14"
BG_SURFACE = "#131A22"
BG_ELEVATED = "#1A232E"
BORDER_SUBTLE = "#243040"
TEXT_PRIMARY = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
ACTION_PRIMARY = "#0EA5E9"
STATUS_SAFE = "#10B981"
STATUS_WARN = "#F59E0B"
STATUS_RISK = "#EF4444"


def _base_layout(title: str, height: int = 380) -> dict:
    return dict(
        title=dict(text=title, font=dict(color=TEXT_PRIMARY, size=14)),
        paper_bgcolor=BG_SURFACE,
        plot_bgcolor=BG_BASE,
        font=dict(color=TEXT_MUTED, family="Inter, sans-serif", size=12),
        height=height,
        margin=dict(l=55, r=24, t=46, b=46),
        legend=dict(
            bgcolor=BG_SURFACE,
            bordercolor=BORDER_SUBTLE,
            borderwidth=1,
            font=dict(color=TEXT_PRIMARY, size=11),
        ),
    )


def build_local_explanation_figure(explanation: dict) -> go.Figure:
    """Interactive horizontal waterfall/driver bar chart for one patient."""

    top_items = list(reversed(explanation["contributions"][:10]))
    labels = [f"{item['feature']} = {item['raw_value']:g}" for item in top_items]
    values = [item["contribution"] * 100.0 for item in top_items]
    colors = [STATUS_RISK if v >= 0 else STATUS_SAFE for v in values]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.1f}%" for v in values],
            textposition="outside",
            hovertemplate="%{y}<br>Contribution: %{x:+.2f} percentage points<extra></extra>",
        )
    )
    layout = _base_layout(
        f"What Moved This Patient's Risk Score | "
        f"Average {explanation['base_value']*100:.1f}% -> This Patient {explanation['predicted_probability']*100:.1f}%",
        height=370,
    )
    layout["xaxis"] = dict(
        title="Risk change (percentage points: left = safer, right = higher risk)",
        zeroline=True,
        zerolinecolor=TEXT_MUTED,
        gridcolor=BORDER_SUBTLE,
    )
    layout["yaxis"] = dict(gridcolor=BORDER_SUBTLE)
    fig.update_layout(**layout)
    return fig


def build_cohort_benchmark_figure(
    cohort_df: pd.DataFrame,
    feature: str,
    patient_value: float,
) -> go.Figure:
    """Overlay patient reading on Survived vs Deceased cohort histograms."""

    survived = cohort_df[cohort_df["DEATH_EVENT"] == 0][feature]
    deceased = cohort_df[cohort_df["DEATH_EVENT"] == 1][feature]

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=survived,
            name="Patients Who Recovered",
            marker_color=STATUS_SAFE,
            opacity=0.55,
            nbinsx=24,
        )
    )
    fig.add_trace(
        go.Histogram(
            x=deceased,
            name="Higher-Risk Outcomes",
            marker_color=STATUS_RISK,
            opacity=0.60,
            nbinsx=24,
        )
    )
    fig.add_vline(
        x=patient_value,
        line_width=3,
        line_dash="dash",
        line_color=ACTION_PRIMARY,
        annotation_text=f"This Patient: {patient_value:g}",
        annotation_font_color=TEXT_PRIMARY,
        annotation_bgcolor=BG_ELEVATED,
    )

    layout = _base_layout(f"How This Patient Compares ({feature})", height=340)
    layout["barmode"] = "overlay"
    layout["xaxis"] = dict(title=feature, gridcolor=BORDER_SUBTLE)
    layout["yaxis"] = dict(title="Number of patients", gridcolor=BORDER_SUBTLE)
    fig.update_layout(**layout)
    return fig


def build_feature_importance_figure(fi_df: pd.DataFrame) -> go.Figure:
    """Interactive normalized feature importance bar chart."""

    ordered = fi_df.sort_values("importance", ascending=True)
    max_imp = float(ordered["importance"].max()) if not ordered.empty else 1.0
    colors = [
        STATUS_RISK if v >= max_imp * 0.5 else ACTION_PRIMARY
        for v in ordered["importance"]
    ]

    fig = go.Figure(
        go.Bar(
            x=ordered["importance"],
            y=ordered["feature"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:.3f}" for v in ordered["importance"]],
            textposition="outside",
            hovertemplate="%{y}: %{x:.4f}<extra></extra>",
        )
    )
    layout = _base_layout("Global Normalized Feature Importance", height=420)
    layout["xaxis"] = dict(title="Normalized Importance (sums to 1.0)", gridcolor=BORDER_SUBTLE, range=[0, max_imp * 1.18])
    layout["yaxis"] = dict(gridcolor=BORDER_SUBTLE)
    fig.update_layout(**layout)
    return fig


def build_roc_plotly(y_test, y_proba, model_name: str) -> go.Figure:
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)
    auc_score = roc_auc_score(y_test, y_proba)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name=f"{model_name} (AUC = {auc_score:.4f})",
            line=dict(color=ACTION_PRIMARY, width=2.5),
            fill="tozeroy",
            fillcolor="rgba(14,165,233,0.12)",
            customdata=thresholds,
            hovertemplate="FPR: %{x:.3f}<br>TPR: %{y:.3f}<br>Threshold: %{customdata:.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Chance (0.50)",
            line=dict(color=TEXT_MUTED, width=1.2, dash="dash"),
        )
    )
    layout = _base_layout("ROC Curve (Interactive)", height=360)
    layout["xaxis"] = dict(title="False Positive Rate", gridcolor=BORDER_SUBTLE, range=[0, 1])
    layout["yaxis"] = dict(title="True Positive Rate (Recall)", gridcolor=BORDER_SUBTLE, range=[0, 1.02])
    fig.update_layout(**layout)
    return fig


def build_pr_plotly(y_test, y_proba, model_name: str) -> go.Figure:
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    ap_score = average_precision_score(y_test, y_proba)
    baseline = float(np.mean(y_test))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=recall,
            y=precision,
            mode="lines",
            name=f"{model_name} (AP = {ap_score:.4f})",
            line=dict(color=STATUS_SAFE, width=2.5),
            fill="tozeroy",
            fillcolor="rgba(16,185,129,0.12)",
        )
    )
    fig.add_hline(
        y=baseline,
        line_dash="dash",
        line_color=TEXT_MUTED,
        annotation_text=f"Baseline ({baseline:.2f})",
        annotation_font_color=TEXT_MUTED,
    )
    layout = _base_layout("Precision-Recall Curve (Interactive)", height=360)
    layout["xaxis"] = dict(title="Recall (Sensitivity)", gridcolor=BORDER_SUBTLE, range=[0, 1])
    layout["yaxis"] = dict(title="Precision (PPV)", gridcolor=BORDER_SUBTLE, range=[0, 1.05])
    fig.update_layout(**layout)
    return fig


def build_calibration_plotly(y_test, y_proba_raw, y_proba_cal=None) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Ideal Calibration",
            line=dict(color=TEXT_MUTED, dash="dash", width=1.2),
        )
    )
    pt_r, pp_r = calibration_curve(y_test, y_proba_raw, n_bins=8, strategy="quantile")
    b_raw = brier_score_loss(y_test, y_proba_raw)
    fig.add_trace(
        go.Scatter(
            x=pp_r,
            y=pt_r,
            mode="lines+markers",
            name=f"Raw Estimator (Brier={b_raw:.4f})",
            line=dict(color=STATUS_WARN, width=2.0),
        )
    )
    if y_proba_cal is not None:
        pt_c, pp_c = calibration_curve(y_test, y_proba_cal, n_bins=8, strategy="quantile")
        b_cal = brier_score_loss(y_test, y_proba_cal)
        fig.add_trace(
            go.Scatter(
                x=pp_c,
                y=pt_c,
                mode="lines+markers",
                name=f"Calibrated (Brier={b_cal:.4f})",
                line=dict(color=STATUS_SAFE, width=2.4),
            )
        )
    layout = _base_layout("Calibration Reliability Diagram", height=360)
    layout["xaxis"] = dict(title="Mean Predicted Probability", gridcolor=BORDER_SUBTLE, range=[0, 1])
    layout["yaxis"] = dict(title="Observed Mortality Fraction", gridcolor=BORDER_SUBTLE, range=[0, 1.02])
    fig.update_layout(**layout)
    return fig


def build_confusion_plotly(y_test, y_pred) -> go.Figure:
    cm = confusion_matrix(y_test, y_pred)
    labels = ["Survived (0)", "Deceased (1)"]
    fig = go.Figure(
        go.Heatmap(
            z=cm,
            x=labels,
            y=labels,
            text=cm,
            texttemplate="%{text}",
            textfont=dict(size=18, color=TEXT_PRIMARY),
            colorscale=[[0, BG_ELEVATED], [1, ACTION_PRIMARY]],
            showscale=False,
        )
    )
    layout = _base_layout("Confusion Matrix (Held-Out Test)", height=360)
    layout["xaxis"] = dict(title="Predicted Label")
    layout["yaxis"] = dict(title="True Label", autorange="reversed")
    fig.update_layout(**layout)
    return fig


def build_learning_curve_plotly(estimator, X_train, y_train, random_state: int = 42) -> go.Figure:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    sizes, tr_scores, val_scores = learning_curve(
        estimator,
        X_train,
        y_train,
        cv=cv,
        scoring="roc_auc",
        train_sizes=np.linspace(0.25, 1.0, 6),
        n_jobs=1,
    )
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sizes,
            y=tr_scores.mean(axis=1),
            mode="lines+markers",
            name="Train ROC-AUC",
            line=dict(color=ACTION_PRIMARY, width=2.2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sizes,
            y=val_scores.mean(axis=1),
            mode="lines+markers",
            name="5-Fold CV ROC-AUC",
            line=dict(color=STATUS_SAFE, width=2.2),
        )
    )
    layout = _base_layout("Learning Curve (5-Fold CV ROC-AUC)", height=360)
    layout["xaxis"] = dict(title="Training Set Size (patients)", gridcolor=BORDER_SUBTLE)
    layout["yaxis"] = dict(title="ROC-AUC", gridcolor=BORDER_SUBTLE, range=[0.55, 1.03])
    fig.update_layout(**layout)
    return fig
