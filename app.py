"""Clinical decision-support UI for the heart failure mortality risk engine.

Implements Document 4 (clinical dark-mode precision dashboard) and Document 5
(app flow, edge cases) plus Tier 1-4 enhancements:
  - Calibrated probability display & optimal threshold readout
  - Per-patient local risk driver explainability (Plotly)
  - Real-time clinical biomarker abnormality flags
  - Live What-If sensitivity mode
  - Patient cohort benchmarking overlay
  - Interactive Plotly diagnostics (ROC, PR, Calibration, Learning Curve)
  - In-session assessment history log & downloadable clinical PDF report

Run:
    python -m streamlit run app.py
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Paths (relative-path safety — robust against Streamlit's __file__ quirks)
# ---------------------------------------------------------------------------


def _resolve_root() -> Path:
    candidates = [
        Path(__file__).resolve().parent,
        Path(os.getcwd()),
        Path(os.getcwd()) / "medical-clinical-diagnostic-pipeline",
    ]
    for candidate in candidates:
        if (candidate / "models").exists() and (candidate / "reports").exists():
            return candidate
    return Path(__file__).resolve().parent


BASE_DIR = _resolve_root()
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.calibration import get_estimator_display_name  # noqa: E402
from src.config import load_config  # noqa: E402
from src.explainability import explain_patient  # noqa: E402
from src.generate_patient_report import generate_patient_pdf_bytes  # noqa: E402
from src.interactive_plots import (  # noqa: E402
    build_calibration_plotly,
    build_cohort_benchmark_figure,
    build_confusion_plotly,
    build_feature_importance_figure,
    build_learning_curve_plotly,
    build_local_explanation_figure,
    build_pr_plotly,
    build_roc_plotly,
)
from src.preprocessing import load_and_split_data, load_dataframe  # noqa: E402
from src.train_logistic import train_model as train_lr  # noqa: E402
from src.train_random_forest import train_model as train_rf  # noqa: E402
from src.train_stacking import train_model as train_stack  # noqa: E402
from src.train_xgboost import train_model as train_xgb  # noqa: E402

MODEL_PATH = BASE_DIR / "models" / "heart_failure_pipeline.joblib"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

MODEL_COMPARISON_CSV = REPORTS_DIR / "model_comparison.csv"
FEATURE_IMPORTANCE_CSV = REPORTS_DIR / "feature_importance.csv"
EVAL_SUMMARY_JSON = REPORTS_DIR / "metrics" / "evaluation_summary.json"
TUNED_PARAMS_JSON = REPORTS_DIR / "metrics" / "tuned_hyperparameters.json"

_CFG = load_config()

# ---------------------------------------------------------------------------
# Clinical schema (Document 3, §2) — order is the training column order
# ---------------------------------------------------------------------------

MODERATE_RISK_THRESHOLD = float(_CFG["risk_thresholds"]["moderate"])
HIGH_RISK_THRESHOLD = float(_CFG["risk_thresholds"]["high"])

FIELD_ORDER = list(_CFG["features"]["ordered"])

FIELD_SPECS: dict[str, dict] = {
    "age": {
        "label": "Age",
        "unit": "years",
        "kind": "float",
        "min": float(_CFG["clinical_bounds"]["age"][0]),
        "max": float(_CFG["clinical_bounds"]["age"][1]),
        "default": 60.0,
        "step": 1.0,
        "help": "Patient age at clinical presentation.",
    },
    "sex": {
        "label": "Biological sex",
        "unit": "",
        "kind": "select",
        "min": 0,
        "max": 1,
        "default": 1,
        "help": "0 = Female, 1 = Male.",
    },
    "smoking": {
        "label": "Smoking",
        "unit": "",
        "kind": "binary",
        "min": 0,
        "max": 1,
        "default": 0,
        "help": "Current smoker status.",
    },
    "diabetes": {
        "label": "Diabetes",
        "unit": "",
        "kind": "binary",
        "min": 0,
        "max": 1,
        "default": 0,
        "help": "Diagnosed diabetes mellitus.",
    },
    "anaemia": {
        "label": "Anaemia",
        "unit": "",
        "kind": "binary",
        "min": 0,
        "max": 1,
        "default": 0,
        "help": "Decrease in red blood cell count.",
    },
    "high_blood_pressure": {
        "label": "High blood pressure",
        "unit": "",
        "kind": "binary",
        "min": 0,
        "max": 1,
        "default": 0,
        "help": "Diagnosed hypertension.",
    },
    "ejection_fraction": {
        "label": "Ejection fraction",
        "unit": "%",
        "kind": "int",
        "min": int(_CFG["clinical_bounds"]["ejection_fraction"][0]),
        "max": int(_CFG["clinical_bounds"]["ejection_fraction"][1]),
        "default": 38,
        "step": 1,
        "help": "Percentage of blood leaving the heart per contraction.",
    },
    "serum_creatinine": {
        "label": "Serum creatinine",
        "unit": "mg/dL",
        "kind": "float",
        "min": float(_CFG["clinical_bounds"]["serum_creatinine"][0]),
        "max": float(_CFG["clinical_bounds"]["serum_creatinine"][1]),
        "default": 1.1,
        "step": 0.1,
        "help": "Serum creatinine level in the blood.",
    },
    "serum_sodium": {
        "label": "Serum sodium",
        "unit": "mEq/L",
        "kind": "int",
        "min": int(_CFG["clinical_bounds"]["serum_sodium"][0]),
        "max": int(_CFG["clinical_bounds"]["serum_sodium"][1]),
        "default": 137,
        "step": 1,
        "help": "Serum sodium level in the blood.",
    },
    "creatinine_phosphokinase": {
        "label": "Creatinine phosphokinase",
        "unit": "mcg/L",
        "kind": "int",
        "min": int(_CFG["clinical_bounds"]["creatinine_phosphokinase"][0]),
        "max": int(_CFG["clinical_bounds"]["creatinine_phosphokinase"][1]),
        "default": 250,
        "step": 10,
        "help": "CPK enzyme level in the blood.",
    },
    "platelets": {
        "label": "Platelets",
        "unit": "kiloplatelets/mL",
        "kind": "float",
        "min": float(_CFG["clinical_bounds"]["platelets"][0]),
        "max": float(_CFG["clinical_bounds"]["platelets"][1]),
        "default": 262000.0,
        "step": 1000.0,
        "help": "Platelet count in the blood.",
    },
    "time": {
        "label": "Follow-up period",
        "unit": "days",
        "kind": "int",
        "min": int(_CFG["clinical_bounds"]["time"][0]),
        "max": int(_CFG["clinical_bounds"]["time"][1]),
        "default": 115,
        "step": 1,
        "help": "Documented follow-up period for this patient.",
    },
}

LOW_RISK_SAMPLE = {
    "age": 45.0,
    "sex": 0,
    "smoking": 0,
    "diabetes": 0,
    "anaemia": 0,
    "high_blood_pressure": 0,
    "ejection_fraction": 60,
    "serum_creatinine": 0.9,
    "serum_sodium": 140,
    "creatinine_phosphokinase": 120,
    "platelets": 285000.0,
    "time": 250,
}

HIGH_RISK_SAMPLE = {
    "age": 82.0,
    "sex": 1,
    "smoking": 1,
    "diabetes": 1,
    "anaemia": 1,
    "high_blood_pressure": 1,
    "ejection_fraction": 18,
    "serum_creatinine": 4.6,
    "serum_sodium": 124,
    "creatinine_phosphokinase": 2500,
    "platelets": 195000.0,
    "time": 8,
}

EDA_FIGURES = [
    ("target_distribution.png", "Mortality class balance"),
    ("time_distribution.png", "Follow-up period distribution"),
    ("age_distribution.png", "Age distribution"),
    ("ejection_fraction_distribution.png", "Ejection fraction distribution"),
    ("serum_creatinine_distribution.png", "Serum creatinine distribution"),
    ("target_correlations.png", "Feature correlation with mortality"),
]

# ---------------------------------------------------------------------------
# Document 4 design tokens
# ---------------------------------------------------------------------------

DESIGN_TOKENS_CSS = """
<style>
:root {
  --bg-base: #0B0F14;        /* Main application canvas */
  --bg-surface: #131A22;     /* Input cards, metric containers, plot frames */
  --bg-elevated: #1A232E;    /* Hover states, active tab headers */
  --border-subtle: #243040;  /* Crisp 1px card dividers */
  --text-primary: #F1F5F9;   /* Headings, primary clinical labels */
  --text-muted: #94A3B8;     /* Units, reference ranges, captions */
  --action-primary: #0EA5E9; /* Primary "Run Diagnostic" CTA, active accents */
  --action-hover: #0284C7;   /* Primary button hover state */
  --status-safe: #10B981;    /* Low risk prediction badge */
  --status-warn: #F59E0B;    /* Moderate risk prediction badge & validation warnings */
  --status-risk: #EF4444;    /* High risk prediction badge & critical alerts */
}

.stApp {
  background: var(--bg-base);
  color: var(--text-primary);
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

[data-testid="stHeader"], [data-testid="stToolbar"] {
  background: transparent;
}

.block-container {
  padding-top: 2.0rem;
  padding-bottom: 2.5rem;
  max-width: 1440px;
}

h1, h2, h3, h4, h5, h6, p, span, label, li {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

.app-header {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 18px 22px;
  margin-bottom: 20px;
  background: var(--bg-surface);
  border: 1px solid var(--border-subtle);
  border-radius: 8px;
}

.app-title {
  font-size: 1.22rem;
  font-weight: 700;
  letter-spacing: -0.01em;
  color: var(--text-primary);
}

.app-subtitle {
  margin-top: 4px;
  font-size: 0.82rem;
  color: var(--text-muted);
}

.header-right {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
}

.disclaimer-badge {
  padding: 6px 12px;
  border: 1px solid var(--border-subtle);
  border-radius: 8px;
  background: var(--bg-elevated);
  color: var(--text-muted);
  font-size: 0.74rem;
}

.model-indicator {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 6px 12px;
  border: 1px solid var(--border-subtle);
  border-radius: 8px;
  background: var(--bg-elevated);
  color: var(--text-primary);
  font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.74rem;
}

.model-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--status-safe);
}

.model-dot.offline { background: var(--status-risk); }

.st-key-card-demographics,
.st-key-card-biomarkers,
.st-key-card-followup,
.st-key-card-transparency {
  background: var(--bg-surface);
  border: 1px solid var(--border-subtle) !important;
  border-radius: 8px;
  padding: 18px 20px;
  box-shadow: none;
}

.st-key-card-demographics div[data-testid="stVerticalBlock"],
.st-key-card-biomarkers div[data-testid="stVerticalBlock"],
.st-key-card-followup div[data-testid="stVerticalBlock"],
.st-key-card-transparency div[data-testid="stVerticalBlock"] {
  border: none !important;
  background: transparent;
}

.card-label {
  font-size: 0.74rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--text-muted);
  margin-bottom: 2px;
}

.card-hint {
  font-size: 0.72rem;
  color: var(--text-muted);
  margin-bottom: 8px;
}

.bio-flag {
  display: inline-block;
  font-family: 'JetBrains Mono', ui-monospace, monospace;
  font-size: 0.67rem;
  font-weight: 600;
  padding: 2px 7px;
  border-radius: 4px;
  margin-top: -6px;
  margin-bottom: 8px;
  border: 1px solid currentColor;
}
.bio-flag.safe { color: var(--status-safe); background: rgba(16, 185, 129, 0.09); }
.bio-flag.warn { color: var(--status-warn); background: rgba(245, 158, 11, 0.10); }
.bio-flag.risk { color: var(--status-risk); background: rgba(239, 68, 68, 0.11); }

.stButton > button,
button[data-testid="stBaseButton-primary"],
button[data-testid="stBaseButton-secondary"],
div[data-testid="stDownloadButton"] > button {
  width: 100%;
  font-family: 'Inter', sans-serif;
  font-size: 0.85rem;
  font-weight: 600;
  border-radius: 8px;
  border: 1px solid var(--border-subtle);
  background: var(--bg-elevated);
  color: var(--text-primary);
  padding: 0.55rem 1rem;
  box-shadow: none;
  transition: background 120ms ease, border-color 120ms ease, color 120ms ease;
}

.stButton > button:hover,
button[data-testid="stBaseButton-secondary"]:hover,
div[data-testid="stDownloadButton"] > button:hover {
  background: var(--bg-elevated);
  border-color: var(--action-primary);
  color: var(--text-primary);
}

.stButton > button[kind="primary"],
button[data-testid="stBaseButton-primary"] {
  background: var(--action-primary);
  border-color: var(--action-primary);
  color: #061019;
}

.stButton > button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover {
  background: var(--action-hover);
  border-color: var(--action-hover);
  color: #061019;
}

.stButton > button:disabled,
button[data-testid="stBaseButton-primary"]:disabled {
  background: var(--bg-elevated);
  border-color: var(--border-subtle);
  color: var(--text-muted);
  opacity: 0.6;
}

div[data-testid="stNumberInput"] input {
  font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.86rem;
  color: var(--text-primary);
  background: var(--bg-elevated);
  border-radius: 8px;
}

div[data-testid="stNumberInput"] > div,
div[data-testid="stNumberInput"] div[data-baseweb="input"] {
  background: var(--bg-elevated);
  border: 1px solid var(--border-subtle);
  border-radius: 8px;
}

div[data-testid="stNumberInput"] button {
  background: var(--bg-elevated);
  border-color: var(--border-subtle);
  color: var(--text-muted);
}

div[data-testid="stNumberInput"] button:hover {
  background: var(--bg-elevated);
  color: var(--action-primary);
}

div[data-testid="stNumberInput"] label p,
div[data-testid="stToggle"] label p,
div[data-testid="stSelectbox"] label p,
div[data-testid="stSlider"] label p {
  font-size: 0.76rem;
  font-weight: 500;
  color: var(--text-muted);
  letter-spacing: 0.01em;
}

div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
  background: var(--bg-elevated);
  border: 1px solid var(--border-subtle);
  border-radius: 8px;
  font-family: 'JetBrains Mono', ui-monospace, monospace;
  font-size: 0.84rem;
  color: var(--text-primary);
}

div[data-testid="stSelectbox"] svg { color: var(--text-muted); }

div[data-testid="stTabs"] button[data-baseweb="tab"] {
  font-family: 'Inter', sans-serif;
  font-size: 0.80rem;
  font-weight: 600;
  color: var(--text-muted);
  background: transparent;
  border-radius: 8px 8px 0 0;
}

div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
  color: var(--text-primary);
  background: var(--bg-elevated);
}

div[data-testid="stTabs"] div[data-baseweb="tab-highlight"] {
  background: var(--action-primary);
  height: 2px;
}

div[data-testid="stTabs"] div[data-baseweb="tab-border"] {
  background: var(--border-subtle);
}

.verdict-card {
  background: var(--bg-surface);
  border: 1px solid var(--border-subtle);
  border-radius: 8px;
  padding: 22px 24px;
  margin-bottom: 16px;
}

.verdict-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 12px;
}

.verdict-eyebrow {
  font-size: 0.72rem;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--text-muted);
}

.risk-badge {
  padding: 6px 14px;
  border-radius: 8px;
  font-size: 0.76rem;
  font-weight: 700;
  letter-spacing: 0.09em;
  border: 1px solid currentColor;
}

.risk-badge.safe { color: var(--status-safe); background: rgba(16, 185, 129, 0.10); }
.risk-badge.warn { color: var(--status-warn); background: rgba(245, 158, 11, 0.10); }
.risk-badge.risk { color: var(--status-risk); background: rgba(239, 68, 68, 0.10); }
.risk-badge.idle { color: var(--text-muted); background: var(--bg-elevated); }

.verdict-probability {
  font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 3.1rem;
  font-weight: 700;
  line-height: 1.05;
  letter-spacing: -0.02em;
  color: var(--text-primary);
  margin: 12px 0 2px;
}

.verdict-probability.idle { color: var(--text-muted); font-size: 2.2rem; }

.verdict-caption {
  font-size: 0.8rem;
  color: var(--text-muted);
  margin-bottom: 16px;
}

.risk-bar {
  position: relative;
  height: 10px;
  border-radius: 8px;
  background: var(--bg-elevated);
  border: 1px solid var(--border-subtle);
  overflow: hidden;
}

.risk-fill {
  height: 100%;
  border-radius: 8px 0 0 8px;
  transition: width 180ms ease;
}

.risk-scale {
  display: flex;
  justify-content: space-between;
  margin-top: 8px;
  font-family: 'JetBrains Mono', ui-monospace, monospace;
  font-size: 0.68rem;
  color: var(--text-muted);
}

.verdict-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 22px;
  margin-top: 16px;
  padding-top: 14px;
  border-top: 1px solid var(--border-subtle);
}

.verdict-meta-item .k {
  font-size: 0.68rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--text-muted);
}

.verdict-meta-item .v {
  font-family: 'JetBrains Mono', ui-monospace, monospace;
  font-size: 0.86rem;
  color: var(--text-primary);
  margin-top: 2px;
}

div[data-testid="stDataFrame"] {
  border: 1px solid var(--border-subtle);
  border-radius: 8px;
  font-family: 'JetBrains Mono', ui-monospace, monospace;
}

.alert {
  display: flex;
  gap: 12px;
  align-items: flex-start;
  padding: 14px 16px;
  border-radius: 8px;
  border: 1px solid var(--border-subtle);
  font-size: 0.82rem;
  line-height: 1.5;
  margin-bottom: 14px;
}

.alert-danger {
  color: var(--status-risk);
  border-color: var(--status-risk);
  background: rgba(239, 68, 68, 0.08);
}

.alert-warn {
  color: var(--status-warn);
  border-color: var(--status-warn);
  background: rgba(245, 158, 11, 0.08);
}

.alert-title { font-weight: 700; letter-spacing: 0.02em; }
.alert-body { color: var(--text-primary); }

.asset-missing {
  padding: 18px 20px;
  border: 1px dashed var(--border-subtle);
  border-radius: 8px;
  background: var(--bg-elevated);
  color: var(--text-muted);
  font-size: 0.8rem;
  line-height: 1.6;
}
.asset-missing b { color: var(--text-primary); }
.asset-missing code, .alert code {
  font-family: 'JetBrains Mono', ui-monospace, monospace;
  font-size: 0.76rem;
  color: var(--action-primary);
}

.section-caption {
  font-size: 0.76rem;
  color: var(--text-muted);
  margin: 2px 0 12px;
}

div[data-testid="stImage"] img {
  border-radius: 8px;
  border: 1px solid var(--border-subtle);
}

div[data-testid="stCaptionContainer"], div[data-testid="stCaptionContainer"] p {
  color: var(--text-muted);
  font-size: 0.74rem;
}

hr { border-color: var(--border-subtle); }
</style>
"""


# ---------------------------------------------------------------------------
# Caching & loading helpers
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def load_pipeline(path: str, mtime: float):
    try:
        return joblib.load(path), None
    except FileNotFoundError:
        return None, "artifact-missing"
    except Exception as exc:
        return None, str(exc)


@st.cache_data(show_spinner=False)
def load_model_metadata(path: str, mtime: float) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return {}


@st.cache_data(show_spinner=False)
def load_cohort_df() -> pd.DataFrame | None:
    try:
        return load_dataframe()
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def load_held_out_diagnostics():
    """Train held-out benchmark split once for interactive diagnostic plots."""

    X_train, X_test, y_train, y_test, _ = load_and_split_data()
    trainers = {
        "LogisticRegression": train_lr,
        "RandomForest": train_rf,
        "XGBoost": train_xgb,
        "StackingEnsemble": train_stack,
    }
    fitted = {name: fn(X_train, y_train) for name, fn in trainers.items()}
    return X_train, X_test, y_train, y_test, fitted


def model_label(pipeline) -> str:
    return get_estimator_display_name(pipeline)


# ---------------------------------------------------------------------------
# Clinical biomarker flagging (Tier 2.2)
# ---------------------------------------------------------------------------


def classify_biomarker_status(field: str, value: float | int | None) -> tuple[str, str]:
    """Return (status_label, css_class) independent of ML prediction."""

    if value is None:
        return "", ""

    ranges = _CFG.get("clinical_reference_ranges", {})
    spec = ranges.get(field)
    if not spec:
        return "", ""

    val = float(value)
    direction = spec.get("direction", "both")

    if direction == "low_is_bad":
        if "critical_low" in spec and val < float(spec["critical_low"]):
            return "CRITICAL LOW", "risk"
        if val < float(spec["normal_min"]):
            return "BELOW NORMAL", "warn"
        return "NORMAL RANGE", "safe"

    if direction == "high_is_bad":
        if "critical_high" in spec and val > float(spec["critical_high"]):
            return "CRITICAL HIGH", "risk"
        if val > float(spec["normal_max"]):
            return "ELEVATED", "warn"
        return "NORMAL RANGE", "safe"

    # Both sides
    if ("critical_low" in spec and val < float(spec["critical_low"])) or (
        "critical_high" in spec and val > float(spec["critical_high"])
    ):
        return "CRITICAL", "risk"
    if val < float(spec["normal_min"]) or val > float(spec["normal_max"]):
        return "BORDERLINE", "warn"
    return "NORMAL RANGE", "safe"


def compute_all_biomarker_flags(values: dict) -> dict[str, str]:
    flags = {}
    for field, val in values.items():
        label, _ = classify_biomarker_status(field, val)
        if label:
            flags[field] = label
    return flags


# ---------------------------------------------------------------------------
# Input helpers & Document 5 validation
# ---------------------------------------------------------------------------


def initialize_session_state() -> None:
    for field in FIELD_ORDER:
        st.session_state.setdefault(field, FIELD_SPECS[field]["default"])
    st.session_state.setdefault("assessment", None)
    st.session_state.setdefault("explanation", None)
    st.session_state.setdefault("form_issues", [])
    st.session_state.setdefault("schema_issue", None)
    st.session_state.setdefault("assessment_history", [])
    st.session_state.setdefault("live_what_if", False)


def apply_preset(preset: dict) -> None:
    for field, value in preset.items():
        st.session_state[field] = value
    st.session_state["form_issues"] = []
    st.session_state["schema_issue"] = None


def collect_inputs() -> dict:
    return {field: st.session_state.get(field) for field in FIELD_ORDER}


def validate_inputs(values: dict) -> list[str]:
    """Edge case B — enforce physiological bounds and reject empty fields."""

    issues: list[str] = []
    for field in FIELD_ORDER:
        spec = FIELD_SPECS[field]
        raw = values.get(field)
        label = spec["label"]

        if raw is None:
            issues.append(
                f"{label}: no value supplied. Enter a reading between "
                f"{spec['min']} and {spec['max']} {spec['unit']}".rstrip()
            )
            continue

        try:
            value = float(raw)
        except (TypeError, ValueError):
            issues.append(f"{label}: '{raw}' is not a numeric clinical value.")
            continue

        if not math.isfinite(value):
            issues.append(f"{label}: value must be a finite number.")
            continue

        if spec["kind"] in {"binary", "select"}:
            if value not in (0.0, 1.0):
                issues.append(f"{label}: expected 0 or 1, received {value:g}.")
            continue

        if value < spec["min"] or value > spec["max"]:
            unit = f" {spec['unit']}" if spec["unit"] else ""
            issues.append(
                f"{label}: {value:g}{unit} is outside the physiological bound "
                f"({spec['min']:g}–{spec['max']:g}{unit})."
            )
    return issues


def build_input_frame(values: dict) -> pd.DataFrame:
    row: dict[str, float | int] = {}
    for field in FIELD_ORDER:
        spec = FIELD_SPECS[field]
        raw = values[field]
        row[field] = int(raw) if spec["kind"] in {"int", "binary", "select"} else float(raw)
    return pd.DataFrame([row], columns=FIELD_ORDER)


def run_inference(pipeline, frame: pd.DataFrame) -> tuple[float | None, dict | None]:
    """Edge case D — detect schema drift before scoring."""

    expected = list(getattr(pipeline, "feature_names_in_", []))
    received = list(frame.columns)

    if expected and expected != received:
        return None, {"expected": expected, "received": received, "error": None}

    try:
        probability = float(pipeline.predict_proba(frame)[0][1])
    except ValueError as exc:
        return None, {
            "expected": expected,
            "received": received,
            "error": str(exc),
        }

    return probability, None


def risk_tier(probability: float) -> tuple[str, str, str]:
    if probability < MODERATE_RISK_THRESHOLD:
        return "LOW RISK", "safe", "var(--status-safe)"
    if probability <= HIGH_RISK_THRESHOLD:
        return "MODERATE RISK", "warn", "var(--status-warn)"
    return "HIGH RISK", "risk", "var(--status-risk)"


# ---------------------------------------------------------------------------
# UI rendering helpers
# ---------------------------------------------------------------------------


def render_header(pipeline, metadata: dict) -> None:
    if pipeline is not None:
        cal_tag = "Calibrated" if metadata.get("calibrated") else "Uncalibrated"
        indicator = (
            '<span class="model-dot"></span>'
            f"{model_label(pipeline)} ({cal_tag}) &middot; heart_failure_pipeline.joblib"
        )
    else:
        indicator = '<span class="model-dot offline"></span>artifact unavailable'

    st.markdown(
        f"""
<div class="app-header">
  <div>
    <div class="app-title">Medical Clinical Diagnostic Pipeline</div>
    <div class="app-subtitle">
      Heart failure mortality risk engine &middot; Calibrated DEATH_EVENT probability, local risk drivers &amp; cohort benchmarking
    </div>
  </div>
  <div class="header-right">
    <span class="disclaimer-badge">
      Decision-support prototype — not for standalone clinical diagnosis
    </span>
    <span class="model-indicator">{indicator}</span>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )


def card_heading(title: str, hint: str = "") -> None:
    hint_markup = f'<div class="card-hint">{hint}</div>' if hint else ""
    st.markdown(
        f'<div class="card-label">{title}</div>{hint_markup}',
        unsafe_allow_html=True,
    )


def render_number_input(field: str, show_flag: bool = False) -> None:
    spec = FIELD_SPECS[field]
    st.number_input(
        f"{spec['label']} ({spec['unit']})" if spec["unit"] else spec["label"],
        min_value=spec["min"],
        max_value=spec["max"],
        step=spec.get("step", 1),
        key=field,
        value=None,
        help=spec.get("help"),
        format="%.1f" if spec["kind"] == "float" else "%d",
    )
    if show_flag:
        label, css_cls = classify_biomarker_status(field, st.session_state.get(field))
        if label:
            st.markdown(
                f'<span class="bio-flag {css_cls}">{label}</span>',
                unsafe_allow_html=True,
            )


def render_binary_toggle(field: str) -> None:
    spec = FIELD_SPECS[field]
    st.toggle(spec["label"], key=field, help=spec.get("help"))


def render_sex_select(field: str) -> None:
    spec = FIELD_SPECS[field]
    st.selectbox(
        spec["label"],
        options=[0, 1],
        key=field,
        format_func=lambda value: "Female (0)" if value == 0 else "Male (1)",
        help=spec.get("help"),
    )


def render_alert(kind: str, title: str, body_html: str) -> None:
    st.markdown(
        f"""
<div class="alert alert-{kind}">
  <div>
    <div class="alert-title">{title}</div>
    <div class="alert-body">{body_html}</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_missing_asset(message: str) -> None:
    st.markdown(f'<div class="asset-missing">{message}</div>', unsafe_allow_html=True)


def render_figure(filename: str, caption: str) -> bool:
    path = FIGURES_DIR / filename
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
        return True
    render_missing_asset(
        f"<b>{filename} has not been generated yet.</b><br>"
        f"Run <code>python data/exploratory_analysis.py</code> from the project root "
        f"to create <code>reports/figures/{filename}</code>."
    )
    return False


def render_report_figure(filename: str, caption: str, script: str) -> bool:
    path = REPORTS_DIR / filename
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
        return True
    render_missing_asset(
        f"<b>{filename} has not been generated yet.</b><br>"
        f"Run <code>python {script}</code> from the project root to create "
        f"<code>reports/{filename}</code>."
    )
    return False


def render_csv_table(path: Path, script: str, script_hint: str, height: int = 220) -> bool:
    if not path.exists():
        render_missing_asset(
            f"<b>{path.name} has not been generated yet.</b><br>"
            f"Run <code>python {script}</code> from the project root to create "
            f"<code>reports/{path.name}</code>."
        )
        return False

    try:
        table = pd.read_csv(path)
    except Exception as exc:
        render_missing_asset(
            f"<b>{path.name} could not be read ({exc}).</b><br>"
            f"Regenerate it with <code>python {script}</code>."
        )
        return False

    st.dataframe(table, hide_index=True, width="stretch", height=height)
    st.caption(script_hint)
    return True


def render_verdict(assessment: dict | None, metadata: dict) -> None:
    if assessment is None:
        st.markdown(
            """
<div class="verdict-card">
  <div class="verdict-top">
    <div class="verdict-eyebrow">Mortality risk verdict</div>
    <span class="risk-badge idle">AWAITING ASSESSMENT</span>
  </div>
  <div class="verdict-probability idle">--.-%</div>
  <div class="verdict-caption">
    Complete the patient intake form and run the diagnostic assessment (or enable
    Live What-If Mode) to generate a calibrated mortality probability.
  </div>
  <div class="risk-bar"><div class="risk-fill" style="width:0%;"></div></div>
  <div class="risk-scale">
    <span>0%</span><span>35% low</span><span>65% high</span><span>100%</span>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )
        return

    probability = assessment["probability"]
    tier, css_class, color = risk_tier(probability)
    percentage = probability * 100

    youden_t = metadata.get("youden_threshold")
    youden_str = f"{youden_t * 100:.1f}%" if youden_t is not None else "50.0%"
    youden_call = (
        "POSITIVE (>= Youden)"
        if youden_t is not None and probability >= youden_t
        else "NEGATIVE (< Youden)"
    )

    st.markdown(
        f"""
<div class="verdict-card">
  <div class="verdict-top">
    <div class="verdict-eyebrow">Mortality risk verdict</div>
    <span class="risk-badge {css_class}">{tier}</span>
  </div>
  <div class="verdict-probability">{percentage:.1f}%</div>
  <div class="verdict-caption">
    Calibrated probability of death during follow-up (DEATH_EVENT = 1)
  </div>
  <div class="risk-bar">
    <div class="risk-fill" style="width:{min(max(percentage, 0.0), 100.0):.1f}%; background:{color};"></div>
  </div>
  <div class="risk-scale">
    <span>0%</span><span>35% low</span><span>65% high</span><span>100%</span>
  </div>
  <div class="verdict-meta">
    <div class="verdict-meta-item">
      <div class="k">Probability</div>
      <div class="v">{probability:.4f}</div>
    </div>
    <div class="verdict-meta-item">
      <div class="k">Risk tier</div>
      <div class="v">{tier}</div>
    </div>
    <div class="verdict-meta-item">
      <div class="k">Youden ({youden_str})</div>
      <div class="v">{youden_call}</div>
    </div>
    <div class="verdict-meta-item">
      <div class="k">Model</div>
      <div class="v">{assessment["model"]}</div>
    </div>
    <div class="verdict-meta-item">
      <div class="k">Assessed</div>
      <div class="v">{assessment["assessed_at"]}</div>
    </div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------


def render_risk_drivers_tab(assessment: dict | None, explanation: dict | None) -> None:
    if assessment is not None and explanation is not None:
        st.plotly_chart(
            build_local_explanation_figure(explanation),
            use_container_width=True,
        )
        st.caption(
            "Positive bars (red) push this patient's predicted mortality probability higher; "
            "negative bars (green) reduce predicted risk relative to the cohort baseline."
        )
        st.divider()

    if FEATURE_IMPORTANCE_CSV.exists():
        fi_df = pd.read_csv(FEATURE_IMPORTANCE_CSV)
        st.plotly_chart(build_feature_importance_figure(fi_df), use_container_width=True)
        render_csv_table(
            FEATURE_IMPORTANCE_CSV,
            "src/create_model_report.py",
            "Global normalized importance — generated by python src/create_model_report.py",
            height=300,
        )
    else:
        render_report_figure(
            "feature_importance.png",
            "Normalized feature importance of the selected model",
            "src/generate_evaluation_plots.py",
        )


def render_performance_tab(metadata: dict) -> None:
    render_csv_table(
        MODEL_COMPARISON_CSV,
        "src/create_model_report.py",
        "Held-out test metrics (80/20 stratified split, seed 42) — ROC-AUC and recall drive selection.",
        height=185,
    )

    if EVAL_SUMMARY_JSON.exists():
        try:
            with EVAL_SUMMARY_JSON.open("r", encoding="utf-8") as handle:
                summary = json.load(handle)
            ext_df = pd.DataFrame(summary.get("models", []))
            if not ext_df.empty:
                with st.expander("Extended Clinical Metrics (PR-AUC, Brier Score & Optimal Thresholds)"):
                    st.dataframe(ext_df, hide_index=True, use_container_width=True)
        except Exception:
            pass

    interactive_mode = st.toggle("Interactive Plotly Diagnostics", value=True, key="plotly_diag_toggle")

    if interactive_mode:
        try:
            X_train, X_test, y_train, y_test, fitted = load_held_out_diagnostics()
            selected_name = metadata.get("selected_architecture", "RandomForest")
            if selected_name not in fitted:
                selected_name = "RandomForest"
            sel_pipe = fitted[selected_name]
            y_pred = sel_pipe.predict(X_test)
            y_proba_raw = sel_pipe.predict_proba(X_test)[:, 1]

            from src.calibration import build_calibrated_pipeline

            cal_pipe = build_calibrated_pipeline(sel_pipe, X_train, y_train)
            y_proba_cal = cal_pipe.predict_proba(X_test)[:, 1]

            c1, c2 = st.columns(2, gap="medium")
            with c1:
                st.plotly_chart(build_roc_plotly(y_test, y_proba_raw, selected_name), use_container_width=True)
                st.plotly_chart(build_calibration_plotly(y_test, y_proba_raw, y_proba_cal), use_container_width=True)
            with c2:
                st.plotly_chart(build_pr_plotly(y_test, y_proba_raw, selected_name), use_container_width=True)
                st.plotly_chart(build_confusion_plotly(y_test, y_pred), use_container_width=True)

            st.plotly_chart(build_learning_curve_plotly(sel_pipe, X_train, y_train), use_container_width=True)
            return
        except Exception as exc:
            st.caption(f"Interactive diagnostics fallback to static figures ({exc}).")

    left, right = st.columns(2, gap="medium")
    with left:
        render_report_figure("roc_curve.png", "ROC curve of the selected model", "src/generate_evaluation_plots.py")
        render_report_figure("calibration_curve.png", "Calibration reliability curve", "src/generate_evaluation_plots.py")
    with right:
        render_report_figure("confusion_matrix.png", "Confusion matrix on the held-out test split", "src/generate_evaluation_plots.py")
        render_report_figure("precision_recall_curve.png", "Precision-Recall curve", "src/generate_evaluation_plots.py")
    render_report_figure("learning_curve.png", "Learning curve (5-fold CV ROC-AUC)", "src/generate_evaluation_plots.py")


def render_cohort_benchmark_tab(values: dict) -> None:
    cohort_df = load_cohort_df()
    if cohort_df is None:
        render_missing_asset(
            "<b>Cohort dataset could not be loaded.</b><br>"
            "Ensure <code>data/Heart_failure_clinical_records_dataset.csv</code> exists."
        )
        return

    benchmark_features = [
        "ejection_fraction",
        "serum_creatinine",
        "serum_sodium",
        "age",
        "time",
        "creatinine_phosphokinase",
        "platelets",
    ]
    selected_feat = st.selectbox(
        "Select biomarker to benchmark against the 299-patient cohort",
        options=benchmark_features,
        index=0,
        key="cohort_bench_feature",
    )
    patient_val = values.get(selected_feat)
    if patient_val is None:
        patient_val = FIELD_SPECS[selected_feat]["default"]

    st.plotly_chart(
        build_cohort_benchmark_figure(cohort_df, selected_feat, float(patient_val)),
        use_container_width=True,
    )

    surv_med = float(cohort_df[cohort_df["DEATH_EVENT"] == 0][selected_feat].median())
    dec_med = float(cohort_df[cohort_df["DEATH_EVENT"] == 1][selected_feat].median())
    m1, m2, m3 = st.columns(3)
    m1.metric("Current Patient", f"{float(patient_val):g}")
    m2.metric("Survived Median", f"{surv_med:g}")
    m3.metric("Deceased Median", f"{dec_med:g}")


def render_eda_tab() -> None:
    st.markdown(
        '<div class="section-caption">'
        "Deterministic cohort visuals generated by <code>data/exploratory_analysis.py</code>."
        "</div>",
        unsafe_allow_html=True,
    )

    columns = st.columns(2, gap="medium")
    for index, (filename, caption) in enumerate(EDA_FIGURES):
        with columns[index % 2]:
            render_figure(filename, caption)


# ---------------------------------------------------------------------------
# Sidebar-free main application
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="Medical Clinical Diagnostic Pipeline",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(DESIGN_TOKENS_CSS, unsafe_allow_html=True)
    initialize_session_state()

    pipeline, load_error = (None, "artifact-missing")
    if MODEL_PATH.exists():
        pipeline, load_error = load_pipeline(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)

    metadata = (
        load_model_metadata(str(METADATA_PATH), METADATA_PATH.stat().st_mtime)
        if METADATA_PATH.exists()
        else {}
    )

    render_header(pipeline, metadata)

    left_col, right_col = st.columns([2, 3], gap="large")

    # ------------------------------------------------------------ intake form
    with left_col:
        with st.container(border=True, key="card-demographics"):
            card_heading(
                "Demographics & history",
                "Age, sex, and diagnosed comorbidities.",
            )
            row_one, row_two = st.columns(2, gap="small")
            with row_one:
                render_number_input("age", show_flag=True)
                render_binary_toggle("smoking")
                render_binary_toggle("anaemia")
            with row_two:
                render_sex_select("sex")
                render_binary_toggle("diabetes")
                render_binary_toggle("high_blood_pressure")

    with left_col:
        with st.container(border=True, key="card-biomarkers"):
            card_heading(
                "Cardiac & blood biomarkers",
                "Physiological bounds enforced + clinical abnormality flags.",
            )
            row_three, row_four = st.columns(2, gap="small")
            with row_three:
                render_number_input("ejection_fraction", show_flag=True)
                render_number_input("serum_creatinine", show_flag=True)
                render_number_input("serum_sodium", show_flag=True)
            with row_four:
                render_number_input("creatinine_phosphokinase", show_flag=True)
                render_number_input("platelets", show_flag=True)

    with left_col:
        with st.container(border=True, key="card-followup"):
            card_heading("Follow-up context", "Documented observation window & live exploration.")
            render_number_input("time")
            st.toggle(
                "Live What-If Mode (auto-update verdict on input changes)",
                key="live_what_if",
                help="Continuously re-scores risk as biomarkers are adjusted.",
            )

    with left_col:
        preset_left, preset_right = st.columns(2, gap="small")
        with preset_left:
            st.button(
                "Load Low-Risk Sample",
                on_click=apply_preset,
                args=(LOW_RISK_SAMPLE,),
            )
        with preset_right:
            st.button(
                "Load High-Risk Sample",
                on_click=apply_preset,
                args=(HIGH_RISK_SAMPLE,),
            )

        run_clicked = st.button(
            "Run Diagnostic Assessment",
            type="primary",
            disabled=pipeline is None,
        )

    # ---------------------------------------------------- validation + scoring
    with left_col:
        if pipeline is None:
            render_alert(
                "danger",
                "Model artifact not found",
                "Model artifact not found. Run "
                "<code>python src/save_model.py</code> from the project root to "
                "train and export the pipeline."
                + (
                    f"<br><span>Details: {html_escape(load_error)}</span>"
                    if load_error and load_error != "artifact-missing"
                    else ""
                ),
            )

    current_values = collect_inputs()
    should_score = (run_clicked or st.session_state["live_what_if"]) and pipeline is not None

    if should_score:
        issues = validate_inputs(current_values)

        if issues:
            st.session_state["form_issues"] = issues
            st.session_state["schema_issue"] = None
        else:
            st.session_state["form_issues"] = []
            frame = build_input_frame(current_values)
            probability, schema_issue = run_inference(pipeline, frame)

            if schema_issue is not None:
                st.session_state["schema_issue"] = schema_issue
                st.session_state["assessment"] = None
                st.session_state["explanation"] = None
            else:
                st.session_state["schema_issue"] = None
                assessment = {
                    "probability": probability,
                    "model": model_label(pipeline),
                    "assessed_at": pd.Timestamp.now().strftime("%H:%M:%S"),
                    "inputs": dict(current_values),
                }
                st.session_state["assessment"] = assessment
                try:
                    st.session_state["explanation"] = explain_patient(pipeline, frame)
                except Exception:
                    st.session_state["explanation"] = None

                # Record explicit button-triggered assessments in session log
                if run_clicked:
                    tier_name, _, _ = risk_tier(probability)
                    history = st.session_state["assessment_history"]
                    history.insert(
                        0,
                        {
                            "Time": assessment["assessed_at"],
                            "Risk Tier": tier_name,
                            "Prob (%)": round(probability * 100.0, 1),
                            "Age": current_values["age"],
                            "EF (%)": current_values["ejection_fraction"],
                            "SCr (mg/dL)": current_values["serum_creatinine"],
                            "Na (mEq/L)": current_values["serum_sodium"],
                            "Follow-up (d)": current_values["time"],
                        },
                    )
                    st.session_state["assessment_history"] = history[:25]

    # ------------------------------------------------------------ outputs
    with right_col:
        if st.session_state["form_issues"]:
            fields = "<br>".join(f"• {html_escape(issue)}" for issue in st.session_state["form_issues"])
            render_alert(
                "warn",
                "Input validation blocked inference",
                fields,
            )

        schema_issue = st.session_state.get("schema_issue")
        if schema_issue:
            expected = ", ".join(schema_issue.get("expected") or []) or "unknown"
            received = ", ".join(schema_issue.get("received") or []) or "unknown"
            details = (
                f"<br>Model error: {html_escape(schema_issue['error'])}"
                if schema_issue.get("error")
                else ""
            )
            render_alert(
                "danger",
                "Feature schema drift detected",
                f"Expected {len(schema_issue.get('expected') or [])} columns in training order: "
                f"<code>{html_escape(expected)}</code><br>"
                f"Received: <code>{html_escape(received)}</code>{details}",
            )

        assessment = st.session_state["assessment"]
        explanation = st.session_state.get("explanation")
        render_verdict(assessment, metadata)

        if assessment is not None:
            if assessment.get("inputs") != current_values and not st.session_state["live_what_if"]:
                st.caption(
                    "Form values changed since this assessment — rerun the diagnostic "
                    "assessment or enable Live What-If Mode to refresh the verdict."
                )

            pdf_bytes = generate_patient_pdf_bytes(
                assessment=assessment,
                explanation=explanation,
                biomarker_flags=compute_all_biomarker_flags(assessment["inputs"]),
            )
            st.download_button(
                label="Download Patient Clinical Report (PDF)",
                data=pdf_bytes,
                file_name=f"heart_failure_risk_report_{assessment['assessed_at'].replace(':', '')}.pdf",
                mime="application/pdf",
            )

        with st.container(border=True, key="card-transparency"):
            tab_drivers, tab_performance, tab_cohort, tab_eda = st.tabs(
                [
                    "Key Risk Drivers",
                    "Model Performance",
                    "Cohort Benchmark",
                    "Clinical Dataset EDA",
                ]
            )
            with tab_drivers:
                render_risk_drivers_tab(assessment, explanation)
            with tab_performance:
                render_performance_tab(metadata)
            with tab_cohort:
                render_cohort_benchmark_tab(current_values)
            with tab_eda:
                render_eda_tab()

        history = st.session_state.get("assessment_history", [])
        if history:
            with st.expander(f"In-Session Assessment History ({len(history)} records)"):
                hist_df = pd.DataFrame(history)
                st.dataframe(hist_df, hide_index=True, use_container_width=True)
                c_dl, c_clr = st.columns(2)
                with c_dl:
                    st.download_button(
                        "Export History (CSV)",
                        data=hist_df.to_csv(index=False).encode("utf-8"),
                        file_name="session_assessment_history.csv",
                        mime="text/csv",
                    )
                with c_clr:
                    if st.button("Clear Session History", key="clear_hist_btn"):
                        st.session_state["assessment_history"] = []
                        st.rerun()

        st.caption(
            "Decision-support prototype trained on the 299-record UCI heart failure "
            "clinical cohort. Outputs are probabilistic and must not replace clinical "
            "judgement."
        )


def html_escape(value: object) -> str:
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


if __name__ == "__main__":
    main()
