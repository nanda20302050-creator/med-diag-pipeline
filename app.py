"""Heart Health Risk Checker — Clinical Decision-Support Dashboard.

Clean, progressive-disclosure dark-mode interface using Document 4 design
tokens and Document 5 error guards, paired with plain-English clinical labels,
smooth sliders, step buttons, and focused on-demand views.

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
        "help": "Patient's age in years.",
    },
    "sex": {
        "label": "Biological sex",
        "unit": "",
        "kind": "select",
        "min": 0,
        "max": 1,
        "default": 1,
        "help": "Biological sex recorded at intake.",
    },
    "smoking": {
        "label": "Smoker",
        "unit": "",
        "kind": "binary",
        "min": 0,
        "max": 1,
        "default": 0,
        "help": "Does the patient currently smoke?",
    },
    "diabetes": {
        "label": "Diabetes",
        "unit": "",
        "kind": "binary",
        "min": 0,
        "max": 1,
        "default": 0,
        "help": "Has the patient been diagnosed with diabetes?",
    },
    "anaemia": {
        "label": "Low Red Blood Cells (Anaemia)",
        "unit": "",
        "kind": "binary",
        "min": 0,
        "max": 1,
        "default": 0,
        "help": "Low red blood cell count or low hemoglobin.",
    },
    "high_blood_pressure": {
        "label": "High Blood Pressure",
        "unit": "",
        "kind": "binary",
        "min": 0,
        "max": 1,
        "default": 0,
        "help": "Diagnosed high blood pressure (hypertension).",
    },
    "ejection_fraction": {
        "label": "Heart Pumping Strength (Ejection Fraction)",
        "unit": "%",
        "kind": "int",
        "min": int(_CFG["clinical_bounds"]["ejection_fraction"][0]),
        "max": int(_CFG["clinical_bounds"]["ejection_fraction"][1]),
        "default": 38,
        "step": 1,
        "help": "Percentage of blood pumped out with each heartbeat (healthy is usually 55%+).",
    },
    "serum_creatinine": {
        "label": "Kidney Health Marker (Creatinine)",
        "unit": "mg/dL",
        "kind": "float",
        "min": float(_CFG["clinical_bounds"]["serum_creatinine"][0]),
        "max": float(_CFG["clinical_bounds"]["serum_creatinine"][1]),
        "default": 1.1,
        "step": 0.1,
        "help": "Shows how well the kidneys filter waste (healthy is usually 0.6–1.3).",
    },
    "serum_sodium": {
        "label": "Blood Sodium Level",
        "unit": "mEq/L",
        "kind": "int",
        "min": int(_CFG["clinical_bounds"]["serum_sodium"][0]),
        "max": int(_CFG["clinical_bounds"]["serum_sodium"][1]),
        "default": 137,
        "step": 1,
        "help": "Salt balance in the bloodstream (healthy is usually 135–145).",
    },
    "creatinine_phosphokinase": {
        "label": "Heart & Muscle Enzyme (CPK)",
        "unit": "mcg/L",
        "kind": "int",
        "min": int(_CFG["clinical_bounds"]["creatinine_phosphokinase"][0]),
        "max": int(_CFG["clinical_bounds"]["creatinine_phosphokinase"][1]),
        "default": 250,
        "step": 10,
        "help": "Enzyme released into the blood when heart or muscle tissue is stressed.",
    },
    "platelets": {
        "label": "Blood Platelets",
        "unit": "kiloplatelets/mL",
        "kind": "float",
        "min": float(_CFG["clinical_bounds"]["platelets"][0]),
        "max": float(_CFG["clinical_bounds"]["platelets"][1]),
        "default": 262000.0,
        "step": 1000.0,
        "help": "Cells that help blood clot (healthy is usually 150,000–450,000).",
    },
    "time": {
        "label": "Check-up Period",
        "unit": "days",
        "kind": "int",
        "min": int(_CFG["clinical_bounds"]["time"][0]),
        "max": int(_CFG["clinical_bounds"]["time"][1]),
        "default": 115,
        "step": 1,
        "help": "Number of days the patient has been monitored since the initial visit.",
    },
}

DEFAULT_SAMPLE = {field: FIELD_SPECS[field]["default"] for field in FIELD_ORDER}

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

EDA_FIGURES = {
    "Outcome Breakdown (Recovered vs High Risk)": "target_distribution.png",
    "Check-up Days Distribution": "time_distribution.png",
    "Patient Age Distribution": "age_distribution.png",
    "Heart Pumping Strength Distribution": "ejection_fraction_distribution.png",
    "Kidney Marker (Creatinine) Distribution": "serum_creatinine_distribution.png",
    "Which Factors Link Most to Risk": "target_correlations.png",
}

FRIENDLY_FLAG_LABELS = {
    "NORMAL RANGE": "Normal",
    "BELOW NORMAL": "Low — Watch",
    "ELEVATED": "High — Watch",
    "BORDERLINE": "Borderline",
    "CRITICAL LOW": "Critically Low",
    "CRITICAL HIGH": "Critically High",
    "CRITICAL": "Critical",
}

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
  --action-primary: #0EA5E9; /* Primary CTA, active accents */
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
  padding-top: 1.6rem;
  padding-bottom: 2.2rem;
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
  padding: 16px 22px;
  margin-bottom: 18px;
  background: var(--bg-surface);
  border: 1px solid var(--border-subtle);
  border-radius: 8px;
}

.app-title {
  font-size: 1.24rem;
  font-weight: 700;
  letter-spacing: -0.01em;
  color: var(--text-primary);
}

.app-subtitle {
  margin-top: 4px;
  font-size: 0.83rem;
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

.st-key-card-intake,
.st-key-card-panel {
  background: var(--bg-surface);
  border: 1px solid var(--border-subtle) !important;
  border-radius: 8px;
  padding: 18px 20px;
  box-shadow: none;
}

.st-key-card-intake div[data-testid="stVerticalBlock"],
.st-key-card-panel div[data-testid="stVerticalBlock"] {
  border: none !important;
  background: transparent;
}

.card-label {
  font-size: 0.78rem;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--text-primary);
  margin-bottom: 2px;
}

.card-hint {
  font-size: 0.76rem;
  color: var(--text-muted);
  margin-bottom: 12px;
}

.bio-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-top: 2px;
  margin-bottom: -4px;
}

.bio-flag {
  display: inline-block;
  font-family: 'JetBrains Mono', ui-monospace, monospace;
  font-size: 0.68rem;
  font-weight: 600;
  padding: 2px 8px;
  border-radius: 4px;
  border: 1px solid currentColor;
}
.bio-flag.safe { color: var(--status-safe); background: rgba(16, 185, 129, 0.09); }
.bio-flag.warn { color: var(--status-warn); background: rgba(245, 158, 11, 0.10); }
.bio-flag.risk { color: var(--status-risk); background: rgba(239, 68, 68, 0.11); }

/* Buttons — guaranteed high contrast in all states (default, hover, active, focus) */
.stButton > button,
button[data-testid="stBaseButton-secondary"],
div[data-testid="stDownloadButton"] > button {
  width: 100%;
  font-family: 'Inter', sans-serif;
  font-size: 0.82rem;
  font-weight: 600;
  line-height: 1.25;
  white-space: nowrap;
  border-radius: 8px;
  border: 1px solid #2C3A4E !important;
  background-color: #1A232E !important;
  color: #E2E8F0 !important;
  padding: 0.50rem 0.75rem;
  box-shadow: none !important;
  transition: background-color 120ms ease, border-color 120ms ease, color 120ms ease;
}

.stButton > button:hover,
.stButton > button:focus-visible,
button[data-testid="stBaseButton-secondary"]:hover,
button[data-testid="stBaseButton-secondary"]:focus-visible,
div[data-testid="stDownloadButton"] > button:hover,
div[data-testid="stDownloadButton"] > button:focus-visible {
  background-color: #223042 !important;
  border-color: #0EA5E9 !important;
  color: #FFFFFF !important;
}

.stButton > button:active,
button[data-testid="stBaseButton-secondary"]:active,
div[data-testid="stDownloadButton"] > button:active {
  background-color: #15202E !important;
  border-color: #38BDF8 !important;
  color: #FFFFFF !important;
}

.stButton > button p,
button[data-testid="stBaseButton-secondary"] p,
div[data-testid="stDownloadButton"] > button p {
  color: inherit !important;
}

.stButton > button[kind="primary"],
button[data-testid="stBaseButton-primary"] {
  width: 100%;
  font-family: 'Inter', sans-serif;
  font-size: 0.82rem;
  font-weight: 700;
  line-height: 1.25;
  white-space: nowrap;
  border-radius: 8px;
  background-color: #0EA5E9 !important;
  border: 1px solid #0EA5E9 !important;
  color: #061019 !important;
  padding: 0.50rem 0.75rem;
  box-shadow: none !important;
}

.stButton > button[kind="primary"]:hover,
.stButton > button[kind="primary"]:focus-visible,
button[data-testid="stBaseButton-primary"]:hover,
button[data-testid="stBaseButton-primary"]:focus-visible {
  background-color: #38BDF8 !important;
  border-color: #38BDF8 !important;
  color: #061019 !important;
}

.stButton > button[kind="primary"]:active,
button[data-testid="stBaseButton-primary"]:active {
  background-color: #0284C7 !important;
  border-color: #0284C7 !important;
  color: #FFFFFF !important;
}

.stButton > button[kind="primary"] p,
button[data-testid="stBaseButton-primary"] p {
  color: inherit !important;
  font-weight: 700 !important;
}

.stButton > button:disabled,
button[data-testid="stBaseButton-primary"]:disabled {
  background-color: var(--bg-elevated) !important;
  border-color: var(--border-subtle) !important;
  color: var(--text-muted) !important;
  opacity: 0.55;
}

div[data-testid="stSlider"] label p,
div[data-testid="stToggle"] label p,
div[data-testid="stSelectbox"] label p {
  font-size: 0.80rem;
  font-weight: 500;
  color: var(--text-primary);
}

div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
  background-color: var(--bg-elevated) !important;
  border: 1px solid var(--border-subtle) !important;
  border-radius: 8px;
  font-size: 0.84rem;
  color: var(--text-primary) !important;
}

div[data-testid="stSelectbox"] div[data-baseweb="select"] span {
  color: var(--text-primary) !important;
}

/* Verdict card */
.verdict-card {
  background: var(--bg-surface);
  border: 1px solid var(--border-subtle);
  border-radius: 8px;
  padding: 20px 24px;
  margin-bottom: 14px;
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
  letter-spacing: 0.08em;
  border: 1px solid currentColor;
}

.risk-badge.safe { color: var(--status-safe); background: rgba(16, 185, 129, 0.10); }
.risk-badge.warn { color: var(--status-warn); background: rgba(245, 158, 11, 0.10); }
.risk-badge.risk { color: var(--status-risk); background: rgba(239, 68, 68, 0.10); }
.risk-badge.idle { color: var(--text-muted); background: var(--bg-elevated); }

.verdict-probability {
  font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 3.0rem;
  font-weight: 700;
  line-height: 1.05;
  letter-spacing: -0.02em;
  color: var(--text-primary);
  margin: 10px 0 4px;
}

.verdict-probability.idle { color: var(--text-muted); font-size: 2.0rem; }

.verdict-caption {
  font-size: 0.84rem;
  color: var(--text-muted);
  margin-bottom: 14px;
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
  margin-top: 14px;
  padding-top: 12px;
  border-top: 1px solid var(--border-subtle);
}

.verdict-meta-item .k {
  font-size: 0.68rem;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--text-muted);
}

.verdict-meta-item .v {
  font-family: 'JetBrains Mono', ui-monospace, monospace;
  font-size: 0.84rem;
  color: var(--text-primary);
  margin-top: 2px;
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

.alert-danger { color: var(--status-risk); border-color: var(--status-risk); background: rgba(239, 68, 68, 0.08); }
.alert-warn { color: var(--status-warn); border-color: var(--status-warn); background: rgba(245, 158, 11, 0.08); }
.alert-title { font-weight: 700; }
.alert-body { color: var(--text-primary); }

.asset-missing {
  padding: 18px 20px;
  border: 1px dashed var(--border-subtle);
  border-radius: 8px;
  background: var(--bg-elevated);
  color: var(--text-muted);
  font-size: 0.82rem;
  line-height: 1.6;
}
.asset-missing b { color: var(--text-primary); }
.asset-missing code, .alert code {
  font-family: 'JetBrains Mono', ui-monospace, monospace;
  font-size: 0.76rem;
  color: var(--action-primary);
}

div[data-testid="stImage"] img {
  border-radius: 8px;
  border: 1px solid var(--border-subtle);
}

div[data-testid="stCaptionContainer"], div[data-testid="stCaptionContainer"] p {
  color: var(--text-muted);
  font-size: 0.76rem;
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
# Clinical biomarker status helpers
# ---------------------------------------------------------------------------


def classify_biomarker_status(field: str, value: float | int | None) -> tuple[str, str]:
    """Return (internal_status_label, css_class) independent of ML prediction."""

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
            flags[field] = FRIENDLY_FLAG_LABELS.get(label, label)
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
    st.session_state.setdefault("live_what_if", True)
    st.session_state.setdefault("intake_step", "1. Health History")
    st.session_state.setdefault("output_view", "Summary")
    st.session_state.setdefault("accuracy_chart", "Accuracy Table")


def apply_preset(preset: dict) -> None:
    for field, value in preset.items():
        st.session_state[field] = value
    st.session_state["form_issues"] = []
    st.session_state["schema_issue"] = None


def set_intake_step(step_name: str) -> None:
    st.session_state["intake_step"] = step_name


def render_button_nav(
    options: list[str],
    state_key: str,
    columns_per_row: int | None = None,
) -> str:
    """Render high-contrast pill navigation buttons backed by session_state."""

    current = st.session_state.get(state_key, options[0])
    if current not in options:
        current = options[0]
        st.session_state[state_key] = current

    per_row = columns_per_row or len(options)
    for start in range(0, len(options), per_row):
        row_opts = options[start : start + per_row]
        cols = st.columns(len(row_opts), gap="small")
        for col, opt in zip(cols, row_opts):
            is_active = opt == current
            with col:
                if st.button(
                    opt,
                    key=f"nav_{state_key}_{opt}",
                    type="primary" if is_active else "secondary",
                    use_container_width=True,
                ):
                    st.session_state[state_key] = opt
                    st.rerun()

    return st.session_state.get(state_key, options[0])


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
                f"{label}: no value entered. Please provide a value between "
                f"{spec['min']} and {spec['max']} {spec['unit']}".rstrip()
            )
            continue

        try:
            value = float(raw)
        except (TypeError, ValueError):
            issues.append(f"{label}: '{raw}' is not a valid number.")
            continue

        if not math.isfinite(value):
            issues.append(f"{label}: value must be a finite number.")
            continue

        if spec["kind"] in {"binary", "select"}:
            if value not in (0.0, 1.0):
                issues.append(f"{label}: expected 0 or 1, got {value:g}.")
            continue

        if value < spec["min"] or value > spec["max"]:
            unit = f" {spec['unit']}" if spec["unit"] else ""
            issues.append(
                f"{label}: {value:g}{unit} is outside the valid range "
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
        indicator = '<span class="model-dot"></span>Model Ready'
        if metadata.get("calibrated"):
            indicator += " · Calibrated"
    else:
        indicator = '<span class="model-dot offline"></span>Model Not Loaded'

    st.markdown(
        f"""
<div class="app-header">
  <div>
    <div class="app-title">Heart Health Risk Checker</div>
    <div class="app-subtitle">
      Estimates heart-event risk from 12 everyday health &amp; lab measurements
    </div>
  </div>
  <div class="header-right">
    <span class="disclaimer-badge">
      For research &amp; educational support — not a replacement for a doctor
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


def render_slider_field(field: str, show_flag: bool = True) -> None:
    """Smooth slide control with plain-English health range badge."""

    spec = FIELD_SPECS[field]
    unit = f" ({spec['unit']})" if spec["unit"] else ""
    cur_val = st.session_state.get(field, spec["default"])

    if show_flag:
        raw_flag, css_cls = classify_biomarker_status(field, cur_val)
        friendly = FRIENDLY_FLAG_LABELS.get(raw_flag, raw_flag)
        badge_html = (
            f'<span class="bio-flag {css_cls}">{friendly}</span>'
            if friendly
            else ""
        )
    else:
        badge_html = ""

    st.slider(
        f"{spec['label']}{unit}",
        min_value=spec["min"],
        max_value=spec["max"],
        step=spec.get("step", 1),
        key=field,
        help=spec.get("help"),
    )
    if badge_html:
        st.markdown(badge_html, unsafe_allow_html=True)


def render_binary_toggle(field: str) -> None:
    spec = FIELD_SPECS[field]
    st.toggle(spec["label"], key=field, help=spec.get("help"))


def render_sex_select(field: str) -> None:
    spec = FIELD_SPECS[field]
    st.selectbox(
        spec["label"],
        options=[0, 1],
        key=field,
        format_func=lambda value: "Female" if value == 0 else "Male",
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
        f"Run <code>python data/exploratory_analysis.py</code> to create it."
    )
    return False


def render_report_figure(filename: str, caption: str, script: str) -> bool:
    path = REPORTS_DIR / filename
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
        return True
    render_missing_asset(
        f"<b>{filename} has not been generated yet.</b><br>"
        f"Run <code>python {script}</code> to create it."
    )
    return False


def render_verdict(assessment: dict | None, metadata: dict) -> None:
    if assessment is None:
        st.markdown(
            """
<div class="verdict-card">
  <div class="verdict-top">
    <div class="verdict-eyebrow">Risk Assessment Result</div>
    <span class="risk-badge idle">READY TO CHECK</span>
  </div>
  <div class="verdict-probability idle">--.-%</div>
  <div class="verdict-caption">
    Adjust the sliders on the left or pick a sample profile, then click
    <b>Check Patient Risk</b>.
  </div>
  <div class="risk-bar"><div class="risk-fill" style="width:0%;"></div></div>
  <div class="risk-scale">
    <span>0% (Low)</span><span>35% Moderate</span><span>65% High</span><span>100%</span>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )
        return

    probability = assessment["probability"]
    tier, css_class, color = risk_tier(probability)
    percentage = probability * 100

    if probability < MODERATE_RISK_THRESHOLD:
        summary_line = "Low estimated risk — measurements look close to typical healthy ranges."
    elif probability <= HIGH_RISK_THRESHOLD:
        summary_line = "Moderate estimated risk — some values are outside healthy ranges and worth closer review."
    else:
        summary_line = "High estimated risk — multiple readings suggest elevated concern requiring clinical attention."

    youden_t = metadata.get("youden_threshold")
    cutoff_str = f"{youden_t * 100:.1f}%" if youden_t is not None else "50.0%"
    cutoff_call = (
        "Needs Attention"
        if youden_t is not None and probability >= youden_t
        else "Within Typical Range"
    )

    st.markdown(
        f"""
<div class="verdict-card">
  <div class="verdict-top">
    <div class="verdict-eyebrow">Risk Assessment Result</div>
    <span class="risk-badge {css_class}">{tier}</span>
  </div>
  <div class="verdict-probability">{percentage:.1f}%</div>
  <div class="verdict-caption">{summary_line}</div>
  <div class="risk-bar">
    <div class="risk-fill" style="width:{min(max(percentage, 0.0), 100.0):.1f}%; background:{color};"></div>
  </div>
  <div class="risk-scale">
    <span>0% (Low)</span><span>35% Moderate</span><span>65% High</span><span>100%</span>
  </div>
  <div class="verdict-meta">
    <div class="verdict-meta-item">
      <div class="k">Screening Alert</div>
      <div class="v">{cutoff_call} ({cutoff_str})</div>
    </div>
    <div class="verdict-meta-item">
      <div class="k">Risk Level</div>
      <div class="v">{tier}</div>
    </div>
    <div class="verdict-meta-item">
      <div class="k">Updated At</div>
      <div class="v">{assessment["assessed_at"]}</div>
    </div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Focused Right-Column Views (only 1 active at a time)
# ---------------------------------------------------------------------------


def render_risk_summary_view(assessment: dict | None, explanation: dict | None) -> None:
    if assessment is not None and explanation is not None:
        st.plotly_chart(
            build_local_explanation_figure(explanation),
            use_container_width=True,
        )
        st.caption(
            "Red bars show measurements that pushed the risk score higher; "
            "green bars show protective measurements that lowered the risk score."
        )
    else:
        st.info("Run an assessment to see which health factors drove this patient's score.")

    with st.expander("See Overall Most Important Health Factors (All Patients)"):
        if FEATURE_IMPORTANCE_CSV.exists():
            fi_df = pd.read_csv(FEATURE_IMPORTANCE_CSV)
            st.plotly_chart(build_feature_importance_figure(fi_df), use_container_width=True)
        else:
            render_report_figure(
                "feature_importance.png",
                "Overall importance of each health measurement",
                "src/generate_evaluation_plots.py",
            )


def render_compare_patients_view(values: dict) -> None:
    cohort_df = load_cohort_df()
    if cohort_df is None:
        render_missing_asset("Cohort dataset not found in `data/`.")
        return

    friendly_options = {
        "ejection_fraction": "Heart Pumping Strength (%)",
        "serum_creatinine": "Kidney Health Marker (mg/dL)",
        "serum_sodium": "Blood Sodium Level (mEq/L)",
        "age": "Patient Age (years)",
        "time": "Check-up Period (days)",
        "creatinine_phosphokinase": "Heart & Muscle Enzyme (mcg/L)",
        "platelets": "Blood Platelets (kiloplatelets/mL)",
    }

    selected_feat = st.selectbox(
        "Choose a health measurement to compare against 299 past patients",
        options=list(friendly_options.keys()),
        format_func=lambda k: friendly_options[k],
        key="cohort_bench_feature",
    )
    patient_val = float(values.get(selected_feat, FIELD_SPECS[selected_feat]["default"]))

    st.plotly_chart(
        build_cohort_benchmark_figure(cohort_df, selected_feat, patient_val),
        use_container_width=True,
    )

    surv_med = float(cohort_df[cohort_df["DEATH_EVENT"] == 0][selected_feat].median())
    dec_med = float(cohort_df[cohort_df["DEATH_EVENT"] == 1][selected_feat].median())
    m1, m2, m3 = st.columns(3)
    m1.metric("This Patient", f"{patient_val:g}")
    m2.metric("Typical Recovered Patient", f"{surv_med:g}")
    m3.metric("Typical Higher-Risk Patient", f"{dec_med:g}")


def render_model_accuracy_view(metadata: dict) -> None:
    chart_choice = render_button_nav(
        options=[
            "Accuracy Table",
            "Separation (ROC)",
            "Alert Precision",
            "Reliability Check",
            "Confusion Matrix",
            "Sample Size Curve",
        ],
        state_key="accuracy_chart",
        columns_per_row=3,
    )
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    if chart_choice == "Accuracy Table":
        if MODEL_COMPARISON_CSV.exists():
            df = pd.read_csv(MODEL_COMPARISON_CSV).rename(
                columns={
                    "model_name": "Method",
                    "accuracy": "Overall Accuracy",
                    "precision": "Alert Accuracy",
                    "recall": "High-Risk Detection",
                    "f1_score": "Balance Score (F1)",
                    "roc_auc": "Risk Separation (AUC)",
                }
            )
            st.dataframe(df, hide_index=True, use_container_width=True)
            st.caption(
                "Four models were tested on unseen patients. The winning model prioritizes catching high-risk patients reliably."
            )
        else:
            render_missing_asset("Run `python src/create_model_report.py` to generate model comparison metrics.")
        return

    try:
        X_train, X_test, y_train, y_test, fitted = load_held_out_diagnostics()
        selected_name = metadata.get("selected_architecture", "RandomForest")
        if selected_name not in fitted:
            selected_name = "RandomForest"
        sel_pipe = fitted[selected_name]
        y_pred = sel_pipe.predict(X_test)
        y_proba_raw = sel_pipe.predict_proba(X_test)[:, 1]

        if chart_choice == "Separation (ROC)":
            st.plotly_chart(build_roc_plotly(y_test, y_proba_raw, selected_name), use_container_width=True)
            st.caption("Closer to the top-left corner means better separation between low-risk and high-risk patients.")
        elif chart_choice == "Alert Precision":
            st.plotly_chart(build_pr_plotly(y_test, y_proba_raw, selected_name), use_container_width=True)
            st.caption("Shows how reliable high-risk alerts stay as we try to catch more at-risk patients.")
        elif chart_choice == "Reliability Check":
            from src.calibration import build_calibrated_pipeline

            cal_pipe = build_calibrated_pipeline(sel_pipe, X_train, y_train)
            y_proba_cal = cal_pipe.predict_proba(X_test)[:, 1]
            st.plotly_chart(build_calibration_plotly(y_test, y_proba_raw, y_proba_cal), use_container_width=True)
            st.caption("Closer to the dotted diagonal line means a predicted '40% risk' genuinely corresponds to ~40% observed rate.")
        elif chart_choice == "Confusion Matrix":
            st.plotly_chart(build_confusion_plotly(y_test, y_pred), use_container_width=True)
            st.caption("Counts of correct vs missed predictions on the 60 held-out test patients.")
        elif chart_choice == "Sample Size Curve":
            st.plotly_chart(build_learning_curve_plotly(sel_pipe, X_train, y_train), use_container_width=True)
            st.caption("Shows how model accuracy stabilizes as more patient records are used for training.")
    except Exception as exc:
        st.warning(f"Could not render interactive chart: {exc}")


def render_data_explorer_view() -> None:
    choice = st.selectbox(
        "Pick a patient cohort chart to view",
        options=list(EDA_FIGURES.keys()),
        key="eda_chart_select",
    )
    render_figure(EDA_FIGURES[choice], choice)


def render_history_view() -> None:
    history = st.session_state.get("assessment_history", [])
    if not history:
        st.info("No saved checks yet. Click **Check Patient Risk** to log an assessment here.")
        return

    hist_df = pd.DataFrame(history)
    st.dataframe(hist_df, hide_index=True, use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "Download History (CSV)",
            data=hist_df.to_csv(index=False).encode("utf-8"),
            file_name="heart_risk_history.csv",
            mime="text/csv",
        )
    with c2:
        if st.button("Clear History", key="clear_hist_btn"):
            st.session_state["assessment_history"] = []
            st.rerun()


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="Heart Health Risk Checker",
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

    # ------------------------------------------------------------ LEFT: Guided Intake
    with left_col:
        with st.container(border=True, key="card-intake"):
            card_heading("Patient Information", "Choose a quick preset or walk through the 3 steps.")

            # Quick presets (crisp single-line labels)
            b1, b2, b3 = st.columns(3, gap="small")
            with b1:
                st.button("Healthy", on_click=apply_preset, args=(LOW_RISK_SAMPLE,), help="Load a low-risk example patient")
            with b2:
                st.button("High-Risk", on_click=apply_preset, args=(HIGH_RISK_SAMPLE,), help="Load a high-risk example patient")
            with b3:
                st.button("Reset", on_click=apply_preset, args=(DEFAULT_SAMPLE,), help="Reset to cohort median defaults")

            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

            # Step switcher buttons
            step_options = ["1. History", "2. Labs", "3. Days"]
            step_map = {
                "1. History": "1. Health History",
                "2. Labs": "2. Lab Results",
                "3. Days": "3. Check-up Days",
            }
            reverse_map = {v: k for k, v in step_map.items()}
            st.session_state.setdefault("intake_step_short", reverse_map.get(st.session_state.get("intake_step"), "1. History"))
            if st.session_state.get("intake_step") in reverse_map:
                st.session_state["intake_step_short"] = reverse_map[st.session_state["intake_step"]]

            selected_short = render_button_nav(step_options, state_key="intake_step_short", columns_per_row=3)
            selected_step = step_map[selected_short]
            st.session_state["intake_step"] = selected_step

            st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

            if selected_step == "1. Health History":
                render_slider_field("age", show_flag=True)
                render_sex_select("sex")
                c_a, c_b = st.columns(2)
                with c_a:
                    render_binary_toggle("smoking")
                    render_binary_toggle("anaemia")
                with c_b:
                    render_binary_toggle("diabetes")
                    render_binary_toggle("high_blood_pressure")

                st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
                st.button(
                    "Next: Lab Results →",
                    on_click=set_intake_step,
                    args=("2. Lab Results",),
                )

            elif selected_step == "2. Lab Results":
                render_slider_field("ejection_fraction", show_flag=True)
                render_slider_field("serum_creatinine", show_flag=True)
                render_slider_field("serum_sodium", show_flag=True)
                render_slider_field("creatinine_phosphokinase", show_flag=True)
                render_slider_field("platelets", show_flag=True)

                nav1, nav2 = st.columns(2, gap="small")
                with nav1:
                    st.button("← Back", on_click=set_intake_step, args=("1. Health History",))
                with nav2:
                    st.button("Next: Check-up →", on_click=set_intake_step, args=("3. Check-up Days",))

            else:
                render_slider_field("time", show_flag=False)
                st.toggle(
                    "Live Auto-Update (refresh risk immediately as sliders move)",
                    key="live_what_if",
                    help="Turn off if you prefer clicking the button manually.",
                )
                st.button("← Back to Lab Results", on_click=set_intake_step, args=("2. Lab Results",))

            st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

            run_clicked = st.button(
                "Check Patient Risk",
                type="primary",
                disabled=pipeline is None,
            )

        if pipeline is None:
            render_alert(
                "danger",
                "Model file missing",
                "Run <code>python src/save_model.py</code> from the project root to build the model."
                + (
                    f"<br><span>Details: {html_escape(load_error)}</span>"
                    if load_error and load_error != "artifact-missing"
                    else ""
                ),
            )

    # ------------------------------------------------------------ Scoring logic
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

                if run_clicked:
                    tier_name, _, _ = risk_tier(probability)
                    history = st.session_state["assessment_history"]
                    history.insert(
                        0,
                        {
                            "Time": assessment["assessed_at"],
                            "Risk Level": tier_name,
                            "Risk (%)": round(probability * 100.0, 1),
                            "Age": current_values["age"],
                            "Heart Pump (%)": current_values["ejection_fraction"],
                            "Kidney (mg/dL)": current_values["serum_creatinine"],
                            "Sodium (mEq/L)": current_values["serum_sodium"],
                            "Days": current_values["time"],
                        },
                    )
                    st.session_state["assessment_history"] = history[:25]

    # ------------------------------------------------------------ RIGHT: Focused Result + View Switcher
    with right_col:
        if st.session_state["form_issues"]:
            fields = "<br>".join(f"• {html_escape(issue)}" for issue in st.session_state["form_issues"])
            render_alert("warn", "Please check the highlighted values", fields)

        schema_issue = st.session_state.get("schema_issue")
        if schema_issue:
            expected = ", ".join(schema_issue.get("expected") or []) or "unknown"
            received = ", ".join(schema_issue.get("received") or []) or "unknown"
            render_alert(
                "danger",
                "Input format mismatch",
                f"Expected: <code>{html_escape(expected)}</code><br>"
                f"Received: <code>{html_escape(received)}</code>",
            )

        assessment = st.session_state["assessment"]
        explanation = st.session_state.get("explanation")
        render_verdict(assessment, metadata)

        if assessment is not None:
            pdf_bytes = generate_patient_pdf_bytes(
                assessment=assessment,
                explanation=explanation,
                biomarker_flags=compute_all_biomarker_flags(assessment["inputs"]),
            )
            st.download_button(
                label="Download Patient Summary Report (PDF)",
                data=pdf_bytes,
                file_name=f"heart_risk_summary_{assessment['assessed_at'].replace(':', '')}.pdf",
                mime="application/pdf",
            )

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

        with st.container(border=True, key="card-panel"):
            view_options = [
                "Summary",
                "Compare",
                "Accuracy",
                "Charts",
                "History",
            ]
            active_view = render_button_nav(
                view_options,
                state_key="output_view",
                columns_per_row=5,
            )

            st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

            if active_view == "Summary":
                render_risk_summary_view(assessment, explanation)
            elif active_view == "Compare":
                render_compare_patients_view(current_values)
            elif active_view == "Accuracy":
                render_model_accuracy_view(metadata)
            elif active_view == "Charts":
                render_data_explorer_view()
            else:
                render_history_view()

        st.caption(
            "Prototype trained on 299 heart failure patient records. "
            "Predictions estimate statistical risk and should always be reviewed by a qualified clinician."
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
