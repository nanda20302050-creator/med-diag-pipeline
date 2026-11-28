# Medical Clinical Diagnostic Pipeline

A local-first, reproducible heart failure mortality risk engine: a leakage-aware
scikit-learn pipeline benchmarked across three classical tabular classifiers and
served through a Streamlit clinical decision-support dashboard.

Everything runs offline on a local CPU. No external APIs, no database servers,
no cloud dependencies.

---

## Clinical disclaimer

This is a **decision-support prototype for research and education only**. It is
not a medical device, has not been clinically validated, and must never be used
for standalone clinical diagnosis or patient management. Predictions are
probabilistic and must be interpreted by a qualified clinician alongside the full
clinical picture.

---

## Dataset

`data/Heart_failure_clinical_records_dataset.csv` — 299 patient records, 12
clinical predictors, and a binary mortality target.

| Column | Type | Clinical meaning | Bound enforced in UI | Default |
| :--- | :--- | :--- | :--- | ---: |
| `age` | float | Age (years) | 18.0 – 105.0 | 60.0 |
| `anaemia` | int | Decrease in red blood cells | {0, 1} | 0 |
| `creatinine_phosphokinase` | int | CPK enzyme level (mcg/L) | 10 – 8000 | 250 |
| `diabetes` | int | Diagnosed diabetes | {0, 1} | 0 |
| `ejection_fraction` | int | Blood leaving the heart per contraction (%) | 10 – 85 | 38 |
| `high_blood_pressure` | int | Diagnosed hypertension | {0, 1} | 0 |
| `platelets` | float | Platelets (kiloplatelets/mL) | 20000.0 – 900000.0 | 262000.0 |
| `serum_creatinine` | float | Serum creatinine (mg/dL) | 0.3 – 12.0 | 1.1 |
| `serum_sodium` | int | Serum sodium (mEq/L) | 110 – 155 | 137 |
| `sex` | int | Biological sex (0 = female, 1 = male) | {0, 1} | 1 |
| `smoking` | int | Current smoker | {0, 1} | 0 |
| `time` | int | Follow-up period (days) | 1 – 300 | 115 |
| `DEATH_EVENT` | int | **Target** — death during follow-up | — | — |

---

## Architecture

```text
Raw clinical CSV
     |
     v
Exploratory data analysis            -> reports/figures/*.png (13 figures)
     |
     v
Stratified 80/20 split (seed 42, stratified on DEATH_EVENT)
     |
     v
Leakage-free ColumnTransformer inside a Pipeline
     |-- numeric biomarkers  -> StandardScaler
     |-- binary clinical flags -> passthrough
     |
     v
Three benchmark architectures (identical split, class-imbalance aware)
     |-- Logistic Regression  (class_weight="balanced")
     |-- Random Forest        (class_weight="balanced_subsample")
     |-- XGBoost              (scale_pos_weight from training labels)
     |
     v
Held-out evaluation  -> reports/model_comparison.csv
     |
     v
Winner by ROC-AUC -> refit on full cohort -> models/heart_failure_pipeline.joblib
     |
     v
Streamlit dashboard (app.py) -> live mortality probability
```

Scaling lives **inside** the serialized pipeline. `app.py` never scales features
manually, so there is zero train-serve skew.

### Repository layout

```text
medical-clinical-diagnostic-pipeline/
├── .gitignore
├── LICENSE
├── README.md
├── app.py
├── requirements.txt
├── data/
│   ├── Heart_failure_clinical_records_dataset.csv
│   └── exploratory_analysis.py
├── models/
│   ├── .gitkeep
│   └── heart_failure_pipeline.joblib
├── notebooks/
│   └── exploratory_analysis.py
├── reports/
│   ├── confusion_matrix.png
│   ├── feature_importance.csv
│   ├── feature_importance.png
│   ├── model_comparison.csv
│   ├── roc_curve.png
│   ├── figures/            (13 clinical PNGs + .gitkeep)
│   └── metrics/            (.gitkeep)
└── src/
    ├── create_model_report.py
    ├── evaluate_model.py
    ├── generate_evaluation_plots.py
    ├── preprocessing.py
    ├── save_model.py
    ├── time_feature_analysis.py
    ├── train_logistic.py
    ├── train_random_forest.py
    └── train_xgboost.py
```

All paths are resolved with `pathlib.Path(__file__).resolve().parent`, so every
script runs from the project root or from inside its own directory.

---

## Installation

Requires Python 3.10+ (verified on 3.14 with scikit-learn 1.9 and pandas 3.0).

```bash
cd medical-clinical-diagnostic-pipeline
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

The stack is pinned: `scikit-learn`, `xgboost`, `joblib`, `scipy`, `pandas`, `numpy`,
`PyYAML`, `matplotlib`, `seaborn`, `plotly`, `streamlit`.

---

## Execution order

Run these in sequence from the project root. Each step is independent of the
dashboard, and every step is deterministic (seed `42`).

```bash
# 1. Exploratory data analysis -> reports/figures/ (13 figures)
python data/exploratory_analysis.py

# 2. Optional notebook-style walkthrough of the same cohort
python notebooks/exploratory_analysis.py

# 3. Split summary / preprocessing contract smoke check
python src/preprocessing.py

# 4. Temporal leakage ablation: with vs without the `time` follow-up column
python src/time_feature_analysis.py

# 5. Individual benchmarks (each prints held-out metrics)
python src/train_logistic.py
python src/train_random_forest.py
python src/train_xgboost.py

# 6. Benchmark report tables
python src/create_model_report.py     # model_comparison.csv + feature_importance.csv

# 7. Evaluation figures
python src/generate_evaluation_plots.py  # confusion_matrix.png, roc_curve.png, feature_importance.png

# 8. Select winner by ROC-AUC, calibrate probabilities, and serialize pipeline
python src/save_model.py              # models/heart_failure_pipeline.joblib + model_metadata.json

# Or execute the entire pipeline end-to-end in one command (add --tune for RandomizedSearchCV):
python run_pipeline.py --tune

# Run the automated test suite:
python -m unittest discover -s tests -v

# 9. Launch the clinical dashboard
python -m streamlit run app.py        # http://localhost:8501
```

Run steps 1, 6, 7 and 8 before launching the dashboard. `app.py` degrades
gracefully if an artifact or report is missing, but the tabs and inference need
those files to be present.

---

## Model benchmark (held-out test set, 80/20 stratified, seed 42)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| LogisticRegression | 0.8000 | 0.7333 | 0.5789 | 0.6471 | 0.8575 |
| **RandomForest** (selected) | **0.8333** | **0.8000** | **0.6316** | **0.7059** | **0.9012** |
| XGBoost | 0.8333 | 0.8000 | 0.6316 | 0.7059 | 0.8408 |

Selection prioritizes **ROC-AUC** and **recall (sensitivity)** over raw accuracy,
because missing a high-risk patient is costlier than a false alarm. The winning
architecture is refit on the full 299-record cohort before serialization; the
metrics above remain the honest held-out estimate for that architecture.

Top normalized risk drivers from the selected forest: `time` (0.429),
`serum_creatinine` (0.180), `ejection_fraction` (0.153),
`creatinine_phosphokinase` (0.055), `serum_sodium` (0.052).

---

## Temporal leakage diagnostics

`time` is the follow-up period, recorded *after* clinical presentation. Training
with it improves every metric, which is exactly the leakage signature:

| Model | ROC-AUC with `time` | ROC-AUC without | Δ ROC-AUC | Δ Recall |
| :--- | ---: | ---: | ---: | ---: |
| LogisticRegression | 0.8575 | 0.7407 | +0.1168 | +0.0526 |
| RandomForest | 0.9012 | 0.7856 | +0.1156 | +0.0527 |

Part of that gain reflects outcome horizon rather than baseline physiology, and
it does not transfer to a prospective intake setting where the follow-up period is
not yet known at scoring time. Use the without-`time` metrics as the honest
generalization estimate for intake-time scoring. The ablation stays visible via
`python src/time_feature_analysis.py`.

---

## Dashboard

`app.py` implements a clinical dark-mode precision dashboard (wide layout, 40/60
grid):

- **Left — patient intake:** three cards (demographics & history, cardiac & blood
  biomarkers, follow-up context) with hard physiological bounds on every field,
  plus `Load Low-Risk Sample` / `Load High-Risk Sample` presets and a full-width
  `Run Diagnostic Assessment` button.
- **Right — diagnostic output:** risk verdict card (tier badge, monospace
  probability, risk bar) and three transparency tabs: `Key Risk Drivers`,
  `Model Performance`, `Clinical Dataset EDA`.

Risk tiers: `LOW RISK` < 35%, `MODERATE RISK` 35–65%, `HIGH RISK` > 65%.

Failure handling: a missing or corrupted model disables inference and names the
fix (`python src/save_model.py`); empty or out-of-bound inputs block inference
with an inline amber warning naming the field; missing report assets render a
muted card naming the generating script; feature-schema drift is caught and
reported as expected-versus-received columns instead of a traceback.

Fonts: the UI prefers locally installed `Inter` and `JetBrains Mono` and falls
back to system sans-serif and monospace faces. No web fonts are fetched — the app
makes zero network calls.

---

## License

See [LICENSE](LICENSE).
