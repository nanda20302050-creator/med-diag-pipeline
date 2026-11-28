"""Temporal leakage diagnostics for the ``time`` follow-up feature.

``time`` records the follow-up period in days, i.e. how long a patient was
observed before the study closed or the outcome occurred. In the public dataset
it is collected *after* the clinical presentation, so including it measures
something closer to "how long until the outcome" than "how sick is this patient
now". This script quantifies that behaviour by training identical pipelines with
and without the column and reporting ROC-AUC and Recall deltas.

Run:
    python src/time_feature_analysis.py
"""

from __future__ import annotations

try:  # package-style import (python -m src.time_feature_analysis)
    from .evaluate_model import evaluate_pipeline
    from .preprocessing import load_and_split_data
    from .train_logistic import train_model as train_logistic_model
    from .train_random_forest import train_model as train_random_forest_model
except ImportError:  # direct script execution (python src/time_feature_analysis.py)
    from evaluate_model import evaluate_pipeline
    from preprocessing import load_and_split_data
    from train_logistic import train_model as train_logistic_model
    from train_random_forest import train_model as train_random_forest_model

METRIC_ORDER = ("roc_auc", "recall", "f1_score", "accuracy")
METRIC_LABELS = {
    "roc_auc": "ROC-AUC",
    "recall": "Recall/Sensitivity",
    "f1_score": "F1-Score",
    "accuracy": "Accuracy",
}

MODELS = (
    ("LogisticRegression", train_logistic_model),
    ("RandomForest", train_random_forest_model),
)


def _run_ablation(model_name: str, trainer, drop_time: bool) -> dict:
    """Train one pipeline variant on the held-out split and return its metrics."""

    X_train, X_test, y_train, y_test, feature_names = load_and_split_data(
        drop_time=drop_time
    )
    pipeline = trainer(X_train, y_train)
    metrics = evaluate_pipeline(pipeline, X_test, y_test, model_name)
    metrics["feature_count"] = len(feature_names)
    return metrics


def main() -> None:
    bar = "=" * 72
    print(bar)
    print("TEMPORAL LEAKAGE ANALYSIS — FOLLOW-UP `time` FEATURE ABLATION")
    print(bar)

    report: dict[str, dict[str, dict]] = {}

    for model_name, trainer in MODELS:
        with_time = _run_ablation(model_name, trainer, drop_time=False)
        without_time = _run_ablation(model_name, trainer, drop_time=True)
        report[model_name] = {"with_time": with_time, "without_time": without_time}

        print(f"\n{model_name}")
        print("-" * 72)
        print(f"{'Metric':<20}{'With time':>14}{'Without time':>16}{'Delta':>12}")
        print("-" * 72)
        for metric in METRIC_ORDER:
            delta = with_time[metric] - without_time[metric]
            print(
                f"{METRIC_LABELS[metric]:<20}"
                f"{with_time[metric]:>14.4f}"
                f"{without_time[metric]:>16.4f}"
                f"{delta:>+12.4f}"
            )
        print(f"{'Features':<20}{with_time['feature_count']:>14}{without_time['feature_count']:>16}")

    print(f"\n{bar}")
    print("INTERPRETATION")
    print(bar)

    for model_name, variants in report.items():
        auc_delta = variants["with_time"]["roc_auc"] - variants["without_time"]["roc_auc"]
        recall_delta = variants["with_time"]["recall"] - variants["without_time"]["recall"]
        print(
            f"{model_name:<20} ROC-AUC {auc_delta:+.4f} | Recall {recall_delta:+.4f} "
            "when the follow-up column is included"
        )

    print(
        "\n`time` is measured after clinical presentation, so part of the gain it\n"
        "produces reflects outcome horizon rather than baseline physiology. Those\n"
        "gains do not transfer to a prospective intake setting, where the follow-up\n"
        "period is not yet known at scoring time. Use the without-time metrics as\n"
        "the honest generalization estimate for the intake workflow."
    )


if __name__ == "__main__":
    main()
