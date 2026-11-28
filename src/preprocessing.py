"""Leakage-aware data loading and preprocessing contracts.

Document 3, §4 contract surface:

    load_and_split_data(csv_path, drop_time=False)
        -> (X_train, X_test, y_train, y_test, feature_names)
    build_preprocessor(numeric_features, binary_features)
        -> unfitted sklearn ColumnTransformer

Every transformation lives inside this preprocessor so the final estimator can
be serialized as one end-to-end Pipeline (zero train-serve skew).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

try:
    from .config import load_config
    from .logger import get_logger
    from .validation import validate_clinical_dataframe
except ImportError:
    from config import load_config
    from logger import get_logger
    from validation import validate_clinical_dataframe

logger = get_logger(__name__)
_CFG = load_config()

# ---------------------------------------------------------------------------
# Locked constants (Document 2, §4 — sourced from config.yaml)
# ---------------------------------------------------------------------------

RANDOM_STATE = int(_CFG["project"]["random_state"])
TEST_SIZE = float(_CFG["project"]["test_size"])
TARGET_COLUMN = str(_CFG["project"]["target_column"])

# Exact clinical schema order (Document 3, §2).
FEATURE_COLUMNS = list(_CFG["features"]["ordered"])
NUMERIC_FEATURES = list(_CFG["features"]["numeric"])
BINARY_FEATURES = list(_CFG["features"]["binary"])

# Relative-path safety: resolve from this file, never the working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV_PATH = PROJECT_ROOT / _CFG["project"]["dataset_relative_path"]


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------


def resolve_dataset_path(csv_path: str | Path | None = None) -> Path:
    """Resolve an explicit dataset path or fall back to the project dataset."""

    return Path(csv_path) if csv_path is not None else DEFAULT_CSV_PATH


def load_dataframe(csv_path: str | Path | None = None) -> pd.DataFrame:
    """Load the clinical CSV and validate the required column contract."""

    path = resolve_dataset_path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Clinical dataset not found at {path}. "
            "Expected data/Heart_failure_clinical_records_dataset.csv."
        )

    df = pd.read_csv(path)
    validate_clinical_dataframe(df, require_target=True, strict_bounds=False)
    logger.info("Loaded dataset from %s (%d rows, %d cols)", path, df.shape[0], df.shape[1])
    return df


def split_feature_groups(
    feature_names: list[str] | pd.Index,
) -> tuple[list[str], list[str]]:
    """Split an arbitrary feature subset into numeric and binary groups.

    Preserving the caller's column order keeps ``time`` ablation runs working
    without duplicating the schema in every training script.
    """

    columns = list(feature_names)
    numeric = [column for column in columns if column in NUMERIC_FEATURES]
    binary = [column for column in columns if column in BINARY_FEATURES]
    return numeric, binary


# ---------------------------------------------------------------------------
# Contracted functions
# ---------------------------------------------------------------------------


def load_and_split_data(
    csv_path: str | Path | None = None,
    drop_time: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, list[str]]:
    """Load the cohort and produce a stratified 80/20 train/test split.

    Parameters
    ----------
    csv_path:
        Optional explicit CSV path; defaults to the project dataset.
    drop_time:
        When True, the follow-up ``time`` column is excluded from the feature
        matrix. Used by the temporal leakage ablation study.

    Returns
    -------
    (X_train, X_test, y_train, y_test, feature_names)
    """

    df = load_dataframe(csv_path)

    feature_names = [
        column
        for column in FEATURE_COLUMNS
        if not (drop_time and column == "time")
    ]

    X = df[feature_names].copy()
    y = df[TARGET_COLUMN].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    return X_train, X_test, y_train, y_test, feature_names


def build_preprocessor(
    numeric_features: list[str],
    binary_features: list[str],
) -> ColumnTransformer:
    """Build the unfitted leakage-safe preprocessing transformer.

    Continuous biomarkers are standardized; binary clinical flags pass through
    untouched. Fitting happens only inside a Pipeline, on training data.
    """

    numeric_features = list(numeric_features)
    binary_features = list(binary_features)

    transformers: list[tuple[str, object, list[str]]] = []
    if numeric_features:
        transformers.append(("numeric", StandardScaler(), numeric_features))
    if binary_features:
        transformers.append(("binary", "passthrough", binary_features))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def main() -> None:
    """Print the split summary used by the verification gate."""

    X_train, X_test, y_train, y_test, feature_names = load_and_split_data()

    bar = "=" * 66
    print(bar)
    print("PREPROCESSING — STRATIFIED TRAIN/TEST SPLIT")
    print(bar)
    print(f"Features            : {len(feature_names)}")
    print(f"Feature order       : {', '.join(feature_names)}")
    print(f"Training samples    : {X_train.shape[0]}")
    print(f"Test samples        : {X_test.shape[0]}")
    print(f"Random state        : {RANDOM_STATE} (stratified on {TARGET_COLUMN})")

    print(f"\nMortality rate — train : {y_train.mean():.4f}")
    print(f"Mortality rate — test  : {y_test.mean():.4f}")

    numeric, binary = split_feature_groups(feature_names)
    preprocessor = build_preprocessor(numeric, binary)
    print(f"\nNumeric features (StandardScaler) : {len(numeric)}")
    print(f"Binary features  (passthrough)    : {len(binary)}")
    print(f"Transformer steps                 : {[name for name, _, _ in preprocessor.transformers]}")


if __name__ == "__main__":
    main()
