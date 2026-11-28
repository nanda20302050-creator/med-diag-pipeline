"""Clinical dataset schema & physiological bounds validation.

Provides strict DataFrame schema enforcement (column presence, nulls,
finiteness, binary flags, and physiological range checks). Uses pandera
when installed and falls back cleanly to an identical built-in validator
when running in minimal offline environments.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

try:
    from .config import load_config
    from .logger import get_logger
except ImportError:
    from config import load_config
    from logger import get_logger

logger = get_logger(__name__)

try:  # optional pandera integration
    import pandera.pandas as pa  # type: ignore

    _HAS_PANDERA = True
except ImportError:
    try:
        import pandera as pa  # type: ignore

        _HAS_PANDERA = True
    except ImportError:
        pa = None
        _HAS_PANDERA = False


@dataclass
class ValidationResult:
    valid: bool
    rows: int
    columns: int
    warnings: list[str]
    errors: list[str]
    engine: str


def validate_clinical_dataframe(
    df: pd.DataFrame,
    require_target: bool = True,
    strict_bounds: bool = False,
) -> ValidationResult:
    """Validate cohort DataFrame against config.yaml clinical schema.

    Raises ValueError when structural requirements (missing columns, nulls,
    non-numeric dtypes, non-finite values, or invalid binary flags) fail.
    Out-of-bound clinical readings are logged as warnings unless
    ``strict_bounds=True``.
    """

    cfg = load_config()
    ordered_features: list[str] = list(cfg["features"]["ordered"])
    binary_features: set[str] = set(cfg["features"]["binary"])
    target_col: str = cfg["project"]["target_column"]
    bounds: dict[str, list[float]] = cfg["clinical_bounds"]

    required_cols = list(ordered_features) + ([target_col] if require_target else [])
    errors: list[str] = []
    warnings: list[str] = []

    if df.empty:
        errors.append("Dataset is empty (0 rows).")

    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        errors.append("Missing required columns: " + ", ".join(missing))

    if errors:
        raise ValueError("; ".join(errors))

    engine = "pandera" if _HAS_PANDERA else "builtin"

    if _HAS_PANDERA and pa is not None:
        column_schemas = {}
        for col in ordered_features:
            if col in binary_features:
                column_schemas[col] = pa.Column(
                    checks=pa.Check.isin([0, 1]),
                    nullable=False,
                    coerce=True,
                )
            else:
                column_schemas[col] = pa.Column(nullable=False, coerce=True)
        if require_target:
            column_schemas[target_col] = pa.Column(
                checks=pa.Check.isin([0, 1]),
                nullable=False,
                coerce=True,
            )
        schema = pa.DataFrameSchema(column_schemas, strict=False)
        schema.validate(df[required_cols], lazy=True)

    # Core structural & physiological checks (always executed for deterministic guarantees)
    for col in required_cols:
        series = df[col]
        if series.isna().any():
            errors.append(f"{col}: contains {int(series.isna().sum())} null value(s).")
            continue

        numeric_series = pd.to_numeric(series, errors="coerce")
        if numeric_series.isna().any():
            errors.append(f"{col}: contains non-numeric value(s).")
            continue

        if not np.isfinite(numeric_series.to_numpy(dtype=float)).all():
            errors.append(f"{col}: contains non-finite (+/-inf) value(s).")
            continue

        if col in binary_features or col == target_col:
            bad_vals = set(numeric_series.unique()) - {0, 1, 0.0, 1.0}
            if bad_vals:
                errors.append(f"{col}: expected binary {{0, 1}}, found {sorted(bad_vals)}.")
            continue

        if col in bounds:
            low, high = bounds[col]
            below = int((numeric_series < low).sum())
            above = int((numeric_series > high).sum())
            if below or above:
                msg = (
                    f"{col}: {below + above} row(s) outside physiological range "
                    f"[{low}, {high}]."
                )
                if strict_bounds:
                    errors.append(msg)
                else:
                    warnings.append(msg)

    if errors:
        for err in errors:
            logger.error("Validation error: %s", err)
        raise ValueError("Clinical data validation failed: " + " | ".join(errors))

    for warn in warnings:
        logger.warning("Validation warning: %s", warn)

    logger.info(
        "Validated %d rows x %d cols cleanly (engine=%s, warnings=%d).",
        df.shape[0],
        len(required_cols),
        engine,
        len(warnings),
    )

    return ValidationResult(
        valid=True,
        rows=int(df.shape[0]),
        columns=len(required_cols),
        warnings=warnings,
        errors=[],
        engine=engine,
    )
