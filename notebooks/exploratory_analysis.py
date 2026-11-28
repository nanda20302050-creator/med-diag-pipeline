"""Notebook-style exploratory walkthrough for the clinical dataset.

A concise, cell-per-step companion to ``data/exploratory_analysis.py``. The
canonical figure generator lives in ``data/exploratory_analysis.py``; this
script imports it by path (so it works from any working directory) and walks
through the first inspection steps interactively.

    python notebooks/exploratory_analysis.py
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_eda_module():
    """Import reports/data EDA module without relying on the working directory."""

    module_path = PROJECT_ROOT / "data" / "exploratory_analysis.py"
    spec = importlib.util.spec_from_file_location("clinical_eda", module_path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise ImportError(f"Unable to load EDA module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


eda = _load_eda_module()

# Cell 1 — load the cohort
df = eda.load_dataset()
print("Dataset shape:", df.shape)
print("\nColumns:", df.columns.tolist())

# Cell 2 — eyeball the raw records
print("\nFirst five records:")
print(df.head().to_string(index=False))

# Cell 3 — clinical summary statistics
print("\nDescriptive statistics:")
print(df.describe().round(2).to_string())

# Cell 4 — class balance and missingness
print("\nMissing values per column:")
print(df.isnull().sum().to_string())

print("\nMortality outcome balance:")
print(df["DEATH_EVENT"].value_counts(normalize=True).mul(100).round(2).to_string())

# Cell 5 — headline figures (written to reports/figures/)
eda.configure_plot_style()
eda.plot_target_distribution(df)
eda.plot_correlation_matrix(df)

print("\nNotebook walkthrough complete.")
