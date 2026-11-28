"""Automated exploratory data analysis for the heart failure clinical dataset.

Generates all 13 deterministic clinical figures required by the repository
contract (Document 2, §3) inside ``reports/figures/``:

    age_boxplot.png                        correlation_matrix.png
    age_distribution.png                   creatinine_phosphokinase_distribution.png
    correlation.png                        death_event.png
    ejection_fraction_distribution.png     platelets_distribution.png
    serum_creatinine_distribution.png      serum_sodium_distribution.png
    target_correlations.png                target_distribution.png
    time_distribution.png

Every path is resolved from this file's location, so the script runs correctly
from the project root or from inside ``data/``:

    python data/exploratory_analysis.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Paths (relative-path safety — Document 2, §4)
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
DEFAULT_CSV_PATH = DATA_DIR / "Heart_failure_clinical_records_dataset.csv"

TARGET_COLUMN = "DEATH_EVENT"

# ---------------------------------------------------------------------------
# Clinical dark-mode palette (Document 4 tokens reused for every report figure)
# ---------------------------------------------------------------------------

BG_BASE = "#0B0F14"
BG_SURFACE = "#131A22"
BORDER_SUBTLE = "#243040"
TEXT_PRIMARY = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
ACTION_PRIMARY = "#0EA5E9"
STATUS_SAFE = "#10B981"
STATUS_WARN = "#F59E0B"
STATUS_RISK = "#EF4444"

CLASS_COLORS = [STATUS_SAFE, STATUS_RISK]


def configure_plot_style() -> None:
    """Apply the flat, dark clinical style used by every exported figure."""

    plt.rcParams.update(
        {
            "figure.facecolor": BG_BASE,
            "figure.edgecolor": BG_BASE,
            "savefig.facecolor": BG_BASE,
            "savefig.edgecolor": BG_BASE,
            "axes.facecolor": BG_SURFACE,
            "axes.edgecolor": BORDER_SUBTLE,
            "axes.labelcolor": TEXT_MUTED,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": BORDER_SUBTLE,
            "grid.linewidth": 0.6,
            "grid.alpha": 0.8,
            "text.color": TEXT_PRIMARY,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.facecolor": BG_SURFACE,
            "legend.edgecolor": BORDER_SUBTLE,
            "legend.labelcolor": TEXT_PRIMARY,
            "font.family": "DejaVu Sans",
            "figure.dpi": 110,
        }
    )
    for spine in ("top", "right"):
        plt.rcParams[f"axes.spines.{spine}"] = False


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------


def load_dataset(csv_path: str | Path | None = None) -> pd.DataFrame:
    """Load the clinical dataset from an explicit or default project path."""

    path = Path(csv_path) if csv_path is not None else DEFAULT_CSV_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Clinical dataset not found at {path}. "
            "Place Heart_failure_clinical_records_dataset.csv in data/."
        )
    return pd.read_csv(path)


# ---------------------------------------------------------------------------
# Console inspection
# ---------------------------------------------------------------------------


def inspect_dataset(df: pd.DataFrame) -> None:
    """Print the clinical data-quality summary consumed by the ML engineer."""

    bar = "=" * 66
    print(bar)
    print("MEDICAL CLINICAL DIAGNOSTIC PIPELINE — DATASET INSPECTION")
    print(bar)

    print(f"\n1. DATASET SHAPE\n{'-' * 66}")
    print(f"Rows    : {df.shape[0]}")
    print(f"Columns : {df.shape[1]}")

    print(f"\n2. COLUMN NAMES\n{'-' * 66}")
    for column in df.columns:
        print(f"- {column}")

    print(f"\n3. DATA TYPES\n{'-' * 66}")
    print(df.dtypes.to_string())

    print(f"\n4. DESCRIPTIVE STATISTICS\n{'-' * 66}")
    print(df.describe().round(2).to_string())

    print(f"\n5. MISSING VALUES\n{'-' * 66}")
    missing = df.isnull().sum()
    print(missing.to_string())
    print(f"\nTotal missing values: {int(missing.sum())}")

    print(f"\n6. DUPLICATE ROWS\n{'-' * 66}")
    print(f"Number of duplicate rows: {int(df.duplicated().sum())}")

    print(f"\n7. TARGET DISTRIBUTION ({TARGET_COLUMN})\n{'-' * 66}")
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    percentages = (
        df[TARGET_COLUMN].value_counts(normalize=True).sort_index().mul(100).round(2)
    )
    for value in counts.index:
        label = "Deceased" if value == 1 else "Survived"
        print(
            f"{value} ({label:<9}): {counts[value]:>3} patients  "
            f"({percentages[value]:>5.2f}%)"
        )

    print("\n8. FIRST FIVE ROWS")
    print("-" * 66)
    print(df.head().to_string(index=False))


# ---------------------------------------------------------------------------
# Figure helpers
# ---------------------------------------------------------------------------


def save_figure(fig: plt.Figure, filename: str) -> Path:
    """Persist one figure into reports/figures/ and report its size."""

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor=BG_BASE)
    plt.close(fig)

    size_kb = path.stat().st_size / 1024
    print(f"  [+] {filename:<48} {size_kb:>7.1f} KB")
    return path


def _label_axes(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", pad=12)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


# ---------------------------------------------------------------------------
# Target balance figures
# ---------------------------------------------------------------------------


def plot_target_distribution(df: pd.DataFrame) -> Path:
    """Target balance as counts per class."""

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    counts = df[TARGET_COLUMN].value_counts().sort_index()

    bars = ax.bar(
        ["Survived (0)", "Deceased (1)"],
        [counts.get(0, 0), counts.get(1, 0)],
        color=CLASS_COLORS,
        width=0.5,
    )
    for bar, value in zip(bars, [counts.get(0, 0), counts.get(1, 0)]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 3,
            f"{int(value)}",
            ha="center",
            va="bottom",
            color=TEXT_PRIMARY,
            fontsize=11,
            fontweight="bold",
        )

    ax.set_ylim(0, max(counts.max() * 1.18, 10))
    _label_axes(
        ax,
        f"{TARGET_COLUMN} class balance",
        "Mortality outcome",
        "Patient count",
    )
    ax.grid(axis="x", visible=False)
    return save_figure(fig, "target_distribution.png")


def plot_death_event(df: pd.DataFrame) -> Path:
    """Death event share as a proportion bar."""

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    share = df[TARGET_COLUMN].value_counts(normalize=True).sort_index().mul(100)

    ax.barh(
        ["Survived", "Deceased"],
        [share.get(0, 0.0), share.get(1, 0.0)],
        color=CLASS_COLORS,
        height=0.45,
    )
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    for index, value in enumerate([share.get(0, 0.0), share.get(1, 0.0)]):
        ax.text(
            value + 1.5,
            index,
            f"{value:.2f}%",
            va="center",
            color=TEXT_PRIMARY,
            fontsize=11,
            fontweight="bold",
        )
    _label_axes(
        ax,
        "Mortality outcome share",
        "Share of cohort (%)",
        "",
    )
    return save_figure(fig, "death_event.png")


# ---------------------------------------------------------------------------
# Continuous biomarker distributions
# ---------------------------------------------------------------------------


def _plot_continuous(
    df: pd.DataFrame,
    column: str,
    title: str,
    xlabel: str,
    filename: str,
    bins: int = 30,
) -> Path:
    """Histogram + KDE with the class median marked."""

    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    sns.histplot(
        data=df,
        x=column,
        bins=bins,
        color=ACTION_PRIMARY,
        alpha=0.55,
        edgecolor=BG_BASE,
        linewidth=0.6,
        kde=True,
        ax=ax,
    )
    median = float(df[column].median())
    ax.axvline(median, color=STATUS_WARN, linestyle="--", linewidth=1.4)
    ax.text(
        median,
        ax.get_ylim()[1] * 0.92,
        f" median {median:,.1f}",
        color=STATUS_WARN,
        fontsize=9,
        va="top",
    )
    ax.grid(axis="x", visible=False)
    _label_axes(ax, title, xlabel, "Patient count")
    return save_figure(fig, filename)


def plot_age_distribution(df: pd.DataFrame) -> Path:
    return _plot_continuous(
        df,
        "age",
        "Age distribution",
        "Age (years)",
        "age_distribution.png",
        bins=24,
    )


def plot_age_boxplot(df: pd.DataFrame) -> Path:
    """Age spread split by mortality outcome."""

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    sns.boxplot(
        data=df,
        x=TARGET_COLUMN,
        y="age",
        hue=TARGET_COLUMN,
        palette=CLASS_COLORS,
        width=0.45,
        linewidth=1.2,
        fliersize=3,
        legend=False,
        ax=ax,
    )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Survived (0)", "Deceased (1)"])
    ax.grid(axis="x", visible=False)
    _label_axes(ax, "Age by mortality outcome", "Mortality outcome", "Age (years)")
    return save_figure(fig, "age_boxplot.png")


def plot_creatinine_phosphokinase_distribution(df: pd.DataFrame) -> Path:
    return _plot_continuous(
        df,
        "creatinine_phosphokinase",
        "Creatinine phosphokinase (CPK) distribution",
        "CPK (mcg/L)",
        "creatinine_phosphokinase_distribution.png",
        bins=40,
    )


def plot_ejection_fraction_distribution(df: pd.DataFrame) -> Path:
    return _plot_continuous(
        df,
        "ejection_fraction",
        "Ejection fraction distribution",
        "Ejection fraction (%)",
        "ejection_fraction_distribution.png",
        bins=22,
    )


def plot_platelets_distribution(df: pd.DataFrame) -> Path:
    return _plot_continuous(
        df,
        "platelets",
        "Platelet count distribution",
        "Platelets (kiloplatelets/mL)",
        "platelets_distribution.png",
        bins=30,
    )


def plot_serum_creatinine_distribution(df: pd.DataFrame) -> Path:
    return _plot_continuous(
        df,
        "serum_creatinine",
        "Serum creatinine distribution",
        "Serum creatinine (mg/dL)",
        "serum_creatinine_distribution.png",
        bins=32,
    )


def plot_serum_sodium_distribution(df: pd.DataFrame) -> Path:
    return _plot_continuous(
        df,
        "serum_sodium",
        "Serum sodium distribution",
        "Serum sodium (mEq/L)",
        "serum_sodium_distribution.png",
        bins=24,
    )


def plot_time_distribution(df: pd.DataFrame) -> Path:
    return _plot_continuous(
        df,
        "time",
        "Follow-up period distribution",
        "Follow-up period (days)",
        "time_distribution.png",
        bins=30,
    )


# ---------------------------------------------------------------------------
# Correlation figures
# ---------------------------------------------------------------------------


def plot_correlation(df: pd.DataFrame) -> Path:
    """Feature-to-feature correlation heatmap (12 clinical inputs)."""

    features = df.drop(columns=[TARGET_COLUMN]).corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(9.6, 7.6))
    sns.heatmap(
        features,
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7, "color": TEXT_PRIMARY},
        linewidths=0.8,
        linecolor=BG_BASE,
        cbar_kws={"shrink": 0.75, "label": "Pearson r"},
        ax=ax,
    )
    ax.set_title("Clinical feature correlation matrix", loc="left", pad=12)
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
    ax.grid(False)
    return save_figure(fig, "correlation.png")


def plot_correlation_matrix(df: pd.DataFrame) -> Path:
    """Full correlation matrix (inputs + target) with the upper triangle masked."""

    corr = df.corr(numeric_only=True)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    fig, ax = plt.subplots(figsize=(10.4, 8.4))
    sns.heatmap(
        corr,
        mask=mask,
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7, "color": TEXT_PRIMARY},
        linewidths=0.8,
        linecolor=BG_BASE,
        cbar_kws={"shrink": 0.75, "label": "Pearson r"},
        ax=ax,
    )
    ax.set_title(
        "Correlation matrix incl. target (upper triangle masked)",
        loc="left",
        pad=12,
    )
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
    ax.grid(False)
    return save_figure(fig, "correlation_matrix.png")


def plot_target_correlations(df: pd.DataFrame) -> Path:
    """Ranked feature-to-target correlation bar chart."""

    corr = (
        df.corr(numeric_only=True)[TARGET_COLUMN]
        .drop(labels=[TARGET_COLUMN])
        .sort_values()
    )

    fig, ax = plt.subplots(figsize=(8.8, 6.2))
    colors = [STATUS_RISK if value > 0 else STATUS_SAFE for value in corr.values]
    bars = ax.barh(corr.index, corr.values, color=colors, height=0.6)
    ax.axvline(0, color=BORDER_SUBTLE, linewidth=1.0)

    for bar, value in zip(bars, corr.values):
        offset = 0.006 if value >= 0 else -0.006
        ax.text(
            value + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{value:+.3f}",
            va="center",
            ha="left" if value >= 0 else "right",
            color=TEXT_PRIMARY,
            fontsize=8.5,
        )

    limit = max(abs(corr.values).max() * 1.25, 0.05)
    ax.set_xlim(-limit, limit)
    ax.grid(axis="y", visible=False)
    _label_axes(
        ax,
        f"Feature correlation with {TARGET_COLUMN}",
        "Pearson r",
        "",
    )
    return save_figure(fig, "target_correlations.png")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

FIGURE_BUILDERS = (
    plot_target_distribution,
    plot_death_event,
    plot_age_distribution,
    plot_age_boxplot,
    plot_creatinine_phosphokinase_distribution,
    plot_ejection_fraction_distribution,
    plot_platelets_distribution,
    plot_serum_creatinine_distribution,
    plot_serum_sodium_distribution,
    plot_time_distribution,
    plot_correlation,
    plot_correlation_matrix,
    plot_target_correlations,
)


def generate_all_figures(df: pd.DataFrame) -> list[Path]:
    """Render every contract figure and return the written paths."""

    configure_plot_style()
    print(f"\n9. FIGURE EXPORT -> {FIGURES_DIR}")
    print("-" * 66)

    paths = [builder(df) for builder in FIGURE_BUILDERS]

    undersized = [
        path.name for path in paths if path.stat().st_size <= 10 * 1024
    ]
    print("-" * 66)
    print(f"Figures written : {len(paths)} / {len(FIGURE_BUILDERS)}")
    if undersized:
        print(f"WARNING — figures under 10 KB: {', '.join(undersized)}")
    else:
        print("All figures exceed the 10 KB non-empty gate.")
    return paths


def main(csv_path: str | Path | None = None) -> list[Path]:
    df = load_dataset(csv_path)
    inspect_dataset(df)
    paths = generate_all_figures(df)
    print("\nEXPLORATORY DATA ANALYSIS COMPLETED")
    return paths


if __name__ == "__main__":
    main()
