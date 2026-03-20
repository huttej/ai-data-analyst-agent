import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server use

import matplotlib.pyplot as plt
import seaborn as sns
import os
import pandas as pd


CHART_DIR = "outputs/charts"


def _ensure_chart_dir():
    os.makedirs(CHART_DIR, exist_ok=True)


def generate_histograms(df: pd.DataFrame) -> list[str]:
    """Generate histogram for each numeric column. Returns list of file paths."""
    _ensure_chart_dir()
    charts = []
    numeric_cols = df.select_dtypes(include="number").columns

    for col in numeric_cols:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(df[col].dropna(), bins=15, color="#4F46E5", edgecolor="white", alpha=0.85)
        ax.set_title(f"Distribution of {col}", fontsize=14, fontweight="bold")
        ax.set_xlabel(col)
        ax.set_ylabel("Frequency")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        path = os.path.join(CHART_DIR, f"{col}_hist.png")
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
        charts.append(path)

    return charts


def generate_correlation_heatmap(df: pd.DataFrame) -> str | None:
    """Generate a correlation heatmap. Returns the file path or None."""
    _ensure_chart_dir()
    numeric_cols = df.select_dtypes(include="number").columns

    if len(numeric_cols) < 2:
        return None

    fig, ax = plt.subplots(figsize=(10, 8))
    corr = df[numeric_cols].corr()
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Correlation Heatmap", fontsize=14, fontweight="bold")

    path = os.path.join(CHART_DIR, "correlation_heatmap.png")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def generate_boxplots(df: pd.DataFrame) -> list[str]:
    """Generate boxplot for each numeric column. Returns list of file paths."""
    _ensure_chart_dir()
    charts = []
    numeric_cols = df.select_dtypes(include="number").columns

    for col in numeric_cols:
        fig, ax = plt.subplots(figsize=(8, 5))
        bp = ax.boxplot(df[col].dropna(), patch_artist=True, vert=True)
        for patch in bp["boxes"]:
            patch.set_facecolor("#7C3AED")
            patch.set_alpha(0.7)
        ax.set_title(f"Boxplot of {col}", fontsize=14, fontweight="bold")
        ax.set_ylabel(col)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        path = os.path.join(CHART_DIR, f"{col}_boxplot.png")
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
        charts.append(path)

    return charts
