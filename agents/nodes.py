import sys
import os

# Ensure project root is on sys.path so imports work from any working directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tools.data_tools import inspect_dataset, clean_dataset, dataset_statistics
from tools.visualization_tools import (
    generate_histograms,
    generate_correlation_heatmap,
    generate_boxplots,
)
from utils.llm import get_llm


def inspect_node(state: dict) -> dict:
    """Inspect the uploaded dataset and gather metadata."""
    df = state["dataset"]
    inspection = inspect_dataset(df)
    return {"inspection": inspection}


def cleaning_node(state: dict) -> dict:
    """Clean the dataset (dedup, fill NaNs)."""
    df = state["dataset"]
    cleaned = clean_dataset(df)
    return {"cleaned_data": cleaned}


def eda_node(state: dict) -> dict:
    """Run exploratory data analysis on the cleaned data."""
    df = state["cleaned_data"]
    stats = dataset_statistics(df)
    return {"eda_results": stats}


def visualization_node(state: dict) -> dict:
    """Generate charts from the cleaned data."""
    df = state["cleaned_data"]

    histograms = generate_histograms(df)
    heatmap = generate_correlation_heatmap(df)
    boxplots = generate_boxplots(df)

    return {
        "charts": histograms,
        "heatmap": heatmap,
        "boxplots": boxplots,
    }


def insight_node(state: dict) -> dict:
    """Use LLM to generate insights from the EDA results."""
    llm = get_llm()

    prompt = f"""You are a senior data analyst. Analyze the following dataset summary and provide:

1. **Key Findings** — the most important patterns and trends
2. **Correlations** — notable relationships between variables
3. **Anomalies** — any outliers or unusual patterns
4. **Recommendations** — actionable next steps based on the data

Dataset Summary:
{state['eda_results']}

Dataset Inspection:
Rows: {state['inspection'].get('rows')}
Columns: {state['inspection'].get('columns')}
Column Names: {state['inspection'].get('column_names')}
Missing Values: {state['inspection'].get('missing_values')}

Provide a well-structured analysis report."""

    result = llm.invoke(prompt)
    return {"insights": result.content}
