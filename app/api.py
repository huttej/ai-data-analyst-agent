import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
from agents.analyst_graph import build_graph
from utils.llm import get_llm

# Build the graph once at module level
graph = build_graph()


def analyze_dataset(file) -> dict:
    """
    Run the full AI analysis pipeline on a CSV file.

    Args:
        file: A file-like object or path to a CSV file.

    Returns:
        dict with keys: inspection, cleaned_data, eda_results, charts,
                        heatmap, boxplots, insights
    """
    df = pd.read_csv(file)

    result = graph.invoke({"dataset": df})

    return result


def chat_with_dataset(df: pd.DataFrame, question: str) -> str:
    """
    Answer a natural-language question about the dataset using the LLM.

    Args:
        df: The cleaned DataFrame.
        question: The user's question.

    Returns:
        LLM-generated answer as a string.
    """
    llm = get_llm()

    # Build a concise data context
    sample = df.head(10).to_string()
    stats = df.describe().to_string()
    columns_info = df.dtypes.to_string()

    prompt = f"""You are a data analyst assistant. Answer the user's question based on the dataset provided.

**Dataset Columns & Types:**
{columns_info}

**Sample Data (first 10 rows):**
{sample}

**Statistical Summary:**
{stats}

**User Question:** {question}

Provide a clear, data-driven answer. If the question requires computation, explain the steps and results."""

    result = llm.invoke(prompt)
    return result.content
