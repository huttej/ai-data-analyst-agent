"""
Core analysis and chat utility functions.

These are called by the FastAPI route handlers in main.py.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
from agents.analyst_graph import build_graph
from utils.llm import get_llm
from utils.rag import build_rag_index, query_rag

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


def chat_with_dataset_rag(df: pd.DataFrame, question: str, collection) -> str:
    """
    Answer a natural-language question about the dataset using RAG.

    Args:
        df: The cleaned DataFrame.
        question: The user's question.
        collection: The ChromaDB collection with embedded dataset documents.

    Returns:
        LLM-generated answer as a string.
    """
    return query_rag(question, collection, df)
