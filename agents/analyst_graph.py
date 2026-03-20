import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from langgraph.graph import StateGraph, END
from typing import TypedDict, Optional
from agents.nodes import (
    inspect_node,
    cleaning_node,
    eda_node,
    visualization_node,
    insight_node,
)


class DataState(TypedDict):
    """State schema for the data analysis pipeline."""

    dataset: object  # pandas DataFrame
    inspection: dict
    cleaned_data: object  # pandas DataFrame
    eda_results: str
    charts: list  # list of file paths
    heatmap: Optional[str]  # single file path or None
    boxplots: list  # list of file paths
    insights: str


def build_graph():
    """Build and compile the LangGraph state graph for data analysis."""

    builder = StateGraph(DataState)

    # Add nodes
    builder.add_node("inspect", inspect_node)
    builder.add_node("clean", cleaning_node)
    builder.add_node("eda", eda_node)
    builder.add_node("visualize", visualization_node)
    builder.add_node("insights", insight_node)

    # Set entry point
    builder.set_entry_point("inspect")

    # Define edges (linear pipeline)
    builder.add_edge("inspect", "clean")
    builder.add_edge("clean", "eda")
    builder.add_edge("eda", "visualize")
    builder.add_edge("visualize", "insights")
    builder.add_edge("insights", END)

    return builder.compile()
