"""
FastAPI backend for the AI Data Analyst Agent.

Provides REST API endpoints for dataset upload, analysis, RAG-based chat,
Auto ML training, and PDF report generation.
"""

import sys
import os

# Ensure project root is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import json
import io
import tempfile
import shutil

from agents.analyst_graph import build_graph
from utils.llm import get_llm
from utils.rag import build_rag_index, query_rag
from tools.ml_tools import auto_train_model
from tools.report_tools import generate_pdf_report

# ─── App Setup ──────────────────────────────────────────────────────────────────
app = FastAPI(
    title="AI Data Analyst Agent",
    description="Automated data analysis powered by LangGraph, Groq, and RAG",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Build the LangGraph pipeline once
graph = build_graph()

# In-memory state for the current session
_state = {
    "df": None,
    "cleaned_df": None,
    "result": None,
    "rag_collection": None,
}

# ─── Ensure directories exist ──────────────────────────────────────────────────
os.makedirs("outputs/charts", exist_ok=True)
os.makedirs("frontend", exist_ok=True)

# ─── Mount static files ────────────────────────────────────────────────────────
FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")
CHARTS_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "charts")
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

app.mount("/charts", StaticFiles(directory=CHARTS_DIR), name="charts")
app.mount("/frontend", StaticFiles(directory=FRONTEND_DIR), name="frontend")


# ─── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/")
async def serve_frontend():
    """Serve the main frontend page."""
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


@app.post("/api/upload")
async def upload_and_analyze(file: UploadFile = File(None), use_sample: bool = Form(False)):
    """
    Upload a CSV file and run the full analysis pipeline.
    Alternatively, use the sample dataset.
    """
    try:
        if use_sample:
            sample_path = os.path.join(DATA_DIR, "sample_dataset.csv")
            if not os.path.exists(sample_path):
                raise HTTPException(status_code=404, detail="Sample dataset not found")
            df = pd.read_csv(sample_path)
        elif file:
            contents = await file.read()
            df = pd.read_csv(io.BytesIO(contents))
        else:
            raise HTTPException(status_code=400, detail="No file uploaded and use_sample is False")

        # Run the LangGraph analysis pipeline
        result = graph.invoke({"dataset": df})

        # Store state
        _state["df"] = df
        _state["cleaned_df"] = result.get("cleaned_data")
        _state["result"] = result

        # Build RAG index on the cleaned data
        rag_df = _state["cleaned_df"] if _state["cleaned_df"] is not None else df
        _state["rag_collection"] = build_rag_index(rag_df)

        # Prepare response (convert non-serializable objects)
        inspection = result.get("inspection", {})
        charts = result.get("charts", [])
        heatmap = result.get("heatmap")
        boxplots = result.get("boxplots", [])

        # Convert chart paths to URLs
        chart_urls = [f"/charts/{os.path.basename(c)}" for c in charts if c and os.path.exists(c)]
        heatmap_url = f"/charts/{os.path.basename(heatmap)}" if heatmap and os.path.exists(heatmap) else None
        boxplot_urls = [f"/charts/{os.path.basename(c)}" for c in boxplots if c and os.path.exists(c)]

        # Get preview data
        preview_df = df.head(20)
        preview_data = {
            "columns": list(preview_df.columns),
            "rows": preview_df.values.tolist(),
        }

        # Get column info for ML
        all_columns = list(df.columns)
        numeric_columns = list(df.select_dtypes(include="number").columns)

        return JSONResponse({
            "success": True,
            "inspection": inspection,
            "eda_results": result.get("eda_results", ""),
            "charts": chart_urls,
            "heatmap": heatmap_url,
            "boxplots": boxplot_urls,
            "insights": result.get("insights", ""),
            "preview": preview_data,
            "all_columns": all_columns,
            "numeric_columns": numeric_columns,
            "row_count": int(df.shape[0]),
            "col_count": int(df.shape[1]),
            "missing_count": int(df.isnull().sum().sum()),
            "duplicate_count": int(df.duplicated().sum()),
        })

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chat")
async def chat_endpoint(question: str = Form(...)):
    """
    RAG-based chat with the dataset.
    Uses ChromaDB vector search to retrieve relevant data chunks,
    then feeds them to the LLM for answering.
    """
    if _state["rag_collection"] is None or _state["df"] is None:
        raise HTTPException(status_code=400, detail="No dataset loaded. Upload a dataset first.")

    try:
        df = _state["cleaned_df"] if _state["cleaned_df"] is not None else _state["df"]
        answer = query_rag(question, _state["rag_collection"], df)
        return JSONResponse({"success": True, "answer": answer})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/train")
async def train_endpoint(target_column: str = Form(...)):
    """Run Auto ML training on the dataset with the specified target column."""
    if _state["df"] is None:
        raise HTTPException(status_code=400, detail="No dataset loaded. Upload a dataset first.")

    try:
        df = _state["cleaned_df"] if _state["cleaned_df"] is not None else _state["df"]
        ml_result = auto_train_model(df, target_column)

        return JSONResponse({
            "success": True,
            "task_type": ml_result["task_type"],
            "target_column": ml_result["target_column"],
            "features_used": ml_result["features_used"],
            "train_size": ml_result["train_size"],
            "test_size": ml_result["test_size"],
            "model_results": ml_result["model_results"],
            "best_model": ml_result["best_model"],
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/report")
async def report_endpoint():
    """Generate and return a PDF analysis report."""
    if _state["result"] is None:
        raise HTTPException(status_code=400, detail="No analysis results. Run analysis first.")

    try:
        pdf_path = generate_pdf_report(_state["result"])
        return FileResponse(
            pdf_path,
            media_type="application/pdf",
            filename="ai_analysis_report.pdf",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─── Run with Uvicorn ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
