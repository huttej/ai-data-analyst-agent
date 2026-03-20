import sys
import os

# Ensure project root is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import pandas as pd
from app.api import analyze_dataset, chat_with_dataset
from tools.ml_tools import auto_train_model
from tools.report_tools import generate_pdf_report

# ─── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Data Analyst Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
    /* Global */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    }
    
    /* Header */
    .main-header {
        text-align: center;
        padding: 2rem 0 1rem 0;
    }
    .main-header h1 {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
    }
    .main-header p {
        color: #a0aec0;
        font-size: 1.1rem;
    }

    /* Cards */
    .metric-card {
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        backdrop-filter: blur(10px);
    }
    .metric-card h3 {
        color: #a78bfa;
        font-size: 2rem;
        margin: 0;
    }
    .metric-card p {
        color: #cbd5e0;
        margin: 0.3rem 0 0 0;
        font-size: 0.9rem;
    }

    /* Section headers */
    .section-header {
        color: #e2e8f0;
        border-left: 4px solid #7c3aed;
        padding-left: 12px;
        margin: 2rem 0 1rem 0;
        font-size: 1.4rem;
    }

    /* Status badge */
    .status-badge {
        display: inline-block;
        padding: 0.3rem 1rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .status-success {
        background: rgba(72, 187, 120, 0.2);
        color: #48bb78;
        border: 1px solid rgba(72, 187, 120, 0.3);
    }

    /* Pipeline steps */
    .pipeline-step {
        display: inline-block;
        padding: 0.4rem 1rem;
        margin: 0.2rem;
        border-radius: 8px;
        font-size: 0.85rem;
        color: #e2e8f0;
        background: rgba(124, 58, 237, 0.25);
        border: 1px solid rgba(124, 58, 237, 0.4);
    }

    /* Chat message styling */
    .chat-msg {
        padding: 0.8rem 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    .chat-user {
        background: rgba(124, 58, 237, 0.2);
        border: 1px solid rgba(124, 58, 237, 0.3);
        color: #e2e8f0;
    }
    .chat-ai {
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.1);
        color: #cbd5e0;
    }
</style>
""",
    unsafe_allow_html=True,
)

# ─── Header ────────────────────────────────────────────────────────────────────
st.markdown(
    """
<div class="main-header">
    <h1>🤖 AI Data Analyst Agent</h1>
    <p>Upload a dataset and let the AI agent inspect, clean, analyze, visualize, and generate insights automatically.</p>
</div>
""",
    unsafe_allow_html=True,
)

# ─── Pipeline Visual ──────────────────────────────────────────────────────────
steps = ["📋 Inspect", "🧹 Clean", "📊 EDA", "📈 Visualize", "💡 Insights"]
pipeline_html = " → ".join([f'<span class="pipeline-step">{s}</span>' for s in steps])
st.markdown(
    f'<div style="text-align:center;margin-bottom:1.5rem;">{pipeline_html}</div>',
    unsafe_allow_html=True,
)

# ─── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📁 Upload Dataset")
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    st.markdown("---")
    st.markdown("### ⚡ Quick Actions")
    use_sample = st.button("📂 Use Sample Dataset")

    st.markdown("---")
    st.markdown(
        """
    ### 🛠️ Features
    - ✅ Auto Inspection
    - ✅ Data Cleaning
    - ✅ EDA & Statistics
    - ✅ Chart Generation
    - ✅ AI Insights
    - ✅ Chat with Data
    - ✅ Auto ML
    - ✅ PDF Report
    """
    )

# ─── Load Data ─────────────────────────────────────────────────────────────────
df = None

if use_sample:
    sample_path = os.path.join(os.path.dirname(__file__), "..", "data", "sample_dataset.csv")
    if os.path.exists(sample_path):
        df = pd.read_csv(sample_path)
        st.session_state["file_source"] = sample_path
    else:
        st.error("Sample dataset not found. Please place it in `data/sample_dataset.csv`.")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.session_state["file_source"] = uploaded_file

if df is not None:
    # ─── Dataset Preview ───────────────────────────────────────────────────
    st.markdown('<h2 class="section-header">📋 Dataset Preview</h2>', unsafe_allow_html=True)

    # Metric cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            f'<div class="metric-card"><h3>{df.shape[0]}</h3><p>Rows</p></div>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f'<div class="metric-card"><h3>{df.shape[1]}</h3><p>Columns</p></div>',
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f'<div class="metric-card"><h3>{df.isnull().sum().sum()}</h3><p>Missing Values</p></div>',
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            f'<div class="metric-card"><h3>{df.duplicated().sum()}</h3><p>Duplicates</p></div>',
            unsafe_allow_html=True,
        )

    st.dataframe(df.head(20), use_container_width=True)

    # ─── Run Analysis ──────────────────────────────────────────────────────
    st.markdown("---")

    if st.button("🚀 Run AI Analysis", type="primary", use_container_width=True):
        with st.spinner("🤖 AI Agent analyzing your dataset..."):
            progress = st.progress(0, text="Starting pipeline...")

            progress.progress(10, text="📋 Inspecting dataset...")
            file_source = st.session_state.get("file_source")

            # Re-read file for the pipeline
            if isinstance(file_source, str):
                result = analyze_dataset(file_source)
            else:
                file_source.seek(0)
                result = analyze_dataset(file_source)

            progress.progress(100, text="✅ Analysis complete!")

        st.session_state["result"] = result
        st.session_state["cleaned_df"] = result.get("cleaned_data")
        st.success("✅ Analysis complete!")

    # ─── Display Results ───────────────────────────────────────────────────
    if "result" in st.session_state:
        result = st.session_state["result"]

        # Inspection
        st.markdown(
            '<h2 class="section-header">🔍 Dataset Inspection</h2>',
            unsafe_allow_html=True,
        )
        inspection = result.get("inspection", {})

        col1, col2 = st.columns(2)
        with col1:
            st.json(
                {
                    "Rows": inspection.get("rows"),
                    "Columns": inspection.get("columns"),
                    "Total Missing": inspection.get("total_missing"),
                    "Duplicates": inspection.get("duplicates"),
                }
            )
        with col2:
            st.json(
                {
                    "Column Names": inspection.get("column_names"),
                    "Data Types": inspection.get("dtypes"),
                }
            )

        # EDA Results
        st.markdown(
            '<h2 class="section-header">📊 Exploratory Data Analysis</h2>',
            unsafe_allow_html=True,
        )
        eda = result.get("eda_results", "")
        st.code(eda, language="text")

        # Charts
        st.markdown(
            '<h2 class="section-header">📈 Visualizations</h2>',
            unsafe_allow_html=True,
        )

        # Histograms
        histograms = result.get("charts", [])
        if histograms:
            st.markdown("#### 📊 Histograms")
            hist_cols = st.columns(min(len(histograms), 3))
            for i, chart_path in enumerate(histograms):
                with hist_cols[i % 3]:
                    if os.path.exists(chart_path):
                        st.image(chart_path, use_container_width=True)

        # Heatmap
        heatmap = result.get("heatmap")
        if heatmap and os.path.exists(heatmap):
            st.markdown("#### 🌡️ Correlation Heatmap")
            st.image(heatmap, use_container_width=True)

        # Boxplots
        boxplots = result.get("boxplots", [])
        if boxplots:
            st.markdown("#### 📦 Boxplots")
            box_cols = st.columns(min(len(boxplots), 3))
            for i, chart_path in enumerate(boxplots):
                with box_cols[i % 3]:
                    if os.path.exists(chart_path):
                        st.image(chart_path, use_container_width=True)

        # Insights
        st.markdown(
            '<h2 class="section-header">💡 AI-Generated Insights</h2>',
            unsafe_allow_html=True,
        )
        insights = result.get("insights", "")
        st.markdown(insights)

        # ─── Advanced: Chat with Dataset ───────────────────────────────────
        st.markdown("---")
        st.markdown(
            '<h2 class="section-header">💬 Chat with Your Dataset</h2>',
            unsafe_allow_html=True,
        )

        # Initialize chat history
        if "chat_history" not in st.session_state:
            st.session_state["chat_history"] = []

        # Display chat history
        for msg in st.session_state["chat_history"]:
            role_class = "chat-user" if msg["role"] == "user" else "chat-ai"
            icon = "🧑" if msg["role"] == "user" else "🤖"
            st.markdown(
                f'<div class="chat-msg {role_class}">{icon} {msg["content"]}</div>',
                unsafe_allow_html=True,
            )

        question = st.text_input(
            "Ask a question about your data:",
            placeholder="e.g. What factors most affect sales?",
            key="chat_input",
        )
        if st.button("🗣️ Ask", key="chat_btn"):
            if question:
                st.session_state["chat_history"].append(
                    {"role": "user", "content": question}
                )
                with st.spinner("🤖 Thinking..."):
                    cleaned = st.session_state.get("cleaned_df")
                    if cleaned is not None:
                        answer = chat_with_dataset(cleaned, question)
                    else:
                        answer = chat_with_dataset(df, question)
                st.session_state["chat_history"].append(
                    {"role": "assistant", "content": answer}
                )
                st.rerun()

        # ─── Advanced: Auto ML ─────────────────────────────────────────────
        st.markdown("---")
        st.markdown(
            '<h2 class="section-header">🤖 Auto ML</h2>',
            unsafe_allow_html=True,
        )

        cleaned = st.session_state.get("cleaned_df")
        use_df = cleaned if cleaned is not None else df

        numeric_cols = list(use_df.select_dtypes(include="number").columns)
        all_cols = list(use_df.columns)

        target_col = st.selectbox(
            "Select target column for prediction:",
            options=all_cols,
            key="ml_target",
        )

        if st.button("🚀 Train Models", key="ml_btn", type="primary"):
            with st.spinner("🏋️ Training models..."):
                ml_result = auto_train_model(use_df, target_col)

            st.session_state["ml_result"] = ml_result

            st.markdown(
                f'<span class="status-badge status-success">Task: {ml_result["task_type"].upper()}</span>',
                unsafe_allow_html=True,
            )

            st.markdown(f"**Target:** `{ml_result['target_column']}`")
            st.markdown(
                f"**Train/Test Split:** {ml_result['train_size']} / {ml_result['test_size']}"
            )

            st.markdown("#### Model Results")
            for model_name, metrics in ml_result["model_results"].items():
                with st.expander(
                    f"{'🏆 ' if model_name == ml_result['best_model'] else ''}{model_name}",
                    expanded=(model_name == ml_result["best_model"]),
                ):
                    for k, v in metrics.items():
                        if k == "Report":
                            st.json(v)
                        else:
                            st.metric(k, v)

            st.success(f"🏆 Best Model: **{ml_result['best_model']}**")

        # ─── Advanced: PDF Report ──────────────────────────────────────────
        st.markdown("---")
        st.markdown(
            '<h2 class="section-header">📄 Download Report</h2>',
            unsafe_allow_html=True,
        )

        if st.button("📥 Generate PDF Report", key="pdf_btn"):
            with st.spinner("📄 Generating PDF report..."):
                pdf_path = generate_pdf_report(result)
            st.success(f"✅ Report generated!")

            with open(pdf_path, "rb") as f:
                st.download_button(
                    label="⬇️ Download PDF Report",
                    data=f,
                    file_name="ai_analysis_report.pdf",
                    mime="application/pdf",
                    type="primary",
                )

else:
    # ─── Empty State ───────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown(
        """
    <div style="text-align:center; padding: 3rem;">
        <h2 style="color: #a78bfa;">👆 Upload a CSV file to get started</h2>
        <p style="color: #718096;">Or click "Use Sample Dataset" in the sidebar to try it out.</p>
    </div>
    """,
        unsafe_allow_html=True,
    )
