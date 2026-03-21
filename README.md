# 🤖 AI Data Analyst Agent

An **Automated Data Analyst Agent** powered by **LangGraph**, **Groq (Llama 3.3 70B)**, and **RAG (Retrieval Augmented Generation)** that autonomously inspects, cleans, analyzes, visualizes, and generates insights from any CSV dataset.

## ✨ Features

| Feature | Description |
|---------|-------------|
| **Dataset Inspection** | Automatically detects shape, columns, data types, and missing values |
| **Data Cleaning** | Removes duplicates, fills missing numeric values (median) and categorical values (mode) |
| **Exploratory Data Analysis** | Generates descriptive statistics and correlation matrices |
| **Visualization** | Creates histograms, boxplots, and correlation heatmaps |
| **AI Insights** | LLM-powered insights generation from your data |
| **RAG Chat** | Ask follow-up questions — uses RAG with ChromaDB for accurate, data-grounded answers |
| **Auto ML** | One-click model training (regression/classification) with performance metrics |
| **PDF Report** | Download a complete analysis report as PDF |

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set Up Environment Variables

Edit `.env` and add your Groq API key (free at [console.groq.com](https://console.groq.com)):

```
GROQ_API_KEY=your_actual_api_key_here
```

### 3. Run the App

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open [http://localhost:8000](http://localhost:8000) in your browser.

## 📁 Project Structure

```
ai-data-analyst-agent/
├── app/
│   ├── main.py              # FastAPI application & endpoints
│   └── api.py               # Core analysis & chat functions
├── agents/
│   ├── analyst_graph.py     # LangGraph state graph
│   └── nodes.py             # Graph node functions
├── tools/
│   ├── data_tools.py        # Data inspection & cleaning
│   ├── visualization_tools.py  # Chart generation
│   ├── ml_tools.py          # Auto ML training
│   └── report_tools.py      # PDF report generation
├── utils/
│   ├── llm.py               # LLM initialization (Groq)
│   └── rag.py               # RAG pipeline (ChromaDB + embeddings)
├── frontend/
│   ├── index.html           # Single-page application
│   ├── styles.css           # Premium dark theme
│   └── app.js               # Frontend logic
├── data/
│   └── sample_dataset.csv   # Example dataset
├── outputs/
│   └── charts/              # Generated chart images
├── requirements.txt
├── .env
└── README.md
```

## 🔄 Agent Pipeline

```
User uploads CSV
       ↓
  Inspect Dataset
       ↓
    Clean Data
       ↓
     Run EDA
       ↓
  Generate Charts
       ↓
LLM Generates Insights
       ↓
  RAG Index Built → Chat Ready
```

## 🧠 RAG Architecture

The chat feature uses **Retrieval Augmented Generation (RAG)**:

1. **Document Creation** — Each dataset row, schema, and statistics are converted to text documents
2. **Embedding** — Documents are embedded using `sentence-transformers` (all-MiniLM-L6-v2)
3. **Vector Store** — Embeddings are stored in an in-memory ChromaDB collection
4. **Retrieval** — User questions are embedded and matched against stored documents
5. **Generation** — Retrieved context is fed to the LLM (Groq/Llama 3.3) for answer generation

## 🛠️ Tech Stack

- **FastAPI** — Backend REST API
- **LangGraph** — Agent orchestration
- **LangChain + Groq** — LLM integration (Llama 3.3 70B)
- **ChromaDB + Sentence-Transformers** — RAG vector search
- **Pandas** — Data manipulation
- **Matplotlib / Seaborn** — Visualization
- **Scikit-learn** — Auto ML
- **FPDF** — PDF report generation
- **HTML / CSS / JavaScript** — Premium frontend UI

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Serve frontend |
| `POST` | `/api/upload` | Upload CSV & run analysis |
| `POST` | `/api/chat` | RAG-based Q&A |
| `POST` | `/api/train` | Auto ML training |
| `POST` | `/api/report` | Generate PDF report |
| `GET` | `/charts/{file}` | Serve chart images |
