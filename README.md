# 🤖 AI Data Analyst Agent

An **Automated Data Analyst Agent** powered by **LangGraph** and **Groq (Llama 3.3 70B)** that autonomously inspects, cleans, analyzes, visualizes, and generates insights from any CSV dataset.

## ✨ Features

| Feature | Description |
|---------|-------------|
| **Dataset Inspection** | Automatically detects shape, columns, data types, and missing values |
| **Data Cleaning** | Removes duplicates, fills missing numeric values (median) and categorical values (mode) |
| **Exploratory Data Analysis** | Generates descriptive statistics and correlation matrices |
| **Visualization** | Creates histograms, boxplots, and correlation heatmaps |
| **AI Insights** | LLM-powered insights generation from your data |
| **Chat with Dataset** | Ask follow-up questions about your data in natural language |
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
streamlit run app/frontend.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

## 📁 Project Structure

```
ai-data-analyst-agent/
├── app/
│   ├── frontend.py          # Streamlit UI
│   └── api.py               # Backend API layer
├── agents/
│   ├── analyst_graph.py     # LangGraph state graph
│   └── nodes.py             # Graph node functions
├── tools/
│   ├── data_tools.py        # Data inspection & cleaning
│   ├── visualization_tools.py  # Chart generation
│   ├── ml_tools.py          # Auto ML training
│   └── report_tools.py      # PDF report generation
├── utils/
│   └── llm.py               # LLM initialization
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
```

## 🛠️ Tech Stack

- **LangGraph** — Agent orchestration
- **LangChain + Groq** — LLM integration (Llama 3.3 70B)
- **Pandas** — Data manipulation
- **Matplotlib / Seaborn** — Visualization
- **Scikit-learn** — Auto ML
- **Streamlit** — Web UI
- **FPDF** — PDF report generation
