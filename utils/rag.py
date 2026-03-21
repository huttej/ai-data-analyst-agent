"""
RAG (Retrieval Augmented Generation) utilities for dataset Q&A.

Uses ChromaDB as in-memory vector store and sentence-transformers for embeddings.
Each row of the dataset is converted to a text document, chunked, embedded,
and stored. Questions are embedded and matched against the store to retrieve
the most relevant context before passing to the LLM.
"""

import pandas as pd
import chromadb
from chromadb.utils import embedding_functions
from utils.llm import get_llm

# Use a lightweight, free embedding model
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def _dataframe_to_documents(df: pd.DataFrame) -> list[str]:
    """Convert each row of a DataFrame into a readable text document."""
    documents = []

    # Add schema document
    schema_lines = ["Dataset Schema:"]
    for col in df.columns:
        dtype = str(df[col].dtype)
        non_null = df[col].notna().sum()
        schema_lines.append(f"  - {col} (type: {dtype}, non-null: {non_null}/{len(df)})")
    documents.append("\n".join(schema_lines))

    # Add statistics document
    stats = df.describe(include="all").to_string()
    documents.append(f"Dataset Statistics:\n{stats}")

    # Add correlation document for numeric columns
    numeric_cols = df.select_dtypes(include="number").columns
    if len(numeric_cols) > 1:
        corr = df[numeric_cols].corr().to_string()
        documents.append(f"Correlation Matrix:\n{corr}")

    # Add row-level documents (batch rows for efficiency)
    batch_size = 5
    for i in range(0, len(df), batch_size):
        batch = df.iloc[i : i + batch_size]
        rows_text = []
        for idx, row in batch.iterrows():
            row_parts = [f"{col}={row[col]}" for col in df.columns]
            rows_text.append(f"Row {idx}: {', '.join(row_parts)}")
        documents.append("\n".join(rows_text))

    return documents


def build_rag_index(df: pd.DataFrame) -> chromadb.Collection:
    """
    Build an in-memory ChromaDB collection from a DataFrame.

    Each row is converted to a text document, embedded using sentence-transformers,
    and stored in the collection for later retrieval.

    Args:
        df: The pandas DataFrame to index.

    Returns:
        A ChromaDB Collection object ready for querying.
    """
    client = chromadb.Client()

    # Remove existing collection if it exists (for re-uploads)
    try:
        client.delete_collection("dataset_rag")
    except Exception:
        pass

    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )

    collection = client.create_collection(
        name="dataset_rag",
        embedding_function=ef,
    )

    documents = _dataframe_to_documents(df)
    ids = [f"doc_{i}" for i in range(len(documents))]

    collection.add(documents=documents, ids=ids)

    return collection


def query_rag(question: str, collection: chromadb.Collection, df: pd.DataFrame) -> str:
    """
    Answer a question about the dataset using RAG.

    1. Embed the question
    2. Retrieve top-K relevant chunks from ChromaDB
    3. Feed retrieved context + question to the LLM

    Args:
        question: The user's natural language question.
        collection: The ChromaDB collection with embedded dataset documents.
        df: The original DataFrame (for additional context).

    Returns:
        The LLM-generated answer as a string.
    """
    # Retrieve relevant documents
    results = collection.query(query_texts=[question], n_results=5)

    retrieved_docs = results["documents"][0] if results["documents"] else []
    context = "\n\n---\n\n".join(retrieved_docs)

    # Build the prompt with retrieved context
    llm = get_llm()

    prompt = f"""You are a data analyst assistant. Answer the user's question based ONLY on the
retrieved context from the dataset provided below.

**Retrieved Context (most relevant data chunks):**
{context}

**Dataset Info:**
- Total rows: {len(df)}
- Columns: {', '.join(df.columns.tolist())}

**User Question:** {question}

Provide a clear, data-driven answer. If the question requires computation, explain the
steps and show the results. If the context doesn't contain enough information, say so
and explain what additional data would be needed."""

    result = llm.invoke(prompt)
    return result.content
