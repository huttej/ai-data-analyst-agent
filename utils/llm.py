from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv

load_dotenv()


def get_llm():
    """Return a ChatGroq instance configured for data analysis."""
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
    )
