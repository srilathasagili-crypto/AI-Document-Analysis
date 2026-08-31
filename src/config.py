"""
config.py
---------
Central place for reading configuration (API keys, model names, paths)
from environment variables / Streamlit secrets. No API key is ever
hardcoded here.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load variables from a local .env file (used for local development).
load_dotenv()

# ------------------------------------------------------------------
# Base paths
# ------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
CHROMA_DIR = DATA_DIR / "chroma_db"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)


def _get_secret(key: str, default: str = "") -> str:
    """
    Read a setting from (in priority order):
    1. Streamlit secrets (used on Streamlit Community Cloud)
    2. Environment variables / .env file (used for local development)
    """
    # Streamlit secrets are only available inside a running Streamlit app,
    # so this is wrapped defensively.
    try:
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass

    return os.getenv(key, default)


# ------------------------------------------------------------------
# API key & model configuration
# ------------------------------------------------------------------
GEMINI_API_KEY = _get_secret("GEMINI_API_KEY", "")
GEMINI_CHAT_MODEL = _get_secret("GEMINI_CHAT_MODEL", "gemini-1.5-flash")

# Local, free embedding model (runs on-device via sentence-transformers,
# no API key or external calls required).
EMBEDDING_MODEL = _get_secret("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

try:
    LLM_TEMPERATURE = float(_get_secret("LLM_TEMPERATURE", "0.2"))
except ValueError:
    LLM_TEMPERATURE = 0.2

# ------------------------------------------------------------------
# Document processing settings
# ------------------------------------------------------------------
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
RETRIEVER_TOP_K = 4

# Allowed uploaded file extensions, grouped by how they are processed.
RAG_EXTENSIONS = {".pdf", ".docx"}
TABULAR_EXTENSIONS = {".csv", ".xlsx", ".xls"}
ALL_EXTENSIONS = RAG_EXTENSIONS | TABULAR_EXTENSIONS


def is_configured() -> bool:
    """Returns True if a Gemini API key has been supplied."""
    return bool(GEMINI_API_KEY and GEMINI_API_KEY.strip())
