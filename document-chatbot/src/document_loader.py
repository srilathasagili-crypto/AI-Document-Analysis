"""
document_loader.py
-------------------
Handles saving uploaded files to disk and loading their content:
- PDF / DOCX  -> LangChain Document objects (for RAG)
- CSV / Excel -> pandas DataFrames (for data analysis)
"""

from pathlib import Path
from typing import List, Tuple

import pandas as pd
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain_core.documents import Document

from src.config import UPLOAD_DIR, RAG_EXTENSIONS, TABULAR_EXTENSIONS


def save_uploaded_file(uploaded_file) -> Path:
    """Persist a Streamlit UploadedFile object to disk and return its path."""
    file_path = UPLOAD_DIR / uploaded_file.name
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return file_path


def load_rag_document(file_path: Path) -> List[Document]:
    """Load a PDF or DOCX file into a list of LangChain Document chunks (page-level)."""
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        loader = PyPDFLoader(str(file_path))
    elif suffix == ".docx":
        loader = Docx2txtLoader(str(file_path))
    else:
        raise ValueError(f"Unsupported RAG file type: {suffix}")

    docs = loader.load()

    # Tag every chunk with its source file name so citations are possible.
    for doc in docs:
        doc.metadata["source_file"] = file_path.name

    return docs


def load_tabular_file(file_path: Path) -> pd.DataFrame:
    """Load a CSV or Excel file into a pandas DataFrame."""
    suffix = file_path.suffix.lower()

    if suffix == ".csv":
        df = pd.read_csv(file_path)
    elif suffix in (".xlsx", ".xls"):
        df = pd.read_excel(file_path)
    else:
        raise ValueError(f"Unsupported tabular file type: {suffix}")

    # Normalize column names for easier downstream analysis (strip whitespace).
    df.columns = [str(c).strip() for c in df.columns]
    return df


def classify_and_process(uploaded_file) -> Tuple[str, Path, object]:
    """
    Save an uploaded file and route it to the correct loader.

    Returns a tuple: (kind, file_path, payload)
      kind    -> "rag" or "tabular"
      payload -> list[Document] for "rag", pandas.DataFrame for "tabular"
    """
    file_path = save_uploaded_file(uploaded_file)
    suffix = file_path.suffix.lower()

    if suffix in RAG_EXTENSIONS:
        return "rag", file_path, load_rag_document(file_path)
    elif suffix in TABULAR_EXTENSIONS:
        return "tabular", file_path, load_tabular_file(file_path)
    else:
        raise ValueError(
            f"Unsupported file type '{suffix}'. "
            f"Supported types: PDF, DOCX, CSV, XLSX, XLS."
        )
