from __future__ import annotations

from pathlib import Path

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader


SUPPORTED_TEXT_EXTENSIONS = {".txt", ".md"}


def load_document(file_path: str, chunk_size: int = 2000, chunk_overlap: int = 200) -> list:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        loader = PyPDFLoader(str(path))
    elif suffix in SUPPORTED_TEXT_EXTENSIONS:
        loader = TextLoader(str(path), encoding="utf-8")
    else:
        supported = ", ".join(sorted(SUPPORTED_TEXT_EXTENSIONS | {".pdf"}))
        raise ValueError(f"Unsupported file type '{suffix}'. Supported types: {supported}")

    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(documents)
