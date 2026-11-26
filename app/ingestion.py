"""Data ingestion and recursive text-splitting pipeline for RAG documents."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}

CATEGORY_RULES = (
    ("manual", "product_manual"),
    ("troubleshoot", "troubleshooting_guide"),
    ("error", "troubleshooting_guide"),
    ("warranty", "warranty_info"),
)


@dataclass
class SimpleDocument:
    """Lightweight Document container compatible with LangChain's Document interface."""

    page_content: str
    metadata: Dict[str, Any] = field(default_factory=dict)


try:
    from langchain_core.documents import Document as LangChainDocument
except ImportError:  # pragma: no cover - optional runtime dependency
    LangChainDocument = None  # type: ignore[assignment]


DocumentType = Any


def _make_document(page_content: str, metadata: Dict[str, Any]) -> DocumentType:
    """Instantiate a LangChain Document when available, otherwise SimpleDocument."""
    if LangChainDocument is not None:
        return LangChainDocument(page_content=page_content, metadata=metadata)
    return SimpleDocument(page_content=page_content, metadata=metadata)


def infer_doc_type(file_path: str) -> str:
    """Infer the MCP knowledge-base category from the file name or path."""
    lowered = Path(file_path).name.lower()
    for keyword, category in CATEGORY_RULES:
        if keyword in lowered:
            return category
    return "general"


def discover_documents(data_dir: str) -> List[str]:
    """Return sorted paths for all supported documents inside ``data_dir``."""
    root = Path(data_dir)
    if not root.exists():
        return []
    paths = [
        str(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return paths


def _load_single_file(file_path: str) -> List[DocumentType]:
    """Load one PDF, TXT, or Markdown file into Document objects."""
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext == ".pdf":
        try:
            from langchain_community.document_loaders import PyPDFLoader

            return PyPDFLoader(str(path)).load()
        except ImportError:
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            return [
                _make_document(
                    page_content=page.extract_text() or "",
                    metadata={"page": idx},
                )
                for idx, page in enumerate(reader.pages)
                if (page.extract_text() or "").strip()
            ]

    if ext in {".txt", ".md"}:
        try:
            from langchain_community.document_loaders import TextLoader

            return TextLoader(str(path), encoding="utf-8").load()
        except ImportError:
            content = path.read_text(encoding="utf-8")
            return [_make_document(page_content=content, metadata={})]

    raise ValueError(f"Unsupported file type: {file_path}")


def load_documents(file_paths: Iterable[str]) -> List[DocumentType]:
    """Load multiple files and enrich each Document with source and doc_type metadata."""
    loaded_docs: List[DocumentType] = []

    for file_path in file_paths:
        ext = Path(file_path).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            logger.warning("Unsupported file type skipped: %s", file_path)
            continue

        try:
            docs = _load_single_file(file_path)
            doc_type = infer_doc_type(file_path)
            source_name = Path(file_path).name
            for doc in docs:
                doc.metadata["source"] = source_name
                doc.metadata["source_path"] = str(file_path)
                doc.metadata.setdefault("doc_type", doc_type)
            loaded_docs.extend(docs)
            logger.info("Loaded %d document section(s) from %s", len(docs), source_name)
        except Exception as exc:  # noqa: BLE001
            logger.error("Error loading %s: %s", file_path, exc)

    return loaded_docs


def _fallback_recursive_split(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    separators: Optional[List[str]] = None,
) -> List[str]:
    """Split text recursively along paragraph, line, and word boundaries."""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    active_seps = separators if separators is not None else ["\n\n", "\n", " ", ""]
    sep = active_seps[0]
    remaining_seps = active_seps[1:]

    if sep == "":
        step = max(1, chunk_size - chunk_overlap)
        return [text[i : i + chunk_size] for i in range(0, len(text), step) if text[i : i + chunk_size].strip()]

    parts = text.split(sep)
    chunks: List[str] = []
    current = ""

    for part in parts:
        candidate = f"{current}{sep}{part}" if current else part
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current.strip():
            chunks.append(current)
            tail = current[-chunk_overlap:] if chunk_overlap > 0 else ""
            current = f"{tail}{sep}{part}".strip() if tail else part
        else:
            current = part

        if len(current) > chunk_size and remaining_seps:
            sub_chunks = _fallback_recursive_split(current, chunk_size, chunk_overlap, remaining_seps)
            if sub_chunks:
                chunks.extend(sub_chunks[:-1])
                current = sub_chunks[-1]

    if current.strip():
        chunks.append(current)

    return chunks


def split_documents(
    documents: List[DocumentType],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[DocumentType]:
    """Split loaded documents into overlapping chunks for embedding and retrieval."""
    if not documents:
        return []
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    except ImportError:
        try:
            from langchain.text_splitter import RecursiveCharacterTextSplitter  # type: ignore
        except ImportError:
            RecursiveCharacterTextSplitter = None  # type: ignore

    if RecursiveCharacterTextSplitter is not None:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            is_separator_regex=False,
        )
        chunks = splitter.split_documents(documents)
    else:
        chunks = []
        for doc in documents:
            for idx, piece in enumerate(
                _fallback_recursive_split(doc.page_content, chunk_size, chunk_overlap)
            ):
                meta = dict(doc.metadata)
                meta["chunk_index"] = idx
                chunks.append(_make_document(page_content=piece, metadata=meta))

    for idx, chunk in enumerate(chunks):
        chunk.metadata.setdefault("chunk_index", idx)

    logger.info("Split %d document(s) into %d chunk(s)", len(documents), len(chunks))
    return chunks
