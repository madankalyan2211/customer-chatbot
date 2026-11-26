"""Vector store abstraction supporting ChromaDB + HuggingFace and an offline TF-IDF fallback."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.ingestion import DocumentType, SimpleDocument

logger = logging.getLogger(__name__)

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


@dataclass
class RetrievedChunk:
    """Represents a retrieved document chunk paired with its similarity score."""

    content: str
    metadata: Dict[str, Any]
    score: float


def _tokenize(text: str) -> List[str]:
    """Lowercase alphanumeric tokenizer for local TF-IDF retrieval."""
    return TOKEN_PATTERN.findall(text.lower())


def _chunk_id(content: str, metadata: Dict[str, Any]) -> str:
    """Create a deterministic ID so re-ingesting identical chunks stays idempotent."""
    raw = f"{metadata.get('source', '')}:{metadata.get('chunk_index', '')}:{content}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


class BaseVectorStore:
    """Common interface implemented by Chroma and local TF-IDF vector stores."""

    backend_name: str = "base"

    def add_documents(self, chunks: List[DocumentType]) -> int:
        raise NotImplementedError

    def delete_by_source(self, source_path: str) -> int:
        raise NotImplementedError

    def similarity_search(
        self,
        query: str,
        k: int = 3,
        doc_type: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        raise NotImplementedError

    def count(self) -> int:
        raise NotImplementedError

    def list_doc_types(self) -> List[str]:
        raise NotImplementedError


class LocalTFIDFVectorStore(BaseVectorStore):
    """Persistent, zero-dependency TF-IDF + cosine similarity store for offline execution."""

    backend_name = "local_tfidf"

    def __init__(self, persist_dir: str, collection_name: str) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.index_file = self.persist_dir / f"{collection_name}_local.json"
        self._records: List[Dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if self.index_file.exists():
            try:
                self._records = json.loads(self.index_file.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                self._records = []

    def _save(self) -> None:
        self.index_file.write_text(
            json.dumps(self._records, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def add_documents(self, chunks: List[DocumentType]) -> int:
        if not chunks:
            return 0

        existing_ids = {rec["id"] for rec in self._records}
        added = 0
        for chunk in chunks:
            cid = _chunk_id(chunk.page_content, chunk.metadata)
            if cid in existing_ids:
                continue
            self._records.append(
                {
                    "id": cid,
                    "content": chunk.page_content,
                    "metadata": dict(chunk.metadata),
                }
            )
            existing_ids.add(cid)
            added += 1

        if added:
            self._save()
        return added

    def delete_by_source(self, source_path: str) -> int:
        before = len(self._records)
        self._records = [
            rec
            for rec in self._records
            if rec.get("metadata", {}).get("source_path") != source_path
            and rec.get("metadata", {}).get("source") != source_path
        ]
        removed = before - len(self._records)
        if removed:
            self._save()
        return removed

    def similarity_search(
        self,
        query: str,
        k: int = 3,
        doc_type: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        candidates = [
            rec
            for rec in self._records
            if doc_type is None or rec.get("metadata", {}).get("doc_type") == doc_type
        ]
        if not candidates:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        doc_tokens_list = [_tokenize(rec["content"]) for rec in candidates]
        n_docs = len(candidates)

        df: Counter[str] = Counter()
        for tokens in doc_tokens_list:
            df.update(set(tokens))

        def tfidf_vector(tokens: List[str]) -> Dict[str, float]:
            tf = Counter(tokens)
            total = max(len(tokens), 1)
            return {
                term: (count / total) * (math.log((1 + n_docs) / (1 + df[term])) + 1.0)
                for term, count in tf.items()
            }

        q_vec = tfidf_vector(query_tokens)
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        scored: List[RetrievedChunk] = []
        for rec, doc_tokens in zip(candidates, doc_tokens_list):
            d_vec = tfidf_vector(doc_tokens)
            d_norm = math.sqrt(sum(v * v for v in d_vec.values())) or 1.0
            dot = sum(q_vec[t] * d_vec[t] for t in q_vec if t in d_vec)
            cosine = dot / (q_norm * d_norm)
            if cosine > 0.0:
                scored.append(
                    RetrievedChunk(
                        content=rec["content"],
                        metadata=rec["metadata"],
                        score=round(min(max(cosine, 0.0), 1.0), 4),
                    )
                )

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:k]

    def count(self) -> int:
        return len(self._records)

    def list_doc_types(self) -> List[str]:
        return sorted(
            {
                str(rec.get("metadata", {}).get("doc_type", "general"))
                for rec in self._records
            }
        )


class ChromaVectorStore(BaseVectorStore):
    """Persistent ChromaDB + HuggingFace sentence-transformers vector store."""

    backend_name = "chromadb"

    def __init__(
        self,
        persist_dir: str,
        collection_name: str,
        embedding_model: str,
        embedding_device: str = "cpu",
    ) -> None:
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        try:
            from langchain_huggingface import HuggingFaceEmbeddings  # type: ignore
        except ImportError:
            from langchain_community.embeddings import HuggingFaceEmbeddings

        from langchain_community.vectorstores import Chroma

        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": embedding_device},
            encode_kwargs={"normalize_embeddings": False},
        )

        existing = [c.name for c in self._client.list_collections()]
        if collection_name not in existing:
            self._collection = self._client.create_collection(collection_name)
        else:
            self._collection = self._client.get_collection(collection_name)

        self._store = Chroma(
            client=self._client,
            collection_name=collection_name,
            embedding_function=self._embeddings,
        )

    def add_documents(self, chunks: List[DocumentType]) -> int:
        if not chunks:
            return 0
        ids = [_chunk_id(c.page_content, c.metadata) for c in chunks]
        self._store.add_documents(documents=chunks, ids=ids)
        return len(chunks)

    def delete_by_source(self, source_path: str) -> int:
        existing = self._collection.get(where={"source_path": source_path}, include=[])
        ids = existing.get("ids") or []
        if ids:
            self._collection.delete(ids=ids)
        return len(ids)

    def similarity_search(
        self,
        query: str,
        k: int = 3,
        doc_type: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        search_kwargs: Dict[str, Any] = {}
        if doc_type is not None:
            search_kwargs["filter"] = {"doc_type": doc_type}

        results = self._store.similarity_search_with_score(
            query, k=k, **search_kwargs
        )
        return [
            RetrievedChunk(
                content=doc.page_content,
                metadata=dict(doc.metadata),
                # Convert Chroma L2 distance (0 = exact match) to a bounded (0, 1] similarity score.
                score=round(1.0 / (1.0 + max(float(distance), 0.0)), 4),
            )
            for doc, distance in results
        ]

    def count(self) -> int:
        return self._collection.count()

    def list_doc_types(self) -> List[str]:
        data = self._collection.get(include=["metadatas"])
        metadatas = data.get("metadatas") or []
        return sorted({str(m.get("doc_type", "general")) for m in metadatas if m})


def create_vector_store(
    persist_dir: str,
    collection_name: str,
    embedding_model: str,
    embedding_device: str = "cpu",
    backend: str = "auto",
) -> BaseVectorStore:
    """Create the requested vector store backend, falling back cleanly if Chroma is unavailable."""
    if backend == "local":
        return LocalTFIDFVectorStore(persist_dir=persist_dir, collection_name=collection_name)

    try:
        return ChromaVectorStore(
            persist_dir=persist_dir,
            collection_name=collection_name,
            embedding_model=embedding_model,
            embedding_device=embedding_device,
        )
    except ImportError as exc:
        logger.warning(
            "ChromaDB package not installed (%s); using LocalTFIDFVectorStore fallback.",
            exc,
        )
        return LocalTFIDFVectorStore(persist_dir=persist_dir, collection_name=collection_name)
    except Exception as exc:  # noqa: BLE001
        if backend == "chroma":
            raise
        logger.warning(
            "ChromaDB/HuggingFace unavailable (%s); using LocalTFIDFVectorStore fallback.",
            exc,
        )
        return LocalTFIDFVectorStore(persist_dir=persist_dir, collection_name=collection_name)


def build_chunks_from_texts(texts: List[str], doc_type: str, source: str) -> List[SimpleDocument]:
    """Utility helper to construct Document chunks directly in tests or scripts."""
    return [
        SimpleDocument(
            page_content=text,
            metadata={"source": source, "doc_type": doc_type, "chunk_index": idx},
        )
        for idx, text in enumerate(texts)
    ]
