"""End-to-end Real-Time RAG + MCP Customer Support pipeline with live file watching and SSE streaming."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

from app.config import Settings, get_settings
from app.ingestion import (
    SUPPORTED_EXTENSIONS,
    discover_documents,
    load_documents,
    split_documents,
)
from app.llm_client import HybridLLMClient
from app.mcp_retriever import MCPContextBundle, MCPRetriever
from app.vector_store import BaseVectorStore, create_vector_store

logger = logging.getLogger(__name__)


class RAGPipeline:
    """Orchestrates live ingestion, MCP retrieval, and streaming/sync LLM synthesis."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._index_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._watcher_thread: Optional[threading.Thread] = None
        self._snapshots_file = Path(self.settings.chroma_path) / ".kb_snapshots.json"
        self._file_snapshots: Dict[str, Tuple[int, int]] = self._load_snapshots()

        self.vector_store: BaseVectorStore = create_vector_store(
            persist_dir=self.settings.chroma_path,
            collection_name=self.settings.collection_name,
            embedding_model=self.settings.embedding_model,
            embedding_device=self.settings.embedding_device,
            backend=self.settings.vector_backend,
        )
        self.retriever = MCPRetriever(
            vector_store=self.vector_store,
            top_k_per_facet=self.settings.top_k_per_context,
            min_relevance_score=self.settings.min_relevance_score,
        )
        self.llm = HybridLLMClient(self.settings)

        if self.vector_store.count() == 0:
            self.ingest_directory(self.settings.data_dir)
        else:
            self.sync_directory(self.settings.data_dir)

    def _load_snapshots(self) -> Dict[str, Tuple[int, int]]:
        if self._snapshots_file.exists():
            try:
                raw = json.loads(self._snapshots_file.read_text(encoding="utf-8"))
                return {k: (int(v[0]), int(v[1])) for k, v in raw.items()}
            except (json.JSONDecodeError, OSError, TypeError, ValueError):
                return {}
        return {}

    def _save_snapshots(self) -> None:
        try:
            self._snapshots_file.parent.mkdir(parents=True, exist_ok=True)
            self._snapshots_file.write_text(
                json.dumps({k: list(v) for k, v in self._file_snapshots.items()}),
                encoding="utf-8",
            )
        except OSError:
            pass

    @staticmethod
    def _scan_snapshots(directory: str) -> Dict[str, Tuple[int, int]]:
        snapshots: Dict[str, Tuple[int, int]] = {}
        for path in discover_documents(directory):
            try:
                stat = Path(path).stat()
                snapshots[path] = (stat.st_mtime_ns, stat.st_size)
            except OSError:
                continue
        return snapshots

    def ingest_directory(self, directory: Optional[str] = None) -> Dict[str, Any]:
        """Discover, load, split, and index all supported documents in ``directory``."""
        target_dir = directory or self.settings.data_dir
        with self._index_lock:
            file_paths = discover_documents(target_dir)
            if not file_paths:
                return {"files_found": 0, "chunks_added": 0, "total_chunks": self.vector_store.count()}

            raw_docs = load_documents(file_paths)
            chunks = split_documents(
                raw_docs,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
            )
            added = self.vector_store.add_documents(chunks)
            if target_dir == self.settings.data_dir:
                self._file_snapshots = self._scan_snapshots(target_dir)
                self._save_snapshots()
            return {
                "files_found": len(file_paths),
                "chunks_added": added,
                "total_chunks": self.vector_store.count(),
            }

    def sync_directory(self, directory: Optional[str] = None) -> Dict[str, Any]:
        """Incrementally add, update, or remove changed files in real time."""
        target_dir = directory or self.settings.data_dir
        with self._index_lock:
            current = self._scan_snapshots(target_dir)
            previous = self._file_snapshots

            removed_paths = [p for p in previous if p not in current]
            changed_paths = [p for p, snap in current.items() if previous.get(p) != snap]

            removed_chunks = 0
            added_chunks = 0

            for path in removed_paths:
                removed_chunks += self.vector_store.delete_by_source(path)

            for path in changed_paths:
                removed_chunks += self.vector_store.delete_by_source(path)
                docs = load_documents([path])
                chunks = split_documents(
                    docs,
                    chunk_size=self.settings.chunk_size,
                    chunk_overlap=self.settings.chunk_overlap,
                )
                added_chunks += self.vector_store.add_documents(chunks)

            self._file_snapshots = current
            self._save_snapshots()
            return {
                "files_updated": len(changed_paths),
                "files_removed": len(removed_paths),
                "chunks_removed": removed_chunks,
                "chunks_added": added_chunks,
                "total_chunks": self.vector_store.count(),
            }

    def ingest_uploaded_file(self, filename: str, raw_bytes: bytes) -> Dict[str, Any]:
        """Save an uploaded document inside DATA_DIR and immediately index it."""
        safe_name = Path(filename).name
        if not safe_name:
            raise ValueError("Invalid filename.")
        ext = Path(safe_name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type '{ext}'. Supported: .pdf, .txt, .md")

        data_root = Path(self.settings.data_dir)
        data_root.mkdir(parents=True, exist_ok=True)
        dest = (data_root / safe_name).resolve()
        if data_root.resolve() not in dest.parents and dest != data_root.resolve():
            raise ValueError("Invalid upload path.")

        dest.write_bytes(raw_bytes)
        sync_result = self.sync_directory(self.settings.data_dir)
        return {
            "filename": safe_name,
            "chunks_added": sync_result["chunks_added"],
            "total_chunks": sync_result["total_chunks"],
        }

    def start_watcher(self) -> None:
        """Start the background live-ingestion polling thread if enabled."""
        if not self.settings.enable_live_watcher:
            return
        if self._watcher_thread and self._watcher_thread.is_alive():
            return

        self._stop_event.clear()

        def _watch_loop() -> None:
            interval = max(0.5, float(self.settings.watch_interval_seconds))
            while not self._stop_event.wait(interval):
                try:
                    result = self.sync_directory(self.settings.data_dir)
                    if result["files_updated"] or result["files_removed"]:
                        logger.info("Live KB sync applied: %s", result)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Live KB sync error: %s", exc)

        self._watcher_thread = threading.Thread(
            target=_watch_loop,
            name="rag-kb-watcher",
            daemon=True,
        )
        self._watcher_thread.start()

    def stop_watcher(self) -> None:
        """Signal the background file watcher to stop cleanly."""
        self._stop_event.set()
        if self._watcher_thread and self._watcher_thread.is_alive():
            self._watcher_thread.join(timeout=1.5)

    def _format_retrieval_metadata(self, bundle: MCPContextBundle) -> Dict[str, Any]:
        sources: List[str] = []
        citations: List[Dict[str, Any]] = []
        for chunk in bundle.all_chunks:
            src = str(chunk.metadata.get("source", "unknown"))
            if src not in sources:
                sources.append(src)
            citations.append(
                {
                    "source": src,
                    "doc_type": str(chunk.metadata.get("doc_type", "general")),
                    "score": chunk.score,
                    "excerpt": chunk.content[:220].strip(),
                }
            )

        confidence = (
            round(sum(c.score for c in bundle.all_chunks) / len(bundle.all_chunks), 4)
            if bundle.all_chunks
            else 0.0
        )
        return {
            "sources": sources,
            "citations": citations,
            "confidence": confidence,
            "vector_backend": self.vector_store.backend_name,
        }

    def process_query_sync(
        self,
        query: str,
        max_results: int = 6,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """Run retrieval and synthesis synchronously."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Query must not be empty.")

        bundle = self.retriever.retrieve(cleaned, max_results=max_results, history=history)
        generated = self.llm.generate(bundle)
        meta = self._format_retrieval_metadata(bundle)

        return {
            "query": cleaned,
            "answer": generated["answer"],
            "sources": meta["sources"],
            "citations": meta["citations"],
            "confidence": meta["confidence"],
            "llm_provider": generated["provider"],
            "vector_backend": meta["vector_backend"],
        }

    async def process_query(
        self,
        query: str,
        max_results: int = 6,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """Async wrapper suitable for FastAPI endpoints without blocking the event loop."""
        return await asyncio.to_thread(self.process_query_sync, query, max_results, history)

    async def stream_query(
        self,
        query: str,
        max_results: int = 6,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        """Retrieve MCP contexts immediately, then stream generated tokens asynchronously."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Query must not be empty.")

        bundle = await asyncio.to_thread(
            self.retriever.retrieve,
            cleaned,
            max_results,
            history,
        )
        meta = self._format_retrieval_metadata(bundle)
        yield {"event": "retrieval", "data": meta}

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Optional[Dict[str, Any]]] = asyncio.Queue()

        def _produce() -> None:
            try:
                for item in self.llm.stream_generate(bundle):
                    loop.call_soon_threadsafe(queue.put_nowait, item)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        producer = threading.Thread(target=_produce, daemon=True)
        producer.start()

        final_provider = "extractive_offline"
        while True:
            item = await queue.get()
            if item is None:
                break
            if "token" in item:
                yield {"event": "token", "data": {"token": item["token"]}}
            if item.get("done"):
                final_provider = str(item.get("provider", final_provider))

        yield {
            "event": "done",
            "data": {
                "query": cleaned,
                "sources": meta["sources"],
                "citations": meta["citations"],
                "confidence": meta["confidence"],
                "llm_provider": final_provider,
                "vector_backend": meta["vector_backend"],
            },
        }
