"""Multi-Contextual Prompting (MCP) retriever and prompt builder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from app.vector_store import BaseVectorStore, RetrievedChunk

DEFAULT_CONTEXT_FACETS = (
    "product_manual",
    "troubleshooting_guide",
    "warranty_info",
)

FACET_LABELS: Dict[str, str] = {
    "product_manual": "Product Manual",
    "troubleshooting_guide": "Troubleshooting Guide",
    "warranty_info": "Warranty Information",
    "general": "General Knowledge Base",
}


@dataclass
class MCPContextBundle:
    """Holds per-facet retrieved chunks, ambiguity signals, and formatted MCP prompt."""

    query: str
    contexts_by_facet: Dict[str, List[RetrievedChunk]]
    all_chunks: List[RetrievedChunk]
    is_ambiguous: bool
    has_relevant_results: bool
    prompt: str


def is_ambiguous_query(query: str) -> bool:
    """Detect overly short or underspecified queries that may need clarification."""
    tokens = [tok for tok in query.strip().split() if len(tok) > 1]
    return len(tokens) < 2


def format_docs(chunks: List[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit source and facet citations."""
    if not chunks:
        return "No relevant excerpts found in this knowledge base."

    blocks = []
    for idx, chunk in enumerate(chunks, start=1):
        source = chunk.metadata.get("source", "unknown")
        doc_type = FACET_LABELS.get(chunk.metadata.get("doc_type", "general"), "General")
        blocks.append(f"[{idx}] ({doc_type} - {source}, score={chunk.score:.2f})\n{chunk.content.strip()}")
    return "\n\n".join(blocks)


class MCPRetriever:
    """Queries multiple knowledge-base facets independently and builds a synthesized prompt."""

    def __init__(
        self,
        vector_store: BaseVectorStore,
        facets: Optional[List[str]] = None,
        top_k_per_facet: int = 2,
        min_relevance_score: float = 0.15,
    ) -> None:
        self.vector_store = vector_store
        self.facets = list(facets) if facets else list(DEFAULT_CONTEXT_FACETS)
        self.top_k_per_facet = top_k_per_facet
        self.min_relevance_score = min_relevance_score

    def retrieve(
        self,
        query: str,
        max_results: int = 6,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> MCPContextBundle:
        """Retrieve chunks across each facet, deduplicate, and assemble an MCP prompt."""
        available_facets = set(self.vector_store.list_doc_types())
        target_facets = [f for f in self.facets if f in available_facets]
        for extra in sorted(available_facets):
            if extra not in target_facets:
                target_facets.append(extra)
        if not target_facets:
            target_facets = ["general"]

        retrieval_query = query
        if history and len(query.split()) <= 10:
            recent_user_turns = [t["content"] for t in history[-4:] if t.get("role") == "user" and t.get("content")]
            if recent_user_turns:
                retrieval_query = f"{recent_user_turns[-1]} {query}"

        contexts_by_facet: Dict[str, List[RetrievedChunk]] = {}
        seen_contents = set()
        merged_chunks: List[RetrievedChunk] = []

        for facet in target_facets:
            facet_filter = None if facet == "general" and len(target_facets) == 1 else facet
            hits = self.vector_store.similarity_search(
                query=retrieval_query,
                k=self.top_k_per_facet,
                doc_type=facet_filter,
            )
            filtered = [h for h in hits if h.score >= self.min_relevance_score]
            contexts_by_facet[facet] = filtered

            for hit in filtered:
                fingerprint = hit.content.strip()
                if fingerprint not in seen_contents:
                    seen_contents.add(fingerprint)
                    merged_chunks.append(hit)

        merged_chunks.sort(key=lambda item: item.score, reverse=True)
        merged_chunks = merged_chunks[: max(1, max_results)]

        has_relevant = len(merged_chunks) > 0
        ambiguous = is_ambiguous_query(query)
        prompt = self._build_mcp_prompt(query, contexts_by_facet, ambiguous, history)

        return MCPContextBundle(
            query=query,
            contexts_by_facet=contexts_by_facet,
            all_chunks=merged_chunks,
            is_ambiguous=ambiguous,
            has_relevant_results=has_relevant,
            prompt=prompt,
        )

    @staticmethod
    def _build_mcp_prompt(
        query: str,
        contexts_by_facet: Dict[str, List[RetrievedChunk]],
        is_ambiguous: bool,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        """Construct a Multi-Contextual Prompt across all supported devices and recent turns."""
        sections = []
        for facet, chunks in contexts_by_facet.items():
            label = FACET_LABELS.get(facet, facet)
            sections.append(f"### Context: {label}\n{format_docs(chunks)}")

        ambiguity_note = (
            "\nNote: The user's query is very brief/ambiguous; provide the closest verified answer "
            "and ask which TechGear device or error code they mean."
            if is_ambiguous
            else ""
        )

        history_block = ""
        if history:
            recent = history[-6:]
            formatted_turns = "\n".join(
                f"{'Customer' if t.get('role') == 'user' else 'Assistant'}: {str(t.get('content', ''))[:400]}"
                for t in recent
                if t.get("content")
            )
            if formatted_turns:
                history_block = f"### Recent Conversation\n{formatted_turns}\n\n"

        context_block = "\n\n".join(sections)
        return (
            "You are a helpful TechGear Customer Support assistant supporting all TechGear devices "
            "(including Model X Printer, AirMesh AX3000 Router, NovaBook 14 Pro Laptop, "
            "CamGuard Pro Camera, and any uploaded product manuals).\n"
            "Synthesize an accurate, step-by-step response tailored to the specific device the customer "
            "is asking about using ONLY the retrieved multi-contextual knowledge base sections below. "
            "If the customer has not specified which device they own and multiple devices apply, "
            "briefly ask which device they are using or summarize by device clearly. "
            "Cite the document source names in brackets (e.g., [product_manual.txt], [warranty_info.md]). "
            "If the contexts do not contain the answer, clearly state what is missing without guessing."
            f"{ambiguity_note}\n\n"
            f"{history_block}"
            f"{context_block}\n\n"
            f"### Customer Question\n{query}\n\n"
            "### Grounded Support Response\n"
        )
