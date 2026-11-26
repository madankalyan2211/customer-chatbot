"""CLI utility to ingest knowledge-base documents and run interactive or one-shot queries."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.pipeline import RAGPipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest Customer Support documents and query the RAG + MCP pipeline."
    )
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Re-index documents from the configured DATA_DIR.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Optional directory override for ingestion.",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Run a single support query and print the JSON result.",
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=4,
        help="Maximum retrieved chunks to return.",
    )
    args = parser.parse_args()

    pipeline = RAGPipeline()

    if args.ingest:
        summary = pipeline.ingest_directory(args.data_dir)
        print(f"Ingestion summary: {json.dumps(summary, indent=2)}")

    if args.query:
        result = pipeline.process_query_sync(args.query, max_results=args.max_results)
        print(json.dumps(result, indent=2))
    elif not args.ingest:
        print(
            f"RAGPipeline ready (backend={pipeline.vector_store.backend_name}, "
            f"chunks={pipeline.vector_store.count()})."
        )
        print("Pass --query 'How do I reset the Model X printer?' to test retrieval.")


if __name__ == "__main__":
    main()
