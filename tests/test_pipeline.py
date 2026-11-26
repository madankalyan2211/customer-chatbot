"""Automated tests for the RAG + MCP Customer Support pipeline."""

from __future__ import annotations

import asyncio
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import Settings  # noqa: E402
from app.ingestion import discover_documents, load_documents, split_documents  # noqa: E402
from app.pipeline import RAGPipeline  # noqa: E402


class TestRAGMCPPipeline(unittest.TestCase):
    """Verify ingestion, chunking, MCP retrieval, edge cases, and async execution."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.data_dir = str(ROOT_DIR / "data")
        self.settings = Settings(
            data_dir=self.data_dir,
            chroma_path=self.temp_dir.name,
            collection_name="test_support_docs",
            vector_backend="local",
            llm_provider="extractive",
            chunk_size=1000,
            chunk_overlap=200,
            top_k_per_context=2,
            min_relevance_score=0.10,
        )
        self.pipeline = RAGPipeline(settings=self.settings)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_document_discovery_and_metadata(self) -> None:
        files = discover_documents(self.data_dir)
        self.assertEqual(len(files), 3)

        docs = load_documents(files + ["/tmp/ignored.exe"])
        doc_types = {d.metadata["doc_type"] for d in docs}
        self.assertEqual(
            doc_types,
            {"product_manual", "troubleshooting_guide", "warranty_info"},
        )

    def test_splitting_respects_chunk_size_and_validation(self) -> None:
        docs = load_documents(discover_documents(self.data_dir))
        chunks = split_documents(docs, chunk_size=600, chunk_overlap=100)
        self.assertGreater(len(chunks), 3)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.page_content), 650)

        with self.assertRaises(ValueError):
            split_documents(docs, chunk_size=200, chunk_overlap=200)

    def test_idempotent_ingestion(self) -> None:
        initial_count = self.pipeline.vector_store.count()
        self.assertGreater(initial_count, 0)

        second_run = self.pipeline.ingest_directory(self.data_dir)
        self.assertEqual(second_run["chunks_added"], 0)
        self.assertEqual(second_run["total_chunks"], initial_count)

    def test_reset_query_retrieves_manual_and_troubleshooting(self) -> None:
        result = self.pipeline.process_query_sync("How do I reset the Model X printer?")
        self.assertIn("product_manual.txt", result["sources"])
        self.assertIn("Full Factory Reset", result["answer"])
        self.assertGreater(result["confidence"], 0.1)

    def test_multi_context_query_spans_facets(self) -> None:
        result = self.pipeline.process_query_sync(
            "Error E09 fuser overheat warranty repair and reset",
            max_results=6,
        )
        self.assertIn("troubleshooting_guide.txt", result["sources"])
        self.assertIn("warranty_info.md", result["sources"])
        self.assertGreaterEqual(len(result["citations"]), 2)

    def test_no_results_edge_case(self) -> None:
        result = self.pipeline.process_query_sync(
            "quantum entanglement cryptocurrency mining specification"
        )
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["confidence"], 0.0)
        self.assertIn("could not find relevant details", result["answer"].lower())

    def test_ambiguous_and_empty_query_edge_cases(self) -> None:
        ambiguous = self.pipeline.process_query_sync("warranty")
        self.assertIn("brief", ambiguous["answer"].lower())

        with self.assertRaises(ValueError):
            self.pipeline.process_query_sync("   ")

    def test_async_process_query(self) -> None:
        result = asyncio.run(
            self.pipeline.process_query("What is the warranty period for the Model X printer?")
        )
        self.assertIn("warranty_info.md", result["sources"])
        self.assertIn("2 years", result["answer"])

    def test_frontend_static_assets_exist(self) -> None:
        static_dir = ROOT_DIR / "app" / "static"
        index_html = (static_dir / "index.html").read_text(encoding="utf-8")
        styles_css = (static_dir / "styles.css").read_text(encoding="utf-8")
        app_js = (static_dir / "app.js").read_text(encoding="utf-8")

        self.assertIn("/static/styles.css", index_html)
        self.assertIn("/static/app.js", index_html)
        self.assertIn("Hello! How can I help you today?", index_html)
        self.assertIn("AI responses may not always be accurate.", index_html)
        self.assertIn('placeholder="Ask anything..."', index_html)
        self.assertIn("#FCFCFD", styles_css)
        self.assertIn("#F7F7F8", styles_css)
        self.assertIn(".composer-card", styles_css)
        self.assertIn('fetch("/query"', app_js)
        self.assertIn('fetch("/health")', app_js)
        self.assertIn("renderMarkdown", app_js)
        self.assertIn("regenerateAt", app_js)
        self.assertIn('fetch("/query/stream"', app_js)
        self.assertIn('fetch("/upload"', app_js)

    def test_realtime_sync_replaces_updated_documents(self) -> None:
        with tempfile.TemporaryDirectory() as kb_dir, tempfile.TemporaryDirectory() as db_dir:
            doc_path = Path(kb_dir) / "product_manual.txt"
            doc_path.write_text(
                "Model X Firmware 1.0 uses port 9100 for raw printing.",
                encoding="utf-8",
            )
            rt_settings = Settings(
                data_dir=kb_dir,
                chroma_path=db_dir,
                collection_name="rt_test",
                vector_backend="local",
                llm_provider="extractive",
                enable_live_watcher=False,
            )
            rt_pipe = RAGPipeline(settings=rt_settings)
            res1 = rt_pipe.process_query_sync("Which port does Model X firmware use?")
            self.assertIn("9100", res1["answer"])

            # Simulate real-time file modification + new upload
            doc_path.write_text(
                "Model X Firmware 2.0 updated raw printing to port 9200.",
                encoding="utf-8",
            )
            sync_info = rt_pipe.sync_directory()
            self.assertEqual(sync_info["files_updated"], 1)
            res2 = rt_pipe.process_query_sync("Which port does Model X firmware use?")
            self.assertIn("9200", res2["answer"])
            self.assertNotIn("9100", res2["answer"])

            upload_info = rt_pipe.ingest_uploaded_file(
                "warranty_update.md",
                b"Extended Care++ adds 5 year hardware replacement coverage.",
            )
            self.assertGreater(upload_info["chunks_added"], 0)
            res3 = rt_pipe.process_query_sync("What does Extended Care++ cover?")
            self.assertIn("5 year", res3["answer"])

    def test_realtime_async_stream_query(self) -> None:
        async def collect():
            events = []
            async for item in self.pipeline.stream_query("How do I reset the Model X printer?"):
                events.append(item)
            return events

        events = asyncio.run(collect())
        event_names = [e["event"] for e in events]
        self.assertEqual(event_names[0], "retrieval")
        self.assertIn("token", event_names)
        self.assertEqual(event_names[-1], "done")
        full_text = "".join(e["data"]["token"] for e in events if e["event"] == "token")
        self.assertIn("Full Factory Reset", full_text)

    def test_multi_device_queries_and_followup_context(self) -> None:
        router_res = self.pipeline.process_query_sync("How do I reset the AirMesh AX3000 router?")
        self.assertIn("8 seconds", router_res["answer"])

        laptop_res = self.pipeline.process_query_sync("NovaBook 14 Pro not charging over USB-C")
        self.assertIn("65W", laptop_res["answer"])

        cam_res = self.pipeline.process_query_sync("CamGuard Pro offline Wi-Fi pairing 2.4 GHz")
        self.assertIn("2.4 GHz", cam_res["answer"])

        followup_res = self.pipeline.process_query_sync(
            "What is its warranty?",
            history=[{"role": "user", "content": "Tell me about the AirMesh AX3000 router"}],
        )
        self.assertIn("warranty_info.md", followup_res["sources"])
        self.assertIn("3 years", followup_res["answer"])

    def test_general_question_calls_llm_when_no_kb_match(self) -> None:
        from unittest.mock import patch
        from app.llm_client import HybridLLMClient
        from app.mcp_retriever import MCPContextBundle

        gemini_settings = Settings(llm_provider="gemini", gemini_api_key="dummy-key")
        client = HybridLLMClient(gemini_settings)
        bundle = MCPContextBundle(
            query="Who is Mahesh Babu?",
            contexts_by_facet={},
            all_chunks=[],
            is_ambiguous=False,
            has_relevant_results=False,
            prompt="Answer naturally: Who is Mahesh Babu?",
        )
        with patch.object(
            client,
            "_stream_gemini",
            return_value=iter([{"model": "gemini-flash-lite-latest"}, {"token": "Mahesh Babu is an Indian actor."}]),
        ):
            res = client.generate(bundle)
        self.assertEqual(res["provider"], "gemini:gemini-flash-lite-latest")
        self.assertIn("Indian actor", res["answer"])

    def test_topic_aware_followups_no_hardcoded_products(self) -> None:
        from app.llm_client import HybridLLMClient

        offline_client = HybridLLMClient(Settings(llm_provider="extractive"))
        self.assertEqual(offline_client.generate_followups("hi", "Hello!"), [])

        followups = offline_client.generate_followups("Who is Mahesh Babu?", "Mahesh Babu is an Indian actor.")
        self.assertTrue(len(followups) >= 2)
        joined = " ".join(followups).lower()
        self.assertIn("mahesh babu", joined)
        self.assertNotIn("novabook", joined)
        self.assertNotIn("airmesh", joined)


if __name__ == "__main__":
    unittest.main(verbosity=2)
