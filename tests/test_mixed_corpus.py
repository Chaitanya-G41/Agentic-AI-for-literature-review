import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

import pymupdf
import requests
import server
from fastapi.testclient import TestClient
from src.agents.comparative import generate_heuristic_comparative_analysis
from src.agents.memory_store import GlobalMemoryStore
from src.agents.summarizer import run_summarizer_agent
from src.ingestion.screening_agent import RelevanceScreeningAgent


def pdf_bytes(text):
    with pymupdf.open() as document:
        document.new_page().insert_text((40, 40), text)
        return document.tobytes()


class MixedCorpusTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.pdfs = self.root / "pdf_corpus"
        self.pdfs.mkdir()
        self.enterContext(patch.multiple(server, DATA_DIR=str(self.root), PDF_DIR=str(self.pdfs),
            SCHEMAS_DIR=str(self.root), SUMMARIES_DIR=str(self.root)))
        self.content = pdf_bytes("Example scientific evidence")
        self.other = pdf_bytes("Different scientific evidence")

    def upload(self, name="study_one.pdf", content=None):
        request = Mock(headers={}, body=AsyncMock(return_value=content or self.content))
        return asyncio.run(server.upload_pdf(request, name))

    def download(self, papers, content=None, allow_versions=False):
        def fake(candidates, output_dir):
            key = candidates[0]["arxiv_id"]
            if key == "2301.00002":
                return []
            path = Path(output_dir) / f"{key}_example.pdf"
            path.write_bytes(content or self.other)
            return [str(path)]
        with patch.object(RelevanceScreeningAgent, "download_papers", side_effect=fake):
            return server.download_selected(server.DownloadRequest(papers=[{"arxiv_id": p} for p in papers],
                query="Scientific evidence", allow_versions=allow_versions))

    def test_both_orders_and_topic(self):
        for upload_first in (True, False):
            server.clear_corpus_api()
            if upload_first:
                local = self.upload()
                self.download(["2301.00001"])
            else:
                self.download(["2301.00001"])
                local = self.upload()
            review = server.get_review()
            self.assertEqual(set(review["active_paper_ids"]), {local["paper_id"], "2301.00001"})
            self.assertEqual(review["query"], "Scientific evidence")
            self.assertEqual(len(server.get_corpus()["papers"]), 2)
            self.assertEqual(self.upload("renamed.pdf")["paper_id"], local["paper_id"])

    def test_cross_source_duplicate_keeps_sources(self):
        local = self.upload()
        self.download(["2301.00001"], content=self.content)
        review = server.get_review()
        self.assertEqual(review["active_paper_ids"], [local["paper_id"]])
        self.assertEqual({s["type"] for s in review["papers"][local["paper_id"]]["sources"]},
                         {"arxiv", "upload"})
        self.assertEqual(len(list(self.pdfs.glob("*.pdf"))), 1)

    def test_concurrent_additions_and_empty_selection(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            records = list(pool.map(lambda i: self.upload(f"study_{i}.pdf", pdf_bytes(str(i))), range(4)))
        self.assertEqual(len(server._get_active_corpus_ids()), 4)
        for record in records:
            server.update_review(server.ReviewSelection(paper_id=record["paper_id"], included=False))
        self.assertEqual(server._get_active_corpus_ids(), [])
        self.assertEqual(server.get_corpus()["papers"], [])
        self.assertEqual(server._load_paper_schemas(), [])
        with self.assertRaises(server.HTTPException):
            server.run_extraction_agent_api()
        self.assertEqual(len(list(self.pdfs.glob("*.pdf"))), 4)
        server.update_review(server.ReviewSelection(paper_id=records[0]["paper_id"], included=True))
        self.assertEqual(server._get_active_corpus_ids(), [records[0]["paper_id"]])

    def test_partial_failure_and_no_fake_download(self):
        local = self.upload()
        result = self.download(["2301.00001", "2301.00002"])
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["failures"][0]["paper_id"], "2301.00002")
        self.assertIn(local["paper_id"], result["active_ids"])
        with patch("src.ingestion.screening_agent.requests.get", side_effect=requests.Timeout("timeout")):
            self.assertEqual(RelevanceScreeningAgent().download_papers(
                [{"arxiv_id": "2301.99999"}], str(self.pdfs)), [])
        self.assertFalse(list(self.pdfs.glob("2301.99999*")))

    def test_version_requires_confirmation(self):
        self.download(["2301.00001"])
        result = self.download(["2301.00001v2"], content=self.content)
        self.assertTrue(result["failures"][0]["confirmation_required"])
        self.assertEqual(server._get_active_corpus_ids(), ["2301.00001"])
        self.download(["2301.00001v2"], content=self.content, allow_versions=True)
        self.assertEqual(len(server._get_active_corpus_ids()), 2)

    def test_http_selection_and_cache_invalidation(self):
        client = TestClient(server.app)
        response = client.post("/api/upload-pdf?filename=study.pdf", content=self.content)
        self.assertEqual(response.status_code, 200)
        key = response.json()["paper_id"]
        self.assertEqual(client.get("/api/pdf/" + key).content, self.content)
        stale = self.root / "comparative_analysis.json"
        stale.write_text("{}", encoding="utf-8")
        response = client.post("/api/review", json={"query": "New review topic"})
        self.assertEqual(response.json()["query"], "New review topic")
        self.assertFalse(stale.exists())
        self.assertEqual(client.post("/api/upload-pdf?filename=bad.pdf", content=b"bad").status_code, 400)
        client.post("/api/review", json={"paper_id": key, "included": False})
        self.assertEqual(client.get("/api/corpus").json()["papers"], [])
        self.assertEqual(client.get("/api/review").json()["active_paper_ids"], [])
        self.assertEqual(client.post("/api/run-agent/extraction").status_code, 400)

    def test_removed_paper_excluded_from_summaries_and_matrix(self):
        local = self.upload()
        self.download(["2301.00001"])
        memory = GlobalMemoryStore(str(self.root / "memory.json"))
        for key in server._get_active_corpus_ids():
            schema = dict(paper_id=key, paper_title="Example paper", authors=[],
                core_problem="Example", methodology_summary="A measured method",
                empirical_results="Results", explicit_limitations="Limited data")
            (self.root / f"{key}_schema.json").write_text(json.dumps(schema), encoding="utf-8")
        server.update_review(server.ReviewSelection(paper_id=local["paper_id"], included=False))
        with patch("src.agents.summarizer.get_global_memory_store", return_value=memory):
            server.run_summarizer_agent_api()
        matrix = generate_heuristic_comparative_analysis(memory.get_all_summaries())
        self.assertEqual(matrix.paper_ids, ["2301.00001"])
        self.assertEqual([s.paper_id for s in server._load_paper_schemas()], matrix.paper_ids)
        result = Mock(title="Review", full_markdown="Selected evidence", diagrams={}, diagram_data={})
        with patch("src.agents.comparative.run_comparative_analysis", return_value=matrix) as compare, \
             patch("src.agents.research_gap.run_research_gap_agent", return_value={}), \
             patch("src.agents.report_generator.generate_literature_review", return_value=result) as report:
            server.run_report_agent_api()
        compare.assert_called_once_with(target_paper_ids=["2301.00001"])
        self.assertEqual([s.paper_id for s in report.call_args.args[0]], matrix.paper_ids)
        self.assertEqual([s.paper_id for s in report.call_args.args[1]], matrix.paper_ids)
        server.clear_corpus_api()
        self.assertEqual(server._get_active_corpus_ids(), [])
        self.assertEqual(len(list(self.pdfs.glob("*.pdf"))), 2)
