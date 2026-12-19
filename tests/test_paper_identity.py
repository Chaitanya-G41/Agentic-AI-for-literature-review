import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

import pymupdf
import server
from src.agents.comparative import generate_heuristic_comparative_analysis
from src.agents.extraction import run_extraction_agent
from src.agents.memory_store import GlobalMemoryStore
from src.agents.summarizer import run_summarizer_agent
from src.ingestion.parser import parse_pdf_file
from src.paper_identity import read_schema


class IdentityTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pdf = self.root / "pdf_corpus"
        self.enterContext(patch.multiple(server, DATA_DIR=str(self.root),
            PDF_DIR=str(self.pdf), SCHEMAS_DIR=str(self.root), SUMMARIES_DIR=str(self.root)))
        self.enterContext(patch("src.ingestion.parser.FIGURES_BASE_DIR", str(self.root / "figures")))

    def upload(self, name, data):
        request = Mock(headers={}, body=AsyncMock(return_value=data))
        return asyncio.run(server.upload_pdf(request, name))

    def test_upload_to_matrix(self):
        memory = GlobalMemoryStore(str(self.root / "memory.json"))
        self.enterContext(patch("src.agents.summarizer.get_global_memory_store", return_value=memory))
        ids = []
        for name in ["study_one.pdf", "study_two.pdf"]:
            with pymupdf.open() as doc:
                doc.new_page().insert_text((50, 50), "Scientific study " + name)
                data = doc.tobytes()
            record = self.upload(name, data)
            self.assertEqual(record, self.upload("renamed.pdf", data))
            key = record["paper_id"]
            ids.append(key)
            path = Path(server.stream_pdf(key).path)
            self.assertEqual(path.read_bytes(), data)
            parsed = parse_pdf_file(str(path), use_grobid_if_available=False)
            self.assertEqual(parsed["paper_id"], key)
            source = self.root / f"{key}_parsed.json"
            source.write_text(json.dumps(parsed), encoding="utf-8")
            model = Mock(keys=["fake"], last_provider="fake", last_used_model="fake")
            model.generate_structured_json.return_value = dict(paper_id="N/A", paper_title=name,
                core_problem="Problem", methodology_summary="Method", empirical_results="Results",
                explicit_limitations="Limited data")
            schema = run_extraction_agent(source, self.root, model)
            self.assertEqual(schema.generation_mode, "GENUINE_LLM")
            self.assertEqual(schema.paper_id, key)
            run_summarizer_agent(self.root / f"{key}_schema.json", self.root)
        self.assertEqual(len(set(ids)), 2)
        self.assertEqual(server._get_active_corpus_ids(), ids)
        saved = GlobalMemoryStore(str(self.root / "memory.json"))
        matrix = generate_heuristic_comparative_analysis(saved.get_all_summaries())
        self.assertEqual([row.grounded_citation for row in matrix.methodology_comparison],
                         [f"[{key}]" for key in ids])
        for key in ids:
            self.assertIn(f"[{key}]", matrix.markdown_comparison_report)

    def test_legacy_pair_and_conflict(self):
        path = self.root / "2306.08326_schema.json"
        path.write_text('{"paper_id":"N/A"}', encoding="utf-8")
        parsed = self.root / "2306.08326_parsed.json"
        parsed.write_text('{"paper_id":"2306.08326"}', encoding="utf-8")
        with path.open() as stream:
            self.assertEqual(read_schema(stream)["paper_id"], "2306.08326")
        parsed.write_text('{"paper_id":"other"}', encoding="utf-8")
        with path.open() as stream, self.assertRaises(ValueError):
            read_schema(stream)
