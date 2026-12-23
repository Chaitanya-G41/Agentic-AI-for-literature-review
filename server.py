"""
FastAPI Backend Server for NLP-05 Scholar's Digital Binder
Serves API endpoints for corpus, schemas, comparative analysis, reports, figures, PDF streaming,
and interactive agent execution.
"""

import os
import glob
import json
import re
import time
import datetime
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException, Query, Body, BackgroundTasks, UploadFile, File, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv
from src.paper_identity import pdf_id, read_schema, store_upload
from src.corpus_store import review_lock, read_review, save_review, include_paper
from pathlib import Path
import tempfile
import shutil
import pymupdf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

app = FastAPI(title="Scholar's Digital Binder API", version="1.0.0")

# Enable CORS for local dev
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_DIR = os.path.join(BASE_DIR, "data")
PDF_DIR = os.path.join(DATA_DIR, "pdf_corpus")
SCHEMAS_DIR = os.path.join(DATA_DIR, "extracted_schemas")
SUMMARIES_DIR = os.path.join(DATA_DIR, "summaries")
FIGURES_DIR = os.path.join(DATA_DIR, "figures")
REPORTS_DIR = os.path.join(DATA_DIR, "reports")
FRONTEND_DIST = os.path.join(BASE_DIR, "frontend_v2", "dist")
if not os.path.exists(FRONTEND_DIST):
    FRONTEND_DIST = os.path.join(BASE_DIR, "frontend", "dist")

# Mount figures static folder
if os.path.exists(FIGURES_DIR):
    app.mount("/static/figures", StaticFiles(directory=FIGURES_DIR), name="figures")


class ScreeningRequest(BaseModel):
    query: str
    max_candidates: int = 25
    recency_weight: float = 0.0
    inclusion_criteria: Optional[str] = ""
    exclusion_criteria: Optional[str] = ""
    max_results: Optional[int] = None


class SaveScreeningRequest(BaseModel):
    query: str
    inclusion_criteria: Optional[str] = ""
    exclusion_criteria: Optional[str] = ""
    candidates: List[Dict[str, Any]]


class DownloadRequest(BaseModel):
    allow_versions: bool = False
    papers: List[Dict[str, Any]]
    query: Optional[str] = ""


@app.get("/api/status")
def get_status():
    """Returns server and pipeline status."""
    nv_key = os.environ.get("NVIDIA_API_KEY", "") or os.environ.get("NVAPI_KEY", "")
    gemini_key = os.environ.get("GEMINI_API_KEY", "") or os.environ.get("GOOGLE_API_KEY", "")
    
    pdf_count = len(glob.glob(os.path.join(PDF_DIR, "*.pdf")))
    schema_count = len(glob.glob(os.path.join(SCHEMAS_DIR, "*_schema.json")))
    summary_count = len(glob.glob(os.path.join(SUMMARIES_DIR, "*_summary.json")))
    report_exists = os.path.exists(os.path.join(REPORTS_DIR, "literature_review_report.md"))

    return {
        "status": "ready",
        "nvidia_configured": bool(nv_key.strip()),
        "gemini_configured": bool(gemini_key.strip()),
        "counts": {
            "pdfs": pdf_count,
            "schemas": schema_count,
            "summaries": summary_count,
            "has_report": report_exists
        }
    }


@app.get("/api/grobid-status")
def get_grobid_status():
    """Pings the local GROBID service to report its availability."""
    import urllib.request
    try:
        with urllib.request.urlopen("http://localhost:8070/api/isalive", timeout=2) as r:
            alive = r.status == 200
    except Exception:
        alive = False
    return {"alive": alive, "mode": "GROBID (TEI-XML)" if alive else "PyMuPDF (fallback)"}


@app.get("/api/evaluation-report")
def get_evaluation_report():
    """Returns automated benchmark evaluation scores for the current report."""
    report_path = os.path.join(REPORTS_DIR, "literature_review_report.md")
    if not os.path.exists(report_path):
        return {"available": False, "message": "No report generated yet."}

    with open(report_path, "r", encoding="utf-8") as f:
        report_text = f.read()

    # Citation integrity: count grounded [PAPER_ID] citations in the report
    from eval_benchmark import citation_ids
    citation_refs = citation_ids(report_text, _get_active_corpus_ids())
    schema_files = glob.glob(os.path.join(SCHEMAS_DIR, "*_schema.json"))
    valid_ids = set()
    for sf in schema_files:
        try:
            with open(sf, "r", encoding="utf-8") as f:
                d = read_schema(f)
                pid = d.get("paper_id", "")
                if pid:
                    valid_ids.add(pid)
        except Exception:
            pass

    total_citations = len(citation_refs)
    valid_citations = sum(1 for c in citation_refs if c in valid_ids)
    citation_integrity = round((valid_citations / total_citations * 100) if total_citations else 0, 1)

    # Section coverage: check for required sections
    required_sections = [
        "Executive Summary", "Corpus Overview", "Methodolog",
        "Empirical", "Research Gap", "Strategic Roadmap", "References"
    ]
    sections_found = [s for s in required_sections if s.lower() in report_text.lower()]
    coverage_pct = round(len(sections_found) / len(required_sections) * 100, 1)

    # Word count (excluding code blocks)
    clean_text = re.sub(r"```[\s\S]*?```", "", report_text)
    word_count = len(clean_text.split())

    # Mermaid diagram count
    diagram_count = len(re.findall(r"```mermaid", report_text))

    return {
        "available": True,
        "word_count": word_count,
        "citation_integrity_pct": citation_integrity,
        "total_citations": total_citations,
        "valid_citations": valid_citations,
        "section_coverage_pct": coverage_pct,
        "sections_found": sections_found,
        "sections_required": required_sections,
        "diagram_count": diagram_count,
        "paper_count": len(schema_files),
        "report_chars": len(report_text),
    }


def classify_paradigm(title: str, abstract: str = "") -> Dict[str, str]:
    """Classifies paper into aesthetic pastel badge paradigm."""
    text = f"{title} {abstract}".lower()
    if any(k in text for k in ["react", "reflexion", "reasoning", "reflection", "tree of thought", "deliberate"]):
        return {
            "name": "Reasoning & Reflection",
            "tag": "reasoning",
            "color": "lavender",
            "bg": "#EEF2FF",
            "border": "#818CF8",
            "text": "#4338CA"
        }
    elif any(k in text for k in ["tool", "toolformer", "gorilla", "api", "grounding", "retrieval", "self-rag"]):
        return {
            "name": "Tool & API Grounding",
            "tag": "tools",
            "color": "sage",
            "bg": "#ECFDF5",
            "border": "#34D399",
            "text": "#065F46"
        }
    elif any(k in text for k in ["chatdev", "metagpt", "autogen", "multi-agent", "coordination", "collaborative", "communicative"]):
        return {
            "name": "Multi-Agent Coordination",
            "tag": "multi-agent",
            "color": "amber",
            "bg": "#FEF3C7",
            "border": "#F59E0B",
            "text": "#92400E"
        }
    elif any(k in text for k in ["bench", "agentbench", "swe-bench", "evaluation", "interactive evaluation"]):
        return {
            "name": "Interactive Benchmarking",
            "tag": "benchmarks",
            "color": "rose",
            "bg": "#FFE4E6",
            "border": "#FB7185",
            "text": "#9F1239"
        }
    else:
        return {
            "name": "Embodied & Autonomous",
            "tag": "embodied",
            "color": "periwinkle",
            "bg": "#F0FDF4",
            "border": "#4ADE80",
            "text": "#166534"
        }


@app.get("/api/corpus")
def get_corpus():
    """Returns list of papers with rich schema metadata, figures, and extraction status for the active corpus."""
    if not os.path.exists(PDF_DIR):
        return {"papers": []}

    active_ids = _get_active_corpus_ids()
    pdf_files = sorted(glob.glob(os.path.join(PDF_DIR, "*.pdf")))
    if active_ids or os.path.exists(os.path.join(DATA_DIR, "active_review.json")):
        active_set = set(active_ids)
        pdf_files = [p for p in pdf_files if pdf_id(p) in active_set]

    review = read_review(DATA_DIR, PDF_DIR)
    papers = []

    for pdf_path in pdf_files:
        filename = os.path.basename(pdf_path)
        paper_id = pdf_id(filename)
        
        parsed_file = os.path.join(SCHEMAS_DIR, f"{paper_id}_parsed.json")
        schema_file = os.path.join(SCHEMAS_DIR, f"{paper_id}_schema.json")
        summary_file = os.path.join(SUMMARIES_DIR, f"{paper_id}_summary.json")

        meta = {
            "paper_id": paper_id,
            "filename": filename,
            "size_kb": round(os.path.getsize(pdf_path) / 1024, 1),
            "is_parsed": os.path.exists(parsed_file),
            "is_extracted": os.path.exists(schema_file),
            "is_summarized": os.path.exists(summary_file),
            "generation_mode": "UNKNOWN",
            "title": filename.removeprefix(paper_id + "_").removesuffix(".pdf").replace("_", " "),
            "authors": [],
            "year": None,
            "core_problem": "",
            "methodology": "",
            "limitations": "",
            "paradigm": classify_paradigm(filename),
            "figures": []
        }

        if os.path.exists(schema_file):
            try:
                with open(schema_file, "r", encoding="utf-8") as f:
                    s_data = read_schema(f)
                    meta.update({key: s_data.get(key) for key in ("year", "doi", "arxiv_id")})
                    meta["title"] = s_data.get("paper_title") or meta["title"]
                    meta["authors"] = s_data.get("authors") or []
                    meta["core_problem"] = s_data.get("core_problem") or ""
                    meta["methodology"] = s_data.get("methodology_summary") or ""
                    meta["limitations"] = s_data.get("explicit_limitations") or ""
                    meta["generation_mode"] = s_data.get("generation_mode") or "UNKNOWN"
                    meta["model_name"] = s_data.get("model_name")
                    meta["paradigm"] = classify_paradigm(meta["title"], meta["core_problem"])
            except Exception:
                pass

        saved_meta = review.get("papers", {}).get(paper_id, {})
        meta["sources"] = saved_meta.get("sources", [{"type": "arxiv" if re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?", paper_id) else "upload"}])
        meta["active"] = True
        if not os.path.exists(schema_file) and saved_meta.get("title"):
            meta["title"] = saved_meta["title"]
        paper_fig_dir = os.path.join(FIGURES_DIR, paper_id)
        if os.path.exists(paper_fig_dir):
            figs = [
                f"/static/figures/{paper_id}/{f}"
                for f in os.listdir(paper_fig_dir)
                if f.lower().endswith((".png", ".jpg", ".jpeg"))
            ]
            meta["figures"] = figs[:4]

        papers.append(meta)

    return {"papers": papers}


@app.get("/api/paper/{paper_id}")
def get_paper_detail(paper_id: str):
    """Returns granular sections, schema, and summary for deep inspection."""
    schema_file = os.path.join(SCHEMAS_DIR, f"{paper_id}_schema.json")
    parsed_file = os.path.join(SCHEMAS_DIR, f"{paper_id}_parsed.json")
    summary_file = os.path.join(SUMMARIES_DIR, f"{paper_id}_summary.json")

    result: Dict[str, Any] = {"paper_id": paper_id}

    if os.path.exists(schema_file):
        try:
            with open(schema_file, "r", encoding="utf-8") as f:
                result["schema"] = read_schema(f)
        except Exception as e:
            result["schema_error"] = str(e)

    if os.path.exists(parsed_file):
        try:
            with open(parsed_file, "r", encoding="utf-8") as f:
                result["parsed"] = json.load(f)
        except Exception as e:
            result["parsed_error"] = str(e)

    if os.path.exists(summary_file):
        try:
            with open(summary_file, "r", encoding="utf-8") as f:
                result["summary"] = json.load(f)
        except Exception as e:
            result["summary_error"] = str(e)

    matches = [p for p in glob.glob(os.path.join(PDF_DIR, "*.pdf")) if pdf_id(p) == paper_id]
    if matches:
        result["pdf_filename"] = os.path.basename(matches[0])

    return result


@app.get("/api/pdf/{filename}")
def stream_pdf(filename: str):
    """Streams PDF directly for in-browser rendering with highlighter provenance."""
    pdf_path = os.path.join(PDF_DIR, filename)
    if not os.path.exists(pdf_path):
        matches = [p for p in glob.glob(os.path.join(PDF_DIR, "*.pdf")) if pdf_id(p) == filename]
        if len(matches) == 1:
            pdf_path = matches[0]
        else:
            raise HTTPException(status_code=404, detail="PDF not found")

    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        filename=os.path.basename(pdf_path),
        headers={"Content-Disposition": "inline"}
    )


def _clean_mermaid(diag: Any) -> str:
    """Strips markdown code fences from mermaid diagram string."""
    if not diag:
        return ""
    code = str(diag).strip()
    code = re.sub(r"^```mermaid\s*\n?", "", code, flags=re.IGNORECASE)
    code = re.sub(r"\n?```\s*$", "", code)
    return code.strip()


def _get_active_topic(topic: Optional[str] = None) -> str:
    """Deterministically resolves the user-submitted research topic without generic fallbacks."""
    generic_placeholders = {
        "scientific research", "research", "research corpus", "corpus overview",
        "benchmark testbed", "testbed benchmark", "untitled report", "abilities",
        "specialized specialized", "specialized", "not specified", "general literature review",
        "method computational", "computational method", "literature review", "topic not identified",
        "synthesis of scientific research"
    }
    if topic and str(topic).strip() and str(topic).strip().lower() not in generic_placeholders:
        return str(topic).strip()
    for filename in ["active_review.json", "active_query.json", "screening_results.json"]:
        fpath = os.path.join(DATA_DIR, filename)
        if os.path.exists(fpath):
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    t = str(data.get("topic") or data.get("query") or "").strip()
                    if t and t.lower() not in generic_placeholders:
                        return t
            except Exception:
                pass
    report_path = os.path.join(REPORTS_DIR, "literature_review_report.md")
    if os.path.exists(report_path):
        try:
            with open(report_path, "r", encoding="utf-8") as f:
                head = f.read(600)
                m = re.search(r'^\s*#+\s*(?:Automated\s+|Comprehensive\s+Systematic\s+)?Literature\s+Review:\s*(.+)$', head, re.M | re.I)
                if m:
                    t = m.group(1).strip().strip("#* ")
                    if t and t.lower() not in generic_placeholders:
                        return t
        except Exception:
            pass
    return ""


def _load_paper_schemas(active_ids: Optional[List[str]] = None) -> List[Any]:
    """Loads PaperSchema objects for specified or active corpus paper IDs with explicit error reporting."""
    from src.agents.extraction import PaperSchema
    if active_ids is None:
        active_ids = _get_active_corpus_ids()
    if active_ids or os.path.exists(os.path.join(DATA_DIR, "active_review.json")):
        schema_files = [os.path.join(SCHEMAS_DIR, f"{pid}_schema.json") for pid in active_ids if os.path.exists(os.path.join(SCHEMAS_DIR, f"{pid}_schema.json"))]
    else:
        schema_files = sorted(glob.glob(os.path.join(SCHEMAS_DIR, "*_schema.json")))
    loaded_schemas = []
    for sf in schema_files:
        try:
            with open(sf, "r", encoding="utf-8") as s_file:
                raw_data = read_schema(s_file)
                loaded_schemas.append(PaperSchema(**raw_data))
        except json.JSONDecodeError as jde:
            print(f"[SchemaLoader] Malformed JSON in schema file '{sf}': {jde}")
        except Exception as e:
            print(f"[SchemaLoader] Error parsing schema from '{sf}': {e}")
    return loaded_schemas


def _extract_declared_diagram_topic(diag_code: str) -> Optional[str]:
    """Extracts topic or corpus name declared in mermaid diagram root/diagnostic nodes."""
    if not diag_code:
        return None
    # Pattern 1: Diagnostic Assessment: <topic>
    m = re.search(r'Diagnostic\s+Assessment:\s*([^<"\]\n]+)', diag_code, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    # Pattern 2: CORPUS(["<b><topic></b>..."]) or CORE(["<b><topic></b>..."])
    m = re.search(r'(?:CORPUS|CORE)\(\["<b>(.*?)</b>', diag_code, re.IGNORECASE | re.DOTALL)
    if m:
        clean = re.sub(r'<br\s*/?>', ' ', m.group(1))
        return clean.strip()
    # Pattern 3: mindmap root((<topic>)) or root["<topic>"]
    m = re.search(r'root(?:\(\(|\(\[|\["|\()([^\)\"\n]+)', diag_code, re.IGNORECASE)
    if m:
        clean = re.sub(r'<br\s*/?>', ' ', m.group(1))
        return clean.strip()
    return None


def _topic_conflicts_with_active(declared_topic: str, active_topic: str) -> bool:
    """Checks whether a diagram's declared topic belongs to a different research topic."""
    if not declared_topic or not active_topic:
        return False
    dec_clean = declared_topic.strip().lower()
    act_clean = active_topic.strip().lower()

    if dec_clean == act_clean:
        return False
    if dec_clean in act_clean or act_clean in dec_clean:
        return False

    dec_words = set(re.findall(r'\b[a-z]{4,}\b', dec_clean))
    act_words = set(re.findall(r'\b[a-z]{4,}\b', act_clean))

    stopwords = {"assessment", "diagnostic", "research", "scientific", "study", "corpus", "analysis", "scope", "overview"}
    dec_sig = dec_words - stopwords
    act_sig = act_words - stopwords

    # If declared topic has significant words and none overlap with active topic, it belongs to another topic
    if dec_sig and act_sig and not (dec_sig & act_sig):
        return True
    return False


@app.get("/api/report")
def get_report(topic: Optional[str] = Query(None)):
    """Returns final synthesized Literature Review Report, Mermaid diagrams, and structured diagram_data."""
    report_path = os.path.join(REPORTS_DIR, "literature_review_report.md")
    if not os.path.exists(report_path):
        return {"content": "", "diagrams": {}, "diagram_data": {}}

    with open(report_path, "r", encoding="utf-8") as f:
        markdown_text = f.read()

    diagrams = {}
    pattern = r"```mermaid\s*\n(.*?)\n```"
    blocks = re.findall(pattern, markdown_text, re.DOTALL)
    for block in blocks:
        b_clean = block.strip()
        id_match = re.search(r"%%\s*(?:diagram_id:\s*)?([a-zA-Z0-9_\-]+)", b_clean)
        if id_match and id_match.group(1) in ["methodology_flowchart", "themes_mindmap", "research_gaps_flowchart"]:
            diagrams[id_match.group(1)] = b_clean
        elif "mindmap" in b_clean or "paradigmMain" in b_clean or "benchmarkMain" in b_clean or "themes_mindmap" in b_clean:
            diagrams.setdefault("themes_mindmap", b_clean)
        elif "Layer1" in b_clean or "Layer2" in b_clean or "research_gaps" in b_clean:
            diagrams.setdefault("research_gaps_flowchart", b_clean)
        elif "rootStyle" in b_clean or "paperCard" in b_clean or "methodology" in b_clean:
            diagrams.setdefault("methodology_flowchart", b_clean)

    active_topic = _get_active_topic(topic)
    active_ids = _get_active_corpus_ids()
    loaded_schemas = _load_paper_schemas(active_ids)

    # Load persisted structured diagram_data or generate dynamically from active review
    diag_data = {}
    diag_data_file = os.path.join(REPORTS_DIR, "diagram_data.json")
    if os.path.exists(diag_data_file):
        try:
            with open(diag_data_file, "r", encoding="utf-8") as f:
                diag_data = json.load(f)
        except Exception as e:
            print(f"[DiagramCache] Could not read cached diagram_data.json: {e}")
            diag_data = {}

    generic_placeholders = {
        "scientific research", "research", "research corpus", "corpus overview",
        "benchmark testbed", "testbed benchmark", "untitled report", "abilities",
        "specialized specialized", "specialized", "not specified", "general literature review",
        "method computational", "computational method", "literature review", "topic not identified",
        "synthesis of scientific research"
    }

    def _safe_str(val: Any) -> str:
        if val is None or isinstance(val, (bool, list, dict)):
            return ""
        return str(val).strip()

    def _get_sec_dict(data: Any, key: str) -> Optional[Dict[str, Any]]:
        if isinstance(data, dict):
            sec = data.get(key)
            if isinstance(sec, dict):
                return sec
        return None

    # Defensive cache validation: handles missing, None, numeric, and malformed entries safely
    is_stale = False
    if not isinstance(diag_data, dict) or not diag_data:
        is_stale = True
    else:
        try:
            cr_sec = _get_sec_dict(diag_data, "corpus_relevance")
            meth_sec = _get_sec_dict(diag_data, "methodology")
            theme_sec = _get_sec_dict(diag_data, "thematic_clusters")
            gaps_sec = _get_sec_dict(diag_data, "research_gaps")

            cr_topic = _safe_str(cr_sec.get("topic") if cr_sec else "")
            m_topic = _safe_str(meth_sec.get("corpus_name") if meth_sec else "")
            tc_topic = _safe_str(theme_sec.get("corpus_topic") if theme_sec else "")
            rg_topic = _safe_str(gaps_sec.get("corpus_topic") if gaps_sec else "")

            cached_topics = [t for t in [cr_topic, m_topic, tc_topic, rg_topic] if t]

            # 1. Topic validation: treat missing cached topic as stale when active topic exists
            if active_topic and not cached_topics:
                is_stale = True
            elif active_topic and any(t.lower() != active_topic.lower() for t in cached_topics):
                is_stale = True
            elif any(t.lower() in generic_placeholders for t in cached_topics):
                is_stale = True
            else:
                # 2. Section validation: each required section must be a dictionary
                if meth_sec is None or theme_sec is None or gaps_sec is None:
                    is_stale = True
                else:
                    # Methodology validation: distinguish genuine corruption from legitimate empty diagnostic state
                    categories = meth_sec.get("categories")
                    is_legitimate_empty = (
                        meth_sec.get("is_insufficient") is True
                        or (cr_sec and cr_sec.get("is_insufficient") is True)
                        or diag_data.get("is_insufficient") is True
                    )
                    if categories is None or not isinstance(categories, list):
                        is_stale = True
                    elif loaded_schemas and len(categories) == 0 and not is_legitimate_empty:
                        is_stale = True

                    # Thematic clusters validation (reject legacy pseudo-cluster defect)
                    themes = theme_sec.get("themes")
                    if themes is None or not isinstance(themes, list):
                        is_stale = True
                    elif any(isinstance(th, dict) and _safe_str(th.get("title")) == "Insufficient Evidence for Thematic Clustering" for th in themes):
                        is_stale = True

                    # Research gaps validation
                    gaps = gaps_sec.get("gaps")
                    if gaps is None or not isinstance(gaps, list):
                        is_stale = True
                    elif any(not isinstance(g, dict) for g in gaps):
                        is_stale = True
        except Exception as e:
            print(f"[DiagramCache] Malformed cache structure detected: {e}")
            is_stale = True

    was_cache_invalidated = is_stale

    if is_stale:
        try:
            from src.agents.report_generator import build_dynamic_diagram_data
            diag_data = build_dynamic_diagram_data(schemas=loaded_schemas, report_title=active_topic)
            if diag_data:
                try:
                    with open(diag_data_file, "w", encoding="utf-8") as df:
                        json.dump(diag_data, df, indent=2, ensure_ascii=False)
                except Exception as e:
                    print(f"[DiagramCache] Failed to write refreshed diagram_data.json: {e}")
        except Exception as e:
            print(f"[DiagramCache] Error building dynamic diagram data: {e}")
            diag_data = {}

    from src.agents.report_generator import (
        generate_methodology_flowchart,
        generate_themes_mindmap,
        generate_research_gaps_flowchart,
    )

    # Validate diagram freshness against active topic and structured diagram data
    def _is_diagram_stale_or_missing(diag_key: str, diag_code: Optional[str]) -> bool:
        if not diag_code or not str(diag_code).strip():
            return True
        if was_cache_invalidated:
            return True
        code_str = str(diag_code)
        code_lower = code_str.lower()

        # 1. Check for generic placeholder strings
        for ph in ["synthesis of scientific research", "method computational"]:
            if ph in code_lower:
                return True

        # 2. Detect diagrams belonging to a different active research topic
        if active_topic:
            declared_topic = _extract_declared_diagram_topic(code_str)
            if declared_topic and _topic_conflicts_with_active(declared_topic, active_topic):
                return True

        # 3. Reject legacy defective pseudo-cluster in thematic mindmap
        if diag_key == "themes_mindmap" and "insufficient evidence for thematic clustering" in code_lower:
            return True

        # 4. Consistency with current structured diag_data
        if isinstance(diag_data, dict):
            if diag_key == "methodology_flowchart":
                has_cats = bool(_get_sec_dict(diag_data, "methodology") and _get_sec_dict(diag_data, "methodology").get("categories"))
                is_diag = "diagnostic assessment" in code_lower
                if has_cats and is_diag:
                    return True
                if not has_cats and not is_diag and "categoryStyle" in code_str:
                    return True
            elif diag_key == "themes_mindmap":
                has_themes = bool(_get_sec_dict(diag_data, "thematic_clusters") and _get_sec_dict(diag_data, "thematic_clusters").get("themes"))
                is_diag = "diagnostic assessment" in code_lower
                if has_themes and is_diag:
                    return True
                if not has_themes and not is_diag and "themeStyle" in code_str:
                    return True
            elif diag_key == "research_gaps_flowchart":
                has_gaps = bool(_get_sec_dict(diag_data, "research_gaps") and _get_sec_dict(diag_data, "research_gaps").get("gaps"))
                is_diag = "diagnostic assessment" in code_lower
                if has_gaps and is_diag:
                    return True
                if not has_gaps and not is_diag and "STAGE 1" in code_str:
                    return True

        return False

    # Regenerate strictly missing or stale diagrams, preserving valid diagrams for current topic
    if _is_diagram_stale_or_missing("methodology_flowchart", diagrams.get("methodology_flowchart")):
        diagrams["methodology_flowchart"] = _clean_mermaid(
            generate_methodology_flowchart(schemas=loaded_schemas, report_title=active_topic, diag_data=diag_data)
        )
    if _is_diagram_stale_or_missing("themes_mindmap", diagrams.get("themes_mindmap")):
        diagrams["themes_mindmap"] = _clean_mermaid(
            generate_themes_mindmap(schemas=loaded_schemas, report_title=active_topic, diag_data=diag_data)
        )
    if _is_diagram_stale_or_missing("research_gaps_flowchart", diagrams.get("research_gaps_flowchart")):
        diagrams["research_gaps_flowchart"] = _clean_mermaid(
            generate_research_gaps_flowchart(schemas=loaded_schemas, report_title=active_topic, diag_data=diag_data)
        )

    return {
        "content": markdown_text,
        "report": markdown_text,
        "diagrams": diagrams,
        "diagram_data": diag_data
    }


@app.get("/api/comparative")
def get_comparative_matrix():
    """Returns structured comparative analysis matrix."""
    comp_file = os.path.join(DATA_DIR, "comparative_analysis.json")
    if not os.path.exists(comp_file):
        return {}
    with open(comp_file, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/memory")
def get_global_memory():
    """Returns global cross-paper memory store."""
    mem_file = os.path.join(DATA_DIR, "global_memory_store.json")
    if not os.path.exists(mem_file):
        return {}
    with open(mem_file, "r", encoding="utf-8") as f:
        return json.load(f)


@app.post("/api/screen")
def screen_topic(req: ScreeningRequest):
    """Runs Relevance Screening Agent on topic with recency bias and inclusion/exclusion criteria."""
    try:
        from src.ingestion.screening_agent import RelevanceScreeningAgent
        agent = RelevanceScreeningAgent(recency_weight=req.recency_weight)
        limit = req.max_results or req.max_candidates
        candidates = agent.search_arxiv(req.query, max_candidates=limit)
        if not candidates:
            return {
                "candidates": [],
                "papers": [],
                "results": [],
                "query": req.query,
                "inclusion_criteria": req.inclusion_criteria or "",
                "exclusion_criteria": req.exclusion_criteria or "",
                "prisma": {"total_identified": 0, "screened": 0, "included": 0, "maybe": 0, "excluded": 0}
            }
        ranked = agent.score_and_rank(req.query, candidates, recency_weight=req.recency_weight)
        evaluated = agent.evaluate_screening(
            ranked,
            user_query=req.query,
            inclusion_criteria=req.inclusion_criteria or "",
            exclusion_criteria=req.exclusion_criteria or ""
        )

        inc_count = sum(1 for c in evaluated if c.get("decision") == "Include")
        may_count = sum(1 for c in evaluated if c.get("decision") == "Maybe")
        exc_count = sum(1 for c in evaluated if c.get("decision") == "Exclude")

        prisma = {
            "total_identified": len(evaluated),
            "screened": len(evaluated),
            "included": inc_count,
            "maybe": may_count,
            "excluded": exc_count
        }

        # Cache screening state to disk
        screening_file = os.path.join(DATA_DIR, "screening_results.json")
        try:
            with open(screening_file, "w", encoding="utf-8") as f:
                json.dump({
                    "query": req.query,
                    "inclusion_criteria": req.inclusion_criteria or "",
                    "exclusion_criteria": req.exclusion_criteria or "",
                    "prisma": prisma,
                    "candidates": evaluated,
                    "timestamp": datetime.now(timezone.utc).isoformat()
                }, f, indent=2)
        except Exception:
            pass

        return {
            "candidates": evaluated,
            "papers": evaluated,
            "results": evaluated,
            "query": req.query,
            "inclusion_criteria": req.inclusion_criteria or "",
            "exclusion_criteria": req.exclusion_criteria or "",
            "prisma": prisma
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/save-screening")
def save_screening_api(req: SaveScreeningRequest):
    """Persists user-curated screening decisions, criteria, and reasons."""
    try:
        inc_count = sum(1 for c in req.candidates if c.get("decision") == "Include")
        may_count = sum(1 for c in req.candidates if c.get("decision") == "Maybe")
        exc_count = sum(1 for c in req.candidates if c.get("decision") == "Exclude")
        prisma = {
            "total_identified": len(req.candidates),
            "screened": len(req.candidates),
            "included": inc_count,
            "maybe": may_count,
            "excluded": exc_count
        }
        screening_file = os.path.join(DATA_DIR, "screening_results.json")
        data = {
            "query": req.query,
            "inclusion_criteria": req.inclusion_criteria or "",
            "exclusion_criteria": req.exclusion_criteria or "",
            "prisma": prisma,
            "candidates": req.candidates,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
        with open(screening_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        return {"status": "saved", "prisma": prisma, "count": len(req.candidates)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/screening")
def get_screening_api():
    """Loads active or persisted screening results and PRISMA statistics."""
    screening_file = os.path.join(DATA_DIR, "screening_results.json")
    if os.path.exists(screening_file):
        try:
            with open(screening_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "status": "empty",
        "query": "",
        "inclusion_criteria": "",
        "exclusion_criteria": "",
        "candidates": [],
        "prisma": {"total_identified": 0, "screened": 0, "included": 0, "maybe": 0, "excluded": 0}
    }


@app.post("/api/download-papers")
def download_selected(req: DownloadRequest):
    """Add successfully downloaded papers to the current review."""
    from src.ingestion.screening_agent import RelevanceScreeningAgent
    failures, imported = [], []
    with tempfile.TemporaryDirectory() as staging:
        for paper in req.papers:
            key = str(paper.get("arxiv_id") or paper.get("id") or "")
            if not re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?", key):
                failures.append({"paper_id": key, "error": "A valid arXiv ID is required"})
                continue
            candidate = dict(paper, arxiv_id=key)
            saved = RelevanceScreeningAgent().download_papers([candidate], output_dir=staging)
            if not saved:
                failures.append({"paper_id": key, "error": "Download failed"})
                continue
            try:
                content = Path(saved[0]).read_bytes()
                with pymupdf.open(stream=content, filetype="pdf") as doc:
                    if not len(doc):
                        raise ValueError("PDF has no pages")
                with review_lock(DATA_DIR):
                    os.makedirs(PDF_DIR, exist_ok=True)
                    review = read_review(DATA_DIR, PDF_DIR)
                    related = [p for p in Path(PDF_DIR).glob("*.pdf")
                               if re.sub(r"v\d+$", "", pdf_id(p)) == re.sub(r"v\d+$", "", key)
                               and p.read_bytes() != content]
                    if related and not req.allow_versions:
                        failures.append({"paper_id": key, "error": "A different version is stored locally",
                                         "confirmation_required": True})
                        continue
                    if any(pdf_id(p) == key for p in related):
                        failures.append({"paper_id": key, "error": "This ID already belongs to different PDF content"})
                        continue
                    matching = [
                        p for p in Path(PDF_DIR).glob("*.pdf")
                        if p.read_bytes() == content
                    ]
                    dest = matching[0] if matching else Path(PDF_DIR) / Path(saved[0]).name
                    if not matching:
                        shutil.copyfile(saved[0], dest)
                    include_paper(review, dest, {"type": "arxiv", "id": key}, paper.get("title"))
                    if not review.get("query"):
                        review["query"] = (req.query or "").strip()
                    save_review(DATA_DIR, review)
                    imported.append(str(dest))
            except (OSError, ValueError, RuntimeError) as error:
                failures.append({"paper_id": key, "error": str(error)})
    return {"downloaded": imported, "count": len(imported), "failures": failures,
            "active_ids": _get_active_corpus_ids()}


@app.get("/api/review")
def get_review():
    return read_review(DATA_DIR, PDF_DIR)


class ReviewSelection(BaseModel):
    paper_id: Optional[str] = None
    included: Optional[bool] = None
    query: Optional[str] = None


@app.post("/api/review")
def update_review(req: ReviewSelection):
    with review_lock(DATA_DIR):
        review = read_review(DATA_DIR, PDF_DIR)
        if req.paper_id is not None:
            if req.included:
                paths = [p for p in Path(PDF_DIR).glob("*.pdf") if pdf_id(p) == req.paper_id]
                if len(paths) != 1:
                    raise HTTPException(status_code=404, detail="Paper PDF is unavailable")
                if req.paper_id not in review["active_paper_ids"]:
                    review["active_paper_ids"].append(req.paper_id)
            else:
                review["active_paper_ids"] = [p for p in review["active_paper_ids"] if p != req.paper_id]
        if req.query is not None:
            review["query"] = req.query.strip()
        save_review(DATA_DIR, review)
        return review


@app.post("/api/load-benchmark")
def load_benchmark_corpus_api():
    """Add the sample benchmark through the same import path as selected papers."""
    from src.ingestion.downloader import BENCHMARK_PAPERS
    return download_selected(DownloadRequest(papers=BENCHMARK_PAPERS,
                                            query="Agentic AI Multi-Agent Benchmark"))


def _get_active_corpus_ids() -> List[str]:
    """
    Returns strictly the paper IDs for the active review session.
    Priority 1: Read active_review.json (written by /api/download-papers or /api/load-benchmark).
    Priority 2: If no active_review.json exists, return IDs of PDFs currently in PDF_DIR.
    """
    active_file = os.path.join(DATA_DIR, "active_review.json")
    if os.path.exists(active_file):
        try:
            with open(active_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                ids = data.get("active_paper_ids", [])
                return [str(pid).strip() for pid in ids if str(pid).strip()]
        except Exception:
            pass

    if not os.path.exists(PDF_DIR):
        return []
    pdf_files = sorted(glob.glob(os.path.join(PDF_DIR, "*.pdf")))
    return [pdf_id(p) for p in pdf_files]


@app.post("/api/clear-corpus")
def clear_corpus_api():
    """Start a new review while retaining the local paper library."""
    with review_lock(DATA_DIR):
        review = {"active_paper_ids": [], "papers": {}, "query": ""}
        save_review(DATA_DIR, review)
        for name in ("active_query.json", "screening_results.json"):
            path = Path(DATA_DIR) / name
            if path.exists():
                path.unlink()
    return {"status": "cleared"}


@app.post("/api/run-agent/extraction")
def run_extraction_agent_api():
    """Runs PDF Parser and Schema Extraction Agent on active corpus papers.
    Skips papers that already have a schema file to avoid redundant LLM calls.
    """
    from src.ingestion.parser import parse_pdf_file
    from src.agents.extraction import run_extraction_agent
    from src.agents.llm_manager import LLMManager

    active_ids = _get_active_corpus_ids()
    pdf_files = sorted(glob.glob(os.path.join(PDF_DIR, "*.pdf")))
    if active_ids or os.path.exists(os.path.join(DATA_DIR, "active_review.json")):
        active_set = set(active_ids)
        pdf_files = [p for p in pdf_files if pdf_id(p) in active_set]

    os.makedirs(SCHEMAS_DIR, exist_ok=True)
    extracted_schemas = []
    skipped = []

    if not pdf_files:
        if os.path.exists(os.path.join(DATA_DIR, "active_review.json")):
            raise HTTPException(status_code=400, detail="Select at least one paper first")
        existing_schemas = glob.glob(os.path.join(SCHEMAS_DIR, "*_schema.json"))
        if existing_schemas:
            for s_path in existing_schemas:
                try:
                    with open(s_path, "r", encoding="utf-8") as f:
                        extracted_schemas.append(read_schema(f))
                except Exception:
                    pass
            return {
                "status": "completed",
                "count": len(extracted_schemas),
                "skipped": len(extracted_schemas),
                "schemas": extracted_schemas,
            }
        raise HTTPException(status_code=400, detail="No PDF files in corpus to extract")

    manager = None
    for pdf_path in pdf_files:
        pdf_name = os.path.basename(pdf_path)
        paper_id = pdf_id(pdf_name)
        schema_file = os.path.join(SCHEMAS_DIR, f"{paper_id}_schema.json")

        # Skip if schema already exists — LLM call not needed
        if os.path.exists(schema_file):
            skipped.append(paper_id)
            try:
                with open(schema_file, "r", encoding="utf-8") as f:
                    extracted_schemas.append(read_schema(f))
            except ValueError as error:
                raise HTTPException(status_code=409, detail=str(error)) from error
            continue

        parsed_doc = parse_pdf_file(pdf_path)
        parsed_json_path = os.path.join(SCHEMAS_DIR, f"{paper_id}_parsed.json")
        with open(parsed_json_path, "w", encoding="utf-8") as f:
            json.dump(parsed_doc, f, indent=2, ensure_ascii=False)

        if manager is None:
            manager = LLMManager()
        schema = run_extraction_agent(parsed_json_path, output_dir=SCHEMAS_DIR, llm_manager=manager)
        extracted_schemas.append(schema.dict() if hasattr(schema, "dict") else schema)

    return {
        "status": "completed",
        "count": len(extracted_schemas),
        "skipped": len(skipped),
        "schemas": extracted_schemas,
    }


@app.post("/api/run-agent/summarizer")
def run_summarizer_agent_api():
    """Runs Single-Paper Summarizer Agent on active corpus papers."""
    from src.agents.summarizer import run_summarizer_agent

    active_ids = _get_active_corpus_ids()
    schema_files = [
        os.path.join(SCHEMAS_DIR, f"{pid}_schema.json")
        for pid in active_ids
        if os.path.exists(os.path.join(SCHEMAS_DIR, f"{pid}_schema.json"))
    ]
    if not schema_files and not os.path.exists(os.path.join(DATA_DIR, "active_review.json")):
        # Fallback to all schemas if no PDFs in corpus
        schema_files = sorted(glob.glob(os.path.join(SCHEMAS_DIR, "*_schema.json")))

    if not schema_files:
        raise HTTPException(status_code=400, detail="No schemas found. Run extraction first.")

    os.makedirs(SUMMARIES_DIR, exist_ok=True)
    summaries = []

    for s_file in schema_files:
        try:
            summary = run_summarizer_agent(s_file, output_dir=SUMMARIES_DIR, use_llm=False)
            summaries.append(summary.dict() if hasattr(summary, "dict") else summary)
        except Exception as e:
            print(f"Summarizer note: {e}")

    return {"status": "completed", "count": len(summaries), "summaries": summaries}


@app.post("/api/run-agent/comparative")
def run_comparative_agent_api():
    """Runs Cross-Paper Comparative Analysis Agent for active corpus papers."""
    from src.agents.comparative import run_comparative_analysis
    try:
        active_ids = _get_active_corpus_ids()
        comp_analysis = run_comparative_analysis(target_paper_ids=active_ids)
        return {"status": "completed", "comparative": comp_analysis.dict() if hasattr(comp_analysis, "dict") else comp_analysis}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/run-agent/research-gap")
def run_research_gap_agent_api():
    """Runs Research Gap Identification Agent on active corpus papers."""
    from src.agents.research_gap import run_research_gap_agent
    from src.agents.extraction import PaperSchema

    active_ids = _get_active_corpus_ids()
    if active_ids or os.path.exists(os.path.join(DATA_DIR, "active_review.json")):
        schema_files = [
            os.path.join(SCHEMAS_DIR, f"{pid}_schema.json")
            for pid in active_ids
            if os.path.exists(os.path.join(SCHEMAS_DIR, f"{pid}_schema.json"))
        ]
    else:
        schema_files = sorted(glob.glob(os.path.join(SCHEMAS_DIR, "*_schema.json")))

    schemas = []
    for s_file in schema_files:
        with open(s_file, "r", encoding="utf-8") as f:
            schemas.append(PaperSchema(**read_schema(f)))

    if not schemas:
        raise HTTPException(status_code=400, detail="No schemas found for research gap analysis.")

    gap_analysis = run_research_gap_agent(schemas)
    gaps_dict = gap_analysis.dict() if hasattr(gap_analysis, "dict") else (gap_analysis.model_dump() if hasattr(gap_analysis, "model_dump") else gap_analysis)
    try:
        with open(os.path.join(DATA_DIR, "gap_analysis.json"), "w", encoding="utf-8") as gf:
            json.dump(gaps_dict, gf, indent=2)
    except Exception:
        pass
    return {"status": "completed", "gaps": gaps_dict}


@app.post("/api/run-agent/report")
def run_report_agent_api():
    """Compiles Final Literature Review Report & Diagrams strictly for active corpus papers."""
    from src.agents.report_generator import generate_literature_review
    from src.agents.extraction import PaperSchema
    from src.agents.summarizer import ComprehensivePaperSummary
    from src.agents.comparative import run_comparative_analysis
    from src.agents.research_gap import run_research_gap_agent

    active_ids = _get_active_corpus_ids()
    if active_ids or os.path.exists(os.path.join(DATA_DIR, "active_review.json")):
        schema_files = [
            os.path.join(SCHEMAS_DIR, f"{pid}_schema.json")
            for pid in active_ids
            if os.path.exists(os.path.join(SCHEMAS_DIR, f"{pid}_schema.json"))
        ]
        summary_files = [
            os.path.join(SUMMARIES_DIR, f"{pid}_summary.json")
            for pid in active_ids
            if os.path.exists(os.path.join(SUMMARIES_DIR, f"{pid}_summary.json"))
        ]
    else:
        schema_files = sorted(glob.glob(os.path.join(SCHEMAS_DIR, "*_schema.json")))
        summary_files = sorted(glob.glob(os.path.join(SUMMARIES_DIR, "*_summary.json")))

    schemas = []
    for s_file in schema_files:
        with open(s_file, "r", encoding="utf-8") as f:
            schemas.append(PaperSchema(**read_schema(f)))

    summaries = []
    for sum_file in summary_files:
        with open(sum_file, "r", encoding="utf-8") as f:
            summaries.append(ComprehensivePaperSummary(**json.load(f)))

    comp = run_comparative_analysis(target_paper_ids=active_ids)
    
    # Use cached gap analysis from Stage 4 if available to avoid duplicate LLM invocation
    gaps = None
    gap_cache = os.path.join(DATA_DIR, "gap_analysis.json")
    if os.path.exists(gap_cache):
        try:
            with open(gap_cache, "r", encoding="utf-8") as gf:
                gaps = json.load(gf)
        except Exception:
            pass
    if not gaps:
        gaps = run_research_gap_agent(schemas)

    active_topic = _get_active_topic()
    report = generate_literature_review(schemas, summaries, comp, gaps, report_title=active_topic)

    # Persist structured diagram_data alongside report
    diag_data = report.diagram_data if hasattr(report, "diagram_data") and report.diagram_data else {}
    if diag_data:
        diag_file = os.path.join(REPORTS_DIR, "diagram_data.json")
        try:
            with open(diag_file, "w", encoding="utf-8") as df:
                json.dump(diag_data, df, indent=2, ensure_ascii=False)
        except Exception:
            pass

    return {
        "status": "completed",
        "title": report.title,
        "full_markdown": report.full_markdown,
        "content": report.full_markdown,
        "report": report.full_markdown,
        "diagrams": report.diagrams if hasattr(report, "diagrams") else {},
        "diagram_data": diag_data
    }



@app.post("/api/upload-pdf")
async def upload_pdf(request: Request, filename: Optional[str] = Query(None)):
    """Accepts a PDF upload as raw binary or multipart and stores it in the corpus directory."""
    os.makedirs(PDF_DIR, exist_ok=True)
    content_type = request.headers.get("content-type", "")

    if "multipart/form-data" in content_type:
        form = await request.form()
        uploaded_file = form.get("file")
        if not uploaded_file:
            raise HTTPException(status_code=400, detail="No file field in multipart request")
        fname = filename or uploaded_file.filename
        content = await uploaded_file.read()
    else:
        fname = filename or request.headers.get("x-filename") or f"uploaded_{int(time.time())}.pdf"
        content = await request.body()

    if not fname.lower().endswith(".pdf"):
        fname += ".pdf"

    try:
        with pymupdf.open(stream=content, filetype="pdf") as doc:
            if not len(doc):
                raise ValueError("PDF has no pages")
    except Exception as error:
        raise HTTPException(status_code=400, detail="The file is not a readable PDF") from error
    with review_lock(DATA_DIR):
        dest = store_upload(PDF_DIR, fname, content)
        paper_id = pdf_id(dest)
        review = read_review(DATA_DIR, PDF_DIR)
        include_paper(review, dest, {"type": "upload", "filename": os.path.basename(fname)})
        save_review(DATA_DIR, review)

    return {"status": "ok", "paper_id": paper_id, "filename": dest.name, "size": len(content)}


# Serve static built frontend if available
if os.path.exists(FRONTEND_DIST):
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    print("\n" + "=" * 70)
    print("  THE SCHOLAR'S DIGITAL BINDER: Fast API & Web Server")
    print("  Serving frontend & APIs at: http://127.0.0.1:8000")
    print("=" * 70 + "\n")
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True)
