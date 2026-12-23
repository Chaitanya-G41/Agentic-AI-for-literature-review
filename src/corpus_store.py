"""Atomic review membership shared by PDF uploads and arXiv imports."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import time

from src.paper_identity import pdf_id


@contextmanager
def review_lock(directory):
    """Use an OS lock so interrupted imports release ownership automatically."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".review.lock").open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        deadline = time.monotonic() + 60
        while True:
            try:
                stream.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise TimeoutError("Review is busy. Retry after the current import finishes.")
                time.sleep(0.05)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def read_review(directory, pdf_directory):
    path = Path(directory) / "active_review.json"
    if path.exists():
        review = json.loads(path.read_text(encoding="utf-8"))
    else:
        review = {"active_paper_ids": [pdf_id(p) for p in sorted(Path(pdf_directory).glob("*.pdf"))], "query": ""}
    review.setdefault("papers", {})
    return review


def save_review(directory, review):
    path = Path(directory) / "active_review.json"
    previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    changed = (previous.get("active_paper_ids") != review["active_paper_ids"]
               or previous.get("query") != review.get("query"))
    review["active_paper_ids"] = list(dict.fromkeys(review["active_paper_ids"]))
    review["count"] = len(review["active_paper_ids"])
    review["timestamp"] = datetime.now(timezone.utc).isoformat()
    descriptor, temporary = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(review, stream, indent=2, ensure_ascii=False)
        os.replace(temporary, Path(directory) / "active_review.json")
        if changed:
            for name in ("comparative_analysis.json", "gap_analysis.json",
                         "reports/diagram_data.json", "reports/literature_review_report.md"):
                artifact = Path(directory) / name
                if artifact.exists():
                    artifact.unlink()
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def include_paper(review, path, source, title=None):
    key = pdf_id(path)
    record = review["papers"].setdefault(key, {"sources": []})
    if source not in record["sources"]:
        record["sources"].append(source)
    record["filename"] = Path(path).name
    if title:
        record["title"] = title
    if key not in review["active_paper_ids"]:
        review["active_paper_ids"].append(key)
    return key
