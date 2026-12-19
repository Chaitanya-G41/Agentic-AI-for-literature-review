"""Paper keys belong to ingestion. Bibliographic identifiers are optional."""
import hashlib
import json
from pathlib import Path
import re


def pdf_id(filename):
    # Both downloaded papers and managed uploads use <key>_<display name>.pdf.
    return Path(filename).stem.partition("_")[0]


def store_upload(directory, filename, content):
    digest = hashlib.sha256(content).hexdigest()
    directory = Path(directory)
    for existing in directory.glob("*.pdf"):
        if existing.stat().st_size == len(content) and existing.read_bytes() == content:
            return existing
    key = "local-" + digest[:24]
    label = re.sub(r'[^\w .()-]', '-', Path(filename).stem)[:80].strip() or "paper"
    path = directory / f"{key}_{label}.pdf"
    with path.open("xb") as stream:
        stream.write(content)
    return path


def missing_id(value):
    return str(value or "").strip().casefold() in {"", "n/a", "na", "none", "null", "unknown", "not reported"}


def read_schema(stream):
    """Recover placeholder IDs in memory only when the paired parser agrees."""
    data = json.load(stream)
    path = Path(stream.name)
    if not path.name.endswith("_schema.json"):
        return data
    key = path.name.removesuffix("_schema.json")
    actual = data.get("paper_id")
    if actual == key and not missing_id(key):
        return data
    parsed = path.with_name(key + "_parsed.json")
    if missing_id(actual) and not missing_id(key) and parsed.is_file():
        source = json.loads(parsed.read_text(encoding="utf-8"))
        if source.get("paper_id") == key:
            return dict(data, paper_id=key)
    raise ValueError(f"Review paper identity in {path.name}: found {actual!r}, expected {key!r}")


def preview(directory):
    for path in sorted(Path(directory).glob("*_schema.json")):
        try:
            with path.open(encoding="utf-8") as stream:
                record = read_schema(stream)
                stream.seek(0)
                original = json.load(stream).get("paper_id")
            if record["paper_id"] != original:
                print(f"{path.name}: {original!r} -> {record['paper_id']} (on read)")
        except (ValueError, OSError) as error:
            print(f"Conflict: {path.name}: {error}")


if __name__ == "__main__":
    preview("data/extracted_schemas")
