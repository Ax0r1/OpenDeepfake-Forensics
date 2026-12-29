"""Ingestion = validation + hashing + provenance, before any detector runs."""
from .security import validate_file
from .common import file_hash
from .provenance import analyze_provenance
def ingest(path):
    info = validate_file(path)
    info["sha256"] = file_hash(path)
    info["provenance"] = analyze_provenance(path)
    return info
