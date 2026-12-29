"""Provenance: EXIF/XMP/container metadata + C2PA Content Credentials
detection. Independent of detector scores. Absence of C2PA is never
treated as evidence of manipulation."""
from __future__ import annotations
import re
from pathlib import Path
from .common import file_hash

def analyze_provenance(path) -> dict:
    p = Path(path)
    data = p.read_bytes()[: 8 * 1024 * 1024]
    result = {"file_hash_sha256": file_hash(p), "file_size": p.stat().st_size,
              "exif": {}, "xmp_present": b"<x:xmpmeta" in data or b"http://ns.adobe.com/xap/1.0/" in data,
              "c2pa": {"status": "credential_unavailable", "markers": [], "validation_level": "marker_detection_only", "cryptographic_validation": "NOT_RUN", "signature_trust": "unknown"},
              "container_markers": []}
    # C2PA / JUMBF box markers in JPEG APP11 / MP4 uuid / PNG caBX.
    for marker in (b"c2pa", b"jumb", b"caBX", b"c2ma", b"c2cl"):
        if marker in data:
            result["c2pa"]["markers"].append(marker.decode())
    if result["c2pa"]["markers"]:
        # Marker presence only; full manifest signature validation needs the
        # C2PA SDK + trust list, which is an operator deployment choice.
        result["c2pa"]["status"] = "credential_detected_unvalidated"
        result["c2pa"]["cryptographic_validation"] = "NOT_RUN - requires c2pa-python + trust list"
        result["c2pa"]["note"] = ("C2PA markers found. Cryptographic manifest validation "
                                  "requires c2pa-python and a trust list; not claimed here.")
    for marker in (b"ftyp", b"moov", b"Exif", b"Photoshop", b"Adobe", b" Lavf", b"HandBrake"):
        if marker in data:
            result["container_markers"].append(marker.decode(errors="ignore").strip())
    try:
        from PIL import Image
        from PIL.ExifTags import TAGS
        im = Image.open(p); im.load()
        result["image_format"] = im.format
        result["dimensions"] = list(im.size)
        exif = im.getexif()
        for k, v in list(exif.items())[:50]:
            result["exif"][str(TAGS.get(k, k))] = str(v)[:200]
        if im.info:
            result["image_info_keys"] = [str(k) for k in im.info.keys()]
        im.close()
    except Exception:
        pass
    # Embedded timestamps / software strings (observed metadata only).
    sw = re.findall(rb"(?:Software|CreatorTool|Producer)[^\x00<]{0,80}", data[: 1024 * 1024])
    if sw:
        result["software_strings"] = [s.decode(errors="ignore")[:120] for s in sw[:5]]
    # Optional cryptographic C2PA validation when c2pa-python is installed.
    try:
        import c2pa as _c2pa
        reader = _c2pa.Reader(str(p))
        manifest = reader.json()
        result["c2pa"].update(validation_level="cryptographic_sdk",
            cryptographic_validation="RUN", manifest_present=bool(manifest),
            status="credential_validated_by_sdk" if manifest else "credential_unavailable",
            note="SDK validation run; trust depends on configured trust list.")
    except ImportError:
        result["c2pa"]["sdk"] = "c2pa-python not installed (pip install c2pa-python)"
    except Exception as e:
        result["c2pa"].update(cryptographic_validation="FAILED",
            sdk_error=type(e).__name__)
    result["interpretation"] = ("Provenance is reported independently of detector scores. "
                                "Missing credentials do not imply manipulation.")
    return result
