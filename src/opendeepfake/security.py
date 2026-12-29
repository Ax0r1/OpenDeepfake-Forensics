"""Secure ingestion: magic-byte validation, size limits, traversal protection."""
from __future__ import annotations
import os, re
from pathlib import Path

MAX_BYTES = int(os.environ.get("ODF_MAX_BYTES", 200 * 1024 * 1024))
MAX_VIDEO_SECONDS = float(os.environ.get("ODF_MAX_VIDEO_SECONDS", 3600))

MAGIC = [
    ("image/jpeg", b"\xff\xd8\xff"), ("image/png", b"\x89PNG\r\n\x1a\n"),
    ("image/webp", b"RIFF"), ("image/gif", b"GIF8"), ("image/bmp", b"BM"),
    ("audio/wav", b"RIFF"), ("audio/flac", b"fLaC"), ("audio/ogg", b"OggS"),
    ("audio/mpeg", b"ID3"), ("video/mp4", b"\x00\x00\x00"), ("video/webm", b"\x1a\x45\xdf\xa3"),
]
EXT_TYPE = {".jpg":"image",".jpeg":"image",".png":"image",".webp":"image",".bmp":"image",".gif":"image",
 ".mp4":"video",".mov":"video",".mkv":"video",".webm":"video",".avi":"video",
 ".wav":"audio",".mp3":"audio",".flac":"audio",".m4a":"audio",".ogg":"audio"}

class ValidationError(ValueError):
    pass

def sanitize_filename(name: str) -> str:
    base = Path(str(name)).name
    base = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    if base in ("", ".", "..") or base.startswith("."):
        raise ValidationError("invalid filename")
    return base[:180]

def safe_join(base, name):
    base = Path(base).resolve()
    target = (base / sanitize_filename(name)).resolve()
    if base not in target.parents and target != base:
        raise ValidationError("path traversal rejected")
    return target

def sniff_bytes(data: bytes) -> str:
    data = bytes(data[:64])
    if len(data) >= 12 and data[4:8] == b"ftyp":
        return "video/mp4"
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "audio/wav"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:2] == b"\xff\xfb":
        return "audio/mpeg"
    for mime, magic in MAGIC:
        if data.startswith(magic) and mime not in ("image/webp","audio/wav","video/mp4"):
            return mime
    return "application/octet-stream"

def sniff(path) -> str:
    return sniff_bytes(Path(path).read_bytes()[:64])

def media_type_for(filename: str, data: bytes | None = None) -> str | None:
    """Media type implied by extension, cross-checked against magic bytes
    when data is supplied. Returns None for unsupported/mismatched files."""
    ext = Path(str(filename)).suffix.lower()
    media = EXT_TYPE.get(ext)
    if media is None:
        return None
    if data is not None:
        if not data:
            return None
        mime = sniff_bytes(data)
        if mime != "application/octet-stream" and not mime.startswith(media + "/"):
            return None
        # Formats with reliable magic must actually carry it (mirrors
        # validate_file); container formats are probed by ffmpeg later.
        if mime == "application/octet-stream" and ext in (".jpg", ".jpeg", ".png", ".wav", ".flac"):
            return None
    return media

def validate_file(path, max_bytes=MAX_BYTES) -> dict:
    p = Path(path)
    if not p.is_file():
        raise ValidationError(f"file not found: {p.name}")
    size = p.stat().st_size
    if size == 0:
        raise ValidationError("empty file")
    if size > max_bytes:
        raise ValidationError(f"file too large: {size} > {max_bytes}")
    ext = p.suffix.lower()
    media = EXT_TYPE.get(ext)
    if media is None:
        raise ValidationError(f"unsupported extension: {ext}")
    mime = sniff(p)
    # Extension/magic agreement for formats with reliable magic; container
    # formats (mkv/mov/m4a) are accepted by extension and probed by ffmpeg.
    reliable = {"image": ("image/",), "audio": ("audio/",), "video": ("video/",)}
    if mime != "application/octet-stream" and not mime.startswith(reliable[media]):
        raise ValidationError(f"extension/magic mismatch: {ext} vs {mime}")
    if mime == "application/octet-stream" and ext in (".jpg",".jpeg",".png",".wav",".flac"):
        raise ValidationError("unrecognised file signature")
    return {"path": str(p), "name": sanitize_filename(p.name), "size": size,
            "media_type": media, "mime": mime, "extension": ext}
