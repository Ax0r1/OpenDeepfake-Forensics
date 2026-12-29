"""JSON + PDF forensic reports. PDF writer is dependency-free."""
from __future__ import annotations
import json
from pathlib import Path

def _esc(s):
    return str(s).replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

def report_lines(report: dict):
    lines = ["OpenDeepfake Forensics - Forensic Report",
             f"Analysis ID: {report['analysis_id']}",
             f"File: {report['file_name']}  ({report['media_type']}, {report['file_size']} bytes)",
             f"SHA-256: {report['file_hash']}",
             f"Overall assessment: {report['overall_assessment']}",
             f"Fusion score: {report['fusion'].get('score')}  "
             f"confidence: {report['fusion'].get('confidence')}  "
             f"uncertainty: {report['fusion'].get('uncertainty')}", ""]
    for name, m in report["modules"].items():
        lines.append(f"[{name}] available={m['available']} score={m['score']} "
                     f"confidence={m['confidence']} method={m['method']}")
        for k, v in list(m.get("evidence", {}).items())[:14]:
            if isinstance(v, (dict, list)):
                v = json.dumps(v, default=str)[:160]
            lines.append(f"  {k}: {v}")
    lines += ["", f"Provenance: {json.dumps(report['provenance'].get('c2pa', {}), default=str)}",
              "", "Limitations:"]
    lines += [f"  - {x}" for x in report.get("limitations", [])]
    lines += ["", report["disclaimer"]]
    # Wrap long lines for the simple PDF layout.
    wrapped = []
    for line in lines:
        while len(line) > 108:
            wrapped.append(line[:108]); line = "    " + line[108:]
        wrapped.append(line)
    return wrapped

def write_pdf(report: dict, out_path):
    lines = report_lines(report)
    pages = [lines[i:i+52] for i in range(0, len(lines), 52)] or [[]]
    objects = []
    def obj(body):
        objects.append(body if isinstance(body, bytes) else body.encode())
        return len(objects)
    font_id = obj("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    page_ids = []
    for page in pages:
        content = ["BT /F1 10 Tf 42 800 Td 13 TL"]
        for i, line in enumerate(page):
            safe = _esc(line.encode("latin-1", "replace").decode("latin-1"))
            content.append(f"({safe}) Tj" + (" T*" if i < len(page) - 1 else ""))
        content.append("ET")
        stream = "\n".join(content).encode("latin-1", "replace")
        cid = obj(b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream")
        pid = obj(f"<< /Type /Page /Parent PAGES /MediaBox [0 0 595 842] "
                  f"/Contents {cid} 0 R /Resources << /Font << /F1 {font_id} 0 R >> >> >>")
        page_ids.append(pid)
    pages_id = obj(f"<< /Type /Pages /Kids [{' '.join(f'{p} 0 R' for p in page_ids)}] "
                   f"/Count {len(page_ids)} >>")
    objects = [o.replace(b"PAGES", f"{pages_id} 0 R".encode()) for o in objects]
    catalog_id = obj(f"<< /Type /Catalog /Pages {pages_id} 0 R >>")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects)+1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {len(objects)+1} /Root {catalog_id} 0 R >>\n"
            f"startxref\n{xref}\n%%EOF\n").encode()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_bytes(bytes(out))
    return str(out_path)
