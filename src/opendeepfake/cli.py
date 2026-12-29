"""CLI: opendeepfake analyze|models|evaluate|report|serve"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from .service import analyze
from .reporting import write_pdf
from .registry import list_models
from .security import ValidationError

def main(argv=None):
    ap = argparse.ArgumentParser(prog="opendeepfake")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze"); a.add_argument("kind", choices=["image","video","audio","media"])
    a.add_argument("file"); a.add_argument("--fps", type=float, default=1.0)
    a.add_argument("--out", default=None); a.add_argument("--pdf", default=None)
    a.add_argument("--heatmap-dir", default=None)
    sub.add_parser("models").add_argument("action", choices=["list"])
    e = sub.add_parser("evaluate"); e.add_argument("--scores", required=True,
        help="JSON file: {scores:[...], labels:[...]}")
    s = sub.add_parser("serve"); s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "analyze":
            report = analyze(args.file, fps=args.fps, heatmap_dir=args.heatmap_dir)
            if args.kind != "media" and report.media_type != args.kind:
                print(f"warning: file is {report.media_type}, not {args.kind}", file=sys.stderr)
            text = report.to_json()
            if args.out:
                Path(args.out).write_text(text)
            if args.pdf:
                write_pdf(report.to_dict(), args.pdf)
            print(text)
            return 0
        if args.cmd == "models":
            print(json.dumps(list_models(), indent=2)); return 0
        if args.cmd == "evaluate":
            from .evaluation import metrics, bootstrap_ci
            data = json.loads(Path(args.scores).read_text())
            result = metrics(data["scores"], data["labels"])
            result["roc_auc_ci"] = bootstrap_ci(data["scores"], data["labels"])
            print(json.dumps(result, indent=2, default=str)); return 0
        if args.cmd == "serve":
            from .api import serve
            serve(args.host, args.port); return 0
    except (ValidationError, FileNotFoundError) as e:
        print(json.dumps({"error": str(e)}), file=sys.stderr); return 2
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
