"""CLI: analyze | models | train | evaluate | benchmark | datasets |
report | system | competition | serve. JSON output, clear exit codes."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from .service import analyze
from .reporting import write_pdf
from .registry import list_models, get_model
from .security import ValidationError, validate_file

def _print(obj): print(json.dumps(obj,indent=2,default=str))

def main(argv=None):
    ap=argparse.ArgumentParser(prog="opendeepfake")
    sub=ap.add_subparsers(dest="cmd",required=True)
    a=sub.add_parser("analyze"); a.add_argument("kind",choices=["image","video","audio","media"])
    a.add_argument("file"); a.add_argument("--fps",type=float,default=1.0)
    a.add_argument("--out",default=None); a.add_argument("--pdf",default=None)
    a.add_argument("--heatmap-dir",default=None); a.add_argument("--device",default="auto")
    a.add_argument("--advisory",action="store_true",help="optional endpoint-model explanation; never alters score")
    m=sub.add_parser("models"); m.add_argument("action",choices=["list","inspect"])
    m.add_argument("name",nargs="?")
    t=sub.add_parser("train"); t.add_argument("what",choices=["fusion-synthetic"])
    e=sub.add_parser("evaluate"); e.add_argument("--scores",default=None)
    e.add_argument("--config",default=None)
    b=sub.add_parser("benchmark"); b.add_argument("--scores",required=True)
    b.add_argument("--out",default=None)
    d=sub.add_parser("datasets"); d.add_argument("action",choices=["validate","split","list"])
    d.add_argument("--name",default=None); d.add_argument("--manifest",default=None)
    d.add_argument("--seed",type=int,default=42)
    r=sub.add_parser("report"); r.add_argument("action",choices=["export"])
    r.add_argument("analysis_id"); r.add_argument("--format",choices=["json","pdf"],default="json")
    r.add_argument("--out",default=None)
    sub.add_parser("system")
    sub.add_parser("hardware"); sub.add_parser("providers")
    c=sub.add_parser("competition"); c.add_argument("action",choices=["predict"])
    c.add_argument("--manifest",required=True); c.add_argument("--out",required=True)
    c.add_argument("--format",choices=["csv","json"],default=None)
    c.add_argument("--columns",default="id,score,assessment")
    cp=sub.add_parser("compare"); cp.add_argument("--labels",required=True)
    cp.add_argument("--system",action="append",required=True,help="name=scores.csv|json")
    cp.add_argument("--out",default=None)
    s=sub.add_parser("serve"); s.add_argument("--host",default="127.0.0.1")
    s.add_argument("--port",type=int,default=8000)
    args=ap.parse_args(argv)
    try:
        if args.cmd=="analyze":
            info=validate_file(args.file)
            if args.kind!="media" and info["media_type"]!=args.kind:
                print(json.dumps({"error":f"file is {info['media_type']}, not {args.kind}; "
                                  f"use 'analyze {info['media_type']}' or 'analyze media'"}),
                      file=sys.stderr); return 2
            report=analyze(args.file,fps=args.fps,heatmap_dir=args.heatmap_dir)
            if args.advisory:
                from .providers import advise
                print(json.dumps({"advisory":advise(report.to_dict())},indent=2))
            text=report.to_json()
            if args.out: Path(args.out).write_text(text)
            if args.pdf: write_pdf(report.to_dict(),args.pdf)
            print(text); return 0
        if args.cmd=="models":
            if args.action=="inspect":
                model=get_model(args.name or "")
                if model is None:
                    print(json.dumps({"error":"model not found"}),file=sys.stderr); return 2
                _print(model)
            else: _print(list_models())
            return 0
        if args.cmd=="train":
            import subprocess
            script=Path(__file__).resolve().parents[2]/"scripts"/"train_synthetic_fusion.py"
            return subprocess.run([sys.executable,str(script)]).returncode
        if args.cmd in ("evaluate","benchmark"):
            from .evaluation import metrics, bootstrap_ci, reliability_diagram
            src=args.scores or args.config
            if not src:
                print(json.dumps({"error":"--scores or --config required"}),file=sys.stderr); return 2
            data=json.loads(Path(src).read_text())
            result=metrics(data["scores"],data["labels"])
            result["roc_auc_ci"]=bootstrap_ci(data["scores"],data["labels"])
            if args.cmd=="benchmark":
                result["reliability"]=reliability_diagram(data["scores"],data["labels"])
                result["note"]="Metrics describe the supplied scores only; no benchmark claim."
                if args.out: Path(args.out).write_text(json.dumps(result,indent=2,default=str))
            _print(result); return 0
        if args.cmd=="datasets":
            from .datasets import DATASETS, DatasetAdapter
            if args.action=="list": _print(DATASETS); return 0
            if not args.name or not args.manifest:
                print(json.dumps({"error":"--name and --manifest required"}),file=sys.stderr); return 2
            ad=DatasetAdapter(args.name,args.manifest); ad.load(verify_files=True)
            if args.action=="validate": _print(ad.summary())
            else:
                tr,va,te=ad.split(seed=args.seed)
                _print({"train":len(tr),"validation":len(va),"test":len(te),
                        "group_disjoint":True,"seed":args.seed})
            return 0
        if args.cmd=="report":
            from .jobs import JobStore
            rep=JobStore().get_report(args.analysis_id)
            if rep is None:
                print(json.dumps({"error":"report not found"}),file=sys.stderr); return 2
            if args.format=="pdf":
                out=args.out or f"{args.analysis_id}.pdf"; write_pdf(rep,out); _print({"pdf":out})
            else:
                text=json.dumps(rep,indent=2)
                if args.out: Path(args.out).write_text(text)
                print(text)
            return 0
        if args.cmd=="hardware":
            from .hardware import discover,suggest_batch
            _print({"hardware":discover(),"suggestion":suggest_batch()}); return 0
        if args.cmd=="providers":
            from .providers import provider_status
            _print(provider_status()); return 0
        if args.cmd=="system":
            import platform
            from .common import VERSION
            from .fusion import learned_model
            _print({"version":VERSION,"python":sys.version.split()[0],
                    "os":platform.system(),"models":len(list_models()),
                    "fusion_trained_on":learned_model().get("trained_on")})
            return 0
        if args.cmd=="competition":
            from .competition import predict_manifest, export_predictions, reproducibility_manifest
            preds=predict_manifest(args.manifest)
            export_predictions(preds,args.out,fmt=args.format,
                               columns=tuple(args.columns.split(",")))
            repro=reproducibility_manifest(preds,args.manifest)
            Path(str(args.out)+".reproducibility.json").write_text(json.dumps(repro,indent=2))
            _print({"predictions":len(preds),"out":args.out,"errors":repro["errors"]})
            return 0
        if args.cmd=="compare":
            from .compare import compare_systems, load_score_file
            labels={str(k):int(v) for k,v in json.loads(Path(args.labels).read_text()).items()}
            systems={}
            for spec in args.system:
                name,_,path=spec.partition("=")
                if not path: print(json.dumps({"error":"--system name=path"}),file=sys.stderr); return 2
                systems[name]=load_score_file(path)
            result=compare_systems(systems,labels)
            if args.out: Path(args.out).write_text(json.dumps(result,indent=2,default=str))
            _print(result); return 0
        if args.cmd=="serve":
            from .api import serve
            try:
                serve(args.host,args.port)
            except RuntimeError as e:
                print(json.dumps({"error":str(e)}),file=sys.stderr); return 2
            return 0
    except (ValidationError,FileNotFoundError,ValueError) as e:
        print(json.dumps({"error":str(e)}),file=sys.stderr); return 2
    return 0

if __name__=="__main__":
    raise SystemExit(main())
