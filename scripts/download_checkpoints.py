#!/usr/bin/env python3
"""Download legally released pretrained checkpoints (operator machine only).

Weights are NEVER committed to this repository. DeepfakeBench weights are
CC BY-NC 4.0: non-commercial research only, and only usable in a
competition if its rules allow non-commercial pretrained weights.
Requires explicit licence acknowledgement flag.
"""
import argparse, hashlib, json, sys, urllib.request
from pathlib import Path

CATALOG = {
 "xception": {"file": "deepfakebench/xception_best.pth", "size_mb": 87.8,
   "license": "CC BY-NC 4.0", "source": "DeepfakeBench (FF++ c23)",
   "url": "https://huggingface.co/ADPer/verity-weights/resolve/main/deepfakebench/xception_best.pth"},
 "efficientnet-b4": {"file": "deepfakebench/effnb4_best.pth", "size_mb": 71.0,
   "license": "CC BY-NC 4.0", "source": "DeepfakeBench (FF++ c23)",
   "url": "https://huggingface.co/ADPer/verity-weights/resolve/main/deepfakebench/effnb4_best.pth"},
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "download"])
    ap.add_argument("name", nargs="?", choices=sorted(CATALOG))
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--accept-noncommercial-license", action="store_true",
                    help="required: confirms CC BY-NC 4.0 + competition rules allow it")
    a = ap.parse_args()
    if a.cmd == "list":
        print(json.dumps(CATALOG, indent=2)); return 0
    if not a.name:
        print("name required"); return 2
    if not a.accept_noncommercial_license:
        print("REFUSED: pass --accept-noncommercial-license after checking "
              "CC BY-NC 4.0 and your competition rules."); return 2
    info = CATALOG[a.name]; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dest = out / Path(info["file"]).name
    print(f"Downloading {a.name} ({info['size_mb']} MB, {info['license']}) ...")
    urllib.request.urlretrieve(info["url"], dest)
    h = hashlib.sha256(dest.read_bytes()).hexdigest()
    meta = {**info, "sha256": h, "path": str(dest),
            "note": "state_dict checkpoint: convert/wrap to TorchScript with "
                    "scripts/convert_checkpoint.py before ODF_CHECKPOINT_* use"}
    (out / (a.name + ".json")).write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2)); return 0

if __name__ == "__main__":
    sys.exit(main())
