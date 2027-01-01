#!/usr/bin/env python3
"""Download legally released pretrained checkpoints (operator machine only).

Weights are NEVER committed to this repository. DeepfakeBench weights are
CC BY-NC 4.0: non-commercial research only, and only usable in a
competition if its rules allow non-commercial pretrained weights.
Requires explicit licence acknowledgement flag.

CommunityForensics (Park & Owens, CVPR 2025) weights/code are MIT:
redistribution allowed with the copyright/permission notice retained
(docs/competition/COMMUNITYFORENSICS_NOTICE.md). The ONNX export used
here is the corrected buildborderless repackaging of the official
OwensLab/commfor-model-384 weights; verify the printed SHA-256.

DINOv2-Large (facebook/dinov2-large) is Apache-2.0
(docs/competition/DINOV2_NOTICE.md). The ONNX int8 export used here
is onnx-community/dinov2-large onnx/model_int8.onnx (311,580,425
bytes, sha256 148c5b2d1b4c4313641561be3e32697a501b4ff760784076ca783
44488b534eb); verify the printed SHA-256 matches.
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
 "communityforensics": {"file": "communityforensics/model.onnx", "size_mb": 87.4,
   "license": "MIT", "source": "CommunityForensics (Park & Owens, CVPR 2025); "
   "OwensLab/commfor-model-384 weights, buildborderless ONNX export",
   "url": "https://huggingface.co/buildborderless/CommunityForensics-DeepfakeDet-ViT/resolve/main/onnx/model.onnx"},
 "clip": {"file": "clip/vision_model_int8.onnx", "size_mb": 306.3,
   "license": "MIT", "source": "CLIP ViT-L/14 (openai/clip-vit-large-patch14); "
   "Xenova ONNX int8 vision export; ensemble member, see "
   "checkpoints/video_ensemble.json",
   "url": "https://huggingface.co/Xenova/clip-vit-large-patch14/resolve/main/onnx/vision_model_int8.onnx"},
 "dinov2": {"file": "dinov2/model_int8.onnx", "size_mb": 311.6,
   "license": "Apache-2.0", "source": "DINOv2-Large "
   "(facebook/dinov2-large); onnx-community ONNX int8 export",
   "url": "https://huggingface.co/onnx-community/dinov2-large/resolve/main/onnx/model_int8.onnx"},
}

# The three optional side-download members that unlock full video
# power (core AUC 0.655 -> full ensemble 0.907, +UnivFD head already
# shipped in checkpoints/video_ensemble.json -> 0.916; the
# mouth-temporal members ship as text in
# checkpoints/mouth_temporal.json and need the CLIP download plus
# OpenCV at runtime, no extra download). All MIT or
# Apache-2.0; "download all" fetches exactly these, nothing else.
FULL_POWER = ["communityforensics", "clip", "dinov2"]

def download_one(name, out_dir, accept_noncommercial=False):
    info = CATALOG[name]
    if info["license"] not in ("MIT", "Apache-2.0") \
            and not accept_noncommercial:
        print("REFUSED: pass --accept-noncommercial-license after checking "
              "CC BY-NC 4.0 and your competition rules."); return 2
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    dest = out / info["file"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {name} ({info['size_mb']} MB, {info['license']}) ...")
    print(f"  {info['url']}")
    urllib.request.urlretrieve(info["url"], dest)
    h = hashlib.sha256(dest.read_bytes()).hexdigest()
    note = ("ONNX model: optional video member, needs onnxruntime "
            "(pip install -e '.[cf]'); MIT notice in "
            "docs/competition/COMMUNITYFORENSICS_NOTICE.md"
            if name == "communityforensics" else
            "ONNX model: optional video member, needs onnxruntime "
            "(pip install -e '.[cf]'); Apache-2.0 notice in "
            "docs/competition/DINOV2_NOTICE.md"
            if name == "dinov2" else
            "ONNX model: optional video member, needs onnxruntime "
            "(pip install -e '.[cf]'); MIT notice in "
            "docs/competition/UNIVFD_NOTICE.md"
            if name == "clip" else
            "state_dict checkpoint: convert/wrap to TorchScript with "
            "scripts/convert_checkpoint.py before ODF_CHECKPOINT_* use")
    meta = {**info, "sha256": h, "path": str(dest), "note": note}
    (out / (name + ".json")).write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2)); return 0

def main():
    ap = argparse.ArgumentParser(
        description="Download optional side models. The core needs no "
                    "downloads; full video power (AUC 0.916) needs the "
                    "three optional members: download all")
    ap.add_argument("cmd", choices=["list", "download"])
    ap.add_argument("name", nargs="?",
                    choices=sorted(CATALOG) + ["all"],
                    help="'all' = communityforensics + clip + dinov2 "
                         "(~705 MB total, MIT/Apache-2.0)")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--accept-noncommercial-license", action="store_true",
                    help="required: confirms CC BY-NC 4.0 + competition rules allow it")
    a = ap.parse_args()
    if a.cmd == "list":
        print(json.dumps(CATALOG, indent=2)); return 0
    if not a.name:
        print("name required"); return 2
    names = FULL_POWER if a.name == "all" else [a.name]
    for name in names:
        rc = download_one(name, a.out, a.accept_noncommercial_license)
        if rc:
            return rc
    return 0

if __name__ == "__main__":
    sys.exit(main())
