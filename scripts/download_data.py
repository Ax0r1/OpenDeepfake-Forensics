#!/usr/bin/env python3
"""Legal dataset/checkpoint acquisition helper. No card, no bypass.

Only openly-licensed resources are fetched automatically, and only
with --yes after the licence is printed. Form-gated datasets
(FaceForensics++, Celeb-DF, FakeAVCeleb) are NEVER fetched here:
the script prints the official request route. Nothing is
redistributed; downloads land in gitignored data/ or checkpoints/.
Verify every licence at the source before use - summaries change.
"""
import argparse, hashlib, sys, urllib.request
from pathlib import Path

RESOURCES={
 "asvspoof2019": {
   "kind":"dataset","modality":"audio","access":"open",
   "license":"ODC-By 1.0 (attribution)",
   "page":"https://datashare.ed.ac.uk/handle/10283/3336",
   "note":"Official Edinburgh DataShare record; download LA/PA zips from the page. ~7.5GB LA.",
   "url":None},
 "wavefake": {
   "kind":"dataset","modality":"audio","access":"open",
   "license":"CC BY-SA 4.0",
   "page":"https://zenodo.org/records/5270336",
   "note":"Zenodo record; generated clips only - pair with a real-speech corpus (e.g. ASVspoof bonafide) and mind speaker leakage.",
   "url":None},
 "faceforensics": {
   "kind":"dataset","modality":"video","access":"request_form",
   "license":"Non-commercial research (TUM terms of use)",
   "page":"https://github.com/ondyari/FaceForensics",
   "note":"Fill the official Google form; authors issue a download script. Do not use third-party mirrors.",
   "url":None},
 "celebdf": {
   "kind":"dataset","modality":"video","access":"request_form",
   "license":"Non-commercial research only",
   "page":"https://github.com/yuezunli/celeb-deepfakeforensics",
   "note":"Official request form; keep as sealed cross-dataset test, never train on it if you report it as unseen.",
   "url":None},
 "fakeavceleb": {
   "kind":"dataset","modality":"audio_visual","access":"request_form",
   "license":"Research use under request terms",
   "page":"https://github.com/DASH-Lab/FakeAVCeleb",
   "note":"Google request form; accepted applicants receive the download script.",
   "url":None},
 "dfdc": {
   "kind":"dataset","modality":"video","access":"account_license",
   "license":"DFDC licence acceptance (Kaggle/Meta)",
   "page":"https://ai.meta.com/datasets/dfdc/",
   "note":"Free Kaggle account + licence acceptance; full set is ~470GB, start with a few parts. No card needed for Kaggle datasets.",
   "url":None},
 "verity_weights": {
   "kind":"checkpoint","modality":"image","access":"open",
   "license":"CC BY-NC 4.0 (DeepfakeBench checkpoints); non-commercial",
   "page":"https://huggingface.co/ADPer/verity-weights",
   "note":"Xception/EfficientNet-B4 FF++ c23 checkpoints with SHA-256 manifest. Research/competition use only if the competition permits non-commercial weights - check rules.",
   "url":None},
}

def sha256_file(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""): h.update(chunk)
    return h.hexdigest()

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=["list","info","fetch","verify"])
    ap.add_argument("name",nargs="?")
    ap.add_argument("--yes",action="store_true",help="confirm licence reviewed")
    ap.add_argument("--out",default="data")
    ap.add_argument("--file",default=None,help="file to hash for verify")
    args=ap.parse_args(argv)
    if args.action=="list":
        for k,v in RESOURCES.items():
            print(f"{k:16s} {v['modality']:13s} {v['access']:16s} {v['license']}")
        return 0
    if args.action=="verify":
        if not args.file: print("--file required",file=sys.stderr); return 2
        print(sha256_file(args.file)); return 0
    res=RESOURCES.get(args.name or "")
    if res is None:
        print(f"unknown resource; choose from {sorted(RESOURCES)}",file=sys.stderr); return 2
    print(f"{args.name}: {res['license']}\n  {res['page']}\n  {res['note']}")
    if args.action=="info": return 0
    # fetch
    if res["access"]!="open":
        print("NOT FETCHED: access is gated by the provider. Follow the official route above; "
              "this script never bypasses request forms or licences.")
        return 3
    if not args.yes:
        print("Re-run with --yes after reading the licence at the source."); return 3
    if not res["url"]:
        print("Open the page above and download the archive manually (provider "
              "serves files behind its own record page), then run: "
              "python scripts/download_data.py verify --file <archive>")
        return 0
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    dest=out/Path(res["url"]).name
    print(f"downloading {res['url']} -> {dest}")
    if not res["url"].startswith("https://"): raise ValueError("registry URL must be https")
    urllib.request.urlretrieve(res["url"],dest)  # nosec B310 - https-only fixed registry URL
    print("sha256",sha256_file(dest))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
