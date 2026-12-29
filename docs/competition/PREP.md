# Competition preparation (v1.1.0)

Goal: enter a competition with measured, reproducible evidence - not
claims. Nothing in this document is a result. Results exist only
after the protocol below is run on legally obtained data.

## What is legally downloadable without a card (checked 2026-12-29)

| Resource | Access | Licence | Role |
|---|---|---|---|
| ASVspoof 2019 LA/PA | Open (Edinburgh DataShare) | ODC-By 1.0 | Audio train/dev/eval; eval attacks are unseen in training |
| WaveFake | Open (Zenodo) | CC BY-SA 4.0 | Audio cross-generator test (fake-only; pair with real speech) |
| DFDC | Free Kaggle account + licence acceptance | DFDC licence | Sealed video cross-dataset test (start with a few parts; full ~470GB) |
| FaceForensics++ | Official request form (TUM) | Non-commercial research | Primary video/image training |
| Celeb-DF v2 | Official request form | Non-commercial research | Sealed cross-dataset test - never train on it |
| FakeAVCeleb | Official request form | Research terms | Audio-visual training/test |
| DeepfakeBench checkpoints (Xception, EfficientNet-B4, FF++ c23) | Open mirror on Hugging Face | CC BY-NC 4.0 | Warm-start / baseline ONLY if competition rules allow non-commercial weights |

Re-read every licence at the source before use; summaries change.
Form-gated sets must come from the authors, never third-party mirrors.
`python scripts/download_data.py list|info <name>` prints routes and
licences; it refuses to bypass any gate.

## Exact steps on Muhammed's GPU laptop (16GB VRAM / 32GB RAM)

```bash
git clone https://github.com/Ax0r1/OpenDeepfake-Forensics.git
cd OpenDeepfake-Forensics
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .[api,ml]                        # torch CUDA build from pytorch.org first if needed
python -m opendeepfake hardware                 # must show your NVIDIA GPU + CUDA
python scripts/download_data.py list
# 1) Audio first (fully open): download ASVspoof 2019 LA from DataShare,
#    WaveFake from Zenodo. Verify: python scripts/download_data.py verify --file <zip>
# 2) Request FaceForensics++ + Celeb-DF + FakeAVCeleb via official forms today;
#    approval takes time. DFDC via Kaggle licence acceptance.
# 3) Build manifests (id,path,label,source_video_id/speaker_id,identity_id,generator)
#    then: opendeepfake datasets validate --name <set> --manifest <csv>
# 4) Train with configs/train_image_gpu.json and configs/train_audio_gpu.json
#    (batch sizes sized for 16GB; on OOM halve batch, double grad_accum).
# 5) Calibrate on the calibration split only; pick threshold on validation only.
# 6) Sealed evaluation ONCE: Celeb-DF, DFDC sample, ASVspoof LA eval, WaveFake.
# 7) Ensemble (EfficientNet-B4 + Xception + ViT, logit average) + TTA views;
#    robustness conditions from configs/competition_benchmark.json.
# 8) Competitor comparison on identical ids:
#    opendeepfake compare --labels labels.json --system ours=ours.csv --system rival=rival.csv
```

## Benchmark protocol (anti-self-deception rules)

- Sealed sets are never trained on, never threshold-tuned on, and are
  evaluated once per frozen checkpoint.
- Threshold from validation; calibration from its own split.
- Report ROC-AUC, PR-AUC, EER, balanced accuracy, MCC, TPR@1%FPR,
  Brier, ECE with paired cluster-bootstrap CIs (by source video /
  speaker), plus latency/throughput/peak VRAM.
- Leave-one-generator-out (FF++ manipulation families, ASVspoof
  attack families) measures unknown-generator generalisation.
- Robustness: JPEG q50/q70, resize 0.5, noise, blur, crop; audio
  SNR 20/10dB and 8kHz roundtrip - reported per condition.
- Competitors run on the identical manifest; incomplete coverage is
  flagged, and AUC differences get paired-bootstrap CIs. A win is
  claimed only where the CI excludes 0 on that set.
- Anything not run is reported NOT RUN with the reason. No invented
  numbers, ever.

## Honest status today

Implemented and tested here: ensemble/TTA combination, robustness
augmentation, competitor comparison harness, download/licence helper,
GPU training configs, benchmark protocol. NOT RUN: real training and
sealed benchmarks (no GPU and no licensed datasets in the build
environment). Championship cannot be promised; this protocol is how
superiority would be proven.
