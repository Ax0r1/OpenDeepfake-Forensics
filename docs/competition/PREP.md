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

## Exact steps on the Windows GPU laptop (RTX 3060 Laptop, 6GB VRAM)

Audio training is one command. Prerequisites: CUDA build of PyTorch
installed in the virtual environment, and ASVspoof 2019 `LA.zip`
downloaded from Edinburgh DataShare and extracted so that
`data\asvspoof2019\LA` contains `ASVspoof2019_LA_cm_protocols\` plus
the `ASVspoof2019_LA_train\flac`, `ASVspoof2019_LA_dev\flac` and
`ASVspoof2019_LA_eval\flac` folders. In PowerShell, from the
repository root:

```powershell
.\.venv\Scripts\Activate.ps1
python scripts/train_audio_gpu.py --data data\asvspoof2019\LA
```

That single command: reads the official protocols
(`ASVspoof2019.LA.cm.train.trn.txt`, `.dev.trl.txt`, `.eval.trl.txt`),
builds `data\manifests\asvspoof2019_la_{train,dev,eval}.csv`, trains
a RawNet2-style sinc-front-end network on the train partition only
(64,600-sample 16 kHz raw segments, batch 16, fp16 autocast, light
gain/noise/time-mask augmentation, class-balanced sampling, up to 50
epochs with early stopping), selects the checkpoint and operating
threshold on dev EER, and scores eval once (unseen attacks A07-A19).
Outputs: `checkpoints\audio_gpu.pt` (best dev EER; a resumable
`audio_gpu_last.pt` is also kept) and
`benchmarks\audio_gpu_results.json` (dev/eval AUC and EER, per-attack
eval AUC/EER, counts, config, hardware). If interrupted, resume with
`python scripts/train_audio_gpu.py --resume`. A short smoke run is
`--max-per-class 200 --epochs 1` (flagged as limited in the results
file; not a benchmark). Without PyTorch or a visible CUDA GPU the
script stops with a clear error and writes no checkpoint or results.
Expect the full run to take on the order of hours on this laptop;
per-epoch dev AUC/EER is printed as it goes.

Remaining preparation steps:

```bash
# 1) WaveFake from Zenodo for cross-generator audio testing.
#    Verify downloads: python scripts/download_data.py verify --file <zip>
# 2) Request FaceForensics++ + Celeb-DF + FakeAVCeleb via official forms today;
#    approval takes time. DFDC via Kaggle licence acceptance.
# 3) Image/video training with configs/train_image_gpu.json once licensed
#    face data arrives (batch sizes must fit 6GB; halve batch on OOM).
# 4) Calibrate on the calibration split only; pick threshold on validation only.
# 5) Sealed evaluation ONCE: Celeb-DF, DFDC sample, WaveFake.
#    (ASVspoof LA eval is scored by train_audio_gpu.py as above.)
# 6) Ensemble (EfficientNet-B4 + Xception + ViT, logit average) + TTA views;
#    robustness conditions from configs/competition_benchmark.json.
# 7) Competitor comparison on identical ids:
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
GPU training configs, benchmark protocol, and the one-command audio
GPU trainer (`scripts/train_audio_gpu.py`; protocol parsing, manifest
building and metrics unit-tested on synthetic fixtures). NOT RUN:
the GPU audio training itself and sealed benchmarks (no GPU and no
licensed datasets in the build environment), so
`benchmarks/audio_gpu_results.json` does not exist yet and no GPU
audio number is claimed. Championship cannot be promised; this
protocol is how superiority would be proven.
