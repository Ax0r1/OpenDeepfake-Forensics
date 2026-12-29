# Acceptance checklist (honest, v1.1.0)

Done and tested:
- [x] DSP signals labelled diagnostic-only; no operational-classifier claim
- [x] Learned fusion trained on in-repo synthetic fixtures + calibration
      (Platt/temperature/isotonic, held-out calibration split)
- [x] Architecture-specific adapters (Xception/EfficientNet/ViT/CNN-GRU/
      AASIST/RawNet2/wav2vec2/SyncNet) with preprocessing + output contracts
- [x] Persistent bounded SQLite jobs, owner authorization, retention
- [x] FastAPI single API implementation, consistent auth, rate limiting
- [x] Dashboard pages (overview/media/video/audio/AV/models/training/
      benchmark/reports), no mock results
- [x] CLI: analyze/models/train/evaluate/benchmark/datasets/report/system/
      competition/serve
- [x] Competition adapter CSV/JSON + reproducibility manifest
- [x] Metrics: balanced accuracy, MCC, AP, TPR@FPR, DET, EER+threshold,
      minDCF, reliability, risk-coverage, group bootstrap
- [x] CI ruff + bandit blocking (no `|| true`) - workflow file must be
      updated by repo owner (Muse has no Workflows permission)
- [x] Docker image installs api+dashboard extras

Not done / unavailable (not claimed):
- [ ] Fine-tuned primary detectors on licensed datasets (FaceForensics++,
      DFDC, Celeb-DF, ASVspoof, FakeAVCeleb) - access/licence + GPU required
- [ ] Cross-dataset / unseen-generator benchmark results - none measured
- [ ] GPU execution test - no GPU in build environment
- [ ] Full C2PA cryptographic validation - marker detection only
- [ ] Trained SyncNet lip-sync model - envelope/motion diagnostic only
- [ ] PostgreSQL/Celery/Redis production deployment - SQLite supported


## Final repair pass (v1.1.0 kept)
PASS: fusion feature schema v2 shared train/inference + checkpoint validation;
interpolated EER; hardware discovery CPU (GPU NOT VERIFIED here);
model states READY/CHECKPOINT_MISSING/CHECKPOINT_INVALID/LOAD_FAILED;
lip-ROI AV diagnostic; 16 dashboard pages; API /hardware /providers;
CLI hardware/providers/--advisory; Gemini/OpenAI/Anthropic/OpenAI-compatible
advisory optional, core without keys.
NOT VERIFIED: GPU/multi-GPU, licensed-dataset training/benchmarks, trained
SyncNet, full C2PA crypto validation. No benchmark accuracy claimed.

## Final repair pass 2 (v1.1.0 kept)
PASS: training.train_fusion canonical 12-feature schema (was 8) with
independent train/calibration/test splits, calibration persistence +
reliability diagram; strict checkpoint schema validation; streaming dataset
hashing, duplicate-content detection, group+identity union-find leakage-safe
splitting, ratio validation, unknown-group refusal; adapter batch inference
with OOM batch-halving (resolution unchanged); C2PA marker vs cryptographic
validation explicitly distinguished; torch fine-tuning loop implemented
(AMP/grad-accum/early-stop/resume).
NOT RUN: torch training (no torch/GPU/licensed data here), GPU/multi-GPU,
licensed-dataset benchmarks, trained SyncNet, full C2PA crypto validation.
No checkpoints or benchmark metrics fabricated.

## Unknown-deepfake pass (v1.1.0 kept)
- PASS: OOD/open-set diagnostic (Mahalanobis+energy, frequency features),
  unfamiliar -> INCONCLUSIVE never authentic; calibration on final fused
  score (weighted is diagnostic only); adapter tensor device placement;
  training scheduler/scaler/best-loss persistence + accumulation flush;
  LOGO/cross-dataset/unseen-manipulation/OOD/robustness framework.
- NOT RUN: LOGO/cross-dataset on licensed data (no access), GPU/multi-GPU
  (no GPU/torch here), trained SyncNet, full C2PA crypto validation.
- Readiness: ready for independent external experimentation only if all
  locally executable tests pass; no superiority claim.

## Competition prep (2026-12-29)
- PASS: ensemble/TTA, robustness augmentation, competitor comparison harness (identical ids, coverage flag, paired AUC-diff CI), legal download helper (gates never bypassed), GPU training configs, sealed-set protocol. 60 tests passed.
- NOT RUN: real training / sealed benchmarks - no GPU or licensed datasets in build environment. No superiority claimed.

## Benchmark run 2026-12-29 (ASVspoof 2019 LA, subsampled)
- PASS: real-data audio benchmark executed (official partitions, seed 42;
  train 1988 / dev 600 / eval 994). DSP logistic regression eval
  ROC-AUC 0.831 [0.803, 0.854], EER 0.238; shipped heuristic AUC 0.517
  (chance level, documented). See docs/competition/BENCHMARK_RESULTS.md.
- NOT RUN: full official eval, image/video benchmarks, neural audio
  checkpoint benchmark (no licensed weights/GPU here).

## LFCC-MLP audio model 2026-12-29 (ASVspoof 2019 LA, same eval subset)
- PASS: trained LFCC-MLP ensemble (8 NumPy MLPs, enlarged official
  train partition 11,574 kept) + DSP-logreg logit fusion integrated
  as default audio score with bundled checkpoint; eval ROC-AUC 0.857
  [0.830, 0.880], AP 0.887, EER 0.239 vs DSP baseline 0.831 / 0.875 /
  0.238 on identical seed-42 eval data. AUC/AP/MCC improved; EER tied.
- NOT RUN: AASIST/RawNet2/wav2vec (no torch/GPU/licensed weights),
  full official eval, image/video benchmarks. No superiority claimed.
