# Model Card — OpenDeepfake Forensics 1.1.0
Operational detectors: documented signal-forensics engines (see registry).
Pretrained adapters (Xception, EfficientNet-B4, ViT, CNN-GRU, AASIST,
RawNet2, wav2vec2, SyncNet): interface implemented, weights NOT bundled,
status `weights_not_bundled`; operator supplies licensed TorchScript
checkpoints. Learned-fusion default parameters are initialisation values,
not dataset-trained. No benchmark accuracy is claimed. Intended use:
forensic triage with human review. Out of scope: identity recognition,
definitive authenticity verdicts.
Unknown/OOD layer: diagonal-Mahalanobis + energy diagnostic over forensic
and frequency features; UNCALIBRATED, not trained on licensed datasets.
Unfamiliar samples are reported INCONCLUSIVE, never authentic by default.
No superiority or competition-readiness claim without independent data.
