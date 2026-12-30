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
Image benchmark checkpoint `checkpoints/image_cifake_logreg.json`:
logistic regression on forensic/frequency features trained on CIFAKE
(32x32 AI-generated vs real, not faces; test AUC 0.955, see benchmark
doc). It is a benchmark artefact, NOT integrated into the shipped
image detector and not a face-deepfake model.
Audio checkpoint `checkpoints/audio_lfcc_mlp_asvspoof2019.json`:
LFCC + CQCC-like extra-front-end MLP ensembles with equal-weight
standardised-logit fusion (DSP component excluded: weakest
leave-one-attack-out component), trained on ASVspoof 2019 LA
(ODC-By 1.0, English TTS/VC; subsample eval AUC 0.972, EER 0.081,
extra-MLP component 0.978/0.077, previous stacking fusion
0.961/0.100 — see
benchmark doc for protocol and limits). Integrated as the default
audio score; not AASIST/RawNet2/wav2vec and not proof of spoofing.
