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
LFCC + CQCC-like extra + prosody/physiology (phys) front-end MLP
ensembles with equal-weight standardised-logit fusion (extra-logreg
and DSP components excluded by leave-one-attack-out selection),
trained on ASVspoof 2019 LA
(ODC-By 1.0, English TTS/VC; subsample eval AUC 0.976, EER 0.072,
previous component set 0.972/0.081, extra-MLP component
0.978/0.077 — see
benchmark doc for protocol and limits). Integrated as the default
audio score; not AASIST/RawNet2/wav2vec and not proof of spoofing.
Face checkpoint `checkpoints/face_open_ensemble.json`:
skin-cascade localisation + 310-d region forensic features
(316-d front end minus localisation descriptors) + NumPy MLP
ensemble/logreg logit fusion, trained on openly licensed still
faces (FRLL CC BY 4.0, DiM-FRLL morphs CC BY-SA 4.0, FairFace
CC BY 4.0, FFHQ-CC per-photo CC-BY/PDM/CC0, Syn-Vis CC0, plus
self-generated local manipulations of train reals). Identity-
disjoint eval: morph AUC 0.988/EER 0.057, synthetic AUC
0.960/EER 0.116, local-manipulation AUC 0.904, 256 px diagnostic
AUC 0.983; gate coverage 49-100% by stratum. Integrated as the
image score when a face passes the gate and pooled per frame for
video; no face means heuristic evidence at lower confidence,
never authentic. NOT trained or benchmarked on
FaceForensics++/Celeb-DF face-swap video; leave-one-stratum-out
shows no generalisation to a wholly unseen manipulation family.
See docs/competition/BENCHMARK_RESULTS.md and
docs/competition/FACE_EXPERIMENT_LOG.md. One-command check:
`python scripts\face_quick.py` (bundled held-out sample, or the
operator's licensed FaceForensics++/Celeb-DF folder when present;
Celeb-DF is sealed eval-only there).
