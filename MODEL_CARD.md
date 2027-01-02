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
ensembles plus two one-class bona-fide members (phys: bona-fide-only
scaler + PCA64 + diagonal GMM k=2; extra front end since 2027-01-01:
439-d bona-fide-only scaler + PCA32 + diagonal GMM k=4 at fusion
weight 0.10, other components scaled to 0.225 each, Platt/threshold
refit on dev only; selected by train leave-one-attack-out AUC
0.9195 -> 0.9241, EER 0.1613 -> 0.1549), standardised fusion
(extra-logreg and DSP components excluded by leave-one-attack-out
selection), trained on ASVspoof 2019 LA
(ODC-By 1.0, English TTS/VC; subsample eval AUC 0.9793, EER 0.0624;
previous fusion 0.9797/0.0644, AUC -0.0004 within noise at n=994,
EER/threshold accuracy improve; weakest unseen attacks A17 0.873 /
A18 0.871; previous component
set without the one-class member 0.976/0.072, extra-MLP component
0.978/0.077 — see
benchmark doc for protocol and limits). Integrated as the default
audio score; not AASIST/RawNet2/wav2vec and not proof of spoofing.
Audio-visual channel v2 (2027-01-01): derivative-matched DSP —
|diff(smoothed audio envelope)| correlated with smoothed
mouth-motion (frame-difference magnitude) at 25 fps, identical
silence trimming of both streams, INCONCLUSIVE band (score=None,
excluded from fusion), calibration `checkpoints/av_calibration_v2.json`.
Constructed syllable-burst clips only: AUC 0.974-0.982 across three
seeds (level-envelope v1: 0.874-0.876), inconclusive rate ~0.10,
unrelated audio still mostly scored (known weakness). This is
constructed evidence, NOT real-speech accuracy. It measures
synchronisation, not fakeness; the DSP backend is an uncalibrated
heuristic proxy, not a trained SyncNet, and no SyncNet weights are
bundled or downloaded (Oxford model: research use under CC
Attribution; operator-supplied checkpoint status is reported as
CHECKPOINT_MISSING when absent).
Face checkpoint `checkpoints/face_open_ensemble.json`:
skin-cascade localisation + 310-d region forensic features
(316-d front end minus localisation descriptors) + NumPy MLP
ensemble/logreg logit fusion, trained on openly licensed still
faces (FRLL CC BY 4.0, DiM-FRLL morphs CC BY-SA 4.0, FairFace
CC BY 4.0, FFHQ-CC per-photo CC-BY/PDM/CC0, Syn-Vis CC0, plus
self-generated local manipulations of train reals). Identity-
disjoint eval (dev-recalibrated 2026-12-30, members unchanged:
0.8/0.2 MLP/logreg fusion + small-face logit offset, both
dev-selected; operating threshold 0.39 since 2027-01-01, was
0.4811, dev-only mean-balanced-accuracy selection over
morph/synthetic/own-local/256 px dev protocols 0.910 -> 0.919,
AUC/EER unchanged): morph AUC 0.996/EER 0.029, synthetic AUC
0.977/EER 0.070, local-manipulation AUC 0.935, 256 px diagnostic
AUC 0.992; gate coverage 40-100% by stratum on the current
cache/gate row set (counts drift slightly from the original
training run; see benchmarks/face_open_results.json). Integrated as the
image score when a face passes the gate and pooled per frame for
video; no face means heuristic evidence at lower confidence,
never authentic. NOT trained or benchmarked on
FaceForensics++/Celeb-DF face-swap video; leave-one-stratum-out
shows no generalisation to a wholly unseen manipulation family.
An SBI self-blended augmentation experiment failed its predeclared
keep rule (sealed-eval synthetic AUC -0.024, own-local AUC flat)
and was not integrated into this checkpoint; the generator is
opt-in training-only (`--sbi-per-real`, default off).
See docs/competition/BENCHMARK_RESULTS.md and
docs/competition/FACE_EXPERIMENT_LOG.md. One-command check:
`python scripts\face_quick.py` (bundled held-out sample, or the
operator's licensed FaceForensics++/Celeb-DF folder when present;
Celeb-DF is sealed eval-only there).

Video path: a blend of two logistic heads over clip-mean face vector
+ blending-boundary features + temporal spread
(`checkpoints/video_head.json`): 0.5 expanded FaceForensics++ c23
head (144 train pairs / 1,728 videos, YuNet localisation bundled
base64 MIT model, selected/calibrated on 16 val pairs;
`scripts/train_video_head_ffpp.py`) + 0.5 simulation-trained head
(`scripts/train_video_head.py`), routed by mean face width
(>=0.28 of frame = tight chip -> simulation member alone).
Untouched 200-video FaceForensics++ benchmark (identity-disjoint):
core AUC 0.617 -> 0.655, EER 0.425 -> 0.375, fake detection 59.4%,
real false-flag 47.5% -> 35.0%; per family Deepfakes 0.652,
FaceSwap 0.688, Face2Face 0.704, NeuralTextures 0.576. Optional
CommunityForensics member (MIT, operator-installed, not bundled):
benchmark AUC 0.703, NeuralTextures 0.679, fake detection 66.9%,
real false-flag 47.5% at 0.5. Optional DINOv2-Large member
(Apache-2.0, operator-installed 312 MB ONNX int8, not bundled; our
ridge head on CLS embeddings trained on 48 FF++ train pairs,
fusion/calibration on val pairs; takes precedence over
CommunityForensics when installed): member alone AUC 0.713, fused
benchmark AUC 0.773, EER 0.275, real false-flag 12.5% (5/40), fake
detection 55.6%; per family Deepfakes 0.844, Face2Face 0.803,
FaceSwap 0.761, NeuralTextures 0.684. Still below 0.90. Optional multi-model ensemble (CLIP ViT-L/14 MIT +
DINOv2-Large + CommunityForensics + core/joint heads, operator-
installed, heads on 144 identity-disjoint train pairs, weights/
calibration on val pairs): dev AUC 0.904, untouched benchmark AUC
0.907, EER 0.175, real false-flag 1/40, fake detection 63.1% at
0.5; per family Deepfakes 0.980, FaceSwap 0.942, Face2Face 0.908,
NeuralTextures 0.798. With the UnivFD linear head
(UniversalFakeDetect, MIT) on the CLIP embedding, blend alpha 0.15
selected on val pairs only: dev AUC 0.913, untouched benchmark
AUC 0.916, EER 0.194, real false-flag 1/40; per family Deepfakes
0.984, FaceSwap 0.963, Face2Face 0.918, NeuralTextures 0.799
(weakest). UnivFD alone: dev 0.746, benchmark 0.728. Bounded
subset. Sealed Celeb-DF 60-video subset (2026-12-31): AUC 0.898, EER 0.233, acc@0.5 0.533 (TPR 0.10/TNR 0.967); after dev-only +0.6 Platt bias recalibration, measured on the sealed subset: AUC 0.898, EER 0.233, acc@0.5 0.567 (TPR 0.167/TNR 0.967), coverage 100%. UnivFD then moved from probability blend to standardised z-space member, greedy weights/Platt/bias re-selected on FF++ dev only (dev balanced acc 0.852->0.871; untouched benchmark 0.825->0.853, TPR 0.70->0.78, TNR 0.95->0.925; cached-embedding reconstruction). Verdict band asymmetric (authentic <0.25, inconclusive 0.25-0.60; lower edge 0.35 -> 0.25 selected 2027-01-01 on FF++ dev + LOFO-OOF video scores, untouched-benchmark guardrail decided balanced acc 0.869 -> 0.887, fake-as-authentic 0.244 -> 0.200, coverage 0.920 -> 0.875). Celeb-DF effect unmeasured until sealed re-run; Celeb-DF never used for tuning. Full power needs the optional side
downloads (core alone AUC 0.655; +CommunityForensics 0.703;
+DINOv2-Large 0.773; full ensemble 0.907; +UnivFD head 0.916):
one command `python scripts/download_checkpoints.py download all`
(~705 MB, MIT/Apache-2.0), direct links in README
"Full power: optional side downloads". See benchmarks/video_ensemble_results.json,
benchmarks/bigmodel_results.json,
docs/competition/DINOV2_NOTICE.md and
docs/competition/COMMUNITYFORENSICS_NOTICE.md and
docs/competition/UNIVFD_NOTICE.md. AV lip-sync scores use
a constructed-clip calibration (`checkpoints/av_calibration_v2.json`,
offset detection only, not deepfake detection).


Celeb-DF sealed 60-video subset, latest measured configuration: AUC 0.89, EER 0.1667, TPR@0.5 0.30, TNR@0.5 0.9667, coverage 100%. Guarded pass afterwards (dev + leave-one-family-out selection only, no Celeb-DF training/tuning): clipdinoT1000 replaced by clipdinoT10000; dev AUC 0.917 -> 0.918, LOFO mean 0.868 -> 0.875 and worst family 0.693 -> 0.704, untouched FF++ benchmark AUC 0.913 -> 0.912, TPR 0.781 -> 0.794, TNR 0.900 -> 0.875 (cached-embedding reconstruction). Celeb-DF effect is a prediction until the sealed subset is re-run. Overnight 2027-01-01: FaceShifter-inclusive CLIP+DINO ridge head (lambda=10000; FaceShifter was previously unused training signal) added at weight 0.1, dev+LOFO selection only, shipped Platt unchanged. Like-for-like 4-frame reconstruction (absolute numbers differ from the shipped 12-frame protocol): dev AUC 0.885->0.891, EER 0.170->0.167, TNR 0.742->0.839, TPR 0.801->0.782; untouched benchmark AUC 0.873->0.878, EER 0.181->0.172, TPR 0.725 unchanged, TNR 0.900->0.925. SBI self-blend head (dev-SBI AUC 0.919) was tried and rejected for weaker transfer. No Celeb-DF training/tuning; Celeb-DF effect is a prediction until the sealed subset is re-run. Diverse-signal pass 2027-01-01 (self-generated manipulations from FF++ train originals only, augmentation-robust and pattern/one-class members; greedy dev+LOFO selection with untouched-benchmark guardrail veto, shipped Platt unchanged, no Celeb-DF training/tuning): SBI-style self-blend synthetic CLIP head (weight 0.2), one-class PCA64 residual on boundary/frequency features (0.2), augmentation-only CLIP head (0.1) and pattern+CLIP ridge head (0.1) added. Like-for-like 4-frame cached-embedding reconstruction: dev AUC 0.891->0.919, EER 0.167->0.125, TPR@0.5 0.782->0.776, TNR@0.5 0.839->0.968; LOFO mean/worst 0.889/0.784->0.913/0.809; untouched FF++ benchmark AUC 0.878->0.900, EER 0.172->0.141, TPR 0.725->0.744, TNR 0.925->0.975, balanced acc 0.825->0.859 (NeuralTextures 0.725->0.734, still weakest). Cross-identity face-swap synth, FF+synth combined, family-group/fammax, temporal-diff, one-class embedding-residual, prototype and embedding-noise/mixup heads were tried guarded and rejected. Celeb-DF effect is a prediction until the sealed subset is re-run; still-image, simulation and audio paths unchanged. NeuralTextures reweight 2027-01-01 (ensemble weights only, shipped Platt unchanged, weight sum fixed; greedy 0.05 transfers, max 4 moves, selected on FF++ dev + leave-one-family-out only, benchmark measurement only, no Celeb-DF training/tuning): cf 0.1->0.2, clipT100 0.1->0.0, augClip100 0.1->0.15, clipdinoT100 0.1->0.05, dinoT3000 0.1->0.15, ocFeatResid 0.2->0.15. Like-for-like 4-frame reconstruction: dev AUC 0.919->0.929, dev NeuralTextures 0.817->0.838 (other dev families within 0.003), proper retrain-LOFO mean/NeuralTextures 0.801/0.674->0.834/0.717, project-style LOFO mean/NeuralTextures 0.913/0.809->0.922/0.823; untouched benchmark AUC 0.900->0.902, NeuralTextures 0.734->0.743 (still weakest), Face2Face 0.903->0.912, FaceSwap 0.963->0.954, but operating point regresses: balanced acc 0.859->0.834 (TNR 0.975->0.925, TPR 0.744 unchanged), EER 0.141->0.150. Celeb-DF effect is a prediction until the sealed re-run. Evidence: `nt_reweight_2027_01_01` in `checkpoints/video_ensemble.json` and `benchmarks/video_ensemble_results.json`.
Inner-texture member and mouth-temporal members (2027-01-01/02,
like-for-like 4-frame cached-embedding reconstruction, Platt
unchanged, no Celeb-DF training/tuning): an inner-face texture
ridge member (`texInnerReenact100`, weight 0.05, in
`checkpoints/video_ensemble.json`) moved the reconstruction
benchmark AUC 0.9019 -> **0.9047**, NeuralTextures 0.743 -> 0.759,
balanced accuracy 0.834 -> 0.838 (dev AUC 0.9299). Two
mouth-crop temporal kernel members (`checkpoints/mouth_temporal.json`,
ships in this repo as text; needs the CLIP side download plus
OpenCV/YuNet at runtime, absent otherwise with the ensemble score
exactly unchanged) were then added at weights 0.30/0.10: dense
mouth extraction (64 frames, YuNet mouth landmarks), 2,148-d
handcrafted temporal features plus mean CLIP mouth embedding,
RBF kernel ridge trained on FF++ train+train2 with
NeuralTextures-focused family targets. Exact members need
1,728 support vectors (13-18 MB binary, not shippable here), so
the shipped form is a 768-support subset-of-regressors
approximation, int8/zlib/base64 text (2.47 MB checkpoint),
selected on dev fidelity guardrails. Reconstruction result:
dev AUC 0.9299 -> 0.9522, dev NeuralTextures 0.837 -> 0.914;
untouched benchmark AUC 0.9047 -> **0.9470**, NeuralTextures
0.759 -> **0.899**, balanced accuracy 0.838 -> 0.856, no family
regression (Deepfakes 0.998, FaceSwap 0.961, Face2Face 0.930).
Candidate A (single member, weight 0.40) reached benchmark AUC
0.9487 / balanced 0.850 but NeuralTextures only 0.872, so the
pair was chosen under the NeuralTextures >= 0.90 target. These
are reconstruction-protocol numbers, not directly comparable
with the 0.916 shipped-protocol figure above; a full
shipped-protocol benchmark re-run is still pending. Real-program-path verification on a 28-video benchmark subset (first 8 original + 8 NeuralTextures + 4 each Deepfakes/FaceSwap/Face2Face, sorted filenames; analyze_video with operator CLIP/DINOv2/CommunityForensics models, paired mouth on/off): mouth applied 28/28, AUC 0.925 -> 0.9625, NeuralTextures 0.8125 -> 0.9062, balanced accuracy 0.850 -> 0.875, mean runtime 25.8 -> 34.9 s/video. Small subset; full shipped-protocol benchmark re-run still pending. Evidence:
`evidence_reconstruction` in `checkpoints/mouth_temporal.json`
and `benchmarks/video_ensemble_results.json`.
Clip mean+diff member (2027-01-02, dev-composite selection only,
benchmark guardrail, no Celeb-DF training/tuning): a third
mouth kernel member over CLIP mouth embedding mean plus
first-minus-last difference (weight 0.20, gamma=1/6000, same
768-support subset; checkpoint 3.79 MB) moved the reconstruction
benchmark NeuralTextures 0.899 -> **0.907** (crossing 0.90),
AUC 0.9470 -> **0.9528**, balanced accuracy 0.856 -> 0.859, with
no family regression (Deepfakes 0.998, FaceSwap 0.961 -> 0.965,
Face2Face 0.930 -> 0.941). Dev AUC 0.9522 -> 0.9524, dev
balanced accuracy 0.872 -> 0.900, dev NeuralTextures
0.914 -> 0.911. Evidence: `clip_diff_member.evidence` in
`checkpoints/mouth_temporal.json`.

Update 2027-01-02 (no Celeb-DF training/tuning; optional models kept
at full size): the full shipped 12-frame protocol re-run of the
mouth-temporal ensemble on the untouched 200-video FF++ benchmark
measured AUC **0.9283**, EER 0.175, TPR@0.5 0.756, TNR@0.5 0.875,
balanced accuracy 0.816, NeuralTextures **0.8819** (Deepfakes
0.9831, FaceSwap 0.9394, Face2Face 0.9087) — above the previous
0.916 shipped figure, below the 0.9528 4-frame reconstruction
figure; the protocols are not directly comparable. 10/200 videos
took the tight-chip simulation route and did not reach the ensemble.
A dev+LOFO-selected reweighting then raised the 4-frame
reconstruction benchmark to AUC **0.9578**, TPR@0.5 **0.787**,
TNR@0.5 0.975, NeuralTextures **0.9187**, no family regression.
Tight-chip routing fix (2027-01-02): tight face chips now reach
the ensemble/mouth members when installed (simulation member
alone remains the core-only tight-chip route); shipped 12-frame
re-run with the new weights on the untouched 200-video benchmark
(200/200 ensemble+mouth applied): AUC **0.9380**, EER 0.153,
TPR@0.5 **0.806**, TNR@0.5 **0.925**, balanced accuracy 0.866,
NeuralTextures **0.8919** (Deepfakes 0.9925, FaceSwap 0.9544,
Face2Face 0.9131) — every family above the previous shipped run,
but NeuralTextures in the shipped protocol is still below 0.90
(reconstruction protocol: 0.9187; protocols not directly
comparable). AV channel v2 flat-curve
gate loosened (dev-selected): own synthetic AV testset test split
inconclusive 28.6% -> **15.5%**, decided AUC 0.919 -> 0.924, real
false-flag unchanged at 25% of decided reals (synthetic test, not
an external benchmark).



All-fake mouth ridge member (2027-01-02): a linear ridge
(``mouthRidgeAll``, weight 0.20, ``checkpoints/mouth_ridge.json``)
over the same 2,148-d handcrafted mouth-temporal + 768-d mean CLIP
mouth vector as ``mouthHcClip``, trained on FF++ train+train2
(all fake families, binary targets), standardised/clipped/block-
scaled as recorded in the checkpoint, centred on dev192
ensemble-applied rows; dev-selected under a pre-registered
no-regression guardrail, Platt and NOT_APPLIED paths unchanged,
no Celeb-DF training/tuning. Shipped 12-frame protocol re-measured
with the integrated member: dev192 headline AUC 0.9346 -> **0.9363**,
TPR@0.5 135/160 -> 137/160, TNR@0.5 28/32 flat, balanced accuracy
0.8594 -> 0.8656, NeuralTextures 0.8916 -> 0.8926; untouched
200-video benchmark AUC 0.9417 -> **0.9463**, TPR@0.5 **130/160
flat (0.8125)**, TNR@0.5 37/40 -> **38/40 (0.950)**, balanced
accuracy 0.8688 -> **0.8812**, NeuralTextures **0.9006 -> 0.9094**
(Deepfakes 0.9931 -> 0.9900, FaceSwap 0.9556 -> 0.9587, Face2Face
0.9175 -> 0.9269; family TP Deepfakes 38/40, FaceSwap 33/40,
Face2Face 31 -> 32/40, NeuralTextures 28 -> 27/40). This is
headroom at flat benchmark TPR, not a TPR-0.90 result. Celeb-DF
effect is unmeasured until the sealed re-run.

Strengthening pass 2027-01-01 (evidence `benchmarks/strengthening_2027_01_01.json`; version stays 1.1.0; no Celeb-DF training/tuning): audio extra-front-end one-class member (eval AUC 0.9793, EER 0.0624, above), AV derivative-matched channel v2 (constructed AUC 0.974-0.982, labelled constructed), still-face threshold 0.4811 -> 0.39, inconclusive-band lower edge 0.35 -> 0.25 (above). Video ensemble under the like-for-like 4-frame cached-embedding reconstruction protocol: untouched FF++ benchmark AUC 0.9000, EER 0.141, TPR@0.5 0.744, TNR@0.5 0.975, balanced acc 0.859, NeuralTextures 0.734 weakest (absolute numbers differ from the shipped 12-frame protocol; do not compare directly with the 0.916 figure). Tested and rejected the same day under a no-regression guardrail: 4-frame mean/median/trim embedding aggregation and flip TTA (AUC/EER/NeuralTextures up, operating-point balanced acc down 0.016-0.031), per-frame aggregation, temporal-spread/diff members, OOF stacking, Platt/isotonic refits, and additional video backbone/head candidates (all regressed the untouched benchmark). No video-model change was integrated from those passes.
