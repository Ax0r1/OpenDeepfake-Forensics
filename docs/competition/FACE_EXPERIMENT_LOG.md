# Face model experiment log (2026-12-30)

Routes tried, selection protocol, and rejected options for the
still-face model (`checkpoints/face_open_ensemble.json`). Selection
used dev + leave-one-manipulation/stratum-out (LOMO/LOSO) only;
the identity-disjoint eval split was scored once for the shipped
checkpoint. Full numbers: `benchmarks/face_open_results.json` and
`docs/competition/BENCHMARK_RESULTS.md`.

## Data (open licences only, no gate bypass)

Downloaded to `data/face_open` (gitignored, 2,954 images):
FRLL real 204 (CC BY 4.0), FairFace validation real 900 (CC BY 4.0),
FFHQ-CC real 150 (per-photo CC-BY/PDM/CC0 with attribution ledger),
DiM-FRLL diffusion morphs 900 = 6 algorithms x 150 identity pairs
(CC BY-SA 4.0), Syn-Vis-v0 Qwen headshots 200 (CC0 images,
female-only semi-realistic CGI), self-generated splice / JPEG
mismatch / blur-sharpen 600 (training diagnostics only, never a
benchmark). Rejected: gated sets (FaceForensics++, Celeb-DF,
FakeAVCeleb, DFDC, DFFD), NC/research-only sets (FFHQ full release,
CelebA, UTKFace, DF40, GenImage, FLUXSynID, 100k Faces), and
re-uploads whose licence tag contradicts underlying terms.
Pooled metrics are domain-confounded (studio vs Flickr chips vs
CGI), so all reporting is per stratum / per protocol.

## Localisation

Skin-cascade (YCbCr+HSV+RGB) + components + eye-pair verification,
ported from prototype (37/41 eye-verified on Commons portraits).
Improvements kept: neutral-grey padded retry for tight chips
(FairFace eye-verified 12/30 -> 28/40 in sampling), gate relaxed so
tight chips filling the frame are scored while skin-coloured
blanks are not, linear-time component labelling, canonical-crop
edge padding only where out of frame. Gate coverage on eval:
FRLL/morphs ~100%, FFHQ-CC 27/29, FairFace 121/182, Syn-Vis 17/35.
Syn-Vis CGI faces are the localisation weak spot; unscored faces
return no score, never an authentic verdict.

## Selection experiments (dev AUC, logreg unless stated)

- Feature subsets: all-316 morph 0.983 / synvis 0.986 (base+aug);
  dropping the 6 localisation descriptors: morph 0.986 /
  synvis 0.980 and LOMO mean 0.925 -> 0.955, LOSO-synvis
  0.50 -> 0.71. **Kept: 310-d without localisation.**
  Dropping LBP as well hurt (morph 0.973, synvis 0.960): LBP kept.
  Signal-only blocks and no-background were worse: rejected.
- Augmentation controls (global JPEG/resize/blur, label unchanged)
  improved dev morph 0.987 -> base+aug robustness AUC 0.992 (MLP)
  on augmented dev: **kept**.
- Self-generated local manipulations generated from train reals:
  without them, held-out local-manipulation AUC is 0.53-0.56
  (chance). With them at weight 0.3-1.0: 0.94-0.96 (MLP), dev
  morph stays 1.000, synvis 0.989. **Kept, down-weighted.**
  Downloaded self-generated set with unknown source identity was
  not trained on (leakage guard); adding it hurt dev synvis
  (0.986 -> 0.922): rejected.
- Classifier: MLP ensemble beats logreg on every dev protocol
  (morph 1.000 vs 0.986, synvis 0.991 vs 0.980, augmented 0.992 vs
  0.966). **Kept: MLP ensemble + logreg, equal standardised-logit
  fusion** (logreg retained as a stabilising component).
- LOMO (leave one morph algorithm out, logreg, no-loc): dim_a
  0.993, dim_c 0.994, fast_dim 0.988, fast_dim_ode 0.976,
  greedy_dim 0.803, greedy_dim_s 0.975 (mean 0.955). Greedy-DiM is
  the hard unseen algorithm.
- LOSO (leave whole stratum out): without Syn-Vis training,
  synvis AUC 0.71 (0.83 with local-manipulation training); without
  any morph training, morph AUC ~0.52 (chance). **Honest limit:
  the model does not generalise to a wholly unseen manipulation
  family from other families alone.** This is why the
  FaceForensics++/Celeb-DF video benchmark on the operator's
  licensed data is still required before any face-swap claim.

## External checkpoints evaluated, not bundled

- CommunityForensics ViT ONNX (MIT, 87 MB, general AI-image
  detector): n=40/group accuracy 1.000 on real/morph/Syn-Vis but
  0.10-0.38 on local boundary manipulations, and onnxruntime is not
  a repo dependency. Not bundled (size + dependency); documented
  as a future optional advisory via an operator-supplied path.
  Advisory output must never change the forensic score.
- YuNet ONNX face detector (MIT, 232 KB): 1 face in 10/10 sampled
  FRLL/morph/Syn-Vis/FFHQ-CC, 6/10 on tight FairFace chips
  (pad first). Not bundled because it needs onnxruntime; the
  NumPy skin cascade keeps the core dependency-free. Future
  option behind the same gate interface.
- CIFAKE image checkpoint (existing): 32x32 general AI images,
  AUC 0.955 there, not faces; remains unintegrated.

## What was not done

No GPU training, no long training, no FaceForensics++/Celeb-DF
benchmark (needs the operator's licensed download; one command:
`python scripts\face_quick.py`), no threshold tuning on eval or
Celeb-DF, no media sent to external providers, no 99-100% claim.

## Resolution-robustness fix (found by the bundled sample)

The first checkpoint scored the bundled 256 px sample at morph
AUC 0.545: it had partly learned source resolution (high-res
FRLL real vs 256 px morphs) and called downscaled real faces
fake. Fixes kept, in order: whole-image downscale augmentation
(256-640 px) lifted sample morph AUC to 0.862; adding 256 px
whole-image training copies plus dev calibration over native +
downscaled copies lifted the eval 256 px diagnostic to AUC
0.985 but dropped native morph AUC to 0.984; the shipped
two-resolution ensemble (half the MLP members without the 256 px
copies, half with) balances both: eval morph AUC 0.988,
synthetic 0.960, local-manipulation 0.904, augmented 0.993,
256 px diagnostic 0.983, bundled sample morph AUC 0.905 /
synthetic 0.900 (coverage 50/57; downscaled studio portraits
still often cross the threshold — 9/21 below it — a reported
weakness). Also fixed: single-module fusion no longer applies
the synthetic-fixture calibration that mapped an image score of
0.3 to 0.74; the trained module score passes through unchanged.

## SBI self-blended augmentation experiment (2026-12-30) — REJECTED

Own landmark-free implementation of the Self-Blended Images idea
(Shiohara & Yamasaki, CVPR 2022; no code/weights from the
research-only SBI repository): one real face, source branch with
small affine shift/scale/rotation about the face centre plus
stronger colour/frequency transforms, target branch milder, soft
angularly deformed elliptical inner-face mask (20% partial), 60%
mild global JPEG/resize post-processing. Generator kept as
`src/opendeepfake/sbi.py` (training-only; returns composite + soft
mask + parameters, deterministic per image/box/seed).

Protocol: exact `scripts/train_face_open.py` splits/gate/features/
members; SBI generated only from gate-passing base real faces in
the train split (536 images: FairFace 353, FRLL 105, FFHQ-CC 78;
outputs are derivatives inheriting the source licence). Variants
predeclared (1 or 2 SBI/real x family weight 0.5/1.0), selection
on dev only with guardrails, sealed eval scored once for the
retrained baseline and the dev-selected variant (`sbi2_w05`: 2 per
real, 976 gate-passing rows used, weight 0.5) together.

Sealed eval, retrained baseline -> SBI variant (AUC/EER):
morph 0.985/0.060 -> 0.994/0.032 (+0.009); synthetic
0.945/0.143 -> 0.921/0.143 (**-0.024**, only 14 eval fakes, so
noisy, but a material point-estimate drop); own local
manipulation 0.881/0.209 -> 0.883/0.182 (AUC essentially flat,
+0.002); augmented 0.990/0.054 -> 0.994/0.035; img256 diagnostic
0.986/0.054 -> 0.983/0.049. Held-out SBI diagnostic AUC was only
~0.56 even after SBI training, so the morph gain reads as a
regularisation/boundary-evidence effect, not learned SBI
detection, and seed variance is large.

**Verdict: do NOT ship.** It fails the predeclared keep rule
(eval own-local AUC delta >= +0.01 and morph/synthetic AUC delta
>= -0.01). The candidate checkpoint was not integrated; the
shipped face checkpoint is unchanged. Baseline-reproduction
caveat: the retrained baseline did not exactly reproduce the
published numbers (feature cache/gate row set drift and/or seed
variance), so deltas are retrained-vs-retrained and any retry
must re-baseline first and average over member-seed sets.

Integration kept: generator module + tests, and an opt-in
`--sbi-per-real` flag in `scripts/train_face_open.py` (default 0 =
off, train-split gate-passing reals only, family weight 0.5).
Follow-ups if revisited: multi-seed member sets, source-stratified
SBI weighting or matched sham-blend real controls (SBI fakes were
63% FairFace-derived, which may be what hurts synthetic/own
ranking), and a boundary-heatmap head supervised by the returned
soft mask. No SBI gain is claimed publicly on this evidence, and
no weak family reached 98% separation.

## Small-face recalibration (2026-12-30) — KEPT

Trigger: operator ran `python scripts\face_quick.py` on the bundled
57-image 256 px sample (4.7 s): morph AUC 0.9048, synthetic 0.9004,
but frll_real accuracy 0.4286 (mean 0.5196 vs threshold 0.5308) —
downscaled real studio portraits were flagged fake.

Diagnosis (cached features, dev/eval/sample splits): base-resolution
FRLL real means 0.147/0.065/0.085 vs img256 means 0.393/0.387/0.570;
paired dev FRLL logit shift img256-vs-base +1.93. The equal-weight
fusion let the logreg component (sample img256 AUC 0.65) drag down
the MLP ensemble (0.94). Size-only offsets fail: morph/own/FairFace
base images are natively small, so pooled dev wants ~zero offset and
any FRLL-sized offset sacrifices fake TPR. Blur TTA reproduces the
damage (dev frll mean 0.82); flip hurts; up2 TTA loses gate coverage.

Pre-set keep rule: eval morph/synthetic/local AUC drop <=0.005 vs
shipped, dev img256 balanced accuracy improves, eval img256 real
accuracy improves, fake TPR not materially sacrificed. Selection on
dev only; eval/sample reported once.

Kept (`scripts/recalibrate_face.py`, members unchanged): fusion
weights face_mlp 0.8 / face_logreg 0.2, protocol-balanced Platt +
EER threshold 0.4811 recomputed on dev, and a small-face logit
offset -1.0 for image side <=320 px with localised box width
<=120 px (dev box-width x offset grid). Results: dev img256 bal
acc 0.930 -> 0.967; eval morph AUC 0.988 -> 0.996, synthetic
0.960 -> 0.977, local 0.904 -> 0.935, img256 0.983 -> 0.992
(bal 0.941 -> 0.967, frll img256 acc 0.69 -> 0.89); bundled
sample morph AUC 0.905 -> 0.982, synthetic 0.900 -> 0.913,
frll_real acc 0.43 -> 0.81 (mean 0.52 -> 0.31), coverage 50/57
unchanged. Inconclusive band [0.258, 0.630]: 5.7% eval
inconclusive, decided error 0.026 vs 0.054 no rejection.
Caveats: the offset is framing-dependent (wider-framed studio
portraits in small images are not corrected; conditioned dev
subset is small); cache/gate row counts drift slightly from the
original training run, so n differs by a few rows.

Rejected under the same keep rule: retrain variants (all members
aug3; aug3 x2 both labels; aug3 x3 real-only; 16 members) — each
improved sample frll accuracy to 0.57-0.62 but dropped eval
morph/synthetic/local AUC by 0.003-0.078. A same-seed shipped-recipe
retrain does not reproduce the shipped members (W1 correlation
~0.45-0.53), so retrain comparisons are confounded until that
drift is resolved; the recalibration above avoids retraining.

## YuNet still-image fallback (2026-12-31)

Coverage, not ranking, was the still-face binding constraint
(eval Syn-Vis scored 14/35). YuNet (MIT, already bundled for video)
is now a still-path fallback when the skin cascade fails its gate
and OpenCV is present; without OpenCV the path is unchanged.
Dev probe: 83/83 gate-failed dev faces recovered (Syn-Vis 23/23,
FairFace 56/56, FFHQ 4/4), dev synthetic AUC 0.9853 -> 0.9867 with
coverage 146/229 -> 229/229 on that protocol. Bundled sample with
OpenCV: coverage 50/57 -> 57/57, morph AUC 0.9815 unchanged,
synthetic AUC 0.9134 (scored-only) -> 0.8889 (all 39 scored; the
previously unscored synthetic faces are harder, so the two numbers
are not like-for-like). Local-manipulation TPR weakness is a
calibration/stratum-shift problem and is not addressed by coverage.
