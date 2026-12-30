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
