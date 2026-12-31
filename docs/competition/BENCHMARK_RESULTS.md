# Benchmark results — ASVspoof 2019 LA (real data, subsampled)

Run 2026-12-29 on CPU in the build environment. Dataset: ASVspoof 2019
Logical Access, Edinburgh DataShare handle 10283/3336, licence
**ODC-By 1.0** (attribution). Only the selected subset was fetched from
the official archive via HTTP range requests; no data is redistributed
in this repository. Machine-readable output:
`benchmarks/asvspoof2019_la_results.json`. Reproduce with:

```bash
python scripts/benchmark_asvspoof.py \
  --url "https://datashare.ed.ac.uk/server/api/core/bitstreams/a9f87c35-f055-4015-80e2-2fdff0d46269/content" \
  --work data/asvspoof_bench
```

## Protocol

- Official train/dev/eval partitions respected. Eval attacks A07–A19
  are unseen in training by challenge design (unknown-generator test).
- Deterministic stratified subsample, seed 42, for CPU feasibility:
  train 1,988 kept (995 bonafide / 993 spoof), dev 600 (300/300),
  eval 994 (500/494). **This is not the full 71k official eval.**
- Systems: (1) shipped DSP heuristic score; (2) logistic regression
  trained in this run on 9 DSP features from the train subsample,
  Platt-calibrated on dev, threshold from the dev EER point.
  Eval was scored once after freezing both. Checkpoint:
  `checkpoints/audio_dsp_logreg_asvspoof2019.json`.
- AUC confidence intervals: speaker-cluster bootstrap, 200 rounds.

## Results (eval subsample, unseen attacks)

| System | ROC-AUC | AP | EER | Balanced acc. | MCC | TPR@1%FPR | Brier | ECE |
|---|---|---|---|---|---|---|---|---|
| DSP logistic regression (trained here) | **0.831** [0.803, 0.854] | 0.875 | 0.238 | 0.731 | 0.465 | 0.478 | 0.167 | 0.115 |
| Shipped DSP heuristic | 0.517 [0.503, 0.530] | 0.517 | 0.491 | 0.517 | 0.094 | 0.041 | 0.357 | 0.328 |

Dev (for reference): logistic AUC 0.839, EER 0.237; heuristic
AUC 0.502, EER 0.499.

Per-attack logistic AUC on eval: A07 0.996, A08 0.999, A09 0.940,
A10 0.955, A11 0.958, A12 0.794, A13 0.978, A14 0.968, A15 0.988,
A16 0.906, **A17 0.514, A18 0.295, A19 0.504** — the last three
unseen attacks defeat these DSP features. That failure is the main
finding: a trained neural audio model (AASIST/RawNet2/wav2vec) is
required; DSP statistics alone do not generalise to every generator.

## Honest limits

- Subsample, not full official eval; no t-DCF (needs ASV scores).
- CPU DSP features only; no neural checkpoint was available here.
- The shipped heuristic is at chance level on this data (AUC 0.517)
  and must not be presented as a validated spoof detector.
- Video benchmark remains NOT RUN; an image benchmark (CIFAKE, not
  face deepfake) was added later the same day - see below.

## LFCC-MLP ensemble + DSP fusion (2026-12-29, same eval subset)

A stronger trained audio model was then built and integrated as the
default audio score (`src/opendeepfake/audio_lfcc.py`, checkpoint
`checkpoints/audio_lfcc_mlp_asvspoof2019.json`, SHA-256
`bff4c09aa54c59d715eee0375fb8b7d53c124d0299ae0ce245510eecdab4ab96`).
Reproduce with `scripts/train_audio_lfcc.py` (same DataShare URL,
`--work` pointing at the benchmark data directory). Machine-readable
output: `benchmarks/asvspoof2019_la_lfcc_results.json`.

- Front end: 224-d pooled LFCC (64 linear filters, 20 cepstra +
  delta + delta-delta, voiced-frame mean/std, band statistics,
  percentiles). Classifier: ensemble of 8 NumPy MLPs (hidden
  64/128/256, dropout 0.3, Adam, class-balanced batches, early
  stopping on dev AUC). No PyTorch/AASIST/RawNet2 was available in
  this environment; this is a small neural model, not those systems.
- Training set enlarged within the official train partition only:
  all bonafide + 1,500 spoof per known attack A01-A06 (seed 42),
  11,574 kept (2,575 bonafide / 8,999 spoof; 6 undecodable dropped).
  Dev (600) and eval (994) are exactly the seed-42 subsamples above;
  no dev/eval audio was trained on.
- Fusion: `logit_mlp + 0.27 * dsp_logreg_z`, the ratio from
  leave-one-attack-out stacking on the train partition (OOF AUC
  MLP 0.963, DSP 0.695, stacked 0.964). Platt calibration and the
  EER threshold come from dev only.

| System | ROC-AUC | AP | EER | Balanced acc. | MCC | TPR@1%FPR |
|---|---|---|---|---|---|---|
| LFCC-MLP + DSP fusion (integrated) | **0.857** [0.830, 0.880] | **0.887** | 0.239 | 0.750 | **0.567** | 0.494 |
| LFCC-MLP ensemble alone | 0.849 | 0.881 | 0.243 | 0.766 | 0.578 | 0.484 |
| DSP logistic regression (above) | 0.831 | 0.875 | **0.238** | 0.731 | 0.465 | 0.478 |

Dev fused AUC 0.997, EER 0.020. Per-attack fused AUC: A07/A08/A09/
A16/A19 1.000, A11 0.977, A14 0.968, A15 0.884, A17 0.756, A10 0.721,
A18 0.671, A13 0.650, **A12 0.520** — A12/A13 remain near chance for
the LFCC model (the DSP model was better there: 0.794/0.978), while
A17-A19 improved sharply over DSP (0.514/0.295/0.504). Honest summary:
AUC/AP/MCC beat the DSP baseline on identical eval data; EER is
essentially tied (0.239 vs 0.238), and ~24% equal error on unseen
attacks is still far from competition-winning. A frame-level neural
model (AASIST/RawNet2/wav2vec) trained on the full data remains the
next step; it was NOT RUN here (no torch/GPU/licensed weights).

## Image benchmark — CIFAKE (2026-12-29, CPU, NOT face deepfake)

No legally clear, account-free **face-deepfake** dataset was feasible:
FaceForensics++/Celeb-DF/DFDC require an agreement/account; 140k Real
and Fake Faces requires a Kaggle account and its licence is "Other"
(FFHQ CC BY-NC-SA, StyleGAN terms unclear); a DF40-derived Hugging Face
mirror had a card/metadata licence mismatch. Instead the image pipeline
was benchmarked on **CIFAKE** (Bird & Lotfi 2024, arXiv:2303.14126):
32x32 real CIFAR-10 images vs Stable Diffusion v1.4 generations. The
ungated Hugging Face mirror `yanbax/CIFAKE_autotrain_compatible` states
the MIT licence (as does the original Kaggle card); no account or card
was used and no data is redistributed here. Only selected entries were
fetched via HTTP range requests (38.6 MB of the 89.8 MB archive).
Machine-readable output: `benchmarks/image_results.json`; reproduce with
`python scripts/benchmark_image.py --work /tmp/odf_image_bench`.

**Scope warning: these numbers measure small AI-generated vs real
images only. They are not face-deepfake accuracy and must not be
presented as such.**

Protocol: the mirror removed the official CIFAKE test split, so a
deterministic stratified seed-42 split was drawn from its train pool
(train 2,000/class, dev 500/class, test 1,000/class, disjoint by
filename; no grouping metadata, so near-duplicate leakage cannot be
ruled out). Systems: (1) shipped image heuristic, frozen, threshold
0.5; (2) logistic regression trained here on 47 forensic/frequency
features (noise/ELA/FFT/DCT bands, gradients, colour), Platt-calibrated
on dev, threshold from the dev EER point. Checkpoint:
`checkpoints/image_cifake_logreg.json` (SHA-256
`0a18886ac075b9cc80e39325911f575054daef4254f44d5d839dd5e143186b00`).
It is **not integrated** into the shipped image detector: a 32x32
CIFAKE classifier is not a general/face deepfake detector.

| System (test, n=2,000) | ROC-AUC | AP | EER | Balanced acc. | MCC | TPR@1%FPR | Brier | ECE |
|---|---|---|---|---|---|---|---|---|
| Forensic/frequency logreg (trained here) | **0.955** [0.947, 0.963] | 0.950 | 0.109 | 0.892 | 0.784 | 0.479 | 0.082 | 0.023 |
| Shipped image heuristic | 0.657 [0.634, 0.682] | 0.636 | 0.379 | 0.502 | 0.037 | 0.039 | 0.384 | 0.375 |

Dev logreg AUC 0.945, EER 0.132. The heuristic ranks better than
chance (AUC 0.657) but almost never crosses its shipped 0.5 threshold
on 32x32 images (recall 0.005), so its operating-point accuracy is
chance level — the same failure shape as the audio heuristic.

Robustness (frozen systems, 1,000-image test subset, logreg AUC):
JPEG q75 0.954, brightness +20 0.952, Gaussian noise sigma=5 0.933,
JPEG q50 0.930 (but balanced accuracy at the frozen threshold falls to
0.669), Gaussian blur 0.688, half-downscale-then-up 0.658 (balanced
accuracy 0.500 for both). The classifier leans on high-frequency
evidence that blur/resizing destroys; augmentation with those
transforms is required before any operational use. Video and
face-deepfake benchmarks remain NOT RUN (no legally usable data here).

## Audio upgrade — CQCC-like extra front end + stacking (2026-12-29, same eval subset)

Supersedes the LFCC-MLP + DSP fusion checkpoint above as the default
audio score (same seed-42 dev/eval subsamples, same enlarged train
partition: 11,574 kept, 2,575 bonafide / 8,999 spoof, attacks
A01-A06; eval attacks A07-A19 unseen). Checkpoint
`checkpoints/audio_lfcc_mlp_asvspoof2019.json`, SHA-256
`ef76e8140b896064a8688bb368ad9eb6fe57725ef6ae4e79e7aefa35ac3340ce`
(2.1 MB). Reproduce with `scripts/train_audio_lfcc.py --work <bench
data dir>` (feature caches `*_lfcc.npz`/`*_extra.npz` are reused when
present; `--fusion-json` reuses precomputed LOAO stacking).
Machine-readable output: `benchmarks/asvspoof2019_la_lfcc_results.json`.

- New 439-d extra front end (`extra_pooled` in
  `src/opendeepfake/audio_lfcc.py`, NumPy/CPU only): CQCC-like
  constant-Q cepstra (48 log-spaced filters, DCT-20 + delta/delta2,
  pooled), CQCC log-energies, MFCC-style mel cepstra, octave-subband
  flatness/centroid/energy statistics, spectral slope, low-energy
  ("silence") frame spectrum, phase-deviation statistics, band-energy
  modulation spectrum, temporal autocorrelations, utterance-thirds
  cepstral contrasts.
- Components: MLP ensemble on LFCC (8 members, hidden 64/128/256,
  feature-noise augmentation), MLP ensemble on the extra vector
  (8 members, noise + feature dropout), logistic regression on the
  extra vector, DSP logistic regression retrained on the enlarged
  train set. Early stopping on dev AUC for MLP members.
- Fusion: component logits standardised, combined with
  leave-one-attack-out stacking weights from the train partition
  (each fold holds out one attack A01-A06 and a disjoint set of
  bonafide speakers; a second attack is the early-stopping validation
  fold), weights shrunk 50% toward equal standardised weights as a
  guard against over-trusting whichever component wins on known
  attack families. LOAO out-of-fold AUCs: LFCC-MLP 0.922,
  extra-MLP 0.794, extra-logreg 0.758, DSP-logreg 0.642, stacked
  (shrunk) 0.918, stacked (unshrunk) 0.931 — note the extra front end
  is much weaker on held-out *known* families than on the unseen eval
  families, which is why shrinkage was applied. Platt calibration and
  the EER threshold come from dev only; eval was scored for reporting
  under the same protocol as before.

| System (eval subsample, unseen attacks) | ROC-AUC | AP | EER | Balanced acc. | MCC | TPR@1%FPR |
|---|---|---|---|---|---|---|
| **Fused stacking (integrated)** | **0.961** [0.951, 0.971] | 0.969 | 0.100 | 0.801 | 0.653 | 0.727 |
| Extra-front-end MLP ensemble alone | **0.978** | **0.982** | **0.077** | — | — | — |
| Extra-front-end logistic regression | 0.964 | 0.971 | 0.100 | — | — | — |
| LFCC-MLP ensemble alone | 0.847 | 0.880 | 0.243 | — | — | — |
| DSP logistic regression (retrained) | 0.832 | 0.875 | 0.235 | — | — | — |
| Previous fused checkpoint (above) | 0.857 [0.830, 0.880] | 0.887 | 0.239 | 0.750 | 0.567 | 0.494 |

Dev fused AUC 0.9997, EER 0.010. Per-attack fused AUC: A07/A08/A09/
A16/A19 1.000, A11 0.997, A14 0.990, A15 0.983, A13 0.980, A12 0.977,
A10 0.966, A17 0.828, **A18 0.777** — the previous near-chance
attacks A12/A13 are now detected by the extra front end
(extra-MLP A12 0.9999, A13 0.9989); A17/A18 (voice conversion) remain
the hardest. Balanced accuracy at the dev-EER threshold is 0.801
(recall 0.607 at FPR 0.006): the dev threshold is conservative for
unseen attacks, so the score ranking (AUC/EER) is stronger than the
fixed operating point.

Extra-front-end block ablation (logistic regression per block, eval
AUC): utterance-thirds 0.901, silence spectrum 0.887, modulation
0.791, CQCC cepstra 0.749, energy 0.739, phase 0.728, autocorrelation
0.716, MFCC 0.697, subband 0.697, CQCC log-energies 0.658, slope
0.612; no single block explains the result — removing any one block
leaves eval AUC >= 0.948.

Other CPU methods tried on the same cached features and **not
shipped** (eval AUC/EER): Nyström kernel-ridge RBF on extra
0.970/0.085, hinge SVM on Nyström features 0.959/0.103, ExtraTrees
(random-forest-like, 100 trees) on extra 0.958/0.108 and on LFCC
0.806/0.278, joint LFCC+extra MLP 0.962/0.100, LFCC kernel-ridge
0.847/0.233, LDA/logreg on LFCC <=0.833, diagonal QDA/GMM-style
Gaussian models on LFCC ~0.75. scikit-learn is not installed in this
environment, so gradient boosting / random forest / SVM were
implemented in NumPy for these attempts; no GPU was used.

Honest summary: on identical eval data the integrated score improves
from AUC 0.857/EER 0.239 to **0.961/0.100**, and the extra-front-end
MLP component alone reaches 0.978/0.077. This is still a subsample
(994 of 71k eval), English TTS/VC only, pooled-feature MLPs — not
AASIST/RawNet2/wav2vec, not full official eval, and ~8-10% equal
error on unseen attacks is not competition-winning. Silence/thirds
features may partly exploit recording/vocoder artefacts of this
dataset; cross-dataset validation remains NOT RUN.

## 2026-12-30: fusion fix, CPU experiments, OOD trade-off

Baseline reproduced exactly from the shipped checkpoint on the cached
seed-42 features: fused AUC 0.9615, EER 0.100; weakest attacks
A18 (0.777) and A17 (0.828), both voice conversion.

**Kept change:** equal standardised-logit weights over
LFCC-MLP + extra-MLP + extra-logreg, DSP component excluded. The
rationale was fixed from train/dev evidence only: DSP was by far the
weakest leave-one-attack-out component (AUC 0.642 vs 0.758-0.922),
and LOAO stacking weights over-trusted LFCC, which collapses on
A12/A13. Platt calibration and threshold refit on dev only.
Result on the identical eval subset: **AUC 0.972, EER 0.081**,
balanced accuracy at the dev threshold 0.855 (was 0.801), worst
attack A17 0.849 / A18 0.852 (was 0.828 / 0.777).

Experiments run and **not kept** (selection by LOAO on train + dev,
eval for reporting; full table in
`benchmarks/asvspoof2019_la_lfcc_results.json`): gradient boosting,
ExtraTrees, logistic regression at several strengths, LDA/ridge
(both collapse on unseen families despite strong LOAO), and
stronger feature-noise augmentation of the extra-MLP (LOAO and eval
both slightly worse). Note LOAO ranking anti-correlates with
unseen-family eval for several methods here, so LOAO alone is not a
reliable selector — another reason for equal-weight fusion.

OOD / inconclusive trade-off (two thresholds from dev quantiles,
equal-weight score, eval subset): marking 14.4% inconclusive gives
decided-sample error 0.082; 24.7% inconclusive -> 0.052; 30.3% ->
0.039 (vs 0.144 at the dev threshold with no rejection). Rejecting
by component disagreement: 28.8% inconclusive -> decided error
0.057; 48.1% -> 0.023. Unknown deepfakes can therefore be routed to
INCONCLUSIVE instead of authentic, at a measured coverage cost.

GPU note: a full RawNetLite run on an RTX 3060 Laptop reached dev
EER 0.016 but unseen-attack EER 0.193 / AUC 0.885 (full official
eval, operator-run; checkpoint not in this repo). It does **not**
replace the LFCC ensemble. `train_audio_gpu.py --quick` now probes
held-out/unseen attacks within minutes, and
`scripts/ensemble_audio.py` fuses both scores with the weight chosen
on dev only.

## 2026-12-30 (later): phys front end, enlarged-train and mixup experiments

Three parallel experiment tracks, selection by train leave-one-attack-out
(LOAO) + dev only, eval (same seed-42 subset, n=994, unseen attacks
A07-A19) reported once per kept candidate:

**Kept: prosody/physiology front end.** A new 204-d utterance-pooled
front end (`phys_pooled`: F0/jitter/shimmer/HNR, harmonic structure,
LPC residual dynamics, spectral-shape percentiles, fine high-frequency
band ratios, pause/breath/envelope statistics) with a 4-member MLP
ensemble. LOAO fused AUC for lfcc+extra_mlp+phys_mlp was 0.9023 vs
0.8879 for the previous lfcc+extra_mlp+extra_logreg set, so the phys
component replaced extra_logreg (equal standardised-logit weights,
Platt + threshold refit on dev only). Eval: **AUC 0.976, EER 0.072**
(was 0.972 / 0.081); weakest attacks remain the voice-conversion pair
A18 0.842 / A17 0.850, all others >= 0.996. Caveat: one 994-sample
eval subset (38 spoof/attack); LOAO-to-eval transfer was noisy for
other candidates (the LOAO-best lfcc+phys pair was eval-worse,
0.962 / 0.092), so validate on a larger eval before treating the gain
as settled. Overall unseen-attack error is still ~7%, not under 4%;
the inconclusive trade-off above (30.3% inconclusive -> 0.039
decided-sample error) is a coverage trade-off, not overall EER.

**Not kept:** (1) Full official train partition (25,380 rows, all
3,800 spoof/attack fetched and extracted) with mixup components:
eval AUC 0.973, EER 0.086 — no improvement. (2) Strong mixup
(alpha up to 8) on concatenated LFCC+extra features: large LOAO gains
(VC folds 0.859 -> 0.977 AUC) that did not transfer to eval
(best fusion 0.958 / 0.118; single concat ensemble 0.969 / 0.090,
A17 improved to 0.936 but A18 fell to 0.773). (3) RBF-SVM, GMM, QDA,
kNN, shrinkage LDA on pooled features: all LOAO-weaker. (4) Waveform
augmentation (noise/codec/low-pass/reverb) with extra-feature
re-extraction: LOAO and dev both worse — channel augmentation appears
to destroy the artefacts the extra front end keys on.

## 2026-12-30 (later still): one-class bona-fide audio member — kept

A one-class member on the 204-d phys vector (bona-fide-only scaler
+ PCA-64 + diagonal GMM k=2; raw score = negative mean
log-likelihood per dimension, higher = spoof-like) was selected
from 161 one-class candidates by train leave-one-attack-out (LOAO)
+ dev gate only; eval (same seed-42 subset, n=994, unseen attacks
A07-A19) was scored once for reporting. Fusion is now equal 0.25
standardised weights over lfcc_mlp + extra_mlp + phys_mlp +
phys_oc_gmm (extra-logreg/DSP weight 0; Platt + threshold refit on
dev only). LOAO fused AUC 0.9195 / EER 0.1613 vs 0.9023 / 0.1826
without the member (OC member alone LOAO 0.8180 / 0.2419, dev AUC
0.8273, dev gate passed). Eval: **AUC 0.9797, EER 0.0644**, AP
0.9836 (was 0.976 / 0.072; same EER code both sides — the repo
interpolated-DET EER on identical integrated scores is 0.064).
Weakest attacks remain the voice-conversion pair, improved:
**A17 0.868** (was 0.850), **A18 0.882** (was 0.842); all other
attacks >= 0.995, paid for by <= 0.0008 AUC on several saturated
attacks. OC member alone eval AUC 0.8808 / EER 0.1841. Integrated
`predict` on the cached eval features reproduces 0.9797 / 0.0644
and A17 0.8684 / A18 0.8815 (integration check only, no selection
on eval). Caveats: 161 candidates selected on one LOAO estimate
(multiple-comparison inflation; LOAO gain +0.0172 vs eval gain
+0.0041), per-attack eval n=38 spoof, full official eval and
cross-dataset behaviour NOT RUN. EER 6.4% on this subsample is
not 98% separation and not under 4% overall error. Machine-
readable: `benchmarks/asvspoof2019_la_lfcc_results.json`
(`oneclass_2026_12_30`).

## Audio-visual synchronisation channel (2026-12-30)

The AV module now uses `src/opendeepfake/av_sync_channel.py`:
mouth-motion (lower-central ROI) vs audio-envelope lag correlation
at 25 fps (40 ms offset resolution), silence trimmed from both
streams by the same time bounds before scoring (the FakeAVCeleb
leading-silence shortcut guard), an explicit INCONCLUSIVE band
carrying `score=None` (fusion excludes it; it never counts
against a clip), and honest trained-backend status in evidence
(`trained_sync`: CHECKPOINT_MISSING when no operator checkpoint
is supplied). No SyncNet weights are downloaded or bundled: the
Oxford model is research-use under CC Attribution (~144 MB with
face detector) and there is no torch in the core environment; an
operator-supplied checkpoint plus torch would feed a per-lag
distance curve into the same scoring core, replacing (never
averaging with) the DSP result.

Limits, stated plainly: this measures lip/audio synchronisation,
not fakeness — dubbed genuine media and off-camera speech can
score OUT_OF_SYNC, lip-synced fakes IN_SYNC. The DSP backend is a
heuristic proxy, not a trained SyncNet; in constructed tests
unrelated dubbed speech often escapes the inconclusive gate
(15/20 OUT_OF_SYNC), so confidence is reduced, not eliminated.
Scores are uncalibrated (gates/tolerance are design constants)
until fitted on licensed genuine-vs-time-shifted clips, and even
then that calibrates offset detection only; deepfake claims still
require sealed labelled evaluation (e.g. FakeAVCeleb with
identical trimming applied to every clip, genuine and fake alike,
with per-class leading-silence reported). Constructed-clip tests
verify offset sign/recovery, trimming and gating only — they are
not deepfake accuracy.

## SBI face augmentation experiment (2026-12-30) — rejected

Self-Blended Images augmentation (own landmark-free generator,
`src/opendeepfake/sbi.py`, train-split gate-passing reals only)
was tested under the exact face protocol with dev-only selection
and one sealed-eval scoring. Dev-selected variant (2 SBI/real,
weight 0.5): morph AUC +0.009 (0.985 -> 0.994) and EER gains, but
synthetic AUC **-0.024** (0.945 -> 0.921, 14 eval fakes) and
own-local AUC essentially flat (+0.002). It fails the predeclared
keep rule, the candidate checkpoint was **not** shipped, and the
face checkpoint is unchanged. The generator remains available as
opt-in training augmentation only (`--sbi-per-real`, default off).
Full log: `docs/competition/FACE_EXPERIMENT_LOG.md`.

## Face still-image model — open-licence data (2026-12-30, CPU)

First trained face model in the shipped image/video path
(`src/opendeepfake/face_forensics.py`,
`checkpoints/face_open_ensemble.json`, SHA-256
`37d066fed21baf47718688b449176d52a6417e881e5aef9e40d7ba6d4c184fd7`,
750 KB). Reproduce with `python scripts/train_face_open.py`
(data in gitignored `data/face_open`, licences in its LICENCE.md;
experiment log: `docs/competition/FACE_EXPERIMENT_LOG.md`;
machine-readable: `benchmarks/face_open_results.json`).

Data (open licences only, no gate bypass, no media uploaded):
FRLL real 204 (CC BY 4.0), FairFace real 900 (CC BY 4.0), FFHQ-CC
real 150 (per-photo CC-BY/PDM/CC0), DiM-FRLL diffusion morphs 900
(6 algorithms x 150 identity pairs, CC BY-SA 4.0), Syn-Vis-v0
synthetic headshots 200 (CC0, female-only CGI). Self-generated
local manipulations were generated from train-split reals only
(down-weighted); downloaded self-generated images with unknown
source identity were not trained on. **No FaceForensics++ /
Celeb-DF data was used or benchmarked** — that video benchmark
still needs the operator's licensed download (one command:
`python scripts\face_quick.py`, see README).

Protocol: identity-disjoint splits (12 FRLL identities + 15 Syn-Vis
images reserved for the bundled sample, excluded from training and
selection; remaining FRLL identities 54/18/18 train/dev/eval,
partition optimised on the morph pair graph only; cross-split
morph pairs excluded). Skin-cascade localisation with eye-pair
verification and an explicit gate; only gate-passing faces are
scored (coverage below). 316-d region forensic features minus
localisation descriptors (310-d), NumPy MLP ensemble (two-resolution:
half the members also train on 256 px whole-image copies) +
logistic regression, 0.8/0.2 standardised-logit fusion, Platt +
threshold (0.4811) and a small-face logit offset (image <=320 px,
box width <=120 px) from dev only, protocol-balanced over native
and downscaled dev copies. The fusion weight and offset are the
2026-12-30 dev-selected recalibration (members unchanged;
`scripts/recalibrate_face.py`); equal fusion let the logreg
component drag down 256 px scores and downscaled real studio
portraits crossed the threshold (bundled real accuracy 0.43).
Retrain variants (all-aug3 members, aug3 upweighting, 16 members)
were rejected under a pre-set keep rule — see
`docs/competition/FACE_EXPERIMENT_LOG.md`. Cache/gate row counts
drift slightly from the original training run, so n below differs
by a few rows from the first report. Selection by dev +
leave-one-manipulation/stratum-out; eval identities never trained
on. Note: the eval img256 diagnostic was consulted during the
resolution-robustness fix, so treat eval as a reporting set, not a
pristine sealed set, for that diagnostic.

Eval results (identity-disjoint, per protocol — pooled accuracy is
domain-confounded and is not quoted):

| Protocol (eval) | n (fake/real) | ROC-AUC [95% CI] | EER | Bal. acc. @ dev thr |
|---|---|---|---|---|
| Morph: FRLL real vs DiM morphs | 208 (173/35) | **0.996** [0.989, 1.000] | 0.029 | 0.954 |
| Synthetic: FairFace/FFHQ-CC real vs Syn-Vis | 160 (14/146) | **0.977** [0.921, 1.000] | 0.070 | 0.889 |
| Own local manipulations vs real | 340 (159/181) | 0.935 [0.908, 0.958] | 0.138 | 0.746 |
| Augmented copies (JPEG/resize/blur/downscale) | 717 (365/352) | 0.997 [0.995, 0.999] | 0.027 | 0.975 |
| Whole image downscaled to 256 px | 368 (183/185) | 0.992 [0.982, 0.998] | 0.027 | 0.967 |

Per morph algorithm AUC (eval, vs FRLL real): dim_a 0.986,
dim_c 0.995, fast_dim 1.000, fast_dim_ode 0.989, greedy_dim 0.970
(weakest; only 0.517 above the dev threshold), greedy_dim_s 0.990.
Leave-one-algorithm-out (dev, logreg) mean AUC 0.955, greedy_dim
0.803 — unseen morph algorithms are harder than seen ones.
Leave-one-stratum-out: without morph training, morph AUC is ~0.52
(chance); without Syn-Vis training, synvis AUC 0.71-0.83. The
model does **not** generalise to a wholly unseen manipulation
family from other families alone.

Gate coverage (eval, current cache/gate): FRLL 35/36, morphs
100% (greedy_dim_s 28/29), FFHQ-CC 27/29, FairFace 119/182 (65%),
Syn-Vis 14/35 (40% — CGI faces often fail eye verification). Unscored faces return no
score and fall back to heuristic evidence at lower confidence,
never an authentic verdict.

Baseline on identical eval protocols: the previous shipped image
heuristic scores morph AUC **0.113** (anti-correlated) and synvis
AUC 0.824; there was previously no face model at all (CIFAKE
heuristic AUC 0.657 was on 32x32 non-face images). Bundled
held-out sample (`samples/face_sample`, 57 images, 256 px):
coverage 50/57, morph AUC **0.982** (was 0.905 before the
recalibration), synthetic AUC 0.913 (was 0.900), and 17/21
downscaled FRLL reals now fall below the dev threshold (was
9/21; mean real score 0.31 vs 0.52). The small-face calibration
is framing-dependent: wider-framed studio portraits in small
images are not corrected, and small-face fakes are shifted down
with the reals (none crossed the threshold in dev/eval/sample
beyond the reported TPR). Inconclusive band from dev
[0.258, 0.630]: 5.7% of eval inconclusive, decided error 0.026
vs 0.054 with no rejection.

Honest limits: still faces only; morph/synthetic/local-edit
evidence is not face-swap video proof; Syn-Vis is semi-realistic
CGI with only 14 scored eval fakes; FairFace/Syn-Vis coverage is
limited by the skin-cascade localiser; compression, profile pose
and occlusion are untested at scale. FaceForensics++/Celeb-DF
per-video benchmark: **NOT RUN** (needs licensed data; the
one-command runner is `scripts/face_quick.py`).

## Video simulation benchmark + AV calibration (2026-12-30)

No licensed video dataset was used. `scripts/video_quick.py` builds
60 short clips from the bundled held-out CC-licensed still faces
(identities excluded from face training/selection): 12 real controls
and 48 manipulated clips across **four families** — animated
diffusion morphs, animated synthetic faces, cross-identity
centre-face alpha blend with temporal flicker, and cross-identity
hard splice. Real controls receive identical pan/zoom animation;
H.264 CRF 18/28/38 and 256/512 px rotate across clips. Clips are
scored through the real video path (`analyze_video`, 2 fps). This is
**simulation, not Celeb-DF/FaceForensics++ and not real face-swap
proof**; its breadth (multiple families, each also reported alone as
a leave-one-family-out view, compression/resolution degradation,
inconclusive behaviour) is the protocol claim, not data equivalence.

Results (`benchmarks/video_sim_results.json`, ~2 min CPU, no
download): overall AUC **0.655**, EER **0.417**; morph-animated AUC
0.833, synthetic-animated 0.632, splice 0.597, blend 0.556.
Degradation: CRF18 AUC 0.734 -> CRF38 0.594; 512 px 0.722 vs
256 px 0.597. Face coverage 0.87. Inconclusive band 0.40-0.60:
36.7% inconclusive, decided-sample error 0.211 vs 0.300 overall
(coverage cost stated; decided error is not overall error).

Finding: animation + H.264 compression shifts genuine faces toward
"fake" (heavy compression worst: real mean score 0.90 at CRF38/256px
in diagnosis), so the still-face strength does not transfer to
video. A dev-identity simulation calibration
(`scripts/calibrate_video.py`, 18 DEV FRLL identities disjoint from
the sample and from training, synthetic family absent;
`checkpoints/video_calibration.json`) is now applied in the video
path: dev real false positives at 0.5 fell 8/18 -> 4/17, held-out
sample AUC 0.644 -> 0.655 and real FP 9/12 -> 8/12. Pooling variants
(median/q75/mean) and temporal/quality features were measured and
did not pass dev selection. Remaining gap vs a real Celeb-DF proof:
real face-swap motion, speech, pose and scene variation are absent;
the licensed benchmark (`scripts/face_quick.py` with the operator's
folder) is still required and Celeb-DF remains sealed eval-only.

AV lip-sync calibration on constructed clips (mouth-ROI darkening
synced to speech-burst audio, 8 clips, genuine vs shifts
0.24/0.40/-0.24 s, silence trimmed identically):
`checkpoints/av_calibration.json` fitted, raw-score AUC 1.0 on
constructed data; offset recovery 0 -> 0.019 s, 0.12 -> 0.137,
0.24 -> 0.255, 0.40 -> 0.427, -0.24 -> -0.210; 0.8 s leading
silence still IN_SYNC at offset 0.019 s (trim verified). This
calibrates offset detection on constructed clips only — not real
speech and not deepfake detection; licensed real-clip calibration
is still required.

## Video head trained on self-generated manipulations (2026-12-30)

The video weakness above was attacked without licensed data:
`scripts/train_video_head.py` generates manipulations from TRAIN
identities only (classic cross-identity ellipse blend/splice with
varied alpha/feather/geometry/donor alignment, self-blend,
inner-region colour/blur/noise edits, animated train morph/synthetic
stills; 296 usable train clips), real controls (FRLL + FairFace)
with identical animation/H.264 degradation. A logistic head over
clip-mean 310-d face vector + explicit blending-boundary features
(noise/gradient/colour discontinuity across the canonical face
ellipse, radial gradient profile) + temporal spread is fused with
the pooled still-face logit (head alone traded morph for blend
strength). Selection/calibration on DEV identities only (97 clips)
under a pre-set acceptance rule (dev AUC gain >= 0.04, no extra real
false positives at 0.5, morph/synthetic family AUC drop <= 0.03):
dev AUC **0.843 -> 0.894**, dev real FP **6/28 -> 3/28**, blend
0.788 -> 0.893, splice 0.794 -> 0.842, morph 0.946 -> 0.941,
synthetic 0.969 -> 0.995. Accepted and shipped as
`checkpoints/video_head.json` (`benchmarks/video_head_results.json`).

Held-out measurement after acceptance (never trained/tuned on):
60-clip simulation benchmark AUC **0.655 -> 0.759**, EER
**0.417 -> 0.333**, real FP **8/12 -> 2/12**; families morph
0.833 -> 0.861, synthetic 0.632 -> 0.868, blend 0.556 -> 0.681,
splice 0.597 -> 0.625. Own classic landmark-warp face-swap pairs
(original vs swap): 0.354/0.462 -> **0.143/0.330** and
0.558/0.669 -> **0.367/0.747**; both originals now below 0.5, swap 2
above 0.5, swap 1 still below 0.5 — separation improved, not solved.
Still-face bundled sample unchanged (morph AUC 0.982, synthetic
0.913, real accuracy 0.81). This remains simulation-trained
evidence, not Celeb-DF/FaceForensics++ proof; the licensed benchmark
is still required and Celeb-DF remains sealed eval-only.

## Video head trained on real FaceForensics++ (2026-12-30)

Downloaded a bounded official subset via the owner-supplied TUM
links: 640 videos, 1,122.2 MB, c23 (48 official train pairs +
16 official val pairs, original + Deepfakes/FaceSwap/Face2Face/
NeuralTextures, both directions), identity-disjoint from the
200-video benchmark (first 20 filelist pairs). YuNet localisation
(bundled base64, MIT) raised face coverage 0.757 -> 1.000.
Logistic head over clip-mean 310-d face vector + tail, 4 sampled
frames/video, selected/calibrated on val pairs: dev AUC 0.724
(Deepfakes 0.783, Face2Face 0.748, FaceSwap 0.690,
NeuralTextures 0.677), real FP 6/32.

Untouched benchmark, measured once after selection: pure FF++
head AUC **0.662**, EER 0.400, fake detection 63.1%, real
false-flag 42.5% (shipped simulation head: AUC 0.508, EER 0.500,
fake detection 32.5%). Per family: Deepfakes 0.725, FaceSwap
0.663, Face2Face 0.660, NeuralTextures 0.599. But the pure head
collapses the 60-clip simulation benchmark (AUC 0.759 -> 0.389,
real FP 9/12), so the shipped checkpoint blends 0.6 FF++ +
0.4 simulation head with face-size routing (tight chips use the
simulation member alone): benchmark AUC **0.617**, EER 0.425,
fake detection 62.5%, real false-flag 47.5%; simulation
benchmark restored to AUC **0.759**, EER 0.333, real FP 2/12
(115.6 s here). Still-face sample unchanged (morph AUC 0.982,
synthetic 0.913, real accuracy 0.81, 7.2 s). A CommunityForensics
ViT fusion reached dev AUC 0.770 on the smaller run but its
87 MB optional model is not shipped. Bounded subset, not
Celeb-DF proof; dataset is never committed. Full numbers:
`benchmarks/ffpp_video_head_results.json`.

## Expanded FF++ training + optional CommunityForensics (2026-12-31)

Downloaded 96 additional train pairs from the official TUM server
(2,364.5 MB including FaceShifter for existing pairs; total train
144 pairs / 1,728 videos, dev 16 pairs / 192 videos), identity-
disjoint from the untouched 200-video benchmark. Dev-selected
variant excluded FaceShifter from training (dev AUC 0.721 vs 0.686
with it; FaceShifter dev AUC for the selected head 0.367, reported
honestly). Blend 0.5 expanded + 0.5 simulation head, dev-selected
under a simulation-dev constraint: dev AUC 0.694 (shipped 0.684),
simulation dev AUC 0.857 (shipped 0.883). Richer clip aggregation
(mean+std/quantiles) and MLP heads were rejected on dev.

Untouched benchmark, measured once after selection: core AUC
**0.617 -> 0.655**, EER 0.425 -> 0.375, real false-flag
47.5% -> **35.0%**, fake detection 59.4%; per family Deepfakes
0.652, FaceSwap 0.688, Face2Face 0.704, NeuralTextures 0.576.
Inconclusive band 0.40-0.60: 45.5% inconclusive, decided error
28.4% (coverage cost stated, not hidden).

CommunityForensics ViT (MIT; weights not bundled, operator
download + onnxruntime, core unchanged without it): dev alone
AUC 0.652 (max-logit, 2 crops/video), fused 50/50 dev AUC 0.739;
benchmark AUC **0.703**, EER 0.372, fake detection 66.9%,
NeuralTextures 0.679, but real false-flag 47.5% at the 0.5
threshold. Licence/attribution:
docs/competition/COMMUNITYFORENSICS_NOTICE.md. No distilled variant
ships: official -224 is the same size, third-party int8 diverges
10-70 points out-of-distribution.

Audio voice-conversion candidate (extra+phys one-class member) was
rejected under the pre-set rule: LOAO AUC 0.919 -> 0.922 but the
held-out voice-conversion fold A06 fell 0.875 -> 0.850. Still-face
YuNet fallback: bundled-sample coverage 50/57 -> 57/57 with
OpenCV, morph AUC 0.9815 unchanged. Bounded subset, not Celeb-DF
proof; dataset never committed.

## Larger optional member: DINOv2-Large (2026-12-31)

Two larger licence-clean candidates were tested here only, on the
untouched 200-video FF++ c23 benchmark, core unchanged unless a
member is operator-installed. Deep-Fake-Detector-v2 (ViT-Base,
Apache-2.0) was discarded: alone AUC 0.516 (chance level), fused
0.654, no gain over core 0.655.

DINOv2-Large (facebook/dinov2-large, Apache-2.0; ONNX int8 export
311.6 MB, operator-downloaded, never bundled) with our ridge head
over mean CLS embeddings (2 face crops/video), trained on 48
official FF++ train pairs (480 videos); ridge lambda, fusion
weight (0.6) and calibration selected on 16 val pairs (160
videos). Dev: member alone AUC 0.733, fused 0.790 (core dev
0.694). Untouched benchmark: member alone AUC **0.713**, EER
0.325, real false-flag 5/40; fused with core AUC **0.773**, EER
**0.275**, real false-flag **12.5%** (core 35.0%), fake detection
55.6%; per family Deepfakes 0.844, Face2Face 0.803, FaceSwap
0.761, NeuralTextures 0.684. This beats core 0.655 and the
CommunityForensics fusion 0.703, and is still below 0.90. Not
Celeb-DF proof. Licence/attribution:
docs/competition/DINOV2_NOTICE.md; full numbers:
benchmarks/bigmodel_results.json. Without the model or
onnxruntime the member is absent and the core score is unchanged.


## Multi-model ensemble toward 0.91 (2026-12-31)

More models and patterns were tested with selection on val pairs
only (160 videos); the 200-video benchmark remained measurement
only. Attempts (dev / benchmark AUC): joint DINOv2+boundary/
frequency ridge + core 0.806/0.784; per-family heads 0.778/0.808;
MLP 0.789/0.753 (rejected); FFT/boundary/temporal pattern ridge
0.643/0.649 (rejected as member); CommunityForensics mean logit
0.627/0.648; 4-way ensemble 0.849/0.827; CLIP ViT-L/14 (MIT, int8
ONNX) ridge alone 0.811/0.824, rising to 0.841/0.862 after adding
96 further identity-disjoint train pairs (960 videos already on
disk, crops extracted here); DINOv2 ridge with the same extra pairs
0.758/0.761; CLIP+DINO concat ridge 0.863/0.884.

Greedy ensemble (0.1 weight increments, dev-selected, Platt on
dev): CLIP+DINO concat heads (lam 1000/3000), core head (x2),
joint head, CLIP heads (lam 100/3000), DINOv2 head (lam 3000),
CommunityForensics. Dev AUC **0.904**, EER 0.156, real false-flag
4/32. Untouched benchmark AUC **0.907**, EER **0.175**, real
false-flag **1/40**, fake detection 63.1% at 0.5; per family
Deepfakes 0.980, FaceSwap 0.942, Face2Face 0.908, NeuralTextures
0.798. The 0.91 target was **not** reached; the remaining gap is
mainly NeuralTextures and fake detection at the calibrated
threshold. Runtime ~2.5 s/video per backbone member (2 crops,
CPU int8 ONNX). All member weights are operator-downloaded and
never bundled; without every member the previous core/DINOv2/CF
path is used exactly. GenD CLIP-L/14 (MIT, FF++-trained) was
downloaded but not shipped: numpy inference was too slow here and
FF++-trained weights carry benchmark-contamination and
dataset-terms risk. Full numbers:
benchmarks/video_ensemble_results.json; checkpoint:
checkpoints/video_ensemble.json.

## UnivFD ensemble member (2026-12-31)

The UnivFD linear head (UniversalFakeDetect,
WisconsinAIVision/UniversalFakeDetect, CVPR 2023, MIT License) on
the L2-normalised CLIP ViT-L/14 embedding was tested as an added
ensemble member. Blend alpha 0.15 was selected on val pairs only;
the 200-video benchmark remained measurement only. UnivFD alone:
dev AUC 0.746, benchmark AUC 0.728 (Deepfakes 0.896, FaceSwap
0.878, Face2Face 0.636, NeuralTextures 0.502). Ensemble with
UnivFD: dev AUC **0.913**, untouched benchmark AUC **0.916**
(was 0.907), real false-flag **1/40**; per family Deepfakes
0.984, FaceSwap 0.963, Face2Face 0.918, NeuralTextures 0.799.
Honest limits: EER rose 0.175 -> 0.194 despite the higher AUC,
NeuralTextures remains weakest, and this is an FF++ c23 subset,
not Celeb-DF proof. The 4 KB head ships in
checkpoints/video_ensemble.json and runs on the existing optional
CLIP model; without the optional models the previous path is used
exactly. Licence/attribution: docs/competition/UNIVFD_NOTICE.md.
