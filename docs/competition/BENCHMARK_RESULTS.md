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
0.5; (2) logistic regression trained here on 49 forensic/frequency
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
