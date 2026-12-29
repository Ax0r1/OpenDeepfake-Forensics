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
- Image/video benchmarks remain NOT RUN (no licensed data here).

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
