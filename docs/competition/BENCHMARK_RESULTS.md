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
