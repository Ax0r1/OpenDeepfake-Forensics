# Competition interface

```bash
opendeepfake competition predict --manifest samples.csv --out submission.csv
opendeepfake competition predict --manifest samples.json --out submission.json --columns id,score
```

Manifest: CSV/JSON rows with `id`, `path` (or `file`), optional `label`.
Output columns are configurable; a `<out>.reproducibility.json` manifest
records version, manifest hash, sample/error counts and config.
Per-sample failures produce `INSUFFICIENT_EVIDENCE` rows, never abort the run.

Honest status: predictions currently come from diagnostic DSP signals +
synthetic-trained fusion. For a real competition, supply licensed trained
checkpoints (see adapters) and retrain fusion on licensed data first.
