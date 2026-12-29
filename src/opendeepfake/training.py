"""Training pipelines: learned fusion + feature-classifier training with
config, seeds, early stopping, checkpoint export and model-card generation.
Deep-network fine-tuning uses the same config contract with PyTorch when
installed (see docs/models/training.md); it is not faked here."""
from __future__ import annotations
import json, random
from pathlib import Path
from .common import sigmoid
from .evaluation import metrics

def train_logistic(X, y, X_val=None, y_val=None, epochs=300, lr=0.1, l2=1e-4,
                   seed=42, patience=30):
    rng = random.Random(seed)
    d = len(X[0]) if X else 0
    w = [rng.uniform(-0.01, 0.01) for _ in range(d)]; b = 0.0
    best = (float("inf"), list(w), b); stale = 0; history = []
    for epoch in range(epochs):
        gw = [0.0] * d; gb = 0.0; loss = 0.0
        for xi, yi in zip(X, y):
            p = sigmoid(sum(wi * v for wi, v in zip(w, xi)) + b)
            loss += -(yi * _log(p) + (1 - yi) * _log(1 - p))
            for j in range(d):
                gw[j] += (p - yi) * xi[j]
            gb += p - yi
        n = max(len(X), 1)
        for j in range(d):
            w[j] -= lr * (gw[j] / n + l2 * w[j])
        b -= lr * gb / n
        val_loss = loss / n
        if X_val:
            val_loss = sum(-(yi * _log(_p(w, b, xi)) + (1 - yi) * _log(1 - _p(w, b, xi)))
                           for xi, yi in zip(X_val, y_val)) / max(len(X_val), 1)
        history.append({"epoch": epoch, "loss": round(val_loss, 6)})
        if val_loss < best[0] - 1e-6:
            best = (val_loss, list(w), b); stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    return {"weights": best[1], "bias": best[2], "history": history,
            "epochs_run": len(history), "seed": seed}

def _log(p):
    import math
    return math.log(max(min(p, 1 - 1e-12), 1e-12))

def _p(w, b, x):
    return sigmoid(sum(wi * v for wi, v in zip(w, x)) + b)

def predict(model, X):
    return [_p(model["weights"], model["bias"], x) for x in X]

def train_fusion(module_score_rows, labels, out_dir, config=None):
    """module_score_rows: list of dicts module->score (missing = 0.5 neutral
    with a presence flag feature, so missing is not negative evidence)."""
    modules = ["image", "video", "audio", "audio_visual"]
    X = []
    for row in module_score_rows:
        feats = []
        for m in modules:
            feats += [row.get(m, 0.5), 1.0 if m in row else 0.0]
        X.append(feats)
    cut = max(1, int(len(X) * 0.8))
    model = train_logistic(X[:cut], labels[:cut], X[cut:], labels[cut:],
                           **(config or {}))
    result = {"model": model, "modules": modules,
              "validation": metrics(predict(model, X[cut:]), labels[cut:]) if len(X) > cut else None}
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "fusion_checkpoint.json").write_text(json.dumps(result, indent=2, default=str))
    (out / "MODEL_CARD.md").write_text(
        "# Learned Fusion Model Card\n\nTrained with training.train_fusion on "
        "operator-supplied licensed data. Validation metrics are in "
        "fusion_checkpoint.json. Scores are evidence indicators, not proof.\n")
    return result
