"""Explainability artifacts: heatmap PNG, timeline/waveform/spectrogram
data. Explanations of model evidence, not proof of manipulation."""
from __future__ import annotations
from pathlib import Path

def save_heatmap(array2d, out_path):
    import numpy as np
    from PIL import Image
    a = np.asarray(array2d, dtype="float64")
    if a.size == 0:
        a = np.zeros((8, 8))
    lo, hi = np.percentile(a, 2), np.percentile(a, 98)
    norm = np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)
    # Blue -> yellow -> red ramp.
    r = np.clip(1.5 * norm - 0.25, 0, 1)
    g = np.clip(1.5 - abs(norm - 0.5) * 3, 0, 1)
    b = np.clip(1.25 - 1.5 * norm, 0, 1)
    img = Image.fromarray((np.stack([r, g, b], axis=2) * 255).astype("uint8"))
    img = img.resize((min(640, max(64, img.width)), min(640, max(64, img.height))))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return str(out_path)

def waveform_points(path, points=200):
    from .detectors.audio import decode_wav
    import numpy as np
    x, sr = decode_wav(path)
    if len(x) == 0:
        return []
    chunks = np.array_split(np.abs(x), min(points, len(x)))
    return [round(float(c.max()) if len(c) else 0.0, 4) for c in chunks]

def spectrogram_summary(path, bands=16, windows=32):
    from .detectors.audio import decode_wav
    import numpy as np
    x, sr = decode_wav(path)
    if len(x) < 1024:
        return []
    frames = np.array_split(x, windows)
    out = []
    for fr in frames:
        spec = np.abs(np.fft.rfft(fr * np.hanning(len(fr)))) + 1e-12
        band = np.array_split(np.log(spec), bands)
        out.append([round(float(b.mean()), 3) for b in band])
    return out

def timeline(per_frame):
    return [{"t_s": f["t_s"], "score": f["score"]} for f in per_frame]
