#!/usr/bin/env python3
"""One-command GPU training of a raw-waveform audio spoofing model.

Trains a RawNet2-style sinc-front-end residual network on the official
ASVspoof 2019 LA partitions (ODC-By 1.0, Edinburgh DataShare) and
reports measured results only:

- Official train/dev/eval protocols are read from the extracted LA
  folder; manifests are built automatically under ``data/manifests/``.
- Training uses the train partition only (known attacks A01-A06).
  The operating threshold and checkpoint selection use dev only.
  Eval (unseen attacks A07-A19) is scored once, after training, with
  the frozen best-dev checkpoint and the dev threshold.
- Checkpoint: ``checkpoints/audio_gpu.pt`` (best dev EER).
  Results:    ``benchmarks/audio_gpu_results.json``.
- No numbers are written unless computed from the local dataset.
  If PyTorch or a CUDA GPU is missing the script stops with a clear
  error instead of silently training on CPU (override: --allow-cpu).

Windows (from the repository root, virtual environment active)::

    python scripts/train_audio_gpu.py --data data\\asvspoof2019\\LA

Defaults are sized for a 6 GB laptop GPU (RTX 3060 Laptop):
batch 16, fp16 autocast, 64,600-sample (about 4 s) 16 kHz segments.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

VERSION = "1.1.0"
SAMPLE_RATE = 16000
SEGMENT_SAMPLES = 64600

# split -> (protocol file name, extracted folder name)
SPLITS = {
    "train": ("ASVspoof2019.LA.cm.train.trn.txt", "ASVspoof2019_LA_train"),
    "dev": ("ASVspoof2019.LA.cm.dev.trl.txt", "ASVspoof2019_LA_dev"),
    "eval": ("ASVspoof2019.LA.cm.eval.trl.txt", "ASVspoof2019_LA_eval"),
}

try:  # torch is required for training, not for protocol parsing/tests
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

    _Module = nn.Module
    _Dataset = Dataset
except Exception:  # noqa: BLE001 - reported clearly in main()
    torch = None
    nn = None
    _Module = object
    _Dataset = object


# --------------------------------------------------------------------------
# Protocol parsing and manifest building (no torch needed)
# --------------------------------------------------------------------------
def parse_protocol(path):
    """Parse one official ASVspoof 2019 LA CM protocol file.

    Line format: ``SPEAKER_ID AUDIO_FILE_NAME - SYSTEM_ID KEY`` where
    KEY is ``bonafide`` or ``spoof`` and SYSTEM_ID is ``-`` for
    bonafide or an attack id such as ``A01``. Returns a list of dicts
    with label 1 = spoof, 0 = bonafide.
    """
    rows = []
    seen = set()
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) < 5:
                raise ValueError(f"{path}:{lineno}: expected 5 fields, got {line!r}")
            speaker, file_id, attack, key = parts[0], parts[1], parts[3], parts[4]
            if key not in ("bonafide", "spoof"):
                raise ValueError(f"{path}:{lineno}: unknown key {key!r}")
            if file_id in seen:
                raise ValueError(f"{path}:{lineno}: duplicate file id {file_id}")
            seen.add(file_id)
            rows.append({
                "id": file_id,
                "speaker_id": speaker,
                "attack_id": attack,
                "label": 1 if key == "spoof" else 0,
            })
    if not rows:
        raise ValueError(f"{path}: protocol file is empty")
    return rows


def _find_one(root, name, kind):
    """Find a file/dir by exact name under root (shortest path wins)."""
    direct = root / name
    if direct.exists():
        return direct
    matches = sorted(root.rglob(name), key=lambda p: len(str(p)))
    matches = [m for m in matches
               if (m.is_dir() if kind == "dir" else m.is_file())]
    return matches[0] if matches else None


def locate_split(root, split):
    """Locate (protocol_path, flac_dir) for one split under ``root``.

    Accepts the extracted ``LA`` folder itself or any parent of it.
    """
    protocol_name, folder_name = SPLITS[split]
    protocol = _find_one(root, protocol_name, "file")
    if protocol is None:
        raise FileNotFoundError(
            f"protocol {protocol_name} not found under {root}. "
            "Extract LA.zip so that data/asvspoof2019/LA contains "
            "ASVspoof2019_LA_cm_protocols/ and the ASVspoof2019_LA_* "
            "flac folders, then re-run.")
    folder = _find_one(root, folder_name, "dir")
    flac_dir = folder / "flac" if folder is not None else None
    if flac_dir is None or not flac_dir.is_dir():
        # Fallback: a flac/ directory whose path mentions this split.
        candidates = [p for p in root.rglob("flac")
                      if p.is_dir() and split in str(p).lower()]
        flac_dir = sorted(candidates, key=lambda p: len(str(p)))[0] \
            if candidates else None
    if flac_dir is None:
        raise FileNotFoundError(
            f"flac folder for split '{split}' ({folder_name}/flac) "
            f"not found under {root}.")
    return protocol, flac_dir


def build_manifests(data_root, manifest_dir):
    """Read all three official protocols and write CSV manifests.

    Returns {split: [row, ...]} where each row also carries ``path``
    (relative to the current directory when possible) and ``split``.
    Raises if any referenced .flac file is missing.
    """
    data_root = Path(data_root)
    if not data_root.is_dir():
        raise FileNotFoundError(
            f"dataset folder not found: {data_root}. Download LA.zip "
            "from Edinburgh DataShare and extract it to "
            "data/asvspoof2019/ so that data/asvspoof2019/LA exists.")
    manifest_dir = Path(manifest_dir)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifests = {}
    for split in SPLITS:
        protocol, flac_dir = locate_split(data_root, split)
        rows = parse_protocol(protocol)
        missing = []
        for row in rows:
            audio = flac_dir / f"{row['id']}.flac"
            if not audio.is_file():
                missing.append(audio.name)
                continue
            try:
                shown = str(audio.resolve().relative_to(Path.cwd().resolve()))
            except ValueError:
                shown = str(audio.resolve())
            row["path"] = shown
            row["split"] = split
        if missing:
            raise FileNotFoundError(
                f"{split}: {len(missing)} audio files from "
                f"{protocol.name} are missing in {flac_dir} "
                f"(first: {', '.join(missing[:5])}). Re-extract LA.zip.")
        out = manifest_dir / f"asvspoof2019_la_{split}.csv"
        with open(out, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh, fieldnames=["id", "path", "label", "speaker_id",
                                "attack_id", "split"])
            writer.writeheader()
            writer.writerows(rows)
        manifests[split] = rows
    return manifests


def limit_per_class(rows, max_per_class, seed=42):
    """Deterministic balanced subsample (smoke runs only)."""
    if not max_per_class:
        return rows
    rng = random.Random(seed)
    by_label = {0: [], 1: []}
    for row in rows:
        by_label[row["label"]].append(row)
    kept = []
    for label_rows in by_label.values():
        rng.shuffle(label_rows)
        kept.extend(label_rows[:max_per_class])
    rng.shuffle(kept)
    return kept


# --------------------------------------------------------------------------
# Fast metrics (rank-based; evaluation.py is O(n^2), too slow for eval)
# Scores are P(spoof); label 1 = spoof.
# --------------------------------------------------------------------------
def roc_auc(scores, labels):
    pairs = sorted(zip(scores, labels))
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if not n_pos or not n_neg:
        return None
    rank_sum_pos = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0  # 1-based, ties averaged
        rank_sum_pos += avg_rank * sum(p[1] for p in pairs[i:j + 1])
        i = j + 1
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def eer_with_threshold(scores, labels):
    """Interpolated EER plus the discrete threshold minimising |FAR-FRR|."""
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if not n_pos or not n_neg:
        return {"eer": None, "threshold": None}
    order = sorted(zip(scores, labels), reverse=True)
    points = [(0.0, 1.0, None)]  # threshold above max score
    tp = fp = 0
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and order[j + 1][0] == order[i][0]:
            j += 1
        for _, y in order[i:j + 1]:
            if y:
                tp += 1
            else:
                fp += 1
        points.append((fp / n_neg, 1.0 - tp / n_pos, order[i][0]))
        i = j + 1
    eer_value = None
    for (fpr_a, fnr_a, _), (fpr_b, fnr_b, _) in zip(points, points[1:]):
        da, db = fpr_a - fnr_a, fpr_b - fnr_b
        if da == 0:
            eer_value = fpr_a
            break
        if da * db < 0:
            frac = da / (da - db)
            eer_value = fpr_a + frac * (fpr_b - fpr_a)
            break
    if eer_value is None:
        eer_value = min(points, key=lambda p: abs(p[0] - p[1]))[0]
    discrete = [p for p in points if p[2] is not None]
    best = min(discrete, key=lambda p: (abs(p[0] - p[1]), p[0] + p[1]))
    return {"eer": eer_value, "threshold": best[2]}


def confusion_at(scores, labels, threshold):
    tp = fp = tn = fn = 0
    for s, y in zip(scores, labels):
        if s >= threshold:
            if y:
                tp += 1
            else:
                fp += 1
        elif y:
            fn += 1
        else:
            tn += 1
    tpr = tp / (tp + fn) if tp + fn else 0.0
    tnr = tn / (tn + fp) if tn + fp else 0.0
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "accuracy": (tp + tn) / max(tp + fp + tn + fn, 1),
        "balanced_accuracy": (tpr + tnr) / 2.0,
        "far": fp / (fp + tn) if fp + tn else 0.0,
        "frr": fn / (fn + tp) if fn + tp else 0.0,
    }


def summarise(scores, labels, threshold=None):
    eer = eer_with_threshold(scores, labels)
    out = {
        "samples": len(labels),
        "bonafide": len(labels) - sum(labels),
        "spoof": sum(labels),
        "roc_auc": roc_auc(scores, labels),
        "eer": eer["eer"],
    }
    if threshold is not None:
        out["threshold"] = threshold
        out.update(confusion_at(scores, labels, threshold))
    return out


# --------------------------------------------------------------------------
# Audio loading / dataset (top-level class: picklable for Windows workers)
# --------------------------------------------------------------------------
def load_waveform(path):
    """Decode a FLAC/WAV file to a mono float32 numpy array at 16 kHz."""
    import numpy as np

    wave = None
    sample_rate = None
    try:
        import soundfile as sf

        wave, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    except Exception:  # noqa: BLE001 - fall through to torchaudio
        wave = None
    if wave is None:
        try:
            import torchaudio

            tensor, sample_rate = torchaudio.load(path)
            wave = tensor.numpy()
            if wave.ndim == 2:
                wave = wave.mean(axis=0)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"cannot decode {path}: install soundfile or torchaudio "
                f"(pip install soundfile). Original error: {exc}") from exc
    wave = np.asarray(wave, dtype=np.float32)
    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    if sample_rate != SAMPLE_RATE:
        # Linear resample; ASVspoof 2019 LA is natively 16 kHz, so this
        # is only a safety net for other files.
        n_out = int(round(len(wave) * SAMPLE_RATE / sample_rate))
        wave = np.interp(
            np.linspace(0, len(wave) - 1, n_out),
            np.arange(len(wave)), wave).astype(np.float32)
    return wave


def crop_or_tile(wave, segment, rng=None):
    """Random (train) or centre (eval) crop; tile short clips."""
    import numpy as np

    if len(wave) == 0:
        return np.zeros(segment, dtype=np.float32)
    if len(wave) < segment:
        reps = math.ceil(segment / len(wave))
        wave = np.tile(wave, reps)
    if len(wave) == segment:
        return wave.astype(np.float32)
    start = rng.randrange(len(wave) - segment + 1) if rng else \
        (len(wave) - segment) // 2
    return wave[start:start + segment].astype(np.float32)


def _colored_noise(rng_np, n, color):
    """White/pink-ish/brown-ish noise via cumulative filtering."""
    import numpy as np

    noise = rng_np.normal(0.0, 1.0, n).astype(np.float32)
    if color == "pink":
        noise = np.convolve(noise, np.ones(8, dtype=np.float32) / 8,
                            mode="same")
    elif color == "brown":
        noise = np.cumsum(noise)
        noise = noise - np.linspace(noise[0], noise[-1], n)
    std = float(noise.std()) or 1.0
    return (noise / std).astype(np.float32)


def augment(wave, rng):
    """RawBoost-style augmentation for unseen-attack generalisation.

    Gain, white/coloured noise, mu-law codec quantisation, low-pass
    (downsample-upsample), echo, speed perturbation, clipping,
    polarity inversion and a short time mask. The point is to stop
    the network keying on channel/vocoder fingerprints of the known
    attacks A01-A06, which is what failed to transfer to A07-A19.
    """
    import numpy as np

    wave = wave.copy()
    rng_np = np.random.default_rng(rng.randrange(2 ** 31))
    if rng.random() < 0.5:  # gain +/-6 dB
        wave *= 10.0 ** (rng.uniform(-6.0, 6.0) / 20.0)
    if rng.random() < 0.4:  # noise at 5-30 dB SNR, random colour
        rms = float(np.sqrt(np.mean(wave ** 2))) or 1e-4
        snr_db = rng.uniform(5.0, 30.0)
        noise_std = rms / (10.0 ** (snr_db / 20.0))
        wave = wave + noise_std * _colored_noise(
            rng_np, len(wave), rng.choice(["white", "pink", "brown"]))
    if rng.random() < 0.25:  # mu-law codec simulation (8-bit)
        mu = 255.0
        companded = np.sign(wave) * np.log1p(mu * np.abs(wave)) \
            / np.log1p(mu)
        quantised = np.round(companded * 127.0) / 127.0
        wave = (np.sign(quantised)
                * ((1.0 + mu) ** np.abs(quantised) - 1.0) / mu
                ).astype(np.float32)
    if rng.random() < 0.25:  # low-pass: downsample then upsample
        factor = rng.choice([2, 2, 3, 4])
        down = wave[::factor]
        wave = np.interp(np.linspace(0, len(down) - 1, len(wave)),
                         np.arange(len(down)), down).astype(np.float32)
    if rng.random() < 0.2:  # short echo / room colouration
        delay = rng.randrange(160, 4800)
        decay = rng.uniform(0.1, 0.4)
        echo = np.zeros_like(wave)
        echo[delay:] = wave[:-delay] * decay
        wave = wave + echo
    if rng.random() < 0.3:  # speed perturbation 0.9-1.1x
        rate = rng.uniform(0.9, 1.1)
        n_out = max(int(len(wave) / rate), 1)
        stretched = np.interp(np.linspace(0, len(wave) - 1, n_out),
                              np.arange(len(wave)), wave)
        if n_out >= len(wave):
            wave = stretched[:len(wave)].astype(np.float32)
        else:
            wave = np.pad(stretched, (0, len(wave) - n_out),
                          mode="wrap").astype(np.float32)
    if rng.random() < 0.15:  # soft clipping
        limit = rng.uniform(0.5, 0.95)
        wave = np.clip(wave, -limit, limit)
    if rng.random() < 0.5:  # polarity inversion (phase invariance)
        wave = -wave
    if rng.random() < 0.2:  # mask up to 100 ms
        width = rng.randrange(1, 1600)
        start = rng.randrange(max(len(wave) - width, 1))
        wave[start:start + width] = 0.0
    return np.clip(wave, -1.0, 1.0).astype(np.float32)


def sampler_weights(rows):
    """Class-balanced AND attack-balanced sampling weights.

    Bonafide gets half the sampling mass; the spoof half is split
    equally across attacks, so no single known attack dominates and
    the model cannot specialise in the easiest vocoder fingerprint.
    """
    attacks = sorted({r["attack_id"] for r in rows if r["label"] == 1})
    counts = Counter((r["label"], r["attack_id"]) for r in rows)
    n_bon = sum(1 for r in rows if r["label"] == 0)
    weights = []
    for r in rows:
        if r["label"] == 0:
            weights.append(0.5 / max(n_bon, 1))
        else:
            weights.append(0.5 / max(len(attacks), 1)
                           / counts[(1, r["attack_id"])])
    return weights


def probe_subset(rows, per_class, seed=42):
    """Deterministic balanced subset, spoof spread across attacks."""
    rng = random.Random(seed)
    bon = [r for r in rows if r["label"] == 0]
    rng.shuffle(bon)
    by_attack = {}
    for r in rows:
        if r["label"] == 1:
            by_attack.setdefault(r["attack_id"], []).append(r)
    spoof = []
    per = max(1, per_class // max(len(by_attack), 1))
    for attack in sorted(by_attack):
        lst = by_attack[attack][:]
        rng.shuffle(lst)
        spoof += lst[:per]
    chosen = bon[:per_class] + spoof[:per_class]
    rng.shuffle(chosen)
    return chosen


class AudioDataset(_Dataset):
    def __init__(self, rows, train=False, segment=SEGMENT_SAMPLES):
        self.rows = rows
        self.train = train
        self.segment = segment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        rng = random.Random() if self.train else None
        wave = crop_or_tile(load_waveform(row["path"]), self.segment, rng)
        if self.train:
            wave = augment(wave, rng)
        return torch.from_numpy(wave), int(row["label"])


# --------------------------------------------------------------------------
# Model: RawNet2-style sinc front-end + residual blocks + attentive pooling
# --------------------------------------------------------------------------
class SincConv(_Module):
    """Learnable sinc band-pass filterbank (RawNet2/AASIST style)."""

    def __init__(self, out_channels=64, kernel_size=251):
        super().__init__()
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        # Mel-spaced initial cut-offs between 50 Hz and 8 kHz.
        def hz_to_mel(hz):
            return 2595.0 * math.log10(1.0 + hz / 700.0)

        def mel_to_hz(mel):
            return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

        mel_low, mel_high = hz_to_mel(50.0), hz_to_mel(SAMPLE_RATE / 2)
        edges = [mel_to_hz(mel_low + (mel_high - mel_low) * i / out_channels)
                 for i in range(out_channels + 1)]
        low = torch.tensor(edges[:-1]).view(-1, 1)
        band = torch.tensor([edges[i + 1] - edges[i]
                             for i in range(out_channels)]).view(-1, 1)
        self.low_hz = nn.Parameter(low)
        self.band_hz = nn.Parameter(band)
        half = kernel_size // 2
        self.register_buffer(
            "time", torch.arange(-half, half + 1).float().view(1, -1)
            / SAMPLE_RATE)
        self.register_buffer(
            "window", torch.hamming_window(kernel_size).view(1, -1))

    def forward(self, x):
        low = 50.0 + torch.abs(self.low_hz)
        high = torch.clamp(low + torch.abs(self.band_hz),
                           max=SAMPLE_RATE / 2)
        # Band-pass sinc: 2*f_high*sinc(2*f_high*t) - 2*f_low*sinc(2*f_low*t)
        def sinc_filter(cutoff):
            arg = 2.0 * math.pi * cutoff * self.time
            safe_time = torch.where(self.time == 0,
                                    torch.ones_like(self.time), self.time)
            return torch.where(
                self.time == 0,
                2.0 * cutoff.expand_as(arg),
                torch.sin(arg) / (math.pi * safe_time))

        filters = sinc_filter(high) - sinc_filter(low)
        filters = filters * self.window
        filters = filters / filters.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        return nn.functional.conv1d(
            x, filters.unsqueeze(1), padding=self.kernel_size // 2)


class ResidualBlock(_Module):
    def __init__(self, in_ch, out_ch, stride=1, dropout=0.1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, stride=stride, padding=1,
                               bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.act = nn.LeakyReLU(0.3)
        self.drop = nn.Dropout(dropout)
        self.shortcut = nn.Identity() if (stride == 1 and in_ch == out_ch) \
            else nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch))

    def forward(self, x):
        out = self.drop(self.act(self.bn1(self.conv1(x))))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class RawNetLite(_Module):
    """Sinc front-end -> residual stages -> attentive stats pooling -> MLP.

    Output logits for [bonafide, spoof]; score used everywhere is
    P(spoof) = softmax(logits)[1].
    """

    architecture = "rawnet2_lite_sinc"

    def __init__(self, channels=(64, 128, 256, 256), dropout=0.3):
        super().__init__()
        self.front = SincConv(out_channels=channels[0])
        self.front_bn = nn.BatchNorm1d(channels[0])
        self.act = nn.LeakyReLU(0.3)
        stages = []
        in_ch = channels[0]
        for stage, out_ch in enumerate(channels):
            for block in range(2):
                stride = 2 if (stage > 0 and block == 0) else 1
                stages.append(ResidualBlock(in_ch, out_ch, stride=stride))
                in_ch = out_ch
        self.stages = nn.Sequential(*stages)
        self.attention = nn.Sequential(
            nn.Conv1d(in_ch, 128, 1), nn.Tanh(), nn.Conv1d(128, 1, 1))
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_ch * 2, 256),
            nn.LeakyReLU(0.3),
            nn.Dropout(dropout),
            nn.Linear(256, 2),
        )

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.front(x)
        x = torch.abs(x)
        x = nn.functional.max_pool1d(x, 3)
        x = self.act(self.front_bn(x))
        x = self.stages(x)                       # (B, C, T)
        weights = torch.softmax(self.attention(x), dim=2)
        mean = (x * weights).sum(dim=2)
        var = ((x - mean.unsqueeze(2)) ** 2 * weights).sum(dim=2)
        pooled = torch.cat([mean, torch.sqrt(var.clamp(min=1e-8))], dim=1)
        return self.head(pooled)


# --------------------------------------------------------------------------
# Training / scoring
# --------------------------------------------------------------------------
def make_loader(rows, batch_size, train, num_workers, seed):
    dataset = AudioDataset(rows, train=train)
    sampler = None
    shuffle = False
    if train:
        weights = sampler_weights(rows)
        sampler = WeightedRandomSampler(
            weights, num_samples=len(rows), replacement=True,
            generator=torch.Generator().manual_seed(seed))
    kwargs = {}
    if num_workers > 0:
        kwargs = {"persistent_workers": True}
    return DataLoader(
        dataset, batch_size=batch_size, sampler=sampler, shuffle=shuffle,
        num_workers=num_workers, pin_memory=torch.cuda.is_available(),
        drop_last=train and len(rows) > batch_size, **kwargs)


def score_rows(model, rows, device, batch_size, num_workers, use_amp):
    model.eval()
    loader = make_loader(rows, batch_size, train=False,
                         num_workers=num_workers, seed=0)
    scores, labels = [], []
    with torch.no_grad():
        for wave, label in loader:
            wave = wave.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type,
                                dtype=torch.float16, enabled=use_amp):
                logits = model(wave)
            probs = torch.softmax(logits.float(), dim=1)[:, 1]
            scores.extend(probs.cpu().tolist())
            labels.extend(label.tolist())
    return scores, labels


def save_checkpoint(path, model, meta, optimizer=None, scheduler=None,
                    epoch=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model_state": model.state_dict(), "meta": meta}
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state"] = scheduler.state_dict()
    if epoch is not None:
        payload["epoch"] = epoch
    torch.save(payload, path)


def train(args, manifests):
    if torch is None:
        raise SystemExit(
            "ERROR: PyTorch is not installed in this environment.\n"
            "Install the CUDA build first, e.g.:\n"
            "  pip install torch torchaudio --index-url "
            "https://download.pytorch.org/whl/cu121\n"
            "then re-run: python scripts/train_audio_gpu.py")
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise SystemExit(
            "ERROR: no CUDA GPU is visible to PyTorch "
            f"(torch {torch.__version__}). Training was NOT started; "
            "nothing was faked on CPU.\n"
            "Check the NVIDIA driver and that the CUDA build of torch "
            "is installed, or pass --allow-cpu only for a tiny smoke run.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if use_amp:
        torch.backends.cudnn.benchmark = True
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.quick:
        # Minutes-long generalisation check, not a benchmark: capped
        # data, few epochs, one known attack held out of training,
        # unseen-attack probe after every epoch.
        args.epochs = min(args.epochs, 6)
        args.max_per_class = args.max_per_class or 2000
        args.probe_every = args.probe_every or 1
        print("QUICK MODE: capped subset, "
              f"{args.epochs} epochs, attack {args.holdout_attack} "
              "held out of training, unseen-attack probe every epoch. "
              "Diagnostic only -- not a benchmark result.", flush=True)
    rows = {split: limit_per_class(manifests[split], args.max_per_class,
                                   seed=args.seed)
            for split in SPLITS}
    holdout_rows, probe_rows = [], []
    if args.quick:
        holdout_rows = [r for r in manifests["train"]
                        if r["attack_id"] == args.holdout_attack]
        rows["train"] = [r for r in rows["train"]
                         if r["attack_id"] != args.holdout_attack]
        holdout_rows = probe_subset(
            holdout_rows + [r for r in manifests["dev"]
                            if r["label"] == 0],
            args.probe_per_class, seed=args.seed)
    if args.probe_every:
        probe_rows = probe_subset(manifests["eval"],
                                  args.probe_per_class, seed=args.seed)
        print(f"unseen-attack probe: {len(probe_rows)} eval files "
              "(diagnostic only, never used for selection/threshold)",
              flush=True)
    for split in SPLITS:
        counts = Counter(r["label"] for r in rows[split])
        print(f"{split}: {len(rows[split])} files "
              f"(bonafide={counts[0]}, spoof={counts[1]})", flush=True)
    if args.max_per_class:
        print("WARNING: --max-per-class set; this is a limited smoke "
              "run, not the full official benchmark.", flush=True)
    print(f"device: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if use_amp else "")
          + f", torch {torch.__version__}, fp16={use_amp}, "
            f"batch={args.batch_size}", flush=True)

    model = RawNetLite().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    if args.quick:
        # Never overwrite the real best checkpoint/results with a
        # capped diagnostic run.
        ck = Path(args.checkpoint)
        args.checkpoint = str(ck.with_name(ck.stem + "_quick" + ck.suffix))
        rs = Path(args.results)
        args.results = str(rs.with_name(rs.stem + "_quick" + rs.suffix))
        print(f"quick outputs: {args.checkpoint}, {args.results}",
              flush=True)
    checkpoint_path = Path(args.checkpoint)
    last_path = checkpoint_path.with_name(
        checkpoint_path.stem + "_last" + checkpoint_path.suffix)
    start_epoch, best_dev_eer, best_epoch = 0, float("inf"), None
    history = []
    if args.resume:
        if not last_path.is_file():
            raise SystemExit(f"ERROR: --resume given but {last_path} "
                             "does not exist.")
        state = torch.load(last_path, map_location=device)
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        scheduler.load_state_dict(state["scheduler_state"])
        start_epoch = int(state.get("epoch", 0))
        best_dev_eer = float(state["meta"].get("best_dev_eer", float("inf")))
        best_epoch = state["meta"].get("best_epoch")
        history = state["meta"].get("history", [])
        print(f"resumed from {last_path} at epoch {start_epoch}", flush=True)

    config = {
        "architecture": RawNetLite.architecture,
        "version": VERSION,
        "sample_rate": SAMPLE_RATE,
        "segment_samples": SEGMENT_SAMPLES,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "fp16": use_amp,
        "max_per_class": args.max_per_class,
        "quick": args.quick,
        "holdout_attack": args.holdout_attack if args.quick else None,
        "augmentation": "rawboost-style: gain, coloured noise, mu-law codec, low-pass, echo, speed, clipping, polarity, mask",
        "sampler": "class-balanced and attack-balanced",
        "class_order": ["bonafide", "spoof"],
        "score_meaning": "P(spoof)",
    }
    started = time.time()
    epochs_without_improvement = 0
    try:
        for epoch in range(start_epoch, args.epochs):
            model.train()
            loader = make_loader(rows["train"], args.batch_size, train=True,
                                 num_workers=args.num_workers,
                                 seed=args.seed + epoch)
            running, seen = 0.0, 0
            for step, (wave, label) in enumerate(loader):
                wave = wave.to(device, non_blocking=True)
                label = label.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type,
                                    dtype=torch.float16, enabled=use_amp):
                    loss = criterion(model(wave), label)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
                running += loss.item() * len(label)
                seen += len(label)
                if (step + 1) % 200 == 0:
                    print(f"epoch {epoch + 1}/{args.epochs} "
                          f"step {step + 1}/{len(loader)} "
                          f"loss {running / max(seen, 1):.4f}", flush=True)
            scheduler.step()

            dev_scores, dev_labels = score_rows(
                model, rows["dev"], device, args.eval_batch_size,
                args.num_workers, use_amp)
            dev = summarise(dev_scores, dev_labels)
            dev_threshold = eer_with_threshold(dev_scores, dev_labels)
            dev["threshold"] = dev_threshold["threshold"]
            record = {"epoch": epoch + 1,
                      "train_loss": running / max(seen, 1),
                      "dev_roc_auc": dev["roc_auc"],
                      "dev_eer": dev["eer"],
                      "dev_threshold": dev["threshold"],
                      "elapsed_s": round(time.time() - started, 1)}
            history.append(record)
            print(f"epoch {epoch + 1}: loss {record['train_loss']:.4f} "
                  f"dev AUC {dev['roc_auc']:.4f} dev EER {dev['eer']:.4f} "
                  f"threshold {dev['threshold']:.4f}", flush=True)
            if args.probe_every and (epoch + 1) % args.probe_every == 0:
                for name, probe in (("held-out attack", holdout_rows),
                                    ("unseen probe", probe_rows)):
                    if not probe:
                        continue
                    p_scores, p_labels = score_rows(
                        model, probe, device, args.eval_batch_size,
                        args.num_workers, use_amp)
                    p = summarise(p_scores, p_labels)
                    record[f"{name.replace(' ', '_')}_auc"] = p["roc_auc"]
                    record[f"{name.replace(' ', '_')}_eer"] = p["eer"]
                    print(f"  {name}: AUC {p['roc_auc']:.4f} "
                          f"EER {p['eer']:.4f} (diagnostic only)",
                          flush=True)
                if (record.get("unseen_probe_eer") is not None
                        and record["unseen_probe_eer"]
                        > 3 * max(dev["eer"], 0.01)):
                    print("  WARNING: unseen-attack EER is far worse "
                          "than dev EER -- the model is memorising "
                          "known attacks. A longer run on the same "
                          "recipe is unlikely to fix generalisation.",
                          flush=True)

            improved = dev["eer"] < best_dev_eer
            if improved:
                best_dev_eer, best_epoch = dev["eer"], epoch + 1
                epochs_without_improvement = 0
            meta = {**config, "best_dev_eer": best_dev_eer,
                    "best_epoch": best_epoch, "history": history,
                    "dev": dev}
            save_checkpoint(last_path, model, meta, optimizer, scheduler,
                            epoch=epoch + 1)
            if improved:
                save_checkpoint(checkpoint_path, model, meta)
                print(f"  new best dev EER; checkpoint saved to "
                      f"{checkpoint_path}", flush=True)
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= args.patience:
                    print(f"early stopping: no dev EER improvement for "
                          f"{args.patience} epochs", flush=True)
                    break
    except KeyboardInterrupt:
        print(f"\ninterrupted; last state is in {last_path}. "
              "Resume with: python scripts/train_audio_gpu.py --resume",
              flush=True)
        raise SystemExit(130)

    if best_epoch is None or not checkpoint_path.is_file():
        raise SystemExit("ERROR: training produced no checkpoint; "
                         "no results were written.")

    # Frozen best-dev checkpoint; threshold from dev only; eval once.
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state["model_state"])
    dev_scores, dev_labels = score_rows(
        model, rows["dev"], device, args.eval_batch_size,
        args.num_workers, use_amp)
    threshold = eer_with_threshold(dev_scores, dev_labels)["threshold"]
    dev_final = summarise(dev_scores, dev_labels, threshold=threshold)

    eval_rows = probe_rows if args.quick else rows["eval"]
    eval_scores, eval_labels = score_rows(
        model, eval_rows, device, args.eval_batch_size,
        args.num_workers, use_amp)
    eval_final = summarise(eval_scores, eval_labels, threshold=threshold)
    per_attack = {}
    attacks = sorted({r["attack_id"] for r in eval_rows
                      if r["label"] == 1})
    for attack in attacks:
        idx = [i for i, r in enumerate(eval_rows)
               if r["label"] == 0 or r["attack_id"] == attack]
        sub_scores = [eval_scores[i] for i in idx]
        sub_labels = [eval_labels[i] for i in idx]
        per_attack[attack] = {
            "spoof_samples": sum(sub_labels),
            "roc_auc": roc_auc(sub_scores, sub_labels),
            "eer": eer_with_threshold(sub_scores, sub_labels)["eer"],
        }

    # Persist threshold/dev metrics inside the shipped checkpoint.
    meta = {**state["meta"], "threshold": threshold, "dev": dev_final,
            "best_epoch": best_epoch, "best_dev_eer": best_dev_eer}
    save_checkpoint(checkpoint_path, model, meta)

    results = {
        "status": "completed",
        "version": VERSION,
        "dataset": "ASVspoof 2019 LA (ODC-By 1.0, Edinburgh DataShare)",
        "protocol": "official train/dev/eval; train attacks A01-A06, "
                    "eval attacks A07-A19 unseen in training; threshold "
                    "and checkpoint selected on dev only; eval scored "
                    "once with the frozen best-dev checkpoint",
        "limited_smoke_run": bool(args.max_per_class),
        "quick_diagnostic_run": bool(args.quick),
        "config": config,
        "hardware": {
            "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if use_amp else None,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        "counts": {split: {"samples": len(rows[split]),
                           "bonafide": sum(1 for r in rows[split]
                                           if r["label"] == 0),
                           "spoof": sum(1 for r in rows[split]
                                        if r["label"] == 1)}
                   for split in SPLITS},
        "best_epoch": best_epoch,
        "dev": dev_final,
        "eval": eval_final,
        "eval_per_attack": per_attack,
        "history": history,
        "checkpoint": str(checkpoint_path),
        "elapsed_s": round(time.time() - started, 1),
    }
    results_path = Path(args.results)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2) + "\n",
                            encoding="utf-8")
    print(f"\nDONE. best epoch {best_epoch}")
    print(f"dev : AUC {dev_final['roc_auc']:.4f}  "
          f"EER {dev_final['eer']:.4f}  threshold {threshold:.4f}")
    print(f"eval: AUC {eval_final['roc_auc']:.4f}  "
          f"EER {eval_final['eer']:.4f}  "
          f"balanced accuracy {eval_final['balanced_accuracy']:.4f} "
          f"(unseen attacks A07-A19)")
    print(f"checkpoint: {checkpoint_path}")
    print(f"results   : {results_path}")
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Train the RawNet2-style audio model on ASVspoof "
                    "2019 LA using a CUDA GPU (one command).")
    parser.add_argument("--data", default="data/asvspoof2019/LA",
                        help="extracted LA folder (default: %(default)s)")
    parser.add_argument("--manifest-dir", default="data/manifests")
    parser.add_argument("--checkpoint",
                        default="checkpoints/audio_gpu.pt")
    parser.add_argument("--results",
                        default="benchmarks/audio_gpu_results.json")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16,
                        help="training batch (default 16, sized for "
                             "6 GB VRAM)")
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=8,
                        help="early-stopping patience on dev EER")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-per-class", type=int, default=0,
                        help="balanced per-class cap per split "
                             "(smoke runs only; 0 = full official sets)")
    parser.add_argument("--quick", action="store_true",
                        help="minutes-long generalisation check: capped "
                             "data, <=6 epochs, one known attack held "
                             "out, unseen-attack probe every epoch "
                             "(diagnostic only, not a benchmark)")
    parser.add_argument("--holdout-attack", default="A06",
                        help="known attack held out of training in "
                             "--quick mode (default: %(default)s)")
    parser.add_argument("--probe-every", type=int, default=0,
                        help="score a small unseen-attack eval subset "
                             "every N epochs, diagnostic only "
                             "(default: 0 = off, 1 in --quick mode)")
    parser.add_argument("--probe-per-class", type=int, default=250,
                        help="probe subset size per class "
                             "(default: %(default)s)")
    parser.add_argument("--resume", action="store_true",
                        help="resume from checkpoints/audio_gpu_last.pt")
    parser.add_argument("--allow-cpu", action="store_true",
                        help="allow CPU training (tiny smoke runs only)")
    parser.add_argument("--manifests-only", action="store_true",
                        help="build manifests, print counts, and exit")
    args = parser.parse_args(argv)

    try:
        manifests = build_manifests(args.data, args.manifest_dir)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    for split in SPLITS:
        counts = Counter(r["label"] for r in manifests[split])
        print(f"manifest {split}: {len(manifests[split])} rows "
              f"(bonafide={counts[0]}, spoof={counts[1]}) -> "
              f"{Path(args.manifest_dir) / f'asvspoof2019_la_{split}.csv'}")
    if args.manifests_only:
        return 0
    train(args, manifests)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
