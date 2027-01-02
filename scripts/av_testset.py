#!/usr/bin/env python3
"""Our own audio-visual deepfake test set (2027-01-02).

Built because the available public AV dataset is from 2021 and its
leading-silence shortcut is documented: fake clips are separable by
silence alone. This generator is deterministic, licence-clean (bundled
CC-BY FRLL sample identities only), identity-separated (dev identities
never appear in test), and harder in the ways that matter for an AV
sync channel:

  real                  mouth driven by the same utterance envelope
  fake_audio_real_video different utterance (different syllable timing)
                        dubbed over genuine mouth motion
  real_audio_fake_mouth reenactment-like mouth: over-smoothed, reduced
                        amplitude, driven by a different timing
  both_fake             fake audio + fake mouth, mutually mismatched
  lip_sync_shift        genuine pair, audio shifted +-0.16/0.24/0.40 s
  voice_conversion_like pitch/formant-converted audio, timing preserved
                        (sync intact -- an honest blind spot for any
                        sync-only channel, reported separately)
  cross_identity_dub    another identity's utterance over this face

Guards against shortcuts: leading silence is padded onto half the
clips of BOTH classes; evaluation silence-trims both streams by the
same bounds inside the channel; JPEG recompression and sensor noise
vary per clip; mouth openness is a coarticulated (low-passed,
gain-varied) version of the envelope, never identical to it.

This is OUR OWN SYNTHETIC test set. Numbers from it measure the AV
sync channel on constructed media; they are not an external benchmark
and not deepfake accuracy on real speech. The channel under test is
frozen (shipped calibration); nothing is tuned on this set.

Usage: python scripts/av_testset.py [--samples DIR]
Writes benchmarks/av_testset_results.json + av_testset_manifest.csv.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from opendeepfake.av_sync_channel import (  # noqa: E402
    analyze_series, load_av_calibration, mouth_motion_series, shift_audio)
from opendeepfake.av_sync_v2 import (  # noqa: E402
    analyze_series_v2, load_av_calibration_v2)

FPS = 25.0
SR = 16000
DUR_S = 4.0
SEED = 20270102
SHIFTS = (0.16, -0.16, 0.24, -0.24, 0.40, -0.40)


# ---------------------------------------------------------------- speech
def synth_utterance(rng, f0_base):
    """Formant-ish syllable-burst speech + mouth-openness series."""
    n = int(DUR_S * SR)
    audio = np.zeros(n)
    openness = np.zeros(int(DUR_S * FPS))
    t = 0.15 + rng.uniform(0, 0.2)
    while t < DUR_S - 0.35:
        dur = rng.uniform(0.11, 0.30)
        gap = rng.uniform(0.04, 0.28) if rng.random() < 0.8 \
            else rng.uniform(0.3, 0.55)
        i0, i1 = int(t * SR), min(n, int((t + dur) * SR))
        if i1 <= i0:
            break
        tt = np.arange(i1 - i0) / SR
        env = np.sin(np.pi * np.arange(i1 - i0) / max(1, i1 - i0)) ** 1.5
        f0 = f0_base * rng.uniform(0.92, 1.12) * (1 + 0.06 * np.sin(2 * np.pi * 3 * tt))
        phase = 2 * np.pi * np.cumsum(f0) / SR
        formants = rng.choice([(730, 1090), (530, 1840), (270, 2290),
                               (570, 840), (440, 1020)])
        sig = np.zeros_like(tt)
        for h in range(1, 24):
            fh = h * f0_base
            gain = sum(np.exp(-0.5 * ((fh - f) / 260.0) ** 2)
                       for f in formants) / h ** 0.7
            sig += gain * np.sin(h * phase + rng.uniform(0, 0.3))
        if rng.random() < 0.18:  # fricative: noise, mouth less open
            sig = 0.6 * rng.standard_normal(len(tt)) * env
            open_gain = 0.35
        else:
            open_gain = rng.uniform(0.65, 1.0)
        audio[i0:i1] += 0.5 * env * sig / (np.abs(sig).max() + 1e-9)
        f_lo, f_hi = int(t * FPS), min(len(openness), int((t + dur) * FPS))
        for f in range(f_lo, f_hi):
            openness[f] = max(openness[f], open_gain *
                              np.sin(np.pi * (f - f_lo + 0.5) /
                                     max(1, f_hi - f_lo)) ** 1.2)
        t += dur + gap
    # coarticulation: openness is smoothed, never identical to envelope
    k = np.exp(-0.5 * (np.arange(-3, 4) / 1.4) ** 2)
    openness = np.convolve(openness, k / k.sum(), mode="same")
    openness *= rng.uniform(0.85, 1.1)
    audio += 0.004 * rng.standard_normal(n)  # room noise
    return audio.astype(np.float64), np.clip(openness, 0, 1)


def warp_audio(audio, rng):
    """Piecewise time-warp: same voice/rhythm, locally misaligned dub."""
    out = np.zeros_like(audio)
    seg = SR // 2
    pos = 0
    for start in range(0, len(audio), seg):
        chunk = audio[start:start + seg]
        factor = rng.uniform(0.78, 1.28)
        idx = np.arange(int(len(chunk) / factor)) * factor
        warped = np.interp(idx, np.arange(len(chunk)), chunk)
        end = min(len(out), pos + len(warped))
        out[pos:end] = warped[:end - pos]
        pos = end
        if pos >= len(out):
            break
    return out


def voice_convert(audio, rng):
    """Pitch/formant-shifted copy, timing preserved (VC-like)."""
    factor = rng.choice([0.78, 0.85, 1.18, 1.28])
    idx = np.arange(len(audio)) * factor
    out = np.interp(idx, np.arange(len(audio)), audio,
                    left=0, right=0)  # resample: pitch+formants move
    # restore duration by time-stretching back (crude WSOLA-free overlap)
    win, hop = 1024, 256
    stretched = np.zeros(len(audio) + win)
    norm = np.zeros_like(stretched)
    src_hop = hop * factor
    pos, out_pos = 0.0, 0
    w = np.hanning(win)
    while out_pos + win < len(stretched) and int(pos) + win < len(out):
        stretched[out_pos:out_pos + win] += out[int(pos):int(pos) + win] * w
        norm[out_pos:out_pos + win] += w
        pos += src_hop
        out_pos += hop
    stretched /= np.maximum(norm, 1e-6)
    return stretched[:len(audio)]


# ---------------------------------------------------------------- video
def find_mouth(gray):
    """Darkest horizontal band in the lower-central face (lips)."""
    h, w = gray.shape
    sub = gray[int(h * 0.58):int(h * 0.88), int(w * 0.36):int(w * 0.64)]
    row_mean = sub.mean(axis=1)
    y = int(h * 0.58) + int(np.argmin(row_mean))
    col_mean = gray[max(0, y - 6):y + 6, int(w * 0.3):int(w * 0.7)].mean(axis=0)
    x = int(w * 0.3) + int(np.argmin(col_mean))
    return x, y


def animate(face_rgb, openness, rng, fake_mouth=False):
    """Talking-head frames: jaw drop + mouth cavity + head micro-motion."""
    h, w = face_rgb.shape[:2]
    mx, my = find_mouth(face_rgb.mean(axis=2))
    frames = []
    phase = rng.uniform(0, 6.28)
    for i, op in enumerate(openness):
        fr = face_rgb.astype(np.float64).copy()
        drop = int(round(op * h * 0.028))
        if drop > 0:  # jaw: stretch rows below the mouth line downward
            src = fr[my:my + int(h * 0.22)]
            idx = np.linspace(0, len(src) - 1, len(src) + drop).astype(int)
            fr[my:my + len(idx)] = src[idx[:fr.shape[0] - my]] \
                if my + len(idx) <= h else src[idx[:h - my]]
        # mouth cavity: dark ellipse, size follows openness
        ry, rx = max(1.0, op * h * 0.020), w * 0.055 * (0.6 + 0.4 * op)
        y0, y1 = max(0, int(my - ry - 2)), min(h, int(my + drop + ry + 2))
        x0, x1 = max(0, int(mx - rx - 2)), min(w, int(mx + rx + 2))
        yy, xx = np.mgrid[y0:y1, x0:x1]
        mask = ((yy - (my + drop // 2)) / ry) ** 2 + \
               ((xx - mx) / rx) ** 2 <= 1.0
        roi = fr[y0:y1, x0:x1]
        roi[mask] = roi[mask] * (1 - 0.75 * op) + \
            np.array([40, 18, 18]) * 0.75 * op
        fr[y0:y1, x0:x1] = roi
        # head micro-motion (both classes; not a cue)
        dx = int(round(1.2 * np.sin(2 * np.pi * i / FPS * 0.35 + phase)))
        dy = int(round(1.0 * np.sin(2 * np.pi * i / FPS * 0.23 + phase * 2)))
        fr = np.roll(np.roll(fr, dy, axis=0), dx, axis=1)
        frames.append(np.clip(fr, 0, 255).astype(np.uint8))
    return frames


def degrade(frames, audio, rng):
    """Per-clip JPEG recompression + noise; audio lowpass/quantise."""
    import io
    q = int(rng.choice([55, 70, 85, 92]))
    out = []
    for fr in frames:
        buf = io.BytesIO()
        Image.fromarray(fr).save(buf, "JPEG", quality=q)
        buf.seek(0)
        g = np.asarray(Image.open(buf).convert("L")).astype(np.float32)
        g += rng.normal(0, 1.2, fr.shape[:2]).astype(np.float32)
        out.append(np.clip(g, 0, 255).astype(np.uint8))
    if rng.random() < 0.5:  # codec-like audio degradation
        k = np.ones(5) / 5
        audio = np.convolve(audio, k, mode="same")
        audio = np.round(audio * 400) / 400
    return out, audio


# ---------------------------------------------------------------- dataset
def load_identities():
    rows = list(csv.DictReader(
        open(ROOT / "samples/face_sample/manifest.csv")))
    seen, ids = set(), []
    for r in rows:
        if r["stratum"] == "frll_real" and "neutral" in r["original_path"] \
                and r["identity"] not in seen:
            seen.add(r["identity"])
            path = ROOT / "samples/face_sample" / r["path"]
            if path.is_file():
                img = np.asarray(Image.open(path).convert("RGB"))
            else:
                # Sample JPEGs ship base64-encoded so they survive
                # text-only repository pushes (CI has no images/ dir).
                bundle = json.loads(
                    (ROOT / "samples/face_sample/sample_images.json")
                    .read_text(encoding="utf-8"))["images"]
                entry = bundle[r["path"]]
                data = base64.b64decode(entry["base64"])
                if hashlib.sha256(data).hexdigest() != entry.get("sha256"):
                    raise ValueError(
                        f"sample image checksum mismatch: {r['path']}")
                img = np.asarray(
                    Image.open(io.BytesIO(data)).convert("RGB"))
            ids.append((r["identity"], img))
    return ids  # 12 identities


def build_clips():  # generator: one clip in memory at a time
    rng_master = np.random.default_rng(SEED)
    identities = load_identities()
    for k, (ident, face) in enumerate(identities):
        split = "dev" if k < len(identities) // 2 else "test"
        f0 = float(rng_master.uniform(95, 215))
        for utt in range(2):
            rng = np.random.default_rng(rng_master.integers(1 << 31))
            audio, openness = synth_utterance(rng, f0)
            audio_b, openness_b = synth_utterance(
                np.random.default_rng(rng.integers(1 << 31)), f0)
            other_face_audio, _ = synth_utterance(
                np.random.default_rng(rng.integers(1 << 31)),
                float(rng_master.uniform(95, 215)))
            smooth_b = np.convolve(openness_b, np.ones(9) / 9, mode="same") * 0.55
            # harder, realistic variants: natural AV offset on genuine
            # clips; time-warped dub (same voice/rhythm, locally
            # misaligned); fake mouth partially following the real one
            # with lag + freeze artefacts.
            real_audio = shift_audio(audio, SR, float(rng.uniform(-0.05, 0.05)))
            warped = warp_audio(audio, rng)
            lag = int(0.12 * FPS)
            fake_openness = 0.45 * smooth_b + 0.35 * np.concatenate(
                [np.zeros(lag), openness])[:len(openness)]
            fake_openness = fake_openness + rng.normal(
                0, 0.03, len(openness))
            for _ in range(3):  # mouth freeze artefacts
                s0 = int(rng.integers(10, len(openness) - 12))
                fake_openness[s0:s0 + int(rng.integers(4, 10))] = \
                    fake_openness[s0]
            fake_openness = np.clip(fake_openness, 0, 1)
            fams = [
                ("real", 0, real_audio, openness, None),
                ("fake_audio_real_video", 1, warped if utt else audio_b, openness, None),
                ("real_audio_fake_mouth", 1, audio, fake_openness, None),
                ("both_fake", 1, audio_b, fake_openness, None),
                ("lip_sync_shift", 1,
                 shift_audio(audio, SR, SHIFTS[(k + utt) % len(SHIFTS)]),
                 openness, SHIFTS[(k + utt) % len(SHIFTS)]),
                ("voice_conversion_like", 1,
                 voice_convert(audio, rng), openness, None),
                ("cross_identity_dub", 1, other_face_audio, openness, None),
            ]
            for fam, label, aud, opn, shift in fams:
                r2 = np.random.default_rng(rng.integers(1 << 31))
                frames = animate(face, opn, r2)
                aud = aud.copy()
                lead = 0.8 if r2.random() < 0.5 else 0.0  # both classes
                if lead:
                    aud = np.concatenate([np.zeros(int(lead * SR)), aud])
                    pad = [frames[0]] * int(lead * FPS)
                    frames = pad + frames
                grays, aud = degrade(frames, aud, r2)
                yield {
                    "clip_id": f"{ident}_u{utt}_{fam}",
                    "identity": ident, "split": split, "family": fam,
                    "label": label, "applied_shift_s": shift,
                    "leading_silence_s": lead,
                    "audio": aud, "grays": grays,
                    "sha256": hashlib.sha256(
                        np.round(aud, 4).tobytes()).hexdigest()[:16],
                }


# ---------------------------------------------------------------- metrics
def auc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    return sum(1.0 if p > n else 0.5 if p == n else 0.0
               for p in pos for n in neg) / (len(pos) * len(neg))


def eer(scores, labels):
    best = None
    for th in sorted(set(scores)):
        tpr = np.mean([s >= th for s, y in zip(scores, labels) if y == 1])
        fpr = np.mean([s >= th for s, y in zip(scores, labels) if y == 0])
        if best is None or abs(tpr - (1 - fpr)) < best[0]:
            best = (abs(tpr - (1 - fpr)), (fpr + 1 - tpr) / 2)
    return None if best is None else round(float(best[1]), 4)


def evaluate_clip(c):
    motion = np.concatenate([[0.0], mouth_motion_series(
        [g.astype(np.float64) for g in c["grays"]])])
    out = {}
    for channel, fn, cal in (
            ("v2", analyze_series_v2, load_av_calibration_v2()),
            ("v1", analyze_series, load_av_calibration())):
        r = fn(c["audio"], SR, motion, fps=FPS, calibration=cal)
        out[channel] = {**{k: c[k] for k in
                           ("clip_id", "identity", "split", "family",
                            "label", "applied_shift_s",
                            "leading_silence_s", "sha256")},
                        "score": r["score"],
                        "verdict": r["evidence"]["verdict"],
                        "offset_s": r["evidence"]["offset_s"]}
    return out


def summarise(rows, split=None):
    rows = [r for r in rows if split is None or r["split"] == split]
    decided = [r for r in rows if r["score"] is not None]
    sync_rows = [r for r in decided
                 if r["family"] != "voice_conversion_like"]
    out = {
        "n": len(rows), "n_decided": len(decided),
        "inconclusive_rate": round(1 - len(decided) / max(1, len(rows)), 4),
        "auc_decided_all_families": _r(auc(
            [r["score"] for r in decided], [r["label"] for r in decided])),
        "auc_decided_sync_families": _r(auc(
            [r["score"] for r in sync_rows], [r["label"] for r in sync_rows])),
        "eer_sync_families": eer([r["score"] for r in sync_rows],
                                 [r["label"] for r in sync_rows]),
        "auc_inconclusive_as_half": _r(auc(
            [0.5 if r["score"] is None else r["score"] for r in rows
             if r["family"] != "voice_conversion_like"],
            [r["label"] for r in rows
             if r["family"] != "voice_conversion_like"])),
    }
    fams = {}
    for fam in sorted({r["family"] for r in rows}):
        fr = [r for r in rows if r["family"] == fam]
        fd = [r for r in fr if r["score"] is not None]
        fams[fam] = {
            "n": len(fr),
            "detection_rate@0.5": _r(np.mean(
                [r["score"] > 0.5 for r in fd])) if fd else None,
            "inconclusive_rate": round(1 - len(fd) / len(fr), 4),
            "mean_score": _r(np.mean([r["score"] for r in fd])) if fd else None,
        }
    out["per_family"] = fams
    shifts = [r for r in rows if r["family"] == "lip_sync_shift"
              and r["score"] is not None]
    if shifts:
        out["shift_offset_mae_s"] = _r(np.mean(
            [abs(r["offset_s"] - r["applied_shift_s"]) for r in shifts]))
    lead = [r for r in decided if r["leading_silence_s"] > 0
            and r["family"] != "voice_conversion_like"]
    out["auc_leading_silence_subset"] = _r(auc(
        [r["score"] for r in lead], [r["label"] for r in lead]))
    return out


def _r(x):
    return None if x is None else round(float(x), 4)


def save_samples(clips, outdir):
    import subprocess
    import tempfile
    import wave
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    wanted = ["real", "fake_audio_real_video", "real_audio_fake_mouth",
              "lip_sync_shift", "voice_conversion_like"]
    for fam in wanted:
        c = next(x for x in clips if x["family"] == fam
                 and x["split"] == "test")
        with tempfile.TemporaryDirectory() as td:
            for i, g in enumerate(c["grays"]):
                Image.fromarray(np.clip(g, 0, 255).astype(np.uint8)) \
                    .save(f"{td}/{i:04d}.png")
            with wave.open(f"{td}/a.wav", "wb") as wf:
                wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR)
                wf.writeframes((np.clip(c["audio"], -1, 1) * 32767)
                               .astype(np.int16).tobytes())
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-framerate", "25",
                 "-i", f"{td}/%04d.png", "-i", f"{td}/a.wav",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                 "-shortest", str(outdir / f"av_testset_{fam}.mp4")],
                check=True)
    return sorted(str(p) for p in outdir.glob("*.mp4"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default=None)
    args = ap.parse_args()
    rows = {"v2": [], "v1": []}
    sample_clips = []
    n_clips = 0
    for c in build_clips():
        n_clips += 1
        if n_clips % 24 == 0:
            print("clips", n_clips, flush=True)
        got = evaluate_clip(c)
        for ch in rows:
            rows[ch].append(got[ch])
        if c["split"] == "test" and c["family"] in (
                "real", "fake_audio_real_video", "real_audio_fake_mouth",
                "lip_sync_shift", "voice_conversion_like") and \
                c["family"] not in {s["family"] for s in sample_clips}:
            sample_clips.append(c)
    results = {
        "dataset": "OpenDeepfake-Forensics own AV test set v1 (2027-01-02)",
        "kind": "OWN SYNTHETIC TEST SET -- not an external benchmark, "
                "not real-speech deepfake accuracy",
        "identities": 12, "identity_split": "6 dev / 6 test, disjoint",
        "clips": n_clips, "fps": FPS, "duration_s": DUR_S,
        "seed": SEED,
        "source_faces": "bundled FRLL sample (CC-BY-4.0), see "
                        "samples/face_sample/ATTRIBUTION.md",
        "channel_frozen": "shipped calibration, nothing tuned on this set",
        "silence_guard": "0.8s leading silence on ~half of BOTH classes; "
                         "channel silence-trims both streams identically",
    }
    for channel in ("v2", "v1"):
        results[f"channel_{channel}"] = {
            "all": summarise(rows[channel]),
            "dev": summarise(rows[channel], "dev"),
            "test": summarise(rows[channel], "test")}
    with open(ROOT / "benchmarks/av_testset_manifest.csv", "w",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows["v2"][0].keys()))
        w.writeheader(); w.writerows(rows["v2"])
    if args.samples:
        results["sample_clips"] = save_samples(sample_clips, args.samples)
    out = ROOT / "benchmarks/av_testset_results.json"
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
