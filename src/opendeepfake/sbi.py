#!/usr/bin/env python3
"""Self-Blended Images (SBI) pseudo-fake generator -- own implementation.

Written from the *idea* described in the SBI paper (Shiohara & Yamasaki,
"Detecting Deepfakes with Self-Blended Images", CVPR 2022). No code or
weights from the (research-only) SBI repository were used or copied;
this is an independent, landmark-free approximation:

  * one real face image is split into two branches, "source" and "target",
    each transformed differently (the source more strongly):
      - geometric: small scale / translation / rotation of the source
        about the face centre (landmark-shift analogue),
      - colour: per-channel gain, gamma, saturation, brightness/contrast,
      - frequency: blur / sharpen / downscale-upscale / JPEG on a branch;
  * a soft, randomly deformed elliptical mask over the inner face
    (convex-hull-of-landmarks analogue) blends source inside the mask
    over target outside it, creating the blending-boundary, colour and
    frequency inconsistencies that face-swap pipelines leave behind;
  * optional mild global post-processing (JPEG / resize) is applied to
    the composite, as in the paper, so the boundary is not trivially
    a compression artefact.  Matching global-augmentation controls for
    real images already exist in scripts/train_face_open.py.

The generator is deterministic given (image, box, seed).  It returns the
composite, the soft mask (usable later as free supervision for a
blending-boundary heatmap head) and a parameter dict for provenance.

Licence note: output images are derivatives of the source photo and
inherit its licence (FRLL / FairFace CC BY 4.0, FFHQ-CC per-photo
CC-BY/PDM/CC0 -- see data/face_open/LICENCE.md).
They are synthetic training examples, never a benchmark of real
deepfakes, and must never be presented as one.

Training-only utility: inference code does not use this module. It is
wired into ``scripts/train_face_open.py`` behind an opt-in flag
(``--sbi-per-real``, default 0 = off, train-split gate-passing real
faces only). The 2026-12-30 experiment with this generator did NOT
pass its predeclared keep rule (sealed-eval synthetic AUC -0.024,
own-local AUC essentially flat), so the shipped face checkpoint does
not use SBI augmentation; see docs/competition/FACE_EXPERIMENT_LOG.md.
"""
from __future__ import annotations

import io
import math

import numpy as np
from PIL import Image, ImageFilter


def _jpeg(rgb: np.ndarray, quality: int) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(np.clip(rgb, 0, 255).astype("uint8")).save(
        buf, "JPEG", quality=int(quality))
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB")).astype(float)


def _affine(rgb: np.ndarray, centre, scale: float, angle_deg: float,
            shift) -> np.ndarray:
    """Warp image content: scale/rotate about centre, then translate.

    PIL's AFFINE transform needs the inverse (output -> input) mapping:
        p_in = centre + R(-angle)/scale @ (p_out - centre - shift)
    """
    h, w = rgb.shape[:2]
    cx, cy = centre
    th = math.radians(angle_deg)
    cos_t, sin_t = math.cos(th) / scale, math.sin(th) / scale
    # R(-th)/scale = [[cos, sin], [-sin, cos]] / scale
    a, b = cos_t, sin_t
    d, e = -sin_t, cos_t
    # p_in = M @ p_out + (centre - M @ (centre + shift))
    mx = a * (cx + shift[0]) + b * (cy + shift[1])
    my = d * (cx + shift[0]) + e * (cy + shift[1])
    im = Image.fromarray(np.clip(rgb, 0, 255).astype("uint8"))
    out = im.transform((w, h), Image.AFFINE, (a, b, cx - mx, d, e, cy - my),
                       resample=Image.BILINEAR)
    return np.asarray(out).astype(float)


def _colour(rgb: np.ndarray, rng: np.random.Generator,
            strength: float) -> np.ndarray:
    """Per-channel gain + gamma + saturation jitter, scaled by strength."""
    gains = 1.0 + rng.uniform(-1, 1, 3) * 0.07 * strength
    gamma = 1.0 + rng.uniform(-1, 1) * 0.08 * strength
    sat = 1.0 + rng.uniform(-1, 1) * 0.12 * strength
    bright = rng.uniform(-1, 1) * 6.0 * strength
    out = np.clip(rgb / 255.0, 0, 1) ** gamma * 255.0
    out = out * gains + bright
    grey = out @ [0.299, 0.587, 0.114]
    out = grey[..., None] + (out - grey[..., None]) * sat
    return np.clip(out, 0, 255)


def _frequency(rgb: np.ndarray, rng: np.random.Generator,
               strength: float) -> tuple[np.ndarray, str]:
    """One frequency-domain branch transform (blur/sharpen/resize/JPEG)."""
    kind = rng.choice(["blur", "sharpen", "resize", "jpeg", "none"],
                      p=[0.26, 0.20, 0.22, 0.22, 0.10])
    im = Image.fromarray(np.clip(rgb, 0, 255).astype("uint8"))
    if kind == "blur":
        radius = float(rng.uniform(0.6, 1.7) * strength)
        return np.asarray(im.filter(ImageFilter.GaussianBlur(radius))).astype(float), f"blur{radius:.2f}"
    if kind == "sharpen":
        percent = int(rng.integers(110, 220) * strength)
        return np.asarray(im.filter(ImageFilter.UnsharpMask(
            radius=2, percent=percent, threshold=2))).astype(float), f"sharpen{percent}"
    if kind == "resize":
        f = float(1.0 - rng.uniform(0.15, 0.45) * strength)
        small = im.resize((max(32, int(im.width * f)),
                           max(32, int(im.height * f))), Image.BILINEAR)
        return np.asarray(small.resize(im.size, Image.BILINEAR)).astype(float), f"resize{f:.2f}"
    if kind == "jpeg":
        q = int(rng.integers(52, 88))
        return _jpeg(rgb, q), f"jpeg{q}"
    return rgb.copy(), "none"


def _soft_mask(shape, box, rng: np.random.Generator):
    """Deformed soft ellipse over the inner face. Returns (alpha HxWx1, params)."""
    h, w = shape[:2]
    x0, y0, x1, y1 = box
    bw, bh = max(x1 - x0, 8), max(y1 - y0, 8)
    cx = (x0 + x1) / 2 + rng.uniform(-0.05, 0.05) * bw
    cy = (y0 + y1) / 2 + rng.uniform(-0.05, 0.05) * bh
    partial = bool(rng.random() < 0.20)
    size_f = rng.uniform(0.68, 0.86) if partial else rng.uniform(0.90, 1.08)
    rx = rng.uniform(0.36, 0.48) * bw * size_f
    ry = rng.uniform(0.38, 0.50) * bh * size_f
    rot = math.radians(float(rng.uniform(-14, 14)))
    feather = float(rng.uniform(0.06, 0.22))
    # Angular boundary deformation (mask-deformation analogue).
    harmonics = [(k, float(rng.uniform(-0.035, 0.035)),
                  float(rng.uniform(0, 2 * math.pi))) for k in (2, 3, 5)]
    yy, xx = np.mgrid[0:h, 0:w]
    dx, dy = xx - cx, yy - cy
    ex = (dx * math.cos(rot) + dy * math.sin(rot)) / rx
    ey = (-dx * math.sin(rot) + dy * math.cos(rot)) / ry
    rn = np.sqrt(ex ** 2 + ey ** 2)
    phi = np.arctan2(ey, ex)
    deform = np.ones_like(rn)
    for k, amp, phase in harmonics:
        deform = deform + amp * np.sin(k * phi + phase)
    rn_eff = rn / deform
    t = np.clip((1.02 - rn_eff) / feather, 0.0, 1.0)
    alpha = (t * t * (3 - 2 * t))[..., None]  # smoothstep feather
    params = {"mask_cx": float(cx), "mask_cy": float(cy),
              "mask_rx": float(rx), "mask_ry": float(ry),
              "mask_rot_deg": float(math.degrees(rot)),
              "mask_feather": feather, "mask_partial": partial}
    return alpha, params


def self_blend(rgb: np.ndarray, box, rng: np.random.Generator):
    """Create one SBI pseudo-fake from a real face image.

    rgb: float HxWx3 in 0..255 (native resolution).
    box: (x0, y0, x1, y1) localised face box in image coordinates
         (e.g. from opendeepfake.face_forensics.localise_face).
    Returns (composite float HxWx3, alpha HxWx1 soft mask, params dict).
    """
    rgb = np.asarray(rgb, dtype=float)
    x0, y0, x1, y1 = box
    bw, bh = max(x1 - x0, 8), max(y1 - y0, 8)
    centre = ((x0 + x1) / 2, (y0 + y1) / 2)

    # Target branch: mild transforms only.
    target = _colour(rgb, rng, strength=0.45)
    target, target_freq = _frequency(target, rng, strength=0.55)

    # Source branch: geometric shift (the landmark-misalignment analogue)
    # plus stronger colour / frequency transforms, so the two branches
    # disagree inside vs outside the mask exactly where a swap would.
    scale = float(rng.uniform(0.97, 1.045))
    angle = float(rng.uniform(-2.2, 2.2))
    shift = (float(rng.uniform(-0.022, 0.022) * bw),
             float(rng.uniform(-0.022, 0.022) * bh))
    source = _affine(rgb, centre, scale, angle, shift)
    source = _colour(source, rng, strength=1.0)
    source, source_freq = _frequency(source, rng, strength=1.0)
    if rng.random() < 0.35:  # second, milder frequency disagreement
        source, extra = _frequency(source, rng, strength=0.6)
        source_freq += "+" + extra

    alpha, mask_params = _soft_mask(rgb.shape, box, rng)
    out = alpha * source + (1.0 - alpha) * target

    # Global post-processing of the composite (paper-style), so the
    # signal is the *inconsistency*, not a lone compression signature.
    post = "none"
    r = rng.random()
    if r < 0.40:
        q = int(rng.integers(82, 97))
        out, post = _jpeg(out, q), f"jpeg{q}"
    elif r < 0.60:
        f = float(rng.uniform(0.70, 0.92))
        im = Image.fromarray(np.clip(out, 0, 255).astype("uint8"))
        small = im.resize((max(32, int(im.width * f)),
                           max(32, int(im.height * f))), Image.BILINEAR)
        out = np.asarray(small.resize(im.size, Image.BILINEAR)).astype(float)
        post = f"resize{f:.2f}"

    params = {"source_scale": scale, "source_angle_deg": angle,
              "source_shift_px": [shift[0], shift[1]],
              "source_freq": source_freq, "target_freq": target_freq,
              "post": post, **mask_params}
    return np.clip(out, 0, 255), alpha, params
