"""Image forensics: trained face-manipulation model (when a face is
localised and its checkpoint is present) plus documented signal
processing evidence (noise residual, ELA, FFT, JPEG blockiness,
channel correlation). The heuristic score is always reported in
evidence; when no face passes the localisation gate the heuristic
carries the module at lower confidence and the result is explicitly
not an authentic verdict. Pretrained Xception/EfficientNet/ViT
adapters require operator-supplied licensed weights and, when
ready, take precedence over the face model in service.py (operator
choice). This detector never claims a model score it did not
compute."""
from __future__ import annotations
import io, math
from ..common import ModuleResult, clamp, sigmoid

def _load(path, max_side=1024):
    from PIL import Image
    import numpy as np
    im = Image.open(path)
    im.load()
    fmt, size, mode = im.format, im.size, im.mode
    rgb = im.convert("RGB")
    if max(rgb.size) > max_side:
        rgb.thumbnail((max_side, max_side))
    return np.asarray(rgb).astype("float64"), {"format": fmt, "width": size[0], "height": size[1], "mode": mode}

def _gray(a):
    return a @ [0.299, 0.587, 0.114]

def _blur(g):
    import numpy as np
    p = np.pad(g, 1, mode="edge")
    return (p[:-2,:-2]+p[:-2,1:-1]+p[:-2,2:]+p[1:-1,:-2]+p[1:-1,1:-1]+p[1:-1,2:]+p[2:,:-2]+p[2:,1:-1]+p[2:,2:]) / 9.0

def features(path):
    import numpy as np
    a, meta = _load(path)
    g = _gray(a)
    residual = g - _blur(g)
    # Local noise variance map (16x16 blocks): spliced/generated regions
    # often break the spatial consistency of sensor/compression noise.
    h, w = g.shape
    blocks = []
    for y in range(0, h - 15, 16):
        for x in range(0, w - 15, 16):
            blocks.append(float(residual[y:y+16, x:x+16].std()))
    blocks = np.array(blocks) if blocks else np.array([0.0])
    noise_cv = float(blocks.std() / (blocks.mean() + 1e-9))
    # Error Level Analysis: recompress and measure difference distribution.
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(a.astype("uint8")).save(buf, "JPEG", quality=90)
    buf.seek(0)
    rec = np.asarray(Image.open(buf).convert("RGB")).astype("float64")
    ela = np.abs(a - rec).mean(axis=2)
    ela_cv = float(ela.std() / (ela.mean() + 1e-9))
    ela_mean = float(ela.mean())
    # FFT high-frequency energy ratio (synthetic imagery often differs).
    F = np.abs(np.fft.fftshift(np.fft.fft2(g - g.mean())))
    cy, cx = h // 2, w // 2
    r = max(4, min(h, w) // 8)
    low = F[cy-r:cy+r, cx-r:cx+r].sum()
    hf_ratio = float(1.0 - low / (F.sum() + 1e-9))
    # JPEG 8x8 blockiness.
    if w > 16 and h > 16:
        dv = np.abs(np.diff(g, axis=1))
        blockiness = float(dv[:, 7::8].mean() / (dv.mean() + 1e-9))
    else:
        blockiness = 1.0
    # Channel correlation (camera pipelines correlate channels strongly).
    chans = [a[:, :, i].ravel() for i in range(3)]
    corrs = []
    for i in range(3):
        for j in range(i + 1, 3):
            if chans[i].std() > 0 and chans[j].std() > 0:
                corrs.append(float(np.corrcoef(chans[i], chans[j])[0, 1]))
    chan_corr = float(sum(corrs) / len(corrs)) if corrs else 0.0
    # Skin-tone region heuristic (face localisation without a face model):
    R, G, B = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    skin = (R > 95) & (G > 40) & (B > 20) & (R > G) & (R > B) & ((R - G) > 15)
    skin_frac = float(skin.mean())
    face_box = None
    if skin.sum() > 200:
        ys, xs = np.where(skin)
        face_box = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        face_noise = float(residual[skin].std())
        bg_noise = float(residual[~skin].std()) if (~skin).sum() else face_noise
        face_bg_ratio = face_noise / (bg_noise + 1e-9)
    else:
        face_bg_ratio = 1.0
    sharpness = float(np.abs(np.diff(g, axis=1)).mean() + np.abs(np.diff(g, axis=0)).mean())
    quality = clamp(min(w, h) / 512.0) * clamp(sharpness / 12.0)
    return {"meta": meta, "noise_cv": noise_cv, "ela_cv": ela_cv, "ela_mean": ela_mean,
            "hf_ratio": hf_ratio, "blockiness": blockiness, "channel_correlation": chan_corr,
            "skin_fraction": skin_frac, "face_box_skin_heuristic": face_box,
            "face_bg_noise_ratio": float(face_bg_ratio), "sharpness": sharpness,
            "quality": float(quality), "_ela_map": ela, "_residual": residual}

def score_from_features(f):
    # Transparent, documented combination. Each term is bounded; weights
    # favour spatial inconsistency (splicing/generation) over global stats.
    z = -2.2
    z += 2.4 * clamp((f["noise_cv"] - 0.55) / 0.9)
    z += 1.8 * clamp((f["ela_cv"] - 0.9) / 1.2)
    z += 1.2 * clamp(abs(math.log(max(f["face_bg_noise_ratio"], 1e-6))) / 1.2)
    z += 0.9 * clamp((0.82 - f["channel_correlation"]) / 0.5)
    z += 0.7 * clamp((f["hf_ratio"] - 0.93) / 0.06)
    z += 0.6 * clamp((f["blockiness"] - 1.35) / 0.8)
    return sigmoid(z)

def analyze_image(path, heatmap_path=None, face_override=None) -> ModuleResult:
    try:
        f = features(path)
    except Exception as e:
        return ModuleResult("image", False, None, 0.0, {"error": str(e)},
                            ["image could not be decoded"], "signal-forensics-v1")
    heuristic = score_from_features(f)
    evidence = {k: (round(v, 4) if isinstance(v, float) else v)
                for k, v in f.items() if not k.startswith("_")}
    evidence["dsp_heuristic_score"] = round(heuristic, 4)
    if heatmap_path:
        from ..explainability import save_heatmap
        evidence["heatmap"] = save_heatmap(f["_ela_map"], heatmap_path)
    # Trained face model, when a face is localised and the checkpoint
    # is present. Falls back to the heuristic below; never fabricates.
    try:
        from ..face_forensics import analyze_face
        face = face_override if face_override is not None else analyze_face(path)
        evidence["face_model"] = {
            k: (round(v, 4) if isinstance(v, float) else v)
            for k, v in face.items()}
        if face.get("score") is not None:
            conf = clamp(0.45 + 0.45 * face["localisation_confidence"])
            if not face["eye_verified"]:
                conf = clamp(conf * 0.85)
            evidence["trained_model"] = {
                "name": face.get("model"),
                "face_score": round(face["score"], 4),
                "mlp_score": round(face["mlp_score"], 4),
                "logreg_score": (round(face["logreg_score"], 4)
                                 if face.get("logreg_score") is not None else None),
                "member_score_std": round(face["member_score_std"], 4),
                "dev_threshold": face.get("dev_threshold"),
                "dsp_heuristic_score": round(heuristic, 4),
            }
            return ModuleResult(
                "image", True, face["score"], conf, evidence,
                ["Trained face-manipulation model (openly licensed still-face "
                 "data: FRLL/DiM morphs/FairFace/FFHQ-CC/Syn-Vis; not trained "
                 "or benchmarked on FaceForensics++/Celeb-DF face-swap video). "
                 "See docs/competition/BENCHMARK_RESULTS.md for per-stratum "
                 "measured error. Score is evidence, not proof.",
                 "Face localisation is a skin-region cascade with eye-pair "
                 "verification, not identity recognition; profile, occluded "
                 "or very small faces may not be scored.",
                 "Compression/resizing can mimic or hide artifacts."],
                "face-open-ensemble (trained, still-face) + signal forensics",
                evidence_kind="trained_model", operational_classifier=True)
    except Exception as e:  # noqa: BLE001 - heuristic fallback, reported
        evidence["face_model_error"] = type(e).__name__
    # No scored face: heuristic evidence only, confidence lowered and
    # the score shrunk toward the inconclusive midpoint so a faceless
    # or unlocalised image is never reported as authentic on this
    # module alone. The raw heuristic stays in evidence.
    conf = clamp(0.35 + 0.5 * f["quality"]) * 0.45
    score = 0.5 + 0.6 * (heuristic - 0.5)
    evidence["face_scored"] = False
    return ModuleResult("image", True, score, conf, evidence,
        ["No face passed the localisation gate (or the face checkpoint is "
         "missing): heuristic signal forensics only, score shrunk toward "
         "INCONCLUSIVE; this is not an authentic verdict.",
         "Compression/resizing can mimic or hide artifacts.",
         "Face localisation is a skin-region heuristic, not identity recognition."],
        "signal-forensics-v1 (noise/ELA/FFT/blockiness/channel)")
