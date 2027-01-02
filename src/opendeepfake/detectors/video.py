"""Video forensics: frame sampling (ffmpeg, OpenCV fallback when
ffmpeg is absent), per-frame image forensics including the trained
face model, pooled face-logit aggregation, temporal flicker/motion
inconsistency, timeline mapping.

Frames are extracted as PNG at native resolution capped at 960 px
wide (previously 640 px JPEG, which destroyed the noise/ELA evidence
the face model uses). When no frame yields a scored face the module
falls back to the previous heuristic aggregation at lower
confidence and says so; it never reports an authentic verdict from
missing face evidence.
"""
from __future__ import annotations
import json, math, os, shutil, subprocess, tempfile
from pathlib import Path
from ..common import ModuleResult, clamp, sigmoid
from ..security import MAX_VIDEO_SECONDS
from .image import analyze_image

METHOD = "frame+face-pool+video-head-v4"
_CAL_CACHE = {}


def load_video_calibration():
    """Dev-fitted video calibration (checkpoints/video_calibration.json).

    Fitted by scripts/calibrate_video.py on dev-identity simulated
    video, disjoint from the bundled held-out sample. Returns None
    (uncalibrated pooling) when absent/disabled/invalid — never
    fabricates a calibration.
    """
    env = os.environ.get("ODF_VIDEO_CALIBRATION")
    if env == "off":
        return None
    here = Path(__file__).resolve()
    candidates = [Path(env)] if env else [
        here.parents[3] / "checkpoints" / "video_calibration.json",
        Path.cwd() / "checkpoints" / "video_calibration.json"]
    for c in candidates:
        if c.is_file():
            key = (str(c), c.stat().st_mtime_ns)
            if key not in _CAL_CACHE:
                try:
                    cal = json.loads(c.read_text())
                    assert cal["pooling"] in POOL_METHODS
                    float(cal["platt_a"]); float(cal["platt_b"])
                except Exception:
                    return None
                _CAL_CACHE.clear(); _CAL_CACHE[key] = cal
            return _CAL_CACHE[key]
    return None


def probe(path):
    if shutil.which("ffprobe"):
        r = subprocess.run(["ffprobe", "-v", "error", "-show_format", "-show_streams",
                            "-of", "json", str(path)], capture_output=True, text=True, timeout=60)
        if r.returncode != 0:
            raise RuntimeError(f"ffprobe failed: {r.stderr[:300]}")
        return json.loads(r.stdout)
    # OpenCV fallback (e.g. Windows laptop without ffmpeg): duration
    # and stream facts from the container header only.
    try:
        import cv2
    except Exception as e:
        raise RuntimeError(
            "ffmpeg/ffprobe not found and opencv-python is not installed; "
            "install ffmpeg or the ml extra to analyse video") from e
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise RuntimeError("video could not be opened with OpenCV")
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        duration = frames / fps if fps > 0 else 0
        return {"format": {"duration": duration},
                "streams": [{"codec_type": "video", "codec_name": "opencv",
                             "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                             "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}],
                "probe_backend": "opencv"}
    finally:
        cap.release()


def _extract_frames_cv2(path, outdir, fps=1.0, max_frames=120):
    import cv2
    cap = cv2.VideoCapture(str(path))
    out = []
    try:
        if not cap.isOpened():
            raise RuntimeError("video could not be opened with OpenCV")
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, int(round(src_fps / max(fps, 0.01))))
        idx = 0
        while len(out) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                h, w = frame.shape[:2]
                if w > 960:
                    frame = cv2.resize(frame, (960, int(h * 960 / w)))
                fp = Path(outdir) / f"frame_{len(out):05d}.png"
                if not cv2.imwrite(str(fp), frame):
                    raise RuntimeError("OpenCV frame write failed")
                out.append(fp)
            idx += 1
    finally:
        cap.release()
    return out


def extract_frames(path, outdir, fps=1.0, max_frames=120):
    """Sample frames as PNG, native resolution capped at 960 px wide."""
    if not shutil.which("ffmpeg"):
        return _extract_frames_cv2(path, outdir, fps=fps, max_frames=max_frames)
    pattern = str(Path(outdir) / "frame_%05d.png")
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path),
                        "-vf", f"fps={fps},scale='min(960,iw)':-2",
                        "-frames:v", str(max_frames), pattern],
                       capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg frame extraction failed: {r.stderr[:300]}")
    return sorted(Path(outdir).glob("frame_*.png"))


def _logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


POOL_METHODS = ("shipped_trimmed_logit", "mean_prob", "median", "q75",
                "trimmed_mean_prob")


def pool_face_scores(face_scores, method="shipped_trimmed_logit"):
    """Pool per-frame calibrated face scores.

    Default trimmed-mean logit pooling: trimming (10% each tail when
    >=10 frames) keeps one bad frame (scene cut, occlusion) from
    dominating. Other methods exist for the dev-fitted video
    calibration (scripts/calibrate_video.py) to select among.
    """
    if not face_scores:
        return None
    s = sorted(face_scores)
    if method == "mean_prob":
        return sum(s) / len(s)
    if method == "median":
        n = len(s)
        return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2
    if method == "q75":
        return s[min(len(s) - 1, int(round(0.75 * (len(s) - 1))))]
    if method == "trimmed_mean_prob":
        t = s[1:-1] if len(s) > 2 else s
        return sum(t) / len(t)
    logits = sorted(_logit(v) for v in face_scores)
    if len(logits) >= 10:
        k = int(len(logits) * 0.1)
        logits = logits[k:len(logits) - k] or logits
    return sigmoid(sum(logits) / len(logits))


def analyze_video(path, fps=1.0, max_frames=120) -> ModuleResult:
    try:
        meta = probe(path)
        duration = float(meta.get("format", {}).get("duration", 0) or 0)
        if duration > MAX_VIDEO_SECONDS:
            return ModuleResult("video", False, None, 0.0,
                {"duration_s": duration}, [f"video exceeds {MAX_VIDEO_SECONDS}s limit"], METHOD)
        streams = [{"codec_type": s.get("codec_type"), "codec_name": s.get("codec_name"),
                    "width": s.get("width"), "height": s.get("height")} for s in meta.get("streams", [])]
        has_audio = any(s["codec_type"] == "audio" for s in streams)
        with tempfile.TemporaryDirectory(prefix="odf-") as td:
            frames = extract_frames(path, td, fps=fps, max_frames=max_frames)
            if not frames:
                raise RuntimeError("no frames decoded")
            per_frame, grays, head_frames, head_bw_fracs = [], [], [], []
            import numpy as np
            from PIL import Image
            from ..video_head import (clip_feature_vector, frame_head_features,
                                      load_head_checkpoint, predict_head)
            head_ck = load_head_checkpoint()
            for i, fp in enumerate(frames):
                face_override = None
                if head_ck is not None:
                    rgb = np.asarray(Image.open(fp).convert("RGB")).astype(float)
                    hf = frame_head_features(rgb)
                    if hf is not None:
                        head_frames.append(hf)
                        box = hf["face_result"]["box"]
                        head_bw_fracs.append((box[2] - box[0]) / max(rgb.shape[1], 1))
                        face_override = hf["face_result"]
                res = analyze_image(fp, face_override=face_override)
                face = res.evidence.get("face_model") or {}
                per_frame.append({
                    "t_s": round(i / fps, 2),
                    "score": round(res.score, 4) if res.score is not None else None,
                    "quality": res.evidence.get("quality"),
                    "face_found": bool(face.get("face_found")),
                    "face_score": (round(face["score"], 4)
                                   if face.get("score") is not None else None),
                    "eye_verified": bool(face.get("eye_verified")),
                    "dsp_heuristic_score": res.evidence.get("dsp_heuristic_score"),
                })
                grays.append(np.asarray(Image.open(fp).convert("L").resize((64, 64))).astype("float64"))
            diffs = [float(np.abs(grays[i+1] - grays[i]).mean()) for i in range(len(grays) - 1)]
            # Flicker: alternating large/small diffs = temporal inconsistency.
            flicker = 0.0
            if len(diffs) > 2:
                d = np.array(diffs)
                flicker = float(np.abs(np.diff(d)).mean() / (d.mean() + 1e-9))
            scores = [f["score"] for f in per_frame if f["score"] is not None]
            frame_mean = sum(scores) / len(scores)
            frame_max = max(scores)
            temporal_term = clamp((flicker - 0.8) / 1.5)
            face_scores = [f["face_score"] for f in per_frame
                           if f["face_score"] is not None]
            calibration = load_video_calibration()
            pool_method = calibration["pooling"] if calibration else "shipped_trimmed_logit"
            pooled_face = pool_face_scores(face_scores, pool_method)
            pooled_raw = pooled_face
            if calibration and pooled_face is not None:
                pooled_face = sigmoid(calibration["platt_a"] * _logit(pooled_face)
                                      + calibration["platt_b"])
            face_coverage = len(face_scores) / len(per_frame)
            # Video head (self-generated-manipulation training, dev
            # selected) fused with pooled face logit; absent checkpoint
            # keeps the previous calibrated pooling exactly.
            head_score = None
            core_z = None
            head_route = "FFPP_BLEND"
            if head_ck is not None and len(head_frames) >= 3:
                vec = clip_feature_vector(head_frames, face_coverage, flicker)
                if vec is not None:
                    # Domain routing: tight face chips (face filling the
                    # frame) use the simulation-trained member alone,
                    # whose calibration was fitted there; faces in a
                    # scene use the FF++ blend. Measured 2026-12-30:
                    # blend on tight chips collapses simulation AUC.
                    mean_bw = (sum(head_bw_fracs) / len(head_bw_fracs)
                               if head_bw_fracs else 0.0)
                    # Always compute the blend core z: the optional
                    # ensemble consumes it for every video, tight
                    # chips included (the cached-embedding
                    # reconstruction scored tight-chip identities
                    # through the ensemble). The simulation member
                    # alone remains the core-only tight-chip route
                    # when no ensemble member is installed.
                    head_score, core_z = predict_head(head_ck, vec)
                    if mean_bw >= 0.28 and head_ck.get("ensemble"):
                        sim_score, _z = predict_head(
                            head_ck["ensemble"][1]["head"], vec)
                        head_score = sim_score
                        head_route = "SIM_TIGHT_CHIP"
            # Optional members (operator-installed weights +
            # onnxruntime): dev-calibrated fusion only when present;
            # absent members leave the core score exactly unchanged.
            # Tight chips reach the ensemble (core z from the blend);
            # only the DINOv2/CF fallback fusions, calibrated on
            # scene faces, are skipped for them. DINOv2-Large (Apache-2.0, our ridge
            # head) takes precedence when installed -- its fusion was
            # calibrated core+DINOv2, not core+CF+DINOv2 -- otherwise
            # the CommunityForensics member (MIT) is used.
            cf_logit = None
            cf_fused = None
            dino_score = None
            dino_fused = None
            ensemble_fused = None
            mouth_applied = False
            if head_score is not None:
                crops = [f["crop256"] for f in head_frames
                         if f.get("crop256") is not None]
                # Dev protocol: 2 crops at seconds 0 and 6 of the
                # sampled frames (every third sampled frame).
                proto_crops = crops[::3] if len(crops) > 2 else crops
                # Multi-model ensemble takes precedence when every
                # member is installed (dev AUC 0.904, untouched
                # benchmark AUC 0.907); otherwise fall through to the
                # previous DINOv2 / CommunityForensics fusions.
                try:
                    from ..community_forensics import cf_mean_logit
                    from ..ensemble_member import ensemble_score_detailed
                    rows = np.stack([
                        np.concatenate([f["vector310"], f["boundary"],
                                        [f["face_score"], f["mlp_score"],
                                         f["member_std"]]])
                        for f in head_frames[::3][:4]])
                    feat_vec = np.concatenate(
                        [rows.mean(0), rows.std(0), rows.max(0)])
                    ensemble_fused, ens_info = ensemble_score_detailed(
                        proto_crops, core_z, feat_vec,
                        cf_mean_logit(proto_crops), video_path=path)
                    mouth_applied = (
                        ens_info.get("mouth_temporal") == "APPLIED")
                except Exception:
                    ensemble_fused = None
                try:
                    from ..dinov2_member import (dinov2_head_score,
                                                 fuse_dinov2)
                    dino_score = dinov2_head_score(proto_crops)
                    if dino_score is not None:
                        dino_fused = fuse_dinov2(head_score, dino_score)
                except Exception:
                    dino_score = None
                    dino_fused = None
                if dino_fused is None:
                    try:
                        from ..community_forensics import (cf_max_logit,
                                                           fuse_cf)
                        cf_logit = cf_max_logit(proto_crops)
                        if cf_logit is not None:
                            cf_fused = fuse_cf(head_score, cf_logit)
                    except Exception:
                        cf_logit = None
                        cf_fused = None
            if ensemble_fused is not None:
                head_score = ensemble_fused
                base_route = ("SIM_TIGHT_CHIP" if head_route == "SIM_TIGHT_CHIP"
                              else "FFPP_BLEND")
                head_route = (base_route + "+ENSEMBLE+MOUTH_TEMPORAL"
                              if mouth_applied else base_route + "+ENSEMBLE")
            elif head_route == "SIM_TIGHT_CHIP":
                pass  # core-only / no-ensemble tight chip: simulation member
            elif dino_fused is not None:
                head_score = dino_fused
                head_route = "FFPP_BLEND+DINOV2"
            elif cf_fused is not None:
                head_score = cf_fused
                head_route = "FFPP_BLEND+COMMUNITYFORENSICS"
            if head_score is not None:
                score = clamp(head_score + 0.10 * temporal_term * (1 - head_score))
                evidence_kind = "trained_model"
                operational = True
                conf = clamp((0.40 + 0.45 * clamp(len(frames) / 30.0))
                             * (0.55 + 0.45 * face_coverage))
                limitations = [
                    "Video head trained on a bounded FaceForensics++ c23 "
                    "subset (144 train pairs, YuNet localisation), "
                    "selected/calibrated on val pairs; untouched "
                    "200-video benchmark AUC 0.655 core, 0.773 with the "
                    "optional DINOv2-Large member when installed (0.703 "
                    "with CommunityForensics instead), 0.907 with the "
                    "optional multi-model ensemble (CLIP+DINOv2+"
                    "CommunityForensics+core) when every member is "
                    "installed; mouth-temporal members (dense mouth "
                    "extraction, shipped text checkpoint) add in "
                    "z-space when OpenCV/YuNet/CLIP are present and "
                    "are absent otherwise (reconstruction benchmark "
                    "AUC 0.9047 -> 0.9470, NeuralTextures 0.759 -> "
                    "0.899). Not Celeb-DF proof. Evidence, not proof.",
                    "Frame sampling may miss brief manipulations between samples.",
                    "Scene cuts and camera motion raise temporal flicker legitimately."]
            elif pooled_face is not None and (len(face_scores) >= 3 or face_coverage >= 0.5):
                # Flicker only raises the pooled face score; it must not
                # drag a suspicious face below threshold when absent.
                score = clamp(pooled_face + 0.10 * temporal_term * (1 - pooled_face))
                evidence_kind = "trained_model"
                operational = True
                conf = clamp((0.40 + 0.45 * clamp(len(frames) / 30.0))
                             * (0.55 + 0.45 * face_coverage))
                limitations = [
                    "Per-frame trained face model pooled over sampled frames; "
                    "trained on openly licensed still faces, not benchmarked on "
                    "FaceForensics++/Celeb-DF face-swap video. Evidence, not proof.",
                    "Frame sampling may miss brief manipulations between samples.",
                    "Scene cuts and camera motion raise temporal flicker legitimately."]
            else:
                score = clamp(0.55 * frame_mean + 0.30 * frame_max
                              + 0.35 * temporal_term)
                # No scored face: shrink toward INCONCLUSIVE, never authentic.
                score = 0.5 + 0.7 * (score - 0.5)
                evidence_kind = "diagnostic_signal"
                operational = False
                conf = clamp(0.35 + 0.55 * clamp(len(frames) / 30.0)) * 0.6
                limitations = [
                    "No frame yielded a scored face (localisation gate or "
                    "checkpoint): heuristic aggregation only, score shrunk "
                    "toward INCONCLUSIVE; not an authentic verdict.",
                    "Frame sampling may miss brief manipulations between samples.",
                    "Scene cuts and camera motion raise temporal flicker legitimately."]
            suspicious = [f for f in per_frame if (f["score"] or 0) >= 0.65]
            intervals = []
            for f in suspicious:
                if intervals and f["t_s"] - intervals[-1]["end_s"] <= 2.0 / fps:
                    intervals[-1]["end_s"] = f["t_s"]
                else:
                    intervals.append({"start_s": f["t_s"], "end_s": f["t_s"]})
            evidence = {"duration_s": round(duration, 3), "streams": streams,
                        "has_audio": has_audio, "sampled_fps": fps,
                        "frames_analyzed": len(frames), "per_frame": per_frame,
                        "frame_score_mean": round(frame_mean, 4),
                        "frame_score_max": round(frame_max, 4),
                        "face_frames_scored": len(face_scores),
                        "face_coverage": round(face_coverage, 4),
                        "pooled_face_score": (round(pooled_face, 4)
                                              if pooled_face is not None else None),
                        "pooled_face_score_raw": (round(pooled_raw, 4)
                                                  if pooled_raw is not None else None),
                        "video_calibration": ("DEV_SIMULATION_FITTED" if calibration
                                              else "UNCALIBRATED"),
                        "video_head": (head_route if head_score is not None
                                       else "NOT_APPLIED"),
                        "video_head_score": (round(head_score, 4)
                                             if head_score is not None else None),
                        "communityforensics": (
                            "APPLIED" if cf_fused is not None else "ABSENT"),
                        "communityforensics_max_logit": (
                            round(cf_logit, 4) if cf_logit is not None
                            else None),
                        "dinov2": (
                            "APPLIED" if dino_fused is not None
                            else "ABSENT"),
                        "dinov2_head_score": (
                            round(dino_score, 4) if dino_score is not None
                            else None),
                        "video_ensemble": (
                            "APPLIED" if ensemble_fused is not None
                            else "ABSENT"),
                        "mouth_temporal": (
                            "APPLIED" if mouth_applied else "ABSENT"),
                        "pooling": pool_method,
                        "temporal_flicker": round(flicker, 4),
                        "suspicious_frames": suspicious,
                        "suspicious_intervals": intervals}
            return ModuleResult("video", True, score, conf, evidence,
                limitations, METHOD,
                evidence_kind=evidence_kind, operational_classifier=operational)
    except Exception as e:
        return ModuleResult("video", False, None, 0.0, {"error": str(e)},
                            ["video could not be decoded"], METHOD)
