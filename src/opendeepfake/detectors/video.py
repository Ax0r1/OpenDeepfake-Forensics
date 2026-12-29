"""Video forensics: ffmpeg frame sampling (resource-aware), per-frame
image forensics, temporal flicker/motion inconsistency, timeline mapping."""
from __future__ import annotations
import json, subprocess, tempfile
from pathlib import Path
from ..common import ModuleResult, clamp
from ..security import MAX_VIDEO_SECONDS
from .image import analyze_image

def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_format", "-show_streams",
                        "-of", "json", str(path)], capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {r.stderr[:300]}")
    return json.loads(r.stdout)

def extract_frames(path, outdir, fps=1.0, max_frames=120):
    pattern = str(Path(outdir) / "frame_%05d.jpg")
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path),
                        "-vf", f"fps={fps},scale='min(640,iw)':-2",
                        "-frames:v", str(max_frames), pattern],
                       capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg frame extraction failed: {r.stderr[:300]}")
    return sorted(Path(outdir).glob("frame_*.jpg"))

def analyze_video(path, fps=1.0, max_frames=120) -> ModuleResult:
    try:
        meta = probe(path)
        duration = float(meta.get("format", {}).get("duration", 0) or 0)
        if duration > MAX_VIDEO_SECONDS:
            return ModuleResult("video", False, None, 0.0,
                {"duration_s": duration}, [f"video exceeds {MAX_VIDEO_SECONDS}s limit"], "frame+temporal-v1")
        streams = [{"codec_type": s.get("codec_type"), "codec_name": s.get("codec_name"),
                    "width": s.get("width"), "height": s.get("height")} for s in meta.get("streams", [])]
        has_audio = any(s["codec_type"] == "audio" for s in streams)
        with tempfile.TemporaryDirectory(prefix="odf-") as td:
            frames = extract_frames(path, td, fps=fps, max_frames=max_frames)
            if not frames:
                raise RuntimeError("no frames decoded")
            per_frame, grays = [], []
            import numpy as np
            from PIL import Image
            for i, fp in enumerate(frames):
                res = analyze_image(fp)
                per_frame.append({"t_s": round(i / fps, 2),
                                  "score": round(res.score, 4) if res.score is not None else None,
                                  "quality": res.evidence.get("quality")})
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
            score = clamp(0.55 * frame_mean + 0.30 * frame_max + 0.35 * temporal_term)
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
                        "temporal_flicker": round(flicker, 4),
                        "suspicious_frames": suspicious,
                        "suspicious_intervals": intervals}
            conf = clamp(0.35 + 0.55 * clamp(len(frames) / 30.0))
            return ModuleResult("video", True, score, conf, evidence,
                ["Frame sampling may miss brief manipulations between samples.",
                 "Scene cuts and camera motion raise temporal flicker legitimately."],
                "frame+temporal-v1")
    except Exception as e:
        return ModuleResult("video", False, None, 0.0, {"error": str(e)},
                            ["video could not be decoded"], "frame+temporal-v1")
