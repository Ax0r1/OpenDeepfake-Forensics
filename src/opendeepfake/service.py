"""Single analysis service used by CLI, API and dashboard alike."""
from __future__ import annotations
import platform, sys, time
from pathlib import Path
from .common import Report, VERSION, file_hash, new_id
from .security import validate_file
from .provenance import analyze_provenance
from .fusion import fuse
from .detectors.image import analyze_image
from .detectors.audio import analyze_audio
from .detectors.video import analyze_video
from .detectors.audiovisual import analyze_av

def analyze(path, fps=1.0, heatmap_dir=None) -> Report:
    info = validate_file(path)
    media = info["media_type"]
    modules = {}
    if media == "image":
        hm = str(Path(heatmap_dir) / "heatmap.png") if heatmap_dir else None
        modules["image"] = analyze_image(path, heatmap_path=hm).to_dict()
    elif media == "audio":
        modules["audio"] = analyze_audio(path).to_dict()
    elif media == "video":
        modules["video"] = analyze_video(path, fps=fps).to_dict()
        modules["audio"] = analyze_audio(path).to_dict()
        modules["audio_visual"] = analyze_av(path).to_dict()
    fusion = fuse(modules)
    provenance = analyze_provenance(path)
    limitations = []
    for m in modules.values():
        limitations += m.get("limitations", [])
    limitations.append("DSP module scores are diagnostic signals, not trained deepfake "
                       "classifiers. No pretrained weights are bundled; see model registry.")
    return Report(
        analysis_id=new_id(), file_name=info["name"], file_hash=file_hash(path),
        file_size=info["size"], media_type=media, timestamp=time.time(),
        modules=modules, fusion=fusion, provenance=provenance,
        overall_assessment=fusion["assessment"], limitations=sorted(set(limitations)),
        reproducibility={"platform_version": VERSION, "python": sys.version.split()[0],
                         "os": platform.system(), "fps": fps,
                         "methods": {k: v["method"] for k, v in modules.items()}})
