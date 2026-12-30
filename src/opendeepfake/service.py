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
    # Optional operator-supplied checkpoints (env
    # ODF_CHECKPOINT_<NAME>): when READY, an operator adapter takes
    # precedence over the bundled face model for the image module
    # (explicit operator choice, recorded in evidence); the bundled
    # face/heuristic evidence is preserved under the same evidence
    # dict. Missing checkpoints are reported, never substituted.
    trained={}
    try:
        from .adapters import ArchitectureAdapter, SPECS
        for name,spec in SPECS.items():
            if spec["modality"] not in modules: continue
            ad=ArchitectureAdapter(name)
            trained[name]=ad.status
            if ad.status=="READY" and spec["modality"]=="image":
                r=ad.predict_image(path)
                modules["image"].update({"score":r["score"],"confidence":0.8,
                    "evidence_kind":"trained_model","operational_classifier":True,
                    "method":name,"evidence":{**modules["image"].get("evidence",{}),
                    "adapter_override":name,"trained_model":r}})
    except Exception as e:
        trained["error"]=type(e).__name__
    fusion = fuse(modules)
    from .ood import analyze_ood, open_set_decision
    ood = analyze_ood(modules, image_path=path if media == "image" else None)
    fusion["ood"] = ood
    fusion["open_set_decision"] = open_set_decision(fusion.get("score"), ood)
    if fusion["open_set_decision"] == "UNFAMILIAR_OOD_INCONCLUSIVE":
        fusion["assessment"] = "INCONCLUSIVE"
        fusion["uncertainty"] = max(fusion.get("uncertainty", 0.0), 0.75)
    provenance = analyze_provenance(path)
    limitations = []
    for m in modules.values():
        limitations += m.get("limitations", [])
    limitations.append("Trained audio/face checkpoints are small models trained on "
                       "narrow openly licensed data (see model registry and benchmark "
                       "doc); DSP scores are diagnostic signals. No third-party "
                       "pretrained weights are bundled.")
    return Report(
        analysis_id=new_id(), file_name=info["name"], file_hash=file_hash(path),
        file_size=info["size"], media_type=media, timestamp=time.time(),
        modules=modules, fusion=fusion, provenance=provenance,
        overall_assessment=fusion["assessment"], limitations=sorted(set(limitations)),
        reproducibility={"platform_version": VERSION, "python": sys.version.split()[0],
                         "os": platform.system(), "fps": fps,
                         "methods": {k: v["method"] for k, v in modules.items()}, "trained_model_states": trained})
