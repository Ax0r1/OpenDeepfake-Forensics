"""Model registry + pretrained-model adapters.

Honest status: two small trained checkpoints trained in this
project are bundled (audio LFCC ensemble, face still-image
ensemble; see their entries). No third-party pretrained weights are
bundled (licensing + size). Adapters implement the real interface
and load operator-supplied licensed checkpoints when PyTorch +
weights are present; otherwise they report unavailable and the
trained/signal-forensics detectors carry the analysis. No adapter
ever fabricates a score."""
from __future__ import annotations
import hashlib

MODELS = [
 {"name":"signal-image-forensics","version":"1.0.0","architecture":"noise/ELA/FFT/blockiness DSP",
  "modality":"image","status":"diagnostic_operational","evidence_kind":"diagnostic_signal","operational_classifier":False,"license":"Apache-2.0 (this project)",
  "training_data":"none (documented heuristics)","limitations":"compression/resize sensitive"},
 {"name":"signal-audio-forensics","version":"1.0.0","architecture":"spectral/mel/pitch DSP",
  "modality":"audio","status":"diagnostic_operational","evidence_kind":"diagnostic_signal","operational_classifier":False,"license":"Apache-2.0 (this project)",
  "training_data":"none (documented heuristics)","limitations":"codec/language/accent sensitive"},
 {"name":"frame-temporal-video","version":"1.0.0","architecture":"per-frame DSP + temporal flicker",
  "modality":"video","status":"diagnostic_operational","evidence_kind":"diagnostic_signal","operational_classifier":False,"license":"Apache-2.0 (this project)",
  "training_data":"none","limitations":"sampling may miss brief edits"},
 {"name":"av-envelope-motion","version":"1.1.0","architecture":"mouth-motion/audio-envelope lag correlation at 25 fps with silence trimming and INCONCLUSIVE (score=None) band; trained SyncNet-style backend operator-supplied only, weights not bundled (research-use restriction)",
  "modality":"audio_visual","status":"diagnostic_operational","evidence_kind":"diagnostic_signal","operational_classifier":False,"license":"Apache-2.0 (this project)",
  "training_data":"none (uncalibrated design constants; calibration on licensed real-vs-shifted clips pending)","limitations":"measures synchronisation, not fakeness; dubbing/editing/off-camera speech cause mismatch, lip-synced fakes can appear in-sync"},
 {"name":"xception","version":"adapter-1.0","architecture":"XceptionNet (PyTorch)",
  "modality":"image","status":"CHECKPOINT_MISSING","license":"operator must verify checkpoint license",
  "training_data":"operator-supplied (e.g. FaceForensics++ under its terms)",
  "limitations":"requires licensed checkpoint + torch"},
 {"name":"efficientnet-b4","version":"adapter-1.0","architecture":"EfficientNet-B4 (PyTorch)",
  "modality":"image","status":"CHECKPOINT_MISSING","license":"operator must verify checkpoint license",
  "training_data":"operator-supplied","limitations":"requires licensed checkpoint + torch"},
 {"name":"vit-base","version":"adapter-1.0","architecture":"Vision Transformer baseline",
  "modality":"image","status":"CHECKPOINT_MISSING","license":"operator must verify checkpoint license",
  "training_data":"operator-supplied","limitations":"requires licensed checkpoint + torch"},
 {"name":"cnn-gru-temporal","version":"adapter-1.0","architecture":"CNN frame encoder + GRU",
  "modality":"video","status":"CHECKPOINT_MISSING","license":"operator must verify",
  "training_data":"operator-supplied","limitations":"requires licensed checkpoint + torch"},
 {"name":"lfcc-mlp-ensemble","version":"1.1.0","architecture":"LFCC + CQCC-like extra + phys pooled features, NumPy MLP ensembles + one-class bona-fide phys member (PCA64+diag-GMM), equal standardised-weight fusion",
  "modality":"audio","status":"trained_operational","evidence_kind":"trained_model","operational_classifier":True,
  "license":"Apache-2.0 (this project); trained on ASVspoof 2019 LA (ODC-By 1.0, attribution)",
  "training_data":"ASVspoof 2019 LA train partition (all bonafide + 1500 spoof/attack A01-A06)",
  "limitations":"English TTS/VC spoofing; subsample benchmark only, see docs/competition/BENCHMARK_RESULTS.md"},
 {"name":"face-open-ensemble","version":"1.1.0","architecture":"skin-cascade localisation + 316-d region forensic features + NumPy MLP ensemble/logreg logit fusion",
  "modality":"image","status":"trained_operational","evidence_kind":"trained_model","operational_classifier":True,
  "license":"Apache-2.0 (this project); trained on FRLL (CC BY 4.0), DiM-FRLL-Morphs (CC BY-SA 4.0), FairFace (CC BY 4.0), FFHQ-CC (per-photo CC-BY/PDM/CC0), Syn-Vis-v0 images (CC0), plus self-generated manipulations of those sources",
  "training_data":"openly licensed still faces only (identity-disjoint splits); no FaceForensics++/Celeb-DF data",
  "limitations":"still-face morph/synthetic/local-manipulation evidence; NOT benchmarked on FaceForensics++/Celeb-DF face-swap video (benchmark pending operator licensed data); frontal-face localisation gate; see docs/competition/BENCHMARK_RESULTS.md"},
 {"name":"aasist","version":"adapter-1.0","architecture":"AASIST audio spoofing",
  "modality":"audio","status":"CHECKPOINT_MISSING","license":"operator must verify (ASVspoof terms)",
  "training_data":"operator-supplied","limitations":"requires licensed checkpoint + torch"},
 {"name":"rawnet2","version":"adapter-1.0","architecture":"RawNet2 raw waveform",
  "modality":"audio","status":"CHECKPOINT_MISSING","license":"operator must verify",
  "training_data":"operator-supplied","limitations":"requires licensed checkpoint + torch"},
 {"name":"wav2vec2","version":"adapter-1.0","architecture":"wav2vec 2.0 features + head",
  "modality":"audio","status":"CHECKPOINT_MISSING","license":"operator must verify model license",
  "training_data":"operator-supplied","limitations":"requires licensed checkpoint + transformers"},
 {"name":"syncnet","version":"adapter-1.0","architecture":"SyncNet-style AV sync",
  "modality":"audio_visual","status":"CHECKPOINT_MISSING","license":"operator must verify",
  "training_data":"operator-supplied","limitations":"requires licensed checkpoint + torch"},
]

def list_models():
    from .adapters import SPECS
    out=[]
    for m in MODELS:
        d=dict(m)
        if d["name"] in SPECS:
            from .adapters import ArchitectureAdapter
            try: d["status"]=ArchitectureAdapter(d["name"]).status
            except Exception: d["status"]="LOAD_FAILED"
            d.update({k:v for k,v in SPECS[d["name"]].items() if k not in d})
            d["evidence_kind"]="trained_model_when_checkpoint_supplied"
            d["operational_classifier"]=False
        out.append(d)
    return out

def get_model(name):
    for m in list_models():
        if m["name"]==name: return m
    return None

def checkpoint_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

class PretrainedAdapter:
    """Back-compat wrapper over adapters.ArchitectureAdapter."""
    def __init__(self, name, checkpoint=None, device="auto"):
        from .adapters import ArchitectureAdapter, SPECS
        self.name=name
        self._adapter=ArchitectureAdapter(name,checkpoint,device) if name in SPECS else None
        self.status=self._adapter.status if self._adapter else "unknown_architecture"
        self.device=device; self.checkpoint=checkpoint
    def predict_tensor(self, tensor):
        if self._adapter is None or self._adapter._model is None:
            raise RuntimeError(f"{self.name}: {self.status}; supply a licensed TorchScript checkpoint")
        import torch
        with torch.no_grad():
            return self._adapter._model(tensor)
