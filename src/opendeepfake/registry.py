"""Model registry + pretrained-model adapters.

Honest status: no pretrained weights are bundled (licensing + size).
Adapters implement the real interface and load operator-supplied licensed
checkpoints when PyTorch + weights are present; otherwise they report
unavailable and the signal-forensics detectors carry the analysis.
No adapter ever fabricates a score."""
from __future__ import annotations
import hashlib, json
from pathlib import Path

MODELS = [
 {"name":"signal-image-forensics","version":"1.0.0","architecture":"noise/ELA/FFT/blockiness DSP",
  "modality":"image","status":"operational","license":"Apache-2.0 (this project)",
  "training_data":"none (documented heuristics)","limitations":"compression/resize sensitive"},
 {"name":"signal-audio-forensics","version":"1.0.0","architecture":"spectral/mel/pitch DSP",
  "modality":"audio","status":"operational","license":"Apache-2.0 (this project)",
  "training_data":"none (documented heuristics)","limitations":"codec/language/accent sensitive"},
 {"name":"frame-temporal-video","version":"1.0.0","architecture":"per-frame DSP + temporal flicker",
  "modality":"video","status":"operational","license":"Apache-2.0 (this project)",
  "training_data":"none","limitations":"sampling may miss brief edits"},
 {"name":"av-envelope-motion","version":"1.0.0","architecture":"envelope/motion lag correlation",
  "modality":"audio_visual","status":"operational","license":"Apache-2.0 (this project)",
  "training_data":"none","limitations":"dubbing/editing cause mismatch"},
 {"name":"xception","version":"adapter-1.0","architecture":"XceptionNet (PyTorch)",
  "modality":"image","status":"weights_not_bundled","license":"operator must verify checkpoint license",
  "training_data":"operator-supplied (e.g. FaceForensics++ under its terms)",
  "limitations":"requires licensed checkpoint + torch"},
 {"name":"efficientnet-b4","version":"adapter-1.0","architecture":"EfficientNet-B4 (PyTorch)",
  "modality":"image","status":"weights_not_bundled","license":"operator must verify checkpoint license",
  "training_data":"operator-supplied","limitations":"requires licensed checkpoint + torch"},
 {"name":"vit-base","version":"adapter-1.0","architecture":"Vision Transformer baseline",
  "modality":"image","status":"weights_not_bundled","license":"operator must verify checkpoint license",
  "training_data":"operator-supplied","limitations":"requires licensed checkpoint + torch"},
 {"name":"cnn-gru-temporal","version":"adapter-1.0","architecture":"CNN frame encoder + GRU",
  "modality":"video","status":"weights_not_bundled","license":"operator must verify",
  "training_data":"operator-supplied","limitations":"requires licensed checkpoint + torch"},
 {"name":"aasist","version":"adapter-1.0","architecture":"AASIST audio spoofing",
  "modality":"audio","status":"weights_not_bundled","license":"operator must verify (ASVspoof terms)",
  "training_data":"operator-supplied","limitations":"requires licensed checkpoint + torch"},
 {"name":"rawnet2","version":"adapter-1.0","architecture":"RawNet2 raw waveform",
  "modality":"audio","status":"weights_not_bundled","license":"operator must verify",
  "training_data":"operator-supplied","limitations":"requires licensed checkpoint + torch"},
 {"name":"wav2vec2","version":"adapter-1.0","architecture":"wav2vec 2.0 features + head",
  "modality":"audio","status":"weights_not_bundled","license":"operator must verify model license",
  "training_data":"operator-supplied","limitations":"requires licensed checkpoint + transformers"},
 {"name":"syncnet","version":"adapter-1.0","architecture":"SyncNet-style AV sync",
  "modality":"audio_visual","status":"weights_not_bundled","license":"operator must verify",
  "training_data":"operator-supplied","limitations":"requires licensed checkpoint + torch"},
]

def list_models():
    return MODELS

def checkpoint_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

class PretrainedAdapter:
    """Loads a TorchScript checkpoint if present; otherwise unavailable."""
    def __init__(self, name, checkpoint=None, device="auto"):
        self.name, self.checkpoint = name, checkpoint
        self.device = device
        self._model = None
        self.status = "weights_not_bundled"
        if checkpoint and Path(checkpoint).is_file():
            try:
                import torch
                dev = "cuda" if (device in ("auto", "cuda") and torch.cuda.is_available()) else "cpu"
                self._model = torch.jit.load(str(checkpoint), map_location=dev)
                self._model.eval()
                self.device, self.status = dev, "operational"
            except Exception as e:
                self.status = f"load_failed: {e}"
    def predict_tensor(self, tensor):
        if self._model is None:
            raise RuntimeError(f"{self.name}: {self.status}; supply a licensed TorchScript checkpoint")
        import torch
        with torch.no_grad():
            out = self._model(tensor)
        return out
