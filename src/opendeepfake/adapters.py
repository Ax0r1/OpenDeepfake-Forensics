"""Architecture-specific pretrained-model adapters.

Each adapter defines its own preprocessing, input contract, output
interpretation and metadata. No weights are bundled (licensing/size):
without an operator-supplied licensed TorchScript checkpoint the adapter
reports ``CHECKPOINT_MISSING`` and raises instead of fabricating a score.
With a checkpoint + PyTorch it performs real inference.
"""
from __future__ import annotations
import hashlib
from pathlib import Path

SPECS = {
 "xception": dict(modality="image", input_shape=[1,3,299,299], resize=299,
   mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5], score_direction="higher_is_manipulated",
   output="2-class logits [authentic, manipulated] or single logit",
   preprocessing="face crop -> resize 299x299 -> scale [-1,1]"),
 "efficientnet-b4": dict(modality="image", input_shape=[1,3,380,380], resize=380,
   mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225],
   score_direction="higher_is_manipulated",
   output="2-class logits [authentic, manipulated] or single logit",
   preprocessing="face crop -> resize 380x380 -> ImageNet normalisation"),
 "vit-base": dict(modality="image", input_shape=[1,3,224,224], resize=224,
   mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5], score_direction="higher_is_manipulated",
   output="2-class logits [authentic, manipulated] or single logit",
   preprocessing="resize 224x224 -> scale [-1,1] -> patch embedding (in model)"),
 "cnn-gru-temporal": dict(modality="video", input_shape=[1,16,3,224,224], resize=224,
   mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225],
   score_direction="higher_is_manipulated",
   output="video-level 2-class logits; frame scores if model returns tuple",
   preprocessing="16 uniformly sampled face-track frames 224x224, temporal order preserved"),
 "aasist": dict(modality="audio", input_shape=[1,64600], sample_rate=16000, samples=64600,
   score_direction="higher_is_spoof", output="2-class logits [bonafide, spoof]",
   preprocessing="mono 16 kHz raw waveform, crop/pad to 64600 samples (~4.04 s)"),
 "rawnet2": dict(modality="audio", input_shape=[1,64600], sample_rate=16000, samples=64600,
   score_direction="higher_is_spoof", output="2-class logits [bonafide, spoof]",
   preprocessing="mono 16 kHz raw waveform, crop/pad to 64600 samples"),
 "wav2vec2": dict(modality="audio", input_shape=[1,160000], sample_rate=16000, samples=160000,
   score_direction="higher_is_spoof", output="classification-head logits [bonafide, spoof]",
   preprocessing="mono 16 kHz waveform, zero-mean/unit-variance, max 10 s window"),
 "syncnet": dict(modality="audio_visual", input_shape="video [1,5,3,224,224] + mel [1,1,80,16]",
   score_direction="higher_is_inconsistent",
   output="sync logit per 0.2 s window; offset = argmax over lag window",
   preprocessing="mouth crop 224x224 x5 frames + log-mel spectrogram, lag search +/-15 frames"),
}

def checkpoint_sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for c in iter(lambda:f.read(1<<20),b""): h.update(c)
    return h.hexdigest()

def interpret_logits(values):
    """Map model output to manipulation score in [0,1]. Contract:
    2 values = logits [authentic, manipulated]; 1 value = manipulated logit."""
    import math
    vals=[float(v) for v in values]
    if len(vals)==2:
        m=max(vals); e=[math.exp(v-m) for v in vals]
        return e[1]/sum(e)
    if len(vals)==1:
        return 1.0/(1.0+math.exp(-max(-35.0,min(35.0,vals[0]))))
    raise ValueError(f"unsupported model output length {len(vals)}; expected 1 or 2 logits")

def preprocess_image(path, spec):
    """Real preprocessing to the architecture contract (numpy, no torch)."""
    import numpy as np
    from PIL import Image
    size=spec["resize"]
    img=Image.open(path).convert("RGB").resize((size,size))
    a=np.asarray(img,dtype="float32")/255.0
    mean=np.array(spec["mean"],dtype="float32"); std=np.array(spec["std"],dtype="float32")
    a=(a-mean)/std
    return a.transpose(2,0,1)[None]  # NCHW

def preprocess_waveform(samples, spec, sample_rate=16000):
    import numpy as np
    x=np.asarray(samples,dtype="float32").ravel()
    if sample_rate!=spec["sample_rate"] and len(x)>1:
        n=int(round(len(x)*spec["sample_rate"]/sample_rate))
        x=np.interp(np.linspace(0,len(x)-1,n),np.arange(len(x)),x).astype("float32")
    target=spec["samples"]
    if len(x)>=target: x=x[:target]
    else: x=np.pad(x,(0,target-len(x)))
    if spec.get("samples")==160000:  # wav2vec2 normalisation
        x=(x-x.mean())/(x.std()+1e-7)
    return x[None]

class ArchitectureAdapter:
    def __init__(self,name,checkpoint=None,device="auto",expected_sha256=None):
        import os
        checkpoint=checkpoint or os.environ.get("ODF_CHECKPOINT_"+name.upper().replace("-","_"))
        if name not in SPECS: raise ValueError(f"UNSUPPORTED_ARCHITECTURE {name}; known {sorted(SPECS)}")
        self.name=name; self.spec=SPECS[name]; self.checkpoint=checkpoint
        self.device=device; self._model=None; self.checkpoint_hash=None
        self.status="CHECKPOINT_MISSING"
        if checkpoint:
            if not Path(checkpoint).is_file():
                self.status="CHECKPOINT_MISSING"; return
            self.checkpoint_hash=checkpoint_sha256(checkpoint)
            if expected_sha256 and self.checkpoint_hash!=expected_sha256:
                self.status="CHECKPOINT_INVALID"; return
            try:
                import torch
                from .hardware import select_device
                dev=select_device(device)
                self._model=torch.jit.load(str(checkpoint),map_location=dev); self._model.eval()
                self.device=dev; self.status="READY"
            except ImportError:
                self.status="LOAD_FAILED"
            except Exception:
                self.status="LOAD_FAILED"
    def metadata(self):
        return {"name":self.name,"status":self.status,"device":self.device,
                "checkpoint_sha256":self.checkpoint_hash,**self.spec}
    def predict_array(self,array):
        if self._model is None:
            raise RuntimeError(f"{self.name}: {self.status}; supply a licensed TorchScript "
                               "checkpoint - no score is fabricated")
        import torch
        try:
            with torch.no_grad():
                dev=next(self._model.parameters(),torch.empty(0)).device if hasattr(self._model,"parameters") else self.device
                out=self._model(torch.as_tensor(array,dtype=torch.float32).to(dev))
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                if torch.cuda.is_available(): torch.cuda.empty_cache()
                raise RuntimeError(f"{self.name}: OOM on {self.device}; reduce batch size (resolution unchanged)") from e
            raise
        if isinstance(out,(tuple,list)): out=out[0]
        vals=out.detach().cpu().numpy().ravel().tolist()
        return {"score":round(interpret_logits(vals),4),"raw_output":vals,
                "evidence_kind":"trained_model","operational_classifier":True,
                "model":self.name,"checkpoint_sha256":self.checkpoint_hash}
    def predict_image(self,path):
        if self.spec["modality"]!="image": raise ValueError(f"{self.name} is not an image model")
        return self.predict_array(preprocess_image(path,self.spec))
    def predict_waveform(self,samples,sample_rate=16000):
        if self.spec["modality"]!="audio": raise ValueError(f"{self.name} is not an audio model")
        return self.predict_array(preprocess_waveform(samples,self.spec,sample_rate))

    def predict_batch_images(self,paths,batch_size=8):
        """Memory-aware batching; halves batch on OOM, never changes resolution."""
        results=[]; bs=max(1,batch_size); i=0
        while i<len(paths):
            chunk=paths[i:i+bs]
            try:
                import numpy as np
                arr=np.concatenate([preprocess_image(p,self.spec) for p in chunk])
                # TorchScript single-logit models may not batch; fall back per-item on shape error
                try: results.append(self.predict_array(arr))
                except Exception:
                    for p in chunk: results.append(self.predict_image(p))
                i+=bs
            except RuntimeError as e:
                if "OOM" in str(e) and bs>1: bs//=2; continue
                raise
        return results
