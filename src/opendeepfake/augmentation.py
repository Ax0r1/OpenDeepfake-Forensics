"""Robustness augmentation for training + TTA view generation.

Deterministic given a seed. Image ops use Pillow/numpy (core deps);
audio ops use numpy only. Every transform records its parameters so
benchmark conditions are reproducible. Augmentation never changes the
label: compression/noise/resize are label-preserving corruptions.
"""
from __future__ import annotations
import io, random
import numpy as np
from PIL import Image, ImageFilter

def jpeg_recompress(img, quality=70):
    buf=io.BytesIO(); img.convert("RGB").save(buf,format="JPEG",quality=int(quality))
    buf.seek(0); return Image.open(buf).copy()

def resize_roundtrip(img, scale=0.5):
    w,h=img.size
    small=img.resize((max(8,int(w*scale)),max(8,int(h*scale))),Image.BILINEAR)
    return small.resize((w,h),Image.BILINEAR)

def gaussian_noise(img, sigma=8.0, seed=42):
    rng=np.random.default_rng(seed)
    arr=np.asarray(img.convert("RGB")).astype(np.float32)
    arr=np.clip(arr+rng.normal(0,sigma,arr.shape),0,255).astype(np.uint8)
    return Image.fromarray(arr)

def gaussian_blur(img, radius=1.2):
    return img.filter(ImageFilter.GaussianBlur(radius))

def center_crop_resize(img, frac=0.85):
    w,h=img.size; cw,ch=int(w*frac),int(h*frac)
    x,y=(w-cw)//2,(h-ch)//2
    return img.crop((x,y,x+cw,y+ch)).resize((w,h),Image.BILINEAR)

def horizontal_flip(img):
    return img.transpose(Image.FLIP_LEFT_RIGHT)

IMAGE_TTA_VIEWS={
    "identity":lambda im:im,
    "flip":horizontal_flip,
    "jpeg70":lambda im:jpeg_recompress(im,70),
    "resize05":lambda im:resize_roundtrip(im,0.5),
    "crop85":lambda im:center_crop_resize(im,0.85),
}

def tta_views(img, views=("identity","flip","jpeg70","resize05","crop85")):
    return {v:IMAGE_TTA_VIEWS[v](img.copy()) for v in views}

def random_image_augment(img, seed=42, strength="medium"):
    """One seeded training augmentation; returns (image, record)."""
    rng=random.Random(seed); record={}
    out=img
    if rng.random()<0.5: out=horizontal_flip(out); record["flip"]=True
    q=rng.choice([50,65,80,90] if strength=="strong" else [70,80,90])
    if rng.random()<0.7: out=jpeg_recompress(out,q); record["jpeg_quality"]=q
    if rng.random()<0.4:
        s=rng.choice([0.5,0.75]); out=resize_roundtrip(out,s); record["resize_scale"]=s
    if rng.random()<0.3:
        sigma=rng.choice([4.0,8.0,12.0]); out=gaussian_noise(out,sigma,seed)
        record["noise_sigma"]=sigma
    if rng.random()<0.2: out=gaussian_blur(out,1.0); record["blur"]=1.0
    return out,record

# --- audio (numpy waveform in [-1,1], mono) ---
def audio_add_noise(wav, snr_db=20.0, seed=42):
    rng=np.random.default_rng(seed)
    sig=float(np.mean(np.asarray(wav,dtype=np.float64)**2)) or 1e-12
    noise_pow=sig/(10**(snr_db/10))
    return np.clip(np.asarray(wav)+rng.normal(0,np.sqrt(noise_pow),len(wav)),-1,1)

def audio_gain(wav, db=3.0):
    return np.clip(np.asarray(wav)*(10**(db/20)),-1,1)

def audio_resample_roundtrip(wav, sr=16000, target_sr=8000):
    x=np.asarray(wav,dtype=np.float64)
    n=max(1,int(len(x)*target_sr/sr))
    down=np.interp(np.linspace(0,len(x)-1,n),np.arange(len(x)),x)
    return np.interp(np.linspace(0,n-1,len(x)),np.arange(n),down)

ROBUSTNESS_CONDITIONS={
    "clean":{},
    "jpeg_q50":{"jpeg_quality":50},"jpeg_q70":{"jpeg_quality":70},
    "resize_0.5":{"resize_scale":0.5},"noise_sigma8":{"noise_sigma":8.0},
    "blur_1.2":{"blur":1.2},"crop_0.85":{"crop_frac":0.85},
    "audio_snr20":{"snr_db":20.0},"audio_snr10":{"snr_db":10.0},
    "audio_8k_roundtrip":{"target_sr":8000},
}
