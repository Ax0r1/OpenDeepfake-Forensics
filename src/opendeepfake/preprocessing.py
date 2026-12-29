"""Deterministic preprocessing + robustness transforms for evaluation."""
import io
def jpeg_recompress(image_bytes, quality=75):
    from PIL import Image
    im = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=quality)
    return buf.getvalue()
def resize_image(image_bytes, scale=0.5):
    from PIL import Image
    im = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    im = im.resize((max(8,int(im.width*scale)), max(8,int(im.height*scale))))
    buf = io.BytesIO(); im.save(buf, "PNG"); return buf.getvalue()
def add_noise(samples, snr_db=20, seed=42):
    import numpy as np
    rng = np.random.default_rng(seed)
    power = float((samples**2).mean()) or 1e-12
    noise_power = power / (10 ** (snr_db/10))
    return samples + rng.normal(0, noise_power**0.5, len(samples))
