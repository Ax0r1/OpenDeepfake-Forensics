"""Trained face-manipulation model front end (NumPy + Pillow only).

Localisation is a documented skin-region cascade (YCbCr + HSV +
RGB-ratio masks, connected components, row/column profile trimming,
dark-blob eye-pair verification) with an explicit centre-crop
fallback flag -- it is not identity recognition and not a learned
face detector. Features are 316 physically motivated pooled values
from a canonical 256x256 face crop: per-region (inner face /
boundary ring / background) colour, noise residual and
noise-vs-luminance, ELA, masked-FFT radial bands, Haar details,
JPEG grid phase and uniform LBP, plus boundary-gradient behaviour,
left-right symmetry, explicit region contrasts and localisation
descriptors.

The classifier checkpoint (``checkpoints/face_open_ensemble.json``,
same JSON schema family as ``audio_lfcc``: mu/sd standardisation,
base64 float16 MLP members, logistic regression, standardised-logit
fusion, Platt calibration, dev threshold) is trained by
``scripts/train_face_open.py`` on openly licensed still-face data
(FRLL CC BY 4.0 real, DiM-FRLL diffusion morphs CC BY-SA 4.0,
FairFace CC BY 4.0 real, FFHQ-CC per-photo CC-BY/PDM/CC0 real,
Syn-Vis-v0 CC0 synthetic headshots, plus self-generated local
manipulations used for training only). It is NOT trained or
benchmarked on FaceForensics++/Celeb-DF face-swap video; measured
per-stratum numbers and limits are in
``docs/competition/BENCHMARK_RESULTS.md``. Scores are evidence
indicators, never proof. When no face is localised the model
returns no score -- never a fabricated one.
"""
from __future__ import annotations
import base64, io, json, math, os
from pathlib import Path
import numpy as np
from PIL import Image

FACE_DIM = 316
CHECKPOINT_NAME = "face_open_ensemble.json"
_cache: dict = {}
_REGION_BLOCKS = [("colour", 19), ("noise", 16), ("ela", 9), ("fft", 15),
                  ("haar", 12), ("jpeggrid", 8), ("lbp", 10)]
BLOCK_LAYOUT = ([(f"{name}_{region}", dim)
                 for region in ("inner", "boundary", "background")
                 for name, dim in _REGION_BLOCKS]
                + [("boundary_grad", 10), ("symmetry", 12),
                   ("region_contrasts", 21), ("localisation", 6)])
assert sum(d for _, d in BLOCK_LAYOUT) == FACE_DIM


def block_slices():
    """Return {block_name: slice} over the 316-d feature vector."""
    out, start = {}, 0
    for name, dim in BLOCK_LAYOUT:
        out[name] = slice(start, start + dim)
        start += dim
    return out


# ---------------------------------------------------------------- util
def _stats(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) == 0: return np.zeros(5)
    return np.array([v.mean(), v.std(), np.percentile(v, 10),
                     np.percentile(v, 50), np.percentile(v, 90)])

def _box_blur(g, r):
    """Separable box blur radius r via cumulative sums (edge pad)."""
    p = np.pad(g, r, mode="edge")
    c = np.cumsum(p, axis=0); c = np.vstack([np.zeros((1, c.shape[1])), c])
    g = (c[2*r+1:] - c[:-(2*r+1)]) / (2*r+1)
    c = np.cumsum(g, axis=1); c = np.hstack([np.zeros((c.shape[0], 1)), c])
    return (c[:, 2*r+1:] - c[:, :-(2*r+1)]) / (2*r+1)

def _shift_or(m):
    p = np.pad(m, 1)
    out = np.zeros_like(m)
    for dy in range(3):
        for dx in range(3):
            out |= p[dy:dy+m.shape[0], dx:dx+m.shape[1]]
    return out

def _shift_and(m):
    p = np.pad(m, 1)
    out = np.ones_like(m)
    for dy in range(3):
        for dx in range(3):
            out &= p[dy:dy+m.shape[0], dx:dx+m.shape[1]]
    return out

def _dilate(m, it=1):
    for _ in range(it): m = _shift_or(m)
    return m
def _erode(m, it=1):
    for _ in range(it): m = _shift_and(m)
    return m
def _close(m, it=1): return _erode(_dilate(m, it), it)
def _open(m, it=1): return _dilate(_erode(m, it), it)

def _components(mask):
    """8-connected components via run-length union-find.
    Returns list of dicts: area, bbox (x0,y0,x1,y1) exclusive, centroid."""
    h, w = mask.shape
    parent = []
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb: parent[rb] = ra
    # All runs at once: diff along rows, starts/ends in row-major order.
    d = np.diff(np.concatenate(
        [np.zeros((h, 1), np.int8), mask.view(np.int8),
         np.zeros((h, 1), np.int8)], axis=1), axis=1)
    start_y, start_x = np.where(d == 1)
    _end_y, end_x = np.where(d == -1)
    runs = []          # (y, x0, x1, label)
    prev = []          # runs of previous row
    cur = []           # runs of current row
    cur_y = None
    for y, s, e in zip(start_y.tolist(), start_x.tolist(), end_x.tolist()):
        if y != cur_y:
            prev = cur if (cur_y is not None and y == cur_y + 1) else []
            cur = []
            cur_y = y
        lab = len(parent); parent.append(lab)
        for _py, ps, pe, plab in prev:
            if ps - 1 >= e:
                break
            if s - 1 < pe:   # 8-connectivity overlap
                union(lab, plab)
        run = (y, s, e, lab)
        runs.append(run)
        cur.append(run)
    agg = {}
    for y, s, e, lab in runs:
        r = find(lab); n = e - s
        a = agg.setdefault(r, [0, w, h, 0, 0, 0.0, 0.0])
        a[0] += n; a[1] = min(a[1], s); a[2] = min(a[2], y)
        a[3] = max(a[3], e); a[4] = max(a[4], y + 1)
        a[5] += n * (s + e - 1) / 2.0; a[6] += n * y
    # Runs are only needed to refine plausible face candidates.
    comp_runs = {}
    min_area = 0.002 * h * w
    for y, s, e, lab in runs:
        r = find(lab)
        if agg[r][0] >= min_area:
            comp_runs.setdefault(r, []).append((y, s, e))
    return [{"area": a[0], "bbox": (a[1], a[2], a[3], a[4]),
             "cx": a[5] / a[0], "cy": a[6] / a[0],
             "runs": comp_runs.get(r, [])} for r, a in agg.items()]

def skin_mask(rgb, level=1, hsv=None):
    """YCbCr + HSV + RGB-ratio skin mask. level 0=strict,1=medium,2=loose.
    rgb: float HxWx3 in 0..255. Warm beige/blonde/white-shirt pixels pass
    loose YCbCr ranges, hence the cascade in localise_face."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cb = 128 - 0.168736*r - 0.331264*g + 0.5*b
    cr = 128 + 0.5*r - 0.418688*g - 0.081312*b
    if hsv is None:
        hsv = np.asarray(Image.fromarray(rgb.astype(np.uint8)).convert("HSV")).astype(float)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    P = [(80,120,138,168,42,195,30,30,11,50),
         (77,127,133,173,28,205,36,19,7,40),
         (74,130,130,176,18,220,42,11,4,32)][level]
    ycbcr = (cb >= P[0]) & (cb <= P[1]) & (cr >= P[2]) & (cr <= P[3])
    hsv_ok = ((h <= P[6]) | (h >= 245)) & (s >= P[4]) & (s <= P[5]) & (v >= P[9])
    rgb_ok = (r > 55) & (r > g) & (g >= b - 14) & ((r - b) > P[7]) & ((r - g) > P[8])
    return ycbcr & hsv_ok & rgb_ok

def _refine_bbox(comp):
    """Trim neck/chest/hands: contiguous row band around widest row where
    row skin-count >34% of peak, then analogous column band."""
    x0, y0, x1, y1 = comp["bbox"]
    m = np.zeros((y1-y0, x1-x0), bool)
    for y, s, e in comp["runs"]:
        m[y-y0, s-x0:e-x0] = True
    def band(counts, frac):
        k = max(1, len(counts)//40)
        sm = np.convolve(counts, np.ones(2*k+1)/(2*k+1), mode="same")
        peak = int(np.argmax(sm)); thr = frac * sm[peak]
        lo = peak
        while lo > 0 and sm[lo-1] > thr: lo -= 1
        hi = peak
        while hi < len(sm)-1 and sm[hi+1] > thr: hi += 1
        return lo, hi+1
    ry0, ry1 = band(m.sum(1).astype(float), 0.34)
    rx0, rx1 = band(m[ry0:ry1].sum(0).astype(float), 0.22)
    if ry1-ry0 < 12 or rx1-rx0 < 12:
        return comp["bbox"]
    return (x0+rx0, y0+ry0, x0+rx1, y0+ry1)

def _eye_pair_score(gray, bbox):
    """Dark-blob pair in upper half of bbox: symmetry/separation score 0..1."""
    x0, y0, x1, y1 = bbox; w, h = x1 - x0, y1 - y0
    if w < 24 or h < 24: return 0.0, None
    crop = gray[y0:y1, x0:x1]
    band = crop[int(0.14*h):int(0.50*h)]
    thr = min(np.percentile(band, 22), band.mean() - 0.45*band.std())
    dark = crop < thr
    dark[:int(0.14*h)] = False; dark[int(0.50*h):] = False
    dark = _open(dark, 1) if w > 90 else dark
    blobs = []
    for c in _components(dark):
        bw = c["bbox"][2] - c["bbox"][0]; bh = c["bbox"][3] - c["bbox"][1]
        if 0.0006*w*h <= c["area"] <= 0.05*w*h and 0.03*w <= bw <= 0.40*w \
           and bh <= 0.24*h and bw >= 0.6*bh:
            blobs.append(c)
    best, pair = 0.0, None
    for i in range(len(blobs)):
        for j in range(i+1, len(blobs)):
            a, bb = blobs[i], blobs[j]
            lx, rx = sorted([a["cx"], bb["cx"]])
            sep = (rx - lx) / w
            if not (0.27 <= sep <= 0.65): continue
            dy = abs(a["cy"] - bb["cy"]) / h
            if dy > 0.10: continue
            mid = (lx + rx) / 2 / w
            area_ratio = min(a["area"], bb["area"]) / max(a["area"], bb["area"])
            score = (1 - min(abs(mid - 0.5) * 2.2, 1)) * 0.4 \
                  + (1 - min(abs(sep - 0.42) * 2.0, 1)) * 0.3 \
                  + area_ratio * 0.2 + (1 - min(dy * 8, 1)) * 0.1
            if score > best:
                best, pair = score, ((x0+lx, y0+a["cy"]), (x0+rx, y0+bb["cy"]))
    return float(best), pair

def _localise_once(rgb, max_side=384):
    """Return dict(box=(x0,y0,x1,y1) in original coords, confidence,
    eye_score, eyes, skin_frac, n_candidates, fallback=False) or None."""
    H, W = rgb.shape[:2]
    scale = min(1.0, max_side / max(H, W))
    if scale < 1.0:
        small = np.asarray(Image.fromarray(rgb.astype(np.uint8)).resize(
            (round(W*scale), round(H*scale)), Image.BILINEAR)).astype(float)
    else:
        small = rgb.astype(float)
    sh, sw = small.shape[:2]
    gray = small @ [0.299, 0.587, 0.114]
    cands = []; skin_frac = 0.0
    hsv = np.asarray(Image.fromarray(small.astype(np.uint8)).convert("HSV")).astype(float)
    for level in (0, 1, 2):
        mask = _open(_close(skin_mask(small, level, hsv=hsv), 2), 1)
        if level == 1: skin_frac = float(mask.mean())
        for c in _components(mask):
            x0, y0, x1, y1 = _refine_bbox(c)
            w, h = x1-x0, y1-y0
            area_frac = c["area"] / (sh*sw)
            if not (0.004 <= area_frac <= 0.65): continue
            if not (0.38 <= w/max(h, 1) <= 1.85): continue
            solidity = c["area"] / max((c["bbox"][2]-c["bbox"][0])*(c["bbox"][3]-c["bbox"][1]), 1)
            if solidity < 0.24: continue
            if w < 0.07*sw or h < 0.07*sh: continue
            eye, eyes = _eye_pair_score(gray, (x0, y0, x1, y1))
            aspect_score = 1 - min(abs(math.log((w/h)/0.82)), 1.0)
            centre_prior = 1 - min(abs((x0+x1)/2/sw - 0.5)*1.4, 1)
            top_prior = 1 - min(max((y0+y1)/2/sh - 0.58, 0)*1.6, 1)
            area_pen = 3.0*max(area_frac-0.30, 0) + (0.8 if area_frac > 0.45 else 0)
            score = (math.log(min(area_frac, 0.30)+1e-4) + 2.4*eye + 0.9*solidity
                     + 0.7*aspect_score + 0.4*centre_prior + 0.4*top_prior
                     - 0.85*level - area_pen)
            cc = dict(c); cc["bbox"] = (x0, y0, x1, y1)
            cands.append((score, cc, eye, eyes, solidity))
        if any(cd[2] >= 0.65 and (cd[1]["bbox"][2]-cd[1]["bbox"][0]) < 0.92*sw
               for cd in cands):
            break
    if not cands:
        return None
    cands.sort(key=lambda t: -t[0])
    score, c, eye, eyes, solidity = cands[0]
    x0, y0, x1, y1 = c["bbox"]; w, h = x1-x0, y1-y0
    if eyes and eye >= 0.55 and (h > 1.50*w or w > 1.02*h or w*h > 0.52*sw*sh):
        (ex0, ey0), (ex1, ey1) = eyes
        fw = abs(ex1-ex0)/0.42; fh = 1.28*fw
        if not (0.55*w <= fw <= 1.35*w):
            fw = None
        if fw:
            cxm, eym = (ex0+ex1)/2, (ey0+ey1)/2
            x0, x1 = max(0, cxm-fw/2), min(sw, cxm+fw/2)
            y0, y1 = max(0, eym-0.42*fh), min(sh, eym+0.58*fh)
            w, h = x1-x0, y1-y0
    # skin bbox misses hairline/chin/ears: expand asymmetrically
    bx0 = max(0, x0 - 0.13*w); bx1 = min(sw, x1 + 0.13*w)
    by0 = max(0, y0 - 0.20*h); by1 = min(sh, y1 + 0.10*h)
    inv = 1.0/scale
    box = (max(0,int(round(bx0*inv))), max(0,int(round(by0*inv))),
           min(W,int(round(bx1*inv))), min(H,int(round(by1*inv))))
    conf = float(np.clip(0.25 + 0.45*eye + 0.3*solidity, 0, 1))
    return {"box": box, "skin_box": tuple(int(round(v*inv)) for v in (x0, y0, x1, y1)),
            "confidence": conf, "eye_score": float(eye),
            "eye_verified": bool(eye >= 0.45),
            "eyes": ([(e[0]*inv, e[1]*inv) for e in eyes] if eyes else None),
            "skin_frac": skin_frac, "solidity": float(solidity),
            "n_candidates": len(cands), "fallback": False}

def localise_face(rgb, max_side=384):
    """Localise the largest plausible face, or return None.

    Tight face chips (face filling the frame) defeat the skin-mask
    cascade because the component touches every border; when the
    first pass finds nothing, no eye pair, or only a tiny box, a
    second pass runs on a neutral-grey padded canvas (45% per side)
    and the better eye-verified result wins. ``padded_retry`` in the
    result records that this happened. Boxes are clipped to the
    original frame.
    """
    loc = _localise_once(rgb, max_side=max_side)
    H, W = rgb.shape[:2]
    weak = (loc is None or not loc["eye_verified"]
            or (loc["box"][2] - loc["box"][0]) < 0.22 * W)
    if not weak:
        loc["padded_retry"] = False
        return loc
    py, px = int(H * 0.45), int(W * 0.45)
    canvas = np.full((H + 2 * py, W + 2 * px, 3), 128.0, dtype=np.float32)
    canvas[py:py + H, px:px + W] = rgb
    loc2 = _localise_once(canvas, max_side=max_side)
    if loc2 is not None:
        b = loc2["box"]
        loc2 = dict(loc2)
        loc2["box"] = (max(0, b[0] - px), max(0, b[1] - py),
                       min(W, b[2] - px), min(H, b[3] - py))
        if loc2["box"][2] - loc2["box"][0] < 12 or loc2["box"][3] - loc2["box"][1] < 12:
            loc2 = None
    def rank(l):
        if l is None:
            return (-1, 0.0, 0.0)
        return (1 if l["eye_verified"] else 0, l["eye_score"], l["confidence"])
    best = loc2 if rank(loc2) > rank(loc) else loc
    if best is not None:
        best = dict(best)
        best["padded_retry"] = best is loc2
    return best


_yunet = {"tried": False, "det": None}


def yunet_localise(rgb, max_width_frac=0.28):
    """YuNet face localisation when OpenCV is available (ml extra).

    The MIT-licensed YuNet model is bundled base64 in
    checkpoints/yunet_face_detection.json. On real video frames it is
    far more stable than the skin-mask cascade (face coverage 1.00 vs
    0.76 on the FaceForensics++ subsets measured 2026-12-30), and as a
    still-image fallback it recovered 83/83 dev faces the skin gate
    missed (2026-12-31 dev probe). Returns None when OpenCV/model is
    unavailable or no face passes, so callers fall back to the
    built-in cascade; nothing is fabricated. ``max_width_frac``
    rejects tight face chips in the video path (calibrated on the
    cascade there); the still path passes 1.0.
    """
    if os.environ.get("ODF_YUNET") == "off":
        return None
    try:
        import hashlib
        import tempfile

        import cv2
        if not _yunet["tried"]:
            _yunet["tried"] = True
            here = Path(__file__).resolve()
            for cand in (here.parents[2] / "checkpoints" / "yunet_face_detection.json",
                         Path.cwd() / "checkpoints" / "yunet_face_detection.json"):
                if cand.is_file():
                    data = json.loads(cand.read_text())
                    raw = base64.b64decode(data["base64"])
                    if hashlib.sha256(raw).hexdigest() != data["sha256"]:
                        return None
                    fd, path = tempfile.mkstemp(suffix=".onnx")
                    with os.fdopen(fd, "wb") as fh:
                        fh.write(raw)
                    _yunet["det"] = cv2.FaceDetectorYN.create(
                        path, "", (320, 320), 0.6, 0.3, 5000)
                    break
        det = _yunet["det"]
        if det is None:
            return None
        H, W = rgb.shape[:2]
        det.setInputSize((W, H))
        _n, faces = det.detect(cv2.cvtColor(
            np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        if faces is None or len(faces) == 0:
            return None
        f = max(faces, key=lambda r: r[2] * r[3] * r[14])
        x, y, w, h = (float(v) for v in f[:4])
        if w < 0.04 * W or h < 0.04 * H:
            return None
        if w > max_width_frac * W:
            return None
        return {"box": (max(0, int(x)), max(0, int(y)),
                        min(W, int(x + w)), min(H, int(y + h))),
                "confidence": float(f[14]), "eye_score": 1.0,
                "eye_verified": True, "skin_frac": 0.0, "solidity": 1.0,
                "n_candidates": int(len(faces)), "fallback": False,
                "yunet": True}
    except Exception:
        return None

# ------------------------------------------------------------ features

def _canonical_crop(rgb, box, size=256):
    """Square crop side=1.9*face_width centred on face, resized size x size.
    Face ellipse then sits at centre ~(0.50,0.50), rx~0.263, ry~0.33."""
    x0, y0, x1, y1 = box
    cx, cy, fw = (x0+x1)/2, (y0+y1)/2, max(x1-x0, 8)
    side = 1.9 * fw
    H, W = rgb.shape[:2]
    # Square crop; edge-replicate only the out-of-frame part (padding
    # the whole image by `side` was the dominant cost on large inputs).
    left, top = int(cx - side / 2), int(cy - side / 2)
    right, bottom = int(cx + side / 2), int(cy + side / 2)
    crop = rgb[max(top, 0):min(bottom, H), max(left, 0):min(right, W)]
    pad_top, pad_left = max(-top, 0), max(-left, 0)
    pad_bottom = max(bottom - H, 0)
    pad_right = max(right - W, 0)
    if pad_top or pad_bottom or pad_left or pad_right:
        crop = np.pad(crop, ((pad_top, pad_bottom), (pad_left, pad_right),
                             (0, 0)), mode="edge")
    im = Image.fromarray(np.clip(crop, 0, 255).astype(np.uint8)).resize(
        (size, size), Image.BILINEAR)
    return np.asarray(im).astype(float)

_REGION_CACHE = {}
def _regions(size=256):
    if size in _REGION_CACHE: return _REGION_CACHE[size]
    yy, xx = np.mgrid[0:size, 0:size]
    rn = np.sqrt(((xx/size-0.50)/0.263)**2 + ((yy/size-0.50)/0.335)**2)
    out = ({"inner": rn < 0.72, "boundary": (rn >= 0.85) & (rn <= 1.18),
            "background": rn > 1.32}, rn)
    _REGION_CACHE[size] = out
    return out

def _haar_details(g):
    """2-level Haar detail maps: list of (LH,HL,HH) at 128 and 64."""
    out, cur = [], g
    for _ in range(2):
        a = cur[0::2, 0::2]; b = cur[0::2, 1::2]
        c = cur[1::2, 0::2]; d = cur[1::2, 1::2]
        out.append(((a+b-c-d)/2, (a-b+c-d)/2, (a-b-c+d)/2))
        cur = (a+b+c+d)/2
    return out

def _lbp_code(g):
    p = np.pad(g, 1, mode="edge"); c = p[1:-1, 1:-1]
    bits = []
    for dy, dx in [(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]:
        bits.append((p[1+dy:1+dy+g.shape[0], 1+dx:1+dx+g.shape[1]] >= c).astype(np.uint8))
    B = np.stack(bits)                       # 8 x H x W
    transitions = np.abs(np.diff(np.concatenate([B, B[:1]]), axis=0)).sum(0)
    pop = B.sum(0)
    return np.where(transitions <= 2, pop, 9).astype(np.int64)  # uniform LBP, 10 bins

_FFT_CACHE = {}
def _fft_geom(n):
    if n in _FFT_CACHE: return _FFT_CACHE[n]
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.sqrt((yy-n/2)**2 + (xx-n/2)**2) / (n/2)
    ang = np.arctan2(yy-n/2, xx-n/2)
    bands = [(0.02,0.05),(0.05,0.10),(0.10,0.18),(0.18,0.30),
             (0.30,0.45),(0.45,0.65),(0.65,0.90),(0.90,1.41)]
    band_masks = [(r >= lo) & (r < hi) for lo, hi in bands]
    hf = (r >= 0.30) & (r < 0.95)
    sector_masks = [hf & (np.abs((ang - k*math.pi/4 + math.pi/2) % math.pi - math.pi/2) < math.pi/8)
                    for k in range(4)]
    win = np.hanning(n)[:, None] * np.hanning(n)[None, :]
    slope_x = np.log([(lo+hi)/2 for lo, hi in bands])
    slope_w = (slope_x - slope_x.mean()) / ((slope_x - slope_x.mean())**2).sum()
    out = (band_masks, hf, sector_masks, win, slope_w, r >= 0.02)
    _FFT_CACHE[n] = out
    return out

def _fft_block(g, mask):
    band_masks, hf, sector_masks, win, slope_w, tot_mask = _fft_geom(g.shape[0])
    F = np.abs(np.fft.fftshift(np.fft.fft2((g - g[mask].mean()) * mask * win)))**2
    tot = F[tot_mask].sum() + 1e-12
    band_sums = np.array([F[m].sum() for m in band_masks])
    feats = list(np.log(band_sums/tot + 1e-12))
    sectors = np.array([F[m].sum() for m in sector_masks], float)
    sectors /= sectors.sum() + 1e-12
    feats += list(sectors)                                   # anisotropy
    feats += [float(sectors.max() - sectors.min())]
    ring = F[hf]
    feats += [math.log(ring.max()/(np.median(ring)+1e-12) + 1e-12)]  # peakiness
    prof = np.log(np.array([F[m].mean() for m in band_masks]) + 1e-12)
    feats += [float(prof @ slope_w)]                         # spectral slope
    return np.array(feats)                                   # 8+4+1+1+1 = 15

def face_features(rgb, loc=None, size=256):
    """Fixed-dim pooled feature vector + block layout + localisation info.
    rgb float HxWx3 0..255 (native res). Falls back to centre crop with
    fallback=True when no face is localised (never silently)."""
    if loc is None:
        loc = localise_face(rgb)
    H, W = rgb.shape[:2]
    if loc is None:
        s = min(H, W)
        box = ((W-s)//2, (H-s)//2, (W+s)//2, (H+s)//2)
        loc = {"box": box, "confidence": 0.0, "eye_score": 0.0,
               "eye_verified": False, "skin_frac": 0.0, "solidity": 0.0,
               "n_candidates": 0, "fallback": True}
    crop = _canonical_crop(rgb, loc["box"], size)
    g = crop @ [0.299, 0.587, 0.114]
    hsv = np.asarray(Image.fromarray(crop.astype(np.uint8)).convert("HSV")).astype(float)
    regions, rn = _regions(size)
    crop_skin = skin_mask(crop)
    lbp_code = _lbp_code(g)
    resid3 = g - _box_blur(g, 1)
    resid5 = g - _box_blur(g, 2)
    lap = -4*g + np.roll(g,1,0) + np.roll(g,-1,0) + np.roll(g,1,1) + np.roll(g,-1,1)
    chan_resid = np.stack([crop[..., i] - _box_blur(crop[..., i], 1) for i in range(3)], -1)
    ela = {}
    for q in (75, 90, 95):
        buf = io.BytesIO()
        Image.fromarray(crop.astype(np.uint8)).save(buf, "JPEG", quality=q)
        buf.seek(0)
        rec = np.asarray(Image.open(buf).convert("RGB")).astype(float)
        ela[q] = np.abs(crop - rec).mean(2)
    haar = _haar_details(g)
    gx = np.gradient(g, axis=1); gy = np.gradient(g, axis=0)
    grad = np.sqrt(gx**2 + gy**2)
    dv = np.abs(np.diff(g, axis=1)); dh = np.abs(np.diff(g, axis=0))

    feats, layout = [], []
    def add(name, v):
        v = np.atleast_1d(np.asarray(v, float))
        feats.append(v); layout.append((name, len(v)))

    key = {}   # per-region scalars for explicit contrasts
    for rname, mask in regions.items():
        # colour / HSV moments (20)
        col = []
        for i in range(3):
            v = crop[..., i][mask]
            col += [v.mean()/255, v.std()/255,
                    float(((v-v.mean())**3).mean()/(v.std()**3+1e-9))]
        hue = hsv[..., 0][mask] * 2*math.pi/255
        col += [np.cos(hue).mean(), np.sin(hue).mean(),
                hsv[..., 1][mask].mean()/255, hsv[..., 1][mask].std()/255,
                hsv[..., 2][mask].mean()/255, hsv[..., 2][mask].std()/255]
        def _corr(a, b):
            if a.std() < 1e-9 or b.std() < 1e-9:
                return 0.0
            return float(np.corrcoef(a, b)[0, 1])
        cc = [_corr(crop[..., i][mask], crop[..., j][mask])
              for i, j in [(0, 1), (0, 2), (1, 2)]]
        col += [float(np.nan_to_num(c)) for c in cc]
        col += [float(crop_skin[mask].mean())]
        # 9+6+3+1 = 19
        add(f"colour_{rname}", col)
        # noise residual (16): stats + channel ratios + noise-vs-luminance
        r3, r5, lp = resid3[mask], resid5[mask], lap[mask]
        noise = [np.log(r3.std()+1e-6), np.log(np.abs(r3).mean()+1e-6),
                 np.log(np.percentile(np.abs(r3), 90)+1e-6),
                 float((r3**4).mean()/(r3.std()**4+1e-9)),
                 np.log(r5.std()+1e-6), np.log(lp.std()+1e-6),
                 np.log((r3.std()+1e-9)/(r5.std()+1e-9))]
        cs = chan_resid[mask].std(0)
        noise += [math.log((cs[0]+1e-9)/(cs[1]+1e-9)),
                  math.log((cs[2]+1e-9)/(cs[1]+1e-9)),
                  math.log(cs.mean()+1e-6)]
        lum = g[mask]
        bins = np.quantile(lum, [0, .2, .4, .6, .8, 1.0])
        per_bin = []
        for i in range(5):
            sel = (lum >= bins[i]) & (lum <= bins[i+1] if i == 4 else lum < bins[i+1])
            per_bin.append(math.log(r3[sel].std()+1e-6) if sel.sum() > 30 else math.log(r3.std()+1e-6))
        noise += per_bin
        noise += [float(np.polyfit(np.arange(5), per_bin, 1)[0])]
        add(f"noise_{rname}", noise)                       # 7+3+5+1=16
        # ELA (9)
        e = []
        for q in (75, 90, 95):
            v = ela[q][mask]
            e += [math.log(v.mean()+1e-6), math.log(v.std()+1e-6),
                  math.log(np.percentile(v, 90)+1e-6)]
        add(f"ela_{rname}", e)
        # FFT radial/anisotropy/peakiness (15)
        add(f"fft_{rname}", _fft_block(g, mask))
        # Haar detail per region, 2 levels x 3 subbands x (meanabs,std) (12)
        hb = []
        for lev, subs in enumerate(haar):
            f = 2**(lev+1)
            msmall = mask[::f, ::f][:subs[0].shape[0], :subs[0].shape[1]]
            if msmall.sum() < 20: msmall = np.ones_like(msmall)
            for sub in subs:
                v = sub[msmall]
                hb += [math.log(np.abs(v).mean()+1e-6), math.log(v.std()+1e-6)]
        add(f"haar_{rname}", hb)
        # JPEG blockiness / grid phase within region (8)
        mcol = mask[:, :-1]; mrow = mask[:-1, :]
        phase_v = [dv[:, p::8][mcol[:, p::8]].mean() if mcol[:, p::8].sum() > 20 else dv.mean()
                   for p in range(8)]
        phase_h = [dh[p::8, :][mrow[p::8, :]].mean() if mrow[p::8, :].sum() > 20 else dh.mean()
                   for p in range(8)]
        pv, ph = np.array(phase_v), np.array(phase_h)
        blk = [math.log((pv.max()+1e-9)/(np.median(pv)+1e-9)), math.log((ph.max()+1e-9)/(np.median(ph)+1e-9)),
               pv.std()/(pv.mean()+1e-9), ph.std()/(ph.mean()+1e-9),
               math.cos(2*math.pi*pv.argmax()/8), math.sin(2*math.pi*pv.argmax()/8),
               math.cos(2*math.pi*ph.argmax()/8), math.sin(2*math.pi*ph.argmax()/8)]
        add(f"jpeggrid_{rname}", blk)
        # LBP uniform histogram (10)
        add(f"lbp_{rname}", np.bincount(lbp_code[mask], minlength=10)/max(mask.sum(),1))
        key[rname] = {"noise": math.log(r3.std()+1e-6),
                      "ela90": math.log(ela[90][mask].mean()+1e-6),
                      "grad": math.log(grad[mask].mean()+1e-6),
                      "lum": g[mask].mean()/255,
                      "sat": hsv[..., 1][mask].mean()/255,
                      "haar_hh": hb[5], "resid_kurt": noise[3]}

    # boundary-ring gradient behaviour (10)
    bmask = regions["boundary"]
    yy, xx = np.mgrid[0:size, 0:size]
    radial_x = (xx/size-0.5)/0.263; radial_y = (yy/size-0.5)/0.335
    rn_len = np.sqrt(radial_x**2 + radial_y**2) + 1e-9
    radial_grad = np.abs(gx*radial_x/rn_len + gy*radial_y/rn_len)
    tang_grad = np.abs(-gx*radial_y/rn_len + gy*radial_x/rn_len)
    add("boundary_grad", [
        math.log(grad[bmask].mean()+1e-6), math.log(np.percentile(grad[bmask], 90)+1e-6),
        math.log(radial_grad[bmask].mean()+1e-6), math.log(tang_grad[bmask].mean()+1e-6),
        math.log((radial_grad[bmask].mean()+1e-6)/(tang_grad[bmask].mean()+1e-6)),
        grad[bmask].std()/(grad[bmask].mean()+1e-6),
        math.log((grad[bmask].mean()+1e-6)/(grad[regions["inner"]].mean()+1e-6)),
        math.log((grad[bmask].mean()+1e-6)/(grad[regions["background"]].mean()+1e-6)),
        float((grad[bmask] > np.percentile(grad, 90)).mean()),
        math.log(resid3[bmask].std()+1e-6)])
    # left-right symmetry of inner face (12)
    flip_g = g[:, ::-1]; flip_c = crop[:, ::-1]
    imask = regions["inner"] & regions["inner"][:, ::-1]
    left = (xx < size/2) & regions["inner"]; right = (xx >= size/2) & regions["inner"]
    sym = [np.abs(g-flip_g)[imask].mean()/255, np.abs(g-flip_g)[imask].std()/255,
           float(np.corrcoef(g[imask], flip_g[imask])[0, 1])
           if g[imask].std() > 1e-9 else 0.0]
    sym += [np.abs(crop-flip_c)[..., i][imask].mean()/255 for i in range(3)]
    sym += [math.log((resid3[left].std()+1e-9)/(resid3[right].std()+1e-9)),
            math.log((ela[90][left].mean()+1e-9)/(ela[90][right].mean()+1e-9)),
            (g[left].mean()-g[right].mean())/255,
            (hsv[..., 1][left].mean()-hsv[..., 1][right].mean())/255,
            math.log((grad[left].mean()+1e-9)/(grad[right].mean()+1e-9)),
            float(crop_skin[left].mean()-crop_skin[right].mean())]
    add("symmetry", sym)
    # explicit region contrasts (7 scalars x 3 pairs = 21)
    con = []
    for k in ["noise", "ela90", "grad", "lum", "sat", "haar_hh", "resid_kurt"]:
        con += [key["inner"][k]-key["background"][k],
                key["boundary"][k]-key["background"][k],
                key["boundary"][k]-key["inner"][k]]
    add("region_contrasts", con)
    # localisation descriptors (6) -- quality/confidence, not identity
    bw = loc["box"][2]-loc["box"][0]; bh = loc["box"][3]-loc["box"][1]
    add("localisation", [loc["confidence"], loc["eye_score"], loc["skin_frac"],
                         loc.get("solidity", 0.0), bw/max(bh, 1),
                         math.log(max(bw*bh, 1)/max(H*W, 1))])
    out = np.concatenate(feats).astype(float)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    assert layout == BLOCK_LAYOUT, layout
    assert out.shape == (FACE_DIM,), (out.shape, FACE_DIM, layout)
    return out, layout, loc

# ---------------------------------------------------------- checkpoint
def _decode_b64_f16(s, shape):
    return np.frombuffer(base64.b64decode(s), dtype="<f2").astype(np.float64).reshape(shape)


def find_checkpoint():
    env = os.environ.get("ODF_FACE_CHECKPOINT")
    candidates = [Path(env)] if env else []
    here = Path(__file__).resolve()
    candidates += [here.parents[2] / "checkpoints" / CHECKPOINT_NAME,
                   Path.cwd() / "checkpoints" / CHECKPOINT_NAME]
    for c in candidates:
        if c.is_file():
            return c
    return None


def load_checkpoint(path=None):
    """Return parsed checkpoint dict or None (never fabricates weights)."""
    p = Path(path) if path else find_checkpoint()
    if p is None or not p.is_file():
        return None
    key = (str(p), p.stat().st_mtime_ns)
    if key not in _cache:
        try:
            ck = json.loads(p.read_text())
        except Exception:
            return None
        idx = ck.get("feature_indices") or list(range(FACE_DIM))
        if ck.get("feature_dim") != FACE_DIM or not ck.get("members"):
            return None
        if len(idx) != len(ck.get("mu", [])) or len(idx) != len(ck.get("sd", [])):
            return None
        if any(not isinstance(i, int) or i < 0 or i >= FACE_DIM for i in idx):
            return None
        _cache.clear()
        _cache[key] = ck
    return _cache[key]


def _sigmoid(z):
    return 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, z))))


def _logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def _member_scores(members, x):
    scores = []
    for mem in members:
        W1 = _decode_b64_f16(mem["W1_b64_f16"], mem["W1_shape"])
        W2 = _decode_b64_f16(mem["W2_b64_f16"], mem["W2_shape"])
        h = np.maximum(0, x @ W1 + np.array(mem["b1"]))
        scores.append(_sigmoid(float(h @ W2.ravel() + mem["b2"][0])))
    return scores


def predict(ck, vector):
    """Score one 316-d feature vector with a loaded checkpoint.

    Component logits (MLP-ensemble mean, logistic regression) are
    standardised and combined with the checkpoint fusion weights,
    then Platt-calibrated -- the same schema family as audio_lfcc.
    """
    v = np.asarray(vector, dtype=np.float64)
    if v.shape != (FACE_DIM,):
        raise ValueError(f"expected {FACE_DIM}-d face vector, got {v.shape}")
    idx = ck.get("feature_indices") or list(range(FACE_DIM))
    x = np.clip((v[idx] - np.array(ck["mu"])) / np.array(ck["sd"]), -6, 6)
    member_scores = _member_scores(ck["members"], x)
    mlp = float(np.mean(member_scores))
    components = {"face_mlp": _logit(mlp)}
    logreg_z = None
    if ck.get("logreg"):
        logreg_z = float(x @ np.array(ck["logreg"]["w"]) + ck["logreg"]["b"])
        components["face_logreg"] = logreg_z
    fus = ck.get("fusion", {})
    if "weights" in fus:
        z = float(fus.get("bias", 0.0))
        for name, logit_z in components.items():
            if name in fus["weights"]:
                mu = fus.get("logit_mu", {}).get(name, 0.0)
                sd = fus.get("logit_sd", {}).get(name, 1.0) or 1.0
                z += fus["weights"][name] * (logit_z - mu) / sd
    else:
        z = components["face_mlp"]
    platt = ck.get("platt", {"a": 1.0, "b": 0.0})
    score = _sigmoid(platt["a"] * z + platt["b"])
    return {"score": score, "mlp_score": mlp,
            "member_score_std": float(np.std(member_scores)),
            "logreg_score": _sigmoid(logreg_z) if logreg_z is not None else None,
            "component_logits": components, "fused_logit": z}


def load_rgb(path, max_side=1024):
    """Load an image as float RGB (native size, capped at max_side)."""
    im = Image.open(path)
    im.load()
    rgb = im.convert("RGB")
    if max(rgb.size) > max_side:
        rgb.thumbnail((max_side, max_side))
    return np.asarray(rgb).astype(np.float32)


def analyze_face_rgb(rgb, ck=None):
    """Localise + score one RGB array.

    Returns a dict with ``face_found``; when no face is localised
    (explicit fallback) ``score`` is None -- the caller must fall
    back to heuristic evidence at lower confidence, never to an
    authentic verdict. When the checkpoint is absent ``score`` is
    also None and ``checkpoint`` is ``"missing"``.
    """
    def _gate(loc):
        # Gate: an unverified skin blob is not enough to score. A
        # skin-coloured blank fills the frame (skin_frac ~1); require
        # an eye pair or a confident, plausibly sized component.
        # Tight face chips legitimately fill the frame (area_frac
        # ~1); only a near-total skin mask without an eye pair
        # (skin-coloured blank) is rejected on skin fraction alone.
        H, W = rgb.shape[:2]
        bw = loc["box"][2] - loc["box"][0]
        bh = loc["box"][3] - loc["box"][1]
        area_frac = (bw * bh) / max(H * W, 1)
        min_bw = 0.04 * W if loc.get("yunet") else 0.12 * W
        min_area = 0.001 if loc.get("yunet") else 0.01
        return (min_area <= area_frac <= 1.0
                and bw >= min_bw
                and (loc["eye_verified"] or loc["confidence"] >= 0.50)
                and not (loc["skin_frac"] > 0.97 and not loc["eye_verified"])
                and not (area_frac > 0.98 and not loc["eye_verified"]))

    loc = localise_face(rgb)
    if loc is None or not _gate(loc):
        # YuNet fallback (optional OpenCV): recovers faces the skin
        # cascade misses instead of returning no verdict. Dev probe
        # 2026-12-31: 83/83 gate-failed dev faces recovered, dev
        # synthetic AUC 0.9853 -> 0.9867 with coverage 146/229 ->
        # 229/229 on that protocol. Without OpenCV this is a no-op.
        yloc = yunet_localise(rgb, max_width_frac=1.0)
        if yloc is not None and _gate(yloc):
            loc = yloc
    if loc is None:
        return {"face_found": False, "score": None, "fallback": True,
                "localisation_confidence": 0.0, "eye_verified": False,
                "eye_score": 0.0, "box": None, "checkpoint": "not_scored",
                "gate_reason": "no_face_localised"}
    H, W = rgb.shape[:2]
    bw = loc["box"][2] - loc["box"][0]
    if not _gate(loc):
        return {"face_found": False, "score": None, "fallback": True,
                "localisation_confidence": round(float(loc["confidence"]), 4),
                "eye_verified": bool(loc["eye_verified"]),
                "eye_score": round(float(loc["eye_score"]), 4),
                "box": [int(v) for v in loc["box"]],
                "skin_fraction": round(float(loc["skin_frac"]), 4),
                "checkpoint": "not_scored",
                "gate_reason": "localisation_below_gate"}
    vector, _layout, loc = face_features(rgb, loc=loc)
    out = {"face_found": True, "score": None, "fallback": False,
           "localisation_confidence": round(float(loc["confidence"]), 4),
           "eye_verified": bool(loc["eye_verified"]),
           "eye_score": round(float(loc["eye_score"]), 4),
           "box": [int(v) for v in loc["box"]],
           "skin_fraction": round(float(loc["skin_frac"]), 4),
           "padded_retry": bool(loc.get("padded_retry", False)),
           "localisation": "yunet" if loc.get("yunet") else "skin_cascade",
           "checkpoint": "missing"}
    if ck is None:
        ck = load_checkpoint()
    if ck is not None:
        pred = predict(ck, vector)
        score = pred["score"]
        # Dev-selected small-face calibration: whole-image downscaling
        # to <=320 px with a small localised face (box width <=120 px)
        # shifted real studio portraits toward fake (paired dev
        # FRLL logit shift +1.93); a -1.0 logit offset for exactly
        # that framing was selected on dev only. See
        # docs/competition/FACE_EXPERIMENT_LOG.md.
        cal = ck.get("small_face_calibration") or {}
        applied = bool(cal and max(rgb.shape[:2]) <= cal.get("max_image_side", 0)
                       and bw <= cal.get("max_box_width", 0))
        if applied:
            score = _sigmoid(_logit(score) + float(cal["logit_offset"]))
        out.update({"score": score, "raw_score": pred["score"],
                    "small_face_calibration_applied": applied,
                    "mlp_score": pred["mlp_score"],
                    "logreg_score": pred["logreg_score"],
                    "member_score_std": pred["member_score_std"],
                    "fused_logit": pred["fused_logit"],
                    "dev_threshold": ck.get("dev_threshold"),
                    "model": ck.get("model"), "checkpoint": "loaded"})
    return out


def analyze_face(path, ck=None):
    return analyze_face_rgb(load_rgb(path), ck=ck)
