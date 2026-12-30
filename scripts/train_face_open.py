#!/usr/bin/env python3
"""Train the still-face manipulation model on openly licensed data.

Data: ``data/face_open`` (gitignored; see its LICENCE.md) --
FRLL real (CC BY 4.0), DiM-FRLL diffusion morphs (CC BY-SA 4.0),
FairFace real (CC BY 4.0), FFHQ-CC real (per-photo CC-BY/PDM/CC0),
Syn-Vis-v0 synthetic headshots (CC0 images), self-generated local
manipulations (training diagnostics only). No FaceForensics++ /
Celeb-DF data is used; those remain the operator's licensed video
benchmark (scripts/face_quick.py).

Protocol (selection on dev + leave-one-manipulation/stratum-out
only; eval scored once at the end):
- Identity-disjoint splits. Twelve FRLL identities (and 15 Syn-Vis
  images) are reserved for the bundled sample and excluded from all
  training/selection. Remaining FRLL identities are partitioned
  54/18/18 train/dev/eval by simulated annealing on the morph pair
  graph only (no labels/features), maximising same-split morph
  pairs (train 45 pairs, dev 24, eval 29, sample 20; cross-split
  pairs excluded). A morph touches both identities, so both must
  land in the same split or the image is excluded.
- Downloaded self-generated manipulations whose source identity is
  unknown are NOT trained on (source-leakage guard). Instead local
  manipulations (splice blend, JPEG mismatch, blur/sharpen, colour
  shift, local re-encode) are generated here from train-split real
  faces only, donor within the same split, and down-weighted.
- Global augmentation controls (JPEG/resize/blur/brightness) are
  applied to train images with the label unchanged, so global
  compression alone is not learned as manipulation evidence. A
  second augmentation family downscales the whole image to
  256-640 px: without it the model partly learned source
  resolution (high-resolution FRLL real vs 256 px morphs) and
  scored downscaled real faces as fake (bundled-sample AUC 0.545
  before this fix). A 256 px whole-image diagnostic protocol is
  reported for dev/eval/sample and never trained on.
- Features: 316-d face_forensics vector minus the 6 localisation
  descriptors (310-d; localisation descriptors hurt
  leave-one-algorithm-out generalisation). Classifier: NumPy MLP
  ensemble + logistic regression, 0.8/0.2 standardised-logit
  fusion (dev-selected; equal weight let the logreg component drag
  down 256 px scores), Platt calibration, EER threshold and a
  small-face logit offset from dev only
  (protocol-balanced over base + downscaled dev copies, so the
  operating point is resolution-robust). CPU only, no torch/sklearn.
- Only faces passing the localisation gate are trained/scored;
  coverage is reported per stratum. Pooled metrics are
  domain-confounded, so headline numbers are per protocol
  (FRLL real vs morphs; FairFace/FFHQ-CC real vs Syn-Vis) and per
  stratum/algorithm.

Optional SBI augmentation (``--sbi-per-real N``, default 0 = OFF):
self-blended pseudo-fakes (opendeepfake.sbi) generated only from
train-split gate-passing real faces, N per real, family weight
SBI_WEIGHT. The 2026-12-30 experiment did not pass its predeclared
keep rule, so the shipped checkpoint was trained without it; see
docs/competition/FACE_EXPERIMENT_LOG.md. Enabling it changes the
checkpoint training_data/licence strings accordingly.

Outputs: checkpoints/face_open_ensemble.json and
benchmarks/face_open_results.json. Feature extraction is cached in
data/face_open/.face_cache.npz (delete to re-extract).
"""
from __future__ import annotations
import argparse, base64, csv, hashlib, io, json, math, re, sys, time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DATA = ROOT / "data" / "face_open"
RESERVED_IDS = ['002', '011', '034', '064', '066', '081', '097', '099',
                '100', '112', '118', '122']
TRAIN_IDS = ['001', '003', '006', '007', '009', '010', '013', '014', '016',
             '017', '019', '020', '025', '026', '027', '030', '032', '038',
             '039', '042', '043', '044', '062', '063', '067', '069', '070',
             '082', '083', '086', '087', '090', '091', '094', '102', '107',
             '113', '115', '117', '119', '120', '124', '126', '127', '129',
             '130', '131', '132', '134', '135', '136', '139', '144', '172']
DEV_IDS = ['005', '018', '021', '022', '029', '031', '041', '068', '101',
           '105', '114', '121', '123', '137', '138', '140', '143', '173']
EVAL_IDS = ['004', '008', '012', '024', '033', '036', '037', '045', '061',
            '092', '096', '103', '104', '108', '125', '128', '141', '142']
OWN_WEIGHT = 0.5
SBI_WEIGHT = 0.5  # opt-in SBI family multiplier (mirrors OWN_WEIGHT)
# Dev-selected 2026-12-30 (see scripts/recalibrate_face.py and
# docs/competition/FACE_EXPERIMENT_LOG.md): MLP-heavy fusion plus a
# small-face logit offset for small images with a small localised
# face, where downscaled real studio portraits shifted toward fake.
FUSION_WEIGHTS = {'face_mlp': 0.8, 'face_logreg': 0.2}
SMALL_FACE = {'max_image_side': 320, 'max_box_width': 120,
              'logit_offset': -1.0,
              'selection': 'dev only: box-width x offset grid, '
                           'max dev img256 balanced accuracy s.t. '
                           'dev morph/synthetic/local AUC guardrails'}


def stratum(r):
    src = r['source']
    if 'SELF-GENERATED' in src:
        return 'selfgen_dl_' + r['manipulation'].replace('self_generated_', '')
    if 'DiM' in src:
        return 'morph_' + r['manipulation'].replace('diffusion_morph_', '')
    if 'Face Research' in src:
        return 'frll_real'
    if 'FairFace' in src:
        return 'fairface_real'
    if 'FFHQ' in src:
        return 'ffhq_real'
    if 'Syn-Vis' in src:
        return 'synvis_fake'
    return 'other'


def ids_of(r):
    ident = r['identity'].strip()
    if not ident:
        return []
    return [re.sub(r'_\d+$', '', p) for p in ident.split('+')]


def hash_frac(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16) / 2**32


def assign_splits(rows):
    id_split = {}
    for i in RESERVED_IDS:
        id_split[i] = 'sample'
    for i in TRAIN_IDS:
        id_split[i] = 'train'
    for i in DEV_IDS:
        id_split[i] = 'dev'
    for i in EVAL_IDS:
        id_split[i] = 'eval'
    syn = [r for r in rows if stratum(r) == 'synvis_fake']
    syn_sample = {r['path'] for r in sorted(
        syn, key=lambda r: hash_frac('synsample' + r['path']))[:15]}
    out = []
    for r in rows:
        st, ids, split, reason = stratum(r), ids_of(r), None, ''
        if st == 'synvis_fake' and r['path'] in syn_sample:
            split = 'sample'
        elif ids and all(i in id_split for i in ids):
            ss = {id_split[i] for i in ids}
            if len(ss) == 1:
                split = ss.pop()
            else:
                split, reason = 'excluded', 'cross_split_identity'
        elif st.startswith('selfgen_dl'):
            split, reason = 'train_candidate', 'source_identity_unknown'
        else:
            f = hash_frac('split' + r['group'])
            split = 'train' if f < .6 else ('dev' if f < .8 else 'eval')
        if st.startswith('selfgen_dl') and split in ('dev', 'eval', 'sample'):
            split, reason = 'excluded', 'selfgen_never_benchmark'
        out.append({**r, 'stratum': st, 'split': split,
                    'split_reason': reason, 'ids': ids})
    return out


# ------------------------------------------------------------ extraction
def _rng_for(s):
    import numpy as np
    return np.random.default_rng(int(hashlib.sha256(s.encode()).hexdigest()[:8], 16))


def _jpeg(rgb, q):
    import numpy as np
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.clip(rgb, 0, 255).astype('uint8')).save(
        buf, 'JPEG', quality=int(q))
    buf.seek(0)
    return np.asarray(Image.open(buf).convert('RGB')).astype(float)


def _augment(rgb, rng):
    import numpy as np
    from PIL import Image, ImageEnhance, ImageFilter
    kind = rng.integers(0, 5)
    im = Image.fromarray(np.clip(rgb, 0, 255).astype('uint8'))
    if kind == 0:
        return _jpeg(rgb, rng.integers(60, 92))
    if kind == 1:
        f = rng.uniform(0.45, 0.85)
        small = im.resize((max(32, int(im.width * f)),
                           max(32, int(im.height * f))), Image.BILINEAR)
        return np.asarray(small.resize(im.size, Image.BILINEAR)).astype(float)
    if kind == 2:
        return np.asarray(im.filter(
            ImageFilter.GaussianBlur(rng.uniform(0.7, 1.8)))).astype(float)
    if kind == 3:
        im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.85, 1.15))
        im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.85, 1.15))
        return _jpeg(np.asarray(im).astype(float), rng.integers(75, 95))
    f = rng.uniform(0.6, 0.9)
    small = im.resize((max(32, int(im.width * f)),
                       max(32, int(im.height * f))), Image.BILINEAR)
    return _jpeg(np.asarray(small.resize(im.size, Image.BILINEAR)).astype(float),
                 rng.integers(65, 90))


def _manipulate(crop, box, kind, rng, donor=None):
    import numpy as np
    from PIL import Image, ImageFilter
    h, w = crop.shape[:2]
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    rx, ry = max((x1 - x0) / 2 * 0.92, 8), max((y1 - y0) / 2 * 0.92, 8)
    yy, xx = np.mgrid[0:h, 0:w]
    rn = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    alpha = np.clip((1.08 - rn) / 0.16, 0, 1)[..., None]
    im = Image.fromarray(np.clip(crop, 0, 255).astype('uint8'))
    if kind == 'splice_blend' and donor is not None:
        layer = donor.copy()
        m = alpha[..., 0] > 0.5
        if m.sum() > 50:
            layer = np.clip(layer + (crop[m].mean(0) - layer[m].mean(0)) * 0.65,
                            0, 255)
    elif kind == 'jpeg_mismatch':
        if rng.random() < 0.5:
            layer = _jpeg(crop, rng.integers(28, 45))
        else:
            outer = _jpeg(crop, rng.integers(28, 45))
            return np.clip(alpha * crop + (1 - alpha) * outer, 0, 255)
    elif kind == 'blur_sharpen':
        if rng.random() < 0.5:
            layer = np.asarray(im.filter(ImageFilter.GaussianBlur(
                rng.uniform(1.8, 3.4)))).astype(float)
        else:
            layer = np.asarray(im.filter(ImageFilter.UnsharpMask(
                radius=2, percent=int(rng.integers(140, 240)),
                threshold=2))).astype(float)
    elif kind == 'colour_shift':
        layer = crop.copy()
        layer[..., 0] *= rng.uniform(1.05, 1.13)
        layer[..., 2] *= rng.uniform(0.86, 0.95)
    else:
        layer = _jpeg(crop, rng.integers(38, 62))
    return np.clip(alpha * layer + (1 - alpha) * crop, 0, 255)


_ROWS = None


def _work(job):
    import numpy as np
    from opendeepfake.face_forensics import (_canonical_crop, face_features,
                                            load_rgb, localise_face)
    kind, idx = job[0], job[1]
    sbi_k = job[2] if len(job) > 2 else 0
    r = _ROWS[idx]
    try:
        rgb = load_rgb(DATA / r['path'])
        rng = _rng_for(kind + r['path'] + '0')
        meta = {'kind': kind, 'path': r['path'], 'label': int(r['label']),
                'stratum': r['stratum'], 'split': r['split'],
                'group': r['group'], 'ids': r['ids']}
        if kind == 'aug':
            rgb = _augment(rgb, rng)
            meta['stratum'] = r['stratum'] + '_aug'
        elif kind in ('aug2', 'img256', 'aug3'):
            import numpy as np
            from PIL import Image
            im = Image.fromarray(np.clip(rgb, 0, 255).astype('uint8'))
            if kind == 'aug2':
                target = int(rng.choice([256, 320, 384, 512, 640]))
                im.thumbnail((target, target))
                rgb = _jpeg(np.asarray(im).astype(float),
                            int(rng.integers(70, 95)))
            else:  # img256 diagnostic / aug3 training copy
                im.thumbnail((256, 256))
                canvas = Image.new('RGB', (256, 256), (128, 128, 128))
                canvas.paste(im, ((256 - im.width) // 2,
                                  (256 - im.height) // 2))
                rgb = _jpeg(np.asarray(canvas).astype(float), 90)
            meta['stratum'] = r['stratum'] + '_' + kind
        elif kind == 'sbi':
            # Opt-in only; jobs are built exclusively from train-split
            # gate-passing real faces (see extract()).
            from opendeepfake.sbi import self_blend
            if r['split'] != 'train' or int(r['label']) != 0:
                return None
            loc = localise_face(rgb)
            if loc is None:
                return None
            rng = _rng_for(f'sbi{sbi_k}' + r['path'])
            rgb, _alpha, _params = self_blend(rgb, loc['box'], rng)
            meta['stratum'] = 'sbi_' + r['stratum']
            meta['label'] = 1
            meta['sbi_index'] = int(sbi_k)
        elif kind == 'own':
            types = ['splice_blend', 'jpeg_mismatch', 'blur_sharpen',
                     'colour_shift', 'local_reencode']
            mtype = types[idx % len(types)]
            meta['stratum'] = 'own_' + mtype
            meta['label'] = 1
            loc = localise_face(rgb)
            if loc is None:
                return None
            crop = _canonical_crop(rgb, loc['box'], 256)
            donor = None
            if mtype == 'splice_blend':
                pool = [q for q in _ROWS if q['split'] == r['split']
                        and q['label'] == '0']
                for _ in range(5):
                    q = pool[rng.integers(0, len(pool))]
                    if q['path'] == r['path']:
                        continue
                    draw = load_rgb(DATA / q['path'])
                    dloc = localise_face(draw)
                    if dloc is not None:
                        donor = _canonical_crop(draw, dloc['box'], 256)
                        break
                if donor is None:
                    return None
            rgb = _jpeg(_manipulate(crop, (61, 42, 195, 214), mtype, rng,
                                    donor), 92)
        vec, _layout, loc = face_features(rgb)
        meta.update({'fallback': bool(loc['fallback']),
                     'eye_verified': bool(loc['eye_verified']),
                     'eye_score': float(loc['eye_score']),
                     'loc_conf': float(loc['confidence']),
                     'skin_frac': float(loc['skin_frac']),
                     'box': [int(v) for v in loc['box']],
                     'img_w': int(rgb.shape[1]), 'img_h': int(rgb.shape[0])})
        return vec.astype('float32'), meta
    except Exception as e:  # noqa: BLE001
        return ('ERROR', kind, r['path'], type(e).__name__, str(e)[:200])


def extract(rows, workers=2, sbi_per_real=0):
    global _ROWS
    _ROWS = rows
    cache = DATA / '.face_cache.npz'
    meta_cache = DATA / '.face_cache_meta.json'
    import numpy as np
    X0, meta0 = None, []
    if cache.is_file() and meta_cache.is_file():
        X0 = np.load(cache)['X']
        meta0 = json.loads(meta_cache.read_text())
        if any(m['kind'] == 'aug3' for m in meta0):
            if sbi_per_real > 0:
                return _extract_sbi(rows, X0, meta0, workers, sbi_per_real)
            return X0.astype(float), meta0
        print('cache upgrade: extracting aug2/img256/aug3 families', flush=True)
        jobs = []
        if not any(m['kind'] == 'aug2' for m in meta0):
            jobs += [('aug2', i) for i, r in enumerate(rows)
                     if r['split'] in ('train', 'dev', 'eval')]
            jobs += [('img256', i) for i, r in enumerate(rows)
                     if r['split'] in ('dev', 'eval', 'sample')]
        jobs += [('aug3', i) for i, r in enumerate(rows)
                 if r['split'] == 'train']
    else:
        jobs = [('base', i) for i in range(len(rows))]
        jobs += [('aug', i) for i, r in enumerate(rows)
                 if r['split'] in ('train', 'dev', 'eval')]
        jobs += [('aug2', i) for i, r in enumerate(rows)
                 if r['split'] in ('train', 'dev', 'eval')]
        jobs += [('img256', i) for i, r in enumerate(rows)
                 if r['split'] in ('dev', 'eval', 'sample')]
        jobs += [('aug3', i) for i, r in enumerate(rows)
                 if r['split'] == 'train']
        jobs += [('own', i) for i, r in enumerate(rows)
                 if r['split'] in ('train', 'dev', 'eval') and r['label'] == '0']
    print(f'extracting {len(jobs)} feature vectors...', flush=True)
    vecs, metas, errors = [], [], []
    t = time.time()
    with Pool(workers) as pool:
        for n, res in enumerate(pool.imap(_work, jobs, chunksize=8)):
            if res is None:
                continue
            if isinstance(res[0], str):
                errors.append(res)
                continue
            vecs.append(res[0])
            metas.append(res[1])
            if (n + 1) % 500 == 0:
                print(n + 1, 'elapsed', round(time.time() - t), 's', flush=True)
    if errors:
        print('extraction errors:', errors[:5])
    X = np.stack(vecs)
    if X0 is not None:
        X = np.vstack([X0, X])
        metas = meta0 + metas
    np.savez_compressed(cache, X=X)
    meta_cache.write_text(json.dumps(metas))
    if sbi_per_real > 0:
        return _extract_sbi(rows, X, metas, workers, sbi_per_real)
    return X.astype(float), metas


def _extract_sbi(rows, X0, meta0, workers, sbi_per_real):
    """Append missing SBI rows to the feature cache.

    Source pool: gate-passing base real faces in the TRAIN split only
    (identity/group splits preserved; no dev/eval/sample source).
    Existing cached SBI rows are reused; only missing (path, k) pairs
    are extracted. Cached SBI rows are ignored by training unless
    --sbi-per-real is given, so a default run is unaffected.
    """
    import numpy as np
    global _ROWS
    _ROWS = rows
    have = {(m['path'], int(m.get('sbi_index', 0)))
            for m in meta0 if m['kind'] == 'sbi'}
    row_idx = {}
    for i, r in enumerate(rows):
        row_idx.setdefault(r['path'], i)
    jobs = []
    for m in meta0:
        if (m['kind'] == 'base' and m['split'] == 'train'
                and int(m['label']) == 0 and gate(m)
                and m['path'] in row_idx):
            for k in range(sbi_per_real):
                if (m['path'], k) not in have:
                    jobs.append(('sbi', row_idx[m['path']], k))
    if not jobs:
        return X0.astype(float), meta0
    print(f'extracting {len(jobs)} SBI feature vectors '
          f'({sbi_per_real} per train real)...', flush=True)
    vecs, metas, errors = [], [], []
    with Pool(workers) as pool:
        for res in pool.imap(_work, jobs, chunksize=8):
            if res is None:
                continue
            if isinstance(res[0], str):
                errors.append(res)
                continue
            vecs.append(res[0])
            metas.append(res[1])
    if errors:
        print('SBI extraction errors:', errors[:5])
    if not vecs:
        return X0.astype(float), meta0
    X = np.vstack([X0, np.stack(vecs)])
    metas = meta0 + metas
    np.savez_compressed(DATA / '.face_cache.npz', X=X)
    (DATA / '.face_cache_meta.json').write_text(json.dumps(metas))
    return X.astype(float), metas


# --------------------------------------------------------------- models
def sigmoid(z):
    import numpy as np
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


def logit(p):
    import numpy as np
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def train_logreg(X, y, w, l2=3.0, epochs=300, lr=0.5):
    import numpy as np
    n, d = X.shape
    wgt, b = np.zeros(d), 0.0
    sw = w / w.mean()
    m, v, mb, vb = np.zeros(d), np.zeros(d), 0.0, 0.0
    for ep in range(1, epochs + 1):
        g = (sigmoid(X @ wgt + b) - y) * sw
        gw, gb = X.T @ g / n + l2 * wgt / n, g.mean()
        m, v = 0.9 * m + 0.1 * gw, 0.999 * v + 0.001 * gw ** 2
        mb, vb = 0.9 * mb + 0.1 * gb, 0.999 * vb + 0.001 * gb ** 2
        wgt -= lr * (m / (1 - 0.9 ** ep)) / (np.sqrt(v / (1 - 0.999 ** ep)) + 1e-8)
        b -= lr * (mb / (1 - 0.9 ** ep)) / (math.sqrt(vb / (1 - 0.999 ** ep)) + 1e-8)
    return wgt, b


def train_mlp(X, y, w, hidden=96, epochs=120, lr=0.003, wd=1e-3,
              dropout=0.25, noise=0.08, seed=0, batch=128):
    import numpy as np
    rng = np.random.default_rng(seed)
    n, d = X.shape
    W1 = rng.normal(0, math.sqrt(2 / d), (d, hidden)); b1 = np.zeros(hidden)
    W2 = rng.normal(0, math.sqrt(2 / hidden), (hidden, 1)); b2 = np.zeros(1)
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    prob = (w / w.mean()); prob = prob / prob.sum()
    step = 0
    for _ in range(epochs):
        idx = rng.choice(n, size=n, replace=True, p=prob)
        for s in range(0, n, batch):
            step += 1
            bi = idx[s:s + batch]
            xb = X[bi].copy(); yb = y[bi][:, None].astype(float)
            if noise > 0:
                xb = xb + rng.normal(0, noise, xb.shape)
            xb = xb * (rng.random(xb.shape) > dropout * 0.5)
            h_pre = xb @ W1 + b1
            h = np.maximum(0, h_pre)
            hmask = (rng.random(h.shape) > dropout) / (1 - dropout)
            h = h * hmask
            dz = (sigmoid(h @ W2 + b2) - yb) / len(bi)
            gW2 = h.T @ dz + wd * W2; gb2 = dz.sum(0)
            dh = (dz @ W2.T) * hmask * (h_pre > 0)
            gW1 = xb.T @ dh + wd * W1; gb1 = dh.sum(0)
            for i, g in enumerate([gW1, gb1, gW2, gb2]):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g ** 2
                params[i] -= lr * (m[i] / (1 - 0.9 ** step)) / (
                    np.sqrt(v[i] / (1 - 0.999 ** step)) + 1e-8)
            W1, b1, W2, b2 = params
    return {'W1': W1, 'b1': b1, 'W2': W2, 'b2': b2}


def mlp_predict(mem, X):
    import numpy as np
    return sigmoid(np.maximum(0, X @ mem['W1'] + mem['b1']) @ mem['W2'].ravel()
                   + mem['b2'][0])


def auc(y, s):
    import numpy as np
    y, s = np.asarray(y), np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    order = np.argsort(np.concatenate([neg, pos]))
    allv = np.concatenate([neg, pos])[order]
    ranks = np.empty(len(allv)); r = np.empty(len(allv)); i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        r[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    ranks[order] = r
    return float((ranks[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2)
                 / (len(pos) * len(neg)))


def eer_threshold(y, s, w=None):
    import numpy as np
    y, s = np.asarray(y), np.asarray(s, float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    best = (2.0, 0.5, 0.5)
    for t in np.unique(np.quantile(s, np.linspace(0, 1, 401))):
        fpr = w[(s >= t) & (y == 0)].sum() / max(w[y == 0].sum(), 1e-9)
        fnr = w[(s < t) & (y == 1)].sum() / max(w[y == 1].sum(), 1e-9)
        if abs(fpr - fnr) < best[0]:
            best = (abs(fpr - fnr), float(t), float((fpr + fnr) / 2))
    return best[2], best[1]


def metrics(y, s, thr):
    import numpy as np
    y, s = np.asarray(y), np.asarray(s, float)
    pred = (s >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    e, _ = eer_threshold(y, s)
    return {'n': int(len(y)), 'n_fake': int((y == 1).sum()),
            'n_real': int((y == 0).sum()), 'auc': round(auc(y, s), 4),
            'eer': round(e, 4), 'acc_at_dev_threshold': round((tp + tn) / max(len(y), 1), 4),
            'bal_acc_at_dev_threshold': round(0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1)), 4),
            'tpr': round(tp / max(tp + fn, 1), 4), 'tnr': round(tn / max(tn + fp, 1), 4)}


def bootstrap_ci(y, s, rounds=500, seed=42):
    import numpy as np
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    vals = []
    for _ in range(rounds):
        idx = rng.integers(0, len(y), len(y))
        if len(set(y[idx])) == 2:
            vals.append(auc(y[idx], s[idx]))
    if not vals:
        return None
    return [round(float(np.quantile(vals, 0.025)), 4),
            round(float(np.quantile(vals, 0.975)), 4)]


def gate(m):
    if m['fallback']:
        return False
    af = (m['box'][2] - m['box'][0]) * (m['box'][3] - m['box'][1]) / max(
        m['img_w'] * m['img_h'], 1)
    return (0.01 <= af <= 1.0
            and (m['box'][2] - m['box'][0]) >= 0.12 * m['img_w']
            and (m['eye_verified'] or m['loc_conf'] >= 0.50)
            and not (m['skin_frac'] > 0.97 and not m['eye_verified'])
            and not (af > 0.98 and not m['eye_verified']))


def sample_weights(meta, idx):
    import collections
    import numpy as np
    def fam(m):
        st = m['stratum'].replace('_aug', '')
        if st.startswith('morph_'):
            return 'morph'
        if st.startswith('own_'):
            return 'own'
        if st.startswith('sbi_'):
            return 'sbi'
        return st
    keys = [(meta[i]['label'], fam(meta[i])) for i in idx]
    c = collections.Counter(keys)
    return np.array([1.0 / c[k] * (OWN_WEIGHT if meta[i]['kind'] == 'own'
                                   else SBI_WEIGHT if meta[i]['kind'] == 'sbi'
                                   else 1.0)
                     for k, i in zip(keys, idx)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--members', type=int, default=8)
    ap.add_argument('--sbi-per-real', type=int, default=0,
                    help='opt-in SBI pseudo-fakes per train-split '
                         'gate-passing real face (default 0 = off; '
                         'shipped checkpoint was trained without SBI)')
    args = ap.parse_args()
    if args.sbi_per_real < 0:
        ap.error('--sbi-per-real must be >= 0')
    import numpy as np
    from opendeepfake.face_forensics import BLOCK_LAYOUT, block_slices
    rows = assign_splits(list(csv.DictReader((DATA / 'manifest.csv').open())))
    X, meta = extract(rows, workers=args.workers,
                      sbi_per_real=args.sbi_per_real)
    for m in meta:
        m['gate'] = gate(m)
    bs = block_slices()
    keep = [n for n, _ in BLOCK_LAYOUT if n != 'localisation']
    fi = np.array([i for n in keep for i in range(bs[n].start, bs[n].stop)])
    print(f'features {X.shape}, using {len(fi)}-d (no localisation block)')

    def where(pred):
        return np.array([i for i, m in enumerate(meta) if m['gate'] and pred(m)])

    def _sbi_ok(m):
        return (args.sbi_per_real > 0 and m['kind'] == 'sbi'
                and int(m.get('sbi_index', 0)) < args.sbi_per_real)
    tr = where(lambda m: m['split'] == 'train' and (
        m['kind'] in ('base', 'aug', 'aug2', 'aug3', 'own') or _sbi_ok(m)))
    mu, sd = X[tr][:, fi].mean(0), X[tr][:, fi].std(0)
    sd[sd < 1e-6] = 1.0
    def tr_x(idx):
        return np.clip((X[idx][:, fi] - mu) / sd, -6, 6)
    y_tr = np.array([meta[i]['label'] for i in tr])
    w_tr = sample_weights(meta, tr)
    n_sbi = int(sum(1 for i in tr if meta[i]['kind'] == 'sbi'))
    print(f'train n={len(tr)} (base+aug+aug2+aug3+own'
          f'{"+sbi" if n_sbi else ""}, gate-passing; sbi rows={n_sbi})')
    # Two-resolution ensemble: half the members train without the
    # 256px whole-image copies (native-resolution strength), half
    # with them (downscaled robustness); the mean logit keeps both.
    tr_native = where(lambda m: m['split'] == 'train' and (
        m['kind'] in ('base', 'aug', 'aug2', 'own') or _sbi_ok(m)))
    members = []
    for k in range(args.members):
        hidden = 96 if k % 2 == 0 else 128
        idx_k = tr_native if k < args.members // 2 else tr
        members.append(train_mlp(
            tr_x(idx_k), np.array([meta[i]['label'] for i in idx_k]),
            sample_weights(meta, idx_k), hidden=hidden,
            epochs=120, seed=100 + k))
        print(f'  mlp member {k + 1}/{args.members} hidden={hidden} '
              f'{"native" if k < args.members // 2 else "downscaled"}',
              flush=True)
    lw, lb = train_logreg(tr_x(tr), y_tr, w_tr, l2=3.0)

    def components(idx):
        mlp = np.mean([mlp_predict(m, tr_x(idx)) for m in members], axis=0)
        lr = sigmoid(tr_x(idx) @ lw + lb)
        return {'face_mlp': logit(mlp), 'face_logreg': logit(lr)}, mlp, lr

    # Dev-only fusion statistics, Platt, threshold (protocol-balanced).
    dev = where(lambda m: m['split'] == 'dev' and m['kind'] in ('base', 'aug2', 'img256'))
    comp_dev, _, _ = components(dev)
    logit_mu = {k: float(v.mean()) for k, v in comp_dev.items()}
    logit_sd = {k: float(v.std() or 1.0) for k, v in comp_dev.items()}
    def fused_z(idx):
        comp, _, _ = components(idx)
        return sum(FUSION_WEIGHTS[k] * (comp[k] - logit_mu[k]) / logit_sd[k]
                   for k in comp)
    z_dev = fused_z(dev)
    y_dev = np.array([meta[i]['label'] for i in dev])
    # Protocol-balanced weights: morph protocol and synvis protocol equal.
    w_dev = np.zeros(len(dev))
    for pred in (lambda m: m['stratum'].startswith(('frll_real', 'morph_')),
                 lambda m: m['stratum'].startswith(('synvis_fake', 'fairface_real', 'ffhq_real'))):
        sel = [j for j, i in enumerate(dev) if pred(meta[i])]
        for j in sel:
            w_dev[j] += 1.0 / max(len(sel), 1)
    # Platt: logistic regression on z_dev (1-d).
    pw, pb = train_logreg(z_dev[:, None], y_dev, w_dev, l2=0.01, epochs=300)
    platt = {'a': float(pw[0]), 'b': float(pb)}
    def apply_small_face(s, idx):
        s = np.array(s, dtype=float)
        for j, i in enumerate(idx):
            m = meta[i]
            if (max(m['img_w'], m['img_h']) <= SMALL_FACE['max_image_side']
                    and (m['box'][2] - m['box'][0])
                    <= SMALL_FACE['max_box_width']):
                s[j] = sigmoid(logit(s[j]) + SMALL_FACE['logit_offset'])
        return s
    s_dev = apply_small_face(sigmoid(platt['a'] * z_dev + platt['b']), dev)
    _, thr = eer_threshold(y_dev, s_dev, w_dev)
    print(f'dev platt={platt} threshold={thr:.4f}')

    def score(idx):
        return apply_small_face(
            sigmoid(platt['a'] * fused_z(idx) + platt['b']), idx)

    def protocol(idx, s, name):
        def sub(pred):
            k = [j for j, i in enumerate(idx) if pred(meta[i])]
            if not k or len({meta[idx[j]]['label'] for j in k}) < 2:
                return None
            y = [meta[idx[j]]['label'] for j in k]
            ss = [s[j] for j in k]
            out = metrics(y, ss, thr)
            out['auc_bootstrap_ci95'] = bootstrap_ci(y, ss)
            return out
        return {
            'morph_frll_vs_dim': sub(lambda m: m['kind'] == 'base' and (
                m['stratum'] == 'frll_real' or m['stratum'].startswith('morph_'))),
            'synthetic_fairface_ffhq_vs_synvis': sub(lambda m: m['kind'] == 'base' and (
                m['stratum'] == 'synvis_fake' or m['stratum'] in ('fairface_real', 'ffhq_real'))),
            'own_local_manipulation': sub(lambda m: m['kind'] == 'own' or (
                m['kind'] == 'base' and m['label'] == 0)),
            'augmented_robustness': sub(lambda m: m['kind'] in ('aug', 'aug2')),
            'img256_whole_image_diagnostic': sub(lambda m: m['kind'] == 'img256'),
        }

    results = {'protocol': 'identity-disjoint still-face; dev selection/calibration; '
                           'eval scored once; per-protocol metrics (pooled is domain-confounded)',
               'feature_dim_used': int(len(fi)), 'own_weight': OWN_WEIGHT,
               'train_n': int(len(tr)),
               **({'sbi_per_real': args.sbi_per_real, 'sbi_train_rows': n_sbi,
                   'sbi_weight': SBI_WEIGHT} if n_sbi else {}),
               'dev_threshold': round(float(thr), 4),
               'platt': platt}
    for split in ('dev', 'eval', 'sample'):
        idx = where(lambda m, split=split: m['split'] == split)
        s = score(idx)
        results[split] = protocol(idx, s, split)
        print(split, json.dumps(results[split], indent=1))
        # Per-stratum coverage + mean score (base only).
        per = {}
        base_all = [m for m in meta if m['split'] == split and m['kind'] == 'base']
        score_by_path = {meta[i]['path']: float(s[j]) for j, i in enumerate(idx)
                         if meta[i]['kind'] == 'base'}
        for st in sorted({m['stratum'] for m in base_all}):
            sel = [m for m in base_all if m['stratum'] == st]
            ok = [m for m in sel if m['gate']]
            per[st] = {'n': len(sel), 'scored': len(ok),
                       'coverage': round(len(ok) / max(len(sel), 1), 4),
                       'mean_score': (round(float(np.mean(
                           [score_by_path[m['path']] for m in ok])), 4) if ok else None),
                       'acc_at_dev_threshold': (round(float(np.mean([
                           (score_by_path[m['path']] >= thr) == bool(m['label'])
                           for m in ok])), 4) if ok else None)}
        results[split + '_per_stratum'] = per
    # Per-algorithm morph AUC on eval.
    ev = where(lambda m: m['split'] == 'eval' and m['kind'] == 'base')
    s_ev = score(ev)
    per_algo = {}
    for algo in ('dim_a', 'dim_c', 'fast_dim', 'fast_dim_ode',
                 'greedy_dim', 'greedy_dim_s'):
        k = [j for j, i in enumerate(ev) if meta[i]['stratum'] in
             ('frll_real', 'morph_' + algo)]
        per_algo[algo] = metrics([meta[ev[j]]['label'] for j in k],
                                 [s_ev[j] for j in k], thr)
    results['eval_per_morph_algorithm'] = per_algo
    # OOD / inconclusive trade-off on eval (band from dev quantiles).
    lo = float(np.quantile(s_dev[y_dev == 0], 0.90))
    hi = float(np.quantile(s_dev[y_dev == 1], 0.10))
    if lo > hi:
        lo, hi = hi, lo
    y_ev = np.array([meta[i]['label'] for i in ev])
    decided = (s_ev < lo) | (s_ev > hi)
    results['inconclusive_band_from_dev'] = {
        'band': [round(lo, 4), round(hi, 4)],
        'eval_inconclusive_frac': round(float(1 - decided.mean()), 4),
        'eval_decided_error': (round(float(np.mean(
            (s_ev[decided] >= thr).astype(int) != y_ev[decided])), 4)
            if decided.any() else None),
        'eval_error_no_rejection': round(float(np.mean(
            (s_ev >= thr).astype(int) != y_ev)), 4)}
    print('inconclusive', results['inconclusive_band_from_dev'])

    def enc(arr):
        return base64.b64encode(arr.astype('<f2').tobytes()).decode()
    ck = {
        'model': 'face-open-ensemble-1.1.0',
        'version': '1.1.0',
        'feature_dim': 316,
        'feature_indices': [int(i) for i in fi],
        'mu': [round(float(v), 6) for v in mu],
        'sd': [round(float(v), 6) for v in sd],
        'members': [{'W1_b64_f16': enc(m['W1']), 'W1_shape': list(m['W1'].shape),
                     'b1': [round(float(v), 6) for v in m['b1']],
                     'W2_b64_f16': enc(m['W2']), 'W2_shape': list(m['W2'].shape),
                     'b2': [round(float(m['b2'][0]), 6)]} for m in members],
        'logreg': {'w': [round(float(v), 6) for v in lw], 'b': round(float(lb), 6)},
        'fusion': {'weights': FUSION_WEIGHTS,
                   'bias': 0.0, 'logit_mu': logit_mu, 'logit_sd': logit_sd},
        'platt': platt,
        'dev_threshold': round(float(thr), 4),
        'inconclusive_band': [round(lo, 4), round(hi, 4)],
        'small_face_calibration': SMALL_FACE,
        'training_data': 'FRLL real (CC BY 4.0), DiM-FRLL morphs (CC BY-SA 4.0), '
                         'FairFace real (CC BY 4.0), FFHQ-CC real (per-photo '
                         'CC-BY/PDM/CC0), Syn-Vis synthetic (CC0), self-generated '
                         'local manipulations of train-split reals (down-weighted), '
                         'global augmentation controls; identity-disjoint splits',
        'licence_note': 'Checkpoint trained only on openly licensed data above; '
                        'no FaceForensics++/Celeb-DF data. Sample morph images in '
                        'samples/face_sample remain CC BY-SA 4.0.',
        'eval_metrics': results['eval'],
        'dev_metrics': results['dev'],
        'limitations': 'Still-face morph/synthetic/local-manipulation evidence only; '
                       'NOT benchmarked on FaceForensics++/Celeb-DF face-swap video; '
                       'frontal-face localisation gate (coverage per stratum in '
                       'benchmarks/face_open_results.json); pooled metrics are '
                       'domain-confounded; score is evidence, never proof.',
    }
    ck_path = ROOT / 'checkpoints' / 'face_open_ensemble.json'
    ck_path.write_text(json.dumps(ck))
    res_path = ROOT / 'benchmarks' / 'face_open_results.json'
    res_path.write_text(json.dumps(results, indent=2))
    print(f'wrote {ck_path} ({ck_path.stat().st_size} bytes)')
    print(f'wrote {res_path}')


if __name__ == '__main__':
    main()
