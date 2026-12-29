"""Trained audio spoofing model (NumPy MLP ensembles + logreg stacking).

Front ends (both utterance-pooled, CPU/NumPy only):
- LFCC: 64 linear triangular filters over 0-8 kHz, log energies, DCT to
  20 coefficients plus delta/delta-delta; voiced-frame mean/std, band
  statistics and cepstral percentiles give a 224-d vector.
- Extra (439-d): CQCC-like constant-Q cepstra (48 log-spaced filters,
  DCT-20 + deltas), MFCC-style mel cepstra, octave-subband
  flatness/centroid/energy statistics, spectral slope, low-energy
  ("silence") frame spectrum, phase-deviation statistics, band-energy
  modulation spectrum, temporal autocorrelations and utterance-thirds
  cepstral contrasts. The silence/thirds/modulation blocks carry much
  of the unseen-attack generalisation (see benchmark doc ablation).

Classifiers (trained in ``scripts/train_audio_lfcc.py`` on ASVspoof
2019 LA, ODC-By 1.0): MLP ensembles on each front end, a logistic
regression on the extra vector, and the 9-feature DSP logistic
regression. Component logits are standardised and combined with
leave-one-attack-out stacking weights (held attack + held bonafide
speakers on the train partition), then Platt-calibrated with an EER
threshold from the official dev partition only.

This is a genuinely trained classifier, but a small one: it is not
AASIST/RawNet2/wav2vec, was trained on English TTS/VC spoofing data,
and its measured accuracy is reported in
``docs/competition/BENCHMARK_RESULTS.md``. Scores are evidence
indicators, never proof.
"""
from __future__ import annotations
import base64, json, math, os
from pathlib import Path

FEATURE_DIM = 224
EXTRA_DIM = 439
CHECKPOINT_NAME = "audio_lfcc_mlp_asvspoof2019.json"
_cache: dict = {}

def _resample(x, sr, target=16000):
    import numpy as np
    if sr == target:
        return x
    n = max(1, int(round(len(x) * target / sr)))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)


def lfcc_pooled(x, sr=16000):
    """224-d pooled LFCC feature vector for mono float samples in [-1, 1]."""
    import numpy as np
    x = _resample(np.asarray(x, dtype=np.float64), int(sr))
    if len(x) == 0:
        raise ValueError("empty audio")
    x = np.append(x[0], x[1:] - 0.97 * x[:-1])  # pre-emphasis
    W, H = 400, 160  # 25 ms window, 10 ms hop at 16 kHz
    if len(x) < W:
        x = np.pad(x, (0, W - len(x)))
    idx = np.arange(0, len(x) - W + 1, H)
    fr = np.stack([x[i:i + W] for i in idx]) * np.hanning(W)
    spec = np.abs(np.fft.rfft(fr, n=512, axis=1)) ** 2
    freqs = np.fft.rfftfreq(512, 1 / 16000)
    nf = 64
    pts = np.linspace(0, 8000, nf + 2)
    fb = np.zeros((nf, len(freqs)))
    for i in range(nf):
        lo, ce, hi = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.clip(np.minimum((freqs - lo) / max(ce - lo, 1),
                                   (hi - freqs) / max(hi - ce, 1)), 0, 1)
    loge = np.log(spec @ fb.T + 1e-12)
    k = np.arange(20)[:, None]
    n = np.arange(nf)[None, :]
    dct = np.cos(np.pi * k * (2 * n + 1) / (2 * nf)) * math.sqrt(2 / nf)
    dct[0] *= 1 / math.sqrt(2)
    cep = loge @ dct.T

    def delta(c):
        d = np.zeros_like(c)
        if len(c) > 2:
            d[1:-1] = (c[2:] - c[:-2]) / 2
            d[0] = c[1] - c[0]
            d[-1] = c[-1] - c[-2]
        return d

    d1, d2 = delta(cep), delta(delta(cep))
    energy = np.log((fr ** 2).mean(axis=1) + 1e-12)
    thr = max(energy.max() - 3.0, np.percentile(energy, 40))
    m = energy >= thr
    if m.sum() < 10:
        m = np.ones(len(energy), bool)
    feats = []
    for c in (cep, d1, d2):
        v = c[m]
        feats += [v.mean(0), v.std(0)]
    lb = loge[m][:, ::2]
    feats += [lb.mean(0), lb.std(0)]
    feats += [np.percentile(cep[m], 10, axis=0), np.percentile(cep[m], 90, axis=0)]
    out = np.concatenate(feats).astype(np.float64)
    assert out.shape == (FEATURE_DIM,), out.shape
    return out



def _frame_stack(x, W=400, H=160):
    import numpy as np
    if len(x) < W:
        x = np.pad(x, (0, W - len(x)))
    idx = np.arange(0, len(x) - W + 1, H)
    return np.stack([x[i:i + W] for i in idx])


def extra_pooled(x, sr=16000):
    """439-d CQCC-like + subband/silence/phase/modulation pooled vector.

    Block layout: CQCC cepstra 0:120, CQCC log-energies 120:168,
    MFCC 168:220, octave subbands 220:268, spectral slope 268:270,
    low-energy spectrum 270:304, energy 304:307, phase 307:341,
    modulation 341:381, autocorrelation 381:399, thirds 399:439.
    """
    import numpy as np

    x = _resample(np.asarray(x, dtype=np.float64), int(sr))
    if len(x)==0: raise ValueError("empty")
    xp=np.append(x[0],x[1:]-0.97*x[:-1])
    fr=_frame_stack(xp)*np.hanning(400)
    spec=np.fft.rfft(fr,n=512,axis=1); mag=np.abs(spec); power=mag**2
    freqs=np.fft.rfftfreq(512,1/16000); logp=np.log(power+1e-12)
    energy=np.log((fr**2).mean(1)+1e-12)
    thr=max(energy.max()-3.0,np.percentile(energy,40)); m=energy>=thr
    if m.sum()<10: m=np.ones(len(energy),bool)
    feats=[]
    centers=np.exp(np.linspace(np.log(100),np.log(7800),48))
    fb=np.zeros((48,len(freqs)))
    for i,c in enumerate(centers):
        lo=centers[i-1] if i>0 else c/1.1; hi=centers[i+1] if i<47 else c*1.1
        fb[i]=np.clip(np.minimum((freqs-lo)/max(c-lo,1),(hi-freqs)/max(hi-c,1)),0,1)
    loge=np.log(power@fb.T+1e-12)
    k=np.arange(20)[:,None]; n=np.arange(48)[None,:]
    dct=np.cos(np.pi*k*(2*n+1)/(2*48))*math.sqrt(2/48); dct[0]*=1/math.sqrt(2)
    cep=loge@dct.T
    def delta(c):
        d=np.zeros_like(c)
        if len(c)>2: d[1:-1]=(c[2:]-c[:-2])/2; d[0]=c[1]-c[0]; d[-1]=c[-1]-c[-2]
        return d
    for c in (cep,delta(cep),delta(delta(cep))):
        feats+=[c[m].mean(0),c[m].std(0)]
    feats+=[loge[m].mean(0)[::2],loge[m].std(0)[::2]]
    def mel(f): return 2595*math.log10(1+f/700)
    def inv(v): return 700*(10**(v/2595)-1)
    pts=np.array([inv(v) for v in np.linspace(mel(20),mel(8000),28)])
    mfb=np.zeros((26,len(freqs)))
    for i in range(26):
        lo,ce,hi=pts[i],pts[i+1],pts[i+2]
        mfb[i]=np.clip(np.minimum((freqs-lo)/max(ce-lo,1),(hi-freqs)/max(hi-ce,1)),0,1)
    mloge=np.log(power@mfb.T+1e-12)
    k13=np.arange(13)[:,None]; n26=np.arange(26)[None,:]
    dct13=np.cos(np.pi*k13*(2*n26+1)/(2*26))*math.sqrt(2/26); dct13[0]*=1/math.sqrt(2)
    mcep=mloge@dct13.T
    for c in (mcep,delta(mcep)):
        feats+=[c[m].mean(0),c[m].std(0)]
    bands=[(0,250),(250,500),(500,1000),(1000,2000),(2000,3000),(3000,4000),(4000,5500),(5500,8000)]
    sub=[]; tot=power[m].sum(1)+1e-12
    for lo,hi in bands:
        sel=(freqs>=lo)&(freqs<hi); p=power[m][:,sel]+1e-12
        flat=np.exp(np.log(p).mean(1))/p.mean(1)
        cent=(p*freqs[sel]).sum(1)/p.sum(1)/max(hi,1)
        sub+=[np.log(p.sum(1)/tot).mean(),np.log(p.sum(1)/tot).std(),flat.mean(),flat.std(),cent.mean(),cent.std()]
    feats.append(np.array(sub))
    ms=logp[m].mean(0); sel=(freqs>=100)&(freqs<=8000)
    feats.append(np.array([np.polyfit(np.log(freqs[sel]),ms[sel],1)[0],ms[sel].std()]))
    low=energy<=np.percentile(energy,20)
    feats+=[logp[low].mean(0)[::16],logp[low].std(0)[::16]]
    feats.append(np.array([energy.std(),np.percentile(energy,90)-np.percentile(energy,10),m.mean()]))
    phase=np.angle(spec); dphase=np.diff(np.unwrap(phase,axis=0),axis=0)
    expected=2*np.pi*freqs*160/16000
    dev=np.abs((dphase-expected+np.pi)%(2*np.pi)-np.pi); w=mag[1:]
    feats+=[(dev*w).sum(0)[::16]/(w.sum(0)[::16]+1e-9),dev.std(0)[::16]]
    band_e=np.array([np.log(power[:,(freqs>=lo)&(freqs<hi)].sum(1)+1e-12) for lo,hi in bands]).T
    if len(band_e)>=32:
        be=band_e-band_e.mean(0)
        mspec=np.abs(np.fft.rfft(be*np.hanning(len(be))[:,None],axis=0))**2
        mf=np.fft.rfftfreq(len(be),d=0.01); mod=[]
        for lo,hi in [(0.5,2),(2,4),(4,8),(8,16),(16,32)]:
            s=(mf>=lo)&(mf<hi); mod.append(np.log(mspec[s].mean(0)+1e-12) if s.any() else np.zeros(8))
        ac=[]
        for sig in [energy,cep[:,0],cep[:,1]]:
            s=sig-sig.mean(); denom=(s*s).sum()+1e-12
            ac+=[float((s[:-lag]*s[lag:]).sum()/denom) for lag in (1,3,5,10,20,50) if lag<len(s)]
        feats.append(np.concatenate(mod)); feats.append(np.array(ac))
    else:
        feats.append(np.zeros(40)); feats.append(np.zeros(18))
    T=len(cep); t1,t2=T//3,2*T//3
    if t1>2:
        feats.append(cep[:t1].mean(0)-cep[t2:].mean(0)); feats.append(np.abs(delta(cep)).mean(0))
    else:
        feats.append(np.zeros(20)); feats.append(np.zeros(20))
    return np.concatenate([np.atleast_1d(f).astype(float) for f in feats])


def _decode_b64_f16(s, shape):
    import numpy as np
    return np.frombuffer(base64.b64decode(s), dtype="<f2").astype(np.float64).reshape(shape)


def find_checkpoint():
    env = os.environ.get("ODF_AUDIO_CHECKPOINT")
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
        ck = json.loads(p.read_text())
        if ck.get("feature_dim") != FEATURE_DIM or not ck.get("members"):
            return None
        if ck.get("extra") and ck.get("extra_dim") != EXTRA_DIM:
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
    import numpy as np
    scores = []
    for mem in members:
        W1 = _decode_b64_f16(mem["W1_b64_f16"], mem["W1_shape"])
        W2 = _decode_b64_f16(mem["W2_b64_f16"], mem["W2_shape"])
        h = np.maximum(0, x @ W1 + np.array(mem["b1"]))
        scores.append(_sigmoid(float(h @ W2.ravel() + mem["b2"][0])))
    return scores


def predict(ck, pooled, dsp_features=None, extra=None):
    """Score one utterance. Returns component + fused calibrated score.

    ``extra`` is the 439-d :func:`extra_pooled` vector; when omitted
    (legacy callers / legacy checkpoint) the extra components are
    dropped from the stacking sum and the remaining components are
    used, so the score stays defined but is not the benchmarked one.
    """
    import numpy as np
    x = np.clip((np.asarray(pooled, dtype=np.float64) - np.array(ck["mu"]))
                / np.array(ck["sd"]), -6, 6)
    member_scores = _member_scores(ck["members"], x)
    mlp = float(np.mean(member_scores))
    components = {"lfcc_mlp": _logit(mlp)}
    extra_mlp = extra_logreg_z = None
    extra_std = None
    if extra is not None and ck.get("extra"):
        e = ck["extra"]
        xe = np.clip((np.asarray(extra, dtype=np.float64) - np.array(e["mu"]))
                     / np.array(e["sd"]), -6, 6)
        escores = _member_scores(e["members"], xe)
        extra_mlp = float(np.mean(escores))
        extra_std = float(np.std(escores))
        components["extra_mlp"] = _logit(extra_mlp)
        if e.get("logreg"):
            extra_logreg_z = float(xe @ np.array(e["logreg"]["w"])
                                   + e["logreg"]["b"])
            components["extra_logreg"] = extra_logreg_z
    dsp_z = None
    if dsp_features is not None and ck.get("dsp"):
        d = ck["dsp"]
        xd = np.array([float(dsp_features[k]) for k in d["features"]])
        xd = np.clip((xd - np.array(d["mu"])) / np.array(d["sd"]), -6, 6)
        dsp_z = float(xd @ np.array(d["w"]) + d["b"])
        components["dsp_logreg"] = dsp_z
    fus = ck.get("fusion", {})
    if "weights" in fus:  # stacking format: standardised component logits
        z = float(fus.get("bias", 0.0))
        for name, logit_z in components.items():
            if name in fus["weights"]:
                mu = fus.get("logit_mu", {}).get(name, 0.0)
                sd = fus.get("logit_sd", {}).get(name, 1.0) or 1.0
                z += fus["weights"][name] * (logit_z - mu) / sd
    else:  # legacy w_mlp/w_dsp format
        z = fus.get("w_mlp", 1.0) * components["lfcc_mlp"] + fus.get("bias", 0.0)
        if dsp_z is not None:
            z += fus.get("w_dsp", 0.0) * dsp_z
    platt = ck.get("platt", {"a": 1.0, "b": 0.0})
    score = _sigmoid(platt["a"] * z + platt["b"])
    return {"score": score, "lfcc_mlp_score": mlp,
            "member_score_std": float(np.std(member_scores)),
            "extra_mlp_score": extra_mlp,
            "extra_member_score_std": extra_std,
            "extra_logreg_score": (_sigmoid(extra_logreg_z)
                                   if extra_logreg_z is not None else None),
            "dsp_logreg_score": _sigmoid(dsp_z) if dsp_z is not None else None,
            "component_logits": components,
            "fused_logit": z}
