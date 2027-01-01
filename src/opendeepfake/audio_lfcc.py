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
2019 LA, ODC-By 1.0): MLP ensembles on the LFCC, extra and phys
front ends, plus a one-class bona-fide member on the phys vector
(bona-fide-only scaler + PCA-64 + diagonal GMM with k=2; its raw
negative mean log-likelihood per dimension is higher for spoof-like
audio and is standardised like the other components, not treated as
a logit). The extra-vector logistic regression and the 9-feature DSP
logistic regression remain in the checkpoint with zero fusion
weight. The four kept components are combined with equal
standardised weights selected by train leave-one-attack-out + dev
only, then Platt-calibrated with an EER threshold from the official
dev partition only. Legacy checkpoints without ``phys_oc`` keep
working with their original component set and weights.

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
PHYS_DIM = 204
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



# --- phys front end (204-d): prosody/harmonic/LPC/spectral-shape/
# band/pause-envelope statistics targeting voice-conversion and TTS
# artefacts not covered by the extra front end. Utterance-pooled,
# NumPy only; see docs/competition/BENCHMARK_RESULTS.md.
def _phys_stats(a, qs=(10,50,90)):
    import numpy as np
    a=np.asarray(a,float); a=a[np.isfinite(a)]
    if len(a)==0: return np.zeros(2+len(qs))
    return np.concatenate([[a.mean(),a.std()],np.percentile(a,qs)])

def _phys_runs(mask):
    import numpy as np
    if len(mask)==0: return np.array([])
    d=np.diff(np.concatenate([[0],mask.view(np.int8),[0]]))
    starts=np.where(d==1)[0]; ends=np.where(d==-1)[0]
    return (ends-starts).astype(float)

def phys_pooled(x, sr=16000):
    import numpy as np
    x=np.asarray(x,np.float32)
    if sr!=16000:
        n=max(1,int(round(len(x)*16000/sr))); x=np.interp(np.linspace(0,len(x)-1,n),np.arange(len(x)),x).astype(np.float32)
    if len(x)<512: x=np.pad(x,(0,512-len(x)))
    W,H=512,160
    idx=np.arange(0,len(x)-W+1,H)
    fr=np.stack([x[i:i+W] for i in idx])          # T x 512 raw float32
    T=len(fr); dur=len(x)/16000
    ms=(fr.astype(np.float64)**2).mean(1)+1e-12; energy=np.log(ms); rms=np.sqrt(ms)
    thr=max(energy.max()-3.0,np.percentile(energy,40)); m=energy>=thr
    if m.sum()<10: m=np.ones(T,bool)
    low=energy<=np.percentile(energy,20)
    frw=fr*np.hanning(W).astype(np.float32)
    spec=np.fft.rfft(frw,n=1024,axis=1); mag=np.abs(spec); power=mag**2+1e-18
    freqs=np.fft.rfftfreq(1024,1/16000)
    feats=[]; names=[]
    def add(name,v):
        v=np.atleast_1d(np.asarray(v,float)); feats.append(v); names.extend([name]*len(v))

    # ---- pitch via autocorrelation (FFT, n=1024 exact for lags<512) ----
    frd=fr-fr.mean(1,keepdims=True)
    F=np.fft.rfft(frd,n=1024,axis=1)
    ac=np.fft.irfft(F*np.conj(F),n=1024,axis=1)[:,:400].astype(np.float64)
    acn=ac/(ac[:,[0]]+1e-12)
    lag_lo,lag_hi=40,320
    seg=acn[:,lag_lo:lag_hi+1]
    lag=seg.argmax(1)+lag_lo; rpeak=seg.max(1)
    f0=16000.0/lag; logf0=np.log(f0)
    vp=m&(rpeak>0.35)
    if vp.sum()<10: vp=m
    add("f0",_phys_stats(logf0[vp]))
    d=np.diff(logf0[vp]) if vp.sum()>2 else np.array([0.])
    add("f0_delta",[np.abs(d).mean(),d.std(),np.percentile(np.abs(d),90),
                    (np.abs(d)>0.5).mean(),(np.abs(d)>0.2).mean()])
    d2=np.diff(logf0[vp],2) if vp.sum()>3 else np.array([0.])
    add("f0_delta2",[np.abs(d2).mean(),d2.std()])
    lf=logf0.copy(); lf[~vp]=np.nan
    th=[np.nanmean(lf[i*T//3:(i+1)*T//3]) if np.isfinite(lf[i*T//3:(i+1)*T//3]).any() else np.nanmean(logf0[vp]) for i in range(3)]
    add("f0_thirds",[th[2]-th[0],th[1]-th[0],np.std(th)])
    s=logf0[vp]-logf0[vp].mean(); den=(s*s).sum()+1e-12
    add("f0_ac",[float((s[:-l]*s[l:]).sum()/den) if len(s)>l else 0. for l in (1,3,5,10,20)])
    add("voiced_frac",[vp.mean(),m.mean(),(rpeak[m]>0.6).mean()])
    per=1.0/f0; both=vp[:-1]&vp[1:]
    jit=np.abs(np.diff(per))[both]/(per[:-1][both]+1e-9) if both.sum()>2 else np.array([0.])
    add("jitter",_phys_stats(jit,qs=(50,90)))
    shim=np.abs(np.diff(rms))[both]/(rms[:-1][both]+1e-9) if both.sum()>2 else np.array([0.])
    add("shimmer",_phys_stats(shim,qs=(50,90)))
    add("rms_voiced_cv",[rms[vp].std()/(rms[vp].mean()+1e-9)])
    r=np.clip(rpeak,0.01,0.99); hnr=10*np.log10(r/(1-r))
    add("hnr_voiced",_phys_stats(hnr[vp]))
    add("hnr_low",[hnr[low].mean(),hnr[low].std(),rpeak[low].mean()])
    add("rpeak_voiced",_phys_stats(rpeak[vp],qs=(10,90)))

    # ---- harmonic structure on voiced-pitch frames (cap 160) ----
    vi=np.where(vp)[0]
    if len(vi)>160: vi=vi[np.linspace(0,len(vi)-1,160).astype(int)]
    ks=np.arange(1,9)
    hf=np.outer(f0[vi],ks)
    bins=np.clip(np.round(hf/15.625).astype(int),1,512)
    hmag=np.take_along_axis(mag[vi],bins,axis=1)+1e-9
    ibins=np.clip(np.round((hf+0.5*f0[vi][:,None])/15.625).astype(int),1,512)
    imag=np.take_along_axis(mag[vi],ibins,axis=1)+1e-9
    lh=np.log(hmag.astype(np.float64))
    add("H1_H2",_phys_stats(lh[:,0]-lh[:,1],qs=(10,90)))
    add("H1_H3",[(lh[:,0]-lh[:,2]).mean(),(lh[:,0]-lh[:,2]).std()])
    odd=lh[:,[0,2,4,6]]; even=lh[:,[1,3,5,7]]
    add("odd_even",[(odd.mean(1)-even.mean(1)).mean(),(odd.mean(1)-even.mean(1)).std()])
    lk=np.log(ks); w_slope=(lk-lk.mean())/((lk-lk.mean())**2).sum()
    slope=lh@w_slope
    add("harm_slope",_phys_stats(slope,qs=(10,90)))
    hir=np.log(hmag/imag)
    add("harm_inter",[hir.mean(),hir.std(),hir[:,:4].mean(),hir[:,4:].mean()])
    sub_bins=np.clip(np.round((f0[vi]/2)/15.625).astype(int),1,512)
    submag=mag[vi][np.arange(len(vi)),sub_bins]+1e-9
    add("subharm",[np.log(submag/hmag[:,0]).mean(),np.log(submag/hmag[:,0]).std()])
    cep=np.fft.irfft(np.log(power[vi[::2]]),n=1024,axis=1)
    q=cep[:,40:320]; add("cep_peak",[q.max(1).mean(),q.max(1).std(),(q.max(1)-q.mean(1)).mean()])

    # ---- LPC (order 10) from autocorrelation, voiced frames ----
    P=10
    acv=ac[vi]
    ii=np.abs(np.arange(P)[:,None]-np.arange(P)[None,:])
    R=acv[:,ii]+np.eye(P)[None]*(acv[:,0][:,None,None]*1e-4+1e-12)
    rhs=acv[:,1:P+1]
    try:
        a=np.linalg.solve(R,rhs[:,:,None])[:,:,0]
    except np.linalg.LinAlgError:
        a=np.zeros((len(vi),P))
    resid_ratio=np.clip(1-(a*rhs).sum(1)/(acv[:,0]+1e-12),1e-6,1)
    add("lpc_resid",_phys_stats(np.log(resid_ratio)))
    add("lpc_coef_mean",a.mean(0))
    add("lpc_coef_std",a.std(0))
    add("lpc_coef_delta",np.abs(np.diff(a,axis=0)).mean(0) if len(a)>1 else np.zeros(P))
    A=np.fft.rfft(np.concatenate([[1.],-a.mean(0)]),n=512)
    env=-np.log(np.abs(A)+1e-9); ef=np.fft.rfftfreq(512,1/16000)
    add("lpc_env",[env.mean(),env.std(),ef[np.argmax(env)]/1000.,
                   env[(ef>300)&(ef<1000)].mean()-env[(ef>3000)&(ef<6000)].mean(),
                   env.max()-np.median(env)])

    # ---- spectral shape percentiles ----
    pn=power/power.sum(1,keepdims=True)
    cent=(pn*freqs).sum(1)
    bw=np.sqrt((pn*(freqs-cent[:,None])**2).sum(1))
    cdf=np.cumsum(pn,axis=1)
    roll85=freqs[np.argmax(cdf>=0.85,axis=1)]; roll95=freqs[np.argmax(cdf>=0.95,axis=1)]
    flat=np.exp(np.log(power).mean(1))/power.mean(1)
    ent=-(pn*np.log(pn+1e-18)).sum(1)/np.log(len(freqs))
    crest=power.max(1)/power.mean(1)
    for nm,arr,scale in [("centroid",cent,8000),("bandwidth",bw,8000),
                         ("roll85",roll85,8000),("roll95",roll95,8000),
                         ("flatness",flat,1),("entropy",ent,1),("crest",np.log(crest),1)]:
        v=arr/scale
        add(nm,np.concatenate([_phys_stats(v[m],qs=(10,90)),[v[low].mean()]]))

    # ---- fine band ratios + segment slopes ----
    bands=[(0,300),(300,1000),(1000,2000),(2000,3000),(3000,4000),(4000,5000),(5000,6000),(6000,7000),(7000,8000)]
    tot=power.sum(1)+1e-18; br=[]
    for lo,hi in bands:
        sel=(freqs>=lo)&(freqs<hi); ratio=np.log(power[:,sel].sum(1)/tot+1e-12)
        br+=[ratio[m].mean(),ratio[m].std()]
    add("band_ratio",br)
    seg_means=[]
    for lo,hi in [(0,1000),(1000,3000),(3000,6000),(6000,8000)]:
        sel=(freqs>=lo)&(freqs<hi); seg_means.append(np.log(power[:,sel]).mean(1))
    seg_means=np.array(seg_means).T
    slopes=np.diff(seg_means,axis=1)
    add("seg_slope",np.concatenate([slopes[m].mean(0),slopes[m].std(0)]))
    hf_ratio=np.log(power[:,freqs>=6000].sum(1)/tot+1e-12)
    add("hf_dyn",[hf_ratio[m].std(),np.abs(np.diff(hf_ratio[m])).mean() if m.sum()>2 else 0.,
                  hf_ratio[low].mean()])

    # ---- pause / breath / envelope ----
    rel_db=10*np.log10(ms/(np.percentile(ms,95)+1e-12))
    for th in (-35,-25):
        pause=rel_db<th; pr=_phys_runs(pause); sr_=_phys_runs(~pause)
        add(f"pause{th}",[pause.mean(),len(pr)/max(dur,0.1),
            pr.mean()*0.01 if len(pr) else 0.,pr.max()*0.01 if len(pr) else 0.,
            sr_.mean()*0.01 if len(sr_) else 0.,sr_.std()*0.01 if len(sr_) else 0.])
    breath=(rel_db>=-45)&(rel_db<-25)
    if breath.sum()>=3:
        bp=power[breath]; btot=bp.sum(1)+1e-18
        add("breath",[breath.mean(),
            np.log(bp[:,(freqs>=2000)&(freqs<6000)].sum(1)/btot).mean(),
            np.log(bp[:,freqs>=6000].sum(1)/btot).mean(),
            (bp/btot[:,None]*freqs).sum(1).mean()/8000,
            (np.exp(np.log(bp).mean(1))/bp.mean(1)).mean()])
    else:
        add("breath",[breath.mean(),0,0,0,0])
    de=np.diff(energy)
    add("onset",[np.percentile(de,90),np.percentile(de,99),de.max(),
                 np.percentile(de,10),de.min(),np.abs(de).mean()])
    env_r=rms/(rms.mean()+1e-9)
    add("envelope",[env_r.std(),float(((env_r-env_r.mean())**3).mean()/(env_r.std()**3+1e-9)),
                    float(((env_r-env_r.mean())**4).mean()/(env_r.std()**4+1e-9))])
    zcr=(np.abs(np.diff(np.sign(fr),axis=1))>0).mean(1)
    add("zcr",[zcr[m].mean(),zcr[m].std(),zcr[low].mean(),zcr[low].std()])
    xf=x.astype(np.float64); xs=xf/(xf.std()+1e-9)
    add("waveform",[float((xs**3).mean()),float((xs**4).mean()),
                    float(np.abs(xf).max()/(np.sqrt((xf**2).mean())+1e-9)),
                    float((np.abs(xf)>0.999).mean()),float((np.abs(xf)<1e-4).mean()),
                    float(xf.mean())])
    add("duration",[np.log(dur)])
    out=np.concatenate(feats).astype(float)
    out=np.nan_to_num(out,nan=0.,posinf=0.,neginf=0.)
    assert out.shape == (PHYS_DIM,), out.shape
    return out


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
        if ck.get("phys") and ck.get("phys_dim") != PHYS_DIM:
            return None
        eoc = ck.get("extra_oc")
        if eoc is not None:
            from .audio_extra_oc import valid_extra_oc
            if not valid_extra_oc(eoc):
                return None
        oc = ck.get("phys_oc")
        if oc is not None:
            if (not isinstance(oc, dict)
                    or oc.get("pca_dim") != 64
                    or oc.get("phys_dim") != PHYS_DIM
                    or list(oc.get("components_shape") or []) != [64, PHYS_DIM]
                    or len(oc.get("mu") or []) != PHYS_DIM
                    or len(oc.get("sd") or []) != PHYS_DIM
                    or len(oc.get("center") or []) != PHYS_DIM
                    or len(oc.get("gmm_means") or []) != 2
                    or len(oc.get("gmm_vars") or []) != 2
                    or len(oc.get("gmm_weights") or []) != 2
                    or any(len(r) != 64 for r in oc.get("gmm_means") or [])
                    or any(len(r) != 64 for r in oc.get("gmm_vars") or [])
                    or not oc.get("components_b64_f16")):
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


def _phys_oc_score(ck, phys):
    """Raw one-class score for one 204-d phys vector (higher = spoof-like).

    Bona-fide-only scaler + PCA-64 projection, then the negative mean
    log-likelihood per dimension under a diagonal GMM (k=2) fitted on
    bona-fide train embeddings only. This is a raw score, not a logit;
    ``predict`` standardises it through the fusion ``logit_mu`` /
    ``logit_sd`` entries for ``phys_oc_gmm`` (LOAO OOF statistics).
    """
    import numpy as np
    oc = ck["phys_oc"]
    z = np.clip((np.asarray(phys, dtype=np.float64) - np.array(oc["mu"]))
                / np.array(oc["sd"]), -6, 6)
    z = z - np.array(oc["center"])
    components = _decode_b64_f16(oc["components_b64_f16"],
                                 oc["components_shape"])
    emb = components @ z                      # 64-d PCA embedding
    means = np.array(oc["gmm_means"], dtype=np.float64)   # 2 x 64
    variances = np.array(oc["gmm_vars"], dtype=np.float64)
    weights = np.array(oc["gmm_weights"], dtype=np.float64)
    diff = emb[None, :] - means
    log_comp = (np.log(weights + 1e-12)
                - 0.5 * (np.log(2 * np.pi * variances).sum(axis=1)
                         + (diff ** 2 / variances).sum(axis=1)))
    mx = float(log_comp.max())
    loglik = mx + math.log(float(np.exp(log_comp - mx).sum()))
    return float(-loglik / emb.shape[0])


def predict(ck, pooled, dsp_features=None, extra=None, phys=None):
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
    phys_mlp = None
    phys_oc_score = None
    extra_oc_score = None
    if extra is not None and ck.get("extra_oc"):
        from .audio_extra_oc import extra_oc_score as _extra_oc_score
        extra_oc_score = _extra_oc_score(ck["extra_oc"], extra)
        components["extra_oc_gmm"] = extra_oc_score
    if phys is not None and ck.get("phys"):
        ph = ck["phys"]
        xp = np.clip((np.asarray(phys, dtype=np.float64) - np.array(ph["mu"]))
                     / np.array(ph["sd"]), -6, 6)
        pscores = _member_scores(ph["members"], xp)
        phys_mlp = float(np.mean(pscores))
        components["phys_mlp"] = _logit(phys_mlp)
    if phys is not None and ck.get("phys_oc"):
        # Raw one-class score (not a logit); the fusion loop below
        # standardises it via logit_mu/logit_sd like every component.
        phys_oc_score = _phys_oc_score(ck, phys)
        components["phys_oc_gmm"] = phys_oc_score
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
            "phys_mlp_score": phys_mlp,
            "phys_oc_score": phys_oc_score,
            "extra_oc_score": extra_oc_score,
            "extra_logreg_score": (_sigmoid(extra_logreg_z)
                                   if extra_logreg_z is not None else None),
            "dsp_logreg_score": _sigmoid(dsp_z) if dsp_z is not None else None,
            "component_logits": components,
            "fused_logit": z}
