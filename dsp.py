"""Local, non-neural DSP and verifiable stem arithmetic."""
import math
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

MODELS = {'Normal': 'denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt',
          'Aggressive': 'denoise_mel_band_roformer_aufr33_aggr_sdr_27.9768.ckpt'}

def read_audio(path):
    x, sr = sf.read(path, dtype='float32', always_2d=True)
    if len(x)==0 or x.shape[1] not in (1,2) or not np.isfinite(x).all():
        raise ValueError('Nur endliche Mono-/Stereo-Audiodateien mit mindestens einem Sample.')
    return x, sr

def write_audio(path, x, sr):
    sf.write(path, x, sr, subtype='FLOAT')

def resample(x, src, dst):
    if src == dst: return x.copy()
    g = math.gcd(src,dst)
    return resample_poly(x, dst//g, src//g, axis=0).astype(np.float32)

def db(x): return float(20*np.log10(max(float(x),1e-15)))
def rms(x): return float(np.sqrt(np.mean(np.square(x,dtype=np.float64))))
def peak(x): return float(np.max(np.abs(x)))

def compressor(x, sr, threshold=-32., ratio=6., makeup=24., attack=1., release=120., lookahead=5.):
    if ratio < 1 or attack<=0 or release<=0 or sr<=0: raise ValueError('Ungültige Kompressorparameter')
    # Stereo-linked peak detector at ~1 ms intervals, soft temporal gain interpolation.
    hop=max(1,round(sr/1000)); n=len(x); starts=np.arange(0,n,hop)
    p=np.maximum.reduceat(np.max(np.abs(x),axis=1),starts)
    level=20*np.log10(np.maximum(p,1e-12)); target=-np.maximum(level-threshold,0)*(1-1/ratio)
    gain=np.empty_like(target); state=0.
    a=math.exp(-hop/(sr*attack*.001)); r=math.exp(-hop/(sr*release*.001))
    for i,t in enumerate(target):
        k=a if t<state else r; state=k*state+(1-k)*t; gain[i]=state
    times=np.arange(n,dtype=np.float64)+lookahead*.001*sr
    g=10**((np.interp(times,starts,gain)+makeup)/20)
    y=(x*g[:,None]).astype(np.float32)
    trim=min(1.,.98/max(peak(y),1e-12)); y*=trim
    return y, {'makeup_db':makeup,'global_trim_db':db(trim),'effective_makeup_db':makeup+db(trim), 'threshold_db':threshold,'ratio':ratio,'attack_ms':attack,'release_ms':release,'lookahead_ms':lookahead}

def split_from_clean(x, clean):
    if clean.shape != x.shape or not np.isfinite(clean).all(): raise ValueError('Modelloutput: falsche Form oder ungültige Samples')
    noise=(x.astype(np.float64)-clean.astype(np.float64)).astype(np.float32)
    return clean.astype(np.float32), noise

def mix_stems(x, noise, strength):
    if not 0<=strength<=1: raise ValueError('Strength muss zwischen 0 und 1 liegen')
    return (x.astype(np.float64)-strength*noise.astype(np.float64)).astype(np.float32)

def report(x, clean, noise, sr):
    err=x.astype(np.float64)-clean.astype(np.float64)-noise.astype(np.float64)
    # Select the same quiet 10% of 100ms input blocks for all tracks.
    hop=max(1,round(sr*.1)); count=len(x)//hop
    if count:
        a=x[:count*hop].reshape(count,hop,-1); power=np.mean(a.astype(np.float64)**2,axis=(1,2))
        idx=np.argsort(power)[:max(1,count//10)]
        before=db(rms(a[idx])); after=db(rms(clean[:count*hop].reshape(count,hop,-1)[idx]))
    else: before=after=None
    return {'sample_rate':sr,'seconds':len(x)/sr,'channels':x.shape[1], 'original_rms_dbfs':db(rms(x)), 'clean_rms_dbfs':db(rms(clean)), 'noise_rms_dbfs':db(rms(noise)), 'original_peak_dbfs':db(peak(x)), 'clean_peak_dbfs':db(peak(clean)), 'null_peak_dbfs':db(peak(err)), 'quiet_input_dbfs':before,'quiet_clean_dbfs':after,'quiet_attenuation_db':None if before is None else before-after}

def select_clean(stems):
    # Known model target is Dry; accept explicit equivalent clean labels only.
    keys={str(k).lower().replace('_',' ').replace('-',' ').strip():k for k in stems}
    for key in ('dry','denoise','denoised','no noise','clean','clean audio'):
        if key in keys: return np.asarray(stems[keys[key]],dtype=np.float32)
    raise RuntimeError(f'Kein eindeutig sauberer Modell-Stem: {list(stems)}. Keine automatische Fehlzuordnung.')

def restore_original_bandwidth(x, working, predicted, sr, model_sr, scale):
    if predicted.shape != working.shape or not np.isfinite(predicted).all(): raise ValueError(f'Modelloutput {predicted.shape} passt nicht zu {working.shape}')
    if scale<=0: raise ValueError('Ungültiger Skalierungsfaktor')
    # Subtract only model-estimated residual; preserve original bandwidth above model Nyquist.
    residual=resample((working-predicted)/scale,model_sr,sr)
    if abs(len(residual)-len(x))>max(2,math.ceil(sr/model_sr)+1): raise ValueError('Modelloutput hat unerwartete Länge')
    if len(residual)<len(x): residual=np.pad(residual,((0,len(x)-len(residual)),(0,0)))
    residual=residual[:len(x)]
    if x.shape[1]==1: residual=np.mean(residual,axis=1,keepdims=True)
    return split_from_clean(x,(x.astype(np.float64)-residual.astype(np.float64)).astype(np.float32))
