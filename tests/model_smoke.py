"""Optional online test, separate from the offline unit tests. No personal audio."""
import sys, subprocess, tempfile, json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dsp import *

def main():
    sr=44100; t=np.arange(sr*4)/sr; rng=np.random.default_rng(42)
    envelope=np.exp(-3*(t%1.1)); sound=sum(a*np.sin(2*np.pi*f*t) for f,a in [(167,.15),(334,.05),(501,.025)])*envelope
    target=np.column_stack([sound,.9*sound]).astype('float32'); noise=rng.normal(0,.01,target.shape).astype('float32'); x=target+noise
    with tempfile.TemporaryDirectory() as d:
        d=Path(d); write_audio(d/'input.wav',x,sr)
        subprocess.run([sys.executable,str(Path(__file__).resolve().parents[1]/'backend.py'),'--input',str(d/'input.wav'),'--output',str(d/'out'),'--models',str(Path.home()/'.handpan-models'),'--model','Normal','--cpu'],check=True)
        y,ys=read_audio(d/'out'/'handpan.wav'); n,ns=read_audio(d/'out'/'noise.wav'); assert ys==ns==sr and y.shape==n.shape==x.shape
        assert np.isfinite(y).all() and np.isfinite(n).all() and peak(x.astype('float64')-y-n)<1e-6
        metrics=json.loads((d/'out'/'report.json').read_text()); metrics['known_reference_snr_before_db']=db(rms(target)/rms(x-target)); metrics['known_reference_snr_after_db']=db(rms(target)/max(rms(y-target),1e-15)); print(json.dumps(metrics,indent=2)); print('Real model inference completed; quality not asserted by this smoke test.')
if __name__=='__main__':main()
