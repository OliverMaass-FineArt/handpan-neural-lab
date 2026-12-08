"""Separate process: only this environment needs Torch and Audio Separator."""
import argparse, json, os, shutil, sys, time
from pathlib import Path
MODEL_CHOICES = ('Normal', 'Aggressive')

THREAD_ENV = ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS')

def thread_budget(profile, logical=None):
    n=max(1, logical if logical is not None else (os.cpu_count() or 1))
    if profile=='quiet': return 1
    if profile=='balanced': return max(1,min(4,n//2))
    if profile=='full': return n
    raise ValueError('Unbekanntes Leistungsprofil')

def configure_threads(profile):
    n=thread_budget(profile)
    for key in THREAD_ENV: os.environ[key]=str(n)
    os.environ['OMP_WAIT_POLICY']='PASSIVE'
    os.environ['KMP_BLOCKTIME']='0'
    return n

def main():
    p=argparse.ArgumentParser(); p.add_argument('--check',action='store_true'); p.add_argument('--input'); p.add_argument('--output'); p.add_argument('--models'); p.add_argument('--model',choices=MODEL_CHOICES); p.add_argument('--cpu',action='store_true'); p.add_argument('--profile',choices=('quiet','balanced','full'),default='balanced'); args=p.parse_args()
    if args.cpu: os.environ['CUDA_VISIBLE_DEVICES']='-1'
    threads=configure_threads(args.profile)
    import numpy as np
    from dsp import MODELS, read_audio, write_audio, resample, peak, select_clean, restore_original_bandwidth, report
    import imageio_ffmpeg
    # Audio Separator looks for ffmpeg on PATH, whereas imageio ships a versioned name.
    tools=Path(sys.prefix)/'lab-tools'; tools.mkdir(exist_ok=True)
    exe=tools/('ffmpeg.exe' if os.name=='nt' else 'ffmpeg')
    if not exe.exists(): shutil.copy2(imageio_ffmpeg.get_ffmpeg_exe(),exe)
    os.environ['PATH']=str(tools)+os.pathsep+os.environ.get('PATH','')
    import torch
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    from audio_separator.separator import Separator
    from importlib.metadata import version
    print(f'Audio Separator {version("audio-separator")}; Torch {torch.__version__}; CUDA {torch.cuda.is_available()}',flush=True)
    print(f'Leistungsprofil: {args.profile}; Torch CPU-Threads: {torch.get_num_threads()}; Interop: {torch.get_num_interop_threads()}',flush=True)
    if args.check: return
    if not all((args.input,args.output,args.models,args.model)): p.error('input, output, models, model required')
    x,sr=read_audio(args.input); out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    msr=44100; work=resample(x,sr,msr)
    if work.shape[1]==1: work=np.repeat(work,2,axis=1)
    scale=min(1.,.8/max(peak(work),1e-12)); work*=scale
    print(f'Modell: {args.model}; {len(work)/msr:.1f} s; Skalierung: {scale:.6g}',flush=True)
    sep=Separator(model_file_dir=args.models, output_dir=str(out), sample_rate=msr, normalization_threshold=1.0, amplification_threshold=0.0, use_autocast=False)
    t0=time.perf_counter()
    sep.load_model(model_filename=MODELS[args.model])
    load_seconds=time.perf_counter()-t0
    t0=time.perf_counter()
    with torch.inference_mode():
        stems=sep.separate_numpy(work,sample_rate=msr)
    inference_seconds=time.perf_counter()-t0
    print(f'Modell-Stems: {list(stems)}',flush=True)
    pred=select_clean(stems)
    clean,noise=restore_original_bandwidth(x,work,pred,sr,msr,scale)
    write_audio(out/'handpan.wav',clean,sr); write_audio(out/'noise.wav',noise,sr)
    stats=report(x,clean,noise,sr); stats.update({'model':MODELS[args.model],'model_rate':msr,'device_cuda_available':torch.cuda.is_available(),'input_scale':scale,'performance_profile':args.profile,'cpu_threads':torch.get_num_threads(),'interop_threads':torch.get_num_interop_threads(),'model_load_seconds':load_seconds,'inference_seconds':inference_seconds,'real_time_factor':inference_seconds/(len(work)/msr)})
    (out/'report.json').write_text(json.dumps(stats,indent=2,allow_nan=False),encoding='utf-8')
    print('Fertig: Handpan, Noise und Messbericht.',flush=True)
if __name__=='__main__': main()
