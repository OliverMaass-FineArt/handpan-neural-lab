import json, os, queue, shutil, subprocess, sys, tempfile, threading, traceback
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import sounddevice as sd
from dsp import *

ROOT=Path(sys.executable).parent if getattr(sys,'frozen',False) else Path(__file__).resolve().parent
DATA=Path(os.environ.get('LOCALAPPDATA',str(Path.home()/'.local/share')))/'HandpanPureNeuralLab'
DATA.mkdir(parents=True,exist_ok=True)
VERSION='0.1.2'
BACKEND_VERSION='audio-separator[cpu]==0.49.1'
ENV=DATA/'runtime-0.1'; PY=ENV/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
UV=ROOT/('uv.exe' if os.name=='nt' else 'uv')

class Player:
    def __init__(self):
        self.stream=None; self.pos=0; self.signal=None; self.sr=44100; self.playing=False; self.lock=threading.Lock(); self.gain=1.; self.loop=False; self.a=0; self.b=0
    def stop(self):
        self.playing=False
        if self.stream is not None:
            self.stream.stop(); self.stream.close(); self.stream=None
    def load(self,x,sr,reset=False):
        if self.sr!=sr or reset: self.stop(); self.pos=0; self.a=0; self.b=len(x)
        with self.lock: self.signal=x; self.sr=sr; self.pos=min(self.pos,len(x)-1)
    def start(self):
        if self.signal is None: return
        self.stop(); self.playing=True
        if self.pos>=len(self.signal): self.pos=0
        def callback(out, frames, time, status):
            out.fill(0)
            with self.lock:
                x=self.signal; end=min(len(x),self.b) if self.loop and self.b>self.a else len(x)
                offset=0
                while offset<frames:
                    if self.pos>=end:
                        if self.loop and self.b>self.a: self.pos=self.a
                        else: self.playing=False; raise sd.CallbackStop
                    n=min(frames-offset,end-self.pos)
                    block=x[self.pos:self.pos+n]*self.gain
                    out[offset:offset+n]=np.clip(block,-1,1)
                    self.pos+=n; offset+=n
        self.stream=sd.OutputStream(samplerate=self.sr, channels=self.signal.shape[1],dtype='float32', callback=callback)
        self.stream.start()
    def seek(self, pos):
        with self.lock: self.pos=max(0,min(int(pos),len(self.signal)-1)) if self.signal is not None else 0

class Lab:
    def __init__(self,root):
        self.root=root; root.title('HANDPAN PURE  /  Neural Lab  '+VERSION); root.geometry('1050x780'); root.minsize(850,690); root.configure(bg='#10191d')
        self.events=queue.Queue(); self.player=Player(); self.busy=False; self.proc=None; self.cancelled=False; self.closing=False; self.x=None; self.sr=44100; self.results={}; self.input=None; self.active_input=None; self.workspace=None; self.scrubbing=False
        s=ttk.Style(); s.theme_use('clam'); s.configure('.',background='#18252b',foreground='#e5eeeb',fieldbackground='#263940',font=('Segoe UI',10)); s.configure('TButton',padding=7); s.configure('Accent.TButton',background='#20695f',foreground='white'); s.map('TButton',background=[('active','#354b52'),('disabled','#172229')],foreground=[('disabled','#71838a')]); s.configure('TFrame',background='#18252b'); s.configure('TLabelframe',background='#18252b',foreground='#7ad8bf'); s.configure('TLabelframe.Label',background='#18252b',foreground='#7ad8bf'); s.configure('TCombobox',fieldbackground='#263940',foreground='#e5eeeb',selectbackground='#263940',selectforeground='#e5eeeb'); s.map('TCombobox',fieldbackground=[('readonly','#263940')],foreground=[('readonly','#e5eeeb')]); s.configure('TScale',background='#18252b'); s.configure('TCheckbutton',background='#18252b'); s.configure('Horizontal.TProgressbar',background='#64c8ae',troughcolor='#263940')
        main=ttk.Frame(root,padding=18); main.pack(fill='both',expand=True)
        ttk.Label(main,text='H A N D P A N   P U R E',font=('Segoe UI',24,'bold'),foreground='#85e0c7').pack(anchor='w'); ttk.Label(main,text='NEURAL STEM RESTORATION  /  WINDOWS RESEARCH LAB',foreground='#93aab1').pack(anchor='w',pady=(0,12))
        top=ttk.Frame(main); top.pack(fill='x'); self.openbtn=ttk.Button(top,text='Aufnahme öffnen',command=self.open); self.openbtn.pack(side='left'); self.filename=ttk.Label(top,text='Keine Aufnahme geladen'); self.filename.pack(side='left',padx=12); self.setupbtn=ttk.Button(top,text='KI-Engine installieren / prüfen',command=lambda:self.launch(self.install)); self.setupbtn.pack(side='right')
        opts=ttk.LabelFrame(main,text='  01  /  Separation  ',padding=10); opts.pack(fill='x',pady=12); self.model=tk.StringVar(value='Normal'); self.device=tk.StringVar(value='CPU'); self.stress=tk.BooleanVar(value=True); self.duration=tk.StringVar(value='20'); self.startsec=tk.StringVar(value='0'); self.makeup=tk.StringVar(value='24'); self.profile=tk.StringVar(value='Leise')
        row=ttk.Frame(opts); row.pack(fill='x'); ttk.Label(row,text='Modell').pack(side='left'); self.modelbox=ttk.Combobox(row,textvariable=self.model,values=['Normal','Aggressive','Beide'],state='readonly',width=15); self.modelbox.pack(side='left',padx=7); ttk.Label(row,text='Gerät').pack(side='left',padx=(10,0)); ttk.Combobox(row,textvariable=self.device,values=['CPU','Auto (CUDA falls verfügbar)'],state='readonly',width=25).pack(side='left',padx=7); self.runbtn=ttk.Button(row,text='STEMS TRENNEN',style='Accent.TButton',command=self.run); self.runbtn.pack(side='right'); self.cancelbtn=ttk.Button(row,text='Abbrechen',command=self.cancel,state='disabled'); self.cancelbtn.pack(side='right',padx=8)
        row=ttk.Frame(opts); row.pack(fill='x',pady=(8,0)); ttk.Checkbutton(row,text='Kompressor-Stresstest (−32 dB / 6:1)',variable=self.stress).pack(side='left'); ttk.Label(row,text='Makeup dB').pack(side='left',padx=(12,3)); ttk.Entry(row,textvariable=self.makeup,width=5).pack(side='left'); ttk.Label(row,text='Start s').pack(side='left',padx=(12,3)); ttk.Entry(row,textvariable=self.startsec,width=6).pack(side='left'); ttk.Label(row,text='Dauer s (0 = Rest)').pack(side='left',padx=(12,3)); ttk.Entry(row,textvariable=self.duration,width=6).pack(side='left')
        row=ttk.Frame(opts); row.pack(fill='x',pady=(8,0)); ttk.Label(row,text='CPU-Leistung').pack(side='left'); ttk.Combobox(row,textvariable=self.profile,values=['Leise','Ausgewogen','Maximum'],state='readonly',width=16).pack(side='left',padx=7); ttk.Label(row,text='Leise: 1 Thread · Ausgewogen: bis 4 · Maximum: alle',foreground='#93aab1').pack(side='left',padx=6)
        aud=ttk.LabelFrame(main,text='  02  /  A/B-Monitoring  ',padding=10); aud.pack(fill='x'); self.wave=tk.Canvas(aud,bg='#0c1519',height=100,highlightthickness=0); self.wave.pack(fill='x'); self.wave.bind('<Configure>',lambda e:self.draw()); self.wave.bind('<Button-1>',self.wave_seek)
        self.pos=tk.DoubleVar(value=0); self.seek=ttk.Scale(aud,from_=0,to=1,variable=self.pos,command=self.seek_to); self.seek.pack(fill='x'); self.seek.bind('<ButtonPress-1>',lambda e:setattr(self,'scrubbing',True)); self.seek.bind('<ButtonRelease-1>',lambda e:setattr(self,'scrubbing',False)); row=ttk.Frame(aud); row.pack(fill='x'); ttk.Button(row,text='▶ Play',command=self.play).pack(side='left'); ttk.Button(row,text='■ Stop',command=self.player.stop).pack(side='left',padx=4); ttk.Button(row,text='↤ Start',command=lambda:self.player.seek(0)).pack(side='left'); self.time=ttk.Label(row,text='0.0 s'); self.time.pack(side='left',padx=12); self.listen=tk.StringVar(value='Original'); self.listenbox=ttk.Combobox(row,textvariable=self.listen,values=['Original'],state='readonly',width=20); self.listenbox.pack(side='left',padx=5); self.listenbox.bind('<<ComboboxSelected>>',lambda e:self.update_monitor()); ttk.Button(row,text='A/B',command=self.ab).pack(side='left'); self.loop=tk.BooleanVar(value=False); ttk.Checkbutton(row,text='Loop',variable=self.loop,command=self.loop_changed).pack(side='right')
        row=ttk.Frame(aud); row.pack(fill='x',pady=(8,0)); ttk.Label(row,text='Noise Cancellation').pack(side='left'); self.strength=tk.DoubleVar(value=100); self.strlabel=ttk.Label(row,text='100 %'); ttk.Scale(row,from_=0,to=100,variable=self.strength,command=self.strength_changed).pack(side='left',fill='x',expand=True,padx=8); self.strlabel.pack(side='left'); ttk.Label(row,text='Monitor dB').pack(side='left',padx=(20,5)); self.gain=tk.DoubleVar(value=-12); ttk.Scale(row,from_=-36,to=12,variable=self.gain,command=self.gain_changed,length=110).pack(side='left'); self.gainlabel=ttk.Label(row,text='−12 dB'); self.gainlabel.pack(side='left'); self.gain_changed(-12)
        row=ttk.Frame(main); row.pack(fill='x',pady=8); self.stats=ttk.Label(row,text='Messwerte erscheinen nach der Separation.',justify='left'); self.stats.pack(side='left',fill='x',expand=True); self.exportbtn=ttk.Button(row,text='WAV-Stems exportieren',command=self.export,state='disabled'); self.exportbtn.pack(side='right'); ttk.Button(row,text='Datenordner',command=self.folder).pack(side='right',padx=5)
        self.progress=ttk.Progressbar(main,mode='indeterminate'); self.progress.pack(fill='x'); self.status=ttk.Label(main,text='Bereit. Die Installation benötigt Internet; Audiodaten bleiben lokal.'); self.status.pack(anchor='w',pady=4)
        self.log=tk.Text(main,height=7,bg='#0c1519',fg='#9ab4ba',insertbackground='white',font=('Consolas',9),wrap='word',relief='flat',state='disabled'); self.log.pack(fill='both',expand=True); root.protocol('WM_DELETE_WINDOW',self.close); root.after(100,self.poll)
    def emit(self,typ,payload): self.events.put((typ,payload))
    def logline(self,t):
        self.log.configure(state='normal'); self.log.insert('end',str(t)+'\n'); self.log.see('end'); self.log.configure(state='disabled')
    def launch(self,fn):
        if self.busy: return
        self.busy=True; self.cancelled=False; self.progress.start(12); self.status.config(text='Arbeitet …'); self.cancelbtn.config(state='normal'); self.openbtn.config(state='disabled'); self.runbtn.config(state='disabled'); self.setupbtn.config(state='disabled'); self.exportbtn.config(state='disabled')
        def task():
            try: fn(); self.emit('done','Abgebrochen.' if self.cancelled else 'Bereit.')
            except Exception as e: self.emit('error',('Abgebrochen.' if self.cancelled else str(e),traceback.format_exc()))
        threading.Thread(target=task,daemon=True).start()
    def command(self,args,low_priority=False):
        if self.cancelled: raise RuntimeError('Abgebrochen')
        self.emit('log','> '+' '.join(str(x) for x in args)); env=os.environ.copy(); env['PYTHONUTF8']='1'; env['PYTHONUNBUFFERED']='1'; env['UV_PYTHON_INSTALL_DIR']=str(DATA/'python'); env['UV_CACHE_DIR']=str(DATA/'uv-cache'); env['UV_NO_PROGRESS']='1'
        if os.name=='nt' and getattr(sys,'frozen',False):
            import ctypes; ctypes.windll.kernel32.SetDllDirectoryW(None)
        flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
        if low_priority and os.name=='nt': flags |= subprocess.BELOW_NORMAL_PRIORITY_CLASS
        self.proc=subprocess.Popen([str(x) for x in args],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',env=env,creationflags=flags)
        try:
            for line in self.proc.stdout: self.emit('log',line.rstrip())
            rc=self.proc.wait()
        finally: self.proc=None
        if self.cancelled: raise RuntimeError('Abgebrochen')
        if rc: raise RuntimeError(f'Prozess fehlgeschlagen (Code {rc}). Details im Log.')
    def install(self):
        marker=ENV/'lab-ready.txt'
        if PY.exists() and marker.exists():
            self.command([PY,ROOT/'backend.py','--check']); return
        uv=str(UV) if UV.is_file() else shutil.which('uv')
        if not uv: raise RuntimeError('uv fehlt. Bitte das vollständige GitHub-Build entpacken oder uv installieren.')
        self.command([uv,'python','install','3.11']); self.command([uv,'venv','--python','3.11','--managed-python',ENV,'--allow-existing']); self.command([uv,'pip','install','--python',PY,BACKEND_VERSION,'imageio-ffmpeg']); self.command([PY,ROOT/'backend.py','--check']); marker.write_text(BACKEND_VERSION)
    def open(self):
        path=filedialog.askopenfilename(filetypes=[('Audio','*.wav *.flac *.mp3 *.ogg *.aiff *.aif'),('Alle','*.*')]);
        if not path:return
        try: x,sr=read_audio(path); self.player.stop(); self.workspace=None; self.input=Path(path); self.x=x; self.sr=sr; self.active_input=x; self.results={}; self.filename.config(text=f'{self.input.name}  ·  {len(x)/sr:.1f} s  ·  {sr} Hz'); self.listenbox.config(values=['Original']); self.listen.set('Original'); self.player.load(x,sr,True); self.seek.config(to=len(x)/sr); self.stats.config(text='Original geladen.'); self.exportbtn.config(state='disabled'); self.draw()
        except Exception as e: messagebox.showerror('Audio',str(e))
    def run(self):
        if self.x is None: messagebox.showinfo('Audio','Bitte zuerst eine Aufnahme öffnen.'); return
        try:
            start=float(self.startsec.get().replace(',','.')); duration=float(self.duration.get().replace(',','.')); makeup=float(self.makeup.get().replace(',','.'))
            if not all(np.isfinite([start,duration,makeup])) or not 0<=start<len(self.x)/self.sr or duration<0 or not 0<=makeup<=36: raise ValueError('Start/Dauer oder Makeup ungültig (0–36 dB).')
        except ValueError as e: messagebox.showerror('Parameter',str(e)); return
        x=self.x[round(start*self.sr):None if duration==0 else round((start+duration)*self.sr)].copy(); sr=self.sr; models=['Normal','Aggressive'] if self.model.get()=='Beide' else [self.model.get()]; stress=self.stress.get(); cpu=self.device.get()=='CPU'; profile={'Leise':'quiet','Ausgewogen':'balanced','Maximum':'full'}[self.profile.get()]; self.player.stop(); self.results={}; self.workspace=None; self.ab_target=None; self.listen.set('Original'); self.listenbox.config(values=['Original']); self.active_input=self.x; self.update_monitor()
        def work():
            self.install(); source,comp=compressor(x,sr,makeup=makeup) if stress else (x,{})
            job=Path(tempfile.mkdtemp(prefix='job-',dir=DATA)); write_audio(job/'original.wav',x,sr); write_audio(job/'input.wav',source,sr); self.emit('input',(source,x,sr,job,comp))
            for model in models:
                if self.cancelled: raise RuntimeError('Abgebrochen')
                out=job/model; cmd=[PY,ROOT/'backend.py','--input',job/'input.wav','--output',out,'--models',DATA/'models','--model',model,'--profile',profile];
                if cpu: cmd+=['--cpu']
                self.command(cmd,low_priority=profile!='full'); clean,rs=read_audio(out/'handpan.wav'); noise,ns=read_audio(out/'noise.wav'); stats=json.loads((out/'report.json').read_text());
                if rs!=sr or ns!=sr or clean.shape!=source.shape or noise.shape!=source.shape: raise RuntimeError('Stem-Format stimmt nicht mit Eingang überein')
                self.emit('result',(model,clean,noise,stats))
        self.launch(work)
    def cancel(self):
        self.cancelled=True
        p=self.proc
        if p and p.poll() is None:
            if os.name=='nt': subprocess.Popen(['taskkill','/PID',str(p.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            else: p.terminate()
        self.status.config(text='Abbruch angefordert …')
    def poll(self):
        try:
            while True:
                typ,v=self.events.get_nowait()
                if typ=='log': self.logline(v)
                elif typ=='input':
                    self.active_input,self.segment_original,self.sr,self.workspace,self.comp=v; self.listen.set('Input'); self.listenbox.config(values=['Original','Input']); self.player.load(self.active_input,self.sr,True); self.seek.config(to=len(self.active_input)/self.sr); self.draw(); self.logline('Kompressor: '+json.dumps(self.comp));
                elif typ=='result':
                    model,clean,noise,stats=v; self.logline(f"Inferenz: {stats.get('inference_seconds',0):.1f} s | CPU-Threads: {stats.get('cpu_threads','?')} | Profil: {stats.get('performance_profile','?')}"); self.results[model]=(clean,noise,stats); self.listenbox.config(values=['Original','Input']+[f'{m} · {k}' for m in self.results for k in ('Handpan','Noise')]); self.listen.set(f'{model} · Handpan'); self.update_monitor(); self.stats.config(text=f"{model}  |  Ruheabsenkung: {stats['quiet_attenuation_db'] if stats['quiet_attenuation_db'] is not None else float('nan'):.2f} dB  |  Nulltest Peak: {stats['null_peak_dbfs']:.1f} dBFS\nNoise RMS: {stats['noise_rms_dbfs']:.1f} dBFS  ·  kein Nachweis reiner Rauschtrennung")
                elif typ in ('done','error'):
                    self.busy=False; self.progress.stop(); self.status.config(text=v if typ=='done' else v[0]); self.openbtn.config(state='normal'); self.runbtn.config(state='normal'); self.setupbtn.config(state='normal'); self.cancelbtn.config(state='disabled'); self.exportbtn.config(state='normal' if self.results else 'disabled');
                    if typ=='error': self.logline(v[1]);
        except queue.Empty: pass
        if self.player.signal is not None:
            if not self.scrubbing: self.pos.set(self.player.pos/self.player.sr)
            self.time.config(text=f'{self.player.pos/self.player.sr:.1f} s / {len(self.player.signal)/self.player.sr:.1f} s')
            self.wave.delete('cursor'); w=self.wave.winfo_width(); xx=w*self.player.pos/max(1,len(self.player.signal)); self.wave.create_line(xx,0,xx,self.wave.winfo_height(),fill='#e8ca85',tags='cursor')
        if not self.closing:self.root.after(100,self.poll)
    def monitor_signal(self):
        name=self.listen.get()
        if name=='Original': return getattr(self,'segment_original',self.x) if self.workspace is not None else self.x
        if name=='Input':return self.active_input
        model,kind=name.split(' · '); clean,noise,_=self.results[model]; return noise if kind=='Noise' else mix_stems(self.active_input,noise,self.strength.get()/100)
    def update_monitor(self):
        x=self.monitor_signal()
        if x is not None:self.player.load(x,self.sr); self.draw(); stats=self.results.get(self.listen.get().split(' · ')[0]);
        if stats:
            r=stats[2]; quiet=r['quiet_attenuation_db']; self.stats.config(text=f"{self.listen.get()}  |  Ruheabsenkung: {quiet if quiet is not None else float('nan'):.2f} dB  |  Nulltest Peak: {r['null_peak_dbfs']:.1f} dBFS\nNoise RMS: {r['noise_rms_dbfs']:.1f} dBFS  ·  bei 100 % Cancellation")
    def strength_changed(self,v):
        self.strlabel.config(text=f'{float(v):.0f} %')
        if self.listen.get().endswith('Handpan'): self.update_monitor()
    def gain_changed(self,v): self.player.gain=10**(float(v)/20); self.gainlabel.config(text=f'{float(v):+.0f} dB')
    def ab(self):
        if not self.results:return
        model=next(iter(self.results)) if ' · ' not in self.listen.get() else self.listen.get().split(' · ')[0]
        if self.listen.get()=='Input': self.listen.set(self.ab_target if getattr(self,'ab_target',None) in self.listenbox['values'] else f'{model} · Handpan')
        else: self.ab_target=f'{model} · Handpan'; self.listen.set('Input')
        self.update_monitor()
    def play(self):
        try:self.player.start()
        except Exception as e: self.player.stop(); messagebox.showerror('Audioausgabe',str(e))
    def seek_to(self,v):
        if self.scrubbing:self.player.seek(float(v)*self.sr)
    def wave_seek(self,e):
        if self.player.signal is not None:self.player.seek(e.x/max(1,self.wave.winfo_width())*len(self.player.signal))
    def loop_changed(self):self.player.loop=self.loop.get(); self.player.a=0; self.player.b=len(self.player.signal) if self.player.signal is not None else 0
    def draw(self):
        self.wave.delete('all'); x=self.player.signal
        if x is None:return
        w=max(2,self.wave.winfo_width()); h=max(2,self.wave.winfo_height()); n=min(w,len(x)); edges=np.linspace(0,len(x),n+1,dtype=int); a=np.max(np.abs(x),axis=1); p=np.maximum.reduceat(a,edges[:-1]); self.wave.create_line(0,h/2,w,h/2,fill='#30454a');
        for i,v in enumerate(p):
            y=min(1.,float(v))*h*.47; xx=i*w/n; self.wave.create_line(xx,h/2-y,xx,h/2+y,fill='#61c7af' if 'Noise' not in self.listen.get() else '#d3a66d')
    def export(self):
        folder=filedialog.askdirectory();
        if not folder:return
        try:
            dest=Path(tempfile.mkdtemp(prefix='HANDPAN-PURE-',dir=folder)); write_audio(dest/'original.wav',self.segment_original,self.sr); write_audio(dest/'input.wav',self.active_input,self.sr)
            for m,(clean,noise,stats) in self.results.items():
                write_audio(dest/f'{m}_Handpan.wav',clean,self.sr); write_audio(dest/f'{m}_Noise.wav',noise,self.sr); write_audio(dest/f'{m}_Mix.wav',mix_stems(self.active_input,noise,self.strength.get()/100),self.sr); (dest/f'{m}_report.json').write_text(json.dumps({**stats,'compressor':self.comp,'mix_strength':self.strength.get()/100},indent=2),encoding='utf-8')
            messagebox.showinfo('Export',str(dest))
        except Exception as e:messagebox.showerror('Export',str(e))
    def folder(self):
        if os.name=='nt':os.startfile(DATA)
        else:messagebox.showinfo('Ordner',str(DATA))
    def close(self):
        if self.busy:
            if not messagebox.askyesno('Beenden','Verarbeitung abbrechen und beenden?'):return
            self.cancel()
        self.closing=True; self.player.stop(); self.root.destroy()

if __name__=='__main__':
    if '--smoke-test' in sys.argv:
        x=np.ones((100,2),dtype=np.float32)*.1; c,n=split_from_clean(x,x*.5); assert np.allclose(c+n,x); sys.exit(0)
    root=tk.Tk(); Lab(root); root.mainloop()
