from pathlib import Path
import sys,os,subprocess,time
here=Path(__file__).resolve().parent
c=Path(os.environ['LOCALAPPDATA'])/'Comfy-Desktop/ComfyUI-Installs/Krea/ComfyUI'
args=[sys.executable,'-B','-u',str(c/'main.py'),'--base-directory',str(here),'--port','8197','--listen','127.0.0.1','--disable-auto-launch','--offline','--disable-dynamic-vram','--disable-pinned-memory','--disable-async-offload','--use-pytorch-cross-attention','--reserve-vram','0.8','--cache-none','--preview-method','none']
def launch(f):
 return subprocess.Popen(args,stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW,cwd=here,env=dict(os.environ,NUMBA_CACHE_DIR=str(here/'numba_cache'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONUTF8='1'))

if __name__=='__main__':
 stop=here/'stop.local'
 if stop.exists():stop.unlink()
 with open(here/'server.log','w',encoding='utf8') as f:
  p=launch(f)
  try:
   while p.poll() is None and not stop.exists():time.sleep(1)
  finally:
   if p.poll() is None:p.terminate()
   print(p.wait())


