"""Paper Birds: independent background, Pip and Reed inputs for H3 Ref2VA."""
from opening import base, worker, h3, av, verify, ff
from opening_v4 import wait_for_worker
from PIL import Image,ImageOps
from pathlib import Path
import json,hashlib,subprocess,shutil,sys,traceback,os,time,threading
out=base/'Bridge-Ref2VA'
out.mkdir(exist_ok=True)
library=Path('C:/APPS/PaperBirds')
name='minimax_h3_ref2va_pruned-w4a8_convrot_pruned.safetensors'
model=worker/'models/diffusion_models'/name
size=12540857840
sha='16be87247dff1f49c7141d6bcde4c0465fc254128e2de60e34aebc744a8177df'
url='https://huggingface.co/Winnougan/MiniMax-H3-INT4_Convrot_ComfyUI/resolve/6387f8cd370fd8b4deaa9aa7e9e1be4d7298e7df/'+name
ambient=base/'Output/Ambience.wav'
prompt="""A single five-second locked wide shot. Preserve the full background and exact camera angle of <Picture 1>: a folded paper valley, arched wooden bridge on the left, paper pond and lilies, distant waterfall and round tree house door on the right. Place exactly two full-body paper birds together in this environment from the first frame. Pip, the tiny mint bird from <Picture 2>, faces right on the low rock at the near water's edge left of centre. Reed, the tall indigo heron from <Picture 3>, faces left on the path on the right. Reed is twice Pip's height. Use only the birds from their portraits. Their feet cast small shadows on the ground.
Pip looks up at Reed, crouches, springs into one short happy hop with two quick wingbeats, lands back on the rock, folds his wings and tilts his head. Reed watches, bends his long neck down toward Pip, blinks and gives a gentle nod. Both settle into eye contact. Reed's feet stay planted. Closed beaks, silent performance. Faint ripples on the pond. Soft paper sunlight from the top left catches the folded edges of both birds, shadows fall lower right. Keep the warm muted colours and paper fibres of the valley, both faces sharp, distant scenery slightly soft. No camera movement, cuts, duplicate birds, text or studio backdrop."""
def checksum(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024**2),b''): h.update(chunk)
    return h.hexdigest()
def install():
    tmp=model.with_suffix('.safetensors.part')
    if not model.exists():
        print('First use: downloading 12.54 GB Ref2VA weights. Rerun to resume if interrupted.')
        have=tmp.stat().st_size if tmp.exists() else 0
        if shutil.disk_usage(model.parent).free < size-have+2*1024**3:
            raise OSError('Insufficient space for Ref2VA and render files.')
        if have<size:
            subprocess.run(['curl.exe','-fL','--progress-bar','--retry','4','--connect-timeout','30','--speed-time','120','--speed-limit','1000','-C','-','-o',str(tmp),url+'?download=true'],check=True)
        if tmp.stat().st_size<size: raise IOError('Download incomplete. Rerun to resume.')
        print('Verifying model...')
        if tmp.stat().st_size!=size or checksum(tmp)!=sha:
            tmp.rename(tmp.with_suffix('.bad-'+str(time.time_ns())))
            raise IOError('Checksum failed. File set aside. Rerun to retry.')
        tmp.rename(model)
    elif model.stat().st_size!=size or checksum(model)!=sha:
        raise IOError('Existing Ref2VA weights fail verification: '+str(model))
def inputs():
    specs=[
        ('Valley',library/'Scenery/Background_bridge.jpeg',None),
        ('Pip',library/'Mint-Bird-4-Views-Wings-Down.jpeg',(1012,254,1344,586)),
        ('Reed',library/'Indigo-Heron-4-Views-Wings-Folded.jpeg',(676,47,1004,704))]
    files=[]
    for tag,p,box in specs:
        with Image.open(p) as im:
            img=ImageOps.exif_transpose(im).convert('RGB')
            if box:
                if img.size!=(1344,756):raise ValueError('Sheet size changed: '+str(p))
                img=img.crop(box)
            local=out/(tag+'.png')
            img.save(local)
        dest=worker/'input'/('PB-Ref-'+tag+'-'+checksum(local)[:16]+'.png')
        if not dest.exists():shutil.copyfile(local,dest)
        assert checksum(dest)==checksum(local)
        files.append(dest.name)
    return files

def prepare():
    files=inputs()
    g=json.loads((worker/'dialogue-api.json').read_text(encoding='utf8'))
    args=dict(clip=['2',0],vae=['3',0],prompt=prompt,width=896,height=512,length=124,ref_image_size='match')
    for k,node in enumerate(['1','20','21']):
        g[node]=dict(class_type='LoadImage',inputs={'image':files[k]})
        args['ref_images.ref_image_'+str(k)]=[node,0]
    g['4']=dict(class_type='MiniMaxH3ReferenceToVideo',inputs=args)
    g['6']['inputs']['unet_name']=name
    # Standard local Ref2VA sampler. The installed Turbo LoRA is for FL2VA.
    for n in ('7','8','16','17'):del g[n]
    g['9']['inputs']['model']=['6',0]
    g['11']['inputs'].update(model=['6',0],steps=20,scheduler='simple')
    g['12']=dict(class_type='KSamplerSelect',inputs={'sampler_name':'res_multistep'})
    g['10']['inputs']['noise_seed']=41674
    del g['18']['inputs']['audio']
    g['19']['inputs']['filename_prefix']='PaperBirds-Bridge-Ref2VA'
    for n,key,d in [('2','clip_name','text_encoders'),('2','projection','clip_projections'),('3','vae_name','vae')]:
        p=worker/'models'/d/g[n]['inputs'][key]
        if not p.is_file():raise FileNotFoundError(p)
    for node in g.values():
        for v in node['inputs'].values():
            if isinstance(v,list): assert v[0] in g
    assert ambient.is_file()
    folder=out/('run-'+hashlib.sha256(json.dumps(g,sort_keys=True).encode()).hexdigest()[:12])
    folder.mkdir(exist_ok=True)
    h3.save(folder/'workflow-api.json',g)
    (folder/'direction.txt').write_text(prompt,encoding='utf8')
    return folder,g

def report(folder,stop):
    import re
    last=''
    while not stop.wait(6):
        try:
            with (folder/'server.log').open('rb') as f:
                f.seek(max(0,os.fstat(f.fileno()).st_size-16000))
                steps=re.findall(rb'(\d+)/20 \[',f.read())
            stage='Sampling '+steps[-1].decode()+'/20' if steps else 'Preparing references and models'
            if steps and steps[-1]==b'20':stage='Decoding video'
            if stage!=last: print(stage);last=stage
        except OSError:pass

def export(raw,dest):
    subprocess.run([ff,'-v','error','-y','-i',str(raw),'-i',str(ambient),'-map','0:v','-map','1:a',
                    '-vf','trim=end_frame=120,settb=1/24,setpts=N,crop=896:504:0:4,scale=1280:720:flags=lanczos,setsar=1',
                    '-af','atrim=duration=5,afade=t=out:st=4.65:d=0.35','-t','5','-r','24','-c:v','libx264','-preset','veryfast','-crf','15','-pix_fmt','yuv420p','-c:a','aac','-movflags','+faststart',str(dest)],check=True)
    with av.open(str(dest)) as c:
        assert c.streams.audio and c.streams.video[0].average_rate==24 and sum(1 for _ in c.decode(video=0))==120
def main():
    folder,g=prepare()
    print('Three reference inputs ready:',out)
    if '--check' in sys.argv:
        print('Ref2VA weights installed:',model.exists())
        return
    receipt=folder/'ready.json'
    path=Path(json.loads(receipt.read_text(encoding='utf8'))['path']) if receipt.exists() else None
    if not path or not path.is_file():
        install()
        wait_for_worker()
        os.environ.pop('H3_STUDIO',None)
        stop=threading.Event()
        threading.Thread(target=report,args=(folder,stop),daemon=True).start()
        h3.inspect=lambda p,silent:verify(p,120)
        try:print(h3.render(folder,g,False))
        finally:stop.set()
        path=Path(json.loads((folder/'status.json').read_text(encoding='utf8'))['output'])
        h3.save(receipt,dict(path=str(path)))
    print(verify(path,120))
    final=out/'Paper-Birds-Bridge-Test.mp4'
    export(path,final)
    print('Finished:',final)
if __name__=='__main__':
    try:main()
    except Exception:
        (out/'error.log').write_text(traceback.format_exc(),encoding='utf8')
        raise


