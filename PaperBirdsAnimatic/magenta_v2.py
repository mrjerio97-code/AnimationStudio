"""Paper Birds: Ref2VA magenta test. Run with the H3 environment, not desktop Python."""
from opening import base, worker, h3, av, verify, ff
from opening_v4 import wait_for_worker
from bridge_ref import model,size,report,checksum
from pathlib import Path
import cv2 as cv
import numpy as np
import sys,os,subprocess,threading,traceback,wave,hashlib,json,tempfile,shutil

out=base/'Magenta-02'
out.mkdir(exist_ok=True)
voices=base.parent/'PaperBirdsVoiceStudioV2/Exports/20261221-151753-3394a'
speech=voices/'H3-Dialogue.wav'
plate=base.parent/'PaperBirdsEnvironmentV2/Exports/Golden-Bridge-V2-20261221-145844.mp4'
prompt="""Locked camera, single five-second full-body two-shot for chroma key compositing. <Picture 1> is the entire seamless flat pure magenta background (#FF00FF). Maintain that one perfectly even solid magenta colour to all four edges and beneath the feet for every frame. No floor line, shadows on the screen, gradients, scenery, lettering or objects. Only two characters. Keep the same continuous solid magenta screen shared by <Picture 1>, <Picture 2> and <Picture 3> in every gap around and between both birds.
Pip from <Picture 2>, a small mint green folded paper bird with orange feet, stands on the LEFT at 39 percent of frame width facing right. Reed from <Picture 3>, a tall indigo paper heron with long golden beak and legs, stands on the RIGHT at 73 percent facing left. Reed fills 74 percent of frame height and Pip is half his height. Feet around 83 percent down the frame. Leave space between the birds and all around their heads, wings, tails and feet. Both visible throughout. Soft warm upper-left light on the paper only. Clean natural paper edges, no pink light spill.
Follow the supplied English speech track. At 0.08 seconds only Pip calls urgently <d>[English] Reed! Reed! Come quickly!</d> Pip opens and closes his little beak on each syllable, does one small excited hop with two quick wingbeats, lands and tucks both wings. Reed listens, feet planted and long beak CLOSED. At 2.62 seconds Pip stops speaking, closes his beak and looks up. Only Reed now replies with dry warmth <d>[English] Good morning to you too, Pip.</d> Reed bends his neck slightly towards Pip, visibly articulates the words with his hinged lower beak and gives a tiny nod. Finish with both beaks closed and eye contact. No cuts, camera movement, subtitles or music."""

def run(*args,**kwargs):
    return subprocess.run([ff,'-v','error','-y',*map(str,args)],check=True,**kwargs)

def upload(p):
    target=worker/'input'/('PB-Magenta-'+checksum(p)[:18]+p.suffix)
    if not target.exists():shutil.copyfile(p,target)
    if checksum(target)!=checksum(p):raise IOError(target)
    return target.name

def prepare():
    if not model.is_file() or model.stat().st_size!=size:raise FileNotFoundError(model)
    with wave.open(str(speech),'rb') as w:
        assert (w.getframerate(),w.getnframes(),w.getnchannels())==(48000,240000,1)
    guide=out/'Guide.wav'
    run('-i',speech,'-af','apad,atrim=end_sample=248000','-ac','2','-ar','48000','-c:a','pcm_s16le',guide)
    with wave.open(str(guide),'rb') as w:assert w.getnframes()==248000
    g=json.loads((worker/'dialogue-api.json').read_text(encoding='utf8'))
    args=dict(clip=['2',0],vae=['3',0],prompt=prompt,width=896,height=512,length=124,ref_image_size='match')
    g['1']=dict(class_type='EmptyImage',inputs=dict(width=896,height=512,batch_size=1,color=0xFF00FF))
    args['ref_images.ref_image_0']=['1',0]
    for i,actor in enumerate(('Pip','Reed'),1):
        p=out/(actor+'.png')
        node=str(19+i)
        g[node]=dict(class_type='LoadImage',inputs=dict(image=upload(p)))
        args['ref_images.ref_image_'+str(i)]=[node,0]
    g['4']=dict(class_type='MiniMaxH3ReferenceToVideo',inputs=args)
    g['6']['inputs']['unet_name']=model.name
    for n in ('7','8','17'):del g[n]
    g['22']=dict(class_type='LoadAudio',inputs=dict(audio=upload(guide)))
    g['23']=dict(class_type='MiniMaxH3AddGuide',inputs=dict(positive=['5',0],latent=['4',1],audio_vae=['16',0],audio=['22',0],frame_idx=0))
    g['9']['inputs'].update(model=['6',0],conditioning=['23',0])
    g['11']['inputs'].update(model=['6',0],steps=20,scheduler='simple')
    g['12']=dict(class_type='KSamplerSelect',inputs={'sampler_name':'res_multistep'})
    g['10']['inputs']['noise_seed']=41715
    del g['18']['inputs']['audio']
    g['19']['inputs']['filename_prefix']='PaperBirds-Pip-Reed-Magenta-V2'
    for n,key,d in [('2','clip_name','text_encoders'),('2','projection','clip_projections'),('3','vae_name','vae'),('16','vae_name','vae')]:
        p=worker/'models'/d/g[n]['inputs'][key]
        if not p.is_file():raise FileNotFoundError(p)
    for node in g.values():
        for v in node['inputs'].values():
            if isinstance(v,list):assert v[0] in g
    folder=out/('run-'+hashlib.sha256(json.dumps(g,sort_keys=True).encode()).hexdigest()[:12])
    folder.mkdir(exist_ok=True)
    h3.save(folder/'workflow-api.json',g)
    (folder/'direction.txt').write_text(prompt,encoding='utf8')
    shutil.copyfile(voices/'Timing.json',folder/'Timing.json')
    return folder,g

def render(folder,g):
    receipt=folder/'ready.json'
    if receipt.exists():
        p=Path(json.loads(receipt.read_text(encoding='utf8'))['path'])
        if p.is_file():
            print('Reusing',p,verify(p,120))
            return p
    if '--cached-only' in sys.argv:raise RuntimeError('No saved render for this recipe')
    wait_for_worker()
    os.environ.pop('H3_STUDIO',None)
    stop=threading.Event()
    threading.Thread(target=report,args=(folder,stop),daemon=True).start()
    h3.inspect=lambda p,silent:verify(p,120)
    try:print(h3.render(folder,g,False))
    finally:stop.set()
    raw=Path(json.loads((folder/'status.json').read_text(encoding='utf8'))['output'])
    h3.save(receipt,dict(path=str(raw)))
    return raw

def key(frame):
    # Sample the actual screen each frame. Reject non-magenta samples.
    x=frame.astype('f')
    screen=np.median(x[:16,::4],axis=(0,1))
    b,g,r=cv.split(x)
    strength=min(screen[0],screen[2])-screen[1]
    if strength<55 or abs(screen[0]-screen[2])>strength*.65:
        strength=255.
        screen=np.array([255,0,255],dtype='f')
    excess=np.minimum(b-g,r-g)
    t=np.clip((excess-10)/(strength*.85-10),0,1)
    matte=cv.GaussianBlur(t*t*(3-2*t),(3,3),.52)
    # Recover straight colour at semi-transparent boundaries.
    a=1-matte[:,:,None]
    rgb=(x-screen*matte[:,:,None])/np.maximum(a,.12)
    spill=np.maximum(0,np.minimum(rgb[:,:,0],rgb[:,:,2])-rgb[:,:,1]-6)
    spill*=np.clip(excess/18,0,1)
    rgb[:,:,0]-=spill
    rgb[:,:,2]-=spill
    return np.dstack((np.clip(rgb,0,255),a*255+.5)).astype(np.uint8)

def validate(path,alpha=False):
    with av.open(str(path)) as clip:
        v=clip.streams.video[0]
        assert (v.codec_context.width,v.codec_context.height,v.average_rate)==(1280,720,24)
        if alpha:assert v.codec_context.format.name.startswith('yuva')
        assert len(clip.streams.audio)==1 and sum(1 for _ in clip.decode(video=0))==120
    with av.open(str(path)) as clip:
        assert abs(sum(f.samples/f.sample_rate for f in clip.decode(audio=0))-5)<.03

def finish(raw,dest):
    mag=dest/'01-Magenta.mp4'
    alpha=dest/'02-Pip-Reed-Alpha.mov'
    preview=dest/'03-Bridge-Preview.mp4'
    enc=['-c:v','libx264','-preset','veryfast','-crf','14','-pix_fmt','yuv420p','-r','24','-c:a','aac','-b:a','192k','-movflags','+faststart']
    run('-i',raw,'-i',speech,'-vf','trim=end_frame=120,settb=1/24,setpts=N,crop=896:504:0:4,scale=1280:720:flags=lanczos,setsar=1','-map','0:v','-map','1:a','-t','5',*enc,mag)
    validate(mag)
    print('Creating transparent ProRes 4444 layer...')
    args=[ff,'-v','error','-y','-f','rawvideo','-pix_fmt','bgra','-s','896x504','-framerate','24','-i','pipe:0','-i',str(speech),'-map','0:v','-map','1:a','-vf','scale=1280:720:flags=bicubic,setsar=1,format=yuva444p10le','-c:v','prores_ks','-profile:v','4','-alpha_bits','16','-c:a','pcm_s24le',str(alpha)]
    coverage=[]
    with av.open(str(raw)) as clip,subprocess.Popen(args,stdin=subprocess.PIPE) as proc:
        with proc.stdin:
            for i,f in enumerate(clip.decode(video=0)):
                if i>=120:break
                rgba=key(f.to_ndarray(format='bgr24')[4:508])
                coverage.append(float(np.mean(rgba[:,:,3]<15)))
                proc.stdin.write(rgba.tobytes())
        if proc.wait():raise RuntimeError('Transparent export failed')
    validate(alpha,True)
    if min(coverage)<.45 or max(coverage)>.98:
        print('Warning: unusual transparent area. Inspect 01-Magenta.mp4 and refine the key if needed.')
    print('Compositing on the V2 bridge...')
    run('-i',plate,'-i',alpha,'-filter_complex','[0:v][1:v]overlay=shortest=1:alpha=straight:format=auto,format=yuv420p[v]','-map','[v]','-map','1:a','-t','5',*enc,preview)
    validate(preview)
    print('Transparent area across frames: %.1f%% to %.1f%%'%(min(coverage)*100,max(coverage)*100))

    if max(coverage)<.45:raise RuntimeError('Background removal failed. Inspect 01-Magenta.mp4 before using the composite.')

def main():
    folder,g=prepare()
    print('Ready: Pip, Reed, magenta and Voice Studio V2 dialogue.')
    if '--check' in sys.argv:return
    if '--test' in sys.argv:
        with tempfile.TemporaryDirectory(dir=out) as d:
            raw=Path(d)/'dummy.mp4'
            run('-f','lavfi','-i','color=magenta:s=896x512:r=24','-vf','drawbox=x=200:y=160:w=130:h=260:color=0x9fe0c0:t=fill,drawbox=x=530:y=80:w=120:h=340:color=0x342869:t=fill','-frames:v','124','-c:v','libx264','-preset','ultrafast',raw)
            finish(raw,Path(d))
            with av.open(str(Path(d)/'02-Pip-Reed-Alpha.mov')) as clip:
                a=next(clip.decode(video=0)).to_ndarray(format='bgra')[:,:,3]
                assert a[40,40]<5 and a[355,355]>250 and a[355,800]>250
        print('Test passed. No H3 generation.')
        return
    if not plate.is_file():raise FileNotFoundError(plate)
    raw=render(folder,g)
    finish(raw,out)
    print('Finished:',out)
if __name__=='__main__':
    try:main()
    except Exception:
        (out/'error.log').write_text(traceback.format_exc(),encoding='utf8')
        raise



