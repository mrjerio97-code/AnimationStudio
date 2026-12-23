"""Paper Birds V4. --check builds recipes only. --test also tests export with cached footage."""
from opening import base, worker, ff, h3, av, verify
from pathlib import Path
import cv2 as cv
import sys, subprocess, hashlib, json, traceback, wave

out=base/'Opening-v4'
out.mkdir(exist_ok=True)
cast=base.parent/'PaperBirdsVoices/Opening-Cast-v1'
cinema=base/'Opening-v3/Lighting/Paper-Birds-v3-Cinematic-B.mp4'
original=base/'Opening-v3/Paper-Birds-Opening-v3.mp4'
style="""Locked-off wide shot of a handcrafted paper miniature, natural 50 mm perspective. Keep the reference lighting and focus throughout. The birds have bright readable faces, crisp eyes and beaks, folded cardstock edges, subtle fibres and warm gold rim light from the upper left. Soft cool fill in the folds, contact shadows under planted feet. Moderate shallow depth of field: sharp focus on the characters at the bank, softly blurred golden bridge, distant muted valley under warm morning haze, defocused foreground flowers. Small ripples on the pond. Keep the bridge and tree still. Constant exposure, white balance and focus. No camera movement, text or cuts."""
directions=[
"""One tall indigo paper heron alone on the right, enjoying the morning in silence. Reed slowly bends his flexible neck to peer down into the pond, then blinks and listens toward the left. Keep his long golden beak closed and both feet planted. No other birds enter yet.""",
"""The small mint bird Pip enters immediately from offscreen LEFT, rapidly beating his wings toward the indigo heron Reed on the right. Follow the audio guide. Pip urgently calls <d>[English] Reed! Reed! Come quickly!</d> He brakes feet forward, lands on the rock at 1.35 seconds with a little bounce and folds both wings. His little orange beak opens and closes with his syllables. Reed raises his head, listening silently, long beak shut. At 2.6 seconds Pip closes his beak and looks up. Reed alone replies warmly <d>[English] Good morning to you too, Pip.</d> Reed dips his head toward Pip. His long lower mandible articulates each word and closes at the end. Hold their shared look for the last beat. Exactly two birds."""]
def encode(*args):
    subprocess.run([ff,'-v','error','-y',*args],check=True)
def upload(p):
    data=p.read_bytes()
    target=worker/'input'/('PB4-'+hashlib.sha256(data).hexdigest()[:20]+p.suffix)
    if not target.exists(): target.write_bytes(data)
    if target.read_bytes()!=data: raise ValueError(target)
    return target.name
def frame(i):return out/f'B-{i:03}.png'
def prepare():
    # Keep the 16:9 image intact inside H3's 896x512 grid.
    needed={0,71,72,80,105}
    with av.open(str(cinema)) as v:
        assert v.streams.video[0].average_rate==24
        for i,f in enumerate(v.decode(video=0)):
            if i in needed:
                x=cv.resize(f.to_ndarray(format='bgr24'),(896,504),interpolation=cv.INTER_AREA)
                if not cv.imwrite(str(frame(i)),cv.copyMakeBorder(x,4,4,0,0,cv.BORDER_REPLICATE)):
                    raise IOError(frame(i))
                needed.remove(i)
        assert i==191 and not needed
    for name in ('Pip','Reed','Mix'):
        with wave.open(str(cast/(name+'.wav')),'rb') as w:
            assert (w.getframerate(),w.getnframes())==(48000,384000)
    guide=out/'Dialogue.wav'
    encode('-i',cast/'Pip.wav','-i',cast/'Reed.wav','-filter_complex',
           '[0:a][1:a]amix=inputs=2:normalize=0,atrim=start_sample=144000,asetpts=PTS-STARTPTS,apad,atrim=end_sample=248000[a]',
           '-map','[a]','-ac','2','-ar','48000','-c:a','pcm_s16le',guide)
    with wave.open(str(guide),'rb') as w: assert w.getnframes()==248000
    jobs=[]
    for j,name in enumerate(['Morning','Arrival']):
        scene=dict(name='PaperBirds-V4-'+name,preset=['jaffa','dialogue'][j],
                   seed=[41721,42317][j],image=str(frame(72*j)),prompt=directions[j]+'\n'+style)
        g=h3.prepare(scene)
        g['4']['inputs'].update(width=896,height=512,length=[90,124][j])
        prev=['5',0]
        if j:
            g['20']=dict(class_type='LoadAudio',inputs=dict(audio=upload(guide)))
            g['21']=dict(class_type='MiniMaxH3AddGuide',inputs=dict(positive=prev,latent=['4',1],audio_vae=['16',0],audio=['20',0],frame_idx=0))
            prev=['21',0]
        for k,index in enumerate(([71],[80,105])[j]):
            node=22+2*k
            g[str(node)]=dict(class_type='LoadImage',inputs=dict(image=upload(frame(index))))
            g[str(node+1)]=dict(class_type='MiniMaxH3AddGuide',inputs=dict(positive=prev,latent=['4',1],vae=['3',0],image=[str(node),0],frame_idx=index-72*j))
            prev=[str(node+1),0]
        g['9']['inputs']['conditioning']=prev
        key=hashlib.sha256(json.dumps(g,sort_keys=True).encode()).hexdigest()[:12]
        folder=out/(name+'-'+key)
        folder.mkdir(exist_ok=True)
        h3.save(folder/'workflow-api.json',g)
        h3.save(folder/'scene.json',scene)
        jobs.append((folder,g,[72,120][j]))
    return jobs

def wait_for_worker(timeout=240):
    import socket, time
    deadline=time.monotonic()+timeout
    announced=False
    while True:
        try:
            with socket.socket() as test:
                test.bind(('127.0.0.1',8197))
            return
        except OSError as exc:
            if getattr(exc,'winerror',None)!=10048: raise
            if time.monotonic()>=deadline:
                raise RuntimeError('Port 8197 still busy. Close the other H3 session and rerun to resume.') from exc
            if not announced:
                print('Waiting for Windows to release H3 port 8197...')
                announced=True
            time.sleep(3)

def render(folder,g,n):
    print('Shot:',folder.name)
    receipt=folder/'ready.json'
    if receipt.exists():
        p=Path(json.loads(receipt.read_text(encoding='utf8'))['path'])
        if p.is_file():
            print('Reusing',verify(p,n))
            return p
    if '--cached-only' in sys.argv: raise RuntimeError('No cached shot for '+folder.name)
    wait_for_worker()
    h3.inspect=lambda p,silent:verify(p,n)
    print(h3.render(folder,g,False))
    p=Path(json.loads((folder/'status.json').read_text(encoding='utf8'))['output'])
    h3.save(receipt,dict(path=str(p)))
    return p

def check(p):
    with av.open(str(p)) as v:
        assert v.streams.audio and v.streams.video[0].average_rate==24
        assert sum(1 for _ in v.decode(video=0))==192
    with av.open(str(p)) as v:
        assert abs(sum(f.samples/f.sample_rate for f in v.decode(audio=0))-8)<.03
def assemble(a,b,dest):
    chain=''.join(f'[{i}:v]trim=end_frame={n},setpts=N/(24*TB),crop=896:504:0:4,scale=1280:720,setsar=1[v{i}];' for i,n in enumerate([72,120]))
    chain+='[v0][v1]concat=n=2:v=1:a=0[v]'
    encode('-i',a,'-i',b,'-i',cast/'Mix.wav','-filter_complex',chain,'-map','[v]','-map','2:a','-r','24','-pix_fmt','yuv420p','-c:v','libx264','-crf','15','-c:a','aac','-b:a','192k','-movflags','+faststart',dest)
    check(dest)
    comparison=dest.with_name('Compare-V3-B-V4.mp4')
    encode('-i',original,'-i',cinema,'-i',dest,'-filter_complex',
           '[0:v]scale=640:360[a];[1:v]scale=640:360[b];[2:v]scale=640:360[c];[a][b][c]hstack=inputs=3[v]',
           '-map','[v]','-map','2:a','-c:a','copy','-c:v','libx264','-crf','16','-preset','veryfast','-movflags','+faststart',comparison)
    check(comparison)

def main():
    jobs=prepare()
    print('Two recipes ready. Five Cinematic B frames and isolated dialogue verified.')
    if '--check' in sys.argv:return
    if '--test' in sys.argv:
        import tempfile
        with tempfile.TemporaryDirectory(dir=out) as td:
            paths=[Path(json.loads(next((base/d).glob(pattern)).read_text(encoding='utf8'))['path']) for d,pattern in [('Opening','Reed-*/ready.json'),('Opening-v3','*/ready.json')]]
            assemble(*paths,Path(td)/'test.mp4')
        print('Cached footage export test passed. No H3 jobs submitted.')
        return
    paths=[render(*job) for job in jobs]
    print('Assembling the eight-second opening and three-way comparison...')
    final=out/'Paper-Birds-Opening-v4.mp4'
    assemble(*paths,final)
    print('Finished:',final)
    print('Comparison from left to right: V3 / V3 Cinematic B / V4')
if __name__=='__main__':
    try: main()
    except Exception:
        (out/'error.log').write_text(traceback.format_exc(),encoding='utf8')
        raise

