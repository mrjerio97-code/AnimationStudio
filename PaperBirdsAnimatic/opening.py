"""Paper Birds opening. Run from the launcher with the local Comfy Python."""
import os, sys, json, hashlib, subprocess, traceback, wave
from pathlib import Path
base = Path(__file__).resolve().parent
worker = base.parent/'tests'/'h3'
sys.path.insert(0,str(worker))
sys.path.insert(0,str(base/'vendor'))
import imageio_ffmpeg
import toolkit as h3
import av
import numpy as np
from PIL import Image, ImageOps

os.environ['H3_STUDIO']='1'
art=Path('C:/APPS/PaperBirds/Episodes/01-The-Bird-That-Couldnt-Fly/Art-v2/1.png')
mix=base/'Output/Mix.wav'
dest=base/'Opening'
ff=imageio_ffmpeg.get_ffmpeg_exe()
style=""" Locked tripod, one continuous shot. Tactile folded cardstock stop-motion characters with articulated wings, necks, eyes and hinged beaks. Retain the exact framing, paper folds, colours, proportions, golden bridge, teal door and warm light of the first frame. Subtle ripples on the pond. Keep the background stable. No camera movement, cuts, text or extra animals."""
shots=[
('Reed', 72, 17421, """A single tall indigo paper heron on the right enjoys the morning. His feet stay planted. He slowly bends his long neck, tilts his head down to watch the stream and blinks once. In the last half second he perks up and turns his head toward a sound on the left. His golden beak stays closed.""" ),
('Landing',120, 17422, """Two folded paper birds. The small mint bird at left is already flying. Immediately flap both mint wings up and down rapidly, travel a short distance to the right, feet reaching down. Land on the bank just left of the tall heron, body dipping then bouncing once on contact. Fold both wings against the body. During the first two seconds the little bird looks up and calls urgently, opening and closing its orange beak three times. The tall indigo heron watches. At two and a half seconds the little bird settles and listens with closed beak. The heron bends his neck toward the little bird, nods gently and opens and closes his golden beak in a calm reply. The heron's feet remain planted. Keep both birds distinct and fully visible.""")
]

def verify(path,frames):
    changes=[]
    prev=None
    with av.open(str(path)) as clip:
        v=clip.streams.video[0]
        if (v.width,v.height,v.average_rate)!=(896,512,24):
            raise ValueError(f'Unexpected format in {path}')
        for frame in clip.decode(video=0):
            pic=frame.reformat(width=224,height=128,format='gray').to_ndarray().astype(float)
            if prev is not None:
                changes.append(abs(pic-prev).mean())
            prev=pic
    if len(changes)+1<frames or max(changes)<.05:
        raise ValueError(f'Short or static video: {path}')
    return f'{len(changes)+1} frames at 24 fps, average pixel change {np.mean(changes):.2f}'

def shot(index,check):
    name,frames,seed,prompt=shots[index]
    print(f'\nShot {index+1}/2 - {name}')
    with Image.open(art) as sheet:
        x=4+458*index
        rect=tuple(round(a*b) for a,b in zip((x,4,x+450,253),[sheet.width/916,sheet.height/515]*2))
        ref=ImageOps.fit(sheet.crop(rect).convert('RGB'),(896,512),Image.Resampling.LANCZOS)
    image=dest/(name+'.png')
    ref.save(image)
    scene=dict(name='PaperBirds-Opening-'+name,image=str(image),preset='jaffa',seed=seed,prompt=prompt+style)
    graph=h3.prepare(scene)
    graph['4']['inputs']['length']=frames+4
    key=hashlib.sha256(json.dumps(graph,sort_keys=True).encode()).hexdigest()[:10]
    folder=dest/(name+'-'+key)
    folder.mkdir(exist_ok=True)
    h3.save(folder/'scene.json',scene)
    h3.save(folder/'workflow-api.json',graph)
    if check: return
    receipt=folder/'ready.json'
    if receipt.exists():
        path=Path(json.loads(receipt.read_text(encoding='utf8'))['path'])
        if path.is_file():
            print('Reusing',path,verify(path,frames))
            return path
    h3.inspect=lambda path,silent: verify(path,frames)
    print(h3.render(folder,graph,False))
    path=Path(json.loads((folder/'status.json').read_text(encoding='utf8'))['output'])
    h3.save(receipt,dict(path=str(path)))
    return path

def main():
    dest.mkdir(exist_ok=True)
    with wave.open(str(mix),'rb') as audio:
        assert audio.getnframes()>=8*audio.getframerate()
    subprocess.run([ff,'-version'],stdout=subprocess.DEVNULL,check=True)
    check='--check' in sys.argv
    a,b=[shot(i,check) for i in range(2)]
    if check:
        print('Inputs, local model files and workflows checked. No rendering started.')
        return
    print('Assembling the 8-second opening...')
    silent=dest/'Opening-picture.mp4'
    final=dest/'Paper-Birds-Opening.mp4'
    filters=''.join(f'[{i}:v]trim=end_frame={s[1]},setpts=N/(24*TB),setsar=1[v{i}];' for i,s in enumerate(shots))
    filters+='[v0][v1]concat=n=2:v=1:a=0,scale=1280:732:flags=lanczos,crop=1280:720,setsar=1[v]'
    def encode(*args):
        subprocess.run([ff,'-hide_banner','-loglevel','error','-y',*args],check=True)
    encode('-i',a,'-i',b,'-filter_complex',filters,'-map','[v]','-r','24','-pix_fmt','yuv420p','-c:v','libx264','-crf','16',silent)
    encode('-i',silent,'-i',mix,'-map','0:v','-map','1:a','-t','8','-c:v','copy','-af','afade=t=out:st=7.92:d=0.08','-c:a','aac','-b:a','192k','-movflags','+faststart',final)
    with av.open(str(final)) as clip:
        assert clip.streams.audio and sum(1 for _ in clip.decode(video=0))==192
    print('Finished - 192 frames with audio\n',final)

if __name__=='__main__':
    try: main()
    except Exception:
        (base/'opening-error.log').write_text(traceback.format_exc(),encoding='utf8')
        raise

