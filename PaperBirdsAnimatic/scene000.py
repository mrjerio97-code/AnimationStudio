"""Scene 0. --check and --test are offline. Only --run starts the H3 worker."""
import sys, json, hashlib, subprocess, tempfile, shutil, traceback
from pathlib import Path
import cv2 as cv
import numpy as np
from opening import base, worker, h3, av, verify, ff
root=base.parent
sys.path.insert(0,str(root/'PaperBirdsIndependentScene001'))
import engine as studio
out=base/'Scene000-Morning'
out.mkdir(exist_ok=True)
preset=json.loads((studio.HOME/'Exports/Scene001-Independent-20261222-204314-196800-Bridge.json').read_bytes())
cut=root/'PaperBirds-Scene01-02-Independent.mp4'
template=base/'Scene002-Magenta-41716/run-5a024b710a75/workflow-api.json'
ambient=base/'Output/Ambience.wav'
seed={'Pip':41716,'Reed':41715}
prefix="""Locked camera, single full-body shot for chroma key compositing. <Picture 1> is the entire seamless flat pure magenta background (#FF00FF). Maintain that perfectly even solid magenta colour to all four edges and beneath the feet for every frame. No floor line, shadows on the screen, gradients, scenery, lettering or objects. Only ONE folded paper bird. Warm light from upper left on the paper only. Preserve paper fibres, folds, crisp edges, exact colours and facial features. No magenta spill. No speech, mouth movement, music, text, cuts, zoom, extra limbs or other characters. """
direction={
'Reed':"""Reed from <Picture 2>, a tall indigo folded paper heron with long golden legs and beak, stands centered facing LEFT. Show his crest, tail and both feet, 78 percent frame height. Seven seconds. Hold his standing pose throughout. His feet stay planted. From 0 to 2 seconds he enjoys the morning in quiet contentment with gentle breathing and one slow blink. At 2.3 seconds he hears distant flapping, raises his gaze slightly to the upper LEFT and tilts his head. Follow the approaching sound with his eyes, gradually looking down to his left from 4 to 5.4 seconds. Rest in the exact relaxed left-facing pose of <Picture 2> with beak closed for the final second.""",
'Pip':"""The same single small mint green folded paper bird shown in two poses. <Picture 2> is Pip at rest and <Picture 3> shows the same Pip with open wings. Five seconds, facing RIGHT. A flight cycle in place, body centered at all times. Leave a generous magenta margin around the entire moving silhouette; even at full extension both wings, tail and orange feet remain inside frame. Body fills 42 percent of the frame height. Begin already flying, brisk alternating upstrokes and downstrokes of both folded wings, feet tucked. From 2.35 seconds flare the wings and extend orange feet to brake. At 3.25 seconds touch down in place, knees flex in a little clumsy dip. One quick balancing flutter then tuck both wings neatly against the body. By 4.2 seconds stand still, looking up to the right with beak closed, matching <Picture 2>. Do not move across the frame."""}
def grab(path,i=0):
    cap=cv.VideoCapture(str(path))
    if i: cap.set(1,i)
    ok,im=cap.read();cap.release()
    if not ok: raise IOError(path)
    return im

def isolate(frame,actor):
    # The two original shots use different layouts.
    a=studio.key(frame,preset)
    if actor=='Pip': a[:,studio.SPLIT:]=0
    else: a[:,:studio.SPLIT]=0
    return a

def prepare():
    for path in (cut,studio.PLATE,ambient,studio.SRC):
        if not path.is_file():raise FileNotFoundError(path)
    # Use the actual opening pose as the anchor. Reference 3 is the same
    # Pip with wings extended from the successful magenta shot.
    first=grab(studio.SRC)
    wings=grab(base/'Scene002-Magenta-41716/01-Magenta.mp4',121)
    refs={}
    for name,pic in [('Reed',first[:,800:]),('Pip',first[:,:690]),('Wings',wings[216:,:714])]:
        if name=='Wings':
            # Reed is above or to the right of this crop.
            pic=pic.copy()
        layer=studio.single_key(pic,preset)
        _,lab,stats,_=cv.connectedComponentsWithStats((layer[:,:,3]>90).astype('uint8'))
        label=1+np.argmax(stats[1:,4])
        x,y,w,h,_=stats[label]
        margin=8
        mask=cv.dilate((lab==label).astype('uint8'),np.ones((7,7),np.uint8))
        ref=np.full((h+2*margin,w+2*margin,3),(255,0,255),np.uint8)
        roi=ref[margin:margin+h,margin:margin+w]
        roi[:]=np.where(mask[y:y+h,x:x+w,None],pic[y:y+h,x:x+w],roi)
        ref=cv.copyMakeBorder(ref,12,12,12,12,cv.BORDER_CONSTANT,value=(255,0,255))
        data=cv.imencode('.png',ref)[1].tobytes()
        filename='Scene000-'+name+'-'+hashlib.sha256(data).hexdigest()[:12]+'.png'
        target=worker/'input'/filename
        if not target.exists():target.write_bytes(data)
        assert target.read_bytes()==data
        refs[name]=filename
    jobs={}
    for actor in ('Reed','Pip'):
        g=json.loads(template.read_bytes())
        for k in ('16','22','23'):del g[k]
        g['9']['inputs']['conditioning']=['5',0]
        g['20']['inputs']['image']=refs[actor]
        args=g['4']['inputs']
        if actor=='Reed':
            del g['21'],args['ref_images.ref_image_2']
        else:g['21']['inputs']['image']=refs['Wings']
        args.update(prompt=prefix+direction[actor],length=175 if actor=='Reed' else 124)
        g['10']['inputs']['noise_seed']=seed[actor]
        g['19']['inputs']['filename_prefix']='PaperBirds/Scene000-'+actor
        for k,field,sub in [('2','clip_name','text_encoders'),('2','projection','clip_projections'),('3','vae_name','vae'),('6','unet_name','diffusion_models')]:
            path=worker/'models'/sub/g[k]['inputs'][field]
            if not path.is_file():raise FileNotFoundError(path)
        for node in g.values():
            for v in node['inputs'].values():
                if isinstance(v,list):assert v[0] in g
        job=out/(actor+'-'+hashlib.sha256(json.dumps(g,sort_keys=True).encode()).hexdigest()[:12])
        job.mkdir(exist_ok=True)
        h3.save(job/'workflow-api.json',g)
        (job/'prompt.txt').write_text(args['prompt'],'utf8')
        jobs[actor]=(job,g)
        print(actor,job.name,seed[actor],args['length'],'frames')
    return jobs

def render(actor,job,g):
    receipt=job/'ready.json'
    if receipt.exists():
        path=Path(json.loads(receipt.read_bytes())['path'])
        if path.is_file():
            print('Reusing completed',actor,path.name)
            return path
    if '--run' not in sys.argv:raise RuntimeError('No cached '+actor+' take.')
    import manual_scene
    if manual_scene.server():
        raise RuntimeError('Close the idle H3 manual server with Stop Paper Birds H3 Manual.cmd, then resume.')
    from opening_v4 import wait_for_worker
    wait_for_worker()
    limit=168 if actor=='Reed' else 120
    h3.inspect=lambda path,silent: verify(path,limit)
    print('Generating '+actor+' alone. Please wait for 20 steps.')
    print(h3.render(job,g,False))
    path=Path(json.loads((job/'status.json').read_bytes())['output'])
    h3.save(receipt,dict(path=str(path)))
    return path

def slate_key(im):
    # Estimate the slate backdrop per row using the empty sides of this take.
    edges=np.concatenate((im[:, :65:4], im[:, -65::4]),axis=1)
    bg=np.median(edges,axis=1).astype('float32')[:,None,:]
    diff=im.astype('float32')-bg
    dist=np.max(np.abs(diff),axis=2)
    # Keep gold paper and the dark toe contours, excluding cast shadows.
    toe=im[400:].astype('float32')
    gold=((toe[:,:,2]-toe[:,:,0]>16)&(toe[:,:,2]>72)).astype('uint8')
    toe_mask=cv.dilate(gold,None,iterations=2)
    dist[400:]*=toe_mask
    mask=(dist>19).astype('uint8')
    mask=cv.morphologyEx(mask,cv.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours,_=cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    core=np.zeros_like(mask)
    cv.drawContours(core,[max(contours,key=cv.contourArea)],-1,1,-1)
    alpha=np.clip((dist-9)/25,0,1)
    alpha=np.maximum(alpha,cv.erode(core,None))
    alpha*=cv.dilate(core,None)
    alpha=cv.GaussianBlur(alpha,(3,3),.52)
    alpha[400:]*=cv.GaussianBlur(toe_mask.astype('float32'),(3,3),.6)
    colour=bg+diff/np.maximum(alpha[:,:,None],.32)
    return np.dstack((np.clip(colour,0,255),alpha*255+.5)).astype('uint8')

def navy_key(im):
    b,g,r=cv.split(im.astype('float32'))
    # Navy exceeds both red and green, even in the lighter central halo.
    d=np.minimum(b-g,b-r)
    w=np.clip((d-5)/np.maximum(14.,.28*b),0,1)
    w*=np.clip((b-18)/20,0,1)
    m=((1-w)>.50).astype('uint8')
    _,lab,stats,_=cv.connectedComponentsWithStats(m)
    mask=(lab==(1+np.argmax(stats[1:,4]))).astype('uint8')
    alpha=cv.GaussianBlur((1-w)*cv.dilate(mask,None),(3,3),.65)
    rgb=im.copy()
    rgb[:,:,0]=np.minimum(b,np.maximum(r,g)+3).astype('uint8')
    return np.dstack((rgb,(alpha*255+.5).astype('uint8')))

def key(im,actor):
    cfg=preset if actor=='Pip' else {k[2:]:v for k,v in preset.items() if k.startswith('r_')}
    # H3 returned a uniform blue-grey studio background for Reed take 1.
    if actor=='Reed' and im.shape[:2]==(512,896) and np.max(np.abs(im[20,20].astype(int)-[80,69,51]))<22:
        a=slate_key(im)
    elif actor=='Pip' and im.shape[:2]==(512,896) and np.max(np.abs(im[20,20].astype(int)-[63,25,11]))<23:
        a=navy_key(im)
    else:
        a=studio.single_key(im,cfg)
    count,labels,stats,_=cv.connectedComponentsWithStats((a[:,:,3]>90).astype('uint8'))
    if count<2: raise ValueError(actor+' missing from matte')
    ix=1+np.argmax(stats[1:,4])
    if not .008<stats[ix,4]/labels.size<.63:
        raise ValueError(actor+' matte failed. Inspect its raw H3 output. Only that take needs a new seed.')
    keep=cv.dilate((labels==ix).astype('uint8'),np.ones((9,9),np.uint8))
    a[keep==0]=0
    return a

def measure(a):
    mask=a[:,:,3]>145
    y,x=np.nonzero(mask)
    bottom=int(y.max())
    # Choose the warmest low toes, away from tail and wing tips.
    b,g,r,_=cv.split(a)
    fy,fx=np.nonzero(mask & (np.arange(len(mask))[:,None]>=bottom-45) & (r.astype(int)-b>45) & (r>90))
    if len(fx)>8:
        bottom=int(fy.max())
        foot=np.median(fx[fy>=bottom-9])
    else:foot=np.median(x[y>=bottom-7])
    return np.array([foot,bottom,bottom-y.min()+1],float)

def smooth(t):
    t=np.clip(t,0.,1.)
    return t*t*(3-2*t)

def stats(path,actor,test):
    cap=cv.VideoCapture(str(path))
    values=[]
    for i in range(168 if actor=='Reed' else 120):
        ok,im=cap.read()
        if not ok:raise IOError(path)
        if test:
            if actor=='Pip':im=im[:,:730]
            else:im=im[:,730:]
        values.append(measure(key(im,actor)))
    cap.release()
    return np.array(values)

def flight(t):
    # Offset from contact in output pixels. Brake before a short rebound.
    u=np.clip((t-2.55)/2.70,0,1)
    x=-645*(1-u)**1.55
    h=297*(1-u**1.55)+10*np.sin(2*np.pi*3.1*t)*(1-u)
    if t>=5.25:
        q=np.clip((t-5.25)/.28,0,1)
        h=10*4*q*(1-q)
    return float(x),float(h)

def compose(paths,dest,test=False):
    first=grab(studio.SRC)
    target=studio.key(first,preset)
    anchor={a:measure(isolate(first,a)) for a in paths}
    print('Matching opening toe coordinates',anchor)
    tracks={a:stats(path,a,test) for a,path in paths.items()}
    caps={a:cv.VideoCapture(str(path)) for a,path in paths.items()}
    plate=cv.VideoCapture(str(studio.PLATE))
    plate.set(1,int(plate.get(7))-168)
    final=grab(cut)
    def frame(actor,i):
        ok,src=caps[actor].read()
        if not ok: raise IOError(actor)
        if test:src=src[:,:730] if actor=='Pip' else src[:,730:]
        a=key(src,actor)
        track=tracks[actor]
        # Fixed scale from the settled pose. Wings never drive zoom.
        ratio=anchor[actor][2]/np.median(track[-15:,2])
        toe=np.median(track[max(0,i-2):i+3,:2],axis=0)
        if actor=='Pip' and not test:
            # Follow the body during flight so dangling toes don't move the bird.
            middle=np.array([np.median(np.where(a[:,:,3]>150)[1]),np.median(np.where(a[:,:,3]>150)[0])])
            middle[1]+=anchor[actor][2]*.44/ratio
            w=smooth((i-61)/15)
            toe=middle*(1-w)+toe*w
        x,y=anchor[actor][:2]-ratio*toe
        m=np.float32([[ratio,0,x],[0,ratio,y]])
        raw=cv.cvtColor(a,cv.COLOR_RGBA2mRGBA)
        return cv.warpAffine(raw,m,(1280,720))
    path=dest/'Scene000-Morning.mp4'
    # Existing ambience with a quiet fade into the original Scene 1 audio.
    cmd=[str(ff),'-n','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','1280x720','-framerate','24','-i','pipe:0','-i',str(ambient),'-map','0:v','-map','1:a','-t','7','-af','afade=t=in:d=0.25,afade=t=out:st=6.55:d=0.45','-ar','48000','-ac','2','-c:a','aac','-b:a','192k','-c:v','libx264','-preset','veryfast','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
    targetpre=cv.cvtColor(target,cv.COLOR_RGBA2mRGBA)
    shadows=studio.shadows
    try:
        with subprocess.Popen(cmd,stdin=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW) as proc:
            with proc.stdin:
                for i in range(168):
                    ok,bg=plate.read()
                    if not ok:raise IOError('Bridge')
                    a=frame('Reed',i)
                    a[:,:730]=0
                    if i>=48:a[:,:730]=frame('Pip',i-48)[:,:730]
                    else:a[:,:730]=targetpre[:,:730]
                    # Transition to the actual opening pose once both birds are at rest.
                    w=smooth((i-157)/9)
                    if w:a=cv.addWeighted(a,1-w,targetpre,w,0)
                    a=cv.cvtColor(a,cv.COLOR_mRGBA2RGBA)
                    dx,height=flight(i/24)
                    cfg=dict(preset,pipx=round(preset['pipx']+dx),pipy=round(preset['pipy']-height))
                    # Suppress the cast shadow until the stone is underneath Pip.
                    def contact(p,foot,lift,layer):
                        if height<1:return shadows(p,foot,lift,layer)
                        ground=dict(p,pipy=preset['pipy'])
                        shade=shadows(ground,foot,height,layer)
                        shade[:,:730]*=1-smooth(height/60)
                        return shade
                    studio.shadows=contact
                    layer=studio.stage(a,cfg)[0]
                    result=studio.composite(layer,studio.background(bg,cfg))
                    if i==167:result=final
                    if i in (0,99,126,166,167):cv.imwrite(str(dest/('check-%03d.jpg'%i)),result)
                    proc.stdin.write(result.tobytes())
            if proc.wait():raise RuntimeError('Preview encode failed')
    finally:
        studio.shadows=shadows
        plate.release()
        for c in caps.values():c.release()
    combined=dest/'Scene000-01-02.mp4'
    filters='[0:v]setsar=1[v0];[1:v]setsar=1[v1];[v0][v1]concat=n=2:v=1:a=0,settb=1/24,setpts=N[v];[0:a]atrim=end_sample=336000,asetpts=PTS-STARTPTS[a0];[1:a]atrim=end_sample=576000,asetpts=PTS-STARTPTS[a1];[a0][a1]concat=n=2:v=0:a=1[a]'
    subprocess.run([str(ff),'-n','-loglevel','error','-i',str(path),'-i',str(cut),'-filter_complex',filters,'-map','[v]','-map','[a]','-r','24','-c:v','libx264','-preset','veryfast','-crf','15','-pix_fmt','yuv420p','-c:a','aac','-b:a','192k','-movflags','+faststart',str(combined)],check=True)
    for movie,num in [(path,168),(combined,456)]:
        with av.open(str(movie)) as v:
            assert v.streams.video[0].frames==num and len(v.streams.audio)==1
    assert cv.absdiff(grab(combined,167),grab(combined,168)).mean()<3
    print('Verified landing and join:',combined)

def main():
    if len(sys.argv)!=2 or sys.argv[1] not in ('--check','--test','--run','--compose'):
        raise SystemExit('Choose --check, --test, --run or --compose')
    jobs=prepare()
    if '--check' in sys.argv:return
    if '--test' in sys.argv:
        # Local plumbing test only. Loop an existing shot for the longer Reed pass.
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            sample=Path(tmp)/'test.mp4'
            subprocess.run([str(ff),'-loglevel','error','-stream_loop','1','-i',str(studio.SRC),'-t','7','-an','-c:v','copy',str(sample)],check=True)
            compose(dict(Reed=sample,Pip=studio.SRC),Path(tmp),True)
            import base64
            board=np.vstack([cv.resize(cv.imread(str(Path(tmp)/('check-%03d.jpg'%i))),(320,180)) for i in (0,99,126,166,167)])
            print(base64.b64encode(cv.imencode('.jpg',board,[1,60])[1]).decode())
        return
    paths={a:render(a,*job) for a,job in jobs.items()}
    import datetime
    dest=out/datetime.datetime.now().strftime('Preview-%Y%m%d-%H%M%S')
    dest.mkdir()
    compose(paths,dest)
    print('Outputs:',dest)

if __name__=='__main__':
    try:main()
    except Exception:
        (out/'error.log').write_text(traceback.format_exc(),encoding='utf8')
        raise

