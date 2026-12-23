"""Paper Birds V2. Straight BGRA in memory and in ProRes, linear alpha for compositing."""
import subprocess, tempfile, json, time, wave
from pathlib import Path
import cv2 as cv
import numpy as np
import av

HOME=Path(__file__).resolve().parent
ROOT=HOME.parent
SRC=ROOT/'PaperBirdsAnimatic/Scene002-Magenta-41716/01-Magenta.mp4'
PLATE=ROOT/'PaperBirdsEnvironmentV2/Exports/Golden-Bridge-V2-20261221-145844.mp4'
VOICE=ROOT/'PaperBirdsVoiceStudioV3/Exports/20261221-223044-9a362/H3-Dialogue.wav'
EXPORT=HOME/'Exports'
FF=next((ROOT/'PaperBirdsAnimatic/vendor').rglob('ffmpeg*.exe'),None)
N,FPS,W,H=168,24,1280,720
DEFAULT=dict(adapt=100,protect=9,clear=87,detail=78,spill=96,shrink=0,soft=40,pip=60,pipx=448,pipy=597,reed=60,reedx=888,reedy=602,
             density=62,fuzz=44,follow=100,sun=65,warm=34,blur=14,fringe=45)
cv.setNumThreads(4)

def check():
    for path in [SRC,PLATE,VOICE,FF]:
        if not path or not path.is_file(): raise FileNotFoundError(str(path or 'FFmpeg'))
    for path in (SRC,PLATE):
        with av.open(str(path)) as f:
            v=f.streams.video[0]
            if (v.width,v.height,v.average_rate)!=(W,H,FPS) or v.frames<N:
                raise ValueError('Expected at least seven seconds of 720p24 footage in '+str(path))
    with wave.open(str(VOICE)) as w:
        if w.getnframes()!=7*w.getframerate(): raise ValueError('Unexpected dialogue length')

class Pair:
    def __init__(self):
        self.caps=[cv.VideoCapture(str(p)) for p in (SRC,PLATE)]
        self.last=-1
    def read(self,i):
        if i!=self.last:
            frames=[]
            for cap in self.caps:
                if self.last+1<i<=self.last+10:
                    for _ in range(i-self.last-1): cap.grab()
                elif i!=self.last+1: cap.set(cv.CAP_PROP_POS_FRAMES,i)
                ok,f=cap.read()
                if not ok: raise IOError('Cannot read frame '+str(i))
                frames.append(f)
            self.frames=frames
            self.last=i
        return self.frames
    def close(self):
        for cap in self.caps: cap.release()

def sample(im,adapt):
    # The upper strip is empty through this locked five-second shot.
    measured=np.median(im[:24:3,::5],axis=(0,1))
    fixed=np.array([170,53,199])
    if min(measured[0],measured[2])-measured[1]<65: measured=fixed
    return (fixed+(measured-fixed)*adapt*.01).astype('f')

def single_key(im,p):
    screen=sample(im,p['adapt'])
    b,g,r=cv.split(im)
    # Both red and blue must exceed green. Preserve single-channel gold and indigo.
    excess=cv.subtract(cv.min(b,r),g).astype('f')
    strength=min(screen[0],screen[2])-screen[1]
    lo=p['protect']
    hi=strength*p['clear']*.01
    a=np.clip((hi-excess)/max(1.,hi-lo),0,1)
    # In the transition band, estimate foreground colour from nearby opaque
    # paper. Project mixed pixels onto the local background-to-paper line.
    edge=(a>0)&(a<1)
    y,x=np.nonzero(edge)
    src=im[y,x].astype('f')
    if len(x) and p['detail']:
        core=(a>=.999).astype('uint8')
        weight=cv.boxFilter(core,cv.CV_32F,(11,11),normalize=False)[y,x]
        total=cv.boxFilter(cv.bitwise_and(im,im,mask=core),cv.CV_32F,(11,11),normalize=False)[y,x]
        fg=total/np.maximum(weight[:,None],1)
        d=fg-screen
        est=np.clip(((src-screen)*d).sum(1)/np.maximum((d*d).sum(1),1),0,1)
        amt=np.minimum(weight/8,1)*p['detail']*.01
        a[y,x]+=amt*(est-a[y,x])
    if p['shrink']:
        morph=(cv.erode if p['shrink']>0 else cv.dilate)(a,None)
        a=cv.addWeighted(a,1-abs(p['shrink'])*.01,morph,abs(p['shrink'])*.01,0)
    if p['soft']:
        a=cv.GaussianBlur(a,(7,7),p['soft']*.01)
    # Unmix the actual screen colour on soft edges without tinting opaque paper.
    alpha=np.rint(a*255).astype('uint8')
    y,x=np.nonzero((alpha>0)&(alpha<255))
    rgb=im.copy()
    if p['spill'] and len(x):
        src=im[y,x].astype('f')
        mix=a[y,x,None]
        clean=src+(src-screen)*(1-mix)/np.maximum(.15,mix)
        clean=np.clip(clean,0,255)
        pink=np.maximum(0,np.minimum(clean[:,0],clean[:,2])-clean[:,1]-5)
        clean[:,0]-=pink
        clean[:,2]-=pink
        rgb[y,x]=np.clip(src+(clean-src)*(.01*p['spill']),0,255).astype('uint8')
    # Compressed chroma can reach opaque pixels. Borrow a little interior
    # chroma on the outline while retaining the original luminance and alpha.
    if p['spill']:
        inner=cv.erode(alpha,None,iterations=2)
        mask=(inner>246).astype('uint8')
        yy,xx=np.nonzero((alpha>45)&(inner<180))
        wt=cv.boxFilter(mask,cv.CV_32F,(9,9),normalize=False)[yy,xx]
        total=cv.boxFilter(cv.bitwise_and(im,im,mask=mask),cv.CV_32F,(9,9),normalize=False)[yy,xx]
        ref=total/np.maximum(wt[:,None],1)
        orig=rgb[yy,xx].astype('f')
        diff=orig-ref
        mag=(diff[:,0]+diff[:,2])*.5-diff[:,1]
        k=np.minimum(wt/10,1)*np.clip(mag/45,0,1)*p['spill']*.009
        delta=diff-(diff*np.float32([.114,.587,.299])).sum(1)[:,None]
        rgb[yy,xx]=np.clip(orig-k[:,None]*delta,0,255).astype('uint8')
        # Selectively repair residual pink beyond the narrow V1 edge band.
        if p['fringe']:
            band=cv.erode(alpha,None,iterations=4)
            iy,ix=np.nonzero((alpha>16)&(band<180))
            pix=rgb[iy,ix].astype('f')
            pink=np.minimum(pix[:,0],pix[:,2])-pix[:,1]
            pix[:,1]+=np.maximum(pink-2,0)*p['fringe']*.01
            rgb[iy,ix]=np.clip(pix,0,255).astype('uint8')
    rgb[alpha==0]=0
    return cv.merge((*cv.split(rgb),alpha))

# Calibrated to Magenta V2. Check the gap between the actors on each new take.
SPLIT=730
ANCHORS=((390,683),(864,698))
DEFAULT.update({'adapt': 100, 'protect': 9, 'clear': 87, 'detail': 78, 'spill': 96, 'shrink': 0, 'soft': 40, 'fringe': 45, 'pip': 35, 'pipx': 525, 'pipy': 590, 'reed': 71, 'reedx': 899, 'reedy': 600, 'density': 88, 'fuzz': 44, 'follow': 100, 'sun': 88, 'warm': 34, 'blur': 14, 'r_adapt': 100, 'r_protect': 38, 'r_clear': 87, 'r_detail': 78, 'r_spill': 82, 'r_shrink': 0, 'r_soft': 40, 'r_fringe': 32})

def key(im,p):
    # Derive ownership from the baseline key, independent of both slider banks.
    baseline=single_key(im,DEFAULT)
    _,labels,_,centres=cv.connectedComponentsWithStats((baseline[:,:,3]>0).astype('uint8'))
    reed=(centres[:,0]>=SPLIT)[labels] & (labels!=0)
    # Reserve the original silhouettes, including the thin tip of Reed's beak.
    near=cv.dilate(reed.astype('uint8'),None,iterations=6)>0
    reed |= near & (labels==0)
    pip=baseline if all(p[k]==DEFAULT[k] for k in ('adapt','protect','clear','detail','spill','shrink','soft','fringe')) else single_key(im,p)
    other=single_key(im,{k[2:]:v for k,v in p.items() if k.startswith('r_')})
    np.copyto(pip,other,where=reed[:,:,None])
    return pip

def track(layer):
    # The front foot is the lowest feature. Use the bottom six rows and reject
    # low-opacity outliers. The landing plane is constant even during a hop.
    a=layer[515:,:SPLIT,3]
    rows=np.flatnonzero(np.count_nonzero(a>150,axis=1)>=4)
    if not len(rows): raise ValueError('Pip feet missing. Check the key settings.')
    bottom=rows[-1]
    x=np.median(np.nonzero(a[max(0,bottom-5):bottom+1]>150)[1])
    return float(x),max(0.,683-(515+int(bottom))-1)

def shade(mask,x,y,sx,sy,density):
    x0=max(0,int(x-4*sx));x1=min(W,int(x+4*sx+1))
    y0=max(0,int(y-4*sy));y1=min(H,int(y+4*sy+1))
    if x1<=x0 or y1<=y0: return
    u=(np.arange(x0,x1,dtype='f')-x)/sx
    v=(np.arange(y0,y1,dtype='f')-y)/sy
    patch=mask[y0:y1,x0:x1]
    patch+=(1-patch)*density*np.exp(-.5*(u[None,:]**2+v[:,None]**2))

def shadows(p,foot,lift,layer):
    mask=np.zeros((H,W),'f')
    for actor in ('pip','reed'):
        s=p[actor]*.01
        ispip=actor=='pip'
        height=lift if ispip else 0
        air=min(1.,height/65)*p['follow']*.01
        x=p[actor+'x']+((foot-390)*s if ispip else 0)
        y=p[actor+'y']
        strength=p['density']*.01
        if not strength: continue
        fuzz=p['fuzz']*.01
        dx=p['sun']*.01
        # A shallow cast on the ground, separate from the contact at the toes.
        cx=x+(30 if ispip else -9)*s
        shade(mask,cx+dx*s*(26+height*.48),y+s*(-5+6*air),
              s*(45+10*fuzz+25*air),s*(5+6*fuzz+11*air),
              strength*.39/(1+1.6*air))
        if height>14: continue
        # Find the supporting contour in each source column of the toe band.
        # Map it with the same scale and pivot as the actor. Project down
        # to the landing plane so contact never rises with a foot in flight.
        ax,ay=ANCHORS[0 if ispip else 1]
        left,right=(0,SPLIT) if ispip else (SPLIT,W)
        band=layer[ay-38:ay+6,left:right,3]>138
        cols=np.flatnonzero(band.any(axis=0))
        if not len(cols): continue
        dy=5-np.argmax(band[::-1,cols],axis=0)
        valid=dy>=-25-height
        xx=p[actor+'x']+(cols[valid]+left-ax)*s
        yy=y+(dy[valid]+height)*s
        if not len(xx): continue
        x0=max(0,int(xx.min())-40);x1=min(W,int(xx.max())+41)
        y0=max(0,int(yy.min())-25);y1=min(H,int(yy.max())+26)
        if x1<=x0 or y1<=y0: continue
        xx-=x0
        yy-=y0
        u=np.arange(x1-x0,dtype='f')
        v=np.arange(y1-y0,dtype='f')[:,None]
        # Fill subpixel gaps along each toe. Keep the two feet separate.
        surface=np.interp(u,xx,yy)
        idx=np.minimum(np.searchsorted(xx,u),len(xx)-1)
        dist=np.minimum(abs(xx[idx]-u),abs(xx[np.maximum(idx-1,0)]-u))
        support=np.clip(1.6-dist,0,1)
        t=(v-surface-.35)
        contact=support*np.exp(-.5*(t/(.58+1.15*s))**2)
        ambient=support*np.exp(-.5*((t+.45)/(1.1+s*(2.5+2*fuzz)))**2)
        contact=cv.GaussianBlur(contact.astype('f'),(0,0),1.0,sigmaY=.45)
        ambient=cv.GaussianBlur(ambient.astype('f'),(0,0),2+6*s,sigmaY=.9)
        patch=mask[y0:y1,x0:x1]
        seal=(.78*contact+.39*ambient).clip(0,1)
        patch+=(1-patch)*seal*strength**.68*np.exp(-height*.24)

    return mask

def background(bg,p):
    if p['blur']==0: return bg
    # Keep the stage in focus, progressively soften the distant valley.
    blurred=cv.GaussianBlur(bg,(0,0),p['blur']*.1)
    w=np.clip((.78-np.arange(H,dtype='f')/H)/.46,0,1)
    w=np.repeat((w*w*(3-2*w))[:,None],W,1)
    return cv.blendLinear(blurred,bg,w,1-w)

def stage(layer,p):
    foot,lift=track(layer)
    shadow=shadows(p,foot,lift,layer)
    # Transform premultiplied layers, then composite in straight alpha.
    canvas=np.zeros((H,W,4),np.uint8)
    canvas[:,:,:3]=(39,34,32)
    canvas[:,:,3]=np.rint(255*shadow)
    # Assign whole paper shapes so the beak and raised wing stay intact.
    _,labels,stats,centres=cv.connectedComponentsWithStats((layer[:,:,3]>0).astype('uint8'))
    pip=(centres[:,0]<SPLIT)[labels]
    for j,actor in [(1,'reed'),(0,'pip')]:
        offset=0
        part=layer.copy()
        part[pip if j else ~pip]=0
        ax,ay=ANCHORS[j]
        s=p[actor]*.01
        m=np.float32([[s,0,p[actor+'x']-(ax-offset)*s],[0,s,p[actor+'y']-ay*s]])
        src=cv.cvtColor(part,cv.COLOR_RGBA2mRGBA)
        img=cv.warpAffine(src,m,(W,H))
        y,x=np.nonzero(img[:,:,3])
        if len(y)==0: continue
        fg=img[y,x].astype('f')
        bg=canvas[y,x].astype('f')
        alpha=fg[:,3:4]/255
        under=bg[:,3:4]*(1-alpha)/255
        if p['warm']:
            # Paper highlights favour the side facing the sun.
            side=(p[actor+'x']-x.astype('f'))/(s*440)*p['sun']*.01
            t=np.clip(.24+(p[actor+'y']-y.astype('f'))/(s*(900 if j else 520))+side,0,1)
            fg[:,:3]*=1+(p['warm']*.01*t[:,None])*np.float32([-.11,.05,.22])
        canvas[y,x,:3]=np.clip((fg[:,:3]+bg[:,:3]*under)/(alpha+under)+.5,0,255)
        canvas[y,x,3]=np.rint((alpha+under)[:,0]*255)
    canvas[canvas[:,:,3]==0,:3]=0
    return canvas,shadow,lift*p['pip']*.01

def composite(layer,bg):
    a=layer[:,:,3].astype('f')/255
    return cv.blendLinear(cv.cvtColor(layer,cv.COLOR_BGRA2BGR),bg,a,1-a)

class Cancelled(Exception): pass

def validate(path,film=False):
    with av.open(str(path)) as f:
        v=f.streams.video[0]
        if (not film and (v.codec_context.name!='prores' or '4444' not in str(v.profile) or not v.format.name.startswith('yuva'))) or (v.width,v.height,v.average_rate)!=(W,H,FPS):
            raise ValueError('Invalid ProRes format')
        count=0
        for fr in f.decode(video=0):
            a=fr.to_ndarray(format='bgra')[:,:,3]
            if not film and ((a<10).mean()<.05 or (a>245).mean()<.002): raise ValueError('Inspect matte at frame '+str(count))
            count+=1
        if count!=N: raise ValueError('Incomplete video')
    with av.open(str(path)) as f:
        if abs(sum(fr.samples for fr in f.decode(audio=0))-336000)>(1024 if film else 0): raise ValueError('Incomplete audio')

def export(p,progress,stop,film=False):
    EXPORT.mkdir(exist_ok=True)
    name=time.strftime('Scene002-41716-%Y%m%d-%H%M%S')+'-'+str(time.time_ns()%1000000)
    dest=EXPORT/(name+('-Bridge.mp4' if film else '-Alpha.mov'))
    with tempfile.TemporaryDirectory(dir=EXPORT) as tmp:
        temp=Path(tmp)/dest.name
        cmd=[str(FF),'-hide_banner','-v','error','-f','rawvideo','-pix_fmt','bgra','-s','1280x720',
             '-framerate','24','-i','pipe:0','-i',str(VOICE),'-map','0:v','-map','1:a',
             '-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuva444p10le','-colorspace','bt709',
             '-c:v','prores_ks','-profile:v','4','-alpha_bits','16','-c:a','pcm_s24le',str(temp)]
        if film:
            cmd=cmd[:cmd.index('-vf')]+['-c:v','libx264','-preset','veryfast','-crf','15','-pix_fmt','yuv420p','-c:a','aac','-b:a','192k','-movflags','+faststart',str(temp)]
        pair=Pair()
        try:
            with tempfile.TemporaryFile() as err, subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW) as proc:
                try:
                    with proc.stdin:
                        for i in range(N):
                            if stop.is_set(): raise Cancelled()
                            im,bg=pair.read(i)
                            data=stage(key(im,p),p)[0]
                            if film:
                                data=cv.cvtColor(composite(data,background(bg,p)),cv.COLOR_BGR2BGRA)
                            proc.stdin.write(data.tobytes())
                            progress(i+1)
                except BrokenPipeError:
                    pass
                if proc.wait():
                    err.seek(0)
                    raise RuntimeError(err.read().decode(errors='replace')[-1000:])
        finally:
            pair.close()
        if stop.is_set(): raise Cancelled()
        validate(temp,film)
        if stop.is_set(): raise Cancelled()
        temp.rename(dest)
        dest.with_suffix('.json').write_text(json.dumps(p,indent=2))
    return dest


