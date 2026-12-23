from engine import (HOME, EXPORT, DEFAULT, FPS, N, W, H, Pair, check, key, sample,
                    stage, background, composite, export, Cancelled, VOICE)
from pathlib import Path
import tkinter as tk
from tkinter import ttk,messagebox,filedialog
from PIL import Image,ImageTk
import threading,queue,os,time,json,traceback,winsound
import cv2 as cv
import numpy as np

BG='#102629'; PANEL='#183438'; INK='#fff4dd'; DIM='#b0c9c4'
GOLD='#ffcd82'; MINT='#8bdbc5'; TRACK='#365458'
LAST=HOME/'last.json'
CONTROLS=[
 ('adapt','Adaptive screen',0,100,'Blend the V2 baseline with the screen sampled on each frame.'),
 ('protect','Protect details',0,38,'Raise to retain faint feather edges. Lower if pink survives.'),
 ('clear','Screen threshold',45,112,'Lower to clear more background. Raise to keep softer edges.'),
 ('detail','Motion detail',0,100,'Use nearby paper colours to recover soft, moving wings.'),
 ('spill','Edge colour cleanup',0,100,'Remove reflected magenta and borrow colour from inner feathers.'),
 ('shrink','Edge contraction',-100,100,'Positive shrinks the matte. Negative expands it. 100 = one pixel.'),
 ('soft','Feather',0,180,'Soften the matte in hundredths of a pixel.'),
 ('fringe','Feather cleanup',0,100,'Reduce traces of pink on fine tips while keeping their alpha.'),
 ('pip','Pip scale (%)',25,115,'Scale around the landing point.'),
 ('pipx','Pip X',0,1280,'First contact position in pixels.'),
 ('pipy','Pip ground',0,720,'Move Pip and his landing plane together.'),
 ('reed','Reed scale (%)',25,115,'Scale Reed around his feet.'),
 ('reedx','Reed X',0,1280,'Horizontal position of the planted foot.'),
 ('reedy','Reed ground',0,720,'Vertical position of the planted foot.'),
 ('density','Shadow strength',0,100,'Set to zero to export only the birds.'),
 ('fuzz','Softness',0,100,'Width of the soft shadow at ground level.'),
 ('follow','Hop response',0,100,'Higher values soften and fade the contact as Pip rises.'),
 ('sun','Cast direction',-100,100,'Positive casts shadows to the right, with light from the left.'),
 ('warm','Warm light',0,100,'Apply soft directional warmth to the paper.'),
 ('blur','Valley blur',0,50,'Background depth effect in tenths of a pixel. Bridge and MP4 only.')]
MODES=['Bridge','Shadows','Checker','Matte','Original','Black','White']
CONTROLS += [('r_'+k,title,lo,hi,desc) for k,title,lo,hi,desc in CONTROLS[:8]]

def box(p,color=None):
    return tk.Frame(p,bg=color or p['bg'])
def text(p,s,colour=INK,size=10,bold=False,**kw):
    return tk.Label(p,text=s,bg=p['bg'],fg=colour,font=('Segoe UI',size,'bold' if bold else 'normal'),anchor='w',**kw)
def btn(p,s,fn,gold=False):
    return tk.Button(p,text=s,command=fn,bg=GOLD if gold else TRACK,fg=BG if gold else INK,
        font=('Segoe UI',10,'bold'),activebackground=MINT,activeforeground=BG,
        padx=10,pady=5,relief='flat',bd=0,cursor='hand2')
def load(path):
    data=json.loads(path.read_text(encoding='utf8'))
    return {k:max(lo,min(hi,int(data.get(k,DEFAULT[k])))) for k,_,lo,hi,_ in CONTROLS}

class Studio:
    def __init__(self,r):
        self.r=r
        r.title('Paper Birds   /   Scene 1 independent keys')
        r.configure(bg=BG)
        r.geometry('%dx%d'%(min(1600,r.winfo_screenwidth()-60),min(940,r.winfo_screenheight()-100)))
        r.minsize(1120,700)
        self.pair=Pair()
        self.params=DEFAULT.copy()
        if LAST.exists():
            try: self.params=load(LAST)
            except Exception: pass
        self.i=0; self.mode='Bridge';self.playing=False;self.dirty=True
        self.sound=False; self.running=False;self.closing=False
        self.events=queue.Queue();self.stop=threading.Event()
        self.aim=None
        self.cache={};self.signature=None
        self.checker=np.repeat((np.kron((np.indices((36,64)).sum(0)%2)*32+75,np.ones((20,20))).astype('uint8'))[:,:,None],3,axis=2)
        top=box(r);top.pack(fill='x',padx=18,pady=12)
        text(top,'Paper Birds',GOLD,16,True).pack(side='left')
        text(top,'   /   Scene 1 independent keys',INK,16).pack(side='left')
        btn(top,'Open exports',self.folder).pack(side='right')
        text(top,'MAGENTA V2     /     720p     /     24 fps     /     5 s      ',DIM,10,True).pack(side='right')
        right=box(r,PANEL);right.pack(side='right',fill='y',padx=(0,16),pady=(0,14))
        left=box(r);left.pack(fill='both',expand=True,padx=16,pady=(0,14))
        row=box(left);row.pack(fill='x',pady=(0,8))
        self.buttons={}
        for m in MODES:
            b=btn(row,m,lambda m=m:self.mode_set(m))
            b.pack(side='left',padx=(0,4)); self.buttons[m]=b
        self.mode_set('Bridge')
        self.canvas=tk.Canvas(left,bg='#08181a',highlightthickness=0,cursor='crosshair')
        self.canvas.pack(fill='both',expand=True)
        self.canvas.bind('<Configure>',self.invalidate)
        self.canvas.bind('<Button-1>',self.zoom)
        self.canvas.bind('<Button-3>',lambda e:self.unzoom())
        self.bar=tk.Scale(left,from_=0,to=N-1,showvalue=False,orient='horizontal',highlightthickness=0,
            bd=0,bg=MINT,activebackground=GOLD,troughcolor=TRACK,sliderlength=14,width=10)
        self.bar.pack(fill='x',pady=8)
        self.bar.bind('<Button-1>',lambda e:self.pause())
        self.bar.configure(command=self.scrub)
        controls=box(left);controls.pack(fill='x')
        self.playbtn=btn(controls,'Play',self.toggle,True)
        self.playbtn.pack(side='left')
        for s,fn in [('First',lambda:self.go(0)),('◀',lambda:self.go(self.i-1)),('▶',lambda:self.go(self.i+1)),('Play with voice',self.speak)]:
            btn(controls,s,fn).pack(side='left',padx=(5,0))
        self.clock=text(controls,'',MINT,10,True);self.clock.pack(side='right')
        self.info=text(left,'',DIM,9);self.info.pack(fill='x',pady=(6,0))
        right.configure(width=362)
        right.pack_propagate(False)
        side=box(right);side.pack(fill='both',expand=True,padx=14,pady=12)
        tabs=box(side);tabs.pack(fill='x')
        self.pages=[box(side) for _ in range(4)]
        self.tabs=[]
        for i,s in enumerate(['Pip','Place','Light','Reed']):
            b=btn(tabs,s,lambda i=i:self.page(i));b.pack(side='left',fill='x',expand=True,padx=1)
            self.tabs.append(b)
        self.hint=text(side,'Hover over a control for guidance.',DIM,9,wraplength=289,justify='left',height=2)
        self.hint.pack(fill='x',pady=4)
        self.vars={};self.labels={}
        for j,(k,title,lo,hi,desc) in enumerate(CONTROLS):
            parent=self.pages[0 if j<8 else 1 if j<14 else 2 if j<20 else 3]
            row=box(parent);row.pack(fill='x',pady=3)
            lab=text(row,title,INK,9);lab.pack(side='left')
            self.labels[k]=text(row,str(self.params[k]),MINT,9,True,width=4)
            self.labels[k].pack(side='right')
            v=self.vars[k]=tk.IntVar(value=self.params[k])
            slider=tk.Scale(row,from_=lo,to=hi,variable=v,showvalue=False,orient='horizontal',
                highlightthickness=0,bd=0,width=12,bg=MINT,activebackground=GOLD,troughcolor=TRACK,
                sliderlength=12,length=96)
            slider.pack(side='right',fill='x',expand=True,padx=6)
            v.trace_add('write',lambda *args,k=k:self.adjust(k))
            for w in (lab,slider):
                w.bind('<Enter>',lambda e,d=desc:self.hint.config(text=d))
            lab.bind('<Double-Button-1>',lambda e,k=k:self.vars[k].set(DEFAULT[k]))
        pp=self.pages[1]
        text(pp,'Use the first frame to set the foot anchors. Pip keeps his original hop motion.',DIM,9,wraplength=310,justify='left').pack(fill='x',pady=6)
        btn(pp,'Stone and path',lambda:self.apply({k:DEFAULT[k] for k,_,_,_,_ in CONTROLS[8:14]})).pack(fill='x',pady=3)
        btn(pp,'Original framing',lambda:self.apply(dict(pip=100,pipx=280,pipy=695,reed=100,reedx=1068,reedy=704))).pack(fill='x')
        lp=self.pages[2]
        row=box(lp);row.pack(fill='x',pady=7)
        btn(row,'No shadows',lambda:self.apply(dict(density=0))).pack(side='left')
        btn(row,'Sunlit bridge',lambda:self.apply({k:DEFAULT[k] for k,_,_,_,_ in CONTROLS[14:20]})).pack(side='right')
        text(lp,'Shadows and warmth are included in both exports. Valley blur applies only to the bridge.',DIM,9,wraplength=305,justify='left').pack(fill='x')
        self.page(3)
        bottom=box(side);bottom.pack(side='bottom',fill='x')
        row=box(bottom);row.pack(fill='x',pady=8)
        for s,fn in [('Reset',lambda:self.apply(DEFAULT)),('Load',self.open),('Save preset',self.save)]:
            btn(row,s,fn).pack(side='left',expand=True,fill='x',padx=1)
        self.status=text(bottom,'MOV with alpha   /   MP4 with bridge',DIM,9,wraplength=290)
        self.status.pack(fill='x')
        self.progress=ttk.Progressbar(bottom,maximum=N);self.progress.pack(fill='x',pady=6)
        row=box(bottom);row.pack(fill='x')
        self.exportbtn=btn(row,'ProRes 4444 MOV',self.start_export,True)
        self.exportbtn.pack(side='left',expand=True,fill='x')
        self.film=btn(row,'Bridge MP4',lambda:self.start_export(True))
        self.film.pack(side='right',expand=True,fill='x',padx=(4,0))
        for seq,fn in [('<space>',self.toggle),('<Left>',lambda:self.go(self.i-1)),('<Right>',lambda:self.go(self.i+1)),('<Escape>',self.unzoom)]:
            r.bind(seq,lambda e,fn=fn:(fn(),'break')[1])
        r.protocol('WM_DELETE_WINDOW',self.close)
        self.tick()

    def page(self,idx):
        for i,p in enumerate(self.pages):
            p.pack_forget()
            self.tabs[i].configure(bg=MINT if i==idx else TRACK,fg=BG if i==idx else INK)
        self.pages[idx].pack(fill='x',pady=3)
    def invalidate(self,*a): self.dirty=True
    def adjust(self,k):
        self.params[k]=self.vars[k].get()
        self.labels[k].configure(text=str(self.params[k]))
        self.invalidate()
    def apply(self,data):
        for k,v in data.items(): self.vars[k].set(v)
    def mode_set(self,m):
        self.mode=m
        for name,b in self.buttons.items(): b.config(bg=MINT if name==m else TRACK,fg=BG if name==m else INK)
        self.invalidate()
    def folder(self):
        EXPORT.mkdir(exist_ok=True)
        os.startfile(str(EXPORT))
    def save(self):
        file=filedialog.asksaveasfilename(initialdir=HOME,defaultextension='.json',filetypes=[('Preset','*.json')])
        if file: Path(file).write_text(json.dumps(self.params,indent=2))
    def open(self):
        file=filedialog.askopenfilename(initialdir=HOME,filetypes=[('Preset','*.json')])
        if file:
            try: self.apply(load(Path(file)))
            except Exception as e: messagebox.showerror('Invalid preset',str(e))
    def pause(self):
        self.playing=False
        if self.sound: winsound.PlaySound(None,0)
        self.sound=False
        self.playbtn.config(text='Play')
    def toggle(self):
        if self.playing: self.pause()
        else:
            self.playing=True;self.start=time.monotonic()-self.i/FPS
            self.playbtn.config(text='Pause')
    def speak(self):
        self.go(0)
        try:
            winsound.PlaySound(str(VOICE),winsound.SND_FILENAME|winsound.SND_ASYNC|winsound.SND_NODEFAULT)
            self.sound=True
        except RuntimeError:
            messagebox.showerror('Audio','Could not play the dialogue WAV.');return
        self.toggle()
    def go(self,i):
        self.pause();self.i=i%N;self.invalidate()
    def scrub(self,s):
        if not self.playing and int(s)!=self.i: self.go(int(s))
    def zoom(self,e):
        if self.aim: self.unzoom();return
        if not hasattr(self,'rect'): return
        x,y,w,h=self.rect
        if x<=e.x<x+w and y<=e.y<y+h:
            self.aim=(int((e.x-x)*W/w),int((e.y-y)*H/h));self.invalidate()
    def unzoom(self):
        self.aim=None;self.invalidate()
    def render_view(self):
        im,bg=self.pair.read(self.i)
        lift=0
        if self.mode=='Original': result=im
        else:
            data,shadow,lift=stage(key(im,self.params),self.params)
            if self.mode=='Shadows':
                result=cv.cvtColor(np.rint(255*shadow).astype('uint8'),cv.COLOR_GRAY2BGR)
            elif self.mode=='Matte': result=cv.cvtColor(data[:,:,3],cv.COLOR_GRAY2BGR)
            else:
                if self.mode=='Bridge': bg=background(bg,self.params)
                elif self.mode=='Checker': bg=self.checker
                elif self.mode in ('Black','White'): bg=np.full_like(bg,255 if self.mode=='White' else 0)
                result=composite(data,bg)
        return result,lift,sample(im,self.params['adapt'])[::-1].astype(int)
    def draw(self):
        # Keep one full-resolution loop. Each new view or adjustment invalidates it.
        signature=(self.mode,tuple(sorted(self.params.items())))
        if signature!=self.signature:
            self.cache.clear()
            self.signature=signature
        if self.i not in self.cache:
            self.cache[self.i]=self.render_view()
        result,lift,rgb=self.cache[self.i]
        if self.aim:
            xx=max(0,min(W-320,self.aim[0]-160)); yy=max(0,min(H-180,self.aim[1]-90))
            result=result[yy:yy+180,xx:xx+320]
        w,h=self.canvas.winfo_width(),self.canvas.winfo_height()
        scale=min(w/W,h/H)
        u,v=max(1,int(W*scale)),max(1,int(H*scale))
        self.rect=((w-u)//2,(h-v)//2,u,v)
        preview=cv.resize(result,(u,v),interpolation=cv.INTER_LINEAR if not self.aim else cv.INTER_NEAREST)
        self.image=ImageTk.PhotoImage(Image.fromarray(cv.cvtColor(preview,cv.COLOR_BGR2RGB)))
        self.canvas.delete('all')
        self.canvas.create_image(*self.rect[:2],anchor='nw',image=self.image)
        self.clock.configure(text=f'{self.i:03d} / 119     {self.i/FPS:.2f} s')
        self.info.configure(text=('Click to return to fit' if self.aim else 'Click the image for 4× inspection')+'     •     Screen  #%02X%02X%02X'%tuple(rgb)+('' if self.mode=='Original' else f'     •     Pip lift  {lift:.0f} px'))
        self.bar.set(self.i)
        self.dirty=False

    def start_export(self,film=False):
        if self.running:
            self.stop.set();self.status.config(text='Cancelling...');return
        self.pause()
        self.stop.clear()
        settings=self.params.copy()
        self.running=True
        self.film.config(state='disabled')
        self.exportbtn.config(text='Cancel export')
        self.status.config(text='Rendering current settings...')
        def work():
            try:
                path=export(settings,lambda i:self.events.put(('progress',i)),self.stop,film)
                self.events.put(('saved',path))
            except Cancelled: self.events.put(('cancel',None))
            except Exception:
                self.events.put(('error',traceback.format_exc()))
        threading.Thread(target=work,daemon=False).start()
    def tick(self):
        while not self.events.empty():
            kind,data=self.events.get_nowait()
            if kind=='progress':
                self.progress['value']=data
                self.status.config(text=f'Exporting frame {data} of 120' if data<N else 'Verifying video and dialogue...')
            else:
                self.running=False
                self.exportbtn.config(text='ProRes 4444 MOV')
                self.film.config(state='normal')
                if self.closing: self.close();return
                if kind=='saved':
                    self.status.config(text='Verified export saved in Exports')
                    if messagebox.askyesno('Export complete',str(data)+'\n\nOpen the export folder?'):self.folder()
                else:
                    self.progress['value']=0
                    self.status.config(text='Export stopped')
                    if kind=='error': messagebox.showerror('Export failed',data)
        if self.playing:
            frame=int((time.monotonic()-self.start)*FPS)
            if frame>=N and self.sound:
                self.go(N-1)
            elif frame%N!=self.i:
                self.i=frame%N;self.invalidate()
        if self.dirty:
            try: self.draw()
            except Exception:
                self.pause();self.dirty=False
                messagebox.showerror('Preview failed',traceback.format_exc())
        self.r.after(4 if self.playing else 15,self.tick)
    def close(self):
        self.pause()
        if self.running:
            if messagebox.askyesno('Close Scene 1 independent keys','Cancel this export and close?'):
                self.closing=True;self.stop.set()
            return
        LAST.write_text(json.dumps(self.params,indent=2))
        self.pair.close();self.r.destroy()

if __name__=='__main__':
    check()
    root=tk.Tk()
    app=Studio(root)
    root.mainloop()

