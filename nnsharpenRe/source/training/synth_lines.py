# line-art pictures (thin outlines, spurs, small rings), softened and ringed like an old anime transfer
import numpy as np,pickle,os,sys,subprocess
from PIL import Image,ImageDraw,ImageFilter
sys.path.insert(0,'/home/claude/nn/di'); os.chdir('/home/claude/nn/di')
from gen import run,ThreadPoolExecutor
def picture(seed,S=256,K=4):
    r=np.random.default_rng(seed)
    bg=int(r.integers(90,235)); im=Image.new('L',(S*K,S*K),bg); d=ImageDraw.Draw(im)
    col=lambda: int(r.integers(5,70)) if r.random()<.7 else int(r.integers(0,256))
    pt=lambda: (float(r.uniform(0,S*K)),float(r.uniform(0,S*K)))
    for _ in range(int(r.integers(8,18))):            # flat cels with outlines
        c=np.array(pt()); n=int(r.integers(3,7)); a=np.sort(r.uniform(0,6.283,n)); rad=r.uniform(8,40,n)*K
        p=[tuple(c+rad[i]*np.array([np.cos(a[i]),np.sin(a[i])])) for i in range(n)]
        d.polygon(p,fill=int(r.integers(20,240))); d.line(p+p[:1],fill=col(),width=int(r.uniform(.8,2.8)*K),joint='curve')
    for _ in range(int(r.integers(30,70))):           # thin strokes, spurs and rings
        x,y=pt(); w=int(r.uniform(.9,3.2)*K); c=col(); kind=r.random()
        if kind<.6:
            p=[(x,y)]; ang=r.uniform(0,6.283)
            for _ in range(int(r.integers(1,4))):
                L=r.uniform(4,35)*K; ang+=r.normal(0,.5); x+=L*np.cos(ang); y+=L*np.sin(ang)*(.5 if r.random()<.5 else 1); p.append((x,y))
            d.line(p,fill=c,width=w,joint='curve')
        elif kind<.75:
            q=r.uniform(3,10)*K; d.ellipse([x,y,x+q,y+q*r.uniform(.6,1.3)],outline=c,width=w)
        else:                                          # thick bar with a small prong hanging from it
            ang=r.uniform(-.6,.6); L=r.uniform(10,30)*K; x2,y2=x+L*np.cos(ang),y+L*np.sin(ang)
            d.line([(x,y),(x2,y2)],fill=c,width=int(r.uniform(4,9)*K))
            t=r.uniform(0,1); bx,by=x+(x2-x)*t,y+(y2-y)*t; b=ang+r.choice([-1,1])*r.uniform(.3,1.4)
            l=r.uniform(5,14)*K; d.line([(bx,by),(bx+l*np.cos(b),by+l*np.sin(b))],fill=c,width=int(r.uniform(.8,2)*K))
    a=np.asarray(im.resize((S,S),Image.BOX).filter(ImageFilter.GaussianBlur(float(r.uniform(.3,.9))))).astype(float)
    bl=np.asarray(Image.fromarray(a.astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2))).astype(float)
    a+=r.uniform(0,.9)*(a-bl)+r.normal(0,r.uniform(0,2.5),a.shape)
    return np.clip(a+.5,0,255).astype(np.uint8)
def one(k):
    g=picture(k); return np.stack([g,run(g,'nnedi4Re(Src(),field=1)',f's{k}')])
if __name__=='__main__':
    with ThreadPoolExecutor(2) as p: d=list(p.map(one,range(int(sys.argv[1]))))
    pickle.dump(d,open('ft/synth.pkl','wb')); Image.fromarray(np.concatenate([d[0][0],d[1][0],d[2][0]],1)).save('ft/synth.png'); print(len(d))
