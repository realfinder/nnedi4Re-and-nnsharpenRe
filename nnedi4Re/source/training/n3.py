import numpy as np, torch, torch.nn.functional as F, sys, glob
sys.path.insert(0,'/home/claude/nn'); torch.set_num_threads(2)
from common import W, luma, REF, NAMES
XD=[8,16,32,48,8,16,32]; YD=[6,6,6,6,4,4,4]; NNS=[16,32,64,128,256]
D0=49*4+5*4+9*4; D0N=4*65+4*5
raw=np.fromfile(W,np.float32)
def offset(nsize,nns,etype=0):
    off=D0+D0N*3; tot=0; res=None
    for j in range(5):
        for i in range(7):
            if (i,j)==(nsize,nns): res=tot
            tot+=NNS[j]*2*(XD[i]*YD[i]+1)*2
    return off+tot*etype+res
def predictor(nsize,nns,q):
    n=NNS[nns]; a=XD[nsize]*YD[nsize]; d1=n*2*(a+1)
    b=raw[offset(nsize,nns)+q*d1:][:d1].astype(np.float64)
    w=b[:2*n*a].reshape(2*n,a).copy(); bias=b[2*n*a:].copy()
    w-=w.mean(1,keepdims=True); w[:n]-=w[:n].mean(0); bias[:n]-=bias[:n].mean()
    return torch.tensor(w,dtype=torch.float32),torch.tensor(bias,dtype=torch.float32)
def predict(x,w,b):
    """x: (N, xdia*ydia) raw 0..255 pixels"""
    m=x.mean(1,keepdim=True); s=(x*x).mean(1,keepdim=True)-m*m
    s=torch.where(s>1e-7,s.clamp(min=1e-7).sqrt(),torch.zeros_like(s))
    inv=torch.where(s>0,1/s.clamp(min=1e-7),s)
    v=((x-m)*inv)@w.T+b; n=w.shape[0]//2
    e=v[:,n:]/(1+v[:,n:].abs())
    return (torch.softmax(v[:,:n],1)*e).sum(1)*5*s[:,0]+m[:,0]
# images: HR luma (rounded). field = even rows, targets = odd rows
def prep(img):
    f=torch.tensor(img[0::2]); t=torch.tensor(img[1::2]); 
    pad=F.pad(f[None,None],(24,24,3,3),mode='reflect')[0,0]
    return pad,t[:f.shape[0]]
def patches(pad,ys,xs,nsize):
    xd,yd=XD[nsize],YD[nsize]
    # missing line y sits between field rows y and y+1 (padded index y+3)
    r=ys[:,None]+3+torch.arange(yd)[None,:]-(yd//2-1)
    c=xs[:,None]+24+torch.arange(xd)[None,:]-(xd//2-1)
    return pad[r[:,:,None],c[:,None,:]].reshape(len(ys),-1)
def cubic(pad,ys,xs):
    g=lambda k: pad[ys+3+k,xs+24]
    return torch.floor((19*(g(0)+g(1))-3*(g(-1)+g(2))+16)/32).clamp(0,254)
def elliott(v): return v/(1+v.abs())
def pscrn_old(pad,ys,xs):
    b=torch.tensor(raw[:D0]); w0=b[:192].reshape(4,48); w0=w0-w0.mean(1,keepdim=True); b0=b[192:196]
    w1=b[196:212].reshape(4,4); b1=b[212:216]; w2=b[216:248].reshape(4,8); b2=b[248:252]
    r=ys[:,None]+3+torch.arange(-1,3)[None,:]; c=xs[:,None]+24+torch.arange(-5,7)[None,:]
    x=pad[r[:,:,None],c[:,None,:]].reshape(len(ys),48)
    t=x@(w0.T/127.5)+b0; t1=torch.cat([t[:,:1],elliott(t[:,1:])],1)
    u=elliott(t1@w1.T+b1); v=torch.cat([t1,u],1)@w2.T+b2
    return torch.maximum(v[:,2],v[:,3])>torch.maximum(v[:,0],v[:,1])  # True -> needs the predictor
def pscrn_new(pad,ys,xs,level):
    b=torch.tensor(raw[D0+D0N*(level-2):][:D0N])
    k=torch.arange(64); w0=torch.stack([b[((k>>3)<<5)+((j&3)<<3)+(k&7)] for j in range(4)]); w0=w0-w0.mean(1,keepdim=True)
    b0=b[256:260]; w1=b[260:276].reshape(4,4); b1=b[276:280]
    bx=(xs//4)*4
    r=ys[:,None]+3+torch.arange(-1,3)[None,:]; c=bx[:,None]+24+torch.arange(-6,10)[None,:]
    x=pad[r[:,:,None],c[:,None,:]].reshape(len(ys),64)
    t=elliott(x@(w0.T/127.5)+b0); v=t@w1+b1
    return ~(v[torch.arange(len(xs)),xs%4]>0)
def images():
    hr=np.load('/home/claude/nn/hr.npy',allow_pickle=True)
    out=[]
    for a in hr:
        a=np.round(a[:a.shape[0]//2*2,:a.shape[1]//4*4]).astype(np.float32); out.append(a); 
    return out[:-20], out[-20:]
def refs():
    out=[]
    for n in NAMES:
        a=np.round(luma(f'{REF}/{n}.png')).astype(np.float32); out.append(a[:a.shape[0]//2*2,:a.shape[1]//4*4])
    return out
def allpix(pad,t):
    h,w=t.shape
    ys,xs=torch.meshgrid(torch.arange(h-0),torch.arange(w),indexing='ij'); return ys.ravel(),xs.ravel()
def evaluate(imgs,select,pred):
    """select(pad,ys,xs)->bool mask of pixels sent to the predictor; returns PSNR of the missing rows, fraction"""
    se=n=np_=0; res=[]
    with torch.no_grad():
        for img in imgs:
            for a in (img,img.T[:img.shape[1]//2*2,:img.shape[0]//4*4]):
                pad,t=prep(a); ys,xs=allpix(pad,t); gt=t[ys,xs]
                o=cubic(pad,ys,xs); m=select(pad,ys,xs)
                if m.any(): o[m]=pred(pad,ys[m],xs[m])
                o=torch.floor(o+.5).clamp(0,255)
                res.append((float(((o-gt)**2).mean()),float(m.float().mean())))
    r=np.array(res)
    return float(np.mean(10*np.log10(255**2/np.maximum(r[:,0],1e-6)))), float(r[:,1].mean())
