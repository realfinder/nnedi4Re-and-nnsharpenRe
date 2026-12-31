from n3 import *
import torch.nn as nn
torch.manual_seed(1)
C=8
class PS(nn.Module):
    def __init__(s):
        super().__init__()
        s.w1=nn.Parameter(torch.randn(C,1,4,5)*.5); s.b1=nn.Parameter(torch.zeros(C))
        s.c2=nn.Conv2d(C,C,(1,5)); s.c3=nn.Conv2d(C,1,1)
    def first(s): return s.w1-s.w1.mean((2,3),keepdim=True)
    def forward(s,f):   # f: (N,1,rows,W) field/255 padded: 1 row above, 2 below, 4 cols each side
        x=elliott(F.conv2d(f,s.first(),s.b1)*4); x=elliott(s.c2(x)); return s.c3(x)[:,0]
def fpad(field): return F.pad((field/255)[None,None],(4,4,1,2),mode='reflect')
def select(m,th):
    def f(pad,ys,xs):
        field=pad[3:-3,24:-24]; out=m(fpad(field))[0]; return out[ys,xs]>th
    return f
if __name__=='__main__':
    tr,va=images(); w,b=predictor(0,1,0); data=[]
    with torch.no_grad():
        for i,img in enumerate(tr):
            a=img if i%2 else img.T[:img.shape[1]//2*2,:img.shape[0]//4*4]
            pad,t=prep(a); ys,xs=allpix(pad,t); gt=t[ys,xs]
            nn_=torch.floor(predict(patches(pad,ys,xs,0),w,b)+.5).clamp(0,255); cu=cubic(pad,ys,xs)
            data.append((fpad(pad[3:-3,24:-24])[0,0],((cu-gt)**2-(nn_-gt)**2).reshape(t.shape).contiguous()))
    print('labels ready',flush=True)
    m=PS(); opt=torch.optim.Adam(m.parameters(),1e-2); its=8000; sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,its,1e-4)
    rng=np.random.default_rng(0); P=64; lam=2.0; acc=0
    for it in range(1,its+1):
        x=[];g=[]
        for _ in range(16):
            f,d=data[rng.integers(len(data))]; u=rng.integers(0,d.shape[0]-P//2); v=rng.integers(0,d.shape[1]-P)
            x.append(f[u:u+P//2+3,v:v+P+8]); g.append(d[u:u+P//2,v:v+P])
        x=torch.stack(x)[:,None]; g=torch.stack(g)
        out=m(x); wt=(g-lam).abs().clamp(max=400)
        loss=(F.binary_cross_entropy_with_logits(out,(g>lam).float(),reduction='none')*wt).sum()/wt.sum()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step(); acc+=loss.item()
        if it%1000==0: print(it,acc/1000,flush=True); acc=0; torch.save(m.state_dict(),'ps.pt')
    P_=lambda p,y,x: predict(patches(p,y,x,0),w,b)
    for th in (-2,-1,-.5,0,.5,1,2):
        print('th',th,'val %.3f frac %.3f'%evaluate(va,select(m,th),P_),'| refs %.3f %.3f'%evaluate(refs(),select(m,th),P_),flush=True)
