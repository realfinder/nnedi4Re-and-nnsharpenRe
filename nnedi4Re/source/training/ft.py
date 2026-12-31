from n3 import *
from ps import PS, select
import time
m=PS(); m.load_state_dict(torch.load('ps.pt')); m.eval(); tr,va=images(); rf=refs()
pads=[];GT=[];IDX=[]
with torch.no_grad():
    for img in tr:
        for a in (img,img.T[:img.shape[1]//2*2,:img.shape[0]//4*4]):
            pad,t=prep(a); ys,xs=allpix(pad,t); k=select(m,0.)(pad,ys,xs)
            pads.append(pad); GT.append(t[ys[k],xs[k]]); IDX.append((ys[k],xs[k]))
def data(nsize,n=1500):
    rng=np.random.default_rng(0); X=[];Y=[]
    for p,g,(ys,xs) in zip(pads,GT,IDX):
        s=torch.from_numpy(rng.choice(len(g),min(n,len(g)),replace=False))
        X.append(patches(p,ys[s],xs[s],nsize).to(torch.uint8)); Y.append(g[s])
    return torch.cat(X),torch.cat(Y)
sel=select(m,0.)
out=torch.load('ft.pt',weights_only=False)
for nsize in (0,4,6,1,5,2,3):
    X=None; X,Y=data(nsize,1500 if nsize!=3 else 1000); print('samples',len(Y),flush=True)
    for nns in (0,1,2,3,4):
      for q in (0,1):
        if (nsize,nns,q) in out: continue
        w,b=predictor(nsize,nns,q)
        W_=w.clone().requires_grad_(); B=b.clone().requires_grad_()
        P0=lambda p,y,x: predict(patches(p,y,x,nsize),w,b)
        P1=lambda p,y,x: predict(patches(p,y,x,nsize),W_,B)
        opt=torch.optim.Adam([{'params':W_,'lr':float(w.std())*.004},{'params':B,'lr':float(b.std())*.004}])
        its=3000 if nns>2 else 4000; sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,its,0); g=torch.Generator().manual_seed(1)
        for it in range(its):
            i=torch.randint(0,len(Y),(512,),generator=g)
            loss=(predict(X[i].float(),W_,B)-Y[i]).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        a=evaluate(va,sel,P0)[0]; c=evaluate(va,sel,P1)[0]; a2=evaluate(rf,sel,P0)[0]; c2=evaluate(rf,sel,P1)[0]
        keep=c>a and c2>a2
        out[(nsize,nns,q)]=((W_ if keep else w).detach().numpy(),(B if keep else b).detach().numpy(),keep)
        print(nsize,nns,q,'val %.4f->%.4f refs %.4f->%.4f'%(a,c,a2,c2),'kept' if keep else 'original',flush=True)
        torch.save(out,'ft.pt')
