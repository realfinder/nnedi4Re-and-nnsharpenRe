import numpy as np,torch,sys,time,pickle
sys.path.insert(0,'/home/claude/nn/di'); from tr import net,fwd
torch.manual_seed(2); torch.set_num_threads(2); rng=np.random.default_rng(3)
def pairs(d): return [(np.stack([o[0::2],o[1::2]]),g[0::2],g[1::2]) for g,o in d]
sets=[pairs(pickle.load(open('train.pkl','rb'))), pairs(pickle.load(open('ft/synth.pkl','rb')))]
P,Q,B=32,48,32
def batch():
    a=np.empty((B,2,P,Q),np.float32); b=np.empty((B,1,P,Q),np.float32); n=np.empty((B,1,P,Q),np.float32); k=0
    while k<B:
        s_=sets[k%2]; x,kept,t=s_[rng.integers(len(s_))]; h,w=t.shape; u=rng.integers(0,h-P); v=rng.integers(0,w-Q+1)
        tt=t[u:u+P,v:v+Q]; s=x[:,u:u+P,v:v+Q]
        if np.abs(tt.astype(float)-s[1]).mean()<2 and rng.random()<.8: continue
        nb=(kept[u:u+P,v:v+Q].astype(np.float32)+kept[u+1:u+P+1,v:v+Q])*.5      # kept lines above and below
        if rng.random()<.5: tt,s,nb=tt[:,::-1],s[:,:,::-1],nb[:,::-1]
        a[k]=s/255.; b[k,0]=tt/255.; n[k,0]=nb/255.; k+=1
    return torch.from_numpy(a),torch.from_numpy(b),torch.from_numpy(n)
N=int(sys.argv[1]); lam=float(sys.argv[2]); out_name=sys.argv[3]
m=net(); m.load_state_dict(torch.load('ft/ck_orig.pt')['m'])
opt=torch.optim.Adam(m.parameters(),6e-4); sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,N,2e-5)
acc=0; t0=time.time(); start=0
import os
if os.path.exists(out_name):
    c=torch.load(out_name); m.load_state_dict(c['m']); start=c['it']
    if 'o' in c: opt.load_state_dict(c['o']); sch.load_state_dict(c['s'])
    else: [sch.step() for _ in range(start)]
    print('resume at',start,flush=True)
for it in range(start+1,N+1):
    a,b,nb=batch(); out=fwd(m,a); d=out-b
    thin=torch.clamp((b-nb).abs()/.1,0,1)                       # detail that only exists on the rebuilt line
    base=(a[:,1:2]-b).abs()
    harm=torch.relu(d.abs()-base-1/255.)                        # worse than nnedi alone: what cuts thin lines
    loss=((1+3*thin)*torch.sqrt(d*d+(1/255.)**2)).mean()+lam*((1+3*thin)*harm).mean()
    opt.zero_grad(); loss.backward(); opt.step(); sch.step(); acc+=loss.item()
    if it%500==0:
        print(it,'loss %.5f'%(acc/500),int(time.time()-t0),'s',flush=True); acc=0
        torch.save({'m':m.state_dict(),'it':it,'o':opt.state_dict(),'s':sch.state_dict()},out_name)
