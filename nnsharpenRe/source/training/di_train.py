import numpy as np,torch,torch.nn as nn,sys,time,os
torch.manual_seed(1); torch.set_num_threads(2)
C=24; DIL=[1,1,2,2,1,1]
def net():
    L=[]
    for i,d in enumerate(DIL):
        L.append(nn.Conv2d(2 if i==0 else C,1 if i==len(DIL)-1 else C,3,padding=d,dilation=d,padding_mode='replicate'))
        if i<len(DIL)-1: L.append(nn.LeakyReLU(.1))
    with torch.no_grad():
        for c in L[::2]: nn.init.kaiming_normal_(c.weight,a=.1); c.bias*=0
        L[-1].weight*=0
    return nn.Sequential(*L)
def fwd(m,x): return x[:,1:2]+m((x-.5)*4)*.05      # x: [kept lines, rebuilt lines]
if __name__=='__main__':
    import pickle; data=pickle.load(open('train.pkl','rb'))
    pairs=[(np.stack([o[0::2],o[1::2]]),g[1::2]) for g,o in data]
    rng=np.random.default_rng(0); P,Q,B=32,48,32
    def batch():
        a=np.empty((B,2,P,Q),np.float32); b=np.empty((B,1,P,Q),np.float32); k=0
        while k<B:
            x,t=pairs[rng.integers(len(pairs))]; h,w=t.shape; u=rng.integers(0,h-P+1); v=rng.integers(0,w-Q+1)
            tt=t[u:u+P,v:v+Q]; s=x[:,u:u+P,v:v+Q]
            if np.abs(tt.astype(float)-s[1]).mean()<2 and rng.random()<.8: continue
            if rng.random()<.5: tt,s=tt[:,::-1],s[:,:,::-1]
            a[k]=s/255.; b[k,0]=tt/255.; k+=1
        return torch.from_numpy(a),torch.from_numpy(b)
    N=int(sys.argv[1]); m=net(); opt=torch.optim.Adam(m.parameters(),2e-3); start=0
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,N,2e-5)
    if os.path.exists('ck.pt'):
        c=torch.load('ck.pt'); m.load_state_dict(c['m']); opt.load_state_dict(c['o']); sch.load_state_dict(c['s']); start=c['it']
    acc=np.zeros(2); t0=time.time()
    for it in range(start+1,N+1):
        a,b=batch(); out=fwd(m,a); d=out-b
        loss=torch.sqrt(d*d+(1/255.)**2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        acc+=[((a[:,1:2]-b)**2).mean().item(),(d.detach()**2).mean().item()]
        if it%500==0:
            print(it,'in %.3f out %.3f dB'%tuple(-10*np.log10(acc/500)),int(time.time()-t0),'s',flush=True); acc[:]=0
            torch.save({'m':m.state_dict(),'o':opt.state_dict(),'s':sch.state_dict(),'it':it},'ck.pt')
