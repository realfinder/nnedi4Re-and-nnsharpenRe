import numpy as np, torch, torch.nn as nn, sys, time
torch.manual_seed(1); torch.set_num_threads(2)
C=24; DIL=[1,1,2,3,2,1,1]
def net():
    L=[]
    for i,d in enumerate(DIL):
        c=nn.Conv2d(1 if i==0 else C,1 if i==len(DIL)-1 else C,3,padding=d,dilation=d,padding_mode='replicate'); L.append(c)
        if i<len(DIL)-1: L.append(nn.LeakyReLU(.1))
    with torch.no_grad():
        for c in L[::2]: nn.init.kaiming_normal_(c.weight,a=.1); c.bias*=0
        L[-1].weight*=.05
    return nn.Sequential(*L)
if __name__=='__main__':
    name,iters,init=sys.argv[1],int(sys.argv[2]),sys.argv[3]
    hr=np.load('hr.npy',allow_pickle=True); x=np.load(f'x{name}.npy',allow_pickle=True)
    rng=np.random.default_rng(0); P=40; B=16
    m=net()
    if init!='-': m.load_state_dict(torch.load(init))
    opt=torch.optim.Adam(m.parameters(),3e-3 if init=='-' else 1e-3)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,iters,1e-5)
    def batch(lo,hi):
        a=np.empty((B,1,P,P),np.float32); b=a.copy(); k=0
        while k<B:
            i=rng.integers(lo,hi); h,w=hr[i].shape; u=rng.integers(0,h-P); v=rng.integers(0,w-P)
            t=hr[i][u:u+P,v:v+P]
            if t.std()<6 and rng.random()<.9: continue
            s=x[i][u:u+P,v:v+P]; 
            if rng.random()<.5: t,s=t.T,s.T
            if rng.random()<.5: t,s=t[::-1],s[::-1]
            if rng.random()<.5: t,s=t[:,::-1],s[:,::-1]
            a[k,0]=s/255.; b[k,0]=t/255.; k+=1
        return torch.from_numpy(a),torch.from_numpy(b)
    n=len(hr); t0=time.time(); acc=np.zeros(2)
    for it in range(1,iters+1):
        if it==1 and init=="-": pass
        a,b=batch(0,n-20); out=a+m((a-.5)*4)*.25; loss=(out-b).abs().mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        acc+=[((a-b)**2).mean().item(),((out.detach()-b)**2).mean().item()]
        if it%500==0:
            print(name,it,'in %.2f out %.2f dB'%tuple(-10*np.log10(acc/500)),int(time.time()-t0),'s',flush=True); acc[:]=0
            torch.save(m.state_dict(),f'm{name}.pt')
