import sys, os, subprocess, numpy as np, torch
sys.path.insert(0,'/home/claude/nn')
from common import luma, psnr, REF
from train import net
torch.set_num_threads(2); os.chdir('/home/claude/nn')
ENV={**os.environ,'LD_LIBRARY_PATH':'/home/claude/nn/avsb/avs_core'}
def ours4(n):
    p=f'tm/{n}_n4.npy'
    if not os.path.exists(p):
        y=np.round(luma(f'{REF}/{n}.png')).astype(np.uint8); h,w=y.shape; y.tofile('t/i.raw')
        subprocess.run(['./host_linux','./libnnedi4.so','i.raw',str(w),str(h),'o.raw','Import("w.avsi")\nSrc().nnedi4_rpow2(rfactor=4)'],cwd='t',env=ENV,check=True,capture_output=True)
        np.save(p,np.fromfile('t/o.raw',np.uint8).reshape(4*h,4*w).astype(np.float32))
    return np.load(p)
G={'bx':['camera_man','car_show','castle'],'lz3':['wc','lighthouse']}
def his(n,g): return luma(f'{REF}/{n}_4x_nnedi4-pp3_nnsharpen-{g}.png')
def inputs(n):
    l=[ours4(n)]; p=f'{REF}/{n}_4x_nnedi4.png'
    if os.path.exists(p): l.append(luma(p))
    return l
def apply(m,u):
    with torch.no_grad(): return np.clip(u+m((torch.from_numpy(u/255)[None,None].float()-.5)*4)[0,0].numpy()*.25*255,0,255)
def fit(g,names,its):
    torch.manual_seed(1); rng=np.random.default_rng(1)
    m=net(); m.load_state_dict(torch.load(f'm4_{g}.pt'))
    pairs=[(u/255,his(n,g)/255) for n in names for u in inputs(n)]
    opt=torch.optim.Adam(m.parameters(),1.5e-3); sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,its,1e-5); P=48
    for it in range(its):
        x=[];t=[]
        for _ in range(16):
            u,s=pairs[rng.integers(len(pairs))]; i=rng.integers(u.shape[0]-P); j=rng.integers(u.shape[1]-P)
            a,b=u[i:i+P,j:j+P],s[i:i+P,j:j+P]
            if rng.random()<.5: a,b=a.T,b.T
            if rng.random()<.5: a,b=a[::-1],b[::-1]
            if rng.random()<.5: a,b=a[:,::-1],b[:,::-1]
            x.append(a.copy());t.append(b.copy())
        x=torch.from_numpy(np.stack(x))[:,None].float(); t=torch.from_numpy(np.stack(t))[:,None].float()
        loss=(x+m((x-.5)*4)*.25-t).abs().mean(); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return m
if __name__=='__main__':
    for g,names in G.items():
        base=net(); base.load_state_dict(torch.load(f'm4_{g}.pt'))
        for held in names:
            m=fit(g,[n for n in names if n!=held],3000); u=ours4(held); R=his(held,g)
            cur=np.clip(u+.6*(apply(base,u)-u),0,255)
            print(g,'held out',held,'| nnedi4 only %.2f | current nnsharpen %.2f | learned %.2f'%(psnr(u,R),psnr(cur,R),psnr(apply(m,u),R)),flush=True)
        m=fit(g,names,6000); torch.save(m.state_dict(),f'tm/m_{g}.pt')
        for n in names: print(g,'final (seen)',n,'%.2f'%psnr(apply(m,ours4(n)),his(n,g)),flush=True)
    print('DONE')
