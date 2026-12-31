from common import *
import glob
from common import _double
def mat(n,s,kind):
    def k(t):
        t=np.abs(t)
        if kind=='bx': return (t<=.5).astype(float)
        if kind=='lz3': return np.where(t<3,np.sinc(t)*np.sinc(t/3),0)
        c=.6
        return np.where(t<1,(12-6*c)*t**3+(-18+6*c)*t**2+6,np.where(t<2,-6*c*t**3+30*c*t**2-48*c*t+24*c,0))/6
    M=np.zeros((n//s,n),np.float32)
    for i in range(n//s):
        c=(i+.5)*s-.5; idx=np.arange(int(c-3*s-2),int(c+3*s+3)); w=k((idx-c)/s)
        np.add.at(M[i],np.clip(idx,0,n-1),w/w.sum())
    return M
def up(y,s):
    a=np.clip(y+.5,0,255).astype(np.uint8)
    for _ in range(1 if s==2 else 2):
        a=_double(a,'s16x6','n64','fast'); a=_double(a.T.copy(),'s16x6','n64','fast').T
    a=a.astype(np.float32); sh=.5 if s==2 else 1.5
    return np.clip(shift(shift(a,sh,0),sh,1),0,255)
if __name__=='__main__':
    refs=[np.asarray(Image.open(f'{REF}/{n}.png').convert('L').resize((32,32)),np.float32) for n in NAMES]
    files=sorted(glob.glob('bsds/**/*.jpg',recursive=True)); hr=[]; skip=0
    for f in files:
        im=Image.open(f).convert('L'); t=np.asarray(im.resize((32,32)),np.float32)
        if f.endswith(('102061.jpg',)) or max(np.corrcoef(t.ravel(),r.ravel())[0,1] for r in refs)>.93: skip+=1; continue
        a=np.asarray(im,np.float32); hr.append(a[:a.shape[0]//4*4,:a.shape[1]//4*4])
    print(len(hr),'skipped',skip)
    np.save('hr.npy',np.array(hr,object),allow_pickle=True)
    from concurrent.futures import ThreadPoolExecutor as P
    for s in (4,2):
        for kind in ('bx','lz3','bc6'):
            f=lambda a:np.round(up(mat(a.shape[0],s,kind)@a@mat(a.shape[1],s,kind).T,s)).astype(np.uint8)
            with P(2) as p: x=list(p.map(f,hr))
            np.save(f'x{s}_{kind}.npy',np.array(x,object),allow_pickle=True); print(s,kind,flush=True)
