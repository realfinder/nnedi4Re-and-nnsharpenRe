from common import *
import glob,os
def down(a,kind):
    s=4
    def k(t):
        t=np.abs(t)
        if kind=='box': return (t<=.5).astype(float)
        if kind=='tri': return np.maximum(0,1-t)
        if kind.startswith('lz'):
            n=int(kind[2:]); return np.where(t<n,np.sinc(t)*np.sinc(t/n),0)
        if kind.startswith('bc'):
            c={'bc5':.5,'bc6':.6,'bc10':1.0}[kind]; b=0
            return np.where(t<1,((12-9*b-6*c)*t**3+(-18+12*b+6*c)*t**2+6-2*b),np.where(t<2,((-b-6*c)*t**3+(6*b+30*c)*t**2+(-12*b-48*c)*t+8*b+24*c),0))/6
        if kind.startswith('g'): sg=float(kind[1:]); return np.exp(-t*t/(2*sg*sg))
        if kind=='point': return (t<.13).astype(float)
    for ax in (0,1):
        a=np.moveaxis(a,ax,0); n=a.shape[0]; m=n//s; out=np.zeros((m,)+a.shape[1:])
        for i in range(m):
            c=(i+.5)*s-.5; idx=np.arange(int(c-16),int(c+17)); w=k((idx-c)/s); keep=w!=0
            idx,w=idx[keep],w[keep]; out[i]=np.tensordot(w/w.sum(),a[np.clip(idx,0,n-1)],1)
        a=np.moveaxis(out,0,ax)
    return a
K=['box','tri','bc5','bc6','bc10','lz3','lz4','g0.3','g0.4','g0.5','g0.6']
lin=lambda v:(v/255)**2.2*255
for f in sorted(glob.glob(REF+'/*_4x_*.png')):
    base=os.path.basename(f).split('_4x_')[0].replace('lhouse','lighthouse')
    y=luma(f'{REF}/{base}.png'); s=luma(f)
    if s.shape[0]!=4*y.shape[0]: print(os.path.basename(f),'size differs'); continue
    g=sorted((psnr(down(s,k),y,3),k) for k in K)[::-1][:3]
    print(os.path.basename(f), ' '.join(f'{k}:{p:.1f}' for p,k in g), '| sharp %.2f'%(np.abs(np.diff(s,axis=1)).mean()))
