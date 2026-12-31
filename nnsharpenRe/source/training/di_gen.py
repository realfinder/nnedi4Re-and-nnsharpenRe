import subprocess,os,glob,numpy as np
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
env={**os.environ,'LD_LIBRARY_PATH':'/home/claude/nn/avsb/avs_core'}
T='/home/claude/nn/t'
def run(a,s,tag,lib='./pn4.so'):
    h,w=a.shape; i=f'{os.getcwd()}/_{tag}.in'; o=f'{os.getcwd()}/_{tag}.out'; a.tofile(i)
    r=subprocess.run(['./host_linux',lib,i,str(w),str(h),o,s],cwd=T,capture_output=True,text=True,env=env)
    assert 'OK' in r.stdout,(r.stdout,r.stderr[-200:])
    d=np.fromfile(o,np.uint8)[:w*h].reshape(h,w); os.remove(i); os.remove(o); return d
def load(f):
    g=np.asarray(Image.open(f).convert('L')); return g[:g.shape[0]//4*4,:g.shape[1]//4*4].copy()
B='/home/claude/nn/bsds/BSDS500/data/images'
def files(*d): return [f for x in d for f in sorted(glob.glob(f'{B}/{x}/*.jpg')) if not f.endswith('102061.jpg')]
if __name__=='__main__':
    def one(a):
        k,g=a; return (g, run(g,'nnedi4(Src(),field=1)',f'g{k}'))
    ims=[x for f in files('train','val') for g in [load(f)] for x in (g,g.T.copy())]
    with ThreadPoolExecutor(2) as p: d=list(p.map(one,enumerate(ims)))
    import pickle; pickle.dump([np.stack(x) for x in d],open('train.pkl','wb'))
    print(len(d))
