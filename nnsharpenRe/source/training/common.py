import numpy as np, subprocess
from PIL import Image
REF='/tmp/nn4.DAXz'
W='/home/claude/nn/vsnn/src/nnedi3_weights.bin'
def luma(p):
    im=Image.open(p)
    a=np.asarray(im.convert('RGB'),np.float32)
    return a@np.array([.299,.587,.114],np.float32)
def _double(a,nsize,nns,qual):
    h,w=a.shape
    x=np.repeat(a,2,axis=0)
    r=subprocess.run(['ffmpeg','-v','error','-f','rawvideo','-pix_fmt','gray','-s',f'{w}x{2*h}','-i','-','-vf',
      f'nnedi=weights={W}:field=t:nsize={nsize}:nns={nns}:qual={qual}:pscrn=original','-f','rawvideo','-pix_fmt','gray','-'],
      input=x.tobytes(),capture_output=True,check=True)
    return np.frombuffer(r.stdout,np.uint8).reshape(2*h,w)
def spline36(x):
    x=np.abs(x)
    return np.where(x<1,((13/11*x-453/209)*x-3/209)*x+1,
      np.where(x<2,((-6/11*(x-1)+270/209)*(x-1)-156/209)*(x-1),
      np.where(x<3,((1/11*(x-2)-45/209)*(x-2)+26/209)*(x-2),0)))
def shift(a,d,axis):
    # sample at position i-d
    i0=int(np.floor(-d)); out=0; tot=0
    a=np.moveaxis(a,axis,0); n=a.shape[0]
    for k in range(i0-2,i0+4):
        w=spline36(k+d)
        out=out+w*a[np.clip(np.arange(n)+k,0,n-1)]; tot+=w
    return np.moveaxis(out/tot,0,axis)
def up4(y,nsize='s32x4',nns='n64',qual='fast',sh=1.5):
    a=np.clip(y+.5,0,255).astype(np.uint8)
    for _ in range(2):
        a=_double(a,nsize,nns,qual)          # vertical
        a=_double(a.T.copy(),nsize,nns,qual).T   # horizontal
    a=a.astype(np.float32)
    return np.clip(shift(shift(a,sh,0),sh,1),0,255)
def psnr(a,b,c=8):
    return 10*np.log10(255**2/np.mean((a[c:-c,c:-c]-b[c:-c,c:-c])**2))
NAMES=['camera_man','car_show','castle','lighthouse','wc']
