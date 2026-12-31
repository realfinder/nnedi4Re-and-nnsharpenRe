from n3 import *
ft=torch.load('ft.pt',weights_only=False); ps=torch.load('ps.pt')
o=[]
b=raw[:252].copy().astype(np.float64)
w0=b[:192].reshape(4,48); b[:192]=(w0-w0.mean(1,keepdims=True)).ravel(); o.append(b.astype(np.float32))
w1=ps['w1']; o.append((w1-w1.mean((2,3),keepdim=True)).numpy().ravel())
for k in ('b1','c2.weight','c2.bias','c3.weight','c3.bias'): o.append(ps[k].numpy().ravel())
assert sum(len(x) for x in o)==252+505
for nns in range(5):
    for ns in range(7):
        for q in range(2):
            if (ns,nns,q) in ft: w,bb,_=ft[(ns,nns,q)]
            else: w,bb=[t.numpy() for t in predictor(ns,nns,q)]
            w=np.asarray(w,np.float64); w=w-w.mean(1,keepdims=True)
            o+= [np.asarray(w,np.float32).ravel(),np.asarray(bb,np.float32).ravel()]
np.concatenate(o).astype('<f4').tofile('nnedi4Re_weights.bin'); print(len(ft),'retrained nets of 70')
