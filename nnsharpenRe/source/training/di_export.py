import torch,sys
sys.path.insert(0,'/home/claude/nn/di')
from tr import net,DIL,C
m=net(); c=torch.load('/home/claude/nn/di/ck.pt'); m.load_state_dict(c['m'])
o=['/* deinterlace correction model (type "di"), trained on BSDS500 train+val; iteration %d */'%c['it'],
   '#define DI_LAYERS %d'%len(DIL),'static const int DI_DILATION[DI_LAYERS]={%s};'%','.join(map(str,DIL))]
L=[x for x in m if hasattr(x,'weight')]
for i,cv in enumerate(L):
    for t,a in (('w',cv.weight),('b',cv.bias)):
        o.append('static const float di_%s%d[]={%s};'%(t,i,','.join('%.8ef'%v for v in a.detach().flatten().tolist())))
for t in 'wb': o.append('static const float *const di_%s[DI_LAYERS]={%s};'%(t,','.join(f'di_{t}{i}' for i in range(len(DIL)))))
open('/home/claude/nn/src2/weights_di.h','w').write('\n'.join(o)+'\n')
