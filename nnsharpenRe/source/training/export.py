import torch, sys
from train import net, DIL, C
ms=[(s,k) for s in (2,4) for k in ('bx','lz3','bc6')]+[(4,'t_bx'),(4,'t_lz3')]
o=['/* generated from trained models */','#define CHANNELS %d'%C,'#define LAYERS %d'%len(DIL),'#define MODELS %d'%len(ms),
   'static const int DILATION[LAYERS]={%s};'%','.join(map(str,DIL))]
for s,k in ms:
    m=net(); m.load_state_dict(torch.load(f'tm/m_{k[2:]}.pt' if k.startswith('t_') else f'm{s}_{k}.pt'))
    for i,c in enumerate([x for x in m if hasattr(x,'weight')]):
        for t,a in (('w',c.weight),('b',c.bias)):
            o.append('static const float %s%d_%s_%d[]={%s};'%(t,s,k,i,','.join('%.8ef'%v for v in a.detach().flatten().tolist())))
o.append('typedef struct{const char*type;int factor;const float*w[LAYERS];const float*b[LAYERS];}Model;')
o.append('static const Model models[MODELS]={')
for s,k in ms:
    o.append('{"%s",%d,{%s},{%s}},'%(k,s,*[','.join(f'{t}{s}_{k}_{i}' for i in range(len(DIL))) for t in 'wb']))
o.append('};'); open('src/weights.h','w').write('\n'.join(o))
