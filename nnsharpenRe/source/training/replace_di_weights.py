import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/nn/di'); from tr import net
def flat(p):
    m=net(); m.load_state_dict(torch.load(p)['m'])
    return np.concatenate([t.detach().flatten().numpy() for c in m if hasattr(c,'weight') for t in (c.weight,c.bias)]).astype(np.float32)
old=np.fromfile('/home/claude/nn/pkg/nnsharpenRe/x64/nnsharpenRe_weights.bin',np.float32)
o,n=flat('/home/claude/nn/di/ft/ck_orig.pt'),flat('/home/claude/nn/di/ft/ck_a.pt')
print('tail matches original:',np.array_equal(old[-len(o):],o),len(o),len(old))
np.concatenate([old[:-len(o)],n,o]).tofile('nnsharpenRe_weights.bin')
