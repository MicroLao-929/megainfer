"""Packed W2 synthetic oracle. A single raw allocation structured as 32 uniform NZ experts."""
import sys
import torch
import torch_npu
torch.npu.set_device(0)
import blockrt.ops.ascendc
from blockrt.models.glm54.grouped import _record,W2
from blockrt.models.glm54.external import FrozenWeights, require_session
from blockrt.runtime.tracer import DAGCapture

def u8(*shape):
    return torch.empty(shape,dtype=torch.uint8,device='npu')
x=u8(64,1024)
sx=u8(64,32,2).fill_(123)
groups=torch.zeros(32,device='npu',dtype=torch.long)
w=u8(32,32,384,16,32)  # two E2M1 elements per byte, logical C0=64
s=u8(32,6144,32,2).fill_(123)
for i in range(32):
    w[i].fill_(0x11 if i%2==0 else 0x22)
scratch=u8(16<<20)
bound=FrozenWeights({'w2':w,'scale':s})
with DAGCapture() as cap,bound.guard():
    y,=_record(sys.argv[1],W2,x,sx,groups,w,s,scratch)
    z=torch.ops.mk_ascendc.add(y,y)
    cap.retain_output(y)
    cap.retain_output(z)
graph=cap.build(dynamic_shape=False,device_id=0)
require_session(graph,2)
print('W2_SLOTS',bound.validate(graph,bound.refs),flush=True)
for step,counts in enumerate([[2]*32,[64]+[0]*31,[0]*31+[64],[1,3]*16]):
    g=torch.tensor(counts,dtype=torch.int64).cumsum(0)
    groups.copy_(g)
    x.fill_(0x11 if step%2==0 else 0x22)
    y.fill_(float('nan'))
    z.fill_(float('nan'))
    scratch.fill_(0x5a+step)
    graph.run()
    torch.npu.synchronize()
    changed=(scratch!=(0x5a+step)).sum().item()
    expected=torch.tensor([2*(1+i%2)*(1+step%2) for i,n in enumerate(counts) for _ in range(n)],dtype=torch.bfloat16)
    bad=(y.cpu()!=expected.view(64,1)).sum().item()
    downstream=(z.cpu()!=2*expected.view(64,1)).sum().item()
    print('W2_COMPARE',step,bad,downstream,changed,y[:4,0].tolist(),flush=True)
    if bad or downstream or changed or graph._static_replay_count!=step+1:
        raise RuntimeError('W2 conformance failed')
    bound.validate(graph,bound.refs)
print('OK_W2')
