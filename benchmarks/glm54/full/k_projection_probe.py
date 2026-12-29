"""Compare both K projections on 128 controlled T8 inputs."""
import os
import sys
import torch
import torch_npu
torch.npu.set_device(0)
os.environ['MK_AIC_IDENTITY']='1'
import blockrt.ops.ascendc
from blockrt.models.glm54.k_projection import record_k
from blockrt.models.glm54.indexer import split_projection
from blockrt.models.glm54.external import FrozenWeights,require_session
from blockrt.ops.ascendc.matmul_colmajor import _impl_matmul_colmajor
from blockrt.runtime.tracer import DAGCapture

torch.manual_seed(74)
x=torch.empty(8,6144,device='npu',dtype=torch.bfloat16)
w=torch.empty(160,6144,device='npu',dtype=x.dtype).normal_(std=.02)
area=torch.empty(131072+1024,device='npu',dtype=torch.uint8)
guard=FrozenWeights({'projection':w})
with DAGCapture() as cap,guard.guard():
    a=record_k(sys.argv[1],x,w,area[512:-512])
    k,scores=split_projection(a)
    control=_impl_matmul_colmajor(x,w,1,10)
    for t in (a,k,scores,control):
        cap.retain_output(t)
g=cap.build(dynamic_shape=False,device_id=0)
require_session(g,3)
guard.validate(g,guard.refs)
bad=[0]*4
for step in range(128):
    area.fill_(step+45)
    x.normal_(std=(step%7+1)*0.2)
    expected=torch.mm(x,w.t())
    g.run()
    torch.npu.synchronize()
    for i,(u,v) in enumerate(((a,expected),(k,expected[:,:128]),(scores,expected[:,128:]),(control,expected))):
        bad[i]+=(u!=v).sum().item()
    if any((s!=step+45).any().item() for s in (area[:512],area[-512:])):
        raise RuntimeError("K workspace overrun")
guard.validate(g,guard.refs)
print('INDEX_K',bad,g._static_replay_count,flush=True)
if any(bad[:3]) or g._static_replay_count!=128:
    raise RuntimeError("K projection mismatch")
