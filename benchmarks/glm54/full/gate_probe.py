"""Real GateLinear numerical convention, change x and guard both workspace boundaries."""
import torch
import torch_npu
import os
import sys
torch.npu.set_device(0)
os.environ['MK_AIC_IDENTITY']='1'
import blockrt.ops.ascendc
from blockrt.models.glm54.gate_projection import record_gate
from blockrt.models.glm54.router import Router
from blockrt.models.glm54.external import FrozenWeights,require_session
from blockrt.runtime.tracer import DAGCapture

torch.manual_seed(912)
x=torch.empty((8,6144),device='npu',dtype=torch.bfloat16)
w=torch.empty((256,6144),device='npu',dtype=torch.bfloat16).normal_(std=.02)
b=torch.rand((256,),device='npu',dtype=torch.float32)*.05
area=torch.empty(65536+1024,device='npu',dtype=torch.uint8)
router=Router(b)
guard=FrozenWeights(dict(w=w,b=b))
with DAGCapture() as cap,guard.guard():
    y=record_gate(sys.argv[1],x,w,area[512:-512])
    scores,ids=router.record(y)
    for t in (y,scores,ids):
        cap.retain_output(t)
graph=cap.build(dynamic_shape=False,device_id=0)
require_session(graph,2)
if graph._aic_cores!=32:
    raise RuntimeError("incorrect AIC geometry")
guard.validate(graph,guard.refs)
bad=False
for step in range(6):
    x.normal_(std=(step+1)/5.)
    y.fill_(float('nan'))
    scores.fill_(float('nan'))
    ids.fill_(-1)
    area.fill_(97+step)
    native=torch.mm(x,w.t(),out_dtype=torch.float32)
    ref,which,_=torch_npu.npu_moe_gating_top_k(native,k=8,k_group=1,group_count=1,group_select_mode=1,
            renorm=1,norm_type=1,out_flag=False,routed_scaling_factor=1.0,eps=1e-20,bias=b)
    graph.run()
    torch.npu.synchronize()
    diffs=[(l!=r).sum().item() for l,r in [(y,native),(scores,ref),(ids,which)]]
    red=sum((z!=97+step).sum().item() for z in (area[:512],area[-512:]))
    print('GATE_COMPARE',step,diffs,red,(y-native).abs().max().item(),flush=True)
    bad|=any(diffs) or red or graph._static_replay_count!=step+1
    guard.validate(graph,guard.refs)
if bad:
    raise RuntimeError("native gate mismatch")
print("OK_GATE")
