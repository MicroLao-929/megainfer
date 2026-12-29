"""Exercise all T8 V-up rows in one static child and require real consumption."""
import os
import sys
import torch
import torch_npu
torch.npu.set_device(0)
os.environ['MK_AIC_IDENTITY']='1'
import blockrt.ops.ascendc
from blockrt.runtime.tracer import DAGCapture
from blockrt.models.glm54.external import FrozenWeights,require_session
from blockrt.models.glm54.vproj import record_v_projection

torch.manual_seed(173)
x=torch.empty((8,8,512),device='npu',dtype=torch.bfloat16)
w=torch.empty((8,512,256),device='npu',dtype=x.dtype).normal_()
guard=FrozenWeights({'W_UV':w})
with DAGCapture() as cap,guard.guard():
    y=record_v_projection(sys.argv[1],x,guard.read('W_UV'))
    z=torch.ops.mk_ascendc.add(y,y)
    cap.retain_output(y)
    cap.retain_output(z)
graph=cap.build(dynamic_shape=False,device_id=0)
require_session(graph,2)
if graph._aic_cores!=32:
    raise RuntimeError('parent width drift')
for i in range(4):
    x.normal_(std=0.05*(i+1))
    ref=torch_npu.npu_transpose_batchmatmul(x,w,perm_x1=(1,0,2),perm_y=(1,0,2)).view(8,2048)
    y.fill_(float('nan'))
    z.fill_(float('nan'))
    graph.run()
    torch.npu.synchronize()
    guard.validate(graph,guard.refs)
    diff=[(y!=ref).sum().item(),(z!=(ref+ref)).sum().item()]
    print('VPROJ_COMPARE',i,diff,flush=True)
    if any(diff) or graph._static_replay_count!=i+1:
        raise RuntimeError('V projection did not match native')
print('OK_VPROJ')
