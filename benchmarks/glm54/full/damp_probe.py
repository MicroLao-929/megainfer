"""Verify the BF16 boundary of the two deployed damp gates and their consumers."""
import torch
import torch_npu
torch.npu.set_device(0)
import blockrt.ops.ascendc
from blockrt.models.glm54.damp import Damp
from blockrt.runtime.tracer import DAGCapture
from blockrt.models.glm54.external import require_session
from types import SimpleNamespace
torch.manual_seed(656)
device='npu'
x=torch.empty(8,6144,device=device,dtype=torch.bfloat16)
candidate=torch.empty_like(x)
gate=SimpleNamespace(proj=torch.nn.Linear(6144,1,bias=True,dtype=x.dtype,device=device))
op=Damp(gate)
with DAGCapture() as cap,op.weights.guard():
    y,beta=op.record(x,candidate)
    z=torch.ops.mk_ascendc.add(x,y)
    for t in (y,beta,z):
        cap.retain_output(t)
graph=cap.build(dynamic_shape=False,device_id=0)
require_session(graph,2)
bad=False
with torch.inference_mode():
    for i,std in enumerate((1.,.05,.01,3.,.5,8.,.1,.001,0.)):
        x.normal_(std=std)
        candidate.normal_(std=std)
        ref=gate.proj(torch.nn.functional.rms_norm(x,(6144,))).sigmoid()
        expect=x+ref*(candidate-x)
        y.fill_(float('nan'))
        beta.fill_(float('nan'))
        z.fill_(float('nan'))
        graph.run()
        torch.npu.synchronize()
        op.weights.validate(graph,op.native())
        diff=[(a!=b).sum().item() for a,b in ((beta,ref),(y,expect),(z,x+expect))]
        print("DAMP_COMPARE",i,std,diff,flush=True)
        bad|=any(diff) or graph._static_replay_count!=i+1
if bad:
    raise RuntimeError("Loop damp gate mismatch")
print("OK_DAMP")
