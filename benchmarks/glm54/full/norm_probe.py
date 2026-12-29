"""Instrument unmodified MK norm operators against the live A5 vLLM primitives."""
import sys
import torch
import torch_npu
torch.npu.set_device(0)
from blockrt.runtime.tracer import DAGCapture
from blockrt.models.glm54.external import require_session
from blockrt.models.glm54.norm import Norm
torch.manual_seed(256)
x=torch.empty((8,6144),dtype=torch.bfloat16,device='npu')
residual=torch.empty_like(x)
weight=torch.empty(6144,dtype=x.dtype,device=x.device).uniform_(0.5,1.5)
biased='--bias' in sys.argv
if biased:
    import vllm_ascend.vllm_ascend_C
beta=torch.empty_like(weight).uniform_(-0.5,0.5) if biased else None
norm=Norm(weight,beta=beta)
refs={'gamma':weight} if not biased else {'gamma':weight,'beta':beta}
with DAGCapture() as cap,norm.binding.guard():
    plain,_=norm.record(x)
    final,skip=norm.record(plain,residual)
    for t in (plain,final,skip):
        cap.retain_output(t)
graph=cap.build(dynamic_shape=False,device_id=0)
require_session(graph,2)
print("NORM_SLOTS",norm.binding.validate(graph,refs),flush=True)
fail=False
for step in range(4):
    x.normal_(std=[1.,0.01,50.,0.0][step])
    residual.normal_()
    ref=torch_npu.npu_rms_norm(x,weight,1e-5)[0]
    if biased:
        ref_final,_,ref_skip=torch.ops._C_ascend.npu_add_rms_norm_bias(ref,residual,weight,beta,1e-5)
    else:
        ref_final,_,ref_skip=torch_npu.npu_add_rms_norm(ref,residual,weight,1e-5)
    for out in (plain,final,skip):
        out.fill_(float('nan'))
    graph.run()
    torch.npu.synchronize()
    for name,a,b in [('input',plain,ref),('final',final,ref_final),('skip',skip,ref_skip)]:
        n=(a!=b).sum().item()
        fail|=bool(n)
        print("NORM_COMPARE",step,name,n,(a.float()-b.float()).abs().max().item(),flush=True)
    norm.binding.validate(graph,refs)
if fail or graph._static_replay_count!=4:
    raise RuntimeError("norm conformance failed")
print('OK_NORM')
