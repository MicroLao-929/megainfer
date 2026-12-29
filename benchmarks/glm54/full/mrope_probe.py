"""Compare against the deployed GLM54 interleaved_rope reference."""
import torch
import torch_npu
from types import SimpleNamespace
torch.npu.set_device(0)
from vllm_ascend.models.glm54.loop import register_mrope,interleaved_rope
from blockrt.models.glm54.mrope import MRoPE
from blockrt.models.glm54.external import require_session
from blockrt.runtime.tracer import DAGCapture

core=torch.nn.Module()
register_mrope(core,SimpleNamespace(rope_parameters=dict(mrope_section=[8,12,12],rope_theta=8000000),
                                    qk_rope_head_dim=64),'npu')
rope=MRoPE(core)
pos=torch.empty((3,8),device='npu',dtype=torch.long)
with DAGCapture() as cap,rope.binding.guard():
    from blockrt.opnode import OpNode
    from blockrt.ops.ascendc.add import _kernel_bundle
    outs=rope.record(pos)
    joined=torch.empty((8,64),device=pos.device,dtype=torch.bfloat16)
    cap.record(OpNode.from_capture(op_name='add',inputs=[x.view(8,64) for x in outs],
               outputs=[joined],kernel_bundle=_kernel_bundle,input_shape_overrides={0:[8,64],1:[8,64]}))
    for t in (*outs,joined):
        cap.retain_output(t)
graph=cap.build(dynamic_shape=False,device_id=0)
require_session(graph,2)
rope.binding.validate(graph,rope.native())
fail=False
for start in [0,123,512,2048,8184,66]:
    sequence=torch.arange(start,start+8,device='npu',dtype=torch.long)
    if start==66:
        pos.copy_(torch.stack([sequence,sequence+31,sequence*23]))
    else:
        pos.copy_(sequence.expand(3,-1))
    ref=interleaved_rope(pos,core.rope_frequency,core.rope_axes,torch.bfloat16)
    for t in (*outs,joined):
        t.fill_(float('nan'))
    graph.run()
    torch.npu.synchronize()
    n=[(x!=y).sum().item() for x,y in zip((*outs,joined),(*ref,(ref[0]+ref[1]).view(8,64)))]
    print('MROPE_COMPARE',start,n,flush=True)
    fail|=any(n)
if fail or graph._static_replay_count!=6:
    raise RuntimeError('position cache mismatch')
print('OK_MROPE')
