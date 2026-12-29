"""Test a CANN AOT child and registered AscendC in the same Session."""
from pathlib import Path
import os
import torch
import torch_npu
torch.npu.set_device(0)
import blockrt.ops.ascendc
from blockrt.runtime.tracer import DAGCapture
from blockrt.models.glm54.static_add import record_add
root=Path(os.environ['GLM_STATIC_OPP'])/'static_kernel/ai_core'
path,=root.glob('*/ascend950/Add/static_kernel_Add*.json')
print('ARTIFACT',path)
def smoke(op, fun, args):
    # Synthetic controls only. No GLM parameter is cloned or repacked.
    with DAGCapture() as cap:
        value = record_add(path,*args)
        final = torch.ops.mk_ascendc.add(value, args[0])
        cap.retain_output(value)
        cap.retain_output(final)
    if len(cap._nodes)!=2 or not cap._nodes[0].is_captured_cann or any(n.is_eager_fallback for n in cap._nodes):
        raise RuntimeError("unusable child, refusing segmented execution")
    graph = cap.build(dynamic_shape=False,device_id=0)
    if graph._session is None or graph._stages or not graph._static_scheduling:
        raise RuntimeError("not a static session")
    for i in range(3):
        args[0].fill_(i+1)
        reference = fun(*args)
        value.fill_(float('nan'))
        final.fill_(float('nan'))
        graph.run()
        torch.npu.synchronize()
        if not torch.equal(value,reference) or not torch.equal(final,reference+args[0]):
            raise RuntimeError("stale or inaccurate output")
        print("MIXED_REPLAY",op,i,graph._static_replay_count)
    if graph._static_replay_count!=3:
        raise RuntimeError("missing replays")


x = torch.ones((8,6144),dtype=torch.bfloat16,device='npu')
y = torch.ones_like(x)
smoke('AOT_Add',torch.add,[x,y])
