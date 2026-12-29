"""Three-node A5 static conformance through an explicitly compiled CANN child."""
from pathlib import Path
import os
import struct
import torch
import torch_npu
torch.npu.set_device(0)
import blockrt.ops.ascendc
from blockrt.runtime.tracer import DAGCapture
from blockrt.models.glm54.static_add import record_add
from blockrt.models.glm54.external import FrozenWeights,require_session
from blockrt.opnode import _resolve_tensor_id

root=Path(os.environ['GLM_STATIC_OPP'])/'static_kernel/ai_core'
path,=root.glob('*/ascend950/Add/static_kernel_Add*.json')
x=torch.empty(8,6144,dtype=torch.bfloat16,device='npu')
y=torch.empty_like(x)
external=torch.ones_like(y)
borrow=FrozenWeights({'control':external})
for name,fn in [('clone',lambda:external.clone()),('cast',lambda:external.float()),
                ('write',lambda:external.fill_(0.))]:
    try:
        with borrow.guard():
            fn()
    except RuntimeError as e:
        if 'weight' not in str(e):
            raise
        print("REJECTED",name)
    else:
        raise RuntimeError("guard accepted "+name)
with DAGCapture() as cap:
    first=torch.ops.mk_ascendc.add(x,y)
    with borrow.guard():
        value=record_add(path,first,borrow.read('control'))
    final=torch.ops.mk_ascendc.add(value,x)
    for t in (first,value,final):
        cap.retain_output(t)
graph=cap.build(dynamic_shape=False,device_id=0)
require_session(graph,3)
if [bool(n.is_captured_cann) for n in graph._nodes]!=[False,True,False]:
    raise RuntimeError('unexpected child composition')
for i in range(4):
    x.normal_()
    y.normal_()
    expected=x+y
    second=expected+external
    last=second+x
    for v in (first,value,final):
        v.fill_(float('nan'))
    graph.run()
    torch.npu.synchronize()
    borrow.validate(graph,borrow.refs)
    pack=graph._captured_arg_buffer.cpu().numpy().tobytes()
    for t in (first,external):
        idx=graph._tensor_map[_resolve_tensor_id(t)]
        (position,offset),=graph._captured_arg_slots[idx]
        if struct.unpack_from('<Q',pack,position)[0]!=t.data_ptr():
            raise ValueError('device pointer mismatch')
    bad=[(a!=b).sum().item() for a,b in zip((first,value,final),(expected,second,last))]
    print("CHAIN_COMPARE",i,bad,graph._static_replay_count,flush=True)
    if any(bad) or graph._static_replay_count!=i+1:
        raise ValueError('bad static chain')
print("OK_CHAIN")
