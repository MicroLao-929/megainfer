"""Require a native CANN child and registered AscendC in one static Session."""
import os
import torch
import torch_npu

torch.npu.set_device(0)
import blockrt.ops.ascendc
from megakernel import _runtime, _capture_compile
from pathlib import Path

# Keep normal CANN tiling libraries in the original runtime search path.
_runtime._OPP = Path(os.environ["GLM_STATIC_OPP"])
_env = _capture_compile._compiler_environment
def private_compiler_env(*args, **kwargs):
    return dict(_env(*args, **kwargs), ASCEND_OPP_PATH=str(_runtime._OPP))
_capture_compile._compiler_environment = private_compiler_env
# compile_static_capture resets SDK selection to the original OPP at install.
# Re-select our local package before observing the replayed op.
_compile = _capture_compile.compile_static_capture
def compile_local(*args, **kw):
    result = _compile(*args, **kw)
    torch_npu._C._aclnn_reselect_static_kernel_with_path(
        str(_runtime._OPP / 'static_kernel/ai_core'))
    return result
_capture_compile.compile_static_capture = compile_local
from blockrt.runtime.tracer import DAGCapture
from blockrt.ops.cann_capture import capture_or_record_cann_op
import blockrt.ops.cann_capture as cc
_build = cc._build_captured
def observed_build(op, ins, outs, rows):
    for row in rows:
        print("OBSERVED",op,cc._function_name(row["function"]) if not row["kind"] else "special",
              row["attributes"], row["blocks"], len(row["arguments"]))
    return _build(op, ins, outs, rows)
cc._build_captured = observed_build


def smoke(op, fun, args):
    # Synthetic controls only. No GLM parameter is cloned or repacked.
    with DAGCapture() as cap:
        value = capture_or_record_cann_op(op,fun,args)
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
print("capabilities",[(k,hasattr(torch_npu._C,k)) for k in
    ("_aclop_start_dump","_aclop_stop_dump","_aclnn_reselect_static_kernel_with_path")])
for name,fn,operands in [('Mul',torch.mul,[x,y]),('Add',torch.add,[x,y])]:
    try:
        smoke(name,fn,operands)
    except (RuntimeError,NotImplementedError,AttributeError) as exc:
        print("NOT_CAPTURED",name,type(exc).__name__,str(exc)[:450])
    else:
        break
else:
    raise RuntimeError("no validated CANN/AscendC chain")
