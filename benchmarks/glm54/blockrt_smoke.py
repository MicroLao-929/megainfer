"""Small on-device test for the same BlockRT replay used by GLM54."""
import os
os.environ["BLOCKRT_ASCENDC_ONLY"] = "1"
os.environ["SCHEDULING_MODE"] = "static"
os.environ["SHAPE_STATUS"] = "static"
os.environ["MK_STATIC_AUTOTUNE"] = "0"
import torch
import torch_npu

torch.npu.set_device(0)
from blockrt.runtime.tracer import DAGCapture
import blockrt.ops.ascendc

for rows in (1, 8):
    x = torch.zeros((rows,6144), device="npu", dtype=torch.bfloat16)
    y = torch.zeros_like(x)
    with DAGCapture() as cap:
        out = torch.ops.mk_ascendc.add(x, y)
        cap.retain_output(out)
    dag = cap.build(dynamic_shape=False, device_id=0)
    for trial in range(3):
        x.normal_()
        y.normal_()
        dag.run()
        torch.npu.synchronize()
        expected = x+y
        diff = (expected != out).sum().item()
        print("MK_ADD",rows,trial,diff,getattr(dag,"_static_replay_count",None),flush=True)
        if diff:
            raise ValueError("MK add mismatch")
