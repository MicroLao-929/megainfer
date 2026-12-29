"""Compare the standalone legacy and native GLM boundary normalization on the same weight."""
from pathlib import Path
import json
import sys
import os
import torch
import torch_npu
from safetensors import safe_open

torch.npu.set_device(0)
import blockrt.ops.ascendc
from blockrt.runtime.tracer import DAGCapture
from blockrt.ops.ascendc.rms_norm import _impl_rms_norm
from blockrt.models.glm54.entry_rms import record_entry_rms
from blockrt.models.glm54.external import FrozenWeights,require_session

torch.manual_seed(747)
model=Path(os.environ["WEIGHT"])
weights=json.loads((model/'quant_model_weights.safetensors.index.json').read_text())["weight_map"]
key="model.language_model.layers.26.input_layernorm.weight"
with safe_open(str(model/weights[key]),framework='pt',device='cpu') as f:
    gamma=f.get_tensor(key).to("npu")
x=torch.empty(8,6144,dtype=torch.bfloat16,device="npu")
guard=FrozenWeights(dict(gamma=gamma))
sample=torch.load(sys.argv[2],map_location="cpu",weights_only=True) if len(sys.argv)>2 else None
with torch.inference_mode():
    with DAGCapture() as cap,guard.guard():
        old=_impl_rms_norm(x,gamma,1e-5)
        new=record_entry_rms(Path(sys.argv[1]),x,gamma)
        for y in (old,new):cap.retain_output(y)
    graph=cap.build(dynamic_shape=False,device_id=0)
    require_session(graph,2)
    guard.validate(graph,guard.refs)
    count=[0,0]
    for n in range(1024):
        if not n and sample:
            x.copy_(sample["x"])
        else:
            x.normal_(std=[.01,.10,1.,4.,16.][n%5])
        ref=torch_npu.npu_rms_norm(x,gamma,epsilon=1e-5)[0]
        graph.run()
        torch.npu.synchronize()
        diff=[(z!=ref).sum().item() for z in (old,new)]
        count=[a+b for a,b in zip(count,diff,strict=True)]
        if not n and sample:
            if not torch.equal(ref.cpu(),sample["expected"]):raise ValueError("replayed input changed")
            print("ENTRY_REAL",diff,flush=True)
    guard.validate(graph,guard.refs)
    print("ENTRY_NORM_DIAGNOSTIC",count,graph._static_replay_count,flush=True)
    if count[1] or graph._static_replay_count!=1024:raise ValueError("RMS candidate failed")
