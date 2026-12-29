"""Replay the actual failing activation and compare both real GLM damp gates."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from safetensors import safe_open
import torch
import torch_npu
torch.npu.set_device(0)
import blockrt.ops.ascendc
from blockrt.models.glm54.damp import Damp
from blockrt.models.glm54.external import require_session
from blockrt.runtime.tracer import DAGCapture

sample=torch.load(sys.argv[1],map_location="cpu",weights_only=True)
model=Path(os.environ['WEIGHT'])
index=json.loads((model/'quant_model_weights.safetensors.index.json').read_text())["weight_map"]
def param(name):
    with safe_open(str(model/index[name]),framework="pt",device="cpu") as f:
        return f.get_tensor(name).to("npu")
torch.manual_seed(771)
failed=False
with torch.inference_mode():
    for gate_idx in range(2):
        prefix=f"loop_region_gate_1_{gate_idx}."
        w=param(prefix+'weight')
        bias=param(prefix+'bias')
        if w.shape!=(1,6144) or bias.shape!=(1,):raise ValueError((w.shape,bias.shape))
        gate=SimpleNamespace(proj=SimpleNamespace(weight=w,bias=bias))
        x=sample['input'].to('npu')
        other=sample['candidate'].to('npu')
        op=Damp(gate,Path(sys.argv[2]) if len(sys.argv)>2 else None)
        os.environ['MK_AIC_IDENTITY']='1'
        with DAGCapture() as cap,op.weights.guard():
            y,beta=op.record(x,other)
            add=torch.ops.mk_ascendc.add(x,y)
            outputs=[y,beta,add]+list(getattr(op,'diagnostic',()))
            for value in outputs:cap.retain_output(value)
        g=cap.build(dynamic_shape=False,device_id=0)
        require_session(g,len(cap._nodes))
        op.weights.validate(g,op.native())
        bad=[0]*len(outputs)
        for step in range(512):
            if step:
                x.normal_(std=(.03,.5,1.,3.,.1)[step%5])
                other.normal_()
            norm=torch.nn.functional.rms_norm(x,(6144,))
            raw=torch.nn.functional.linear(norm,w,bias)
            expected=raw.sigmoid()
            original=x+expected*(other-x)
            g.run()
            torch.npu.synchronize()
            checks=[original,expected,x+original,norm,raw][:len(outputs)]
            counts=[int((a!=b).sum().item()) for a,b in zip(outputs,checks,strict=True)]
            bad=[x+y for x,y in zip(bad,counts)]
            if not step:
                print('REAL_GATE',gate_idx,counts,beta.flatten().tolist(),expected.flatten().tolist(),flush=True)
                if gate_idx==0 and not torch.equal(sample["beta"],expected.cpu()):
                    raise ValueError("native gate reference drift")
        print('DAMP_512',gate_idx,bad,int(g._static_replay_count),flush=True)
        op.weights.validate(g,op.native())
        failed|=any(bad)
if failed:
    raise RuntimeError("not an exact damping implementation")
