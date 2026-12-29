"""Compile only real FP8 linear or MLA projection call descriptors. Never manufacture a callable ABI."""
import hashlib
import json
import os
from pathlib import Path

import torch
import torch_npu
torch.npu.set_device(0)
import blockrt.ops.ascendc
from blockrt.runtime.tracer import DAGCapture
import ascendmk_rt
from megakernel import _runtime, _capture_compile as comp
_runtime._OPP=Path(os.environ['GLM_STATIC_OPP'])
env=comp._compiler_environment
def private():
    return dict(env(),ASCEND_OPP_PATH=str(_runtime._OPP))
comp._compiler_environment=private
comp._STATIC_COMPILE_JOBS=8
from megakernel._op_capture import export_arguments
source=Path.cwd()/"exports"
inputs=torch.randn((8,6144),device="npu",dtype=torch.bfloat16)
gamma=torch.randn(6144,device='npu',dtype=torch.bfloat16)
idx=torch.randn((8,128),device='npu',dtype=torch.float32)
wk=torch.randn(128,device='npu',dtype=torch.float32)
bk=torch.randn(128,device='npu',dtype=torch.float32)
with torch.inference_mode(),export_arguments(source):
    out,stats=torch_npu.npu_rms_norm(inputs,gamma,epsilon=1e-5)
    normalized=torch.nn.functional.layer_norm(idx,(128,),wk,bk,1e-6)
torch.npu.synchronize()
stage=Path.cwd()/'input'/'0_opcompile'
stage.mkdir(parents=True)
seen=set()
for path in source.glob('*_opcompile/*.json'):
    d,key=comp._descriptor(path)
    print("EXPORTED", d["op_type"],path.name,flush=True)
    if d['op_type'] in ('RmsNorm','LayerNormV4') and key not in seen:
        seen.add(key)
        (stage/(str(key)+'.json')).write_bytes(path.read_bytes())
if not seen:raise ValueError("empty native GLM54 normalization capture")
comp.compile_exported(stage.parent,Path.cwd()/'build',dynamic_ops=set())
rows=[]
for f in _runtime._OPP.glob('static_kernel/ai_core/*/ascend950/*/*.json'):
    d=json.loads(f.read_text())
    if not d.get('kernelName'):
        continue
    row={k:d.get(k) for k in ('kernelName','sub_operator_op_type','blockDim','coreType',
         'supportSuperKernel','sub_operator_params','sub_operator_kernel_type','workspace',
         'localMemorySize','sha256','sub_op_with_sync_all','intercoreSync')}
    row['path']=str(f.relative_to(Path.cwd()))
    row['match']=row['sha256']==hashlib.sha256(f.with_suffix('.o').read_bytes()).hexdigest()
    row['shapes']=[t.get('shape') if isinstance(t,dict) else None for t in d['supportInfo']['inputs']]
    rows.append(row)
    print('AOT_LINEAR',row['sub_operator_op_type'],row['shapes'][:3],row['supportSuperKernel'],
          row['sub_operator_kernel_type'],row['blockDim'],flush=True)
Path('linear.json').write_text(json.dumps(rows,indent=2))
if len(rows)!=len(seen) or any(not r['match'] for r in rows):
    raise RuntimeError(f'partial compilation {len(rows)} of {len(seen)}')
