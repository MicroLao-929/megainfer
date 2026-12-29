"""Compile only real FP8 linear or MLA projection call descriptors. Never manufacture a callable ABI."""
import hashlib
import json
import os
from pathlib import Path
import sys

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
source=Path(sys.argv[1])/'exports'
mode=sys.argv[2] if len(sys.argv)>2 else 'dense'
catalog=json.loads((source/'catalog.json').read_text())
stage=Path.cwd()/'input'/'0_opcompile'
stage.mkdir(parents=True)
def keep(d):
    op=d['op_type']
    if mode=='index_k':
        return op=='MatMulV3' and d['inputs'][1]['origin_shape']==[160,6144]
    if mode=='gate':
        return op=='MatMulV3' and d['inputs'][1]['origin_shape']==[256,6144]
    if mode=='dense':
        return op in {'QuantBatchMatmulV3','SwiGlu','DynamicMxQuant'}
    if mode=='prolog':
        return op in {'MlaPrologV3','TransposeBatchMatMul','LightningIndexer'}
    raise ValueError(mode)
seen=set()
for row in catalog:
    if row['slot'] not in ((0,) if mode in ('dense','index_k') else ((3,) if mode=='gate' else (0,3,54))):
        continue
    path=source/row['file']
    d,key=comp._descriptor(path)
    if keep(d) and key not in seen:
        if not (comp._complete_tensors(d['inputs']) and comp._complete_tensors(d['outputs'])):
            raise ValueError('unresolved descriptor '+str(path.name))
        seen.add(key)
        (stage/(str(key)+'.json')).write_bytes(path.read_bytes())
        print("DESCRIPTOR", d["op_type"],path.name,flush=True)
if not seen:
    raise ValueError('no matching descriptors')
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
