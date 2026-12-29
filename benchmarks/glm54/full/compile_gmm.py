"""Compile exactly the real W4A4 grouped ops. Never manufacture a callable ABI."""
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
folder=Path(sys.argv[1])/'gmm-0'
rows={}
for method in ['apply_gmm2','apply_gmm1_act_quant']:
    base=folder/('target-'+method)
    src,=base.glob('*_opcompile/*.json')
    info=json.loads(src.read_text())
    assert comp._complete_tensors(info['inputs']) and comp._complete_tensors(info['outputs'])
    op=info['op_type']
    print('GMM_COMPILING',op,flush=True)
    try:
        pkgs=comp.compile_exported(base,Path.cwd()/method,dynamic_ops=set())
    except Exception as error:
        print('GMM_UNAVAILABLE',op,str(error)[:300],flush=True)
        continue
    for f in _runtime._OPP.glob('static_kernel/ai_core/*/ascend950/'+op+'/*.json'):
        d=json.loads(f.read_text())
        if not d.get('kernelName'):
            continue
        row={k:d.get(k) for k in ('kernelName','blockDim','coreType','supportSuperKernel',
            'sub_operator_params','sub_operator_kernel_type','workspace','localMemorySize','sha256')}
        row['source']=hashlib.sha256(src.read_bytes()).hexdigest()
        row['match']=row['sha256']==hashlib.sha256(f.with_suffix('.o').read_bytes()).hexdigest()
        rows[op]=row
        print('GMM_AOT',op,row,flush=True)
Path('report.json').write_text(json.dumps(rows,indent=2))
if len(rows)!=2 or any(not x['match'] or x['supportSuperKernel']!=1 or not x['sub_operator_params'] for x in rows.values()):
    raise RuntimeError("incomplete callable support for real W4A4 GMM")
