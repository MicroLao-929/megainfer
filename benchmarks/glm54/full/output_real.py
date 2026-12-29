"""Use MK V-up and O projection as the source for the caller's attention output."""
from pathlib import Path
import json
import os
import torch


def install(worker,out,arena):
    from hybridinfer.backends.vllm_ascend.glm54.native_bindings import NativeTarget
    from blockrt.models.glm54.attention_output import OutputDiagnostic
    os.environ['MK_AIC_IDENTITY']='1'
    layer=NativeTarget(worker.model).layers[0].main.impl
    original=worker.verify_target
    old_close=worker.close
    candidate=None
    step=0
    path=Path(out)/f'output-{worker.rank}.jsonl'
    def verify(**kw):
        nonlocal candidate,step
        if candidate is None:
            candidate=OutputDiagnostic(layer,os.environ['GLM_PROLOG'],worker.rank)
        up,finish=layer._v_up_proj,layer._finalize_o_proj
        seen=[]
        def project(x):
            if seen:
                raise RuntimeError('second V projection')
            got=candidate.run(x)
            ref=up(x)
            seen.append((got,ref))
            return got[0]
        def finalize(attn_output,output):
            if len(seen)!=1:
                raise RuntimeError('missing V projected features')
            got,ref=seen.pop()
            if attn_output.data_ptr()!=got[0].data_ptr():
                raise RuntimeError('unexpected projection source')
            # Local validation and a native reference collective, diagnostic only.
            linear=layer.o_proj
            local=linear.quant_method.apply(linear,ref,bias=None)
            golden=finish(ref,torch.empty_like(output))
            diff=[(a!=b).sum().item() for a,b in zip(got,(ref,local,golden),strict=True)]
            print('OUTPUT_COMPARE',worker.rank,step,diff,flush=True)
            if any(diff):
                raise ArithmeticError('V/O mismatch')
            output.copy_(got[-1])
            with path.open('a') as f:
                print(json.dumps(dict(step=step,diff=diff,replays=candidate.graph._static_replay_count)),file=f)
            seen.append(True)
            return output
        if '_v_up_proj' in vars(layer) or '_finalize_o_proj' in vars(layer):
            raise RuntimeError('unexpected layer override')
        layer._v_up_proj=project
        layer._finalize_o_proj=finalize
        try:
            result=original(**kw)
            if seen!=[True]:
                raise RuntimeError('attention output was not consumed')
            step+=1
            return result
        finally:
            del layer._v_up_proj
            del layer._finalize_o_proj
    def close():
        nonlocal candidate
        candidate=None
        arena.close()
        old_close()
    worker.verify_target=verify
    worker.close=close
