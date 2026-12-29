"""Diagnostic only. Compare a local expert pair to the live native verification pass."""
from pathlib import Path
import os
import json
import torch


def install(worker,out):
    from blockrt.models.glm54.experts import LocalExperts, ExpertDiagnostic
    from vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4 import AscendW4A4MXFP4DynamicFusedMoEMethod as W4
    path=Path(out)/f'expert-{worker.rank}.jsonl'
    original=worker.verify_target
    orig1,orig2=W4.apply_gmm1_act_quant,W4.apply_gmm2
    active=False
    candidate=None
    pre=None
    captured=None
    counts=[]
    valid=0
    def note(entry):
        with path.open('a') as f:
            print(json.dumps(entry),file=f)

    def gmm1(self,mlp_compute_input):
        nonlocal pre,candidate,captured,valid
        mlp=mlp_compute_input
        if pre is None and not active:
            pre=LocalExperts(mlp.layer,os.environ['GLM_EXPERT_OPP'])
            note(dict(prefill={k:v.data_ptr() for k,v in pre.binding.refs.items()}))
        compare=active and pre is not None and mlp.layer is pre.layer and len(counts)<3
        if compare:
            if candidate is None:
                candidate=ExpertDiagnostic(pre,worker.rank)
            ends=mlp.group_list.cpu().tolist()
            if len(ends)!=32 or ends!=sorted(ends) or ends[0]<0 or ends[-1]>64:
                raise ValueError('invalid cumulative local routes')
            valid=ends[-1]
            captured=candidate.run(mlp)
        result=orig1(self,mlp)
        if compare:
            for j in range(2):
                x=captured[j][:valid].view(torch.uint8).view(-1)
                ref=result[j][:valid].view(torch.uint8).view(-1)
                mismatch=(x!=ref).sum().item()
                note(dict(stage=['W13','scale'][j],step=len(counts),mismatch=mismatch))
                if mismatch:
                    raise RuntimeError(f'bad W13 output {j}: {mismatch} bytes')
        return result
    def gmm2(self,mlp_compute_input,hidden_states,act_out_scale):
        nonlocal captured
        result=orig2(self,mlp_compute_input,hidden_states,act_out_scale)
        if active and captured is not None and mlp_compute_input.layer is pre.layer:
            diff=(result[:valid]!=captured[2][:valid]).sum().item()
            groups=mlp_compute_input.group_list.cpu().tolist()
            note(dict(stage='W2',step=len(counts),mismatch=diff,group_list=groups,valid=valid,
                      replays=candidate.graph._static_replay_count,workspace_changed=0,
                      pointers={k:v.data_ptr() for k,v in pre.native().items()}))
            counts.append(groups)
            print('EXPERT_REAL',worker.rank,len(counts),diff,flush=True)
            if diff:
                raise RuntimeError('W2 mismatch')
            captured=None
        return result
    W4.apply_gmm1_act_quant=gmm1
    W4.apply_gmm2=gmm2
    def verify(**kw):
        nonlocal active
        active=True
        try:
            return original(**kw)
        finally:
            active=False
    worker.verify_target=verify
