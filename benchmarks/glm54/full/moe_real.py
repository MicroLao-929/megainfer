"""Diagnose one complete GLM MoE layer in a single Session on real T8 data."""
from pathlib import Path
import json
import os
import torch


def install(worker,out,arena):
    from blockrt.models.glm54.moe import MoECheck
    os.environ['MK_ALLREDUCE_RSAG']='0'
    os.environ['MK_AIC_IDENTITY']='1'
    original=worker.verify_target
    old_close=worker.close
    mlp=worker.model.language_model.model.layers[3].mlp
    check=None
    count=0
    errors=[]
    def verify(**kw):
        nonlocal count,check
        if count>=3:
            return original(**kw)
        if check is None:
            check=MoECheck(mlp,worker.rank,os.environ['GLM_EXPERT_OPP'],os.environ['GLM_GATE'])
        orig=mlp.forward
        method=check.op.local.layer.quant_method.quant_method
        apply=method.apply
        first=method.apply_gmm1_act_quant
        second=method.apply_gmm2
        def observe(x,*args,**kwargs):
            nonlocal count
            got=check.run(x)
            diff={}
            detail={}
            native_router=mlp.experts.router
            native_score=native_router._compute_native_routing
            combine=mlp.experts._maybe_fused_muls_add
            def score_input(hidden_states,router_logits,*a,**k):
                target=got['logits'][worker.rank:worker.rank+1]
                detail['logit_shape']=list(router_logits.shape)
                detail['logit_diff']=(router_logits!=target).sum().item()
                detail['logit_max']=(router_logits-target).abs().max().item()
                return native_score(hidden_states,router_logits,*a,**k)
            def sum_output(shared_output,fused_output,*a,**k):
                for key,t in [('shared',shared_output),('routed',fused_output)]:
                    if t is not None:
                        expected=got[key] if t.shape==got[key].shape else got[key][worker.rank:worker.rank+1]
                        detail[key]=[(t!=expected).sum().item(),(t.float()-expected.float()).abs().max().item()]
                return combine(shared_output,fused_output,*a,**k)
            def router(*a,**k):
                selected=k['topk_ids']
                scores=k['topk_weights']
                if selected.shape!=(1,8):
                    raise ValueError('expected one native token per TP rank')
                diff['expert_ids']=(selected[0]!=got['ids'][worker.rank]).sum().item()
                diff['scores']=(scores[0]!=got['scores'][worker.rank]).sum().item()
                import torch_npu
                p,i,_=torch_npu.npu_moe_gating_top_k(got['logits'][worker.rank:worker.rank+1],
                    k=8,k_group=1,group_count=1,group_select_mode=1,renorm=1,norm_type=1,
                    out_flag=False,routed_scaling_factor=1.0,eps=1e-20,bias=mlp.gate.e_score_correction_bias)
                detail['gate_at_mk_logits']=(p[0]!=got['scores'][worker.rank]).sum().item()
                detail['score_abs']=(scores[0]-got['scores'][worker.rank]).abs().max().item()
                return apply(*a,**k)
            def gmm1(mlp_compute_input):
                m=mlp_compute_input
                ends=m.group_list
                n=ends[-1].item()
                diff['groups']=(ends!=got['ends']).sum().item()
                # The native MC2 implementation may permute rows within
                # one expert. Sort by recorded row bytes within each group.
                def paired(a,b):
                    a=a[:n].view(torch.uint8).cpu()
                    b=b[:n].view(torch.uint8).cpu()
                    lo=0
                    bad=0
                    for hi in ends.cpu().tolist():
                        if hi>lo:
                            bad+=int(sorted(t.numpy().tobytes() for t in a[lo:hi])!=
                                     sorted(t.numpy().tobytes() for t in b[lo:hi]))
                        lo=hi
                    return bad
                diff['packed']=paired(m.hidden_states,got['packed'])
                diff['xscale']=paired(m.dynamic_scale,got['xscale'])
                result=first(m)
                diff['mid']=paired(result[0],got['mid'])
                diff['mscale']=paired(result[1],got['mscale'])
                return result
            def gmm2(mlp_compute_input,hidden_states,act_out_scale):
                return second(mlp_compute_input,hidden_states,act_out_scale)
            if any(k in vars(method) for k in ('apply','apply_gmm1_act_quant','apply_gmm2')):
                raise RuntimeError('existing quantizer hooks')
            if '_compute_native_routing' in vars(native_router) or '_maybe_fused_muls_add' in vars(mlp.experts):
                raise RuntimeError('existing runner override')
            native_router._compute_native_routing=score_input
            mlp.experts._maybe_fused_muls_add=sum_output
            method.apply=router
            method.apply_gmm1_act_quant=gmm1
            method.apply_gmm2=gmm2
            try:
                ref=orig(x,*args,**kwargs)
            finally:
                del native_router._compute_native_routing
                del mlp.experts._maybe_fused_muls_add
                del method.apply
                del method.apply_gmm1_act_quant
                del method.apply_gmm2
            diff['output']=(ref!=got['output']).sum().item()
            n=got['ends'][-1].item()
            trace=dict(step=count,valid=n,diff=diff,detail=detail,ids=got['ids'].tolist(),source=got['src'][:n].tolist(),
                       replays=check.graph._static_replay_count)
            print('MOE_DETAIL',worker.rank,count,detail,flush=True)
            print('MOE_COMPARE',worker.rank,count,diff,n,flush=True)
            with (Path(out)/f'moe-{worker.rank}.jsonl').open('a') as f:
                print(json.dumps(trace),file=f)
            if len(diff)!=8 or any(diff.values()):
                errors.append(diff)
            count+=1
            return ref
        if 'forward' in vars(mlp):
            raise RuntimeError('existing MLP handler')
        mlp.forward=observe
        try:
            return original(**kw)
        finally:
            del mlp.forward
    def close():
        nonlocal check
        check=None
        arena.close()
        old_close()
        if errors or count!=3:
            raise RuntimeError(f'incomplete or inaccurate MoE {count} {errors[:1]}')
    worker.verify_target=verify
    worker.close=close
