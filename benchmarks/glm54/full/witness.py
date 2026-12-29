"""Independent diagnostic. Never attach witnesses to the formal generation run."""
from contextlib import ExitStack
from pathlib import Path
import hashlib
import json
import time
from unittest.mock import patch
import torch


def summarize(t):
    a=t.detach().cpu().contiguous()
    return dict(shape=list(a.shape),dtype=str(a.dtype),
                sha256=hashlib.sha256(a.view(torch.uint8).numpy().tobytes()).hexdigest())


def cache_rows(session):
    from vllm.forward_context import get_forward_context
    result=[]
    for layer in session.layers:
        layer.update(get_forward_context().attn_metadata)
        for bank in (layer.kv,layer.index):
            if bank is None:
                continue
            data=bank.cache.view(torch.uint8).view(1752*128,-1)
            selected=data.index_select(0,bank.slots)
            result.append((bank.slots.cpu().tolist(),selected.cpu()))
    return result


def timed(fn):
    a,b=[torch.npu.Event(enable_timing=True) for _ in range(2)]
    torch.npu.synchronize()
    a.record()
    value=fn()
    b.record()
    torch.npu.synchronize()
    return value,float(a.elapsed_time(b))


def install(worker,folder):
    from blockrt.runtime.tracer import DAGCapture
    from blockrt.models.glm54.target import TargetSession, memory
    from blockrt.models.glm54.external import ReadOnlyWeights
    folder=Path(folder)
    verify=worker.verify_target
    core=worker.target.core
    step=0
    recorded={}
    k_mk={'projected':[],'norm':[]}
    graph_events=[]
    native_roots={str(i):t for i,t in enumerate(core.parameters()) if t.numel() and t.device.type=='npu'}
    def build():
        original=DAGCapture.record
        def record(cap,node):
            out=original(cap,node)
            projected=node.op_name=='matmul_lmheadA5' or node.op_name.startswith('cann_IndexK_')
            if projected or node.op_name in ('layer_norm_v4_a5','glm54_index_norm'):
                kind='projected' if projected else 'norm'
                cap.retain_output(node.outputs[0])
                k_mk[kind].append(node.outputs[0])
            if node.op_name in ('add','glm54_damp_gate','glm54_damp_apply'):
                cap.retain_output(node.outputs[0])
                recorded[len(recorded)]=node.outputs[0]
            return out
        before=time.perf_counter()
        with patch.object(DAGCapture,'record',record),ReadOnlyWeights(native_roots):
            s=TargetSession(worker.target,worker.spec,worker.rank,worker.artifacts,106)
        if len(recorded)!=5:
            raise ValueError(f'missing retained region boundaries {len(recorded)}')
        recorded[5]=s.hidden
        s.metrics['build_s']=time.perf_counter()-before
        run=s.graph.run
        def observed():
            with s.weights.guard():
                _,ms=timed(run)
            graph_events.append(ms)
        s.graph.run=observed
        worker.session=s
        print("WITNESS_BUILD",worker.rank,s.count,flush=True)

    def paired(**kw):
        nonlocal step
        if worker.session is None:
            build()
        s=worker.session
        reference=[]
        k_ref={}
        # Retain only outputs. No parameter, model storage or KV bank is cloned.
        def keep(x):
            reference.append(x)
            return x
        finish=core._finish_region
        def after(*a,**k):
            return keep(finish(*a,**k))
        with ExitStack() as stack:
            stack.enter_context(patch.object(core,'_finish_region',after))
            for slot in s.plan:
                if slot.attention!='full':
                    continue
                idx=s.layers[slot.index].attention.index
                def k_boundary(module,args,result,key=slot.index):
                    # Trace activation rows only. Rotation mutates its input.
                    k_ref[key]=(args[0].detach().cpu(),result.detach().cpu())
                handle=idx.k_norm.register_forward_hook(k_boundary)
                stack.callback(handle.remove)
            for g in core.damp_gates:
                def gate(*a,_fn=g.forward,**k):
                    return keep(_fn(*a,**k))
                stack.enter_context(patch.object(g,'forward',gate))
            _,native_ms=timed(lambda:worker.model(**kw))
        if len(reference)!=6:
            raise RuntimeError('native boundary witness missing')
        before=cache_rows(s)
        result=verify(**kw)
        after_rows=cache_rows(s)
        diff=[]
        for k,(ref,got) in enumerate(zip(reference,recorded.values(),strict=True)):
            if ref.shape!=got.shape or ref.dtype!=got.dtype:
                raise ValueError(f'wrong region output layout {k}')
            count=(ref!=got).sum().item()
            delta=(ref.float()-got.float()).abs().max().item()
            diff.append(dict(count=count,max_abs=delta,reference=summarize(ref),target=summarize(got)))
        kv=[]
        for i,((idx,a),(other,b)) in enumerate(zip(before,after_rows,strict=True)):
            if idx!=other:
                raise ValueError('inconsistent page assignment')
            kv.append(dict(bank=i,slots=idx,mismatch=(a!=b).sum().item(),
                           native=summarize(a)['sha256'],candidate=summarize(b)['sha256']))
        if len(kv)!=127:
            raise ValueError('expected 106 main/window banks and 21 index banks')
        stages=[]
        for number,(i,(source,norm)) in enumerate(k_ref.items()):
            before_norm=k_mk['projected'][number].cpu()[:,:128]
            after_norm=k_mk['norm'][number].cpu()
            stages.append((i,(before_norm!=source).sum().item(),(after_norm!=norm).sum().item()))
            if (before_norm!=source).any() or (after_norm!=norm).any():
                print('K_DIFF',step,i,stages[-1][1:],(before_norm.float()-source.float()).abs().max().item(),
                      (after_norm.float()-norm.float()).abs().max().item(),flush=True)
        if len(stages)!=21:
            raise RuntimeError('incomplete Full indexer set')
        row=dict(step=step,regions=diff,kv=kv,k_boundaries=stages,native_event_ms=native_ms,
                 target_event_ms=graph_events[-1],submissions=s.replays,memory=memory())
        with (folder/f'witness-{worker.rank}.jsonl').open('a') as f:
            print(json.dumps(row,separators=(',',':')),file=f)
        print('REGION_WITNESS',step,[v['count'] for v in diff],sum(v['mismatch'] for v in kv),
              native_ms,graph_events[-1],flush=True)
        step+=1
        return result
    worker.verify_target=paired
