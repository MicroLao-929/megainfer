"""First three layers executed by the single static prefix, native continuation."""
from contextlib import ExitStack
from pathlib import Path
import os
import json


def install(worker,out,arena):
    from vllm.forward_context import get_forward_context
    from hybridinfer.backends.vllm_ascend.glm54.native_bindings import NativeTarget
    from blockrt.models.glm54.prefix import PrefixSession
    os.environ['MK_AIC_IDENTITY']='1'
    target=NativeTarget(worker.model)
    core=target.core
    previous=worker.verify_target
    old_close=worker.close
    session=None
    def verify(**kw):
        nonlocal session
        if session is None:
            session=PrefixSession(target,os.environ['GLM_PROLOG'],worker.rank)
        emb,x,skip,topk=session.run(kw['input_ids'],kw['positions'],get_forward_context().attn_metadata)
        events=[]
        native_run=core._run_layers
        def embed(input_,*args,**kwargs):
            if events:
                raise ValueError('multiple embedding calls')
            events.append('entry')
            return emb
        def run(positions,hidden_states,residual,start,end):
            if start==0:
                if events!=['entry'] or hidden_states.data_ptr()!=emb.data_ptr() or end!=26:
                    raise ValueError('unexpected prelude boundary')
                events.append('continuation')
                return native_run(positions,x,skip,3,end)
            return native_run(positions,hidden_states,residual,start,end)
        with ExitStack() as stack:
            for module,name,fn in [(core.embed_tokens,'forward',embed),(core,'_run_layers',run)]:
                if name in vars(module):
                    raise RuntimeError('existing instance handler')
                setattr(module,name,fn)
                stack.callback(delattr,module,name)
            for item in target.layers[3:26]:
                impl=item.main.impl
                if not impl.skip_topk:
                    break
                stack.callback(setattr,impl,'topk_indices_buffer',impl.topk_indices_buffer)
                impl.topk_indices_buffer=topk
            result=previous(**kw)
            if events!=['entry','continuation']:
                raise RuntimeError('prefix not consumed')
        graph=session.graph
        trace=dict(replays=graph._static_replay_count,nodes=len(graph._nodes),
                   slots=[0,1,2],weight_views=len(session.all.refs))
        with (Path(out)/f'prefix-{worker.rank}.jsonl').open('a') as f:
            print(json.dumps(trace),file=f)
        print('PREFIX',worker.rank,trace,flush=True)
        return result
    def close():
        nonlocal session
        session=None
        arena.close()
        old_close()
    worker.verify_target=verify
    worker.close=close
