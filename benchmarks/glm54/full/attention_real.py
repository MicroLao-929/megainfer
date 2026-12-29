"""Compare the first Full SFA layer to a direct pass, including both KV banks."""
import os
import inspect
import json
from pathlib import Path
from contextlib import ExitStack
import torch


def banks(impl,saved):
    call,stage=saved['attend'],saved['prolog']
    m=call['attn_metadata']
    index=impl._get_indexer_attn_metadata()
    return ((stage['kv_cache'],stage['cache_index'],call['actual_seq_lengths_query'],call['actual_seq_lengths_key'],m.block_table),
            (impl.indexer.k_cache.kv_cache[0],index.slot_mapping[:8],index.actual_seq_lengths_query,
             index.actual_seq_lengths_key,index.block_table))


def make_buffers(src):
    cache,slots,end,length,table=src
    if table.shape!=(1,64) or slots.numel()!=8 or length.numel()!=1 or end.numel()!=1:
        raise ValueError(f'unsupported metadata {table.shape} {slots.shape} {end.shape} {length.shape}')
    zeros=lambda *size:torch.empty(size,dtype=torch.int32,device=cache.device)
    return (torch.empty_like(cache,memory_format=torch.contiguous_format),
            torch.empty(8,dtype=torch.long,device=cache.device),zeros(1),zeros(1),zeros(1,64))


class FullCheck:
    def __init__(self,worker,impl,saved):
        from blockrt.runtime.tracer import DAGCapture
        from blockrt.models.glm54.external import require_session
        from blockrt.models.glm54.attention import FullAttention
        self.op=FullAttention(os.environ['GLM_PROLOG'],impl,saved['prolog'])
        self.buffers=tuple(make_buffers(row) for row in banks(impl,saved))
        self.device=worker.device
        self.x=torch.empty((8,6144),device=self.device,dtype=torch.bfloat16)
        self.cos=torch.empty((8,1,1,64),device=self.device,dtype=self.x.dtype)
        self.sin=torch.empty_like(self.cos)
        self.areas=[torch.empty(n+1024,dtype=torch.uint8,device=self.device) for n in (16984576,20<<20)]
        with DAGCapture() as cap,self.op.binding.guard():
            self.out=self.op.record(self.x,self.cos,self.sin,*self.buffers,[a[512:-512] for a in self.areas])
            for t in self.out.values():
                cap.retain_output(t)
        self.graph=cap.build(dynamic_shape=False,device_id=worker.rank)
        require_session(self.graph,10)
        self.validate(saved)

    def validate(self,saved):
        from blockrt.opnode import _resolve_tensor_id
        self.op.binding.validate(self.graph,self.op.native(saved['prolog']))
        for name,group in zip(('kv','index'),self.buffers):
            for v in (self.out[name],group[0]):
                idx=self.graph._tensor_map[_resolve_tensor_id(v)]
                if self.graph._session.get_device_ptr_by_desc_index(idx)!=group[0].data_ptr():
                    raise ValueError('KV version not bound to its live cache')

    def check(self,saved,expected,step):
        self.validate(saved)
        sources=banks(self.op.impl,saved)
        self.x.copy_(saved['x'])
        self.cos.copy_(saved['prolog']['rope_cos'].view_as(self.cos))
        self.sin.copy_(saved['prolog']['rope_sin'].view_as(self.sin))
        for buf,src in zip(self.buffers,sources):
            for dst,source in zip(buf,src):
                if dst is buf[0]:
                    dst.view(torch.uint8).copy_(source.view(torch.uint8))
                else:
                    dst.copy_(source.view_as(dst))
            ids=buf[1]
            if ids.min().item()<0 or ids.max().item()>=1752*128 or len(set(ids.tolist()))!=8:
                raise ValueError('bad physical slots')
            buf[0].view(torch.uint8).view(1752*128,-1).index_fill_(0,ids,37+step)
        for area in self.areas:
            area.fill_(64+step)
        self.graph.run()
        torch.npu.synchronize()
        self.validate(saved)
        if self.graph._static_replay_count!=step+1:
            raise RuntimeError('unexpected Full graph submissions')
        a=saved['attend']
        refs=dict(query=a['ql_nope'],pe=a['q_pe'],ids=a['topk_indices'],latent=expected,
                  kv=sources[0][0],index=sources[1][0],qn=saved['ref'][3],qs=saved['ref'][4])
        diffs={}
        for name,reference in refs.items():
            ours=self.out[name].view(torch.uint8).view(-1)
            actual=reference.view(torch.uint8).view(-1)
            diffs[name]=(ours!=actual).sum().item()
        diffs['guard']=sum((t!=64+step).sum().item() for a in self.areas for t in (a[:512],a[-512:]))
        return diffs


def install(worker,out):
    from hybridinfer.backends.vllm_ascend.glm54.native_bindings import NativeTarget
    impl=NativeTarget(worker.model).layers[0].main.impl
    original=worker.verify_target
    candidate=None
    count=0
    def verify(**kw):
        nonlocal candidate,count
        if count==3:
            return original(**kw)
        saved={}
        preprocess=impl._sfa_preprocess_prolog_v3
        prolog=impl._prolog_v3_op
        attend=impl._execute_sparse_flash_attention_process
        def before(*args,**kwargs):
            p=inspect.signature(preprocess).bind(*args,**kwargs)
            saved['x']=p.arguments['hidden_states']
            return preprocess(*args,**kwargs)
        def collect(**kwargs):
            saved['prolog']=kwargs
            saved['ref']=prolog(**kwargs)
            return saved['ref']
        def compare(*args,**kwargs):
            nonlocal candidate,count
            expected=attend(*args,**kwargs)
            saved['attend']=inspect.signature(attend).bind(*args,**kwargs).arguments
            if candidate is None:
                candidate=FullCheck(worker,impl,saved)
            diff=candidate.check(saved,expected,count)
            with (Path(out)/f'attention-{worker.rank}.jsonl').open('a') as f:
                print(json.dumps(dict(step=count,diff=diff)),file=f)
            print('ATTENTION_COMPARE',worker.rank,count,diff,flush=True)
            if any(diff.values()):
                raise RuntimeError('Full attention mismatch')
            count+=1
            return expected
        with ExitStack() as stack:
            for name,fn in [('_sfa_preprocess_prolog_v3',before),('_prolog_v3_op',collect),
                            ('_execute_sparse_flash_attention_process',compare)]:
                if name in vars(impl):
                    stack.callback(setattr,impl,name,vars(impl)[name])
                else:
                    stack.callback(delattr,impl,name)
                setattr(impl,name,fn)
            prior=count
            result=original(**kw)
            if prior+1!=count:
                raise RuntimeError('missing Full comparison')
            return result
    worker.verify_target=verify
