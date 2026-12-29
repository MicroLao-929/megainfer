"""Verify the first physical MLA prolog using live post-load weights and separate diagnostic KV."""
import os
import struct
import json
from pathlib import Path
import torch


class Diagnostic:
    def __init__(self,args,rank):
        from blockrt.models.glm54.prolog import Prolog,DYNAMIC
        from blockrt.models.glm54.external import require_session
        from blockrt.runtime.tracer import DAGCapture
        from blockrt.opnode import OpNode
        from blockrt.ops.ascendc.add import _kernel_bundle
        self.op=Prolog(os.environ['GLM_PROLOG'],args)
        device=args['token_x'].device
        self.inputs={k:torch.empty_like(args[k],memory_format=torch.contiguous_format) for k in DYNAMIC}
        self.cache=torch.empty_like(args['kv_cache'],memory_format=torch.contiguous_format)
        self.scratch=torch.empty(16984576+1024,device=device,dtype=torch.uint8)
        with DAGCapture() as cap,self.op.weights.guard():
            self.out=self.op.record(self.inputs,self.cache,self.scratch[512:-512])
            q=self.out[0].view(64,512)
            self.consumer=torch.empty_like(q)
            cap.record(OpNode.from_capture(op_name='add',inputs=[q,q],outputs=[self.consumer],
                       kernel_bundle=_kernel_bundle,input_shape_overrides={0:[64,512],1:[64,512]}))
            for t in (*self.out,self.consumer):
                cap.retain_output(t)
        self.graph=cap.build(dynamic_shape=False,device_id=rank)
        require_session(self.graph,2)
        self.validate(args)

    def validate(self,args):
        from blockrt.opnode import _resolve_tensor_id
        self.op.weights.validate(self.graph,self.op.native(args))
        for t in [self.cache,self.out[2]]:
            i=self.graph._tensor_map[_resolve_tensor_id(t)]
            if self.graph._session.get_device_ptr_by_desc_index(i)!=self.cache.data_ptr():
                raise ValueError('detached KV binding')

    def check(self,args,ref,step):
        self.validate(args)
        for k,buf in self.inputs.items():
            val=args[k]
            if buf.shape!=val.shape or buf.dtype!=val.dtype:
                raise ValueError('different activation contract')
            buf.view(torch.uint8).copy_(val.view(torch.uint8))
        sentinel=95+step
        self.scratch.fill_(sentinel)
        self.cache.view(torch.uint8).fill_(sentinel)
        for j,t in enumerate(self.out):
            if j!=2:
                t.view(torch.uint8).fill_(sentinel)
        self.consumer.fill_(float('nan'))
        slots=args['cache_index'].cpu()
        if slots.min().item()<0 or slots.max().item()>=self.cache.numel()//656 or len(set(slots.tolist()))!=8:
            raise ValueError('not a T8 live KV write')
        self.graph.run()
        torch.npu.synchronize()
        if self.graph._static_replay_count!=step+1:
            raise ValueError('missing replay')
        self.validate(args)
        pack=self.graph._captured_arg_buffer.cpu().numpy().tobytes()
        if pack!=bytes(self.graph._captured_arg_payload):
            raise ValueError('device argument readback mismatch')
        # The first child starts at offset zero. Independently check every
        # live input and output against its native tensor, including KV aliases.
        from blockrt.models.glm54.prolog import INPUTS
        bound={**args,**self.inputs,'kv_cache':self.cache}
        expected=[0 if k=='kr_cache' else bound[k].data_ptr() for k in INPUTS]
        q,pe,cache,qn,qscale=self.out
        expected.extend((q.data_ptr(),pe.data_ptr(),cache.data_ptr(),0,0,
                         qn.data_ptr(),qscale.data_ptr(),self.scratch.data_ptr()+512))
        words=struct.unpack_from('<24Q',pack)
        if tuple(expected)!=words or words[9]!=words[18] or words[15]-words[13]!=393216:
            raise ValueError('device argument source or KV alias mismatch')
        diff={}
        for i,key in [(0,'query'),(1,'rope'),(3,'qn'),(4,'qscale')]:
            left=self.out[i].view(torch.uint8).view(-1)
            right=ref[i].view(torch.uint8).view(-1)
            diff[key]=(left!=right).sum().item()
        flat=self.cache.view(torch.uint8).view(-1,656)
        native=args['kv_cache'].view(torch.uint8).view(-1,656)
        ids=args['cache_index']
        diff['kv']=(flat.index_select(0,ids)!=native.index_select(0,ids)).sum().item()
        # No bytes outside the eight selected slots may have changed.
        flat.index_fill_(0,ids,sentinel)
        diff['guard']=(flat!=sentinel).sum().item()
        diff['scratch_guard']=sum((guard!=sentinel).sum().item() for guard in (self.scratch[:512],self.scratch[-512:]))
        diff['consumer']=(self.consumer!=(ref[0]+ref[0]).view(64,512)).sum().item()
        return diff


def install(worker,out):
    from hybridinfer.backends.vllm_ascend.glm54.native_bindings import NativeTarget
    original=worker.verify_target
    layer=NativeTarget(worker.model).layers[0].main.impl
    graph=None
    count=0
    path=Path(out)/f'prolog-{worker.rank}.jsonl'
    def verify(**kw):
        nonlocal count
        if count>=3:
            return original(**kw)
        orig=layer._prolog_v3_op
        def observe(**args):
            nonlocal count,graph
            result=orig(**args)
            if graph is None:
                graph=Diagnostic(args,worker.rank)
            diff=graph.check(args,result,count)
            with path.open('a') as f:
                print(json.dumps(dict(step=count,diff=diff)),file=f)
            print("PROLOG_COMPARE",worker.rank,count,diff,flush=True)
            count+=1
            if any(diff.values()):
                raise RuntimeError('Prolog V3 mismatch')
            return result
        before=count
        layer._prolog_v3_op=observe
        try:
            result=original(**kw)
            if count!=before+1:
                raise ValueError('expected one physical layer call')
            return result
        finally:
            layer._prolog_v3_op=orig
    worker.verify_target=verify
