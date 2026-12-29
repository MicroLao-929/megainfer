"""Inspect two real W4A4 calls in a T8 verify, without staging weight values."""
from contextlib import nullcontext
import functools
from pathlib import Path
import struct
from inventory import dump, view, base, items


def install(worker, out):
    import torch_npu
    from megakernel._op_capture import export_arguments
    from megakernel._launch_capture import observe_launches
    from blockrt.ops.cann_capture import _function_name
    from vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4 import AscendW4A4MXFP4DynamicFusedMoEMethod as W4
    path=Path(out)/f'gmm-{worker.rank}'
    path.mkdir()
    current='pre'
    seen=set()
    def tensor(t):
        return dict(storage=base(t),ptr=t.data_ptr(),bytes=t.untyped_storage().nbytes(),
                    format=int(torch_npu.get_npu_format(t)),view=view(t))
    def patch(method):
        fn=getattr(W4,method)
        @functools.wraps(fn)
        def observe(self,mlp_compute_input,*args,**kw):
            tag=current+'-'+method
            if tag in seen or current=='done':
                return fn(self,mlp_compute_input,*args,**kw)
            seen.add(tag)
            mlp=mlp_compute_input
            layer=mlp.layer
            weights={k:tensor(getattr(layer,k)) for k in
                     ('w13_weight','w2_weight','w13_weight_scale','w2_weight_scale')}
            inputs=[tensor(t) for t in items((mlp.hidden_states,mlp.dynamic_scale,mlp.group_list,args,kw))]
            root=path/tag
            detail=(current=='target' and worker.rank==0)
            with export_arguments(root) if detail else nullcontext():
                with observe_launches() as rows:
                    ret=fn(self,mlp_compute_input,*args,**kw)
            kernels=[]
            for rec in rows:
                try:
                    name=_function_name(rec['function']) if not rec['kind'] else '<special>'
                except (ValueError,NotImplementedError,UnicodeError):
                    name='<unknown>'
                data=rec['arguments']
                refs={k:[i for i in range(0,len(data)-7,8) if struct.unpack_from('<Q',data,i)[0]==v['ptr']]
                      for k,v in weights.items()}
                kernels.append(dict(name=name,kind=rec['kind'],blocks=rec['blocks'],args=len(data),
                                    placeholders=rec['placeholders'],attributes=rec['attributes'],refs=refs))
            dump(path,tag+'.json',dict(weights=weights,inputs=inputs,outputs=[tensor(t) for t in items(ret)],
                 kernels=kernels,group_list_type=mlp.group_list_type,activation=str(mlp.activation)))
            print('GMM_PROBE',tag,worker.rank,len(kernels),flush=True)
            return ret
        setattr(W4,method,observe)
    for key in ('apply_gmm1','apply_gmm1_act_quant','apply_gmm2'):
        patch(key)
    orig=worker.verify_target
    def verify(**kw):
        nonlocal current
        if current=='done':
            return orig(**kw)
        current='target'
        ret=orig(**kw)
        current='done'
        dump(path,'calls.json',sorted(seen))
        return ret
    worker.verify_target=verify
