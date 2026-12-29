"""Observe a real GLM T8 forward without cloning, packing or moving any parameter."""
import collections
import json
from pathlib import Path
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten


def items(tree):
    return [x for x in tree_flatten(tree)[0] if isinstance(x,torch.Tensor)]


def base(t):
    return t.untyped_storage().data_ptr()


def view(t):
    return [list(t.shape),list(t.stride()),t.storage_offset(),str(t.dtype),t.element_size()]


def identify(model):
    import torch_npu
    names = {}
    def record(n,t):
        if t.device.type!='npu' or not t.numel():
            return
        s=t.untyped_storage()
        key=s.data_ptr()
        names.setdefault(key,dict(address=key,bytes=s.nbytes(),views={} ))['views'][n]=[
            view(t),int(torch_npu.get_npu_format(t)),t.data_ptr()-key]
    for n,t in model.named_parameters(remove_duplicate=False):
        record(n,t)
    for n,t in model.named_buffers(remove_duplicate=False):
        if any(k in n for k in ('scale','bias','weight','rot.','rope_frequency','rope_axes')):
            record(n,t)
    for name,m in model.named_modules(remove_duplicate=False):
        # Ascend SFAImpl is not necessarily an nn.Module. Prolog V3 uses
        # post-load tensors here rather than the source linear parameters.
        impl=getattr(m,'impl',None)
        if impl is not None:
            for attr in ('weight_dq','weight_dkv_kr','weight_uq_qr','weight_dq_scale',
                         'weight_dkv_kr_scale','weight_uq_qr_scale','W_UK_T','W_UV',
                         'W_VC','W_VC_NZ','dequant_scale_w_dq','dequant_scale_w_dkv_kr',
                         'dequant_scale_w_uq_qr'):
                tensor=getattr(impl,attr,None)
                if isinstance(tensor,torch.Tensor):
                    record(f'{name}.impl.{attr}',tensor)
        for k,value in vars(m).items():
            if k.startswith('_') or not any(t in k for t in ('weight','scale','bias','qweight')):
                continue
            if isinstance(value,(list,tuple,dict,torch.Tensor)):
                for i,t in enumerate(items(value)):
                    record(f'{name}.{k}#{i}',t)
    return names


class LogOps(TorchDispatchMode):
    def __init__(self, weights):
        super().__init__()
        self.keys=weights
        self.ops=[]
        self.layer=-1
        self.phase='pre'
        self.touched=collections.Counter()
        self.observed=None

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        kw=kwargs or {}
        ins=items((args,kw))
        watched=[(i,base(t),t.data_ptr()-base(t)) for i,t in enumerate(ins)
                 if t.device.type=='npu' and base(t) in self.keys]
        self.touched.update(k for _,k,_ in watched)
        result=op(*args,**kw)
        out=items(result)
        if self.phase=='target' or watched:
            count=self.observed.checkpoint() if self.observed is not None else 0
            self.ops.append([self.layer,str(op),watched,[view(t) for t in ins],
                             [view(t) for t in out],count])
        return result


def dump(out,name,content):
    path=out/name
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(content,separators=(',',':')))
    tmp.replace(path)


def install(worker, out):
    from megakernel._launch_capture import observe_launches
    from blockrt.ops.cann_capture import _function_name
    out=Path(out)/f"inventory-{worker.rank}"
    out.mkdir()
    weights=identify(worker.model)
    if not weights:
        raise ValueError("missing model weights")
    dump(out,"storage.json",weights)
    from hybridinfer.backends.vllm_ascend.glm54.native_bindings import NativeTarget
    target=NativeTarget(worker.model)
    dump(out,"layers.json",target.describe())
    core=target.core
    old_verify=worker.verify_target
    seen=set()
    def measure(name,fn,*args,**kw):
        seen.add(name)
        obs=LogOps(weights)
        obs.phase=name
        def set_layer(i):
            def mark(*args):
                obs.layer=i
            return mark
        handles=[layer.register_forward_pre_hook(set_layer(i)) for i,layer in enumerate(core.layers)]
        try:
            if name=='target':
                with observe_launches() as launches, obs:
                    obs.observed=launches
                    result=fn(*args,**kw)
                kernels={}
                data=[]
                for row in launches:
                    handle=row['function']
                    if handle not in kernels:
                        try:
                            kernels[handle]=_function_name(handle) if not row['kind'] and handle else '<special>'
                        except (ValueError,NotImplementedError,UnicodeError):
                            kernels[handle]='<unknown>'
                    data.append([kernels[handle],row['kind'],row['blocks'],len(row['arguments'])])
                dump(out,'launches.json',data)
            else:
                with obs:
                    result=fn(*args,**kw)
        finally:
            for h in handles:
                h.remove()
        dump(out,name+'.json',dict(ops=obs.ops,touched=obs.touched))
        print('GLM_INVENTORY',name,worker.rank,len(obs.ops),len(obs.touched),flush=True)
        return result
    model_forward=worker.model.forward
    def pre(*args,**kw):
        if 'pre' not in seen:
            return measure('pre',model_forward,*args,**kw)
        return model_forward(*args,**kw)
    def verify(**kw):
        if 'target' not in seen:
            result=measure('target',old_verify,**kw)
            target.validate(worker.model)
            if identify(worker.model)!=weights:
                raise RuntimeError("weight binding changed")
            return result
        return old_verify(**kw)
    worker.model.forward=pre
    worker.verify_target=verify
