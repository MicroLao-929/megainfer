"""Capture real target ACLNN descriptors for distinct GLM layer types on rank zero."""
from contextlib import ExitStack
import json
from pathlib import Path


def install(worker,out):
    if worker.rank!=0:
        return
    from megakernel._op_capture import export_arguments
    from hybridinfer.backends.vllm_ascend.glm54.native_bindings import NativeTarget
    native=NativeTarget(worker.model)
    root=Path(out)/'exports'
    root.mkdir()
    original=worker.verify_target
    seen=set()
    def observe(slot,fn):
        def wrap(*args,**kw):
            if slot in seen:
                raise RuntimeError('unexpected duplicated logical slot')
            seen.add(slot)
            with export_arguments(root/str(slot)):
                return fn(*args,**kw)
        return wrap
    def capture(**kw):
        if seen:
            return original(**kw)
        with ExitStack() as stack:
            for slot in (0,3,54):
                layer=native.layers[slot].module
                if 'forward' in vars(layer):
                    stack.callback(setattr,layer,'forward',layer.forward)
                else:
                    stack.callback(delattr,layer,'forward')
                layer.forward=observe(slot,layer.forward)
            result=original(**kw)
        native.validate(worker.model)
        if seen!={0,3,54}:
            raise RuntimeError('incomplete logical layer export')
        files=sorted(root.glob('*/*_opcompile/*.json'))
        catalog=[]
        for f in files:
            d=json.loads(f.read_text())
            catalog.append(dict(slot=int(f.parents[1].name),op=d['op_type'],file=str(f.relative_to(root))))
        if not catalog:
            raise RuntimeError('no descriptors exported')
        (root/'catalog.json').write_text(json.dumps(catalog,indent=2))
        print("GLM54_EXPORTED",len(catalog),flush=True)
        return result
    worker.verify_target=capture
