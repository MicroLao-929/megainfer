"""Observe actual ACLNN argument words without exporting weight contents.

TorchDispatch stops at fused custom op boundaries. The launch hook includes
the nested TensorList records. Keep only offsets inside known allocations.
"""
from bisect import bisect_right
import json
from pathlib import Path
import struct
from inventory import identify,dump


def decode(storage, launches, kernel_name):
    starts=sorted(storage)
    if not starts or any(a+storage[a]['bytes']>b for a,b in zip(starts,starts[1:])):
        raise ValueError('missing or overlapping allocation ranges')
    names={}
    uses={}
    tasks=[]
    for j,row in enumerate(launches):
        handle=row['function']
        if handle not in names:
            try:
                names[handle]=kernel_name(handle) if not row['kind'] and handle else '<special>'
            except (ValueError,NotImplementedError,UnicodeError):
                names[handle]='<unknown>'
        args=row['arguments']
        hits=[]
        for i,(value,) in enumerate(struct.iter_unpack('<Q',args[:len(args)//8*8])):
            if value<starts[0]:
                continue
            key=starts[bisect_right(starts,value)-1]
            offset=value-key
            if offset<storage[key]['bytes']:
                hits.append((i*8,key,offset))
                uses.setdefault(key,[]).append((j,i*8,offset))
        tasks.append((names[handle],row['kind'],row['blocks'],len(args),hits))
    return dict(tasks=tasks,uses=uses)


def install(worker,out):
    from megakernel._launch_capture import observe_launches
    from blockrt.ops.cann_capture import _function_name
    from hybridinfer.backends.vllm_ascend.glm54.native_bindings import NativeTarget
    root=Path(out)/f'addresses-{worker.rank}'
    root.mkdir()
    target=NativeTarget(worker.model)
    # Include only weights belonging to the Target, not vision or the LM head.
    storage=identify(target.core)
    dump(root,'storage.json',storage)
    dump(root,'layers.json',target.describe())
    prefill=worker.model.forward
    verify=worker.verify_target
    seen=set()
    def measure(stage,fn,*args,**kw):
        if stage in seen:
            return fn(*args,**kw)
        seen.add(stage)
        with observe_launches() as launches:
            result=fn(*args,**kw)
        report=decode(storage,launches,_function_name)
        target.validate(worker.model)
        if identify(target.core)!=storage:
            raise RuntimeError('post-load storage changed during '+stage)
        dump(root,stage+'.json',report)
        print('NATIVE_ADDRESSES',worker.rank,stage,len(storage),len(report['tasks']),len(report['uses']),flush=True)
        return result
    def pre(*a,**kw):
        return measure('prefill',prefill,*a,**kw)
    def check(**kw):
        return measure('verify',verify,**kw)
    worker.model.forward=pre
    worker.verify_target=check


def audit(path):
    report=[]
    for r in range(8):
        folder=path/f'addresses-{r}'
        read=lambda n:json.loads((folder/(n+'.json')).read_text())
        weights=read('storage')
        a,b=read('prefill'),read('verify')
        pre,verify=set(a['uses']),set(b['uses'])
        def desc(keys):
            return dict(count=len(keys),bytes=sum(weights[k]['bytes'] for k in keys))
        def labels(keys):
            return sorted(min(weights[k]['views']) for k in keys)
        routed={k for k,v in weights.items() if any('.routed_experts.w' in name for name in v['views'])}
        both=pre&verify
        prolog={k for k,v in weights.items() if any('.impl.weight_' in name for name in v['views'])}
        def mentions(log,key):
            return [log['tasks'][i][0] for i,_,_ in log['uses'].get(key,[])]
        unexplained=[k for k in routed if not all(any(n.startswith('GroupedMatmul') for n in mentions(log,k))
                                                for log in (a,b))]
        prolog_hits={k for k in prolog if all(any(n.startswith('MlaPrologV3') for n in mentions(log,k))
                                               for log in (a,b))}
        row=dict(rank=r,bindings=desc(weights),prefill=desc(pre),verify=desc(verify),
                 prolog=desc(prolog),prolog_shared=desc(prolog_hits),
                 missing_prolog=labels(prolog-prolog_hits),
                 shared=desc(both),routed=desc(routed),routed_shared=desc(routed&both),
                 missing_routed=labels(unexplained),verify_only=labels(verify-pre),
                 prefill_only=labels(pre-verify),unobserved=labels(set(weights)-pre-verify))
        report.append(row)
        print('WEIGHT_AUDIT',r,row['shared'],row['routed_shared'],len(row['verify_only']),len(row['unobserved']))
    (path/'native-addresses.json').write_text(json.dumps(report,indent=2))
    if any(r['missing_prolog'] or not r['prolog']['count'] or r['missing_routed'] or r['routed_shared']['count']!=300 or r['verify_only'] for r in report):
        raise ValueError('review required for unshared or missing weight observations')


if __name__=='__main__':
    import sys
    audit(Path(sys.argv[1]))
