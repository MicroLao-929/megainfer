"""Hot paths are exercised with real full-length generations on all ranks."""
from dataclasses import replace
import hashlib
import json
import time


def exercise(worker,audit,args,inputs):
    import torch
    from hybridinfer.backends.vllm_ascend.glm54.hot import HotEngine, Variant, fingerprint
    from blockrt.models.glm54.target import memory
    from blockrt.ops import cann_capture
    ref=json.loads((args.out/'reference.json').read_text())
    mgr=HotEngine(worker,worker.channel)
    file=args.out/f"hot-{worker.rank}.jsonl"
    roots=None
    def log(**row):
        with file.open("a") as stream:
            print(json.dumps(row,separators=(",",":")),file=stream,flush=True)
    def trial():
        nonlocal roots
        t=time.perf_counter()
        result=worker.infer(dict(token_ids=inputs[index],max_new_tokens=1024,dp=0,ignore_eos=True))
        duration=time.perf_counter()-t
        audit.record()
        bound=sorted((k,v.untyped_storage().data_ptr(),v.data_ptr()) for k,v in worker.session.weights.refs.items())
        if roots is None:
            roots=bound
        expected=ref[index]
        ok=(roots==bound and result['token_ids']==expected["ids"] and
            expected["input_digest"]==hashlib.sha256(json.dumps(inputs[index]).encode()).hexdigest())
        state=memory()
        state.update(reserved=torch.npu.memory_reserved(),binaries=len(cann_capture._BINARIES))
        result.update(index=index,weight_id=fingerprint(bound),memory=state,seconds=duration,
                      types=worker.session.types)
        return result,ok

    policy=None
    def event(kind):
        row=mgr.history[-1]
        log(kind=kind,strategy=policy,**row)
        print("HOT_OK",worker.rank,row["epoch"],kind,row["graph_id"],row["result"]["seconds"],flush=True)
    a=Variant()
    both=Variant("stack","B","shared","stagger")
    # Includes 13 real Session builds, two policy-only switches and a one-rank veto.
    plan=[a,replace(a,python="stack"),a,replace(a,binary="B"),a,replace(a,graph="shared"),a,
          replace(a,queue="stagger"),a,a,both,a,both,a,both,a]
    pair_actions=None
    if (args.out/"strategy.json").exists():
        pair_actions=json.loads((args.out/"strategy.json").read_text())
        if [p["action"] for p in pair_actions]!=["rebuild","keep","keep","rebuild","rebuild","keep"]:
            raise ValueError("unapproved strategy")
        plan.extend([replace(a,python="stack"),a]*3)
    for i,item in enumerate(plan):
        index=8 if i>=10 else 0
        if i==1:
            epoch=mgr.epoch
            if mgr.prepare(epoch-1,a) is not None:
                raise RuntimeError("stale revision accepted")
            bad=replace(a,queue="invalid") if worker.rank==7 else a
            if mgr.prepare(epoch,bad) is not None or mgr.epoch!=epoch:
                raise RuntimeError("one-rank veto did not hold")
            log(kind="veto",epoch=epoch,untouched=True)
        policy=pair_actions[i-16] if i>=16 else None
        force=i==9 or bool(policy and policy["action"]=="rebuild")
        if not mgr.apply(mgr.epoch,item,trial,force_rebuild=force):
            if mgr.history:
                event("recovered")
            raise RuntimeError(f"trial rejected at {i}")
        event("validated")
    mgr.retire()
    mgr.clear()
    log(kind="closed",epoch=mgr.epoch,resident=mgr.load_id,memory=memory())
