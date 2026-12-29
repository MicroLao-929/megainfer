"""Offline report of observational timings; not an online serving comparison."""
from pathlib import Path
import statistics
import math
import json
import sys
from audit_target import audit, OUTPUT_TOKENS
from audit_takeover import rows


def stats(samples):
    ordered=sorted(samples)
    if not ordered:
        return None
    return dict(n=len(ordered),mean=statistics.mean(ordered),p50=statistics.median(ordered),
                p95=ordered[math.ceil(.95*len(ordered))-1],maximum=ordered[-1])


def summarize(run,reference):
    controls=audit(run,reference,106,16,OUTPUT_TOKENS)
    if not controls['acceptance'] or not (run/'audited').is_file():
        raise ValueError('full audited run required')
    req=rows(run/'rank-0.jsonl')
    inputs=json.loads((run/'inputs.json').read_text())
    profile=[]
    for i,(ids,x) in enumerate(zip(inputs,req,strict=True)):
        n=len(x['token_ids'])
        profile.append(dict(index=i,prompt=len(ids),output=n,anchor_ms=x['anchor_ms'],
                         decode_ms=x['decode_ms'],worker_tpot_ms=x['decode_ms']/(n-1),
                         cold=(i==0),rounds=len(x['rounds']),accepted=sum(t[2] for t in x['rounds'])))
    groups={}
    for size in (512,2048,None):
        usable=[r for r in profile if not r['cold'] and (size is None or r['prompt']==size)]
        groups[str(size or 'all')]=dict(anchor_ms=stats([r['anchor_ms'] for r in usable]),
                     worker_tpot_ms=stats([r['worker_tpot_ms'] for r in usable]),
                     target_replay_ms=stats([v[1] for r in usable for v in req[r['index']]['submissions']]))
    devices=[]
    for r in range(8):
        d=json.loads((run/f'target-{r}.json').read_text())
        weights=run/f'weight-audit-{r}'
        steps=json.loads((weights/'steps.json').read_text())
        states=[d[x] for x in ('before','prepared','captured','built','first_replay')]
        states.extend(v['memory'] for v in steps)
        devices.append(dict(rank=r,build_s=d['build_s'],device_capacity=states[0]['device_total'],
                       device_sample_max=max(v['device_used'] for v in states),
                       torch_allocated_high_water=max(v['peak'] for v in states),
                       views=steps[0]['views'],storages=steps[0]['storages'],bound_bytes=steps[0]['bytes']))
    return dict(acceptance=controls,ranks=devices,warm=groups,worker_requests=profile,
                clock='rank 0 wall time including MTP and host work, post-request weight audit excluded',
                replay='synchronized single Target session, not per output token',
                memory='device sampled at phase/request boundaries; PyTorch allocator high water separately')


if __name__=='__main__':
    run=Path(sys.argv[1])
    report=summarize(run,Path(sys.argv[2]))
    (run/'performance.json').write_text(json.dumps(report,indent=2))
    print(report['warm']['all'])
