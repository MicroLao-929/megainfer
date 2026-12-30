"""Independent, fail-closed stream audit. Keep each rank's unmodified launch trace."""
from pathlib import Path
import json
import sys
if not (Path(__file__).parent/"compare.py").is_file():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from compare import digest, validate_rounds
from workload import check_reference
from official import read_report, FULL, SCREEN
from service_identity import audit_identity
from audit_target import check_graph


def require(value, name):
    if not value:
        raise ValueError(name)


def read(path):
    return json.loads(path.read_text())


def check_wire(folder,baseline):
    check_reference(baseline)
    ref=read(baseline/'c1.json')
    inputs=read(folder/'inputs.json')
    transport=read(folder/'c1.json')
    require(list(map(len,inputs))==[512]*8+[2048]*8 and len(transport)==16, 'dataset')
    for j,(x,y) in enumerate(zip(transport,ref,strict=True)):
        require(x['input_digest']==y['input_digest']==digest(inputs[j]), 'input')
    errors=[]
    for j,(x,y) in enumerate(zip(transport,ref,strict=True)):
        if len(x['ids'])!=1024 or len(y['ids'])!=1024:raise ValueError('truncated wire response')
        if x['ids']!=y['ids']:
            k=next(i for i,(a,b) in enumerate(zip(x['ids'],y['ids'])) if a!=b)
            errors.append(dict(case=j,position=k+1,native=y['ids'][k],actual=x['ids'][k]))
    if errors:
        (folder/"mismatches.json").write_text(json.dumps(errors,indent=2))
        print("GLM54_PRECISION_REJECT",json.dumps(errors),flush=True)
        raise ValueError("stream precision rejected")
    return inputs,ref,transport


def verify(folder,baseline,*,resident=False,precision=True,cases=FULL,wire_source=None):
    cases=tuple(cases)
    require((folder/'complete').exists(), 'unfinished launch')
    if precision:
        inputs,ref,transport=check_wire(folder,baseline)
    else:
        require(resident or wire_source is not None,"missing independent precision")
        if wire_source is not None:
            check_wire(Path(wire_source),baseline)
        check_reference(baseline)
        inputs,ref,transport=read(folder/"inputs.json"),read(baseline/"c1.json"),None
        require(inputs==read(baseline/"inputs.json"),"replay input drift")
    report=read_report(folder,cases) if cases!=FULL else read_report(folder)
    required=(16 if precision else 0)+1+len(cases)
    leader=None
    evidence=[]
    for rank in range(8):
        info=read(folder/f'target-{rank}.json')
        from audit_semantics import fusion_receipt
        rules,proof=fusion_receipt(folder,rank,info,expected=required)
        check_graph(info,106,folder,rules=rules,evidence=proof)
        identity=audit_identity(folder,rank,info)
        records=[json.loads(l) for l in (folder/f'stream-{rank}.jsonl').read_text().splitlines()]
        require((len(records)==required if resident or cases==SCREEN else len(records)>=required) and
                (not precision or [r['index'] for r in records[:16]]==list(range(16)))
                and [r['index'] for r in records[-len(cases):]]==list(cases), 'missing official requests or warmup')
        d=folder/f'weight-audit-{rank}'
        views={(a,b) for a,b,*_ in read(d/'bindings.json').values()}
        actual={(a,b) for task in read(d/'prefill.json')['tasks'] for _,a,b in task[4]}
        require(views==actual and len({k for k,_ in views})==info['bindings']['storages'], 'weight storage')
        act=read(folder/f"activation-{rank}.json") if resident else None
        n=act["replay_base"] if resident else 0
        for j,(r,step) in enumerate(zip(records,read(d/'steps.json'),strict=True)):
            if resident:
                require(r["global_serial"]==act["serial_base"]+j and r["epoch"]==act["generation"]
                        and r["arm_seq"]==act["sequence"],"mixed generation")
            i=r['index']
            require(0<=i<16 and r['serial']==j and r['rank']==rank and r['dp']==0 and
                    r['topology']=='tp8-dp1-ep8' and r['mtp']==7 and r['target_end']==106,'rank')
            require(r['token_ids']==ref[i]['ids'] and r['input_digest']==ref[i]['input_digest'],
                    f'stream mismatch {rank} request {i} serial {j}')
            validate_rounds(r,len(inputs[i]),1024,7)
            require(len(r['submissions'])==len(r['rounds']), 'incorrect replay count')
            for ordinal,ms in r['submissions']:
                n+=1
                require(ordinal==n and ms>0, 'replay')
            require(not step['extra'] and not step['unused'] and step['views']==len(views)
                    and step['replays']==n, 'weight evidence')
            if rank==0:
                require(not r['disconnected'] and [e[1] for e in r['events']]==[1]+[e[3] for e in r['rounds']], 'unverified SSE')
                if precision and j<16:
                    require(transport[i]['chunks']==[e[1] for e in r['events']], 'wire chunks')
        if resident:
            closed=read(folder/f"sealed-{rank}.json")
            require(closed["replays"]==n and closed["serial"]==act["serial_base"]+required and
                    closed["arm"]==act["sequence"] and closed["epoch"]==act["generation"] and
                    act["session"]==identity["session"]==closed["session"] and
                    act["pid"]==identity["pid"] and closed["rank"]==rank,"unsealed arm")
        trace=[r['rounds'] for r in records]
        if leader is not None:
            require(trace==leader,'rank trace mismatch')
        else:
            leader=trace
        evidence.append(dict(rank=rank,replays=n,weight_views=len(views),nodes=info['nodes'],session=identity["session"],pid=identity["pid"]))
    return dict(exact_requests=len(cases),exact_tokens=len(cases)*1024,acceptance=True,ranks=evidence,
                counted_rounds=sum(map(len,leader[-len(cases):])),performance=report)


if __name__=='__main__':
    run=Path(sys.argv[1])
    if sys.argv[3:]==["--wire-only"]:
        check_wire(run,Path(sys.argv[2]))
        print("GLM54_WIRE_PARITY",16384)
        sys.exit(0)
    if sys.argv[3:] and (len(sys.argv)!=5 or sys.argv[3] not in ("--screen","--reuse")):raise ValueError("bad audit arguments")
    source=sys.argv[4] if len(sys.argv)==5 and sys.argv[4]!="-" else None
    out=verify(run,Path(sys.argv[2]),cases=SCREEN if sys.argv[3:4]==["--screen"] else FULL,
               precision=source is None,wire_source=source)
    (run/'stream-audit.json').write_text(json.dumps(out,indent=2))
    print('AUDITED_STREAM',out['exact_tokens'],out['counted_rounds'])
