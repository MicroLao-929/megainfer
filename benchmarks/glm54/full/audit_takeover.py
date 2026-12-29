"""Verify two adjacent, consumed W4A4 subgraphs in a free generation sample."""
from pathlib import Path
import json
import sys


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def audit(run,baseline):
    if not all((d/'complete').is_file() for d in (run,baseline)):
        raise ValueError('incomplete run')
    return check_content(run,baseline)


def check_content(run,baseline):
    ref=json.loads((baseline/'c1.json').read_text())[0]
    trace=None
    totals={}
    for rank in range(8):
        result,=rows(run/f'rank-{rank}.jsonl')
        ids=result['token_ids']
        if (result['rank']!=rank or result['mtp']!=7 or result['topology']!='tp8-dp1-ep8'
                or result['input_digest']!=ref['input_digest'] or len(ids)!=32 or ids!=ref['ids'][:32]):
            raise ValueError(f'wrong control or token mismatch on rank {rank}')
        if trace is None:
            trace=result['rounds']
        if not trace or trace!=result['rounds']:
            raise ValueError('inconsistent verification trace')
        data=rows(run/f'takeover-{rank}.jsonl')
        if len(data)!=2*len(trace):
            raise ValueError('expected two expert sessions per verification')
        original={}
        for i,record in enumerate(data):
            step,slot=i//2,3+i%2
            if (record['step']!=step or record['slot']!=slot or record['replays']!=step+1
                    or not 0<=record['valid']<=64):
                raise ValueError('missed real call or bad owner count')
            w=record['shared']
            if len(set(w.values()))!=4 or not all(w.values()) or original.setdefault(slot,w)!=w:
                raise ValueError('expert storage changed')
            totals[step,slot]=totals.get((step,slot),0)+record['valid']
        if set(original[3].values()) & set(original[4].values()):
            raise ValueError('different physical layers alias unexpectedly')
    if set(totals.values())!={64}:
        raise ValueError(f'route totals {totals}')
    return dict(scope='local routed experts only',verified_tokens=32,ranks=8,
                slots=[3,4],rounds=len(trace),sessions=16*len(trace),assignments=sum(totals.values()))


if __name__=='__main__':
    out,base=map(Path,sys.argv[1:])
    report=audit(out,base)
    (out/'takeover-audit.json').write_text(json.dumps(report,indent=2))
    print(report)
