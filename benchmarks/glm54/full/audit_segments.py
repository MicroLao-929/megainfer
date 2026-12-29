"""Offline acceptance for completed stage tests. The pool must also report done/0."""
import json
from pathlib import Path
import re
import sys
from audit_receipts import check


def validate(folder,reference):
    if not (folder/'complete').is_file():
        raise ValueError('missing completion marker')
    role=folder.name.split('.')[0]
    if role not in ('dense','entry','prolog','regions','output','attention','prefix','moe'):
        raise ValueError('unknown test')
    result=check(folder,reference,1,32)
    for r in range(8):
        if role=='moe':
            data=[json.loads(x) for x in (folder/f'moe-{r}.jsonl').read_text().splitlines()]
            if len(data)!=3:
                raise ValueError('incomplete real MoE history')
            if r==0:
                ids=[x['ids'] for x in data]
                totals=[[] for _ in data]
            for i,x in enumerate(data):
                if (x['ids']!=ids[i] or any(x['diff'].values()) or x['step']!=i or
                        len(x['source'])!=x['valid'] or x['replays']!=i+1):
                    raise ValueError('MoE output or route mismatch')
                for src in x['source']:
                    if not 0<=src<64 or ids[i][src//8][src%8]//32!=r:
                        raise ValueError('non-owner computed a routed contribution')
                totals[i].extend(x['source'])
            if r==7 and any(sorted(t)!=list(range(64)) for t in totals):
                raise ValueError('missing or repeated contributions')
        elif role=='prefix':
            data=[json.loads(x) for x in (folder/f'prefix-{r}.jsonl').read_text().splitlines()]
            if (len(data)!=result['rounds'] or any(x['slots']!=[0,1,2] or x['nodes']!=78 or
                    x['replays']!=i+1 or x['weight_views']<=0 for i,x in enumerate(data))):
                raise ValueError('incomplete static prelude')
        elif role=='output':
            data=[json.loads(x) for x in (folder/f'output-{r}.jsonl').read_text().splitlines()]
            if (len(data)!=result['rounds'] or any(x!=dict(step=i,diff=[0,0,0],replays=i+1) for i,x in enumerate(data))):
                raise ValueError('V/O or TP reduction mismatch')
        elif role=='regions':
            data=[json.loads(x) for x in (folder/f'regions-{r}.jsonl').read_text().splitlines()]
            if data!=[[i+1]*4 for i in range(result['rounds'])]:
                raise ValueError('missing entry or dense region')
        elif role=='entry':
            text=(folder/f'rank-{r}.log').read_text()
            matches=re.findall(r'^REAL_ENTRY (\d+) (\d+)$',text,re.M)
            if matches!=[(str(r),str(i+1)) for i in range(result['rounds'])]:
                raise ValueError(f'missing entry replay on rank {r}')
        else:
            data=[json.loads(x) for x in (folder/f'{role}-{r}.jsonl').read_text().splitlines()]
            if [x['step'] for x in data]!=[0,1,2]:
                raise ValueError('incomplete step history')
            for x in data:
                if role=='dense':
                    if set(x['results'])!={'gate','activation','partial','combined'} or any(v!=[0,0.0] for v in x['results'].values()):
                        raise ValueError('Dense output mismatch')
                elif role=='attention':
                    if set(x['diff'])!={'query','pe','ids','latent','kv','index','qn','qs','guard'} or any(x['diff'].values()):
                        raise ValueError('Full attention mismatch')
                else:
                    if set(x['diff'])!={'query','rope','qn','qscale','kv','guard','scratch_guard','consumer'} or any(x['diff'].values()):
                        raise ValueError('Prolog output mismatch')
    result.update(scope=role,ranks=8,serves_output=(role in ('entry','regions','output','prefix')))
    (folder/'segment-audit.json').write_text(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    print(validate(*map(Path,sys.argv[1:])))
