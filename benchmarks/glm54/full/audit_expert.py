"""Check the real-pair diagnostic, never promote it to whole-target acceptance."""
import json
from pathlib import Path
import sys


def check(run):
    if not (run/'complete').exists():
        raise ValueError('incomplete run')
    counts=[[] for _ in range(3)]
    for rank in range(8):
        rows=[json.loads(x) for x in (run/f'expert-{rank}.jsonl').read_text().splitlines()]
        mapping=rows[0]['prefill']
        if len(set(mapping.values()))!=4 or not all(mapping.values()) or len(rows)!=10:
            raise ValueError('missing weights or replays')
        for step in range(3):
            subset=rows[1+3*step:4+3*step]
            if [x['stage'] for x in subset]!=['W13','scale','W2']:
                raise ValueError('missing stage')
            if any(x['step']!=step or x['mismatch']!=0 for x in subset):
                raise ValueError('quantized activation or output mismatch')
            last=subset[-1]
            ends=last['group_list']
            if (len(ends)!=32 or ends!=sorted(ends) or ends[0]<0 or ends[-1]!=last['valid']
                    or not 0<=last['valid']<=64 or last['replays']!=step+1 or last['workspace_changed']
                    or last['pointers']!=mapping):
                raise ValueError('inconsistent address, counts or workspace')
            counts[step].append(last['valid'])
    if not all(sum(row)==64 for row in counts):
        raise ValueError(f'expected 64 assignments across 8 ranks, observed {counts}')
    return dict(active_rows_by_rank=counts,steps=3,ranks=8,scope='first local expert pair only')


if __name__=='__main__':
    run=Path(sys.argv[1])
    result=check(run)
    (run/'expert-audit.json').write_text(json.dumps(result,indent=2))
    print(result)
