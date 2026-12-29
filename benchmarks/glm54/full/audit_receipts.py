"""Independent offline audit using exported service receipts and original rank files.

Does not write or synthesize completion markers for the original jobs.
"""
import json
from pathlib import Path
import sys
import subprocess
from audit_takeover import check_content,rows

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from compare import digest,validate_rounds
from workload import OUTPUT_TOKENS, check_reference


def check(run,baseline,count,limit):
    if count == 16 and limit == OUTPUT_TOKENS:
        check_reference(baseline)
    ref=json.loads((baseline/'c1.json').read_text())
    inputs=json.loads((run/'inputs.json').read_text())
    if not (baseline/'complete').is_file() or len(ref)!=16 or [len(x) for x in inputs]!=[512]*8+[2048]*8:
        raise ValueError('baseline')
    traces=None
    for r in range(8):
        results=rows(run/f'rank-{r}.jsonl')
        if len(results)!=count:
            raise ValueError('incomplete rank')
        for i,row in enumerate(results):
            if (row['rank']!=r or row['index']!=i or row['topology']!='tp8-dp1-ep8'
                    or row['dp']!=0 or row['mtp']!=7 or row['input_digest']!=digest(inputs[i])
                    or ref[i]['input_digest']!=row['input_digest'] or len(row['token_ids'])!=limit
                    or row['token_ids']!=ref[i]['ids'][:limit]):
                raise ValueError(f'control mismatch {run}/{i}/{r}')
            validate_rounds(row,len(inputs[i]),limit,7)
        steps=[x['rounds'] for x in results]
        if traces is not None and steps!=traces:
            raise ValueError('rank trace mismatch')
        traces=steps
    return dict(exact_requests=count,exact_tokens=count*limit,rounds=sum(map(len,traces)))


def evaluate(receipts,baseline):
    result={}
    for row in json.loads(receipts.read_text()):
        path=Path(row['path'])
        if (row['marker']!='GLM54_ALL_RANKS_DONE' or row['rc']!=0 or row['result']!='done'
                or path.resolve().parent!=receipts.resolve().parent):
            raise ValueError('no matching service receipt')
        subprocess.run(['sha256sum','-c','--quiet','sha256.txt'],cwd=path,check=True)
        if path.name.startswith('takeover.'):
            details=check(path,baseline,1,32)
            details.update(check_content(path,baseline))
        elif path.name.startswith('inventory.'):
            details=check(path,baseline,16,OUTPUT_TOKENS)
            details['scope']='direct control with dispatch observer'
        else:
            raise ValueError('unknown case')
        details.update(pool=row['id'],shell_marker=(path/'complete').exists())
        result[path.name]=details
    return result


if __name__=='__main__':
    receipts,baseline=map(Path,sys.argv[1:])
    summary=evaluate(receipts,baseline)
    (receipts.parent/'receipt-audit.json').write_text(json.dumps(summary,indent=2))
    print(summary)
