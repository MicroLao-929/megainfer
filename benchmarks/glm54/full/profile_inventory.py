"""Report eager observations and ABI sizing hypotheses, not full-graph coverage."""
import argparse
import json
from pathlib import Path


def profile(root,abi):
    rows=json.loads((root/'census.json').read_text())
    if len(rows)!=8:
        raise ValueError('expected 8 ranks')
    unit=abi['op_ctx']+abi['io']
    budget=abi['limit']-abi['header']
    capacities={str(n):budget//(unit+n) for n in (0,32,64,96,128)}
    ranks=[]
    for i,x in enumerate(rows):
        actual=json.loads((root/f'inventory-{i}/layers.json').read_text())
        if ([layer['slot'] for layer in actual]!=x['layer_order']
                or [layer['physical'] for layer in actual]!=x['mapped_layers']
                or sum(t['window'] is not None for t in actual)!=28):
            raise ValueError(f'bad logical ownership {i}')
        count=x['launch_observations']
        by_type=sorted(x['launches_per_dispatch'].items(),key=lambda t:-t[1])
        ranks.append(dict(rank=i,storage=x['storages'],common=x['shared'],
                   target_only=len(x['target_only']),pre_only=len(x['pre_only']),
                   copy_candidates=len(x['weight_copy_candidates']),
                   torch_dispatches=sum(x['dispatches'].values()),observed_launches=count,
                   if_one_node_per_launch_bytes_excluding_tiling=abi['header']+count*unit,
                   largest_dispatch_families=by_type[:20],other_launches=x['unassigned_tail']))
    return dict(abi=abi,capacities_by_aligned_tiling_bytes=capacities,
                observation='eager prefill and first T8 verification, not a BlockRT node list',ranks=ranks)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    a=p.parse_args()
    data=profile(a.run,json.loads((a.run.parent/'abi.json').read_text()))
    (a.run/'operator-budget.json').write_text(json.dumps(data,indent=2))
    for r in data['ranks']:
        print(r['rank'],r['torch_dispatches'],r['observed_launches'],r['common'],r['copy_candidates'])
