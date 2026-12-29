"""Summarize physical bindings and operator observations from an eight-rank run.

Counts are host dispatch observations, never a BlockRT node count or an
attestation that a device kernel does not copy weights to private workspace.
"""
import argparse
from collections import Counter
from itertools import groupby
import json
from pathlib import Path
import re


def read(p):
    return json.loads(p.read_text())


def summarize(folder):
    weights = read(folder / 'storage.json')
    pre = read(folder / 'pre.json')
    target = read(folder / 'target.json')
    launches = read(folder / 'launches.json')
    if not weights or not pre['ops'] or not target['ops'] or not launches:
        raise ValueError(f"incomplete inventory {folder}")
    a, b = set(pre['touched']), set(target['touched'])
    if not (a and b and a | b <= weights.keys()):
        raise ValueError("no touches or unknown physical address")
    order = [i for i,_ in groupby(row[0] for row in target['ops']) if i >= 0]
    # core.layers holds 106 logical modules. Its second pass borrows the
    # first pass parameters, without duplicating checkpoint layers.
    expected = list(range(106))
    physical = list(range(54)) + list(range(26,78))
    dispatches, launches_per_op, views = Counter(), Counter(), Counter()
    offset = 0
    candidates = []
    sections = Counter()
    for layer, op, watched, ins, outs, end in target['ops']:
        if not offset <= end <= len(launches):
            raise ValueError(f"inconsistent launch sequence {op} {offset}..{end}")
        dispatches[op] += 1
        launches_per_op[op] += end - offset
        sections[str(layer)] += end - offset
        offset = end
        for slot, addr, delta in watched:
            w = weights[str(addr)]
            if not 0 <= delta < w['bytes']:
                raise ValueError('external pointer out of range')
            name = re.sub(r'\.layers\.\d+\.', '.layers.*.', min(w['views']))
            views[op, name, slot, str(ins[slot]), delta] += 1
            if any(k in op for k in ['contiguous', 'clone', 'copy_', '_to_copy', 'format_cast', 'transpose_copy', 'permute_copy']):
                candidates.append([layer,op,slot,name])
    def group(addrs):
        return dict(count=len(addrs), bytes=sum(weights[x]['bytes'] for x in addrs))
    return dict(storages=group(weights), pre=group(a), target=group(b), shared=group(a & b),
                target_only=[sorted(weights[x]['views']) for x in sorted(b-a)],
                pre_only=[sorted(weights[x]['views']) for x in sorted(a-b)],
                layer_order=order, mapped_layers=[physical[i] for i in order], expected_layer_order=order==expected, launch_observations=len(launches),
                unassigned_tail=len(launches)-offset, dispatches=dict(dispatches.most_common()),
                launches_per_dispatch=dict(launches_per_op.most_common()), launches_per_layer=sections,
                observed_kernels=Counter(x[0] for x in launches),
                task_kinds=Counter(x[1] for x in launches), weight_copy_candidates=candidates,
                weight_uses=[[*k,n] for k,n in views.most_common()])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    args=p.parse_args()
    ranks=[]
    for i in range(8):
        row=summarize(args.run/f'inventory-{i}')
        ranks.append(row)
        print(i, row['shared'], 'target only', len(row['target_only']),
              'calls',len(row['layer_order']), 'launch observations',row['launch_observations'],
              'copy candidates',len(row['weight_copy_candidates']))
    (args.run/'census.json').write_text(json.dumps(ranks, indent=1))
    if any(not r['expected_layer_order'] or r['target_only'] or r['weight_copy_candidates'] for r in ranks):
        raise SystemExit("review required: see per-rank census.json")


if __name__ == '__main__':
    main()
