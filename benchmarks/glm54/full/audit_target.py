"""Validate the selected static endpoint, separately from native reference checks."""
from pathlib import Path
import json
import sys
import statistics
from audit_receipts import check, OUTPUT_TOKENS
from audit_takeover import rows


def check_graph(info,end,run,*,rules=None,evidence=None):
    if info['slots']!=end or sum(info['ops'].values())!=info['nodes']:
        raise ValueError('invalid static graph evidence')
    if end>=82 and info['loop_pairs']!=28:
        raise ValueError('missing loop sharing proof')
    if end==106 and info['kinds']!={'full':21,'shared':57,'dual':28}:
        raise ValueError('incomplete Full/Shared/Loop2 graph')
    if end==106:
        op=info['ops']
        if 'logical_spans' in info:
            from audit_semantics import logical_counts
            op=logical_counts(op,rules,evidence=evidence,screening=True)
        native_rms=sum(v for k,v in op.items() if k.startswith('cann_EntryRms_'))
        if (run/"source/blockrt/models/glm54/entry_rms.py").exists():
            if native_rms!=4 or op.get("rms_norm",0):
                raise ValueError("all four plain RMS entry points must use the calibrated kernel")
        split=op.get("glm54_damp_norm",0)>0
        if split and (op.get("glm54_damp_norm")!=2 or op.get("glm54_damp_apply")!=2
                      or sum(n for k,n in op.items() if k.startswith("cann_DampProjection_"))!=2
                      or op.get("glm54_damp_gate",0)):
            raise ValueError("incomplete captured damping subgraph")
        if not split and op.get("glm54_damp_gate")!=2:
            raise ValueError("missing original damping operators")
        must=dict(mask_embedding=1,gather_v2=1,glm54_mrope=1,
                  glm54_index_split=21,glm54_rotate_store=21,glm54_pack_query=106,
                  kv_quant_sparse_flash_attention=78,glm54_qsfa_stats=56,glm54_merge_banks=28,
                  glm54_router_fp32=103,glm54_dispatch_fp4=103,glm54_combine=103,
                  glm54_shared_add=103,glm54_local_routes=103,glm54_restore_routes=103,
                  all_reduce_publish=316,all_reduce_consume=316,glm54_add_norm_bias=209)
        for name,n in must.items():
            if op.get(name)!=n:
                raise ValueError(f'{name} coverage {op.get(name)} != {n}')
        for name,n in [('MlaPrologV3',106),('LightningIndexer',21),('MatMulV3',103),
                       ('TransposeBatchMatMul',106),('GroupedMatmulSwigluQuantV2',103),('GroupedMatmul',103)]:
            if sum(v for k,v in op.items() if k.startswith('cann_'+name+'_'))!=n:
                raise ValueError(f'missing child {name}')
        # Older diagnostic runs used a different local K projector.
        if (run/'source/blockrt/models/glm54/k_projection.py').exists():
            if sum(v for k,v in op.items() if k.startswith('cann_IndexK_'))!=21:
                raise ValueError('incomplete split-K index projection coverage')
        if 'logical_spans' not in info and info['nodes']!=(3267 if split else 3263):
            raise ValueError('unexpected Target node count')


def audit(run,base,end,count,tokens):
    if not (run/'complete').exists():
        raise RuntimeError('missing launcher completion')
    result=check(run,base,count,tokens)
    totals=[]
    last=0
    for rank in range(8):
        records=rows(run/f'rank-{rank}.jsonl')
        info=json.loads((run/f'target-{rank}.json').read_text())
        check_graph(info,end,run)
        if end==106:
            addr=run/f'weight-audit-{rank}'
            checks=json.loads((addr/'steps.json').read_text())
            if len(checks)!=count or any(c['extra'] or c['unused'] or c['views']!=c['native_views']
                                         or c['storages']!=info['bindings']['storages'] for c in checks):
                raise ValueError('a parameter is missing or uses a different physical allocation')
        seen=0
        samples=[]
        for row in records:
            if row['target_end']!=end or len(row['submissions'])!=len(row['rounds']):
                raise ValueError('wrong stage or missing session')
            for current,ms in row['submissions']:
                seen+=1
                if current!=seen or ms<=0:
                    raise ValueError('bad session replay sequence')
                samples.append(ms)
        if rank and seen!=last:
            raise ValueError('rank count mismatch')
        if end==106 and checks[-1]['replays']!=seen:
            raise ValueError('missing final weight readback')
        totals.append(dict(rank=rank,nodes=info['nodes'],views=info['bindings']['names'],
                        storages=info['bindings']['storages'],peak=info['first_replay']['peak'],
                        median_replay_ms=statistics.median(samples)))
        last=seen
    result.update(end=end,full_target=end==106,acceptance=(end,count,tokens)==(106,16,OUTPUT_TOKENS),
                  session_replays_per_rank=last,rank_metrics=totals)
    return result


if __name__=='__main__':
    root=Path(sys.argv[1])
    res=audit(root,Path(sys.argv[2]),*map(int,sys.argv[3:6]))
    (root/'target-audit.json').write_text(json.dumps(res,indent=2))
    print('AUDITED_TARGET',res['end'],res['exact_tokens'],res['session_replays_per_rank'])
