"""Independent proof of actual graph switching, not an evaluation shortcut."""
from pathlib import Path
import json
import re
import sys
if not (Path(__file__).parent/"compare.py").is_file():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from compare import validate_rounds
from workload import check_reference


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def evaluate(run,base):
    check_reference(base)
    gold=json.loads((base/'c1.json').read_text())
    prompts=json.loads((run/'inputs.json').read_text())
    require((run/'complete').exists(),"no launcher completion")
    strategies=json.loads((run/"strategy.json").read_text()) if (run/"strategy.json").exists() else []
    summary=[]
    leader=None
    for r in range(8):
        records=[json.loads(l) for l in (run/f'hot-{r}.jsonl').read_text().splitlines()]
        rows=[v for v in records if v["kind"]=="validated"]
        require(len(rows)==16+len(strategies) and records[-1]['kind']=='closed' and
                len([v for v in records if v["kind"]=='veto'])==1,'veto or run incomplete')
        require(len({tuple(v['resident']) for v in rows})==1 and len({v['result']['weight_id'] for v in rows})==1,
                'resident state or physical bindings changed')
        evidence=[(v['epoch'],v['ticket'],v['result']['rounds']) for v in rows]
        if leader is None:
            leader=evidence
        require(leader==evidence,"ranks disagree")
        log=(run/f'rank-{r}.log').read_text(errors='replace')
        queues=re.findall(r'GLM_QUEUE (\d+) (base|stagger) ([a-f0-9]+) (\d+)',log)
        upload=re.findall(r'GLM_UPLOADED ([a-f0-9]+) (\d+)',log)
        retired=re.findall(r'GLM_RETIRED (\d+) (\d+)',log)
        if rows[0].get("transaction"):
            for index,row in enumerate(rows,1):
                txn=row["transaction"]
                require(txn["generation"]==index and txn["ticket"]==row["ticket"]
                        and txn["phase"]=="committed"
                        and txn["actual"]==("rebuild" if row["compiled"] else "keep")
                        and row["free_before"]>0, "invalid transaction receipt")
        built=[v for v in rows if v['compiled']]
        gids=[v['graph_id'] for v in built]
        require(len(gids)>=13 and len(set(gids))==len(gids),'missing session recreation')
        require([int(t[0]) for t in queues]==gids and [int(t[0]) for t in retired]==gids,'queue or retirement')
        require(all(int(t[1])==0 for t in retired) and len(upload)==len(queues),'stale graph')
        receipts={int(q[0]):(q[1],q[2],u[0]) for q,u in zip(queues,upload,strict=True)}
        queue=lambda j:receipts[rows[j]["graph_id"]]
        require(queue(0)==queue(8)==queue(9) and queue(7)[0]=="stagger" and
                queue(7)[1]!=queue(0)[1] and queue(7)[2]!=queue(0)[2],'ineffective queue plan')
        require(rows[0]['graph_id']==rows[1]['graph_id']==rows[2]['graph_id'] and
                rows[1]['policy']=='compose_stack' and rows[2]['policy']=='compose_cat','strategy')
        require(rows[3]['device_obj']!=rows[0]['device_obj'] and
                rows[3]['result']['types'].get('glm54_shared_add_b')==103,'device implementation')
        require(rows[5]['graph_digest']!=rows[0]['graph_digest'],'topology')
        steps=json.loads((run/f'weight-audit-{r}/steps.json').read_text())
        for i,(row,step) in enumerate(zip(rows,steps,strict=True)):
            q=row["result"]
            require(row['epoch']==i+1 and q['rank']==r and q['target_end']==106 and
                    q['token_ids']==gold[q['index']]['ids'], 'rank, epoch or precision')
            validate_rounds(q,len(prompts[q['index']]),1024,7)
            first=row['replays']-len(q['rounds'])+1
            require([n for n,_ in q['submissions']]==list(range(first,row['replays']+1)),'non-single run')
            require(not step['extra'] and not step['unused'] and step['views']==step['native_views'],'weights')
        memory=[t['result']['memory'] for t in rows]
        require(memory[-1]['binaries']==memory[2]['binaries'],'unbounded CANN cache')
        require(max(x['allocated'] for x in memory[-4:]) <= max(x['allocated'] for x in memory[:4])+(128<<20),
                'allocator high water drift')
        for trial,strategy in zip(rows[16:],strategies,strict=True):
            require(trial["strategy"]==strategy and trial["compiled"]==(strategy["action"]=="rebuild"),"wrong strategy")
        summary.append(dict(rank=r,versions=len(rows),builds=len(built),retired=len(retired),
                            peak=max(x['peak'] for x in memory),reserved=[x['reserved'] for x in memory],
                            timings_s=[x['trial_s'] for x in rows]))
    result=dict(hot=True,formal_promotion=False,ranks=summary)
    if strategies:
        observed={k:[] for k in ("rebuild","keep")}
        for j,policy in enumerate(strategies):
            observed[policy["action"]].append(max(rank["timings_s"][16+j] for rank in summary))
        result.update(strategy_observations=observed,strategies=strategies)
    return result


if __name__=='__main__':
    run=Path(sys.argv[1])
    result=evaluate(run,Path(sys.argv[2]))
    (run/'hot-audit.json').write_text(json.dumps(result,indent=2))
    print('HOT_AUDITED',result['ranks'][0]['builds'])
