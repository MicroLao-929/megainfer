"""Map trusted measurements to the independent CPU tool. Unknown input is a normal result."""
import json
import os
from pathlib import Path
import subprocess
import sys
from statistics import mean

from hybridrsi.evaluation.paired import digest
from hybridrsi.evolution.advice import gate, rank
from hybridrsi.store import get


def context(best,profile,home,n,tool):
    scope=digest(dict(parent=best["pins"],model="glm54",tp=8,ep=8,dp=1,mtp=7,
                      input=profile.get("output_identity"),environment=get(home/"configuration.json",{}).get("reference_digest")))
    result=dict(mode="advisory",scope=scope,source="observed",predicted_delta_us=None,
                worker_ms_per_token=profile.get("worker_tpot_ms"),sync_replay_ms_per_token=profile.get("replay_ms_per_token"),
                hypothesis="Inspect exposed FIFO waits, redundant host synchronizations, fused producers and expert tail imbalance.",
                missing=["physical queues","per-tile service time","rank dependency evidence"])
    evidence=get(home/"simulation"/(scope+".json"))
    if not evidence:
        # A one-shot diagnostic is advisory. Keep holdout gates and ranking separate.
        sample=profile.get("diagnostic_replay",{})
        if (sample.get("parent")==best["pins"] and sample.get("verified") and
                sample.get("plan")==best.get("plan","base") and sample.get("rank_count")==8
                and sample.get("sensitivity") and sample.get("trace_digest")):
            result.update(source="isolated device replay",trace_digest=sample["trace_digest"],
                missing=["cross-rank wait model","independent validation of candidate ranking"],
                sensitivity=sample["sensitivity"][:12],reduction=sample["reduction"],
                hypothesis="Inspect critical-path families for overlap or fusion. Savings are model sensitivity only, never service TPOT.")
        return result
    try:
        if (evidence["scope"]!=scope or not evidence["verified"] or
                sorted(x["rank"] for x in evidence["ranks"])!=list(range(8))):
            raise ValueError("invalid hardware scope")
        traces=[]
        for record in evidence["ranks"]:
            if not record["clock_mhz"]>0 or not record["queue_receipt"]:
                raise ValueError("incomplete clock/queue")
            plan=record["physical"]
            if len(plan["queue_offsets"])!=97:
                raise ValueError("A5 layout mismatch")
            env={k:v for k,v in os.environ.items() if k in ("PATH","SYSTEMROOT","TEMP","TMP")}
            cp=subprocess.run([sys.executable,"-B","-m","mk_sim"],cwd=tool,env=env,
                 input=json.dumps(plan),capture_output=True,text=True,check=True,timeout=30)
            traces.append(json.loads(cp.stdout))
        result["missing"]=[]
        result["trace_digest"]=digest(evidence)
        result["simulator"]=best["pins"]["3rdparty/megakernel"]
        result["slowest_us"]=max(x["makespan_us"] for x in traces)
        result["sensitivity"]=sorted((dict(family=family,saved_us=result["slowest_us"]-
            max(x["makespan_us"]-next((r["saved_us"] for r in x["sensitivity"] if r["family"]==family),0)
                for x in traces)) for family in {r["family"] for x in traces for r in x["sensitivity"]}),
            key=lambda r:-r["saved_us"])[:12]
        permission=gate(get(home/"simulation"/"holdout.json",[]),scope)
        result.update(permission)
        result["suggested_order"]=rank(evidence["hotspots"],[r["family"] for r in result["sensitivity"]],permission,n)
    except (FileNotFoundError,ValueError,KeyError,TypeError,OSError,subprocess.SubprocessError):
        result["mode"]="advisory"
        result["missing"]=["incompatible or unavailable physical data"]
    return result


def freeze_candidate(home,folder,trial,advice):
    from hybridrsi.evolution.advice import seal
    # Measure one change, on this exact physical plan, or explicitly abstain.
    source=trial["source"]
    scope=advice["scope"]
    plan=get(home/"simulation"/(source+".plans.json"))
    prediction=dict(mode=advice["mode"],predicted_delta_us=None,reason="paired physical plans missing")
    if plan and plan.get("scope")==scope and plan.get("pins")==trial["pins"]:
        if (plan.get("verified") and plan.get("changes")==1 and
                sorted(r["rank"] for r in plan["ranks"])==list(range(8))):
            import math
            costs={}
            path=Path(__file__).resolve().parents[3]/"3rdparty/megakernel/tools/mk-sim"
            for mode in ("base","candidate"):
                values=[]
                for row in plan["ranks"]:
                    physical=row[mode]
                    if len(physical["queue_offsets"])!=97:
                        raise ValueError("plan/target mismatch")
                    output=subprocess.run([sys.executable,"-B","-m","mk_sim"],cwd=path,
                        input=json.dumps(physical),capture_output=True,text=True,timeout=30,check=True)
                    values.append(json.loads(output.stdout)["makespan_us"])
                costs[mode]=max(values)
            prediction.update(reason="offline matched physical schedule",source_digest=digest(plan),
                    predicted_delta_us=costs["candidate"]-costs["base"])
    return seal(folder/"prediction.json",scope,source,prediction,advice.get("suggested_order",[]))


def feedback(folder,rows,record):
    from hybridrsi.evolution.advice import settle
    ticket=get(folder/"prediction.json")
    if not ticket or not rows:
        return dict(status="missing")
    if not record or ticket["advice"].get("predicted_delta_us") is None:
        return dict(status="unverified",reason="no device-only trace pair; service TPOT is not graph time")
    if (record.get("arms")!=[r["arm"] for r in rows] or not all(r.get("verified") for r in rows)
            or record.get("leases")!=[r["lease"] for r in rows] or
            record.get("trace_sha")!=ticket["advice"].get("source_digest")):
        return dict(status="incomparable")
    return settle(ticket,record)
