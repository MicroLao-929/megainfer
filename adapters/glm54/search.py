"""Adaptive GLM campaign. The reservation belongs to the provider, not the agent."""
import json
import hashlib
from pathlib import Path
from shlex import quote
from hybridrsi.store import atomic, get, Blocked, Exhausted
from hybridrsi.evaluation import adaptive as policy
from hybridrsi.evaluation.paired import digest,require
from hybridrsi.workspace.changes import identity
from hybridrsi.history.measurement import round_measurement
from hybridrsi.controller.campaign import InvalidProposal
from . import admission,scope


def immutable(path,doc):
    if path.exists():
        if get(path)!=doc:raise Blocked("sealed input changed: "+path.name)
    else:atomic(path,doc)
    return doc


def place(bridge,path,obj):
    data=json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()
    script="""import sys,os,hashlib
from pathlib import Path
p=Path(sys.argv[1])
p.parent.mkdir(parents=True,exist_ok=True)
buf=sys.stdin.buffer.read()
assert hashlib.sha256(buf).hexdigest()==sys.argv[2]
if not p.exists():
    tmp=p.with_suffix('.new-'+str(os.getpid()))
    with tmp.open("xb") as f:
        f.write(buf);f.flush();os.fsync(f.fileno())
    os.link(tmp,p)
    tmp.unlink()
assert p.read_bytes()==buf
"""
    sha=hashlib.sha256(data).hexdigest()
    bridge.shell("python3 -B -c "+quote(script)+" "+quote(path)+" "+sha,data)
    return sha


def contract(c,items,mode,*,pilot=False):
    current=c.state["best"]
    misses=c.state.get("search",{}).get("misses",0)
    job=dict(current=current,candidates=items,mode=mode,commission=pilot,misses=misses,
             policy=policy.policy(misses),dataset=c.state["anchor"]["dataset"],
             observe=c.config["observe_progress"],out=c.prefix+"/experiments",
             activity=c.config["campaign"],index=c.state["round"]+1,
             **{k:c.config[k] for k in ("gold","deployment","artifacts","shmem")})
    if c.config.get("fast_screen") and not pilot:
        job["quick_gate"]=dict(version=1,reject_bp=c.config.get("screen_reject_bp",0))
    return policy.freeze(job)


def submit(c,doc,d,label,minutes):
    policy.verify(doc)
    immutable(d/"contract.json",doc)
    name=c.prefix+"/contracts/"+doc["contract_id"]+".json"
    sha=place(c.bridge,name,doc)
    cmd=["bash",c.root+"/tools/glm54_rsi/adaptive.sh",c.config["deployment"],name,sha]
    immutable(d/"cost.json",dict(requested_minutes=minutes))
    from hybridrsi.scheduler.segments import group_or_parts
    from . import segments
    first=[[0,"cold",False]] if doc["commission"] else [[i,doc["mode"],False] for i in (0,1)]
    if doc.get("quick_gate"):
        return segments.run_batch(c,doc,d,label)
    job=group_or_parts(c.pool,label,minutes,cmd,keep=c.reserve,
                       segment_minutes=segments.estimate(c,first),
                       started=lambda rid:c.save("measuring",current=rid))
    if job is None:
        return segments.run_batch(c,doc,d,label)
    rid=job["id"]
    gr=c.bridge.set_path(rid)
    result=c.bridge.workspace(action="adaptive_report",contract=doc,group=gr,job=job)
    if not result["verified"]:raise Blocked("unverified lease")
    attempts={str(v["attempt"]):v for v in c.pool.attempts(rid)}
    for item in result["items"]:
        for arm in item["rows"]:
            reservation,attempt=arm["lease"].split(":")
            receipt=attempts.get(attempt)
            if (reservation!=rid or not receipt or receipt["ended_at"] is None or
                    receipt["host"]!=arm["host"]):
                raise Blocked("unconfirmed partial lease")
    if result["items"][-1]["anchor"] or doc["mode"]=="resident":
        c.bridge.workspace(action="record_anchor",contract=doc,group=gr,job=job)
    immutable(d/"validated.json",result)
    return result,job


def rebase(c,search):
    """Only exact, unique, reviewed changes survive a rebase. No fuzzy patching."""
    best=c.state["best"]
    parent=best["pins"]["."]
    candidates=search.get("deferred",[])
    for key,members in policy.deferred_groups(candidates,search.get("tried",[]),parent):
        edits=[dict(e) for x in members for e in x["patch"]["edits"]]
        sources=[e["file"] for e in edits if e["action"]!="add"]
        if any(e["action"]=="delete" for e in edits):continue
        existing=c.bridge.workspace(action="catalog",dest=best["repo"],pins=best["pins"])
        if any((e["file"] in existing)==(e["action"]=="add") for e in edits):continue
        content=c.bridge.workspace(action="read_sources",dest=best["repo"],pins=best["pins"],files=sources)
        for e in edits:e["before_sha"]=content.get(e["file"],{}).get("sha")
        why="Recheck compatible deferred edits on current incumbent"
        patch=dict(parent=parent,file=edits[0]["file"],why=why,explanation=why,
                   validation="full precision and fresh pairs",edits=edits,schema_version=2,
                   members=sorted(x["id"] for x in members))
        try:scope.review(patch,content)
        except (ValueError,SyntaxError):continue
        return dict(outer=dict(why=why,parent=parent),patch=patch,identity=identity(patch),revisit_key=key)
    return None


def request_plan(c,n,folder,search):
    proposals=[]
    frozen=get(folder/"proposals.json")
    if frozen:return frozen
    c.prepared=[]
    top=policy.policy(search["misses"])["max_candidates"]
    from hybridrsi.scheduler.pipeline import available
    catalog=get(c.home/"ready"/f"{n:05d}.json",[])
    if c.config.get("lookahead"):catalog=available(c)+catalog
    # Extra slots are consumed only from reviewed, already prepared work. Never
    # call the Agent with an active lease or wait for a full batch.
    d=folder/"slot-1"
    d.mkdir(exist_ok=True,parents=True)
    saved=get(d/"candidate.json")
    try:
        if saved is None and search.get("revisit"):
            saved=rebase(c,search)
            if saved:atomic(d/"candidate.json",saved)
        if saved is None and catalog and c.config.get("lookahead"):
            for candidate in catalog:
                if candidate["patch"]["parent"]==c.state["best"]["pins"]["."] and candidate["identity"] not in c.state["seen"]:
                    validate_proposal(c,candidate)
                    saved=immutable(d/"candidate.json",candidate)
                    break
        if saved is None:
            saved=c.create_proposal(n,d)
    except (ValueError,SyntaxError) as exc:
        raise InvalidProposal(str(exc)) from exc
    proposals.append(saved)
    if not saved.get("revisit_key"):
        for other in catalog:
            if len(proposals)>=top:break
            patch=other["patch"]
            if patch["parent"]!=c.state["best"]["pins"]["."] or identity(patch)!=other["identity"]:continue
            if other["identity"] in {q["identity"] for q in proposals}|set(c.state["seen"]):continue
            proposals.append(other)
    return immutable(folder/"proposals.json",proposals)


def validate_proposal(c,p):
    patch=p["patch"]
    a=c.state["best"]
    require(patch["schema_version"]==2 and patch["parent"]==a["pins"]["."] and
            identity(patch)==p["identity"],"proposal parent mismatch")
    files=sorted({e["file"] for e in patch["edits"] if e["action"]!="add"})
    content=c.bridge.workspace(action="read_sources",dest=a["repo"],pins=a["pins"],files=files)
    scope.review(patch,content)


def make_plan(c,n,folder,search):
    proposals=request_plan(c,n,folder,search)
    items=[]
    mode=None
    for j,p in enumerate(proposals,1):
        validate_proposal(c,p)
        d=folder/f"slot-{j}"
        d.mkdir(exist_ok=True,parents=True)
        changes={e["file"] for e in p["patch"]["edits"]}
        hot=(c.config.get("resident_validated") and changes<=set(c.config.get("hot_files",[]))
             and changes<=admission.HOT_FILES)
        selected="resident" if hot else "cold"
        if mode and selected!=mode:break
        mode=selected
        if (not c.config.get("fast_screen") and admission.estimate(items+[{}],mode=="resident",
                baseline=True,rates=search.get("rates"))>c.config.get("batch_target_minutes",160) and items):break
        if j>1 and any(scope.resolve(x)[2] for x in changes):break
        if not (d/"forecast.json").exists():c.forecast(n+j-1,d,c.state["best"])
        c.guard()
        record=c.materialize(n+j-1,p,d)
        record.update(risk=admission.risk(p["patch"]),candidate_id=p["identity"])
        require(record["source"]==p["identity"],"deployed change mismatch")
        from .simulation.advisor import freeze_candidate
        if not (d/"prediction.json").exists():
            ticket=freeze_candidate(c.home,d,record,get(d/"forecast.json")["advice"])
            c.emit("prediction_sealed",dict(ticket=ticket["ticket"],**ticket["advice"]),f"{n+j-1:05d}")
        items.append(record)
    parent=c.state["best"]
    rebuild=False
    if len(items)==1 and c.config.get("validated_builders"):
        before=parent["binding"].get("recipe")
        after=items[0]["binding"].get("recipe")
        adapters={e["file"] for e in proposals[0]["patch"]["edits"]}
        if (before and after and before!=after and set((before,after))<=set(c.config["validated_builders"])
                and adapters=={"mk/moe.py","mk/dense.py"}
                and parent["bins"]==items[0]["bins"] and parent["binding"]["variant"]==
                    items[0]["binding"]["variant"]=={"queue":"base","python":"cat"}):
            mode="resident"
            rebuild=True
    doc=contract(c,items,mode)
    if rebuild:doc=policy.freeze(dict(policy.verify(doc),rebuild=True))
    return doc


def qualification(c,n,d,trial,result):
    from .campaign import matching_queue
    old=c.state.get("qualification_proof")
    level=trial["risk"]
    needed=admission.qualify_mode(level,old,trial,result["scope"])
    if needed=="reuse":
        proof=dict(old,reused_from=old["proof"],version=trial["pins"]["."])
        immutable(d/"reuse.json",proof)
        return proof
    cfg=c.config
    command=["bash",c.root+"/tools/glm54_rsi/qualification.sh",cfg["deployment"],
             cfg["gold"],c.prefix+"/experiments",cfg["shmem"],cfg["artifacts"],
             trial["repo"],trial["bins"],c.prefix+"/book/strategy.json",trial["plan"]]
    if needed=="delta":command.append("delta-only")
    rid=c.pool.ensure(f"qualify-e{n:05d}",cfg.get("qualification_minutes",36) if needed=="full"
                      else cfg.get("delta_minutes",10),command,keep=c.reserve,only=result["rows"][0]["host"])
    c.save("qualifying",current=rid)
    task=c.pool.follow(rid)
    gr=c.bridge.set_path(rid)
    q=c.bridge.workspace(action="qualification",group=gr,gold=cfg["gold"],dest=trial["repo"],
                         bins=trial["bins"],pins=trial["pins"],scope=needed)
    for row in result["rows"]:
        if row["role"]!="candidate":continue
        require(matching_queue(q,row) and row["build"]["manifest"]==q["control"]["manifest"] and
                row["build"]["artifacts"]==q["control"]["artifacts"],"qualification drift")
        if row["mode"]=="cold":require(q["control"]==row["build"],"qualification source drift")
    immutable(d/"qualification.json",q)
    return dict(manifest=trial["binding"]["manifest"],scope=result["scope"],queue=trial["plan"],
                proof=digest(q),version=trial["pins"]["."],checks=needed,reservation=rid,
                previous=old["proof"] if needed=="delta" else None)

def flush_events(c):
    for entry in c.state.get("pending_events",[]):
        c.lifecycle.journal.append(entry["kind"], entry["data"],number=entry.get("number"),
            campaign=c.config["campaign"],identity=entry["id"])


def advance(c):
    """One atomic commit for all effective decisions in the frozen batch."""
    flush_events(c)
    c.guard()
    n=c.state["round"]+1
    folder=c.home/"batches"/f"{n:05d}"
    folder.mkdir(parents=True,exist_ok=True)
    c.save("coding",current=None)
    search=dict(c.state.get("search",dict(misses=0)))
    doc=get(folder/"contract.json")
    if not doc:doc=make_plan(c,n,folder,search)
    policy.verify(doc)
    proposals=get(folder/"proposals.json")
    from hybridrsi.scheduler.pipeline import prefetch
    require(doc["current"]==c.state["best"] and doc["misses"]==search["misses"],"stale plan")
    for j,trial in enumerate(doc["candidates"]):
        require(trial["candidate_id"]==identity(proposals[j]["patch"]),"candidate changed")
    prefetch(c,n+len(doc["candidates"]),proposals[:len(doc["candidates"])],validate_proposal)
    cost=get(folder/"cost.json")
    if cost:minutes=cost["requested_minutes"]
    elif doc.get("quick_gate"):
        from .segments import estimate
        minutes=estimate(c,[[i,doc["mode"],False] for i in (0,1)],fast=True)
    else:
        minutes=admission.estimate(doc["candidates"],doc["mode"]=="resident",
                                   baseline=True,rates=search.get("rates"))
    c.emit("batch_planned",dict(contract_sha=doc["contract_id"],mode=doc["mode"],
           requested_minutes=minutes,threshold_bp=doc["policy"]["threshold_bp"],
           candidate_count=len(doc["candidates"]),metric_scope="first_screen_estimate" if doc.get("quick_gate") else "estimated_full_group"),f"{n:05d}")
    try:
        result,job=submit(c,doc,folder,f"batch-e{n:05d}",minutes)
    except Blocked:
        rid=c.state.get("current")
        if not rid:raise
        job=c.pool.status(rid)
        if job["status"]!="failed" or job["last_exit_code"]!=1:raise
        lines=c.pool.invoke("-ReservationLogs",rid,"-Tail","500").splitlines()
        starts=[i for i,l in enumerate(lines) if l.startswith("ADAPTIVE_BEGIN ")]
        if not starts or not any(l.startswith("GLM54_PRECISION_REJECT ") for l in lines[starts[-1]+1:]):raise
        fields=lines[starts[-1]].split()
        if len(fields)!=4 or fields[2]!="B":raise
        pos=int(fields[1])-1
        if pos<0 or pos>=len(proposals) or proposals[pos]["identity"]!=fields[3]:raise
        c.emit("adaptive_fault",dict(status="precision_rejected",verified=False,
               proposal_id=fields[3],evidence_sha256=digest(lines)),f"{n:05d}")
        c.record(n,proposals[pos],dict(promote=False,reason="precision gate failed"),static_errors=0)
        return
    c.guard()
    pending=[]
    updates={}
    seen=list(c.state["seen"])
    recent=list(c.state.get("recent",[]))
    deferred=list(search.get("deferred",[]))
    tried=list(search.get("tried",[]))
    ids=[part["reservation"] for part in result.get("segments",[])] or [job["id"]]
    charges=sum(a["runtime_s"] or 0 for rid in ids for a in c.pool.attempts(rid))
    if result.get("segments"):
        minutes=sum(part["request"]["minutes"] for part in result["segments"])
    rates=dict(search.get("rates",{}))
    # One charge per lease; never attribute the full batch to each candidate.
    def event(kind,data,number):
        pending.append(dict(kind=kind,data=data,number=f"{number:05d}",
                            id=digest([doc["contract_id"],number,kind])))
    timings={row["arm_id"]:row for record in result["items"] for row in
             record["rows"]+record.get("quick",{}).get("rows",[])}
    sampled=sum((row["end_ns"]-row["start_ns"])/1e9 for row in timings.values())
    event("batch_settled",dict(contract_sha=doc["contract_id"],lease_seconds=charges,
        sampled_seconds=sampled,shared_seconds=max(0,charges-sampled),
        requested_minutes=minutes,candidate_count=len(result["items"]),segment_count=len(ids),
        allocation=("elastic_screens" if result.get("lane_count",1)>1 else
                    "same_host_segments" if result.get("segments") else "whole"),
        untested=len(doc["candidates"])-len(result["items"]),mode=doc["mode"]),n)
    for i,x in enumerate(result["items"]):
        idx=n+i
        item=doc["candidates"][i]
        proposal=proposals[i]
        patch=proposal["patch"]
        d=c.home/"rounds"/f"{idx:05d}"
        immutable(d/"candidate.json",proposal)
        immutable(d/"staged.json",item)
        v=x["verdict"]
        rows=x["rows"]
        status=v["action"]
        require(status in ("deferred","rejected","ttft_rejected","provisional"),"invalid final action")
        promote=status=="provisional"
        if x.get("anchor"):
            native=x["anchor"]["native"]
            event("native_anchor",dict(verified=True,ttft_ms=native["ttft_ms"],
                 tpot_ms=native["tpot_ms"],reused=native["lease"].split(":")[0] not in ids,
                 scope=x["scope"]),idx)
        if promote:
            require(i==len(result["items"])-1,"multiple winners")
            proof=qualification(c,idx,d,item,x)
            arms=[r["arm"] for r in rows if r["role"]=="candidate"]
            profile=c.bridge.workspace(action="summary",group=result["group"],measurements=arms,arms=len(arms))
            anchor=x["anchor"]["native"]
            updates.update(best=item,profile=profile,base_tpot=v["b"]["tpot_ms"],anchor=anchor,
                qualification_proof=proof,predicted_goal=v["b"]["tpot_ms"]<=.5*anchor["tpot_ms"])
            status="promoted"
            event("qualification_proof",dict(risk=item["risk"],checks=proof.get("checks"),
                  verified=True,source_digest=proof["proof"],reused=bool(proof.get("reused_from"))),idx)
        if status=="deferred" and not proposal.get("revisit_key"):
            deferred.append(dict(id=proposal["identity"],gain=v["gain"],patch=patch,
                parent=doc["current"]["pins"]["."],contract=doc["contract_id"],risk=item["risk"],
                evidence=digest(rows),hotspot=proposal.get("outer",{}).get("focus"),pins=item["pins"]))
        if proposal.get("revisit_key"):
            tried.append(proposal["revisit_key"])
        charged={r["arm_id"]:r for r in rows+x.get("quick",{}).get("rows",[])}
        costs=[(r["end_ns"]-r["start_ns"])/1e9 for r in charged.values()]
        if all("stage_timing" in r for r in charged.values()):
            phases={k:sum(r["stage_timing"][k] for r in charged.values())
                    for k in next(iter(charged.values()))["stage_timing"]}
            event("validation_timing",dict(**phases,arm_count=len(charged),
                checks=sum(bool(r.get("precision")) for r in charged.values()),
                reuse_count=sum(bool(r.get("reuse")) for r in charged.values()),
                request_count=sum(len(r.get("cases") or range(16)) for r in charged.values()),
                mode=doc["mode"],proposal_id=proposal["identity"],scope=v.get("scope","full")),idx)
        if doc["mode"]=="cold" and not doc.get("quick_gate"):
            rates["cold_arm"]=(rates.get("cold_arm",[])+costs)[-24:]
        rates["request"]=(rates.get("request",[])+[
            (r["tpot_ms"]*1023+r["ttft_ms"])/1000 for r in rows])[-48:]
        verdict=dict(v,contract=policy.VERSION,decision_id=digest([doc["contract_id"],idx]),
                     parent=patch["parent"],tested=item["pins"]["."],proposal=proposal["identity"],
                     status=status,eligible=True,promote=promote)
        sample=dict(rows=rows,policy=doc["policy"],anchor=x["anchor"])
        if x.get("parts"):sample["parts"]=x["parts"]
        if x.get("quick"):
            summary=x["quick"]
            immutable(d/"quick.json",summary)
            event("quick_screen",dict(gain=summary["verdict"]["gain"],request_count=4,
                   threshold_bp=summary["verdict"]["rejection_bp"],
                   checks=sum(bool(r.get("precision")) for r in summary["rows"]),
                   reused=any(bool(r.get("reuse")) for r in summary["rows"]),
                   seconds=sum((r["end_ns"]-r["start_ns"])/1e9 for r in summary["rows"]),
                   action=summary["verdict"]["action"],verified=True,
                   source_digest=digest(summary),proposal_id=proposal["identity"]),idx)
        immutable(d/"decision.json",verdict)
        immutable(d/"sample.json",sample)
        event("experiment_summary",dict(**round_measurement(verdict,sample),status=status,proposal_id=proposal["identity"],
             promoted=promote,commit=verdict["tested"],files=[e["file"] for e in patch["edits"]],
             metric_scope=v.get("scope","full"),request_count=4 if v.get("scope")=="screen" else 16,
             mode=doc["mode"],risk=item["risk"],threshold_bp=v["threshold_bp"],gains=v["gains"],
             file=patch["file"],members=patch.get("members",[]),attempt_count=job["attempts"],
             lease_seconds=sum(costs),actual_change=patch["explanation"],hypothesis=patch["why"],decision_reason=status,
             contract_sha=doc["contract_id"],seconds=sum(costs),direction_warning=v["direction_warning"],
             baseline=x["anchor"]["native"]["ttft_ms"] if x["anchor"] else None),idx)
        event("round_boundary",dict(round=idx,active=False),idx)
        seen.append(proposal["identity"])
        recent.append(dict(reason=status,gain=v["gain"],file=patch["file"],why=patch["why"]))
        previous=search.get("revisit")
        search=policy.progression(search,[verdict])
        if previous:search["revisit"]=None
    if promote:
        ids=set(patch.get("members",[]))|{proposal["identity"]}
        deferred=[x for x in deferred if x["id"] not in ids]
    search.update(deferred=deferred,tried=tried,rates=rates)
    event("search_phase",dict(misses=search["misses"],deferred_count=len(deferred),
          threshold_bp=policy.policy(search["misses"])["threshold_bp"],revisit=bool(search.get("revisit"))),idx)
    c.guard()
    c.save("ready",round=idx,search=search,last=verdict,seen=seen,recent=recent[-7:],
           static_errors=0,current=None,pending_events=pending,**updates)
    flush_events(c)


def phase_review(c):
    """At the release boundary check the accumulated gain vs the last stable tree."""
    stable=c.state.get("stable")
    best=c.state["best"]
    if not stable or best["pins"]==stable["best"]["pins"]:return
    if c.state.get("reviewed")==best["pins"]["."]:return
    before=stable["best"]
    trial=[("incumbent",before),("candidate",best)]
    label="phase-"+best["pins"]["."][:12]
    minutes=c.config.get("review_minutes",75)
    if c.pool.snapshot()["remaining"]<60*(minutes+c.config.get("final_minutes",145))+180:
        c.emit("phase_review",dict(status="insufficient_budget",verified=False))
        return
    group,rows=c.arms(label,trial+trial[::-1],minutes,keep=c.config.get("final_minutes",145)*60)
    from hybridrsi.evaluation.paired import PairedDecision
    gains=[PairedDecision().screen(u,v)["screen_gain"] for u,v in [(rows[0],rows[1]),(rows[3],rows[2])]]
    if isinstance(group,dict):
        from hybridrsi.evaluation.paired import verify_pairs
        verify_pairs(rows,group["segments"])
    else:
        require(len({(r["lease"],r["host"],r["dataset"]) for r in rows})==1,"mixed phase review")
    rollback=all(g<0 for g in gains)
    changes=dict(reviewed=best["pins"]["."])
    if rollback:
        changes.update(**stable,quarantined=c.state.get("quarantined",[])+[best["pins"]["."]],
                       predicted_goal=False,search=dict(misses=0),qualification_proof=None)
    elif all(g>0 for g in gains):
        changes["stable"]={k:c.state[k] for k in ("best","profile","anchor","base_tpot")}
    c.save("reviewed",current=None,**changes)
    c.emit("phase_review",dict(verified=True,gains=gains,status="rollback" if rollback else
        "verified" if min(gains)>0 else "uncertain",parent=before["pins"]["."],tested=best["pins"]["."]))
