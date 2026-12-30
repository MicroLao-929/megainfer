"""GLM work units for the HybridRSI single-host scheduler."""
from pathlib import Path
from statistics import mean
from math import ceil

from hybridrsi.evaluation import adaptive
from hybridrsi.evaluation.paired import digest, require
from hybridrsi.scheduler.segments import Series
from hybridrsi.store import get
from . import admission


def estimate(c, steps, *, fast=False, required=None, search=False):
    """Bound each independent reservation, including any repeated model load."""
    rates=c.state.get("search",{}).get("rates",{})
    def cost(key,default):
        values=sorted(rates.get(key,[]))
        return max(default,values[ceil(.8*len(values))-1]) if values else default
    if fast or search:
        required=required or {}
        hot=any(m=="resident" for _,m,_ in steps)
        native=sum(n for _,_,n in steps)
        slots=[slot for slot,_,n in steps if not n]
        launches=int(bool(slots)) if hot else len(slots)
        precision=sum(str(k) not in required for k in set(slots))
        requests=(5 if fast else 17)*len(slots)+16*precision
        if hot:requests+=2*len(slots)
        seconds=launches*cost("startup",285)+len(slots)*cost("client",58)
        seconds+=cost("request",23)*requests+native*cost("native",920)+cost("cleanup",100)
        if hot:seconds+=cost("switch",35)*len(slots)
        return ceil(seconds/60)
    cold=sum(cost("native",920) if n else cost("cold_arm",1010)
             for _,mode,n in steps if mode=="cold")
    hot=[i for i,mode,_ in steps if mode=="resident"]
    setup=cost("startup",280) if hot else 0
    # All timed requests and warmups, first-use full precision and quick checks.
    calls=17*len(hot)+16*len(set(hot))+2*len(hot)
    return ceil((cold+setup+calls*cost("request",23)+
                 len(hot)*cost("switch",35)+cost("cleanup",100))/60)


class Measurements:
    def __init__(self,c,spec,folder,label,keep):
        self.c,self.spec,self.keep=c,spec,keep
        self.folder=Path(folder)/"segments"
        self.series=Series(c.pool,label,self.folder,spec["contract_id"])
        self.jobs=[]
        self.last=None

    def part(self,name,steps,*,candidate=1,final=False,screen=False,prepare=False,lane=None,on_running=None):
        from .search import immutable,place
        c,spec=self.c,self.spec
        if screen:
            from benchmarks.glm54.full.official import SCREEN
            spec=adaptive.freeze(dict(adaptive.verify(spec),screen=list(SCREEN)))
        path=self.folder/(name+".input.json")
        original=get(path)
        part=dict(name=name,candidate=candidate,contract=spec,steps=steps,final=final,
                  environment=digest(self.series.environment) if self.series.environment else None)
        quick=spec.get("quick_gate")
        if quick and not final and not any(x[2] for x in steps):
            if original:
                part["required_proofs"]=original["required_proofs"]
            elif self.series.environment:
                part["required_proofs"]=c.bridge.workspace(action="wire_references",contract=spec,
                    environment=self.series.environment,slots=sorted(set(x[0] for x in steps)))
            else:part["required_proofs"]={}
        immutable(path,part)
        file=c.prefix+"/contracts/"+digest(part)+".json"
        argv=["bash",c.root+"/tools/glm54_rsi/adaptive.sh",c.config["deployment"],
              file,place(c.bridge,file,part)]
        def started(rid):
            c.save("measuring",current=rid)
        def replay(job):
            group=c.bridge.set_path(job["id"])
            self.last=dict(part=part,group=group,job=job)
            self.jobs.append(job)
            return c.bridge.workspace(action="segment_report",**self.last)
        minutes=estimate(c,steps,fast=screen,required=part.get("required_proofs"),search=bool(quick))
        if prepare:return minutes,argv
        result=self.series.run(name,minutes,argv,keep=self.keep,started=started,replay=replay,
                               lane=lane,on_running=on_running)
        require([r["role"] for r in result["rows"]]==[
            "native" if n else "candidate" if i else "incumbent" for i,_,n in steps],
            "incorrect measurement order")
        return result["rows"]

    def finish(self):
        from .search import immutable
        immutable(self.folder/"receipts.json",self.series.groups)
        return dict(segments=self.series.groups,environment=self.series.environment,
                    verified=True,group=self.spec["out"])

    def anchor(self,index,rows,verdict):
        from .search import immutable
        spec=self.spec
        scope=self.series.environment
        marker=self.folder/"reference.json"
        # Persist the cache decision. A freshly populated cache must not replace
        # the native segment used by the same group during controller recovery.
        choice=get(marker)
        if not choice:
            cached=None
            if not spec["commission"]:
                cached=self.c.bridge.workspace(action="cached_native",contract=spec,
                                               environment=scope,baseline=rows[0])
                if cached and abs(verdict["b"]["ttft_ms"]/cached["native"]["ttft_ms"]-1.1)<=.02:
                    cached=None
            choice=immutable(marker,dict(reuse=cached or None,slot=index))
        require(choice["slot"]==index,"native decision changed")
        if choice["reuse"]:
            current=self.c.bridge.workspace(action="cached_native",contract=spec,
                                            environment=scope,baseline=rows[0])
            require(choice["reuse"]==current,"native cache changed")
            return current
        n,=self.part("native",[[0,"cold",True]],candidate=index)
        return dict(scope=digest(scope),native=n,timing_sha=n["timing_sha"],
                    reference=rows[0]["fingerprint"],a_ttft=rows[0]["ttft_ms"])


def prepare_screens(c,spec,folder,label,primary):
    """Stage at most two independent first pairs. All followups stay host-bound."""
    from hybridrsi.scheduler.pipeline import should_expand
    from .search import immutable
    mode=spec["mode"]
    count=len(spec["candidates"])
    frozen=primary.folder/"layout.json"
    layout=get(frozen)
    def steps(i):return [[0,mode,False],[i,mode,False]]
    bundle=sum((steps(i) for i in range(1,count+1)),[])
    if not layout:
        cost=estimate(c,bundle,fast=True)
        if (mode=="resident" and cost<=c.config.get("screen_bundle_minutes",60)
                and c.pool.admissible(label+"-bundle",cost) is True):
            choice="bundle"
        elif (c.config.get("elastic_screens") and
              c.pool.snapshot(False)["remaining"]>c.reserve+2*estimate(c,steps(1),fast=True)*60+420):
            choice="elastic"
        else:choice="independent"
        layout=immutable(frozen,dict(mode=choice,contract=spec["contract_id"]))
    require(layout["contract"]==spec["contract_id"],"different parent batch")
    if layout["mode"]=="bundle":
        all_rows=primary.part("bundle",bundle,screen=True)
        return {i:(primary,all_rows[2*i-2:2*i],primary.series.groups[-1]) for i in range(1,count+1)}
    if layout["mode"]!="elastic":return {}
    second=Measurements(c,spec,Path(folder)/"secondary",label,c.reserve)
    task=label+"-c2-screen"
    receipt=c.home/"intents"/(task+".json")
    minutes,argv=second.part("c2-screen",steps(2),candidate=2,screen=True,prepare=True)
    first=estimate(c,steps(1),fast=True)
    group=spec["contract_id"]
    once=False

    def expand(job,budget):
        nonlocal once
        if once or receipt.exists():return
        once=True
        c.guard()
        if not job.get("assigned_host") or not job.get("started_at"):return
        import time
        remaining=max(0,first*60-(time.time()-job["started_at"]))
        # Waiting on the first device or no independent capacity cannot save time.
        if not should_expand(remaining,minutes*60,c.config.get("parallel_wait_s",60),
                             c.config.get("parallel_setup_s",120),budget["remaining"],c.reserve+360):return
        host=job["assigned_host"]
        if c.pool.admissible(task,minutes,exclude=host) is not True:return
        lane=dict(group=group,side=2,primary=job["id"],host=host)
        from hybridrsi.store import Blocked, Exhausted
        try:
            rid=c.pool.ensure(task,minutes,argv,keep=c.reserve,lane=lane)
        except (Blocked,Exhausted):
            if receipt.exists():raise
            return
        c.emit("parallel_screen",dict(parent=spec["current"]["pins"]["."],
              contract_sha=group,reservation_id=rid,active_reservations=2,requested_minutes=minutes))
    try:
        rows=primary.part("c1-screen",steps(1),screen=True,
                          lane=dict(group=group,side=1),on_running=expand)
    except Exception:
        # Do not orphan a second screen if an independent primary fails.
        secondary=get(receipt)
        if secondary and secondary.get("reservation"):
            rid=secondary["reservation"]
            job=c.pool.status(rid)
            if job["status"]=="queued" and job.get("attempts")==0:
                rev=c.pool.waiting_revision(rid,secondary["submission"])
                if rev is not None:
                    c.pool.withdraw_waiting(rid,secondary["submission"],0,rev,
                                            "drain-"+digest([rid,rev])[:30])
                job=c.pool.status(rid)
            if job["status"] in ("queued","running","admitted","cancel_requested","cancelling"):
                c.pool.follow(rid)
        raise
    results={1:(primary,rows,primary.series.groups[-1])}
    if receipt.exists():
        lane=get(receipt)["request"]["lane"]
        require(lane["group"]==group and lane["side"]==2,"different secondary")
        peer=second.part("c2-screen",steps(2),candidate=2,screen=True,lane=lane)
        results[2]=(second,peer,second.series.groups[-1])
    return results


def run_batch(c,spec,folder,label):
    from .search import immutable
    run=Measurements(c,spec,folder,label,c.reserve)
    mode=spec["mode"]
    pilot=spec["commission"]
    initial=[]
    items=[]
    primary=run
    screens={}
    if spec.get("quick_gate") and len(spec["candidates"])>1:
        screens=prepare_screens(c,spec,folder,label,primary)
    runs=[primary]
    if 2 in screens and screens[2][0] is not primary:runs.append(screens[2][0])
    if pilot:
        for slot in (0,1):
            initial.extend(run.part("cold-"+str(slot),[[slot,"cold",False]]))
    for index,_ in enumerate(spec["candidates"],1):
        rows=[]
        proofs=[]
        summary=None
        run=primary
        if spec.get("quick_gate"):
            if index in screens:
                run,small,receipt=screens[index]
            else:
                if index==2 and (Path(folder)/"secondary"/"segments"/"c2-screen.input.json").exists():
                    run=Measurements(c,spec,Path(folder)/"secondary",label,c.reserve)
                    runs.append(run)
                small=run.part(f"c{index}-screen",[[0,mode,False],[index,mode,False]],candidate=index,screen=True)
                receipt=run.series.groups[-1]
            guard=spec["quick_gate"]["reject_bp"]
            initial_result=adaptive.screen(small,spec["policy"],guard)
            summary=dict(rows=small,verdict=initial_result,receipt=receipt)
            immutable(run.folder/f"screen-{index}.json",summary)
            if initial_result["action"]=="rejected":
                items.append(dict(slot=index,rows=small,verdict=initial_result,
                                  scope=digest(run.series.environment),anchor=None,quick=summary))
                continue
        for number,order in enumerate(["ABBA"] if pilot else spec["policy"]["orders"],1):
            steps=[[0 if member=="A" else index,mode,False] for member in order]
            rows.extend(run.part(f"c{index}-p{number}",steps,candidate=index))
            proofs.append(run.series.groups[-1])
            verdict=adaptive.judge(rows,spec["policy"],diagnostic=pilot,parts=None if pilot else proofs)
            if verdict["action"] not in adaptive.ACTIVE:break
        if pilot:
            for cold,pair in zip(initial,([rows[0],rows[3]],[rows[1],rows[2]]),strict=True):
                require(all(r["fingerprint"]==cold["fingerprint"] and r["queues"]==cold["queues"]
                            for r in pair),"resident queue or source mismatch")
                require(all(abs(mean(r[k] for r in pair)/cold[k]-1)<=.10
                            for k in ("tpot_ms","ttft_ms")),"cold/warm drift requires review")
        anchor=None
        if pilot or verdict["action"]=="pass":
            anchor=run.anchor(index,rows,verdict)
            passed=admission.ttft_pass(verdict["b"],anchor["native"])
            verdict.update(action="commission" if pilot else "provisional" if passed else "ttft_rejected")
        item=dict(slot=index,rows=rows,verdict=verdict,scope=digest(run.series.environment),anchor=anchor)
        if not pilot:item["parts"]=proofs
        if summary:item["quick"]=summary
        items.append(item)
        if anchor:
            if run.last["part"]["name"]=="native":
                c.bridge.workspace(action="segment_anchor",item=item,**run.last)
            break
    result=dict(primary.finish(),items=items,calibration=initial)
    if len(runs)>1:
        result["segments"]=[q for runner in runs for q in runner.finish()["segments"]]
        result["lane_count"]=2 if 2 in screens else 1
    if screens:
        result["superseded_screens"]=[dict(index=i,proof=receipt,rows=rows)
            for i,(_,rows,receipt) in screens.items() if i>len(items)]
    immutable(Path(folder)/"validated.json",result)
    return result,run.jobs[-1]


def review(c,label,arms,keep,folder):
    """A phase review or final certification can split only between complete pairs."""
    from .search import contract
    final=arms[0][0]=="native"
    a,b=arms[0][1],arms[1][1]
    item=dict(b,source=b["pins"]["."])
    spec=adaptive.verify(contract(c,[item],"cold"))
    spec.pop("quick_gate",None)
    spec=adaptive.freeze(dict(spec,current=a))
    run=Measurements(c,spec,folder,label,keep)
    rows=[]
    for i in range(0,len(arms),2):
        steps=[[int(role=="candidate"),"cold",role=="native"] for role,_ in arms[i:i+2]]
        rows.extend(run.part(f"p{i//2+1}",steps,final=final))
    return run.finish(),rows
