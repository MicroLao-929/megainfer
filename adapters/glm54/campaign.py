"""Independent GLM54 Mode A controller. CPU-only except for pool client calls."""
from __future__ import annotations

import argparse
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import statistics
import sys
import time
import re
import traceback

from tools.glm54_rsi.budget import Blocked, Exhausted, Pool, atomic, event, exclusive, get
from tools.glm54_rsi.bridge import Bridge
from adapters.glm54.prompts import call
from tools.glm54_rsi.workspace import MK_REPO
from hybridrsi.controller.campaign import CampaignLoop
from hybridrsi.controller.lifecycle import Lifecycle
from hybridrsi.agents.roles import propose_changes
from adapters.glm54 import scope
from hybridrsi.evaluation.paired import decide, digest, noise_bound, strategy_trial
from hybridrsi.glm54_policy_host import shadow
from hybridrsi import glm54_policy


def rejected_trial(job, role, root, output):
    """An explicit loss is not an infrastructure failure. Never promote a failed arm."""
    if job.get("status")!="failed" or job.get("last_exit_code")!=1:
        return None
    lines=output.splitlines()
    launches=[(i,l) for i,l in enumerate(lines) if l.startswith("ARM ")]
    if not launches:return None
    index,arm=launches[-1]
    fields=arm.split()
    if len(fields)!=5 or fields[:2]!=["ARM","stream"] or fields[2]!=root or role!="candidate":
        return None
    for l in reversed(lines[index+1:]):
        if "ValueError: glm54_shared_add coverage" in l:
            return "rejected by frozen 103x shared_add coverage; preserve the exact operator name"
        if l.startswith("GLM54_PRECISION_REJECT ") or "ValueError: stream precision rejected" in l:
            return "rejected by the independent 16 x 1024 token-ID gate"
    return None


def matching_queue(qualified,row):
    def vector(record):
        queue=record["queues"]
        if [x["rank"] for x in queue]!=list(range(8)) or any(x["plan"]!=record["plan"] for x in queue):
            raise ValueError("incomplete rank receipts")
        return [(x["queue"],x["upload"],x["tiles"]) for x in queue]
    if qualified["plan"]!=row["plan"] or vector(qualified)!=vector(row):
        return False
    dispatch=qualified.get("dispatch",[])
    if any(q.get("fused_sites") for q in row["queues"]) or dispatch:
        return len(dispatch)==8 and all(d["rank"]==q["rank"] and d["topology"]==q.get("topology")
                and d["fused_hits"]==q.get("fused_sites") and len(d["fused_hits"])==103
                for d,q in zip(dispatch,row["queues"],strict=True))
    return True


class Campaign(CampaignLoop):
    def __init__(self,home):
        self.home=Path(home).resolve()
        self.config=get(self.home/'configuration.json')
        settings=dict(self.config)
        deployed=os.environ.get("MEGAINFER_POOL_CLIENT")
        if deployed:
            settings.update(pool=deployed)
        self.pool=Pool(self.home,settings)
        from adapters.glm54.progress import ProgressReader
        self.pool.progress=ProgressReader(self)
        self.bridge=Bridge(self.config)
        self.stage_file=self.home/'state.json'
        self.log=self.home/'history.jsonl'
        self.runtime=self.pool.runtime
        self.state=self.runtime.load("state",dict(stage="preflight",round=0,rejections=0,seen=[]))
        self.root=self.config["checkout"]
        self.prefix=self.config["run"]
        self.c0=self.prefix+"/checkpoints/C0"
        self.reserve=self.config.get("final_reserve",8*3600)

    def arms(self,label,arms,minutes,*,keep=0):
        cmd=["bash",self.root+"/benchmarks/glm54/full/arms.sh",self.config["deployment"],
            self.config["gold"],self.prefix+"/experiments",self.config["shmem"],self.config['artifacts']]
        for role,w in arms:
            plan="base" if role=="native" else w.get("plan","base")
            if plan not in ("base","stagger"):
                raise Blocked("unknown schedule")
            cmd.extend(["native" if role=="native" else "stream",w["repo"],w["bins"],
                        plan+("+on" if self.config.get("observe_progress",False) else "")])
        split=self.config.get("validation_contract")=="adaptive-v1" and label.startswith(("phase-","final-"))
        try:
            if split:
                from .segments import estimate,review
                from hybridrsi.scheduler.segments import group_or_parts
                segment=[[int(role=="candidate"),"cold",role=="native"] for role,_ in arms[:2]]
                task=group_or_parts(self.pool,label,minutes,cmd,segment_minutes=estimate(self,segment),
                    keep=keep,started=lambda r:self.save("measuring",current=r))
                if task is None:
                    return review(self,label,arms,keep,self.home/"samples"/label)
                rid=task["id"]
            else:
                rid=self.pool.ensure(label,minutes,cmd,keep=keep)
                self.save("measuring",current=rid)
                task=self.pool.follow(rid)
        except Blocked:
            if not label.startswith("screen-e"):raise
            job=next(x for x in self.pool.snapshot()["jobs"] if x["id"]==rid)
            if job["status"]!="failed":raise
            raw=self.pool.invoke("-ReservationLogs",rid,"-Tail","500")
            rejected=rejected_trial(job,arms[-1][0],arms[-1][1]["repo"],raw)
            if not rejected:raise
            atomic(self.home/"samples"/(label+".rejected.json"),dict(job=job,reason=rejected,head=arms[0][1]["pins"]["."],
                      candidate=arms[-1][1]["pins"]["."],receipt_sha=hashlib.sha256(raw.encode()).hexdigest()))
            return None,dict(promote=False,reason=rejected,reservation=rid)
        group=self.bridge.set_path(rid)
        rows=self.bridge.workspace(action="report",group=group,gold=self.config["gold"],
             roles=[r for r,_ in arms],versions=[w["pins"]["."] if r!="native" else "native" for r,w in arms])
        if any(r["host"]!=task["assigned_host"] or r["lease"].split(":")[0]!=rid for r in rows):
            raise Blocked("foreign service receipt")
        atomic(self.home/"samples"/(label+".json"),dict(job=task,group=group,rows=rows))
        for row, (role, version) in zip(rows,arms,strict=True):
            if role!="native" and row.get("plan")!=version.get("plan","base"):
                raise Blocked("executed queue differs from request")
            self.emit("benchmark",dict(role=row["role"],metrics=dict(mean_tpot_ms=row["tpot_ms"],
                mean_ttft_ms=row["ttft_ms"]),trial=label,verified=row["verified"]),label)
        return group,rows

    def tree(self,kind,pins):
        dest=self.config["worktrees"]+"/"+kind+"/megainfer"
        self.bridge.workspace(action="tree",dest=dest,pins=pins,branch="rsi/"+self.config["campaign"]+"/"+kind)
        return dest

    def bootstrap(self,hot_id,pair_id,build,snapshot):
        """Resume existing pool work. A control probe cannot become a formal arm."""
        self.save("monitoring",hot_job=hot_id,pair_job=pair_id)
        job=self.pool.follow(hot_id)
        hot_group=self.bridge.set_path(hot_id)
        hot=self.bridge.workspace(action="hot_folder",group=hot_group,host=job['assigned_host'])
        job=self.pool.follow(pair_id)
        pair=self.bridge.set_path(pair_id)
        pins=self.bridge.workspace(action="pins")
        measured=self.bridge.workspace(action="measured",group=pair)
        measured_pins={**pins,".":measured}
        rows=self.bridge.workspace(action="report",group=pair,gold=self.config['gold'],
                                   roles=["candidate","native"],versions=[measured,"native"])
        if any(row["host"]!=job["assigned_host"] for row in rows):
            raise Blocked("same-node baseline missing")
        self.save("calibrating",reference=rows,hot=hot,pair=pair)
        arm=dict(repo=snapshot,bins=build+"/src/output",pins=measured_pins)
        group,controls=self.arms("aa-before-c0",[("incumbent",arm)]*6,
                                 self.config.get("calibration_minutes",145),keep=self.reserve)
        bound=noise_bound(list(zip(controls[::2],controls[1::2],strict=True)))
        if not (0<=bound<1):raise Blocked("calibration failed")
        self.save("calibrated",calibration=group,noise=bound)
        self.freeze(build,hot,pair,group)

    def freeze(self,build,hot,pair,calibration):
        ledger=self.pool.snapshot()
        if any(j['status'] in ('admitted','running','queued') for j in ledger["jobs"]):
            raise Blocked("wait until the bootstrapping jobs finish")
        receipt=self.bridge.workspace(action="freeze",home=self.prefix,name="C0",gold=self.config["gold"],
               direct=self.config["direct"],assets=self.config["artifacts"],build=build,
               hot=hot,pair=pair,budget=ledger,calibration=calibration)
        doc=self.bridge.json(receipt["path"]+"/checkpoint.json")
        if doc.pop("checksum")!=digest(doc) or digest(doc)!=receipt["checksum"]:
            raise Blocked("checkpoint integrity")
        atomic(self.home/"C0.json",dict(doc,checksum=receipt["checksum"]))
        self.save("checkpoint",c0=receipt,reference=doc["benchmark"],hot=hot,noise=doc["noise"],calibration=calibration,
                  baseline_profile=self.bridge.workspace(action="summary",group=pair))

    def restore(self):
        receipt=self.bridge.workspace(action="verify",c0=self.c0)
        if self.state["c0"]!=receipt:raise Blocked("checkpoint changed")
        path=self.tree("restore",receipt["pins"])
        best=dict(repo=path,pins=receipt["pins"],bins=receipt["runtime"])
        self.save("restoring",restored=best)
        # A new worktree must actually load its own sources. Repeat hot switching
        # with the same seed and activation policy, then recompute the service ratio.
        hot_cmd=["bash",self.prefix+"/drivers/run-hot.sh",path+"/benchmarks/glm54/full/arms.sh",
                  self.config["deployment"],self.config["gold"],self.prefix+"/experiments",
                  self.config["shmem"],self.config["artifacts"],"hot",path,best["bins"],"base"]
        rid=self.pool.ensure("restore-hot",self.config.get("hot_minutes",26),hot_cmd,keep=self.reserve)
        self.save("restoring-hot",current=rid)
        hotjob=self.pool.follow(rid)
        hot=self.bridge.workspace(action="hot_folder",group=self.bridge.set_path(rid),host=hotjob["assigned_host"])
        self.save("restoring-service",restored_hot=hot,current=None)
        group,rows=self.arms("restore-service",[("native",best),("incumbent",best)],
                             self.config.get("pair_minutes",45),keep=self.reserve)
        bound=self.state["noise"]
        m=rows[1]["tpot_ms"]
        previous=self.state["reference"]
        ratios={row["role"]:row["tpot_ms"] for row in previous}
        initial=ratios["candidate"]/ratios["native"]
        if abs(m/rows[0]["tpot_ms"]/initial-1)>bound:
            raise Blocked("restored ratio outside A/A envelope, independent review required")
        self.save("ready",best=best,noise=bound,host=rows[0]["host"],anchor=rows[0],
                  profile=self.bridge.workspace(action="summary",group=group),base_tpot=m,
                  predicted_goal=m<=.50*rows[0]["tpot_ms"],current=None)

    def replay_strategy(self):
        record=self.bridge.json(self.state["hot"]+"/hot-audit.json")
        raw=record["strategy_observations"]
        paths=[Path(glm54_policy.__file__),self.home/"strategies/s1/glm54_policy.py"]
        holdout=[dict(compatible=a,same_graph=b) for a in (True,False) for b in (True,False)]
        before=shadow(paths[0],holdout)
        trial=shadow(paths[1],holdout)
        if before!=shadow(paths[0],holdout):raise Blocked("rollback error")
        versions=[before["sha"],trial["sha"]]
        for tag in record["strategies"]:
            if tag["sha"]!=versions[int(tag["action"]=="keep")]:raise Blocked("strategy digest mismatch")
        reports=[]
        for i,action in enumerate(("rebuild","keep")):
            times=raw[action]
            reports.append(dict(version=versions[i],budget=1800,spent=sum(times),
                 origin=self.state["c0"]["checksum"],holdout=digest(holdout),quality_failures=0,
                 missing=0,missed=0,unauthorized=0,shadow_jobs=0,switch_seconds=times))
        verdict=strategy_trial(*reports,"switch_seconds")
        winner=int(verdict["promote"])
        current=shadow(paths[winner],holdout)
        if current["sha"]!=versions[winner]:raise Blocked("strategy activation drift")
        output=dict(selected=winner,versions=versions,verdict=verdict,observations=raw)
        atomic(self.home/"strategy-decision.json",output)
        self.guard()
        self.save("strategy_checked",strategy=output,active_policy=str(paths[winner]))
        evo=dict(component="switch_policy",evolution_id=versions[1],
                 parent_version=versions[0],candidate_version=versions[1])
        self.emit("evolution_proposed",evo)
        self.emit("evolution_evaluated",dict(evo,baseline=raw["rebuild"],trial=raw["keep"],
                metric="switch_seconds",timing_scope="switch_1k_audit"))
        self.emit("evolution_decided",dict(evo,verdict=verdict,engine_changed=False))
        if winner:
            self.emit("evolution_activated",dict(evo,active_version=versions[winner]))

    def forecast(self,n,d,best):
        from adapters.glm54.simulation.advisor import context
        from hybridrsi.evolution.advice import seal
        existing=get(d/"forecast.json")
        if existing:
            return existing["advice"]
        tool=Path(__file__).resolve().parents[2]/MK_REPO/"tools"/"mk-sim"
        advice=context(best,self.state["profile"],self.home,n,tool)
        # A reference ranking is frozen separately from the searcher's eventual choice.
        key=seal(d/"forecast.json",advice["scope"],best["pins"]["."],advice,
                 self.state["profile"].get("hotspots",[]))
        self.emit("advice_produced",dict(advice,ticket=key["ticket"]),f"{n:05d}")
        return advice

    def create_proposal(self,n,d):
        best=self.state["best"]
        parent=best["pins"]["."]
        args=dict(dest=best["repo"],pins=best["pins"])
        files=self.bridge.workspace(action="catalog",**args)
        advice=self.forecast(n,d,best)
        observation=dict(parent=parent,profile=self.state["profile"],files=files,prior=self.state.get("recent",[]),
                         prepared=getattr(self,"prepared",[]),
                         advice=advice,goal="Reduce verified C1 TPOT. Prioritize measured MegaKernel exposure.")
        fetch=lambda files:self.bridge.workspace(action="read_sources",files=files,**args)
        outer,patch,identity=propose_changes(call,self.home,d,observation,fetch,scope.review,self.guard)
        policy=Path(self.state["active_policy"])
        native=any(scope.resolve(e["file"])[2] for e in patch["edits"])
        policy_vote=shadow(policy,[dict(compatible=not native,same_graph=False)])
        expected=self.state["strategy"]["versions"][self.state["strategy"]["selected"]]
        if policy_vote["sha"]!=expected:raise Blocked("active policy source changed")
        self.emit("policy_vote",dict(version=expected,recommended=policy_vote["actions"],
                                    executed=None),f"{n:05d}")
        atomic(d/"policy.json",dict(vote=policy_vote,
                validation="cold promotion is mandatory; policy reuse only allowed in screening"))

        self.emit("proposal_selected",dict(proposal_id=identity,files=[e["file"] for e in patch["edits"]],
                 source_digest=parent),f"{n:05d}")
        if identity in self.state["seen"]:raise ValueError("duplicate patch")
        atomic(d/"candidate.json",dict(outer=outer,patch=patch,identity=identity))
        return get(d/"candidate.json")

    def change(self,action,dest,pins,patch):
        if patch.get("schema_version")==2:
            return self.bridge.workspace(action="change_set",dest=dest,pins=pins,patch=patch,
                                         recover=action=="recover_stage")
        return self.bridge.workspace(action=action,dest=dest,pins=pins,patch=patch)

    def materialize(self,n,proposal,d):
        path=d/"staged.json"
        best=self.state["best"]
        if proposal.get("supersedes") and not (d/"forecast.json").exists():
            self.forecast(n,d,best)
            self.emit("proposal_selected",dict(proposal_id=proposal["identity"],
                 files=[e["file"] for e in proposal["patch"]["edits"]],source_digest=best["pins"]["."],
                 reason="Re-evaluate the unjudged proposal on the requalified release"),f"{n:05d}")
        record=get(path)
        if record is None:
            if (d/"stage-intent.json").exists():
                dest=get(d/"stage-intent.json")["dest"]
                record=self.change(action="recover_stage",dest=dest,pins=best["pins"],patch=proposal["patch"])
            else:
                dest=self.tree(f"e{n:05d}-"+proposal["identity"][:12],best["pins"])
                atomic(d/"stage-intent.json",dict(dest=dest,identity=proposal["identity"]))
                record=self.change(action="stage",dest=dest,pins=best["pins"],patch=proposal["patch"])
            record.update(repo=dest,bins=best["bins"],plan=record.get("plan",best.get("plan","base")))
            atomic(path,record)
        proof=self.change(action="recover_stage",dest=record["repo"],pins=best["pins"],patch=proposal["patch"])
        if any(proof[k]!=record[k] for k in ("source","pins","needs_build")):
            raise Blocked("staging record differs from git")
        if proof.get("plan",best.get("plan","base"))!=record["plan"]:
            raise Blocked("versioned queue plan mismatch")
        if not record["needs_build"] and record["bins"]!=best["bins"]:
            raise Blocked("unexpected binary request")
        if record["needs_build"]:
            self.save("building")
            command=["bash",record["repo"]+"/benchmarks/glm54/full/build.sh",self.config["deployment"],
                self.config["input"],self.prefix+"/experiments",self.config["shmem"],"model"]
            rid=self.pool.ensure(f"build-e{n:05d}",self.config.get("build_minutes",12),command,keep=self.reserve)
            self.pool.follow(rid)
            record["bins"]=self.bridge.workspace(action="binary",root=self.prefix+"/experiments",revision=record["pins"][MK_REPO],project=record["pins"]["."])
            atomic(path,record)
        binding=self.runtime_binding(record)
        if record.get("binding",binding)!=binding:
            raise Blocked("staged binary or schedule changed")
        if not record["needs_build"] and best.get("binding") and binding["manifest"]!=best["binding"]["manifest"]:
            raise Blocked("unexpected build for a source-only change")
        record["binding"]=binding
        atomic(path,record)
        return record

    def runtime_binding(self,version):
        proof=self.bridge.workspace(action="runtime_binding",dest=version["repo"],
                                    pins=version["pins"],bins=version["bins"])
        if proof["plan"]!=version.get("plan","base"):
            raise Blocked("version and queue differ")
        return proof

    def step(self):
        if self.config.get("validation_contract")!="adaptive-v1":
            return super().step()
        from .search import advance
        return advance(self)

    def compare(self,n,trial,d):
        from adapters.glm54.simulation.advisor import freeze_candidate,feedback
        current=self.state["best"]
        earlier=get(d/"forecast.json",{})
        if earlier and not (d/"prediction.json").exists():
            try:
                ticket=freeze_candidate(self.home,d,trial,earlier["advice"])
                self.emit("prediction_sealed",dict(ticket=ticket["ticket"],**ticket["advice"]),f"{n:05d}")
            except (ValueError,KeyError,TypeError,subprocess.SubprocessError,OSError):
                self.emit("advice_produced",dict(status="unavailable",reason="incompatible physical plan"),f"{n:05d}")
        group,rows=self.arms(f"screen-e{n:05d}",[("incumbent",current),("candidate",trial)],
                             self.config.get("screen_minutes",55),keep=self.reserve)
        if group is None:return rows
        for arm,row in zip((current,trial),rows,strict=True):
            bind=arm.get("binding")
            if bind and row["build"]["manifest"]!=bind["manifest"]:
                raise Blocked("measured artifact differs from approved binary")
        observation=get(self.home/"simulation"/(trial["source"]+".observed.json"))
        self.emit("prediction_evaluated",feedback(d,rows,observation),f"{n:05d}")
        vote=get(d/"policy.json",{}).get("vote",{})
        self.emit("policy_applied",dict(proposal_id=trial["source"],
                  recommended=vote.get("actions"),allowed=["cold"],executed="cold",
                  override_reason="isolated paired service",queue=rows[1].get("plan")),f"{n:05d}")
        from hybridrsi.evaluation.paired import PairedDecision
        delta=PairedDecision().screen(*rows)["screen_gain"]
        if delta<=0:
            return dict(promote=False,reason="nonpositive same-host screen",screen_gain=delta)
        # A positive screen is still not eligible for promotion.
        cmd=["bash",self.root+"/tools/glm54_rsi/qualification.sh",self.config["deployment"],
             self.config["gold"],self.prefix+"/experiments",self.config["shmem"],self.config["artifacts"],
             trial["repo"],trial["bins"],self.prefix+"/book/strategy.json",trial["plan"]]
        rid=self.pool.ensure(f"qualify-e{n:05d}",self.config.get("qualification_minutes",36),cmd,keep=self.reserve)
        self.save("qualifying",current=rid)
        self.pool.follow(rid)
        q=self.bridge.workspace(action="qualification",group=self.bridge.set_path(rid),gold=self.config["gold"],
                    dest=trial["repo"],bins=trial["bins"],pins=trial["pins"])
        if q["plan"]!=trial["plan"] or not matching_queue(q,rows[1]):
            raise Blocked("qualified queue differs from screened candidate")
        atomic(d/"qualification.json",q)
        # The same physical host, runtime and lease supply current-version
        # jitter and candidate pairs. A previous host's A/A result is diagnostic.
        sequence=[("native",current)]+[("incumbent",current)]*6
        for reverse in (False,True,False):
            pair=[("incumbent",current),("candidate",trial)]
            sequence.extend(pair[::-1] if reverse else pair)
        group,arms=self.arms(f"confirm-e{n:05d}",sequence,self.config.get("confirm_minutes",300),keep=self.reserve)
        control=arms[1:7]
        bound=noise_bound(list(zip(control[::2],control[1::2],strict=True)))
        data=[(arms[7],arms[8]),(arms[10],arms[9]),(arms[11],arms[12])]
        if any(row["build"]!=q["control"] or not matching_queue(q,row) for _,row in data):
            raise Blocked("qualified artifacts differ from candidate service")
        result=decide(data,arms[0],bound)
        result.update(screen_gain=delta,reason="paired service check",anchor=arms[0],group=group,
                      candidate_ms=statistics.mean(v["tpot_ms"] for _,v in data))
        return result

    def final(self):
        if self.config.get("validation_contract")=="adaptive-v1":
            from .search import phase_review
            phase_review(self)
        best=self.state["best"]
        trial=[("native",best),("candidate",best)]
        group,rows=self.arms("final-"+best["pins"]["."][:12],trial+trial[::-1]+trial,
                              self.config.get("final_minutes",145))
        pairs=[(rows[0],rows[1]),(rows[3],rows[2]),(rows[4],rows[5])]
        parts=group["segments"] if isinstance(group,dict) else None
        result=decide(pairs,rows[0],self.state["noise"],final=True,parts=parts)
        self.save("reached" if result["reached"] else "verified",current=None,final=result,
                  predicted_goal=False,final_head=best["pins"]["."])
        return result["reached"]


    def validate_runtime(self):
        self.pool.preflight()
        if self.state.get("c0"):
            c0=get(self.home/"C0.json")
            if not c0 or c0["checksum"]!=self.state["c0"]["checksum"]:
                raise Blocked("checkpoint mismatch")
            from hybridrsi.checkpoint.manifest import inspect_manifest
            inspect_manifest(c0)
        best=self.state.get("best")
        lock=get(self.home/"continuation-lock.json")
        if self.config.get("validation_contract")=="adaptive-v1":
            from hybridrsi.evaluation.paired import require
            require(not (self.home/"migration-fence.json").exists(),"retired run")
            proof=get(self.home/"activation-proof.json")
            require(proof and proof.get("verified") and proof.get("contract")=="adaptive-v1"
                    and digest(proof)==self.state.get("activation_proof")
                    and proof["pins"]==self.bridge.workspace(action="pins")
                    and proof["hot_files"]==self.config.get("hot_files",[])
                    and proof.get("builders",[])==self.config.get("validated_builders",[])
                    and proof.get("validation_policy")==self.config.get("validation_policy"),
                    "missing adaptive release proof")
            if proof.get("validation_policy"):
                require(proof["validation_policy"]==digest({k:self.config.get(k) for k in
                        ("fast_screen","screen_reject_bp","elastic_screens","lookahead",
                         "screen_bundle_minutes","lookahead_size","prior_device_seconds")}),
                        "changed validation or scheduling policy")
        if self.config.get("submission_namespace")=="p55" or self.state.get("continuation_digest"):
            info=dict(lock or {})
            checksum=info.pop("checksum",None)
            if (not checksum or checksum!=digest(info) or checksum!=self.state.get("continuation_digest")
                or info["observer"]!=self.config.get("observe_progress",False)
                or info["protocol"]!=digest(self.state["adopted_reference"])
                or info["controller"]!=self.root or not info["requalification"]
                or info["baseline"]["pins"]!=self.bridge.workspace(action="pins")
                or info["baseline"]["binding"]!=info["binding"]
                or info["binding"]["manifest"]!=info["measured_tree"]):
                raise Blocked("invalid continuation receipt")
            from hybridrsi.checkpoint.manifest import sha
            expected=self.state["strategy"]["versions"][self.state["strategy"]["selected"]]
            if sha(Path(self.state["active_policy"]))!=expected or (self.state["round"]==3 and
                    (best!=info["baseline"] or expected!=info["policy"])):
                raise Blocked("continuation source or policy mismatch")
            if not best or best.get("binding")!=self.runtime_binding(best):
                raise Blocked("runtime manifest or schedule changed")
        if best and self.bridge.workspace(action="pins",dest=best["repo"])!=best["pins"]:
            raise Blocked("changed incumbent")

    def prepare_run(self,action):
        if self.config.get("validation_contract")=="adaptive-v1":
            from .search import flush_events
            flush_events(self)
        if action not in ("resume","recover") and self.state.get("continuation_digest"):
            self.validate_runtime()
        if not self.state.get("c0") and action in ("bootstrap","resume") and (self.home/"boot.json").exists():
            self.bootstrap(**get(self.home/"boot.json"))
        if not self.state.get("c0"):
            raise Blocked("C0 not sealed")
        if not self.state.get("best"):
            self.restore()
        if not self.state.get("strategy"):
            self.replay_strategy()
