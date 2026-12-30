"""Single-writer accounting. The machine pool remains the only device dispatcher."""
from __future__ import annotations
import contextlib
import datetime
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import tempfile
import time

CAP=48*3600
RESERVE_SECONDS=180



import hashlib
import urllib.request
from hybridrsi.scheduler.dispatch import Dispatch
from hybridrsi.controller.runtime import Runtime, budget_due, seconds
from hybridrsi.store import Blocked, Exhausted, atomic, event, exclusive, get
from hybridrsi.scheduler.ledger import charge

class Pool(Dispatch):
    """Read receipts by reservation/attempt/lease. Never write the pool database."""
    def __init__(self,home,cfg):
        self.home=Path(home)
        self.cfg=cfg
        self.runtime=Runtime(self.home)
        self.checkpoint_period=seconds(cfg,"budget_checkpoint_interval",60)
        self.client=Path(cfg["pool"])
        self.deployment=self.client.resolve().parents[1]
        self.state=Path(cfg.get("pool_state") or os.environ.get("NPU_POOL_STATE_DIR") or self.deployment/".npu-pool").resolve()
        self.db=self.state/"observations.sqlite3"
        self.project=cfg["project"]
        self.ledger_prefix=cfg["campaign"]+"-"
        namespace=cfg.get("submission_namespace","")
        if namespace and not re.fullmatch("[a-z0-9][a-z0-9-]{0,15}",namespace):
            raise ValueError("invalid submission namespace")
        # Namespace affects submissions only. All previous charges stay in scope.
        self.prefix=self.ledger_prefix+(namespace+"-" if namespace else "")
        self.limit=min(CAP,int(cfg["budget_seconds"]))
        if not 0<self.limit<=CAP: raise ValueError("invalid campaign cap")

    def snapshot(self,persist=True):
        with contextlib.closing(sqlite3.connect(self.db.resolve().as_uri()+'?mode=ro',uri=True,
                        timeout=6)) as db:
            db.row_factory=sqlite3.Row
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN")
            query=" where project=? and substr(task_key,1,?)=?"
            args=(self.project,len(self.ledger_prefix),self.ledger_prefix)
            rows=[dict(r) for r in db.execute("select reservation_id,attempt,lease_id,task_key,host,"
                "started_at,ended_at,runtime_s,outcome,exit_code from runs"+query,args)]
            jobs=[dict(r) for r in db.execute("select id,task_key,status,assigned_host,attempts,"
                "started_at,finished_at,last_outcome,last_exit_code,stop_at_epoch from reservations"+query,args)]
        if len({j['task_key'] for j in jobs})!=len(jobs):
            raise Blocked("duplicate reservations for task key")
        for j in jobs:
            n=len({r['lease_id'] for r in rows if r['reservation_id']==j['id']})
            if j["attempts"]!=n and j["status"] not in ('running','admitted'):
                raise Blocked(f"missing lease receipt for {j['id']}")
        now=time.time()
        # Explicit carry-in is a debit only. It cannot create capacity or a pool receipt.
        debit=self.cfg.get("prior_device_seconds",0)
        if type(debit) not in (float,int) or not math.isfinite(debit) or not 0<=debit<=self.limit:
            raise Blocked("invalid carried usage")
        used=charge(rows,now)+debit
        finished=charge([r for r in rows if r["ended_at"] is not None],now)+debit
        old=self.runtime.load('budget',{})
        if finished+0.01<old.get("finished_seconds",0):
            raise Blocked("ledger regressed")
        ids={j["id"] for j in jobs}
        if any(j["id"] not in ids for j in old.get("jobs",[])):
            raise Blocked("previous reservation missing")
        if (self.home/'jobs.jsonl').exists():
            for line in (self.home/'jobs.jsonl').read_text(encoding='utf-8-sig').splitlines():
                if json.loads(line)['id'] not in ids:raise Blocked("unreconciled manual lease")
        b=dict(updated_at=now,budget=self.limit,used_seconds=used,remaining=self.limit-used,
               finished_seconds=finished,prior_device_seconds=debit,attempts=rows,jobs=jobs)
        b["jobs"].sort(key=lambda j:j["id"])
        b["attempts"].sort(key=lambda a:(a["reservation_id"],a["attempt"]))
        if persist:
            if budget_due(old,b,self.checkpoint_period):
                self.runtime.commit(budget=b)
            else:
                self.runtime.flush("budget")
        return b

    def preflight(self):
        expected="observe_ascend_pool.ps1"
        if not self.client.is_file() or self.client.name!=expected or not self.db.is_file():
            raise Blocked("configured pool client or ledger unavailable")
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open("http://127.0.0.1:18868/health",timeout=2) as r:
            health=json.load(r)
        if (health.get("service")!="ascend-npu-pool-v1"
                or Path(health["workspace"]).resolve()!=self.deployment
                or health.get("state_dir_id")!=hashlib.sha256(str(self.state).encode()).hexdigest()[:16]):
            raise Blocked("pool instance or private state mismatch")
        return True

    def invoke(self,*args):
        self.preflight()
        cp=subprocess.run(["pwsh.exe","-NoProfile","-NonInteractive","-File",str(self.client),*args],
            capture_output=True,encoding='utf-8',errors='replace',timeout=90,env=dict(os.environ,NPU_POOL_STATE_DIR=str(self.state)))
        if cp.returncode:
            raise Blocked(f"pool client exited {cp.returncode}: {cp.stderr[-400:]}")
        if "-ReservationLogs" in args:
            try:
                doc=json.loads(cp.stdout)
                return doc["text"] if isinstance(doc,dict) and "text" in doc else cp.stdout
            except ValueError:
                pass
        return cp.stdout


    def reservation_timing(self,rid):
        with contextlib.closing(sqlite3.connect(self.db.resolve().as_uri()+"?mode=ro",uri=True,timeout=6)) as db:
            row=db.execute("select r.created_at,r.finished_at,min(x.started_at),sum(x.runtime_s) "
                "from reservations r join runs x on r.id=x.reservation_id "
                "where r.id=? and r.project=? and r.status='done' group by r.id",(rid,self.project)).fetchone()
        if not row or None in row: return dict(validation_status="timing_unavailable")
        created,end,first,runtime=row
        return dict(queue_seconds=round(max(0,first-created),3),wall_seconds=round(end-created,3),
                    charged_seconds=round(runtime,3),validation_status="observed")

    def admissible(self,label,minutes,only=None,exclude=None):
        """Advisory only. The service still handles ranking, lock and admission."""
        from urllib.parse import urlencode
        self.preflight()
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        args=dict(arch="A5",project=self.project,task_key=self.prefix+label,expected_minutes=minutes,retry_on_conflict=1)
        if only:args["only"]=only
        if exclude:args["exclude"]=exclude
        def query(path):
            with opener.open("http://127.0.0.1:18868/api/"+path,timeout=8) as r:
                return json.load(r)
        try:
            snapshot=query("latest")
            result=query("admit?"+urlencode(args))
            if not 0<=time.time()-float(snapshot["time"])<=30 or result["arch"]!="A5":
                return None
            if result["action"]=="wait":return False
            if result["action"]=="apply" and result["admitted"]:
                return not only or only in result["admitted"]
        except (OSError,ValueError,KeyError,TypeError):
            return None
        return None

    def waiting_revision(self,rid,key):
        row=json.loads(self.invoke("-ReservationStatus",rid))
        if (row["id"]==rid and row["task_key"]==key and row["project"]==self.project
                and row["status"]=="queued" and row["attempts"]==0 and not row.get("assigned_host")):
            return row.get("queue_revision")

    def validate_command(self,argv):
        if not argv or argv[0]!="bash" or len(argv)<2 or not argv[1].startswith(self.cfg["run"].split("/runs/")[0]+"/"):
            raise ValueError("invalid command template")
        if ".." in argv[1].split("/") or not all(isinstance(a,str) and "\x00" not in a for a in argv):
            raise ValueError("unsafe command")

    def lookup(self,submission_id):
        return next((j for j in self.snapshot(False)["jobs"] if j["task_key"]==submission_id),None)

    def status(self,reservation):
        return next(j for j in self.snapshot(False)["jobs"] if j["id"]==reservation)

    def attempts(self,reservation):
        return [r for r in self.snapshot(False)["attempts"] if r["reservation_id"]==reservation]

    def withdraw_waiting(self,reservation,task_key,attempts,revision,request_id):
        """No fallback to the unguarded interrupt operation."""
        job=self.status(reservation)
        if job["task_key"]!=task_key or not task_key.startswith(self.prefix):
            raise Blocked("wrong reservation scope")
        result=json.loads(self.invoke("-CancelIfQueued",reservation,"-TaskKey",task_key,
            "-Project",self.project,"-ExpectedAttempts",str(attempts),"-QueueRevision",
            str(revision),"-RequestId",request_id))
        if result["id"]!=reservation or result["request_id"]!=request_id:
            raise Blocked("withdrawal receipt mismatch")
        return result

    def cancel(self,reservation):
        self.status(reservation)
        return self.invoke("-ReservationCancel",reservation)

    def logs(self,reservation):
        self.status(reservation)
        return self.invoke("-ReservationLogs",reservation)

    def submit(self,request,submission_id):
        self.validate_command(request["argv"])
        self.preflight()
        shell=Path(__file__).with_name("reserve.ps1")
        path=self.home/"intents"/(submission_id+".request.json")
        atomic(path,dict(request=dict(request,key=submission_id),stop=request["stop"]))
        cp=subprocess.run(["pwsh.exe","-NoProfile","-NonInteractive","-File",str(shell),
            str(self.client),str(path),self.project],capture_output=True,encoding="utf8",
            errors="replace",timeout=100,env=dict(os.environ,NPU_POOL_STATE_DIR=str(self.state)))
        match=re.search(r"res_[0-9]+_[a-z0-9]+",cp.stdout)
        if not match or cp.returncode:
            raise Blocked("submission unconfirmed; reconcile before retry")
        return match.group()
