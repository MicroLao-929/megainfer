"""Read only the current attempt's progress outside the model/measurement processes."""
import json
import re
import shlex
import threading
from hybridrsi.history.progress import report
from hybridrsi.history.importer import iso


class ProgressReader:
    def __init__(self,campaign):
        self.c=campaign
        self.lock=threading.Lock()
        self.offsets={}
        self.measuring=None

    def active(self,job):
        return self.measuring==(job["id"],int(job["attempts"]))

    def poll(self,job,ledger):
        if not self.c.config.get("observe_progress") or not re.search(
                r"-(screen|confirm|final|pair|restore-pair|calibration|batch|pilot)(?:-|$)",job.get("task_key","")):
            return
        if job["status"] not in {"running","done"} or not self.lock.acquire(False):
            return
        threading.Thread(target=self._poll,args=(job,ledger),daemon=True).start()

    def _poll(self,job,ledger):
        c=self.c
        try:
            rid=job["id"]
            attempt=int(job["attempts"])
            if not re.fullmatch("res_[a-zA-Z0-9_]+",rid):
                return
            receipts=[a for a in ledger["attempts"] if a["reservation_id"]==rid and a["attempt"]==attempt]
            if len(receipts)!=1:
                return
            row=receipts[0]
            trial=job["task_key"]
            offset=self.offsets.get((rid,attempt),0)
            name=c.prefix+f"/experiments/progress-{rid}-{attempt}.jsonl"
            data=c.bridge.shell("tail -c +"+str(offset+1)+" -- "+shlex.quote(name),timeout=6)
            if len(data)>8*1024*1024:
                raise ValueError("progress file too large")
            n=re.search(r"-e([0-9]+)",trial)
            scope=dict(lease=row["lease_id"],experiment_id=trial,submission_id=rid,
                       stage="measure",round=n.group(1) if n else "control",attempt=attempt,
                       generation=c.lifecycle.status()["generation"])
            for line in data.splitlines(keepends=True):
                if not line.endswith(b"\n"):
                    break
                progress=json.loads(line)
                if progress["reservation"]!=rid or int(progress["attempt"])!=attempt:
                    raise ValueError("foreign measurement")
                progress["at"]=iso(progress["observed"])
                report(c.lifecycle.journal,c.config["campaign"],scope,progress)
                if progress["phase"] in {"precision","measure"}:
                    self.measuring=None if (progress["phase"]=="measure" and progress["slot"]==progress["total"]) else (rid,attempt)
                offset+=len(line)
                self.offsets[rid,attempt]=offset
        except Exception:
            # Never turn monitoring loss into an inference rejection.
            c.progress_unavailable=True
        else:
            c.progress_unavailable=False
        finally:
            self.lock.release()
