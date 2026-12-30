"""Compatibility CLI. Attach only to an explicitly configured local run."""
import argparse
import json
from pathlib import Path
import sys
import time
import uuid

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"3rdparty/HybridRSI"),str(Path(__file__).resolve().parent)]
from adapters.glm54.campaign import Campaign, rejected_trial
from hybridrsi.controller.lifecycle import Lifecycle, PENDING
from hybridrsi.store import get, exclusive, Blocked
from hybridrsi.controller.watchdog import supervise
from hybridrsi.controller.runtime import notify


def main():
    p=argparse.ArgumentParser()
    p.add_argument("home",type=Path)
    p.add_argument("action",choices=("status","freeze","run","resume","pause","interrupt","stop",
                                     "preflight","bootstrap","consume","watch","_worker"))
    p.add_argument("--boot",type=Path)
    args=p.parse_args()
    if (args.home/"migration-fence.json").exists() and args.action not in ("status","stop","pause","interrupt"):
        raise Blocked("retired activity; use its verified successor")
    c=Campaign(args.home)
    if args.action=="status":
        print(json.dumps(dict(state=c.state,ledger=c.pool.snapshot(False)),indent=2))
        return
    if args.action=="preflight":
        c.pool.preflight()
        print(c.pool.snapshot(False)["remaining"])
        print(c.bridge.workspace(action="pins"))
        return
    if args.action=="freeze":
        with exclusive(c.home/"control.lock"):
            c.freeze(**get(args.boot))
        return
    if args.action in ("stop","pause","interrupt","resume","consume","run","watch","_worker"):
        life=Lifecycle(c.home,c.config["campaign"],
                       initial="paused" if c.state["stage"]=="paused" else "running")
        row=life.status()
        if args.action in ("stop","pause","interrupt","resume"):
            receipt=life.request(args.action,command_id=uuid.uuid4().hex,
                                 revision=row["revision"],generation=row["generation"])
            print(json.dumps(receipt))
            row=life.status()
        notify(life)
        if args.action in ("run","resume","watch") or (args.action=="consume" and row["stage"]=="resuming"):
            # Only this process manages workers. It never allocates or cancels devices.
            cmd=[sys.executable,"-B","-u",str(Path(__file__).resolve()),str(c.home),"_worker"]
            raise SystemExit(supervise(life,cmd,c.config))
        if args.action=="_worker" and row["stage"] in ("running","resuming"):
            c.supervised=True
            c.execute("resume" if row["stage"]=="resuming" else "recover")
        elif row["stage"] in PENDING:
            c.pool.lifecycle=life
            try:
                with exclusive(c.home/"control.lock"):
                    while life.status()["stage"] in PENDING:
                        c.pool.reconcile()
                        if life.status()["stage"] in PENDING:
                            time.sleep(2)
                    if life.status()["stage"] in ("paused","stopped"):
                        c.save(life.status()["stage"],current=None)
            except (BlockingIOError,PermissionError):
                pass  # the existing single writer will handle it
        elif row["stage"]=="stopped":
            with exclusive(c.home/"control.lock"):
                c.save("stopped",current=None)
        return
    c.execute(args.action)


if __name__=="__main__":
    main()
