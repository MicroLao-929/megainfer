"""Migrate one waiting legacy confirmation without cancelling an active attempt."""
import json
import time
from hybridrsi.controller.lifecycle import Lifecycle
from hybridrsi.controller.watchdog import busy
from hybridrsi.store import Blocked, atomic, exclusive, get
from hybridrsi.evaluation.paired import digest
from hybridrsi.scheduler.dispatch import in_flight
from . import search

def withdraw(old, rid, number, proof):
    label=f"confirm-e{number:05d}"
    proof.mkdir(exist_ok=True)
    plan=proof/"intent.json"
    response=proof/"response.json"
    client=old.pool
    life=Lifecycle(old.home,old.config['campaign'])
    with exclusive(proof/"transition.lock"):
        client.preflight()
        cached=get(plan)
        row=json.loads(client.invoke("-ReservationStatus",rid))
        intent=get(old.home/"intents"/(label+".json"))
        if row["task_key"]!=client.prefix+label or row["project"]!=client.project:
            raise Blocked("unexpected task owner")
        if row["id"]!=rid or intent["reservation"]!=rid:
            raise Blocked("wrong reservation")
        if not cached:
            if row["status"]!="queued" or life.status()["stage"]!="running":
                print("retain original contract",row["status"],life.status()["stage"])
                return
            if "queue_revision" not in row:
                raise Blocked("atomic queue cancellation not installed")
            cached=dict(id=rid,project=client.project,task_key=row["task_key"],attempts=row["attempts"],
                        queue_revision=row["queue_revision"],control=life.status()["generation"])
            cached["request_id"]="adaptive-"+digest(cached)[:32]
            atomic(plan,cached)
        reply=get(response)
        if not reply:
            if life.status()["stage"] not in ("running","blocked"):
                raise Blocked("user control supersedes migration")
            reply=client.withdraw_waiting(rid,cached["task_key"],cached["attempts"],
                                          cached["queue_revision"],cached["request_id"])
            atomic(response,reply)
        if not reply["changed"]:
            print("protected active or advanced queue generation",reply["status"])
            return
        final=client.status(rid)
        budget=client.snapshot(False)
        if in_flight(budget):raise Blocked("unsettled lease")
        if final["status"]!="cancelled" or final["attempts"]!=cached["attempts"] or reply["queue_revision"]!=cached["queue_revision"]:
            raise Blocked("migration evidence changed")
        search.immutable(old.home/"migration-fence.json",dict(from_version="legacy",intent=cached,reply=reply))
        until=time.monotonic()+110
        while busy(old.home/"control.lock") or busy(old.home/"watchdog.lock"):
            if time.monotonic()>until:raise Blocked("wait for old controller to acknowledge terminal receipt")
            time.sleep(2)
        with exclusive(old.home/"control.lock"),exclusive(old.home/"watchdog.lock"):
            state=life.status()
            if state["generation"]!=cached["control"] or state["stage"] not in ("blocked","running","stopped"):
                raise Blocked("user control or generation supersedes migration")
            if in_flight(client.snapshot(False)):raise Blocked("new in-flight lease")
            if (proof/"settled.json").exists():return get(proof/"settled.json")
            candidate=get(old.home/"rounds"/f"{number:05d}"/"candidate.json")
            qualification=get(old.home/"rounds"/f"{number:05d}"/"qualification.json")
            sample=get(old.home/"samples"/f"screen-e{number:05d}.json")
            from hybridrsi.evaluation.paired import PairedDecision
            gain=PairedDecision().screen(*sample["rows"])["screen_gain"]
            record=dict(id=candidate["identity"],parent=candidate["patch"]["parent"],
                        patch=candidate["patch"],gain=gain,evidence=digest(sample),
                        risk="legacy",qualification=digest(qualification),unconfirmed=True)
            search.immutable(proof/"deferred.json",record)
            life.journal.append("candidate_withdrawn",dict(status="deferred",phase="screen",
                 gain=gain,complete_marker=False,charged_seconds=sum(x["runtime_s"] or 0 for x in client.attempts(rid)),
                 decision_reason="migration; incomplete old confirmation, no new streak credit"),
                 number=f"{number:05d}",campaign=old.config["campaign"],identity=cached["request_id"])
            if life.status()["stage"]!="stopped":life.finish("stopped")
            old.state=old.runtime.load("state",old.state)
            old.save("stopped",current=None,retired_by=cached["request_id"])
            client.snapshot()
            atomic(proof/"settled.json",dict(status="archived",reservation=rid,promote=False,
                   qualification=qualification["checked_rank_rounds"],remaining=budget["remaining"]))
            print("archived",rid,round(gain,6),budget["remaining"])
