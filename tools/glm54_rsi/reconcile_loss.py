"""Resolve an interrupted screen only when its frozen graph was independently rejected."""
from pathlib import Path
import sys
import json
from budget import get,atomic,exclusive,event,Blocked
from controller import Campaign
from hybridrsi.glm54 import digest, require


def reconcile(c,folder):
    root=c.home
    n=c.state["round"]+1
    d=root/"rounds"/f"{n:05d}"
    task_id=c.state["current"]
    b=c.pool.snapshot()
    task,=[j for j in b["jobs"] if j["id"]==task_id]
    require(task["task_key"]==c.pool.prefix+f"screen-e{n:05d}" and task["status"]=="failed",
            "not the current failed screen")
    require(c.state["stage"]=="blocked" and task["last_exit_code"]==255,"unexpected terminal state")
    trial=get(d/"staged.json")
    proposal=get(d/"candidate.json")
    parent=c.state["best"]["pins"]["."]
    require(proposal["patch"]["parent"]==parent,"changed head")
    require(folder.startswith(c.prefix+"/experiments/set.") and "/stream." in folder,"bad arm")
    group=folder.rsplit("/",1)[0]
    require(c.bridge.read(group+"/receipt").decode().splitlines()==[task_id,str(task["attempts"])],"stale attempt")
    require(c.bridge.read(group+"/order").decode().splitlines()[-1].split()[2]==trial["repo"],"not candidate arm")
    require(c.bridge.read(folder+"/versions").decode().splitlines()[0]==trial["pins"]["."],"unmatched commit")
    sys.path.insert(0,str(root/"mirror/benchmarks/glm54/full"))
    from audit_target import check_graph
    from compare import validate_rounds
    import io,tarfile,shlex
    buf=c.bridge.shell("cd "+shlex.quote(folder)+"; tar -czf - target-?.json identity-?.json stream-?.jsonl c1.json inputs.json")
    with tarfile.open(fileobj=io.BytesIO(buf)) as bundle:
        def data(f):return bundle.extractfile(f).read()
        gold=c.bridge.json(c.config["gold"]+"/c1.json")
        reqs=json.loads(data("inputs.json"))
        wire=json.loads(data("c1.json"))
        require(len(gold)==len(reqs)==len(wire)==16,"short request list")
        failures=[]
        for r in range(8):
            real=json.loads(data(f"target-{r}.json"))
            identity=json.loads(data(f"identity-{r}.json"))
            require(real["ops"].get("glm54_shared_add_b")==103 and
                    identity["op_names"].count("glm54_shared_add_b")==103,"missing actual dispatch")
            records=[json.loads(t) for t in data(f"stream-{r}.jsonl").splitlines()]
            for i,(row,base,http) in enumerate(zip(records,gold,wire,strict=True)):
                require(row["rank"]==r and row["index"]==i and
                        len(base["ids"])==1024 and row["token_ids"]==base["ids"]==http["ids"] and
                        row["input_digest"]==base["input_digest"]==http["input_digest"],"ID mismatch")
                validate_rounds(row,len(reqs[i]),1024,7)
            try:check_graph(real,106,root/"mirror/benchmarks/glm54")
            except ValueError as exc:failures.append(str(exc))
        require(failures==["glm54_shared_add coverage None != 103"]*8,"missing independent rejection")
    verdict=dict(promote=False,reached=False,phase="failed-screen",verified_performance=False,
        reservation=task_id,exit=255,folder=folder,identity=proposal["identity"],parent=parent,
        tested=trial["pins"]["."],matched=16384,graph_rejections=failures,
        reason="B is outside frozen 103x shared_add coverage. Incomplete timing from a lost connection. Do not retry this switch; choose a different source location.")
    atomic(d/"decision.json",verdict)
    event(root/"history.jsonl",op="independent_rejection",**verdict)
    c.record(n,proposal,verdict)
    print("Rejected unsupported B. No timing claim. Preserved incumbent",parent)


if __name__=="__main__":
    c=Campaign(Path(sys.argv[1]))
    with exclusive(c.home/"control.lock"):
        reconcile(c,sys.argv[2])
