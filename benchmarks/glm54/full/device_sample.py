"""One independent replay from the qualification run, never a timed request."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


def require(ok,why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def decode(folder,rank):
    """Match the static runtime's operator table, actual dispatch IDs and graph ID."""
    root=Path(folder)/"physical"/str(rank)
    meta,=root.glob("device_*/worker_*/metadata/profile_static_*.json")
    record=read(root/"identity.json")
    log=(Path(folder)/f"rank-{rank}.log").read_text(errors="replace")
    queues=re.findall(r"GLM_QUEUE (\d+) (base|stagger) ([0-9a-f]+) (\d+)",log)
    data=read(meta)
    require(record["rank"]==rank==data["device_id"] and record["pid"]==data["pid"],"wrong diagnostic process")
    require(data["mode"]=="static" and data["core_count"]==96 and data["block_dim"]==32,"not static TP8 A5")
    session=data["graph_id"]
    require(len(queues)==1 and int(queues[0][0])==session==record["session"],"foreign graph")
    def path(k):
        obj=(meta.parent/data["files"][k]).resolve()
        require(obj.is_relative_to(meta.parent.parent.resolve()) and obj.is_file(),"invalid profile path")
        return obj
    raw=path("aicore")
    clock=data["clock_mhz"]
    require(clock>0 and float(path("clock").read_text())==clock,"clock mismatch")
    names=path("ops").read_text().splitlines()
    captured=record["ops"]
    require(len(names)==len(captured) and len(names)>0,"device and capture counts differ")
    graph=read(path("sync_graph"))
    require(graph["graph_id"]==session and len(graph["queue_offsets"])==97,"missing physical schedule")
    require(len(graph["queue_tiles"])==int(queues[0][3]),"unexpected tile count")
    seen=Counter()
    duration=Counter()
    timepoints={}
    tasks={}
    with raw.open() as events:
        for line in events:
            kind,core,tag,_,lane,start,ticks,gid=line.split()
            require(kind=="X" and core in ("aic_op","aiv_op") and int(gid)==session,"unexpected trace event")
            idx,marker=map(int,tag.split("_"))
            # The host export reserves [65536,131072) for actual child calls.
            if not 65536<=marker<131072:
                continue
            require(0<=idx<len(names) and 0<=int(lane)<96 and int(ticks)>0,"invalid executable task")
            seen[idx]+=1
            duration[idx]+=int(ticks)
            start=int(start)
            a,b=timepoints.get(idx,(start,start))
            timepoints[idx]=(min(a,start),max(b,start+int(ticks)))
            tile=idx,marker-65536
            tasks[tile]=max(tasks.get(tile,0),int(ticks))
    require(set(seen)==set(range(len(names))),"one or more operators never dispatched")
    return dict(session=session,rank=rank,names=names,ops=captured,clock=clock,hits=seen,duration=duration,
                graph=graph,task_ticks=tasks,spans=timepoints,
                receipts={k:digest(path(k)) for k in ["aicore","sync_graph","ops","clock"]})


def audit(folder,rank):
    data=decode(folder,rank)
    total=Counter()
    count=Counter()
    for index,op in enumerate(data["ops"]):
        name=re.sub(r"_[0-9a-f]{8}$","",op)
        total[name]+=data["duration"][index]
        count[name]+=data["hits"][index]
    # Sum of child busy times, including overlap. Never compare this figure to service TPOT.
    return dict(session=data["session"],rank=rank,node_count=len(data["ops"]),
                fused_hits=[i for i,op in enumerate(data["ops"]) if op=="glm54_combine_shared_add"
                            and data["names"][i].startswith(op) and data["hits"][i]>0],
                evidence=data["receipts"],tasks=sum(data["hits"].values()),
                topology=hashlib.sha256(json.dumps(data["ops"]).encode()).hexdigest(),
                child_busy_us={name:round(t/data["clock"],4) for name,t in total.most_common(16)})


def simulate(folder,rank):
    """Replay measured tile child times. No claim about cross-rank waits or service TPOT."""
    from mk_sim import analyze
    data=decode(folder,rank)
    graph=data["graph"]
    offsets=graph["execution_offsets"]
    logical=graph["queue_offsets"]
    require(len(offsets)==len(logical)==97 and offsets[-1]==len(graph["execution_tasks"]),"lane mismatch")
    for i in range(96):
        actual=[t["op_id"] for t in graph["execution_tasks"][offsets[i]:offsets[i+1]] if not t["sync_only"]]
        expected=[graph["nodes"][j]["op_id"] for j in graph["queue_tiles"][logical[i]:logical[i+1]]]
        require(actual==expected,"device schedule differs from logical FIFO")
    active=set(graph["queue_tiles"])
    for i,node in enumerate(graph["nodes"]):
        require(node["id"]==i,"tile order")
        op=node["op_id"]
        if op==65535:
            node.update(family="sync",us=0)
            continue
        require(i in active and (op,node["tile_id"]) in data["task_ticks"],"missing per-tile timing")
        node["family"]=re.sub(r"_[0-9a-f]{8}$","",data["ops"][op])
        node["us"]=data["task_ticks"][(op,node["tile_id"])]/data["clock"]
    result=analyze(graph)
    return dict(rank=rank,clock_mhz=data["clock"],evidence=data["receipts"],tasks=len(graph["queue_tiles"]),
                lanes=result["lanes"],makespan_us=result["makespan_us"],path_length=len(result["critical_path"]),
                sensitivity=result["sensitivity"],reduction=result["reduction"])
