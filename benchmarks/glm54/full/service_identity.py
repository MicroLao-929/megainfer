"""Measure the loaded implementation from the serving process and its actual Session."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys


def filehash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capture(worker, folder, *, source_root=None):
    graph=worker.session.graph
    home=Path(os.environ["MEGA_KERNEL_HOME"]).resolve()
    modules={}
    loaded=set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        field=line.split()[-1]
        if not field.startswith("/") or ".so" not in field:continue
        path=Path(field).resolve()
        if path.is_relative_to(home):
            loaded.add(path)
    for name,module in list(sys.modules.items()):
        if not name.startswith(("models.","hybridinfer.","blockrt.","megakernel.")): continue
        path=getattr(module,"__file__",None)
        if not path:continue
        path=Path(path).resolve()
        if path.suffix==".py" and not path.is_relative_to((source_root or folder)/"source"):
            raise RuntimeError(f"import drift: {name} loaded from {path}")
        if path.is_file():modules[name]=str(path)
    actual={p.relative_to(home).as_posix():filehash(p) for p in loaded}
    pinned={s.split()[1]:s.split()[0] for s in (home/"manifest.sha256").read_text().splitlines()}
    if "lib/libmega.so" not in actual or any(k in pinned and pinned[k]!=v for k,v in actual.items()):
        raise RuntimeError("wrong resident binary")
    import blockrt.ops.cann_capture as cann
    children={str(Path(path)):filehash(Path(path)) for path,name in cann._BINARIES
              if Path(path).is_file()}
    layout=[dict(x._asdict()) for x in worker.session.plan]
    from audit_semantics import capture_graph
    data=dict(capture_edges=capture_graph(graph._nodes),pid=os.getpid(),rank=worker.rank,session=int(graph.graph_id),modules=modules,
              loaded=actual,children=children,layout=layout,
              op_names=[node.op_name for node in graph._nodes])
    (folder/f"identity-{worker.rank}.json").write_text(json.dumps(data,sort_keys=True))


def audit_identity(folder,rank,info):
    record=json.loads((folder/f"identity-{rank}.json").read_text())
    if record["rank"]!=rank or not record["session"] or not record["children"]:
        raise ValueError("wrong loaded instance")
    plan=record["layout"]
    physical=list(range(54))+list(range(26,78))
    if [s["index"] for s in plan]!=list(range(106)) or [s["physical"] for s in plan]!=physical:
        raise ValueError("logical layer or physical sharing drift")
    expected=["prelude"]*26+["loop1"]*28+["loop2"]*28+["coda"]*24
    if [s["section"] for s in plan]!=expected:
        raise ValueError("invalid loop boundary")
    if Counter(record["op_names"])!=info["ops"] or Counter(s["attention"] for s in plan)!=info["kinds"]:
        raise ValueError("runtime nodes do not match graph receipt")
    if any(plan[i]["anchor"]!=plan[i-28]["anchor"] for i in range(54,82)):
        raise ValueError("wrong Loop2 index anchors")
    libs={s.split()[1]:s.split()[0] for s in (folder/"manifest.sha256").read_text().splitlines()}
    if record["loaded"]["lib/libmega.so"]!=libs["lib/libmega.so"]:
        raise ValueError("wrong library")
    for path,sha in record["children"].items():
        if filehash(Path(path))!=sha:raise ValueError("changed AOT object")
    if "logical_spans" in info:
        from audit_semantics import verify_graph
        record["topology_digest"]=verify_graph(record,info)
    return record
