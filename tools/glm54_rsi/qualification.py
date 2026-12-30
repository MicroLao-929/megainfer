"""Independent CPU gates for physical bindings, measured sources and actual replay evidence."""
from __future__ import annotations
import json
import hashlib
from pathlib import Path
import subprocess
import sys


def read(p):return json.loads(p.read_text())


def require(ok,what):
    if not ok:raise ValueError(what)


def hash_file(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def records(file):return [json.loads(s) for s in file.read_text().splitlines()]


def commit(repo):return subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()


def bind_run(folder,repo,bins,expected=None):
    identities=[commit(repo/p) for p in [".","3rdparty/HybridInfer","3rdparty/megakernel"]]
    hashes=(folder/"versions").read_text().splitlines()
    require(identities==hashes[:3],"run checkout changed")
    if expected:require(identities==expected,"mismatched registered source")
    require(hash_file(folder/"manifest.sha256")==hash_file(bins/"manifest.sha256"),"wrong runtime")
    for cwd,f in [(folder,"sha256.txt"),(folder,"artifacts.sha256"),(bins,"manifest.sha256")]:
        subprocess.run(["sha256sum","--quiet","-c",f],cwd=cwd,check=True)
    # The generated worktree is never the authority for its own gate result.
    for root,rel in [("models","models"),("hybridinfer","3rdparty/HybridInfer/hybridinfer"),
                     ("blockrt","3rdparty/megakernel/python/blockrt"),
                     ("megakernel","3rdparty/megakernel/python/megakernel")]:
        for source in (folder/"source"/root).rglob("*.py"):
            original=repo/rel/source.relative_to(folder/"source"/root)
            require(hash_file(source)==hash_file(original),"source shadow differs from checkout")
    for r in range(8):
        path=folder/f"weight-audit-{r}"
        live={(root,offset) for task in read(path/"prefill.json")["tasks"] for _,root,offset in task[4]}
        refs=read(path/"bindings.json")
        bound={(vec[0],vec[1]) for vec in refs.values()}
        require(live==bound and len(bound)==2121 and len({k[0] for k in bound})==2043,"storage drift")
        for k,v in refs.items():
            i,_,suffix=k.partition(".")
            if i.isdigit() and 54<=int(i)<82:
                require(v[:2]==refs[str(int(i)-28)+"."+suffix][:2],"Loop2 copies")
        for step in read(path/"steps.json"):
            require(step["views"]==step["native_views"]==2121 and not step["extra"] and not step["unused"]
                    and step["bytes"]==52215884164,"weight storage count")
            m=step["memory"]
            require(0<m["peak"]<=m["device_total"] and m["device_used"]<=m["device_total"],"memory limit")
    return dict(versions=hashes,manifest=hash_file(folder/"manifest.sha256"),artifacts=hash_file(folder/"artifacts.sha256"))


def diagnostic(delta,gold):
    require((delta/"diagnostic_only").is_file(),"incomplete diagnostic")
    ref=read(gold/"c1.json")[8]
    previous=None
    checked=0
    for rank in range(8):
        trace=read(delta/f"trace-{rank}.json")
        require(trace["rank"]==rank and trace["token_ids"]==ref["ids"] and len(ref["ids"])==1024,
                "diagnostic IDs changed")
        require(len(trace["submissions"])==len(trace["rounds"]),"split target")
        rows=records(delta/f"delta-{rank}.jsonl")
        rounds=[x["round"] for x in rows]
        require(len(rounds)==len(set(rounds)) and {1,195,196,233,234}<=set(rounds),"missing sensitive steps")
        if previous is not None:require(previous==rounds,"sampling disagreement")
        previous=rounds
        for row in rows:
            require(not (row["kv"] or row["k_norm"] or any(row["first"]) or any(row["final"]) or row["sites"]),"hidden state or KV drift")
            require(len(row["gates"])==2 and all(not any(g[x]) for g in row["gates"] for x in ("x","candidate","beta","out")),"gate drift")
            checked+=1
    return checked


def verify(group,gold,repo,bins):
    delta,=group.glob("delta.*")
    limited=(group/"scope").exists() and (group/"scope").read_text().strip()=="delta"
    controls=[bind_run(delta,repo,bins)]
    hot=None
    if not limited:
        hot,=group.glob("hot.*")
        require((hot/"audited").exists() and read(hot/"hot-audit.json")["hot"],"hot validation missing")
        require(bind_run(hot,repo,bins)==controls[0],"different hot and diagnostic code")
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"benchmarks/glm54/full"))
    from audit_semantics import verify_schedule
    plan=(group/"plan").read_text().strip()
    queues=verify_schedule(delta,plan,diagnostic=True)
    result=dict(checked_rank_rounds=diagnostic(delta,gold),control=controls[0],hot=str(hot) if hot else None,plan=plan,queues=queues)
    if (bins/"examples/operators/glm54_combine_shared_add/glm54_combine_shared_add.o").exists():
        from device_sample import audit
        result["dispatch"]=[audit(delta,i) for i in range(8)]
        require(all(len(x["fused_hits"])==103 for x in result["dispatch"]),"missing device fusion evidence")
    return result


if __name__=="__main__":
    group,gold,repo,bins=map(Path,sys.argv[1:])
    result=verify(group,gold,repo,bins)
    (group/"qualification.json").write_text(json.dumps(result,indent=2))
    print("QUALIFIED",result["checked_rank_rounds"])
