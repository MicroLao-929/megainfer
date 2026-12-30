"""CPU side, inside the project container. Operates on pinned local Git objects only."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile

MAIN=Path(__file__).resolve().parents[2]
SUB=("3rdparty/HybridInfer","3rdparty/HybridRSI","3rdparty/megakernel","3rdparty/tpot41")
NESTED=tuple("3rdparty/megakernel/3rdparty/"+x for x in ("catlass","catlass_a5"))
LEGACY=(".",)+SUB+NESTED
MK_REPO="3rdparty/megakernel"
POOL_REPO="3rdparty/npu-pool-monitor"
REPOS=LEGACY+(POOL_REPO,)
sys.path.insert(0,str(MAIN/"3rdparty/HybridRSI"))
sys.path.insert(0,str(MAIN))
from tools.glm54_rsi.qualification import bind_run, verify as verify_qualification
from hybridrsi.experiment import _write
sys.path.insert(0,str(MAIN))
from hybridrsi.evaluation.paired import digest, require, noise_bound
from hybridrsi.workspace.git import materialize, snapshot
from hybridrsi.workspace.changes import stage as stage_set
from adapters.glm54 import scope
from hybridrsi.checkpoint.manifest import archive, inspect_manifest
from adapters.glm54.verification import read, native_identity, evidence, PROTOCOL


def sha(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def git(root,*args):
    return subprocess.check_output(["git","-C",str(root),*args],text=True).strip()


def revisions(root):
    return snapshot(root,REPOS)


def schedule(root):
    sub,relative,_=scope.resolve(scope.PLAN_FILE)
    folder=Path(root)/sub
    tree=git(folder,"ls-tree","HEAD","--",relative)
    if not tree:
        return scope.queue_plan(None)
    if not tree.startswith("100644 blob "):
        raise ValueError("invalid schedule entry")
    return scope.queue_plan(git(folder,"show","HEAD:"+relative))


def api_profile(root):
    files=("benchmarks/glm54/full/activation.py","benchmarks/glm54/full/graph_recipes.py",
           "3rdparty/HybridInfer/hybridinfer/backends/vllm_ascend/glm54/hot.py",
           "3rdparty/HybridInfer/hybridinfer/backends/vllm_ascend/glm54/kv.py","benchmarks/glm54/full/rank_channel.py",
           "benchmarks/glm54/full/weight_audit.py","benchmarks/glm54/probe.py",
           "tools/glm54_rsi/adaptive.sh","tools/glm54_rsi/batch.py","adapters/glm54/admission.py",
           "3rdparty/HybridRSI/hybridrsi/evaluation/adaptive.py",
           "3rdparty/HybridInfer/hybridinfer/core/resident.py","benchmarks/glm54/full/device_sample.py","benchmarks/glm54/full/delta.py",
           "tools/glm54_rsi/qualification.sh","benchmarks/glm54/full/register_external.py","benchmarks/glm54/full/build.sh",
           "benchmarks/glm54/full/audit_semantics.py","benchmarks/glm54/full/audit_hot.py",
           "benchmarks/glm54/full/arms.sh","benchmarks/glm54/full/target.sh",
           "benchmarks/glm54/full/official.py","benchmarks/glm54/full/official.sh",
           "benchmarks/glm54/full/audit_target.py","benchmarks/glm54/full/audit_stream.py",
           "benchmarks/glm54/verify.py","benchmarks/glm54/workload.py",
           "benchmarks/glm54/full/bench_local.py","benchmarks/glm54/progress.py","benchmarks/glm54/full/service_identity.py",
           "3rdparty/HybridRSI/hybridrsi/evaluation/paired.py",
           "adapters/glm54/verification.py","tools/glm54_rsi/qualification.py")
    return {p:sha(root/p) for p in files}


def detached_workspace(root, dest, pins, branch):
    if set(pins) not in (set(LEGACY),set(REPOS)):
        raise ValueError("unknown checkout layout")
    return materialize(root,dest,pins,branch,allowed_parent=MAIN.parent)


def checkpoint(home, name, data, direct, build, hot, pair, budget, fx, calibration):
    """Only after the caller has checked terminal pool receipts."""
    require(re.fullmatch("[a-zA-Z0-9_-]+",name),"bad checkpoint name")
    c0=home/"checkpoints"/name
    if (c0/"checkpoint.json").exists():
        saved=verify_checkpoint(c0)
        if saved["pins"] != revisions(MAIN):
            raise ValueError("checkpoint name belongs to a different stack")
        return saved
    r=revisions(MAIN)
    require(read(hot/"hot-audit.json")["hot"] is True and (hot/"audited").is_file(),"missing hot evidence")
    require((pair/"complete").is_file(),"partial pair")
    dataset=native_identity(data)
    require((direct/"complete").is_file(),"incomplete direct control")
    for ref_dir in (direct,data):
        subprocess.run(["sha256sum","--quiet","-c","sha256.txt"],cwd=ref_dir,check=True)
    sys.path.insert(0,str(MAIN/"benchmarks/glm54"))
    from compare import compare
    cmp=compare(data,direct)
    require(cmp["token_parity"] and cmp["total"]==16384,"wrong control")
    # Only the Windows control plane may have moved since device measurement.
    # Reject every change to the harness, GPU/NPU sources or submodule pins.
    measured=(next(pair.glob("stream.*"))/"versions").read_text().splitlines()[0]
    def same_engine(commit, *, switching=False):
        if commit!=r["."]:
            changed=git(MAIN,"diff","--name-only",commit,r["."]).splitlines()
            # The standalone stream analyzer is not imported by hot_trial or audit_hot.
            # Recompute the complete switch checks below from the raw eight-rank evidence.
            require(all(p.startswith("tools/glm54_rsi/") or
                        switching and p=="benchmarks/glm54/full/audit_stream.py" for p in changed),
                    "engine changed after measurement")
    same_engine(measured)
    order=[line.split()[1] for line in (pair/"order").read_text().splitlines()]
    require(sorted(order)==["native","stream"],"C0 must contain exactly one paired control")
    report=pair_report(pair,data,["native" if k=="native" else "candidate" for k in order],
                         ["native" if k=="native" else measured for k in order])
    controls=pair_report(calibration,data,["incumbent"]*6,[measured]*6)
    bound=noise_bound(list(zip(controls[::2],controls[1::2],strict=True)))
    require(0<=bound<1,"A/A noise cannot be established")
    require(0<budget["used_seconds"]<172800 and budget["budget"]==172800,"budget accounting")
    ids={j["id"] for j in budget["jobs"] if j["status"]=="done" and j["last_exit_code"]==0}
    require(all((q/"receipt").read_text().splitlines()[0] in ids for q in (hot.parent,pair,calibration)),"no lease proof")
    require((build/"complete").exists(),"unverified build")
    for candidate in (hot,next(pair.glob("stream.*")),*calibration.glob("stream.*")):
        require(sha(candidate/"manifest.sha256")==sha(build/"src/output/manifest.sha256"),"measurement/runtime drift")
        versions=(candidate/"versions").read_text().splitlines()
        same_engine(versions[0],switching=candidate==hot)
        require(versions[1:3]==[r[SUB[0]],r[MK_REPO]],"wrong version")
        subprocess.run(["sha256sum","--quiet","-c","sha256.txt"],cwd=candidate,check=True)
        subprocess.run(["sha256sum","--quiet","-c","artifacts.sha256"],cwd=candidate,check=True)
    sys.path.insert(0,str(MAIN/"benchmarks/glm54/full"))
    from audit_hot import evaluate as reevaluate_switches
    require(reevaluate_switches(hot,data)==read(hot/"hot-audit.json"),"hot audit not reproducible")
    if (hot/"strategy.json").is_file():
        require(sha(hot/"strategy.json")==sha(home/"book/strategy.json"),"unexpected policy version")
    else:raise ValueError("missing strategy evidence")
    require((build/"revision").read_text().strip()==r["3rdparty/megakernel"],"stale MK build")
    require((hot.parent/"complete").is_file(),"incomplete switch group")
    c0.mkdir(parents=True,exist_ok=True)
    pins=archive(MAIN,c0,r,f"{home.name}-{name}","megainfer")
    out=build/"src/output"
    subprocess.run(["sha256sum","--quiet","-c","manifest.sha256"],cwd=out,check=True)
    assets=[data/"inputs.json",data/"glm.jsonl",data/"c1.json",direct/"revisions",
            build/"revision",hot/"hot-audit.json",pair/"receipt",fx/"libglm54_shmem.so"]
    assets.extend([home/"book/strategy.json",home/"book/glm54_policy.py",hot/"strategy.json"])
    for path in (hot, *calibration.glob("stream.*"), *[d for d in pair.iterdir() if d.is_dir() and (d/"complete").exists()]):
        for glob in ("*.json","*.jsonl","weight-audit-*/*.json","*.sha256","versions","sha256.txt"):
            assets.extend(path.glob(glob))
    assets.extend(direct.glob("rank-?.jsonl"))
    assets.extend(sorted(out.rglob("*.so")))
    assets.extend(sorted(out.rglob("*.o")))
    assets.append(out/"manifest.sha256")
    for folder in ["damp","rms","compile_linear.pCPQhwFt","compile_gmm.qDeTfkt5","compile_linear.fOGL3AQu","compile_linear.rRlnQz2R"]:
        d=fx/folder
        assets.append(d/("report.json" if folder.startswith("compile_gmm") else "linear.json"))
        assets.extend(sorted((d/"opp/static_kernel/ai_core").rglob("*.o")))
    manifest={str(p):sha(p) for p in assets}
    deployment=read(home/"book/deployment.json")
    doc=dict(pins=r,dataset=dataset,noise=bound,calibration=controls,protected=api_profile(MAIN),protocol=PROTOCOL,
             native=str(data),direct=str(direct),budget=budget,benchmark=report,runtime=str(out),measured=measured,
             bundles=pins,assets=manifest,deployment=deployment,build=str(build),
             engine=r["."],strategy=r[SUB[1]],name=name)
    doc.update(schema_version=2,tool_repos=[POOL_REPO],origin="newly_adapted")
    _write(c0/"checkpoint.json",dict(doc,checksum=digest(doc)))
    return verify_checkpoint(c0)


def verify_checkpoint(c0):
    doc=read(c0/"checkpoint.json")
    inspect_manifest(doc)
    sign=doc.pop("checksum")
    require(sign==digest(doc),"changed C0")
    require(api_profile(MAIN)==doc["protected"] and PROTOCOL==doc["protocol"],"changed trusted policy")
    for k,v in doc["deployment"].items():require(sha(k)==v,"deployment drift "+k)
    for k,v in doc["assets"].items():require(sha(k)==v,"asset drift "+k)
    for k,v in doc["bundles"].items():require(sha(c0/k)==v,"bad bundle")
    return dict(path=str(c0),checksum=sign,pins=doc["pins"],runtime=doc["runtime"])


def read_native(path):
    import shlex
    flags=shlex.split((path/"command.sh").read_text())
    require(flags[flags.index("--tensor-parallel-size")+1]=="8" and
            flags[flags.index("--data-parallel-size")+1]=="1" and
            "--enable-expert-parallel" in flags and "--no-enable-prefix-caching" in flags,
            "native topology or prefix setting changed")
    spec=json.loads(flags[flags.index("--speculative-config")+1])
    graph=json.loads(flags[flags.index("--compilation-config")+1])
    require(spec["num_speculative_tokens"]==7 and spec["method"]=="mtp" and
            graph["cudagraph_mode"]=="FULL_DECODE_ONLY","native serving mode drift")
    return (path/"revisions").read_text().splitlines()[-2:]


def commit_at(root):
    return git(root,"rev-parse","HEAD")


def pair_report(group,gold,roles,fingerprints,*,cases=None,wire_source=None):
    require((group/"complete").is_file(),"missing set completion")
    ordered=(group/"order").read_text().splitlines()
    paths=sorted([x for x in group.iterdir() if x.is_dir() and (x/"complete").exists()],
                 key=lambda x:(x/'complete').stat().st_mtime_ns)
    host=(group/'host').read_text().strip()
    lease=(group/'receipt').read_text().strip().splitlines()
    require(len(lease)==2 and lease[0]!="unknown","no receipt")
    result=[]
    for entry,path,role,fp in zip(ordered,paths,roles,fingerprints,strict=True):
        kind=entry.split()[1]
        require(kind==("native" if role=="native" else "stream"),"arm role")
        require(path.name.startswith("native-tp8." if kind=="native" else "stream."),"arm order")
        if role!="native":
            require(sha(path/"manifest.sha256")==sha(Path(entry.split()[3])/"manifest.sha256"),"runtime manifest changed")
            repo,bins=map(Path,entry.split()[2:4])
            require(commit_at(repo)==fp,"engine checkout mismatch")
            require(api_profile(repo)==api_profile(MAIN),"verification policy changed")
            build=bind_run(path,repo,bins)
            versions=(path/"versions").read_text().splitlines()
            for sub,pin in zip(SUB[:1]+SUB[2:3],versions[1:3],strict=True):
                require(git(repo,"rev-parse","HEAD:"+sub)==pin,"runtime gitlink drift")
            require(versions[0]==fp,"wrong measured source")
            subprocess.run(["sha256sum","--quiet","-c","sha256.txt"],cwd=path,check=True)
            subprocess.run(["sha256sum","--quiet","-c","artifacts.sha256"],cwd=path,check=True)
        record=evidence(path,gold,role,fp,host,":".join(lease),cases=cases,wire_source=wire_source)
        if role!="native" and (group/"settings").exists():
            from benchmarks.glm54.full.audit_semantics import verify_schedule, validate_load
            plan=entry.split()[4]
            record.update(plan=plan,queues=verify_schedule(path,plan))
            for q in record["queues"]:
                rank=q["rank"]
                info=read(path/f"target-{rank}.json")
                names=[n for n in ("glm54_shared_add","glm54_shared_add_b","glm54_combine_shared_add") if info["ops"].get(n)]
                if info["ops"].get("glm54_combine_shared_add"):
                    ids=read(path/f"identity-{rank}.json")["op_names"]
                    q["fused_sites"]=[i for i,v in enumerate(ids) if v=="glm54_combine_shared_add"]
                    q["topology"]=hashlib.sha256(json.dumps(ids).encode()).hexdigest()
                if names:
                    q["objects"]=validate_load((path/f"rank-{rank}.log").read_text(errors="replace"),bins,names)
        if role!="native":
            record["build"]=build
            record["timing_sha"]=sha(path/"official.json")
            record["stream_sha"]=sha(path/"stream-audit.json")
        else:
            revision=read_native(path)
            record["deployment"]=revision
        result.append(record)
    return result


# The controller issues relative paths only, never command strings.
ROOTS={
    "infer":"3rdparty/HybridInfer/hybridinfer/backends/vllm_ascend/glm54",
    "mk":"3rdparty/megakernel/python/blockrt/models/glm54",
    "ops":"3rdparty/megakernel/examples/operators",
}
FILES=("infer/mtp.py","infer/rank.py","infer/target_backend.py",
       "mk/moe.py","mk/dense.py","mk/reuse.py","mk/qsfa.py","mk/router.py","mk/attention.py",
       "mk/mrope.py","mk/target.py","mk/damp.py","mk/entry.py","mk/attention_output.py")


def codefile(root,name):
    key,relative=name.split("/",1)
    require(name in FILES or (key=="ops" and re.fullmatch(r"glm54_[a-z_]+/register/op_kernel/glm54_[a-z_]+[.]cpp",relative)),"path")
    directory=(root/ROOTS[key]).resolve()
    f=directory/relative
    require(directory.is_relative_to(root.resolve()) and f.resolve()==f and f.is_file(),"source path")
    return f


def review_patch(content,patch):
    import ast
    a,b=patch["old"],patch["new"]
    require(0<len(a)<=5000 and 0<len(b)<=6000 and a!=b and content.count(a)==1,"ambiguous or missing context")
    changed=content.replace(a,b,1)
    # Keep the gate implementation out of the generated replacement.
    forbidden=("import ","__","eval(","exec(","os.","sys.","open(","subprocess","ctypes","pathlib","requests.",
               "shutil","socket","system(","dlopen","getenv","getattr(","setattr(","globals(","locals(",
               "copy_(",".clone(",".contiguous(",".data_ptr(",".storage(",".weight.","os.environ",
               "weight_audit","synchronize(",".pages.commit(",".verify_target(",".all_reduce(","torch.equal(",
               "readback(","require_session(",".validate(",".graph.run(",".weights.","assert ","raise ",
               "#include","#define","reinterpret_cast","malloc(","memcpy(","launch_kernel")
    for kw in forbidden:
        require(a.count(kw)==b.count(kw) and (kw not in b or all(l in a.splitlines() for l in b.splitlines() if kw in l)),
                "protected operation changed: "+kw)
    if patch["file"].endswith(".py"):
        tree=ast.parse(changed)
        orig=ast.parse(content)
        top=lambda node:[ast.dump(n) for n in node.body if not isinstance(n,(ast.FunctionDef,ast.ClassDef))]
        require(top(tree)==top(orig),"top-level edits not allowed")
        def names(node):
            return {(type(n).__name__,n.name) for n in ast.walk(node) if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
        require(names(tree)==names(orig),"public surface changed")
        calls=lambda root:{ast.unparse(n.func) for n in ast.walk(root) if isinstance(n,ast.Call)}
        require(calls(tree)-calls(orig)<=set(("torch.cat","torch.stack","torch.empty_like","torch.empty","torch.argmax",
                    "torch.where","torch.sum","torch.arange","torch.add","torch.mul","torch.maximum",
                    "len","range","min","max","int","tuple","list","zip","enumerate")),
                "unreviewed call site")
    return changed


def stage_candidate(dest,pins,patch):
    path=codefile(dest,patch["file"])
    parent=SUB[0] if patch["file"].startswith("infer/") else MK_REPO
    rel=path.relative_to(dest/parent).as_posix()
    old=git(dest/parent,"show",pins[parent]+":"+rel)
    require(sha(path)==patch["before_sha"],"source drift")
    require(revisions(dest)==pins,"wrong base")
    content=path.read_text()
    require(old==content.strip(),"working copy differs from base")
    text=review_patch(content,patch)
    path.write_text(text)
    git(dest/parent,"diff","--check","--",rel)
    git(dest/parent,"commit","-m","GLM54: "+patch["why"][:140],"--",rel)
    git(dest,"commit","-m","Pin independently built GLM54 trial","--",parent)
    require(api_profile(MAIN)==api_profile(dest),"protected harness changed")
    return dict(pins=revisions(dest),source=sha(path),needs_build=patch["file"].endswith(".cpp"))


def where(payload):
    root=Path(payload["dest"]).resolve()
    require(root.is_relative_to(MAIN.parent/"worktrees/glm54-rsi"),"not an experimental tree")
    return root


def main(payload):
    action=payload["action"]
    if action=="record_anchor":
        from batch import record_anchor
        return record_anchor(payload["contract"],Path(payload["group"]),payload["job"])
    if action=="segment_report":
        from batch import check_segment
        return check_segment(payload["part"],Path(payload["group"]),payload["job"])
    if action=="wire_references":
        from batch import precision_ref
        spec=payload["contract"]
        versions=[spec["current"],*spec["candidates"]]
        return {str(i):digest(proof) for i in payload["slots"]
                if (proof:=precision_ref(spec,payload["environment"],versions[i]))}
    if action=="cached_native":
        from batch import native_cache
        return native_cache(payload["contract"],payload["environment"],payload["baseline"]) or {}
    if action=="segment_anchor":
        from batch import check_segment,save_anchor
        group=Path(payload["group"])
        part=payload["part"]
        result=payload["item"]
        verified=check_segment(part,group,payload["job"])
        environment=verified["environment"]
        anchor=result["anchor"]
        require(verified["rows"]==[anchor["native"]] and anchor["scope"]==digest(environment)
                and all(r["host"]==environment["host"] for r in result["rows"]),"invalid native anchor")
        return save_anchor(part["contract"],environment,result,anchor,payload["job"]["id"])
    if action=="adaptive_report":
        from batch import check_batch
        return check_batch(payload["contract"],Path(payload["group"]),payload["job"])
    if action=="pins":
        root=where(payload) if payload.get("dest") else MAIN
        # A restored historical checkout has no tool gitlink.
        names=REPOS if git(root,"ls-tree","HEAD",POOL_REPO) else LEGACY
        return snapshot(root,names)
    if action=="runtime_binding":
        dest=where(payload)
        require(revisions(dest)==payload["pins"],"binding source changed")
        bins=Path(payload["bins"])
        require(bins.resolve()==bins and bins.is_dir(),"invalid binary path")
        subprocess.run(["sha256sum","-c","--quiet","manifest.sha256"],cwd=bins,check=True)
        require(api_profile(dest)==api_profile(MAIN),"verification policy drift")
        from adapters.glm54.admission import descriptor
        choice=dest/"models/glm54/assembly.json"
        v=descriptor(choice.read_bytes() if choice.is_file() else None,schedule(dest))
        from benchmarks.glm54.full.graph_recipes import recipe_id
        recipe=recipe_id(dest)
        return dict(plan=v["queue"],variant=v,recipe=recipe,manifest=sha(bins/"manifest.sha256"),policy=digest(api_profile(dest)))
    if action=="qualification":
        dest=where(payload)
        require(revisions(dest)==payload["pins"],"candidate pins changed")
        folder=Path(payload["group"])
        require((folder/"complete").exists(),"incomplete qualification")
        report=verify_qualification(folder,Path(payload["gold"]),dest,Path(payload["bins"]))
        require(report==read(folder/"qualification.json"),"qualification evidence drift")
        require(report["plan"]==schedule(dest),"qualification verified a different schedule")
        require(bool(report["hot"])==(payload.get("scope","full")=="full"),"incomplete qualification")
        return report
    if action=="binary":
        root=Path(payload["root"])
        hits=[item for item in root.glob("model.*/revision") if item.read_text().strip()==payload["revision"]
              and (item.parent/"complete").exists() and (not payload.get("project") or (item.parent/"project-revision").read_text().strip()==payload["project"])]
        require(len(hits)==1,"build revision not unique")
        result=hits[0].parent/"src/output"
        subprocess.run(["sha256sum","-c","--quiet","manifest.sha256"],cwd=result,check=True)
        return str(result)
    if action=="recover_stage":
        root=where(payload)
        pins=revisions(root)
        patch=payload["patch"]
        require(git(root,"rev-parse","HEAD^")==payload["pins"]["."],"candidate has wrong parent")
        f=codefile(root,patch["file"])
        sub=SUB[0] if patch["file"].startswith("infer/") else MK_REPO
        require(git(root/sub,"rev-parse","HEAD^")==payload["pins"][sub],"candidate wrong module")
        rel=f.relative_to(root/sub).as_posix()
        old=subprocess.check_output(["git","-C",str(root/sub),"show",payload["pins"][sub]+":"+rel]).decode()
        require(f.read_text()==review_patch(old,patch),"mismatched candidate")
        require(api_profile(root)==api_profile(MAIN),"protected harness changed")
        return dict(pins=pins,source=sha(f),needs_build=patch["file"].endswith(".cpp"))
    if action in ("catalog","read_sources","change_set"):
        root=where(payload)
        pins=payload["pins"]
        if action=="change_set":
            patch=payload["patch"]
            require(patch.get("schema_version")==2,"unsupported patch version")
            result=stage_set(root,pins,patch,scope.resolve,recover=payload.get("recover",False))
            require(api_profile(root)==api_profile(MAIN),"trusted files changed")
            result.update(plan=schedule(root))
            return result
        require(revisions(root)==pins,"wrong source fingerprint")
        if action=="catalog":return scope.catalog(root)
        return {name:dict(content=scope.location(root,name).read_bytes().decode(),
                          sha=sha(scope.location(root,name))) for name in payload["files"]}
    if action=="sources":
        root=where(payload)
        require(revisions(root)==payload["pins"],"wrong source fingerprint")
        return {name:dict(content=codefile(root,name).read_text(),sha=sha(codefile(root,name))) for name in payload["files"]}
    if action=="stage":return stage_candidate(where(payload),payload["pins"],payload["patch"])
    if action=="summary":
        folder=Path(payload["group"])
        items=payload.get("measurements")
        samples=[Path(item) for item in items] if items else [item for item in folder.glob("stream.*")
                 if (item/"versions").read_text().splitlines()[0]==payload.get("version",(item/"versions").read_text().splitlines()[0])]
        require(samples and len(samples)==payload.get("arms",1),"ambiguous profile version")
        if items:
            require(all(x.resolve().is_relative_to(folder.resolve()) for x in samples),"external sample")
        item=samples[0]
        indices=payload.get("cases") or list(range(16))
        from benchmarks.glm54.full.official import SCREEN, FULL
        require(tuple(indices) in (FULL,SCREEN),"unsupported summary size")
        count=len(indices)
        half=count//2
        data=[json.loads(l) for l in (item/"stream-0.jsonl").read_text().splitlines()][-count:]
        require([x["index"] for x in data]==indices,"summary input order")
        if len(samples)>1:
            traces=[[json.loads(l) for l in (x/"stream-0.jsonl").read_text().splitlines()][-count:] for x in samples]
            require(all([r["index"] for r in arm]==indices for arm in traces),"mixed samples")
            for i,row in enumerate(data):
                require(all(z[i]["rounds"]==row["rounds"] for z in traces),"candidate trace mismatch")
                row["decode_ms"]=sum(z[i]["decode_ms"] for z in traces)/len(samples)
                row["submissions"]=[(n,sum(z[i]["submissions"][j][1] for z in traces)/len(samples))
                                    for j,(n,_) in enumerate(row["submissions"])]
        return dict(requests=len(data),rounds=sum(len(r["rounds"]) for r in data),
                    stage_by_input={str(size):dict(
                        worker_ms=sum(x["decode_ms"] for x in data[offset:offset+half])/(half*1023),
                        target_ms=sum(t for x in data[offset:offset+half] for _,t in x["submissions"])/(half*1023),
                        non_target_ms=sum(x["decode_ms"]-sum(t for _,t in x["submissions"]) for x in data[offset:offset+half])/(half*1023),
                        mean_commit=half*1023/sum(len(x["rounds"]) for x in data[offset:offset+half]))
                        for size,offset in ((512,0),(2048,half))},
                    replay_ms_per_token=sum(t for r in data for _,t in r["submissions"])/(count*1023),
                    worker_tpot_ms=sum(r["decode_ms"] for r in data)/(count*1023),
                    accepted=sum(e[2] for r in data for e in r["rounds"]),
                    output_identity=read(item/"stream-audit.json")["exact_tokens"])
    if action=="hot_folder":
        folder=Path(payload["group"])
        require((folder/"complete").exists() and (folder/"host").read_text().strip()==payload["host"],"bad switch job")
        h,=folder.glob("hot.*")
        require((h/"audited").exists() and read(h/"hot-audit.json")["hot"],"no hot audit")
        return str(h)
    if action=="measured":
        stream,=Path(payload["group"]).glob("stream.*")
        return (stream/"versions").read_text().splitlines()[0]
    if action=="report":return pair_report(Path(payload["group"]),Path(payload["gold"]),payload["roles"],payload["versions"])
    if action=="verify":return verify_checkpoint(Path(payload["c0"]))
    if action=="freeze":
        return checkpoint(Path(payload["home"]),payload["name"],*(Path(payload[k]) for k in
                          ("gold","direct","build","hot","pair")),payload["budget"],Path(payload["assets"]),Path(payload["calibration"]))
    if action=="tree":
        return detached_workspace(MAIN,Path(payload["dest"]),payload["pins"],payload["branch"])
    raise ValueError("unknown action")


if __name__=="__main__":
    print(json.dumps(main(json.load(sys.stdin)),separators=(",",":")))
