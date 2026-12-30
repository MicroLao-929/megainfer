"""Trusted single-lease executor and offline readback. No scheduler lives here."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from statistics import mean

import workspace as ws

P=ws.MAIN
BENCH=P/"benchmarks/glm54/full"
sys.path.insert(0,str(BENCH))
sys.path.insert(0,str(BENCH.parent))
from hybridrsi.store import atomic, get
from hybridrsi.evaluation import adaptive
from hybridrsi.evaluation.paired import require,digest
from adapters.glm54 import admission
from adapters.glm54.verification import PROTOCOL, native_identity, evidence
from audit_semantics import validate_load
from audit_stream import verify, check_wire
from official import read_report, FULL, SCREEN
from verify import post


def single(folder,pattern):
    item,=folder.glob(pattern)
    return item


def machine(spec):
    """All values used for native reuse come from the assigned container."""
    deploy=Path(spec["deployment"])
    weights=Path(os.environ["WEIGHT"]).resolve()
    sampler=os.environ.get("NPU_POOL_IMAGE_ID","")
    hashes={}
    for path in [Path("/usr/local/Ascend/driver/version.info"),
                 Path("/usr/local/Ascend/ascend-toolkit/latest/version.cfg"),
                 Path("/usr/local/Ascend/cann/latest/version.cfg"),
                 Path("/usr/local/Ascend/cann/opp/version.info"),
                 Path("/usr/local/Ascend/driver/lib64/driver/libascend_hal.so"),
                 Path("/etc/ascend_install.info"),deploy/"bin/env.sh",deploy/"bin/serve.py",
                 weights/"tokenizer.json",weights/"config.json",weights/"quant_model_description.json",
                 BENCH/"official.sh",BENCH/"bench_local.py",BENCH.parent/"run.sh",BENCH.parent/"verify.py"]:
        if path.is_file():hashes[str(path)]=ws.sha(path)
    index=weights/"quant_model_weights.safetensors.index.json"
    shards=sorted(weights.glob("*.safetensors"))
    require(shards and index.is_file(),"missing immutable model shards")
    files=[(x.name,x.stat().st_size,x.stat().st_mtime_ns,x.stat().st_ino) for x in shards]
    code=[]
    for directory in [deploy/"vllm",deploy/"vllm-ascend"]:
        diff=subprocess.check_output(["git","-C",str(directory),"diff","--no-ext-diff","HEAD","--"])
        code.append((ws.commit_at(directory),hashlib.sha256(diff).hexdigest()))
    ids=sorted((p.name,os.stat(p).st_rdev) for p in Path("/dev").glob("davinci[0-7]"))
    modules=[]
    for pkg in (deploy/"py"/"lib").glob("python*/site-packages/*dist-info/METADATA"):
        if pkg.parent.name.startswith(("torch","vllm","triton")):
            modules.append((pkg.parent.name,ws.sha(pkg)))
    detail=dict(image=sampler,host=os.environ["NPU_POOL_HOST"],config=hashes,
                packages=sorted(modules),cann=str(Path("/usr/local/Ascend/cann").resolve()),
                weights=digest([ws.sha(index),files]),code=code,cards=ids,
                protocol=PROTOCOL,observer=spec["observe"],dataset=spec["dataset"],
                sources=spec["policy"]["version"],python=str(Path(os.environ["PY"]).resolve()))
    detail["complete"]=bool(re.fullmatch("sha256:[a-f0-9]{64}",sampler) and len(ids)==8 and
                            any("driver/version.info" in k for k in hashes) and
                            any(k.endswith(("/version.cfg","/opp/version.info")) for k in hashes))
    return detail


def validate_version(item):
    repo=ws.where({"dest":item["repo"]})
    require(ws.revisions(repo)==item["pins"],"unlocked candidate")
    require(ws.api_profile(repo)==ws.api_profile(P),"changed validator")
    binding=ws.main(dict(action="runtime_binding",dest=str(repo),pins=item["pins"],bins=item["bins"]))
    require(binding==item["binding"] and binding["plan"]==item["plan"],"service identity changed")
    return repo


def variant_of(spec,version):
    v=dict(version["binding"]["variant"])
    if spec.get("rebuild"):
        v["builder"]=version["binding"]["recipe"]
        require(v["builder"],"unregistered recipe")
    return v


def workspace_receipt(log,session,*,closed):
    """Pair the managed pools by graph, pointer, and planned byte count."""
    entries=re.findall(r"MK_WORKSPACE (\d+) (allocate|release) (persistent|recyclable) (\d+) (\d+) (-?\d+)",log)
    summary={}
    for kind in ("persistent","recyclable"):
        calls=[(action,int(size),int(ptr),int(rc)) for gid,action,pool,size,ptr,rc in entries
               if int(gid)==session and pool==kind]
        require([x[0] for x in calls]==(["allocate","release"] if closed else ["allocate"]),
                "workspace lifetime mismatch")
        _,size,ptr,rc=calls[0]
        require((size>0)==(ptr!=0) and rc==0,"invalid pool allocation")
        if closed:require(calls[1][1:]==(size,ptr,0),"workspace release mismatch")
        summary[kind]=size
    return summary


def validate_recipe(folder,service,version,act,identity,queue,upload):
    from graph_recipes import SOURCES,signature,ALLOWED
    key=act["builder"]
    require(key and key==act["variant"]["builder"]==version["binding"]["recipe"]
            and act["mk_revision"]==version["pins"]["3rdparty/megakernel"],"wrong builder receipt")
    files=[(service/"source"/"recipes"/key/n).read_bytes() for n in SOURCES]
    require(signature(files)==key,"builder snapshot changed")
    hashes=tuple(hashlib.sha256(x).hexdigest() for x in files)
    idx=ALLOWED.index(hashes)
    expected=[("38abcd9942eb73f9c029fe96f0fdac4a666cba4dd39e571f679d70bce02d2348",
               "2ee12b842fb8da38","9356aa182c491bd8"),
              ("5254e40ec0f6b15536b566ee9f7b0beecf19ca0b4f49b28c1478a647ec0e08f4",
               "c6a9fe0584c720d4","6563611ddb8612b6")][idx]
    edges=hashlib.sha256(json.dumps(identity["capture_edges"],separators=(",",":")).encode()).hexdigest()
    require((edges,queue,upload)==expected and len(identity["capture_edges"])==3267,
            "hot graph differs from audited cold graph")
    return edges


def hot_compatible(a,b,*,rebuild=False):
    if a["bins"]!=b["bins"] or a["binding"]["manifest"]!=b["binding"]["manifest"]:
        return False
    parent=a["pins"]["."]
    root=Path(b["repo"])
    if ws.git(root,"rev-parse","HEAD^")!=parent:
        return False
    changed=ws.git(root,"diff","--name-only",parent,"HEAD").splitlines()
    if rebuild:
        from graph_recipes import FOLDER,recipe_id
        key="3rdparty/megakernel"
        old=a["binding"].get("recipe")
        new=b["binding"].get("recipe")
        if not old or not new or old==new or changed!=[key]:return False
        if old!=recipe_id(a["repo"]) or new!=recipe_id(b["repo"]):return False
        sub=root/key
        if ws.git(sub,"rev-parse","HEAD^")!=a["pins"][key]:return False
        rel=FOLDER.relative_to(key)
        return (set(ws.git(sub,"diff","--name-only",a["pins"][key],"HEAD").splitlines())==
                {str(rel/"dense.py"),str(rel/"moe.py")} and
                a["binding"]["variant"]==b["binding"]["variant"]=={"queue":"base","python":"cat"})
    return (bool(changed) and set(changed)<={"models/glm54/assembly.json","models/glm54/schedule.json"}
            and a["binding"]["variant"]!=b["binding"]["variant"])


def physical(folder,service,plan,variant,slot,seq,contract,prior,precision):
    """Bind each arm to the actual activated session and disjoint replay range."""
    results=[]
    ids=set()
    refs=get(Path(contract["gold"])/"c1.json")
    for rank in range(8):
        a=get(folder/f"activation-{rank}.json")
        seal=get(folder/f"sealed-{rank}.json")
        require(a['rank']==rank and a['sequence']==seq and a["slot"]==slot and
                a["contract_id"]==contract["contract_id"] and a["variant"]==variant,
                "wrong arm identity")
        require(a['selected']=="compose_"+variant["python"] and
                a["transaction"]["phase"]=="committed" and a["transaction"]["ticket"]==a["ticket"],
                "not activated")
        version=([contract["current"]]+contract["candidates"])[slot]
        require(a["version"]==version["pins"]["."],"foreign activation")
        previous=prior.get(rank)
        changed=not previous or previous["slot"]!=slot
        expected=([0,8] if slot==0 and previous else [0]) if changed else []
        require([x['index'] for x in a["checks"]]==expected and all(x['ok'] for x in a["checks"]),
                "missing activation checks")
        require(all(x["replays"]>0 and x["output_sha"]==digest(refs[x["index"]]["ids"])
                    for x in a["checks"]),"wrong quick-check tokens")
        require(a['probe_replays']==sum(x['replays'] for x in a["checks"]),"trial replay mismatch")
        if previous:
            need_build=(variant["queue"]!=previous["variant"]["queue"] or
                        variant.get("builder")!=previous["variant"].get("builder"))
            require((a["session"]!=previous["session"])==need_build,
                    "unexpected resident session replacement")
            require(a.get("kv") and a["kv"]==previous["kv"],"KV binding drift")
            require(a["resident"]==previous['resident'] and a["weight_id"]==previous["weight_id"]
                    and a["serial_base"]==previous["end"]["serial"],"resident or serial changed")
            require(a["generation"]==previous["generation"]+int(changed),"missing generation")
        else:
            require(a["generation"]==1 and a["serial_base"]==0,"invalid first arm")
        start=previous['end']['replays'] if previous and previous["session"]==a["session"] else 0
        require(a["replay_base"]==start+a["probe_replays"],"replayed or skipped intervals")
        log=(service/f"rank-{rank}.log").read_text(errors="replace")
        chunks=list(re.finditer(r"GLM_QUEUE (\d+) (base|stagger) ([0-9a-f]+) (\d+)",log))
        ix,=[k for k,x in enumerate(chunks) if int(x[1])==a['session']]
        hit=chunks[ix]
        require(hit[2]==plan,"wrong deployed plan")
        segment=log[hit.end():chunks[ix+1].start() if ix+1<len(chunks) else None]
        upload,=re.findall(r"GLM_UPLOADED ([a-f0-9]+) (\d+)",segment)
        require(int(upload[1])>0 and int(hit[4])>0,"empty upload")
        if ix:
            old=chunks[ix-1]
            require("GLM_RETIRED "+old[1]+" 0" in log[old.end():hit.start()],"prior graph still resident")
        if contract.get("rebuild"):
            identity=get(folder/f"identity-{rank}.json")
            validate_recipe(folder,service,version,a,identity,hit[3],upload[0])
            require(a.get("kv") and (not changed or a["compiled"]),"unverified graph transition")
            workspace_receipt(log,a["session"],closed=("GLM_RETIRED "+str(a["session"])+" 0") in log)
            if previous and changed:workspace_receipt(log,previous["session"],closed=True)
        objects=validate_load(log,Path(version["bins"]),["glm54_shared_add"])
        require(objects["glm54_shared_add"]["registered_sha256"]==a["device_obj"],"wrong object")
        results.append(dict(rank=rank,plan=plan,queue=hit[3],upload=upload[0],tiles=int(hit[4]),objects=objects))
        ids.add((a["ticket"],a["generation"],hit[3],upload[0],seal["serial"],seal["replays"]))
        prior[rank]=dict(a,end=seal)
    require(len(ids)==1,"rank activation disagreement")
    return results


def hot_row(folder,service,unit,contract,prior,precision):
    role,slot,seq=unit["role"],unit["slot"],unit["sequence"]
    item=([contract["current"]]+contract["candidates"])[slot]
    actual=contract["current"]
    gold=Path(contract["gold"])
    cases=search_cases(contract) or FULL
    report=verify(folder,gold,resident=True,precision=precision,cases=cases)
    build=ws.bind_run(folder,Path(actual["repo"]),Path(actual["bins"]))
    queues=physical(folder,service,item["plan"],variant_of(contract,item),slot,seq,contract,prior,precision)
    require(report["exact_tokens"]==len(cases)*1024 and len(report["ranks"])==8,"incomplete resident evidence")
    time_report=read_report(folder,cases)
    raw=get(folder/"official.json")
    require(abs(raw["mean_tpot_ms"]-time_report["tpot_ms"]["mean"])<.01 and
            abs(raw["mean_ttft_ms"]-time_report["ttft_ms"]["mean"])<.01,"timing mismatch")
    trace=ws.sha(folder/"stream-0.jsonl")
    if (folder/"stream-audit.json").is_file():
        require(get(folder/"stream-audit.json")==report,"arm audit drift")
    else:
        atomic(folder/"stream-audit.json",report)
    return dict(role=role,arm=str(folder),fingerprint=item["pins"]["."],verified=True,
                dataset=contract["dataset"],plan=item["plan"],build=build,queues=queues,
                tpot_ms=raw["mean_tpot_ms"],ttft_ms=raw["mean_ttft_ms"],stream_sha=trace,
                timing_sha=ws.sha(folder/"official.json"),activation=prior[0]["generation"],
                evidence_sha256=digest(report),precision=precision)

def arm_timing(folder,unit,cases):
    """One clock domain on the serving host. Includes graph construction in first use."""
    records=[json.loads(line) for line in (folder/"stream-0.jsonl").read_text().splitlines()]
    timed=records[-len(cases):]
    warm=records[-len(cases)-1]
    precision=records[:-len(cases)-1]
    start=lambda x:x["started_ns"]
    end=lambda x:x["events"][-1][0]
    duration=lambda a,b:round((b-a)/1e9,6)
    stamps=[unit["start_ns"],start(records[0]),end(precision[-1]) if precision else start(records[0]),
            start(warm),start(timed[0]),end(timed[-1]),unit["end_ns"]]
    require(stamps==sorted(stamps),"incomparable stage timestamps")
    fields=("activation_seconds","precision_seconds","client_setup_seconds",
            "warmup_seconds","measurement_seconds","cleanup_seconds")
    return dict(zip(fields,(duration(a,b) for a,b in zip(stamps,stamps[1:]))))


def arm_record(folder,gr,contract,unit,prior):
    gold=Path(contract["gold"])
    role,slot,seq=unit["role"],unit["slot"],unit["sequence"]
    item=([contract["current"]]+contract["candidates"])[slot]
    host=(gr/"host").read_text().strip()
    lease=":".join((gr/"receipt").read_text().splitlines())
    mode=unit["mode"]
    if mode=="resident":
        require(role!="native","resident native")
        service=folder.parent
        local=unit.get("resident_sequence",seq)
        require(folder==single(gr/"live","set.*/stream.*")/f"arm-{local:02d}","forged resident path")
        row=hot_row(folder,service,dict(unit,sequence=local),contract,prior,unit["precision"])
        row.update(host=host,lease=lease)
    else:
        group=single(gr/f"cold-{seq:02d}","set.*")
        version=item["pins"]["."] if role!="native" else "native"
        cases=search_cases(contract) if role!="native" else None
        proof=unit.get("reuse")
        source=Path(proof["arm"]) if proof else None
        row,=ws.pair_report(group,gold,[role],[version],cases=cases,wire_source=source)
        if role!="native":
            audited=verify(folder,gold,cases=cases or FULL,precision=unit["precision"],wire_source=source)
            require(audited==get(folder/"stream-audit.json"),"cold audit mismatch")
        require(row["arm"]==str(folder) and row["host"]==host and row["lease"]==lease,"wrong cold receipt")
        row["timing_sha"]=ws.sha(folder/"official.json")
        if role!="native":
            require(row["plan"]==item["plan"] and row["build"]["manifest"]==item["binding"]["manifest"],"cold plan drift")
    require(row["dataset"]==contract["dataset"],"wrong sample")
    if role!="native" and contract.get("quick_gate"):
        row.update(precision=unit["precision"],reuse=unit.get("reuse"),
                   stage_timing=arm_timing(folder,unit,search_cases(contract) or FULL))
    if search_cases(contract):
        if role=="native":
            raw=get(folder/"official.json")
            lat=raw.get("latencies") or [t+sum(l) for t,l in zip(raw["ttfts"],raw["itls"],strict=True)]
            row.update(screen_ttft_ms=mean(raw["ttfts"][i]*1000 for i in SCREEN),
                       screen_tpot_ms=mean((lat[i]-raw["ttfts"][i])*1000/1023 for i in SCREEN))
        else:
            timing=read_report(folder,SCREEN)["tpot_ms"]
            row.update(cases=list(SCREEN),short_ms=timing["in512"],long_ms=timing["in2048"],
                       precision=unit["precision"],reuse=unit.get("reuse"))
    row.update(mode=mode,arm_id=lease+"-"+str(seq),sequence=seq,contract_id=contract["contract_id"],
               measurement_id=digest([row["timing_sha"],row.get("stream_sha")]),
               start_ns=unit["start_ns"],end_ns=unit["end_ns"])
    return row


def search_cases(spec):
    if "screen" not in spec:return None
    require(not spec.get("commission") and spec["screen"]==list(SCREEN),"invalid search cases")
    return spec["screen"]


def launch_env(contract,seq):
    env=dict(os.environ,GLM_RSI_ARM=str(seq),GLM_ARM_OFFSET=str(seq-1),
             GLM_PROGRESS_PARENT=contract["out"],GLM_RSI_ROLE="stream",
             GLM_RSI_OBSERVE="on" if contract["observe"] else "off")
    env.pop("GLM_RSI_WIRE_SOURCE",None)
    env.pop("MK_RELEASE_SESSION_WORKSPACE",None)
    if contract.get("rebuild"):env["MK_RELEASE_SESSION_WORKSPACE"]="1"
    env["GLM_RSI_SEARCH_COUNT"]=str(len(search_cases(contract) or FULL))
    if contract["observe"]:
        env["GLM_RSI_PROGRESS_FILE"]=str(Path(contract["out"])/
            ("progress-"+env["NPU_POOL_RESERVATION_ID"]+"-"+env["NPU_POOL_ATTEMPT"]+".jsonl"))
    return env


def launch_args(spec,item,out,native=False):
    plan="base" if native else item["plan"]
    return ["bash",str(BENCH/"arms.sh"),spec["deployment"],spec["gold"],str(out),spec["shmem"],
            spec["artifacts"],"native" if native else "stream",item["repo"],item["bins"],
            plan+("+on" if spec["observe"] else "")]


class Resident:
    def __init__(self,contract,group):
        self.spec,self.group=contract,group
        live=group/"live"
        live.mkdir()
        versions=[contract["current"],*contract["candidates"]]
        config=live/"allowed.json"
        atomic(config,dict(contract_id=contract["contract_id"],rebuild=bool(contract.get("rebuild")),variants=[
            dict(version=x["pins"]["."],mk_revision=x["pins"].get("3rdparty/megakernel"),
                 repo=x["repo"],variant=variant_of(contract,x)) for x in versions]))
        env=dict(launch_env(contract,1),GLM_RESIDENT_SPEC=str(config),GLM_RESIDENT_HOME=str(live))
        self.process=subprocess.Popen(launch_args(contract,versions[0],live),env=env)
        self.base=None
        try:
            end=time.monotonic()+1250
            while not (live/"service").is_file() or not (live/"service").read_text().strip():
                if self.process.poll() is not None or time.monotonic()>end:
                    raise RuntimeError("resident service did not start")
                time.sleep(1)
            self.root=Path((live/"service").read_text().strip())
            require(self.root==single(live,"set.*/stream.*"),"wrong session root")
            self.base="http://127.0.0.1:"+str(int((self.root/"listening").read_text()))
        except BaseException:
            self.process.terminate()
            self.process.wait(timeout=45)
            raise

    def command(self,n):
        with post(self.base,"/arm",dict(command=n,contract=self.spec["contract_id"])) as r:
            return json.load(r)

    def measure(self,seq,slot,precision,*,progress_sequence=None):
        folder=self.root/f"arm-{seq:02d}"
        folder.mkdir()
        (folder/"checks").mkdir()
        for name in ("inputs.json","glm.jsonl","source","versions","manifest.sha256","sha256.txt","artifacts.sha256"):
            (folder/name).symlink_to(self.root/name)
        require(self.command(-2-4*seq-slot)["arm"]==seq,"missing begin")
        env=launch_env(self.spec,progress_sequence or seq)
        env["PYTHONPATH"]=str(self.root/"source")+os.pathsep+env.get("PYTHONPATH","")
        if precision:
            subprocess.run([env["PY"],"-B",str(self.root/"source/verify.py"),self.base,
                str(folder/"inputs.json"),str(folder/"c1.json"),"--check-text",str(folder/"glm.jsonl")],
                env=env,check=True)
            check_wire(folder,Path(self.spec["gold"]))
        subprocess.run(["bash",str(BENCH/"official.sh"),self.base,str(folder),env["GLM_RSI_SEARCH_COUNT"]],env=env,check=True)
        require(self.command(-2)["arm"]==seq,"missing seal")
        (folder/"complete").touch()
        return folder

    def close(self):
        primary=sys.exc_info()[1]
        try:
            if self.process.poll() is None:
                with post(self.base,"/shutdown",{}) as r:r.read()
            require(self.process.wait(timeout=120)==0,"unhealthy resident shutdown")
        except Exception as exc:
            if primary is None:raise
            print("RESIDENT_CLEANUP_ERROR",repr(exc),file=sys.stderr,flush=True)
        finally:
            if self.process.poll() is None:
                self.process.terminate()
                self.process.wait(timeout=45)


def paths(spec):
    require(native_identity(Path(spec["gold"]))==spec["dataset"],"reference drift")
    search_cases(spec)
    versions=[spec["current"],*spec["candidates"]]
    for v in versions:validate_version(v)
    require(spec["mode"] in ("cold","resident"),"unexpected execution mode")
    if spec["mode"]=="resident":
        require(all(hot_compatible(versions[0],v,rebuild=bool(spec.get("rebuild"))) for v in versions[1:]),"unregistered resident change")
    return versions


def precision_key(spec,scope,version):
    return digest([scope,version["pins"],version["binding"],spec["mode"],bool(spec.get("rebuild")),"wire-v2-16x1024"])


def wire_receipt(spec,scope,version,folder):
    return dict(key=precision_key(spec,scope,version),arm=str(folder),
                ids=ws.sha(folder/"c1.json"),audit=ws.sha(folder/"stream-audit.json"))


def precision_ref(spec,scope,version):
    if not scope.get("complete"):return None
    key=precision_key(spec,scope,version)
    path=Path(spec["out"])/"precision"/(key+".json")
    try:
        proof=get(path)
        if not proof or proof["key"]!=key:return None
        folder=Path(proof["arm"])
        require(folder.resolve().is_relative_to(Path(spec["out"]).resolve()),"external reference")
        root=Path(spec["out"]).resolve()
        rel=folder.resolve().relative_to(root)
        require(rel.parts[0].startswith("set."),"invalid source group")
        group=root/rel.parts[0]
        original=get(group/"contract.json")
        adaptive.verify(original)
        require((group/"complete").is_file() and (folder/"complete").is_file() and
                digest(get(group/"environment.json"))==digest(scope) and
                original["dataset"]==spec["dataset"] and original["mode"]==spec["mode"],
                "foreign precision group")
        unit,=[u for u in get(group/"units.json") if u["path"]==str(folder)]
        bound=[original["current"],*original["candidates"]][unit["slot"]]
        require(unit["precision"] and not unit.get("reuse") and unit["role"]!="native" and
                bound["pins"]==version["pins"] and bound["binding"]==version["binding"],
                "unbound precision result")
        require(proof==wire_receipt(spec,scope,version,folder) and
                get(folder/"stream-audit.json")["exact_tokens"]==1024*len(search_cases(original) or FULL),
                "invalid precision evidence")
        check_wire(folder,Path(spec["gold"]))
        return proof
    except (OSError,KeyError,TypeError,IndexError,ValueError):
        return None


def native_cache(spec,scope,baseline):
    if not scope["complete"]:return None
    path=Path(spec["out"])/"anchors"/digest([scope,search_cases(spec)])/baseline["fingerprint"]
    raw=next((get(f) for f in sorted(path.glob("*.json"),reverse=True)),None)
    if not raw or not admission.environment_compatible(raw,scope,baseline):return None
    anchor=raw["native"]
    folder=Path(anchor["arm"])
    try:
        require(folder.resolve().is_relative_to(Path(spec["out"]).resolve()),"untrusted cache")
        h=(folder.parent/"host").read_text().strip()
        lease=":".join((folder.parent/"receipt").read_text().splitlines())
        check=evidence(folder,Path(spec["gold"]),"native","native",h,lease)
        require(check["host"]==scope["host"] and all(anchor[k]==v for k,v in check.items())
                and ws.sha(folder/"official.json")==raw["timing_sha"] and
                ws.read_native(folder)==anchor["deployment"],"invalid native receipt")
    except (ValueError,KeyError,OSError):
        return None
    return raw


def close_enough(anchor,ttft):
    # Near the decision boundary a stale reference can reverse the result.
    ratio=ttft/anchor["native"]["ttft_ms"]
    return abs(ratio-1.1)>.02


def complete_item(index,decision,rows,scope,anchor):
    return dict(slot=index,verdict=decision,rows=rows,scope=digest(scope),anchor=anchor)


def sealed_prefix(spec, group, attempt):
    """Only self-contained, fully audited cold losses can survive a preemption.
    A resident group that has no retirement evidence is never spliced."""
    if spec.get("commission") or search_cases(spec) or spec["mode"]!="cold" or int(attempt)<=1:return []
    out=Path(spec["out"])
    rid=(group/"receipt").read_text().splitlines()[0]
    retained=[]
    for number in range(1,int(attempt)):
        matches=[f.parent for f in out.glob("set.*/receipt")
                 if f.read_text().splitlines()==[rid,str(number)]]
        if not matches:continue
        require(len(matches)==1,"ambiguous partial attempt")
        old=matches[0]
        marker=old/"closed-prefix.json"
        if not marker.is_file():continue
        receipt=get(marker)
        require(get(old/"contract.json")==spec and receipt["contract_id"]==spec["contract_id"],"foreign partial group")
        for slot in range(len(retained)+1,receipt["through"]+1):
            data=get(old/f"candidate-{slot}.json")
            units=get(old/"units.json")
            require(data["slot"]==slot and data["anchor"] is None,"unfinished winner")
            require(digest(data)==receipt["hashes"][str(slot)],"partial proof changed")
            rows=[]
            for original in data["rows"]:
                u=units[original["sequence"]-1]
                require(u["mode"]=="cold" and u["slot"] in {0,slot},"invalid partial sample")
                row=arm_record(Path(u["path"]),old,spec,u,{})
                require(row==original and row["lease"]==rid+":"+str(number),"mixed partial arm")
                rows.append(row)
            decision=adaptive.judge(rows,spec["policy"])
            require(decision==data["verdict"] and decision["action"] in ("rejected","deferred"),"partial candidate incomplete")
            retained.append(data)
    return retained


def execute(spec):
    part=spec if "steps" in spec else None
    if part:
        spec=part["contract"]
        validate_steps(part)
    import tempfile
    env=os.environ
    adaptive.verify(spec)
    versions=paths(spec)
    out=Path(spec["out"])
    out.mkdir(parents=True,exist_ok=True)
    group=Path(tempfile.mkdtemp(dir=out,prefix="set."))
    rid,attempt,host=env["NPU_POOL_RESERVATION_ID"],env["NPU_POOL_ATTEMPT"],env["NPU_POOL_HOST"]
    (group/"receipt").write_text(rid+"\n"+attempt+"\n")
    (group/"host").write_text(host+"\n")
    atomic(group/"contract.json",spec)
    scope=machine(spec)
    atomic(group/"environment.json",scope)
    if part:
        check_environment(scope,part)
        atomic(group/"part.json",part)
    resident=None
    units=[]
    prior={}
    done=set()
    wires={}
    results=[] if part else sealed_prefix(spec,group,attempt)
    skipped=len(results)
    calibration=[]

    def measure(slot,mode,*,native=False):
        nonlocal resident
        seq=len(units)+1
        role="native" if native else "candidate" if slot else "incumbent"
        start=time.perf_counter_ns()
        proof=None
        if not native and not spec.get("commission") and not spec.get("graph_probe"):
            if mode=="cold" and (search_cases(spec) or spec.get("quick_gate")):
                proof=wires.get(slot) or precision_ref(spec,scope,versions[slot])
            elif mode=="resident" and slot not in done:
                proof=precision_ref(spec,scope,versions[slot])
        if part and str(slot) in part.get("required_proofs",{}) and slot not in done:
            require(proof and digest(proof)==part["required_proofs"][str(slot)],"scheduled wire proof is no longer valid")
        precision=not proof and (mode=="cold" or slot not in done)
        if mode=="resident":
            if resident is None:resident=Resident(spec,group)
            # The process-local cursor starts at one after any cold controls.
            # The experiment progress stream still uses the global ordinal.
            local=1+sum(u["mode"]=="resident" for u in units)
            folder=resident.measure(local,slot,precision,progress_sequence=seq)
            done.add(slot)
        else:
            sub=group/f"cold-{seq:02d}"
            sub.mkdir()
            child=launch_env(spec,seq)
            if native:child["GLM_RSI_SEARCH_COUNT"]="16"
            if proof:child["GLM_RSI_WIRE_SOURCE"]=proof["arm"]
            subprocess.run(launch_args(spec,versions[slot],sub,native),env=child,check=True)
            folder=single(sub,"set.*/native-tp8.*" if native else "set.*/stream.*")
        unit=dict(slot=slot,role=role,sequence=seq,path=str(folder),mode=mode,
                  precision=precision,reuse=proof,start_ns=start,end_ns=time.perf_counter_ns())
        if mode=="resident" and local!=seq:
            unit["resident_sequence"]=local
        row=arm_record(folder,group,spec,unit,prior)
        if mode=="cold" and not native and search_cases(spec) and scope.get("complete"):
            wires[slot]=proof or wire_receipt(spec,scope,versions[slot],folder)
        units.append(unit)
        atomic(group/"units.json",units)
        print("ADAPTIVE_ARM",seq,slot,role,mode,round(row["tpot_ms"],4),flush=True)
        return row
    if part:
        try:
            for slot,mode,native in part["steps"]:
                if slot:
                    print("ADAPTIVE_BEGIN",slot,"B",versions[slot]["source"],flush=True)
                elif not native:
                    print("ADAPTIVE_BEGIN",part["candidate"],"A",versions[part["candidate"]]["source"],flush=True)
                measure(slot,mode,native=native)
        finally:
            if resident:resident.close()
        require(machine(spec)==scope,"runtime drift")
        (group/"complete").touch()
        print("ADAPTIVE_SEGMENT_COMPLETE",part["name"],group,flush=True)
        return
    try:
        if spec.get("commission"):
            calibration=[measure(0,"cold"),measure(1,"cold")]
        for index,item in enumerate(spec["candidates"],1):
            if index<=skipped:continue
            rows=[]
            for pair,order in enumerate(spec["policy"]["orders"]):
                for member in order:
                    print("ADAPTIVE_BEGIN",index,member,item["source"],flush=True)
                    rows.append(measure(0 if member=="A" else index,spec["mode"]))
                decision=adaptive.judge(rows,spec["policy"],diagnostic=bool(calibration))
                if spec.get("commission") and pair==0:continue
                if decision["action"] not in adaptive.ACTIVE or spec.get("commission"):break
            anchor=None
            if decision["action"]=="pass" or spec.get("commission"):
                cached=None if spec.get("commission") else native_cache(spec,scope,rows[0])
                if cached and close_enough(cached,decision["b"]["ttft_ms"]):
                    anchor=cached
                else:
                    if resident:
                        resident.close()
                        resident=None
                    n=measure(0,"cold",native=True)
                    anchor=dict(scope=digest(scope),native=n,timing_sha=n["timing_sha"],
                                reference=rows[0]["fingerprint"],a_ttft=rows[0]["ttft_ms"])
                action="provisional" if admission.ttft_pass(decision["b"],anchor["native"]) else "ttft_rejected"
                decision.update(action="commission" if spec.get("commission") else action)
            result=complete_item(index,decision,rows,scope,anchor)
            results.append(result)
            atomic(group/f"candidate-{index}.json",result)
            if anchor:break
            if spec["mode"]=="cold":
                atomic(group/"closed-prefix.json",dict(contract_id=spec["contract_id"],through=index,
                    hashes={str(x["slot"]):digest(x) for x in results}))
    finally:
        if resident:
            resident.close()
    if not units:atomic(group/"units.json",[])
    require(machine(spec)==scope,"runtime drift")
    atomic(group/"results.json",dict(items=results,calibration=calibration))
    (group/"complete").touch()
    print("ADAPTIVE_COMPLETE",group,flush=True)

def validate_steps(part):
    spec=part["contract"]
    adaptive.verify(spec)
    i=part["candidate"]
    require(1<=i<=len(spec["candidates"]),"invalid segment version")
    a,b=[0,spec["mode"],False],[i,spec["mode"],False]
    n=[0,"cold",True]
    allowed=[[n],[a,b],[b,a]]
    if spec.get("graph_probe"):
        require(search_cases(spec) and spec.get("rebuild") and len(spec["candidates"])==1
                and not part.get("final") and spec["mode"]=="resident"
                and part["steps"]==([a,b,b,a] if spec["graph_probe"]=="abba" else [a,b,a]),
                "incomplete graph commissioning")
        return
    if search_cases(spec):
        require(not part.get("final"),"screen cannot certify")
        allowed=[[a,b]]
        if part.get("name")=="bundle" and spec["mode"]=="resident" and spec.get("quick_gate"):
            allowed=[sum(([a,[j,"resident",False]] for j in range(1,len(spec["candidates"])+1)),[])]
    if spec.get("commission"):
        require(spec["mode"]=="resident" and len(spec["candidates"])==1,"wrong pilot")
        allowed=[[[0,"cold",False]],[[1,"cold",False]],[a,b,b,a],[n]]
    if part.get("final"):
        require(spec["mode"]=="cold" and not spec.get("commission"),"non-cold final")
        allowed=[[n,b],[b,n]]
    require(part["steps"] in allowed,"illegal measurement boundary")


def check_environment(scope,part):
    require(scope.get("complete") and (part["environment"] is None or
            digest(scope)==part["environment"]),"missing or changed machine fingerprint")


def read_units(contract,group,job,part=None):
    """Independent replay. The host rejects even a successful reservation on mismatch."""
    adaptive.verify(contract)
    require(Path(contract["out"]).resolve().is_relative_to(P.parent/"runs"),"outside campaign")
    require(group.resolve().parent==Path(contract["out"]).resolve() and
            (group/"complete").is_file() and get(group/"contract.json")==contract,"unsealed experiment")
    require(job["status"]=="done" and job["last_exit_code"]==0 and
            (group/"receipt").read_text().splitlines()==[job["id"],str(job["attempts"])],"wrong attempt")
    host=(group/"host").read_text().strip()
    require(host==job["assigned_host"],"wrong host")
    spec=contract
    versions=paths(spec)
    scope=get(group/"environment.json")
    require(scope["host"]==host and scope["dataset"]==contract["dataset"] and
            scope["protocol"]==PROTOCOL,"environment mismatch")
    require((group/"part.json").exists()==bool(part),"unexpected segment")
    if part:
        validate_steps(part)
        require(get(group/"part.json")==part and part["contract"]==contract,"segment changed")
        check_environment(scope,part)
    units=get(group/"units.json")
    prior={}
    seen=set()
    warmed=set()
    wires={}
    rows=[]
    last=0
    local=0
    for seq,u in enumerate(units,1):
        require(seq==u["sequence"] and last<u["start_ns"]<u["end_ns"],"overlapping measurement")
        last=u["end_ns"]
        slot=u["slot"]
        folder=Path(u["path"])
        require(folder.resolve().is_relative_to(group.resolve()),"outside batch")
        require(u["role"]==("native" if u["role"]=="native" and slot==0 else
                "candidate" if slot else "incumbent"),"wrong role")
        if u["mode"]=="resident":
            local+=1
            require(u.get("resident_sequence",seq)==local,"non-contiguous resident arm")
            if u.get("reuse"):
                require(not spec.get("commission") and slot not in warmed and not u["precision"] and
                    u["reuse"]==precision_ref(spec,scope,versions[slot]),"invalid precision reuse")
            else:
                require(u["precision"]==(slot not in warmed),"missing first activation precision")
            warmed.add(slot)
        else:
            require(u["mode"]=="cold","unexpected mode")
            if u.get("reuse"):
                require((search_cases(spec) or spec.get("quick_gate")) and not u["precision"] and u["role"]!="native" and
                        u["reuse"]==(wires.get(slot) or precision_ref(spec,scope,versions[slot])),
                        "invalid cold precision reuse")
            else:require(u["precision"],"missing cold precision")
        if part and str(slot) in part.get("required_proofs",{}) and u["role"]!="native" and not any(
                old["slot"]==slot for old in units[:seq-1]):
            require(u.get("reuse") and digest(u["reuse"])==part["required_proofs"][str(slot)],"missing scheduled proof")
        row=arm_record(folder,group,contract,u,prior)
        if u["mode"]=="cold" and u["role"]!="native" and search_cases(spec) and scope.get("complete"):
            wires[slot]=u.get("reuse") or wire_receipt(spec,scope,versions[slot],folder)
        require(row["measurement_id"] not in seen,"duplicate sample")
        seen.add(row["measurement_id"])
        rows.append(row)
    if prior:
        for rank in range(8):
            log=single(group/"live",f"set.*/stream.*/rank-{rank}.log").read_text(errors="replace")
            require("GLM_RETIRED "+str(prior[rank]["session"])+" 0" in log,"missing final retirement")
            if spec.get("rebuild"):
                workspace_receipt(log,prior[rank]["session"],closed=True)
                require(len(re.findall("GLM_RETIRED ",log))==len(re.findall("GLM_QUEUE ",log)),
                        "unretired session")
    return scope,units,rows,versions


def check_segment(part,group,job):
    spec=part["contract"]
    scope,units,rows,versions=read_units(spec,group,job,part)
    require([[x["slot"],x["mode"],x["role"]=="native"] for x in units]==part["steps"],
            "incomplete or reordered measurement")
    for unit,row in zip(units,rows,strict=True):
        if unit["precision"] and unit["role"]!="native" and (unit["mode"]=="resident" or search_cases(spec) or spec.get("quick_gate")):
            remember_precision(spec,scope,versions[unit["slot"]],row)
    return dict(rows=rows,environment=scope,group=str(group),verified=True)


def check_batch(contract,group,job):
    scope,units,rows,versions=read_units(contract,group,job)
    spec=contract
    host=scope["host"]
    raw=get(group/"results.json")
    initial=raw["calibration"]
    if contract.get("commission"):
        require(len(initial)==2 and initial==rows[:2] and
                [x["role"] for x in initial]==["incumbent","candidate"] and
                all(x["mode"]=="cold" for x in initial),"missing cold comparison")
    else:
        require(not initial,"unexpected control")
    pos=len(initial)
    results=raw["items"]
    carried=sealed_prefix(contract,group,job["attempts"])
    require(carried==results[:len(carried)],"partial results differ from receipt")
    require(1<=len(results)<=len(versions)-1,"candidate count")
    for index,r in enumerate(results,1):
        if index<=len(carried):continue
        samples=r["rows"]
        require(r["slot"]==index and r["scope"]==digest(scope) and samples==rows[pos:pos+len(samples)],
                "sample missing or reordered")
        for u in units[pos:pos+len(samples)]:
            require(u["mode"]==spec["mode"] and u["slot"] in (0,index),"mixed candidates")
        pos+=len(samples)
        decision=adaptive.judge(samples,spec["policy"],diagnostic=bool(initial))
        require(initial or decision["action"] not in adaptive.ACTIVE,"incomplete search")
        anchor=r["anchor"]
        if decision["action"]=="pass" or initial:
            require(index==len(results) and anchor and anchor["scope"]==digest(scope),"premature admission")
            n=anchor["native"]
            if pos<len(rows):
                require(rows[pos]==n and n["role"]=="native" and n["mode"]=="cold","wrong native control")
                pos+=1
            else:
                require(not initial and anchor==native_cache(spec,scope,samples[0]) and
                        close_enough(anchor,decision["b"]["ttft_ms"]),"unavailable cached reference")
            require(n["verified"] and n["dataset"]==contract["dataset"] and n["host"]==host
                    and anchor["reference"]==samples[0]["fingerprint"] and
                    anchor["timing_sha"]==n["timing_sha"],"unverified ttft")
            action="provisional" if admission.ttft_pass(decision["b"],n) else "ttft_rejected"
            decision.update(action="commission" if initial else action)
        else:
            require(anchor is None,"unexpected anchor")
        require(decision==r["verdict"],"controller disagrees with observation")
    require(pos==len(rows) and (len(results)==len(versions)-1 or results[-1]["anchor"]),"incomplete batch")
    if initial:
        hot=results[0]["rows"]
        require(len(hot)==4 and [x["role"] for x in hot]==
                ["incumbent","candidate","candidate","incumbent"],"commissioning requires both orders")
        for idx,pair in enumerate(([hot[0],hot[3]],[hot[1],hot[2]])):
            cold=initial[idx]
            require(all(x["fingerprint"]==cold["fingerprint"] and x["queues"]==cold["queues"] for x in pair),
                    "resident queue or source mismatch")
            require(all(abs(mean(x[name] for x in pair)/cold[name]-1)<=.10
                        for name in ("tpot_ms","ttft_ms")),"cold/warm drift requires review")
    return dict(**raw,environment=scope,group=str(group),verified=True)


def remember_precision(contract,scope,version,row):
    proof=wire_receipt(contract,scope,version,Path(row["arm"]))
    key=proof["key"]
    path=Path(contract["out"])/"precision"/(key+".json")
    if not path.exists() or precision_ref(contract,scope,version) is None:atomic(path,proof)


def record_anchor(contract,group,job):
    validated=check_batch(contract,group,job)
    scope=validated["environment"]
    result=validated["items"][-1]
    record=result["anchor"]
    if scope["complete"]:
        versions=[contract["current"],*contract["candidates"]]
        for x in validated["items"]:
            for row in x["rows"]:
                if not row.get("precision"):continue
                version=versions[x["slot"] if row["role"]=="candidate" else 0]
                remember_precision(contract,scope,version,row)
    if not scope["complete"] or not record or record["native"]["lease"]!=job["id"]+":"+str(job["attempts"]):
        return dict(stored=False)
    return save_anchor(contract,scope,result,record,job["id"])


def save_anchor(contract,scope,result,record,rid):
    folder=Path(contract["out"])/"anchors"/digest([scope,search_cases(contract)])
    for role,data in [("incumbent","a"),("candidate","b")]:
        row=next(x for x in result["rows"] if x["role"]==role)
        entry=dict(record,reference=row["fingerprint"],a_ttft=result["verdict"][data]["ttft_ms"])
        path=folder/row["fingerprint"]/(rid+".json")
        if path.exists():require(get(path)==entry,"changed cache entry")
        else:atomic(path,entry)
    return dict(stored=True)

if __name__=="__main__":
    path=Path(sys.argv[1])
    require(path.is_file() and ws.sha(path)==sys.argv[2],"contract file changed")
    execute(get(path))
