from pathlib import Path
import hashlib
import math
import json
from statistics import mean
from hybridrsi.evaluation.paired import require, digest
PROTOCOL = dict(model="glm54", dtype="w4a4", topology="tp8-dp1-ep8", mtp=7,
                concurrency=1, lengths=[512]*8+[2048]*8, tokens=1024, prefix_cache=False,
                scope="vllm-bench-serve-sse", session="target-106-static", budget_seconds=172800)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def native_identity(folder):
    """Require an independent native reference. Never import the proposed engine here."""
    folder=Path(folder)
    require((folder/"complete").is_file(), "incomplete native job")
    prompts=read(folder/"inputs.json")
    reference=read(folder/"c1.json")
    require(list(map(len,prompts))==PROTOCOL["lengths"] and len(reference)==16, "input cases")
    require(len({digest(x) for x in prompts})==16,"duplicate case")
    for p,v in zip(prompts,reference,strict=True):
        tokens=v["ids"]
        require(hashlib.sha256(json.dumps(p).encode()).hexdigest()==v["input_digest"],"prompt drift")
        require(len(tokens)==1024 and all(type(t) is int and t>=0 for t in tokens),"invalid output token")
        require(sum(v["chunks"])==1024 and v["chunks"][0]==1,"invalid transport")
    return digest([PROTOCOL,prompts,[x["ids"] for x in reference]])


def evidence(folder, reference, role, fingerprint, host, lease, *, cases=None, wire_source=None):
    """Bind per-request accuracy and raw client measurements to a specific cold arm."""
    folder=Path(folder)
    require(role in {"native","incumbent","candidate"} and bool(host and lease and fingerprint),"missing tag")
    if cases is not None:
        from benchmarks.glm54.full.official import SCREEN, read_report
        require(role!="native" and tuple(cases)==SCREEN,"unregistered search sample")
        read_report(folder,cases)
    else:
        require(role!="native" or wire_source is None,"native requires independent C1")
    count=len(cases) if cases else 16
    half=count//2
    require(native_identity(wire_source or folder)==native_identity(reference),"tokens differ from 1K reference")
    require(read(folder/"inputs.json")==read(Path(reference)/"inputs.json"),"current inputs changed")
    raw=read(folder/"official.json")
    require(raw["completed"]==count and raw["failed"]==0 and raw["output_lens"]==[1024]*count
            and raw["input_lens"]==[512]*half+[2048]*half and raw["max_concurrency"]==1,"benchmark shape")
    ttft=[f*1000 for f in raw["ttfts"]]
    latency=raw.get("latencies") or [f+sum(g) for f,g in zip(raw["ttfts"],raw["itls"],strict=True)]
    tpot=[(v*1000-f)/1023 for v,f in zip(latency,ttft,strict=True)]
    require(len(tpot)==count and all(math.isfinite(v) and v>0 for v in ttft+tpot),"invalid observations")
    for key,series in [("ttft",ttft),("tpot",tpot)]:
        require(abs(mean(series)-raw["mean_"+key+"_ms"])<.01,"clock or denominator changed")
    if role!="native":
        audit=read(folder/"stream-audit.json")
        require((folder/"audited").is_file() and audit["acceptance"] is True and
                audit["exact_tokens"]==count*1024 and [x["rank"] for x in audit["ranks"]]==list(range(8)),
                "no full service proof")
        require(len({x["replays"] for x in audit["ranks"]})==1 and
                all(x["weight_views"]>0 and x["replays"]>0 for x in audit["ranks"]),"rank coverage")
    return dict(fingerprint=fingerprint,arm=str(folder.resolve()),role=role,host=host,lease=lease,
                dataset=native_identity(reference),tpot_ms=mean(tpot),ttft_ms=mean(ttft),
                p95_ms=max(tpot),short_ms=mean(tpot[:half]),long_ms=mean(tpot[half:]),verified=True)
