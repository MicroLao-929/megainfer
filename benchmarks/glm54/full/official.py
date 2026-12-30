"""Verify frozen search and full 1024-token vLLM timing report, never derive token counts from text."""
import json
import math
from pathlib import Path
import statistics
import sys


FULL=tuple(range(16))
# Two fixed cases in each length stratum. Their combined decode rounds
# approximate one quarter of the original control trace without using B.
SCREEN=(2,7,9,14)


def select_cases(out, count):
    if count!=4:raise ValueError("invalid search size")
    rows=(out/"glm.jsonl").read_text().splitlines()
    if len(rows)!=16:raise ValueError("expected 16 frozen inputs")
    path=out/"screen.jsonl"
    path.write_text("".join(rows[i]+"\n" for i in SCREEN))


def read_report(out,cases=FULL):
    cases=tuple(cases)
    if cases not in (FULL,SCREEN):raise ValueError("unregistered performance subset")
    if cases==SCREEN:
        rows=(out/"glm.jsonl").read_text().splitlines()
        if len(rows)!=16 or (out/"screen.jsonl").read_text().splitlines()!=[rows[i] for i in cases]:
            raise ValueError("benchmark subset drift")
    count=len(cases)
    half=count//2
    raw=json.loads((out/"official.json").read_text())
    if (raw["completed"], raw["failed"], raw["total_output_tokens"])!=(count,0,count*1024):
        raise ValueError("incomplete official benchmark")
    if raw["output_lens"] != [1024]*count or raw["input_lens"] != [512]*half+[2048]*half:
        raise ValueError(f"wrong input or output sizes {raw['input_lens']}, {raw['output_lens']}")
    if raw.get('max_concurrency')!=1:
        raise ValueError("C1 required")
    ttft=[n*1000 for n in raw['ttfts']]
    elapsed=raw.get('latencies') or [a+sum(b) for a,b in zip(raw['ttfts'],raw['itls'],strict=True)]
    tpot=[(s*1000-f)/1023 for s,f in zip(elapsed,ttft,strict=True)]
    if len(tpot)!=count or not all(math.isfinite(v) and v>0 for v in ttft+tpot):
        raise ValueError("bad latency sample")
    result={k:dict(mean=statistics.mean(v),p50=statistics.median(v),p95=sorted(v)[-1],
                   in512=statistics.mean(v[:half]),in2048=statistics.mean(v[half:]),samples=v)
            for k,v in [('tpot_ms',tpot),('ttft_ms',ttft)]}
    for k in ['tpot','ttft']:
        if abs(result[k+'_ms']['mean']-raw['mean_'+k+'_ms'])>0.01:
            raise ValueError(f"{k}: aggregate disagrees with client")
    return result


if __name__=='__main__':
    out=Path(sys.argv[1])
    if sys.argv[2:]==["--prepare-screen"]:
        select_cases(out,4)
        sys.exit(0)
    if sys.argv[2:] not in ([],["4"],["16"]):raise ValueError("invalid measurement size")
    r=read_report(out,SCREEN if sys.argv[2:]==["4"] else FULL)
    (out/"metrics.json").write_text(json.dumps(r,indent=2))
    print("OFFICIAL_C1",r["tpot_ms"]["mean"],r["ttft_ms"]["mean"])
