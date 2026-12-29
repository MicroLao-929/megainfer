"""Verify the frozen 16 x 1024 vLLM timing report, never derive token counts from text."""
import json
import math
from pathlib import Path
import statistics
import sys


def read_report(out):
    raw=json.loads((out/"official.json").read_text())
    if (raw["completed"], raw["failed"], raw["total_output_tokens"])!=(16,0,16384):
        raise ValueError("incomplete official benchmark")
    if raw["output_lens"] != [1024]*16 or raw["input_lens"] != [512]*8+[2048]*8:
        raise ValueError(f"wrong input or output sizes {raw['input_lens']}, {raw['output_lens']}")
    if raw.get('max_concurrency')!=1:
        raise ValueError("C1 required")
    ttft=[n*1000 for n in raw['ttfts']]
    elapsed=raw.get('latencies') or [a+sum(b) for a,b in zip(raw['ttfts'],raw['itls'],strict=True)]
    tpot=[(s*1000-f)/1023 for s,f in zip(elapsed,ttft,strict=True)]
    if len(tpot)!=16 or not all(math.isfinite(v) and v>0 for v in ttft+tpot):
        raise ValueError("bad latency sample")
    result={k:dict(mean=statistics.mean(v),p50=statistics.median(v),p95=sorted(v)[-1],
                   in512=statistics.mean(v[:8]),in2048=statistics.mean(v[8:]),samples=v)
            for k,v in [('tpot_ms',tpot),('ttft_ms',ttft)]}
    for k in ['tpot','ttft']:
        if abs(result[k+'_ms']['mean']-raw['mean_'+k+'_ms'])>0.01:
            raise ValueError(f"{k}: aggregate disagrees with client")
    return result


if __name__=='__main__':
    out=Path(sys.argv[1])
    r=read_report(out)
    (out/"metrics.json").write_text(json.dumps(r,indent=2))
    print("OFFICIAL_C1",r["tpot_ms"]["mean"],r["ttft_ms"]["mean"])
