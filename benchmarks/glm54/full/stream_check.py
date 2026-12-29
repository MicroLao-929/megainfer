"""M1 smoke for the two prompt sizes; never eligible for campaign promotion."""
import json
import sys
from pathlib import Path
from verify import generate
from compare import validate_rounds
from service_identity import audit_identity
from audit_target import check_graph


def smoke(mode,run,base):
    prompts=json.loads((run/"inputs.json").read_text())
    ref=json.loads((base/"c1.json").read_text())
    for k in [0,8]:
        if mode!="audit":
            observed=generate(mode,prompts[k],1024)
            if observed["ids"]!=ref[k]["ids"] or observed["input_digest"]!=ref[k]["input_digest"]:
                raise ValueError(f"wire mismatch {k}")
            (run/f"probe-{k}.json").write_text(json.dumps(observed))
            print("WIRE_PROBE",k,len(observed['ids']),len(observed["chunks"]),flush=True)
    if mode=="audit":
        for rank in range(8):
            info=json.loads((run/f"target-{rank}.json").read_text())
            check_graph(info,106,run)
            audit_identity(run,rank,info)
            rows=[json.loads(l) for l in (run/f"stream-{rank}.jsonl").read_text().splitlines()]
            for r,k in zip(rows,[0,8],strict=True):
                if r["index"]!=k or r["token_ids"]!=ref[k]["ids"] or len(r['rounds'])!=len(r["submissions"]):
                    raise ValueError("rank mismatch")
                validate_rounds(r,len(prompts[k]),1024,7)
        print("GLM_STREAM_DIAGNOSTIC 2 x 1024")


if __name__=="__main__":
    smoke(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))
