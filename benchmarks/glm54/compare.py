"""Compare GLM54 direct inference against a native C1 TP8 reference."""
import argparse
import hashlib
import json
import shlex
from pathlib import Path

from workload import OUTPUT_TOKENS


def require(condition, why):
    if not condition:
        raise ValueError(why)


def digest(tokens):
    return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()


def validate_rounds(row, prompt_len, n, mtp):
    trace = row["rounds"]
    if not mtp:
        require(not trace, "unexpected speculative output")
        return 0
    delivered = 1
    accepted_total = 0
    for pos, proposed, accepted, delivered_here in trace:
        require(all(type(v) is int for v in (pos, proposed, accepted, delivered_here)),
                "non-integer trace counter")
        require(pos == prompt_len + delivered - 1 and proposed == mtp
                and 0 <= accepted <= proposed and delivered < n
                and delivered_here == min(n-delivered, accepted+1), "invalid MTP cursor or acceptance")
        accepted_total += accepted
        delivered += delivered_here
    require(delivered == n, "incomplete commit trace")
    return accepted_total


def compare(reference, trial, mtp=7):
    # Archived partial-graph runs must never qualify as direct controls.
    require(not (trial/"mk-binaries.sha256").exists() and not trial.name.startswith("megakernel-"),
            "expected a direct inference trial")
    for path in (reference, trial):
        require((path/"complete").is_file(), f"no completion marker in {path.name}")
    args = shlex.split((reference/"command.sh").read_text())
    for name, value in [("--tensor-parallel-size", "8"), ("--data-parallel-size", "1")]:
        require(args[args.index(name)+1] == value, "native topology changed")
    require("--enable-expert-parallel" in args, "EP missing")
    if mtp:
        spec = json.loads(args[args.index("--speculative-config")+1])
        require(spec["method"] == "mtp" and spec["num_speculative_tokens"] == mtp, "wrong MTP")
    else:
        require("--speculative-config" not in args, "unexpected MTP")
    native = json.loads((reference/"c1.json").read_text())
    inputs = json.loads((trial/"inputs.json").read_text())
    require(len(inputs) == len(native) == 16 and [len(i) for i in inputs] == [512]*8+[2048]*8,
            "expected 8 x 512, 8 x 2048 C1 requests")
    require(len({digest(i) for i in inputs}) == len(inputs), "duplicate input")
    records = []
    for rank in range(8):
        rows = [json.loads(line) for line in (trial/f"rank-{rank}.jsonl").read_text().splitlines()]
        require(len(rows) == len(inputs), f"rank {rank} incomplete")
        require(all("mk" not in row and "target_end" not in row for row in rows),
                "expected a direct inference trial")
        records.append(rows)
    results, mismatches = [], []
    for idx, (prompt, ref) in enumerate(zip(inputs, native, strict=True)):
        ref_ids = ref["ids"]
        require(ref["input_digest"] == digest(prompt) and len(ref_ids) == OUTPUT_TOKENS
                and all(type(t) is int and t >= 0 for t in ref_ids), "invalid reference")
        first = records[0][idx]
        for r, rank_rows in enumerate(records):
            row = rank_rows[idx]
            require((row["index"], row["rank"], row["dp"], row["mtp"], row["topology"]) ==
                    (idx, r, 0, mtp, "tp8-dp1-ep8"), f"wrong request, rank or topology on rank {r}")
            require(ref["input_digest"] == row["input_digest"], "prompt drift")
            ids = row["token_ids"]
            require(len(ids) == OUTPUT_TOKENS and all(type(t) is int and t >= 0 for t in ids), "invalid output")
            require(first["token_ids"] == ids and first["rounds"] == row["rounds"],
                    f"rank mismatch {idx}/{r}")
            accepted = validate_rounds(row, len(prompt), OUTPUT_TOKENS, mtp)
        differences = [j for j,(a,b) in enumerate(zip(ref_ids, ids, strict=True),1) if a!=b]
        if differences:
            j = differences[0]
            mismatches.append(dict(index=idx, first_token=j, expected=ref_ids[j-1], actual=ids[j-1]))
        results.append(dict(index=idx, output_digest=digest(ids), matches=OUTPUT_TOKENS-len(differences),
                            rounds=len(first["rounds"]), accepted=accepted))
    return dict(reference=reference.name, trial=trial.name, ranks=8, mtp=mtp,
                matched=sum(r["matches"] for r in results), total=16*OUTPUT_TOKENS,
                exact_requests=len(results)-len(mismatches), mismatches=mismatches,
                results=results, token_parity=not mismatches)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("trial", type=Path)
    p.add_argument("--mtp", type=int, choices=[0, 7], default=7)
    a = p.parse_args()
    result = compare(a.reference, a.trial, a.mtp)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["token_parity"] else 1)
