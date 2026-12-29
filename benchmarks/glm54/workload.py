"""Fixed C1 workload shared by native, direct and full-Target benchmarks."""
import argparse
import json
from pathlib import Path

OUTPUT_TOKENS = 1024


def stage_text(source, destination):
    # Preserve archived request files. Only the private run copy changes.
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    for row in rows:
        row["output_tokens"] = OUTPUT_TOKENS
    with destination.open("x") as out:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=out)


def check_reference(folder):
    if not (folder / "complete").is_file() or not (folder / "c1.json").is_file():
        raise ValueError("Pass the completed native run directory as DATA")
    refs = json.loads((folder / "c1.json").read_text())
    if len(refs) != 16 or any(len(r["ids"]) != OUTPUT_TOKENS for r in refs):
        raise ValueError(f"Expected 16 native outputs of {OUTPUT_TOKENS} tokens each")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--stage-text", type=Path, nargs=2)
    action.add_argument("--check-reference", type=Path)
    args = parser.parse_args()
    if args.stage_text:
        stage_text(*args.stage_text)
    elif args.check_reference:
        check_reference(args.check_reference)
    else:
        print(OUTPUT_TOKENS)
