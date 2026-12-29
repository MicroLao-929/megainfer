"""Convert the fixed native JSON token arrays to a round-trip checked text set."""
import argparse
import hashlib
import json
from pathlib import Path

from workload import OUTPUT_TOKENS


def freeze(tokenizer, inputs, output):
    data, lines, sizes = [], [], []
    for length in (512, 2048):
        path = inputs/f"in{length}-out128-c1.inputs.json"
        prompts = json.loads(path.read_text())
        if len(prompts) != 8:
            raise ValueError("each length needs 8 prompts")
        for ids in prompts:
            text = tokenizer.decode(ids, skip_special_tokens=False)
            if len(ids) != length or tokenizer.encode(text, add_special_tokens=False).ids != ids:
                raise ValueError(f"prompt {len(data)} not round-trip safe")
            data.append(ids)
            sizes.append(length)
            lines.append(json.dumps({"prompt":text, "output_tokens":OUTPUT_TOKENS}, ensure_ascii=False))
    if len(set(lines)) != 16:
        raise ValueError("duplicate requests")
    output.mkdir(parents=True, exist_ok=True)
    for file, payload in [("glm.jsonl","\n".join(lines)+"\n"), ("inputs.json",json.dumps(data))]:
        path = output/file
        if path.exists() and path.read_text() != payload:
            raise FileExistsError(f"refusing to overwrite {file}")
        if not path.exists():
            path.write_text(payload)
        print(file, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    from tokenizers import Tokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", type=Path)
    ap.add_argument("archived_inputs", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    freeze(Tokenizer.from_file(str(a.weights/"tokenizer.json")), a.archived_inputs, a.out)
