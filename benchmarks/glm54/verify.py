"""Independent streaming correctness client. Never derive token IDs from text."""
import argparse
import concurrent.futures as futures
import hashlib
import json
import time
import urllib.request
from pathlib import Path

from workload import OUTPUT_TOKENS


def post(base, path, payload):
    req = urllib.request.Request(base + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=300)


def generate(base, prompt, n):
    body = dict(model="glm54", prompt=prompt, temperature=0, ignore_eos=True,
                stream=True, return_token_ids=True, max_tokens=n, add_special_tokens=False,
                stream_options={"include_usage": True})
    ids, chunks, stamps, done, usage = [], [], [], False, {}
    start = time.monotonic()
    with post(base, "/v1/completions", body) as resp:
        for line in resp:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            row = json.loads(data)
            if row.get("error"):
                raise ValueError("server returned error")
            usage = row.get("usage") or usage
            for choice in row.get("choices", []):
                packet = choice.get("token_ids") or []
                if packet:
                    stamps.append(time.monotonic() - start)
                    chunks.append(len(packet))
                    ids.extend(packet)
    if not done or len(ids) != n or usage.get("completion_tokens") != n or usage.get("prompt_tokens") != len(prompt):
        raise ValueError(f"incomplete response, usage={usage}, ids={len(ids)}")
    return dict(ids=ids, chunks=chunks, timestamps=stamps,
                input_digest=hashlib.sha256(json.dumps(prompt).encode()).hexdigest())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=OUTPUT_TOKENS)
    parser.add_argument("--check-text", type=Path)
    a = parser.parse_args()
    prompts = json.loads(a.inputs.read_text())
    if a.check_text:
        for prompt, line in zip(prompts, a.check_text.read_text().splitlines(), strict=True):
            with post(a.url, "/tokenize", dict(model="glm54", prompt=json.loads(line)["prompt"],
                                                add_special_tokens=False)) as response:
                if json.load(response)["tokens"] != prompt:
                    raise ValueError("server tokenization changed benchmark input")
    from progress import Progress
    observer=Progress("precision",len(prompts))
    def measured(item):
        slot,prompt=item
        try:
            value=generate(a.url,prompt,a.tokens)
        except BaseException:
            observer.report(slot,False)
            raise
        observer.report(slot,True)
        return value
    try:
        with futures.ThreadPoolExecutor(max_workers=a.concurrency) as pool:
            rows=list(pool.map(measured,enumerate(prompts,1)))
    finally:
        observer.close()
    a.output.write_text(json.dumps(rows))
    print(f"verified transport {len(rows)} requests of {a.tokens} tokens C{a.concurrency}")


if __name__ == "__main__":
    main()
