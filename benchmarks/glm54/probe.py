"""Launch eight independent Python ranks with shared rendezvous, fail together."""
import argparse
import json
import os
from pathlib import Path

from workload import OUTPUT_TOKENS
import hashlib
import socket
import subprocess
import sys
import time


def rank_main(a):
    from hybridinfer import create
    import torch
    import torch.distributed as dist
    if os.environ.get("GLM_INSPECT") in ("entry","dense","regions","output","prefix","moe"):
        from entry_real import open_arena
        arena = open_arena(a.rank, a.out)
    extra={}
    if a.backend=="megakernel_target":
        extra=dict(damp_artifact=os.environ.get("GLM_DAMP"),target_end=int(os.environ["GLM_TARGET_END"]),audit_dir=a.out,
                   shmem_library=os.environ["GLM_SHMEM_LIB"],shmem_port=int(os.environ["GLM_SHMEM_PORT"]),
                   kernel_cache=a.out/"mk-cache",artifacts=dict(mla=os.environ["GLM_PROLOG"],
                       gate=os.environ["GLM_GATE"],experts=os.environ["GLM_EXPERT_OPP"],
                       index_k=os.environ["GLM_INDEX_K"]))
    worker = create(dict(model="glm54", backend=a.backend, model_dir=os.environ["WEIGHT"],
                         ordinal=a.rank, port=a.port, mtp=a.mtp, **extra))
    weight_audit=None
    if a.backend=="megakernel_target":
        from weight_audit import WeightAudit
        weight_audit=WeightAudit(worker,a.out)
        if os.environ.get('GLM_REGION_WITNESS')=='1':
            from witness import install
            install(worker,a.out)
    if os.environ.get("GLM_INSPECT") == "inventory":
        from inventory import install
        install(worker, a.out)
    elif os.environ.get("GLM_INSPECT") == "gmm":
        from gmm_probe import install
        install(worker, a.out)
    elif os.environ.get("GLM_INSPECT") == "expert":
        from expert_real import install
        install(worker, a.out)
    elif os.environ.get("GLM_INSPECT") == "takeover":
        from takeover import install
        install(worker, a.out)
    elif os.environ.get("GLM_INSPECT") == "addresses":
        from addresses import install
        install(worker, a.out)
    elif os.environ.get("GLM_INSPECT") == "descriptors":
        from descriptors import install
        install(worker, a.out)
    elif os.environ.get("GLM_INSPECT") in ("entry","dense","regions","output","prefix","moe"):
        if os.environ["GLM_INSPECT"] == "moe":
            from moe_real import install
        elif os.environ["GLM_INSPECT"] == "prefix":
            from prefix_real import install
        elif os.environ["GLM_INSPECT"] == "output":
            from output_real import install
        elif os.environ["GLM_INSPECT"] == "regions":
            from regions import install
        elif os.environ["GLM_INSPECT"] == "dense":
            from dense_real import install
        else:
            from entry_real import install
        install(worker, a.out, arena)
    elif os.environ.get("GLM_INSPECT") == "attention":
        from attention_real import install
        install(worker, a.out)
    elif os.environ.get("GLM_INSPECT") == "prolog":
        from prolog_real import install
        install(worker,a.out)
    requests = json.loads(a.inputs.read_text())
    if not 0 < a.count <= len(requests):
        raise ValueError("requested cases missing")
    try:
        mode = os.environ.get("GLM_RSI_MODE") if weight_audit else None
        if mode in ("stream","hot"):
            import faulthandler
            from rank_channel import RankChannel
            worker.channel=RankChannel(a.rank)
            print("IPC_READY",a.rank,flush=True)
            worker.channel.barrier()
            print("IPC_ONLINE",a.rank,flush=True)
            import signal
            faulthandler.register(signal.SIGUSR2,all_threads=True)
        if mode in ("stream","delta") and os.environ.get("GLM_RSI_PROJECT"):
            cfg=Path(os.environ["GLM_RSI_PROJECT"])/"models/glm54/assembly.json"
            if cfg.is_file():
                from hybridinfer.backends.vllm_ascend.glm54.hot import compose_stack,compose_cat
                worker.assemble_target={"cat":compose_cat,"stack":compose_stack}[json.loads(cfg.read_bytes())["assembly"]]
        if mode == "stream":
            from stream_rank import serve
            serve(worker, weight_audit, a, requests)
        elif mode == "delta":
            from delta import inspect_case
            inspect_case(worker,weight_audit,a,requests)
        elif mode == "hot":
            from hot_trial import exercise
            exercise(worker, weight_audit, a, requests)
        elif mode:
            raise ValueError(f"Unknown trial: {mode}")
        for i, tokens in enumerate([] if mode else requests[:a.count]):
            dp = 0
            t0 = time.monotonic()
            result = worker.infer(dict(token_ids=tokens, max_new_tokens=a.tokens, dp=dp, ignore_eos=True))
            result["seconds"] = time.monotonic()-t0
            if weight_audit is not None:
                weight_audit.record()
            result["input_digest"] = hashlib.sha256(json.dumps(tokens).encode()).hexdigest()
            result["mtp"] = a.mtp
            result["index"] = i
            with (a.out/f"rank-{a.rank}.jsonl").open("a") as f:
                print(json.dumps(result), file=f)
            print("GLM54_RESULT", a.rank, dp, i, result["seconds"], flush=True)
        if mode in ("stream","hot"):
            faulthandler.unregister(signal.SIGUSR2)
            worker.channel.barrier()
            worker.channel.close()
        torch.npu.synchronize()
        dist.barrier()
    finally:
        worker.close()
    from vllm.distributed import destroy_model_parallel, destroy_distributed_environment
    destroy_model_parallel()
    destroy_distributed_environment()


def launch(a):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        if os.environ.get("GLM_INSPECT") in ("entry","dense","regions","output","prefix","moe","target"):
            with socket.socket() as sync:
                sync.bind(("127.0.0.1", 0))
                os.environ["GLM_SHMEM_PORT"] = str(sync.getsockname()[1])
    workers = []
    links=[socket.socketpair() for _ in range(7)] if os.getenv("GLM_RSI_MODE") in ("stream","hot") else []
    try:
        for r in range(8):
            with (a.out/f"rank-{r}.log").open("x") as log:
                fds=tuple(x.fileno() for x,_ in links) if not r else ((links[r-1][1].fileno(),) if links else ())
                env=os.environ.copy()
                if fds:env["GLM_CONTROL_FDS"]=",".join(map(str,fds))
                workers.append(subprocess.Popen(
                    [sys.executable, "-u", *sys.argv, "--rank", str(r), "--port", str(port)],
                    stdout=log, stderr=subprocess.STDOUT,env=env,pass_fds=fds))
        for x,y in links:x.close();y.close()
        while True:
            rc = [p.poll() for p in workers]
            if any(c not in (0, None) for c in rc):
                raise RuntimeError(f"GLM ranks failed: {rc}")
            if all(c == 0 for c in rc):
                break
            time.sleep(2)
    finally:
        for p in workers:
            if p.poll() is None:
                p.terminate()
        for p in workers:
            try:
                p.wait(8)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
    print("GLM54_ALL_RANKS_DONE")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--backend", choices=["vllm_ascend_model", "megakernel_target"], default="vllm_ascend_model")
    p.add_argument("--rank", type=int, default=-1)
    p.add_argument("--port", type=int)
    p.add_argument("--count", type=int, default=2)
    p.add_argument("--tokens", type=int, default=OUTPUT_TOKENS)
    p.add_argument("--mtp", type=int, choices=(0,7), default=0)
    args = p.parse_args()
    if args.rank == -1:
        launch(args)
    else:
        rank_main(args)
