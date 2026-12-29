"""Exercise the entry and three Dense boundaries on actual free-generation inputs."""
from contextlib import ExitStack
from pathlib import Path
import json


def install(worker,out,arena):
    from hybridinfer.backends.vllm_ascend.glm54.entry_segment import EntrySegment
    from hybridinfer.backends.vllm_ascend.glm54.dense_segment import DenseBoundary
    original=worker.verify_target
    previous_close=worker.close
    entry=None
    blocks=[]
    path=Path(out)/f'regions-{worker.rank}.jsonl'
    def verify(**kw):
        nonlocal entry
        if entry is None:
            entry=EntrySegment(worker.model,worker.rank)
            for slot in range(3):
                blocks.append(DenseBoundary(entry.core,slot,worker.rank))
        with ExitStack() as stack:
            stack.enter_context(entry.activate(kw['input_ids']))
            for block in blocks:
                stack.enter_context(block.activate())
            result=original(**kw)
        counts=[t.graph._static_replay_count for t in (entry,*blocks)]
        if len(set(counts))!=1:
            raise RuntimeError('not all graphs produced an output')
        with path.open('a') as f:
            print(json.dumps(counts),file=f)
        print('REGIONS',worker.rank,counts,flush=True)
        return result
    def close():
        nonlocal entry
        blocks.clear()
        entry=None
        arena.close()
        previous_close()
    worker.verify_target=verify
    worker.close=close
