"""Install an explicit, development-only local expert segment on verification."""
from pathlib import Path
import os
import json
from hybridinfer.backends.vllm_ascend.glm54.expert_segment import ExpertSegment


def install(worker,out):
    segment=ExpertSegment(worker.model,worker.rank,os.environ['GLM_EXPERT_OPP'])
    path=Path(out)/f'takeover-{worker.rank}.jsonl'
    original=worker.verify_target
    def verify(**kw):
        begin=len(segment.history)
        with segment.activate():
            result=original(**kw)
        with path.open('a') as f:
            for row in segment.history[begin:]:
                print(json.dumps(row),file=f)
        print('EXPERT_TAKEOVER',worker.rank,segment.rounds,flush=True)
        return result
    worker.verify_target=verify
