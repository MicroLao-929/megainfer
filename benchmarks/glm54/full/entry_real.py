"""Use actual native GLM54 vocabulary and gamma, with no second model load."""
from pathlib import Path
import os
import torch


def open_arena(rank,out):
    import torch_npu
    torch.npu.set_device(rank)
    os.environ['MK_ALLREDUCE_ONEHOT']='0'
    from blockrt.models.glm54.symmetric import SymmetricArena
    import ctypes
    lib=ctypes.CDLL(str(Path(out).parent/'libglm54_shmem.so'))
    callback=ctypes.CFUNCTYPE(None,ctypes.c_int,ctypes.c_char_p)
    logger=callback(lambda level,msg: print('SHMEM',level,msg.decode(errors='replace')[:320],flush=True)
                    if level>=2 else None)
    lib.aclshmemx_set_extern_logger.argtypes=[callback]
    lib.aclshmemx_set_extern_logger(logger)
    arena=SymmetricArena(Path(out).parent/'libglm54_shmem.so',rank,int(os.environ['GLM_SHMEM_PORT']))
    arena.logger=logger
    print('ARENA_READY',rank,flush=True)
    return arena


def install(worker,out,arena):
    from hybridinfer.backends.vllm_ascend.glm54.entry_segment import EntrySegment
    original=worker.verify_target
    old_close=worker.close
    segment=None
    def verify(**kw):
        nonlocal segment
        if segment is None:
            segment=EntrySegment(worker.model,worker.rank)
        with segment.activate(kw['input_ids']):
            y=original(**kw)
        print('REAL_ENTRY',worker.rank,segment.graph._static_replay_count,flush=True)
        return y
    def close():
        nonlocal segment
        segment=None
        arena.close()
        old_close()
    worker.verify_target=verify
    worker.close=close
