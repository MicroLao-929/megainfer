"""TP8 variable token/shard test. Generates one synthetic table per device."""
import json
import os
from pathlib import Path
import socket
from datetime import timedelta

def rank_main(r, init_port, comm_port):
    import torch
    import torch_npu
    from torch import distributed as dist
    torch.npu.set_device(r)
    dist.init_process_group("hccl", init_method=f'tcp://127.0.0.1:{init_port}',rank=r,
                            world_size=8,timeout=timedelta(seconds=150))
    os.environ["MK_KERNEL_CACHE_DIR"]=str(Path.cwd()/f"cache-{r}")
    os.environ["MK_ALLREDUCE_ONEHOT"]="0"
    from blockrt.models.glm54.symmetric import SymmetricArena
    from blockrt.models.glm54.entry import Embedding, EntrySession
    arena=SymmetricArena(Path.cwd().parent/"libglm54_shmem.so",r,comm_port)
    start=64*r
    w=torch.empty((64,6144),dtype=torch.bfloat16,device='npu')
    for i in range(64):
        w[i].fill_((i+start)%127+1)
    entry=Embedding(w,start,start+64,0,512,512)
    test=EntrySession(entry,r)
    trace=[]
    for case in [[64*i for i in range(8)],[64*i+63 for i in reversed(range(8))],
                 [0,63,64,511,511,1,1,1],[1]*8]:
        ids=torch.tensor(case,dtype=torch.long,device='npu')
        test.output.fill_(float('nan'))
        y=test(ids)
        torch.npu.synchronize()
        expected=torch.tensor([(i%127)+1 for i in case],dtype=w.dtype).view(8,1).expand(8,6144)
        if not torch.equal(y.cpu(),expected):
            raise RuntimeError(f"bad TP embedding on rank {r}: {y[:,0].tolist()}")
        trace.append(test.graph._static_replay_count)
    print("EMBED_OK",r,trace,flush=True)
    Path(f"r{r}.json").write_text(json.dumps(dict(rank=r,trace=trace,nodes=test.required,
                                                    binding=test.before_replay())))
    dist.barrier()
    del test
    arena.close()
    dist.destroy_process_group()


def main():
    import torch.multiprocessing as mp
    with socket.socket() as a, socket.socket() as b:
        a.bind(("127.0.0.1",0))
        b.bind(("127.0.0.1",0))
        ports=a.getsockname()[1], b.getsockname()[1]
    mp.spawn(rank_main, args=ports, nprocs=8, join=True)


if __name__=="__main__":
    main()
