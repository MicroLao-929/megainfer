"""Infer native BF16 parenthesization from exact cancellation, verify on independent data."""
from itertools import combinations
from pathlib import Path
import json
import os
import socket
import torch
import torch_npu
from torch import distributed as dist
import torch.multiprocessing as mp

os.environ['HCCL_OP_EXPANSION_MODE']='AIV'
os.environ['HCCL_BUFFSIZE']='512'
os.environ['VLLM_HOST_IP']='127.0.0.1'
cases=[(i,j,k) for i,j in combinations(range(8),2) for k in range(8) if k not in (i,j)]


def tree(bits,leaves):
    if len(leaves)==1:
        return leaves[0]
    # The lowest common ancestor of the first leaf and the root's other
    # child contains every leaf. Leaves in the same child have a closer pair.
    first=leaves[0]
    child=[first]
    for second in leaves[1:]:
        if any(bits[cases.index((first,second,k))] for k in leaves if k not in (first,second)):
            child.append(second)
    rest=[v for v in leaves if v not in child]
    if not rest:
        raise ValueError('not a binary BF16 tree')
    return (tree(bits,child),tree(bits,rest))


def reduce_by(t,x):
    if isinstance(t,int):
        return x[t]
    return reduce_by(t[0],x)+reduce_by(t[1],x)


def run(rank,port):
    torch.npu.set_device(rank)
    dist.init_process_group('hccl',rank=rank,world_size=8,init_method=f'tcp://127.0.0.1:{port}')
    n=6144*8
    values=torch.zeros(8,256,dtype=torch.bfloat16)
    for p,(i,j,k) in enumerate(cases):
        values[i,p]=4096
        values[j,p]=-4096
        values[k,p]=1
    local=values[rank].repeat(n//256).view(8,6144).npu()
    dist.all_reduce(local)
    masks=local.cpu().view(-1,256)[:,:len(cases)].int().tolist()
    torch.manual_seed(78271)
    x=torch.randn(8,n,dtype=torch.bfloat16)
    y=x[rank].view(8,6144).npu()
    dist.all_reduce(y)
    y=y.cpu().view(-1,256)
    float_errors=(x.float().sum(0).bfloat16().view_as(y)!=y).sum().item()
    seq=x[0]
    for a in x[1:]:
        seq=seq+a
    seq_errors=(seq.view_as(y)!=y).sum().item()
    blocks=[]
    errors=0
    for i,mask in enumerate(masks):
        try:
            t=tree(mask,list(range(8)))
            bad=(reduce_by(t,x[:,i*256:(i+1)*256])!=y[i]).sum().item()
        except ValueError:
            t=None
            bad=256
        errors+=bad
        if not blocks or blocks[-1][1]!=t:
            blocks.append([i,t])
    print('REDUCTION',rank,len(blocks),errors,float_errors,seq_errors,flush=True)
    Path(f'order-{rank}.json').write_text(json.dumps(dict(blocks=blocks,errors=errors,
        fp32=float_errors,sequential=seq_errors,patterns=[sum(b) for b in masks])))
    dist.barrier()
    dist.destroy_process_group()


if __name__=='__main__':
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        port=s.getsockname()[1]
    mp.spawn(run,args=(port,),nprocs=8,join=True)
