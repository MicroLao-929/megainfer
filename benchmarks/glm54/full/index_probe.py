"""CANN BF16 indexer feeding the registered Loop2 mask and compaction nodes."""
import sys
import torch
import torch_npu
torch.npu.set_device(0)
from blockrt.runtime.tracer import DAGCapture
from blockrt.models.glm54.indexer import record_indexer,split_projection
from blockrt.models.glm54.qsfa import record_indices
from blockrt.models.glm54.external import require_session

torch.manual_seed(28)
q=torch.empty((8,32,128),device='npu',dtype=torch.bfloat16)
cache=torch.empty((1752,128,1,128),device='npu',dtype=q.dtype)
cache[:32].normal_()
score_input=torch.empty((8,160),device='npu',dtype=q.dtype)
scores=score_input[:,128:]
qend=torch.tensor([0,8],dtype=torch.int32,device='npu')[1:]
kend=torch.tensor([256],dtype=torch.int32,device='npu')
table=torch.zeros((1,64),device='npu',dtype=torch.int32)
pos=torch.arange(8,device='npu',dtype=torch.long)
area=torch.empty((20<<20)+1024,dtype=torch.uint8,device='npu')
with DAGCapture() as cap:
    local_key,packed=split_projection(score_input)
    ids=record_indexer(sys.argv[1],q,cache,packed,qend,kend,table,area[512:-512])
    main,local=record_indices(pos,ids)
    for t in (ids,main,local,local_key,packed):
        cap.retain_output(t)
g=cap.build(dynamic_shape=False,device_id=0)
require_session(g,3)
failed=[]
for step,n in enumerate((127,129,520,2056,2113,119,2056,2113)):
    q.normal_()
    if step>=6:
        score_input.fill_(1.)
    else:
        score_input.normal_()
    pos.copy_(torch.arange(n-8,n))
    table[0,:32].copy_(torch.randperm(32,dtype=torch.int32))
    kend.fill_(n)
    area.fill_(32+step)
    for t in (ids,main,local):
        t.fill_(-2)
    expected,_=torch_npu.npu_lightning_indexer(query=q,key=cache,weights=scores,actual_seq_lengths_query=qend,
        actual_seq_lengths_key=kend,block_table=table,layout_query='TND',layout_key='PA_BSND',
        sparse_count=2048,sparse_mode=3)
    g.run()
    torch.npu.synchronize()
    r=expected.cpu().view(8,2048)
    compact=torch.full_like(r,-1)
    window=torch.full((8,128),-1,dtype=torch.int32)
    for i,limit in enumerate(range(n-8,n)):
        valid=r[i][(r[i]>=0)&(r[i]<=limit)]
        compact[i,:len(valid)]=valid
        start=max(0,limit+1-128)
        window[i,:limit+1-start]=torch.arange(start,limit+1)
    diffs=[(a.cpu().view_as(b)!=b).sum().item() for a,b in zip((ids,main,local),(r,compact,window))]
    diffs.extend([(local_key!=score_input[:,:128]).sum().item(),(packed!=scores).sum().item()])
    changes=sum((t!=32+step).sum().item() for t in (area[:512],area[-512:]))
    print("INDEX_COMPARE",step,n,diffs,changes,g._static_replay_count,flush=True)
    if n>2048:
        got=ids.cpu()
        setdiff=[len(set(x.tolist())-set(y.tolist())) for x,y in zip(got,r)]
        print('INDEX_DETAIL',step,(got!=r).sum(1).tolist(),setdiff,got[1,:6].tolist(),r[1,:6].tolist())
        # Discriminate packed loads from strided loads using synthetic dynamic
        # activations. No learned weights are involved in this experiment.
        raw=score_input.view(-1)[128:128+8*32].view(8,32)
        alt,_=torch_npu.npu_lightning_indexer(query=q,key=cache,weights=raw,actual_seq_lengths_query=qend,
            actual_seq_lengths_key=kend,block_table=table,layout_query='TND',layout_key='PA_BSND',
            sparse_count=2048,sparse_mode=3)
        print('INDEX_PACKED',step,(got!=alt.cpu().view_as(got)).sum().item())
    if any(diffs) or changes or g._static_replay_count!=step+1:
        failed.append(n)
if failed:
    raise RuntimeError(f'indexer conformance failed {failed}')
print("OK_INDEX")
