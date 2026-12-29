"""Two paged attention branches. Compare every head against native vLLM QSFA."""
import sys
import torch
import torch_npu
import vllm_ascend.vllm_ascend_C
torch.npu.set_device(0)
from blockrt.runtime.tracer import DAGCapture
from blockrt.models.glm54.qsfa import record_bank, record_merge
merge='--merge' in sys.argv
indexed='--indices' in sys.argv
if indexed:
    from blockrt.models.glm54.qsfa import record_indices
    from vllm_ascend.hisparse.c8 import compact_c8_indices
    pos=torch.empty(8,device='npu',dtype=torch.long)
    topk=torch.empty((8,2048),device='npu',dtype=torch.int32)
from blockrt.models.glm54.external import require_session


def native(q,cache,idx,table,q_end,kv_len,scale):
    return torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_vllm(
        query=q[0],key=cache,value=cache,sparse_indices=idx[0],scale_value=scale,
        sparse_block_size=1,block_table=table,actual_seq_lengths_query=q_end,
        actual_seq_lengths_kv=kv_len,layout_query='TND',layout_kv='PA_BSND',sparse_mode=0,
        attention_mode=2,quant_scale_repo_mode=1,tile_size=128,key_quant_mode=2,value_quant_mode=2,
        rope_head_dim=64,return_softmax_lse=True)


def packed():
    # Synthetic KV cache contains no model parameters.
    x=torch.zeros((3,128,1,656),dtype=torch.uint8)
    x[...,0:512].view(torch.float8_e4m3fn).copy_(torch.randn(3,128,1,512).clamp(-3,3))
    x[...,512:640].view(torch.bfloat16).copy_(torch.randn(3,128,1,64))
    x[...,640:].view(torch.float32).fill_(1.0)
    return x.npu().view(torch.float8_e4m3fn)


def indices(width,valid):
    x=torch.full((1,8,1,width),-1,dtype=torch.int32)
    for i,n in enumerate(valid):
        x[0,i,0,:n]=(torch.arange(n,dtype=torch.int32)+9*i)%300
    return x


torch.manual_seed(53)
i32=lambda v: torch.tensor(v,dtype=torch.int32,device='npu')
q=torch.zeros((1,8,8,576),dtype=torch.bfloat16,device='npu')
table=i32([[0,1,2]])
end,seq=i32([8]),i32([300])
banks=[(q,packed(),indices(width,[1]*8).npu(),table,end,seq,0.125) for width in (2048,128)]
with DAGCapture() as cap:
    if indexed:
        selected=record_indices(pos,topk)
        for t in selected:
            cap.retain_output(t)
        outputs=[record_bank(*args[:2],indices,*args[3:]) for indices,args in zip(selected,banks)]
    else:
        outputs=[record_bank(*args) for args in banks]
    if merge:
        result=record_merge(*outputs,end)
        cap.retain_output(result)
    for bank in outputs:
        for v in bank:
            cap.retain_output(v)
graph=cap.build(dynamic_shape=False,device_id=0)
require_session(graph,2+int(merge)+int(indexed))
failed=[]
for step in range(3):
    if step:
        q.copy_(torch.randn(q.shape,dtype=q.dtype))
    table.copy_(i32([[0,1,2],[2,0,1],[1,2,0]])[step:step+1])
    valid=[[0,1,127,128,129,256,0,300],[1,0,3,127,128,12,0,19]]
    for b,args in enumerate(banks):
        counts=valid[b][step:]+valid[b][:step]
        args[2].copy_(indices(args[2].shape[-1],counts))
        for value in outputs[b]:
            value.fill_(float('nan'))
    if indexed:
        # Include an early window, the first page crossing, and a rejected prefix.
        pos.copy_(torch.arange(8,dtype=torch.long)+[4,127,119][step])
        raw=torch.arange(2048,dtype=torch.int32).repeat(8,1)
        raw[:,1::5]=-1
        raw[::3,:]=-1
        raw[1,2:5]=1
        topk.copy_(raw)
        primary=compact_c8_indices(topk.masked_fill((topk<0)|(topk>pos[:,None]),-1))
        local=(pos+1-128).clamp_min(0)[:,None]+torch.arange(128,device='npu')
        local=local.masked_fill(local>pos[:,None],-1).int()
        for b,tensor in enumerate((primary,local)):
            banks[b][2].copy_(tensor.view_as(banks[b][2]))
            selected[b].fill_(-7)
    refs=[native(*args) for args in banks]
    if merge:
        result.fill_(float('nan'))
        from vllm_ascend.models.glm54.attention import _merge_banks
        merged_ref=_merge_banks(*refs,end)
    graph.run()
    torch.npu.synchronize()
    for b,ref in enumerate(refs):
        # GLM _bank_state masks the LSE when mass == 0. Both the native
        # and MK APIs may use 0 or -FLT_MAX for the unused empty-row max.
        mask=ref[2].reshape(8,8)>0
        if indexed:
            if not torch.equal(selected[b],banks[b][2]) or not torch.equal(raw,topk.cpu()):
                raise RuntimeError('wrong or overwritten index producer')
            expected_live=(banks[b][2][0,:,0,0].cpu()>=0).view(8,1).expand(8,8)
        else:
            expected_live=torch.tensor(valid[b][step:]+valid[b][:step]).view(8,1).expand(8,8)>0
        if not torch.equal(expected_live,mask.cpu()):
            raise RuntimeError('native valid rows disagree with constructed fixture')
        for k,(actual,expected) in enumerate(zip(outputs[b],ref)):
            expected=expected.reshape_as(actual)
            live=mask.view(1,8,8,1).expand_as(actual)
            a=actual.cpu().float()
            e=expected.cpu().float()
            ok=torch.equal(a[live.cpu()],e[live.cpu()])
            if k==1:
                print("EMPTY_MAX",step,b, "mk",a[~live.cpu()].flatten().tolist()[:9],
                      "native", e[~live.cpu()].flatten().tolist()[:9])
            if k in (0,2) and a[~live.cpu()].count_nonzero():
                ok=False
            if k==1:
                unused=a[~live.cpu()]
                if not ((unused==0)|(unused==-torch.finfo(torch.float32).max)).all():
                    ok=False
                mk_mass=outputs[b][2].cpu()
                ref_mass=ref[2].cpu().reshape_as(a)
                mk_lse=(a+mk_mass.log()).masked_fill(mk_mass<=0,-torch.inf)
                ref_lse=(e+ref_mass.log()).masked_fill(ref_mass<=0,-torch.inf)
                if not torch.equal(mk_lse,ref_lse):
                    ok=False
            diff=(a-e)[live.cpu()].abs().max().item()
            print('BANK_COMPARE',step,b,k,ok,diff,flush=True)
            if not ok:
                failed.append((step,b,k))
    if merge:
        got=result[0].cpu()
        expected=merged_ref.cpu()
        count=(got!=expected).sum().item()
        print("MERGE_ERRORS",step,count,(got.float()-expected.float()).abs().max().item())
        if count:
            failed.append((step,"merged"))
if failed or graph._static_replay_count!=3:
    raise RuntimeError(f'QSFA mismatch {failed}')
print('OK_BANK',graph._static_replay_count)
