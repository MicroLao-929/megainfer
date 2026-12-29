"""Check GLM indexer projection, LayerNorm, rotation and in-place writes."""
import torch
import torch_npu
torch.npu.set_device(0)
import blockrt.ops.ascendc
from blockrt.ops.ascendc.matmul_colmajor import _impl_matmul_colmajor
from blockrt.ops.ascendc.layer_norm_v4 import _kernel_bundle
from blockrt.runtime.tracer import DAGCapture
from blockrt.models.glm54.attention import _node,pack_query
from blockrt.models.glm54.prolog import cache_version
from blockrt.models.glm54.indexer import split_projection
from blockrt.models.glm54.external import require_session,FrozenWeights

torch.manual_seed(49)
def bf(*shape):
    return torch.empty(shape,dtype=torch.bfloat16,device='npu')
x=bf(8,6144)
w=bf(160,6144).normal_(std=.02)
gamma=torch.empty(128,dtype=torch.float32,device='npu').uniform_(0.5,1.2)
beta=torch.empty_like(gamma).normal_(std=.08)
shape=torch.tensor([128],dtype=torch.int32,device='npu')
q=bf(8,4096)
cos,sin=bf(8,1,1,64),bf(8,1,1,64)
slots=torch.arange(8,device='npu',dtype=torch.long)
kv=bf(1752,128,1,128)
a,b=bf(8,8,512),bf(8,8,64)
refs=dict(linear=w,gamma=gamma,beta=beta)
guard=FrozenWeights(refs)
with DAGCapture() as cap,guard.guard():
    both=_impl_matmul_colmajor(x,w,1,10)
    k,scores=split_projection(both)
    aux=[torch.empty(8,1,dtype=torch.float32,device='npu') for _ in range(2)]
    norm=_node('layer_norm_v4_a5',[k,shape,gamma,beta],[torch.empty_like(k),*aux],
               dict(epsilon=1e-6),_kernel_bundle)[0]
    rotated=bf(8,32,128)
    updated=cache_version(kv,index=True)
    _node('glm54_rotate_store',[q,norm,cos,sin,kv,slots],[rotated,updated])
    packed=pack_query(a,b)
    for t in (both,k,scores,norm,rotated,updated,packed):
        cap.retain_output(t)
graph=cap.build(dynamic_shape=False,device_id=0)
require_session(graph,5)
guard.validate(graph,refs)
def rope(t):
    heads=t.reshape(8,-1,128).float()
    first,second=heads[...,:64:2],heads[...,1:64:2]
    c,s=cos.view(8,1,64)[...,:32].float(),sin.view(8,1,64)[...,:32].float()
    left=torch.stack([first*c-second*s,second*c+first*s],-1).flatten(-2)
    return torch.cat((left,heads[...,64:]),-1).bfloat16()
fail=False
for i,start in enumerate([0,125,2053,122]):
    slots.copy_(torch.arange(8)+start)
    for t in (x,q,cos,sin,a,b):
        t.normal_()
    kv.fill_(11.)
    ref=x@w.t()
    normalized=torch.nn.functional.layer_norm(ref[:,:128].float(),(128,),gamma,beta,1e-6).bfloat16()
    graph.run()
    torch.npu.synchronize()
    actual=kv.flatten(0,1)
    got=actual.index_select(0,slots)
    actual.index_fill_(0,slots,11.)
    pairs=[(both,ref),(scores,ref[:,128:]),(norm,normalized),(rotated,rope(q)),
           (got,rope(normalized)),(packed[0],torch.cat([a,b],dim=-1))]
    diffs=[(left!=right).sum().item() for left,right in pairs]
    diffs.append((actual!=11).sum().item())
    print("ROTATE_COMPARE",i,diffs,flush=True)
    fail|=any(diffs) or graph._static_replay_count!=i+1
if fail:
    raise RuntimeError('GLM54 indexer prep mismatch')
print("OK_ROTATE")
