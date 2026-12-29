"""Single-device ownership fixture. This check does not verify communication."""
import torch
import torch_npu
torch.npu.set_device(0)
from blockrt.runtime.tracer import DAGCapture
from blockrt.models.glm54.external import require_session
from blockrt.models.glm54.router import Router,record_routes

torch.manual_seed(87)
bias=torch.empty(256,dtype=torch.float32,device='npu').uniform_(-0.001,0.001)
router=Router(bias)
logits=torch.empty((8,256),dtype=bias.dtype,device=bias.device)
with DAGCapture() as cap,router.binding.guard():
    score,ids=router.record(logits)
    owned=[record_routes(ids,r,range(r*32,r*32+32)) for r in range(8)]
    for pair in owned:
        for x in pair:
            cap.retain_output(x)
    cap.retain_output(score)
    cap.retain_output(ids)
graph=cap.build(dynamic_shape=False,device_id=0)
require_session(graph,9)
router.binding.validate(graph,{'bias':bias})
for step,r in enumerate([0,7,None,2,None]):
    logits.normal_()
    if r is not None:
        logits[:,32*r:32*r+8].fill_(10.)
    ref,selected,_=torch_npu.npu_moe_gating_top_k(logits,k=8,k_group=1,group_count=1,
        group_select_mode=1,renorm=1,norm_type=1,out_flag=False,routed_scaling_factor=1.0,
        eps=1e-20,bias=bias)
    graph.run()
    torch.npu.synchronize()
    print('ROUTE_COMPARE',step,(selected!=ids).sum().item(),(score!=ref).sum().item(),flush=True)
    if not torch.equal(ids,selected) or not torch.equal(score,ref):
        raise ValueError('router mismatch')
    src=selected.flatten().cpu().tolist()
    assigned=[]
    for rank,(counts,rows) in enumerate(owned):
        expected=[]
        ends=[]
        for e in range(rank*32,rank*32+32):
            expected.extend(i for i,v in enumerate(src) if v==e)
            ends.append(len(expected))
        if counts.tolist()!=ends or rows.tolist()!=expected+[-1]*(64-len(expected)):
            raise ValueError('invalid cumulative counts or source rows')
        assigned.extend(expected)
    if sorted(assigned)!=list(range(64)) or graph._static_replay_count!=step+1:
        raise ValueError('missing or duplicated assignment')
print('OK_ROUTES')
