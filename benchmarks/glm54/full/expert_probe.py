"""A5 static W13 (MIX) -> W2 (Cube) -> Add (Vector) synthetic conformance."""
import sys
import torch
import torch_npu
torch.npu.set_device(0)
import blockrt.ops.ascendc
from blockrt.models.glm54.grouped import _record,W13,W2
from blockrt.models.glm54.external import FrozenWeights,require_session
from blockrt.runtime.tracer import DAGCapture


def u8(*shape):
    return torch.empty(shape,dtype=torch.uint8,device='npu')


def first(x,s,groups,w,scale):
    return torch_npu.npu_grouped_matmul_swiglu_quant_v2(
        x=x.view(torch.float4_e2m1fn_x2),weight=[w],group_list=groups,
        weight_scale=[scale],x_scale=s.view(torch.float8_e8m0fnu).view(64,96,2),
        dequant_mode=2,quant_mode=2,dequant_dtype=torch.float32,
        quant_dtype=torch_npu.float4_e2m1fn_x2,x_dtype=torch_npu.float4_e2m1fn_x2,
        weight_dtype=torch_npu.float4_e2m1fn_x2,weight_scale_dtype=torch_npu.float8_e8m0fnu,
        x_scale_dtype=torch_npu.float8_e8m0fnu)


x,s=u8(64,3072),u8(64,192).fill_(123)
groups=torch.zeros(32,device='npu',dtype=torch.long)
a=u8(32,4096,3072).transpose(1,2)
sa=u8(32,4096,96,2).fill_(122).transpose(1,2)
b=u8(32,32,384,16,32)
sb=u8(32,6144,32,2).fill_(123)
for i in range(32):
    a.transpose(1,2)[i].fill_(0x11 if i%2==0 else 0x22)
    b[i].fill_(0x11 if i%2==0 else 0x22)
guard=FrozenWeights(dict(w13=a,w13_scale=sa,w2=b,w2_scale=sb))
arenas=[u8((16<<20)+1024) for _ in range(2)]
with DAGCapture() as cap,guard.guard():
    mid,smid=_record(sys.argv[1],W13,x,s,groups,a,sa,arenas[0][512:-512])
    y,=_record(sys.argv[1],W2,mid,smid,groups,b,sb,arenas[1][512:-512])
    z=torch.ops.mk_ascendc.add(y,y)
    for t in (mid,smid,y,z):
        cap.retain_output(t)
dag=cap.build(dynamic_shape=False,device_id=0)
require_session(dag,3)
print("EXPERT_SLOTS",guard.validate(dag,guard.refs),flush=True)
for step,counts in enumerate([[2]*32,[64]+[0]*31,[0]*31+[64],[1,3]*16,[0]*32,
                              [0]*29+[1,0,0],[3,0,5]+[0]*29,[2]*32]):
    valid=sum(counts)
    groups.copy_(torch.tensor(counts,dtype=torch.long).cumsum(0))
    x.fill_(0x11 if step%2==0 else 0x22)
    if step==4:
        s.fill_(121)
    ref,rs=first(x,s,groups,a,sa)
    for scratch in arenas:
        scratch.fill_(0x52+step)
    mid.fill_(255)
    smid.fill_(255)
    y.fill_(float('nan'))
    z.fill_(float('nan'))
    dag.run()
    torch.npu.synchronize()
    q=ref.view(torch.uint8).cpu()
    scales=rs.view(torch.uint8).cpu().view(64,64)
    diff1=(mid[:valid].cpu()!=q[:valid]).sum().item()
    diff2=(smid.cpu().view(64,64)[:valid]!=scales[:valid]).sum().item()
    # With uniform packed synthetic NZ weights, each down column is the same dot.
    lut=torch.tensor([0.,.5,1.,1.5,2.,3.,4.,6.,-0.,-.5,-1.,-1.5,-2.,-3.,-4.,-6.])
    values=(lut[(q&15).long()]+lut[(q>>4).long()]).view(64,64,16).sum(2)
    expected=(values*(2.**(scales.float()-127))).sum(1)[:valid]
    expected*=torch.tensor([(.5 if i%2==0 else 1.)/16 for i,n in enumerate(counts) for _ in range(n)])
    expected=expected.to(torch.bfloat16).view(valid,1)
    diff3=(y[:valid].cpu()!=expected).sum().item()
    diff4=(z[:valid].cpu()!=expected*2).sum().item()
    changed=[(u!=0x52+step).sum().item() for u in arenas]
    print("EXPERT_COMPARE",step,diff1,diff2,diff3,diff4,changed,
          valid,y[0,0].item() if valid else None,expected[0].item() if valid else None,flush=True)
    if any([diff1,diff2,diff3,diff4,*changed]) or dag._static_replay_count!=step+1:
        raise RuntimeError('expert chain conformance failed')
    guard.validate(dag,guard.refs)
print("OK_W13_W2")
