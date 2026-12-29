"""A5 direct NZ projection with varying E8M0 pairs and a CPU analytical reference."""
import torch
import torch_npu
torch.npu.set_device(0)
import blockrt.ops.ascendc
from blockrt.runtime.tracer import DAGCapture
from blockrt.models.glm54.linear import _record_nz
from blockrt.models.glm54.external import FrozenWeights,require_session
torch.manual_seed(142)
for k,n in ((6144,3072),(1536,6144),(2048,4096),(2048,6144)):
    # Generate a single physical synthetic table. Raw values vary by K group
    # and channel. No second weight is allocated on the device.
    signs=torch.randint(0,2,(k//32,n),dtype=torch.uint8)
    host=(56+128*signs).view(k//32,n//32,32).permute(1,0,2)
    raw=host[:,:,None,:].expand(n//32,k//32,32,32).contiguous().view(k,n)
    w=raw.npu().view(torch.float8_e4m3fn)
    exponents=torch.randint(122,128,(k//64,n,2),dtype=torch.uint8)
    ws=exponents.npu()
    refw=(1-2*signs.float())*2.**(exponents.transpose(1,2).reshape(k//32,n).float()-127)
    x=torch.empty((8,k),device='npu',dtype=torch.bfloat16)
    guard=FrozenWeights({'weight':w,'scale':ws})
    with DAGCapture() as cap,guard.guard():
        q,a=torch.ops.mk_ascendc.dynamic_mx_quant(x)
        y=_record_nz(q,w,a,ws)
        for t in (q,a,y):
            cap.retain_output(t)
    g=cap.build(dynamic_shape=False,device_id=0)
    require_session(g,2)
    guard.validate(g,guard.refs)
    for j in range(5):
        x.normal_()
        if j==1:
            x.fill_(0.5)
        if j==2:
            x.mul_(4)
        # Exact-dyadic inputs isolate scale addressing from accumulation order.
        if j>=3:
            values=torch.randint(-2,3,(8,k),dtype=torch.int32).bfloat16()
            x.copy_(values*(0.25 if j==3 else 4.))
        r,s=torch_npu.npu_dynamic_mx_quant(x,dst_type=torch.float8_e4m3fn,scale_alg=0)
        y.fill_(float('nan'))
        g.run()
        torch.npu.synchronize()
        qdiff=(r.view(torch.uint8)!=q.view(torch.uint8)).sum().item()
        sdiff=(s.view(torch.uint8)!=a.view(torch.uint8)).sum().item()
        aa=a.view(torch.uint8).cpu().float().reshape(8,k//32)
        decoded=q.view(torch.uint8).cpu().view(torch.float8_e4m3fn).float().reshape(8,k//32,32)
        products=decoded.sum(2)*(2.**(aa-127))
        expected=(products@refw).bfloat16()
        bad=(expected!=y.cpu()).sum().item()
        print('MX_COMPARE',k,n,j,qdiff,sdiff,bad,(y.cpu().float()-expected.float()).abs().max().item(),flush=True)
        if j in (0,2) and bad:
            print("MX_RANDOM_CPU_DIFF",k,n,j,bad,
                  "requires separate check against native NPU reduction",flush=True)
        if qdiff or sdiff or (bad and j not in (0,2)) or g._static_replay_count!=j+1:
            raise RuntimeError('invalid NZ projection or dynamic quant')
        guard.validate(g,guard.refs)
print("OK_MX_DYADIC")
