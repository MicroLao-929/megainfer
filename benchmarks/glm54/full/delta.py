"""Paired activation diagnostics only. No shadow results are used for promotion."""
from contextlib import ExitStack
from unittest.mock import patch
import json
import os
import torch


def inspect_case(worker, audit, args, prompts):
    from blockrt.models.glm54.target import TargetSession, ExpertLayer
    from blockrt.models.glm54.prefix import DenseLayer
    from blockrt.models.glm54.external import ReadOnlyWeights
    from blockrt.runtime.tracer import DAGCapture
    from blockrt.ops.registry import _get_capture_context
    from blockrt.models.glm54.attention_output import AttentionOutput
    out=args.out
    rank=worker.rank
    case=int(os.environ.get("DELTA_CASE","8"))
    every=int(os.environ.get("DELTA_STRIDE","1"))
    first=int(os.environ.get("DELTA_START","0"))
    last=int(os.environ.get("DELTA_END","10000"))
    states=[]
    attention=[]
    gates=[]
    indexer=[]
    k_mk=[]
    plain=[]
    references=[]
    reference_attn=[]
    saved=worker.verify_target
    core=worker.target.core
    counter=0

    def retain(buf):
        _get_capture_context().retain_output(buf)
        return buf

    def capture():
        def trace(fn):
            def record(self,*a,**kwargs):
                result=fn(self,*a,**kwargs)
                states.extend(retain(t) for t in result[:2])
                return result
            return record
        from blockrt.models.glm54 import attention as attn
        split=attn.split_projection
        def keep_k(t):
            k,weights=split(t)
            k_mk.append(retain(k))
            return k,weights
        from blockrt.models.glm54.damp import Damp
        from blockrt.models.glm54.attention import FullAttention
        from blockrt.models.glm54.norm import Norm
        norm=Norm.record
        def trace_norm(module,x,residual=None):
            result=norm(module,x,residual)
            if residual is None:
                plain.append((retain(x),retain(result[0])))
            return result
        damp=Damp.record
        idx=FullAttention.index_path
        def gate_trace(module,x,y):
            values=damp(module,x,y)
            gates.append(tuple(retain(t) for t in (x,y,*values)))
            return values
        def index_trace(module,*a,**kw):
            result=idx(module,*a,**kw)
            indexer.append(tuple(retain(result[j]) for j in (0,2,3)))
            return result
        project=AttentionOutput.record
        def project_trace(layer,*a,**kw):
            result=project(layer,*a,**kw)
            attention.append(retain(result[-1]))
            return result
        protected={str(i):t for i,t in enumerate(core.parameters()) if t.numel() and t.device.type=="npu"}
        with patch.object(Norm,"record",trace_norm),patch.object(attn,"split_projection",keep_k),patch.object(Damp,"record",gate_trace),patch.object(FullAttention,"index_path",index_trace),patch.object(ExpertLayer,"record",trace(ExpertLayer.record)),patch.object(DenseLayer,"record",trace(DenseLayer.record)),patch.object(AttentionOutput,"record",project_trace),ReadOnlyWeights(protected):
            session=TargetSession(worker.target,worker.spec,rank,worker.artifacts,106)
        session.metrics["build_s"]=0
        if len(states)!=212 or len(attention)!=106:raise RuntimeError("capture boundaries missing")
        worker.session=session
        print("DELTA_TRACE",rank,session.count,len(states),flush=True)

    def snapshot(s):
        from vllm.forward_context import get_forward_context
        saved_rows=[]
        for layer in s.layers:
            layer.update(get_forward_context().attn_metadata)
            for bank in (layer.kv,layer.index):
                if bank is None:continue
                data=bank.cache.view(torch.uint8).view(1752*128,-1)
                slots=bank.slots.cpu().tolist()
                if len(slots)!=8 or len(set(slots))!=8:raise RuntimeError("bad trace slots")
                saved_rows.append((data,slots,data.index_select(0,bank.slots)))
        return saved_rows

    def restore(rows):
        for data,slots,values in rows:
            for i,idx in enumerate(slots):
                data[idx].copy_(values[i])
        torch.npu.synchronize()

    def compare(**kw):
        nonlocal counter
        i=counter
        counter+=1
        if worker.session is None:capture()
        if not first<=i<=last or (i%every and i not in (1,2,3,4,191,192,193,194,195,196,230,231,232,233)):
            return saved(**kw)
        initial=snapshot(worker.session)
        if i==1 and os.environ.get("RSI_DIAGNOSTIC_SAMPLE")=="1":
            # Only the qualification runner may opt into a single independent replay.
            if os.environ.get("GLM_RSI_MODE")!="delta":
                raise RuntimeError("profiling outside the diagnostic run")
            folder=out/"physical"/str(rank)
            folder.mkdir(parents=True,exist_ok=False)
            graph=worker.session.graph
            receipt=dict(pid=os.getpid(),session=int(graph.graph_id),rank=rank,
                         ops=[node.op_name for node in graph._nodes])
            (folder/"identity.json").write_text(json.dumps(receipt))
            torch.npu.synchronize()
            with patch.dict(os.environ,{"ENABLE_PROFILE":"on","ENABLE_PROFILE_AICORE":"on",
                    "MEGA_PROFILE_OUTPUT_DIR":str(folder.resolve()),
                    "MEGA_PROFILE_HOST_OUTPUT_DIR":str(folder.resolve())}):
                result=saved(**kw)
                torch.npu.synchronize()
        else:
            result=saved(**kw)
        candidate=snapshot(worker.session)
        restore(initial)
        references.clear()
        reference_attn.clear()
        def post(layer,args,out):
            references.extend(v.detach().clone() for v in out[:2])
        def pre(layer,args):
            reference_attn.append(args[0].detach().clone())
        ref_gates=[]
        ref_k=[]
        before_k=[]
        ref_plain=[]
        def at_entry(module,args,result):
            y=result[0] if isinstance(result,tuple) else result
            ref_plain.append((args[0].detach().clone(),y.detach().clone()))
        def gate_post(module,args,out):
            ref_gates.append((args[0],args[1],out))
        def k_post(module,args,out):
            before_k.append(args[0].detach().clone())
            ref_k.append(out.detach().clone())
        with ExitStack() as stack:
            for slot in [0,26,82]:
                stack.callback(core.layers[slot].input_layernorm.register_forward_hook(at_entry).remove)
            for gate in core.damp_gates:
                stack.callback(gate.register_forward_hook(gate_post).remove)
            for slot in worker.session.plan:
                if slot.attention=='full':
                    stack.callback(worker.session.layers[slot.index].attention.index.k_norm.register_forward_hook(k_post).remove)
            observed=set()
            for layer in core.layers:
                stack.callback(layer.register_forward_hook(post).remove)
                if id(layer.post_attention_layernorm) not in observed:
                    observed.add(id(layer.post_attention_layernorm))
                    stack.callback(layer.post_attention_layernorm.register_forward_pre_hook(pre).remove)
            original=worker.model(**kw)
        native=snapshot(worker.session)
        restore(candidate)
        cache_bad=[]
        for bank,((_,indices,v),(_,others,w)) in enumerate(zip(candidate,native,strict=True)):
            if indices!=others:raise RuntimeError("inconsistent trace pages")
            mismatch=(v!=w).sum().item()
            if mismatch:cache_bad.append((bank,mismatch))
        original=original[0] if isinstance(original,tuple) else original
        if len(references)!=212 or len(reference_attn)!=106:
            raise ValueError(f"missing hooks {len(references)} {len(reference_attn)}")
        def cpu(items):
            return torch.cat([v.reshape(1,8,6144) for v in items]).cpu()
        # Only activation tensors are snapshotted. No copy of a weight or of the KV banks.
        actual=cpu([*attention,*states,result])
        truth=cpu([*reference_attn,*references,original])
        diff=(actual!=truth)
        counts=diff.sum(dim=2).tolist()
        first_by_row=[]
        for r in range(8):
            first_by_row.append(next(((j,name,counts[k][r]) for j in range(106) for k,name in
                                 [(j,"attention"),(107+2*j,"residual"),(106+2*j,"mlp")] if counts[k][r]),None))
        checks=[]
        for j,((a,b,c,beta),(x,y,z)) in enumerate(zip(gates,ref_gates,strict=True)):
            eps=torch.nn.functional.rms_norm(x,(6144,))
            raw=core.damp_gates[j].proj(eps)
            true=raw.sigmoid()
            def as_rows(u):
                return u.detach().reshape(8,-1).cpu()
            def mismatch(u,v):
                return (as_rows(u)!=as_rows(v)).sum(-1).tolist()
            row=dict(x=mismatch(x,a),candidate=mismatch(y,b),out=mismatch(z,c),
                     beta=mismatch(true,beta))
            if any(row["beta"]):
                row.update(expected=as_rows(true).flatten().tolist(),got=as_rows(beta).flatten().tolist(),
                           logits=as_rows(raw).flatten().tolist())
                if rank==0:
                    torch.save(dict(input=x.cpu(),candidate=y.cpu(),norm=eps.cpu(),raw=raw.cpu(),
                                    beta=true.cpu(),mk_beta=beta.cpu()),out/f"gate-{j}-{i+1}.pt")
            checks.append(row)
        kdiff=[(j,int((a[2].cpu()!=ref.cpu()).sum())) for j,(a,ref) in enumerate(zip(indexer,ref_k,strict=True))]
        raw_diff=[]
        if any(y for j,y in kdiff):
            for j,err in kdiff:
                if not err:continue
                k0=before_k[j].cpu()
                k1=k_mk[j].cpu()
                raw_diff.append((j,int((k0!=k1).sum())))
                if not rank and not (out/f"index-{j}.pt").exists():
                    torch.save(dict(step=i+1,k=k0,mk=k1,correct=ref_k[j].cpu(),got=indexer[j][2].cpu()),
                               out/f'index-{j}.pt')
        norm_diff=[]
        for j,((u,v),(a,b)) in enumerate(zip(ref_plain,plain,strict=True)):
            diff_in=(u!=a).sum(-1).tolist()
            diff_out=(v!=b).sum(-1).tolist()
            if any(diff_in) or any(diff_out):
                norm_diff.append((j,diff_in,diff_out))
                if not rank and not (out/f"norm-{j}.pt").exists():
                    torch.save(dict(step=i+1,x=u.cpu(),expected=v.cpu(),got=b.cpu()),out/f"norm-{j}.pt")
        log=dict(plain=norm_diff,input_k=raw_diff,gates=checks,k_norm=[v for v in kdiff if v[1]],kv=cache_bad,round=i+1,pos=worker.pages.committed,first=first_by_row,final=counts[-1],
                 sites=[(k,y) for k,y in enumerate(counts) if any(y)][:14])
        with (out/f"delta-{rank}.jsonl").open("a") as file:print(json.dumps(log),file=file)
        if i%20==0 or any(first_by_row):
            print("DELTA",rank,i+1,worker.pages.committed,first_by_row,counts[-1],flush=True)
        return result

    worker.verify_target=compare
    reply=worker.infer(dict(token_ids=prompts[case],max_new_tokens=1024,dp=0,ignore_eos=True))
    audit.record()
    (out/f"trace-{rank}.json").write_text(json.dumps(reply))
