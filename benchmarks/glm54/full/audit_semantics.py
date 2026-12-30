"""Trusted model contract. A candidate is not allowed to supply this mapping."""
from collections import Counter
import hashlib
import json
import re
from pathlib import Path


# Implementation aliases are reviewed independently of proposed graph edits.
# Fusion rules bind a logical expansion to *one* executable, not arbitrary counts.
ALIASES={"glm54_shared_add_b":"glm54_shared_add"}


def logical_counts(ops, rules=None, *, evidence=None, screening=False):
    result=Counter()
    for name,n in ops.items():
        if type(n)!=int or n<0:
            raise ValueError("invalid physical count")
        rule=(rules or {}).get(name)
        if not rule:
            result[ALIASES.get(name,name)]+=n
            continue
        if not evidence or not evidence.get("verified") or evidence["sha"]!=rule["sha"]:
            raise ValueError("unverified fusion")
        seen=set()
        for item in evidence["sites"]:
            if item["op"]!=name:
                continue
            if item["slot"] in seen or item["slot"] not in rule["slots"]:
                raise ValueError("repeated or foreign logical site")
            visible=item.get("executed") or (screening and item.get("in_replayed_session"))
            if (not visible or item["producer"]!=rule["producer"]
                    or item["consumer"]!=rule["consumer"] or not item["edges_verified"]):
                raise ValueError("missing dependency or dispatch")
            seen.add(item["slot"])
        if len(seen)!=n or seen!=set(rule["slots"]):
            raise ValueError("incomplete fused coverage")
        for logical in rule["expands"]:
            result[logical]+=n
    return result


def capture_graph(nodes):
    # Record capture dependencies without copies, device allocation or synchronization.
    last={}
    records=[]
    for i,node in enumerate(nodes):
        def edges(tensors,write=False):
            out=[]
            for t in tensors:
                if not hasattr(t,"data_ptr"):
                    continue
                token=int(t.data_ptr())
                if not token:
                    continue
                if write:
                    last[token]=i
                else:
                    out.append(last.get(token,-1))
            return out
        refs=edges(node.inputs)
        edges(node.outputs,True)
        records.append([node.op_name,refs])
    return records


def verify_schedule(folder,plan,*,diagnostic=False):
    receipts=[]
    for rank in range(8):
        log=(Path(folder)/f"rank-{rank}.log").read_text(errors="replace")
        queues=re.findall(r"GLM_QUEUE (\d+) (base|stagger) ([0-9a-f]+) (\d+)",log)
        uploads=re.findall(r"GLM_UPLOADED ([0-9a-f]+) (\d+)",log)
        # Sampling enables and disables profiled replay once. Both transitions
        # re-upload the same descriptors and must preserve the session and content.
        profile=Path(folder)/"physical"/str(rank)
        sampled=diagnostic and profile.is_dir()
        if sampled:
            docs=list(profile.glob("device_*/worker_*/metadata/profile_static_*.json"))
            if len(docs)!=1 or len(queues)!=1:
                raise ValueError("ambiguous diagnostic session")
            meta=json.loads(docs[0].read_bytes())
            if meta["device_id"]!=rank or meta["graph_id"]!=int(queues[0][0]):
                raise ValueError("wrong diagnostic graph")
        if len(queues)!=1 or len(uploads)!=(3 if sampled else 1) or len(set(uploads))!=1 or queues[0][1]!=plan:
            raise ValueError(f"rank {rank}: missing or incorrect queue plan")
        gid,name,queue,count=queues[0]
        if min(int(count),int(uploads[0][1]))<=0:
            raise ValueError("empty uploaded queue")
        if diagnostic:
            if not (Path(folder)/"diagnostic_only").is_file() or int(gid)<=0:
                raise ValueError("unverified diagnostic graph")
        else:
            identity=json.loads((Path(folder)/f"identity-{rank}.json").read_text())
            if int(gid)!=int(identity["session"]):
                raise ValueError("queue belongs to another session")
        receipts.append(dict(rank=rank,plan=name,queue=queue,upload=uploads[0][0],tiles=int(count)))
    if len({(x["queue"],x["upload"]) for x in receipts})!=1:
        raise ValueError("inconsistent rank queues")
    return receipts


def verify_graph(record,info):
    """Inspect captured operations in layer context; never infer work from a node total."""
    edges=record.get("capture_edges")
    spans=info.get("logical_spans")
    if not edges or not spans or len(spans)!=106 or len(edges)!=info["nodes"]:
        raise ValueError("missing captured graph bindings")
    if [a for a,_ in edges]!=record["op_names"]:
        raise ValueError("graph receipt mismatch")
    for i,(_,inputs) in enumerate(edges):
        if not all(isinstance(x,int) and -1<=x<i for x in inputs):
            raise ValueError("invalid dependency")
    sites=routed_edges(edges,spans)
    if sites and {s["slot"] for s in sites}!=FUSION_SLOTS:
        raise ValueError("partial unregistered fusion")
    last=spans[0][0]
    if last<=0 or not any(name=="mask_embedding" for name,_ in edges[:last]):
        raise ValueError("missing embedding")
    for i,(first,end) in enumerate(spans):
        if first!=last or not first<end<=len(edges):
            raise ValueError("invalid logical boundary")
        last=end
        order=[]
        for name,_ in edges[first:end]:
            if name==FUSED:
                order.extend(("glm54_combine","glm54_shared_add"))
            else:
                order.append(ALIASES.get(name,name))
        ops=Counter(order)
        if ops["glm54_pack_query"]!=1:
            raise ValueError("missing query packing")
        if i>=3:
            for op in ("glm54_router_fp32","glm54_dispatch_fp4","glm54_combine","glm54_shared_add"):
                if ops[op]!=1:
                    raise ValueError(f"slot {i}: missing {op}")
            if not order.index("glm54_router_fp32")<order.index("glm54_dispatch_fp4")<order.index("glm54_combine")<order.index("glm54_shared_add"):
                raise ValueError("invalid routed expert order")
    if not any(m=="glm54_add_norm_bias" for m,_ in edges[last:]):
        raise ValueError("missing final normalization")
    return hashlib.sha256(json.dumps(edges,separators=(",",":")).encode()).hexdigest()


def runtime_fingerprint(path):
    value=14695981039346656037
    for byte in Path(path).read_bytes():
        value=((value^byte)*1099511628211)&((1<<64)-1)
    return f"{value:016x}"


def validate_load(log,root,names):
    records=re.findall(r"MK_LOADED (\S+) ([0-9a-f]{16}) (\d+)",log)
    if not records:
        raise ValueError("no native binary receipt")
    seen={}
    for name in names:
        path=Path(root)/"examples/operators"/name/(name+".o")
        observed={(fn,int(size)) for file,fn,size in records if file==path.name}
        expected=(runtime_fingerprint(path),path.stat().st_size)
        if observed!={expected}:
            raise ValueError(f"inconsistent runtime identity for {name}")
        seen[name]=dict(registered_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        observed=expected[0],bytes=expected[1])
    return seen


FUSED="glm54_combine_shared_add"
FUSION_SLOTS=set(range(3,106))


def routed_edges(edges,spans):
    """Follow the expert reductions, router and actual consumer, including section boundaries."""
    uses={}
    for pos,(_,inputs) in enumerate(edges):
        for producer in inputs:
            if producer>=0:
                uses.setdefault(producer,[]).append(pos)
    sites=[]
    for slot,(start,end) in enumerate(spans):
        if slot<3:
            continue
        def op(index):
            if not start<=index<end:
                raise ValueError("producer outside current layer")
            return ALIASES.get(edges[index][0],edges[index][0])
        def check_reduction(pos,kind):
            if op(pos)!="all_reduce_consume":
                raise ValueError("missing reduction")
            pub=edges[pos][1]
            if not pub or len(set(pub))!=1 or op(pub[0])!="all_reduce_publish":
                raise ValueError("unpaired communication")
            src=edges[pub[0]][1]
            if len(src)!=1 or op(src[0])!=kind:
                raise ValueError("unexpected collective source")
        outputs=[j for j in range(start,end) if op(j) in ("glm54_shared_add",FUSED)]
        if len(outputs)!=1:
            raise ValueError("missing or duplicate routed result")
        j=outputs[0]
        args=edges[j][1]
        if op(j)==FUSED:
            if len(args)!=3:
                raise ValueError("bad fused inputs")
            routed,router,shared=args
        else:
            if len(args)!=2 or op(args[0])!="glm54_combine" or len(edges[args[0]][1])!=2:
                raise ValueError("missing routed projection")
            routed,router=edges[args[0]][1]
            shared=args[1]
        check_reduction(routed,"glm54_restore_routes")
        check_reduction(shared,"glm54_mx_linear")
        if op(router)!="glm54_router_fp32" or routed==shared:
            raise ValueError("wrong routing or duplicate collective")
        consumer="add" if slot in (25,53,81) else "glm54_add_norm_bias"
        if (len(uses.get(j,[]))!=1 or edges[uses[j][0]][0]!=consumer or edges[uses[j][0]][1][0]!=j
                or uses[j][0]>end):
            raise ValueError("wrong downstream consumer")
        if op(j)==FUSED:
            sites.append(dict(op=FUSED,slot=slot,index=j,producer="routed+router+shared",
                              consumer=consumer,edges_verified=True))
    return sites


def fusion_receipt(folder,rank,info,*,expected=33):
    """Screen using observed replay and identity. Qualification separately requires an AICore trace."""
    if not info["ops"].get(FUSED):
        return None,None
    folder=Path(folder)
    binding=json.loads((folder/f"identity-{rank}.json").read_bytes())
    sites=routed_edges(binding["capture_edges"],info["logical_spans"])
    manifest={name:sha for sha,name in (line.split() for line in (folder/"manifest.sha256").read_text().splitlines())}
    sha=manifest[f"examples/operators/{FUSED}/{FUSED}.o"]
    if not re.fullmatch("[0-9a-f]{64}",sha):
        raise ValueError("unregistered fused implementation")
    trace=(folder/f"rank-{rank}.log").read_text(errors="replace")
    hits=re.findall(r"MK_LOADED "+FUSED+r"\.o ([0-9a-f]{16}) (\d+)",trace)
    sessions=re.findall(r"GLM_QUEUE (\d+) (?:base|stagger) [0-9a-f]+ \d+",trace)
    rounds=[json.loads(line) for line in (folder/f"stream-{rank}.jsonl").read_text().splitlines()]
    if (len(set(hits))!=1 or int(hits[0][1])<=0 or sessions!=[str(binding["session"])]
            or len(rounds)<expected or any(not x["submissions"] for x in rounds)):
        raise ValueError("unconfirmed fusion replay")
    # Numerical, replay-ordinal, byte-identity and queue checks are mandatory in the enclosing audit.
    rule=dict(sha=sha,producer="routed+router+shared",consumer="layer-output",slots=FUSION_SLOTS,
              expands=("glm54_combine","glm54_shared_add"))
    proof=dict(sha=sha,verified=True,sites=[dict(x,consumer="layer-output",in_replayed_session=True) for x in sites])
    return {FUSED:rule},proof
