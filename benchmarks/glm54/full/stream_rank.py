"""Loopback C1 service for frozen text requests. The calling thread owns the ACL context."""
import hashlib
import json
import os
import time
import traceback
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path


def to_digest(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


class ChunkStream:
    """One event per verified prefix. Timestamp each actual send; never publish speculative IDs."""
    def __init__(self, file, tokenizer):
        self.file = file
        self.tokenizer = tokenizer
        self.ids = []
        self.events = []
        self.lost = False
        self.pending = []

    def send(self, row):
        if self.lost:
            return
        try:
            data = json.dumps(row, ensure_ascii=False) if isinstance(row, dict) else row
            self.file.write(("data: " + data + "\n\n").encode())
            self.file.flush()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            # Finish this request on every rank before accepting another request.
            self.lost = True

    def emit(self, tokens):
        ids = tokens.reshape(-1).tolist()
        if not ids or len(self.ids)+len(ids) > 1024:
            raise RuntimeError("empty or oversized commit")
        self.ids.extend(ids)
        self.pending.extend(ids)
        text = self.tokenizer.decode(self.pending, skip_special_tokens=False)
        if text.endswith("\ufffd") and len(self.ids) < 1024:
            text = ""
        else:
            self.pending.clear()
        self.send(dict(id="cmpl-glm54", model="glm54", object="text_completion",
                       choices=[dict(index=0, text=text, token_ids=ids,
                                     finish_reason="length" if len(self.ids)==1024 else None)]))
        self.events.append([time.monotonic_ns(), len(ids)])

    def finish(self, prompt_length, ids):
        if self.ids != ids or len(ids)!=1024 or self.events[0][1]!=1:
            raise ValueError("committed stream differs from actual output")
        self.send(dict(choices=[], usage=dict(prompt_tokens=prompt_length, completion_tokens=len(ids),
                                               total_tokens=prompt_length+len(ids))))
        self.send("[DONE]")


def serve(worker, audit, args, inputs):
    import torch
    import torch.distributed as dist
    from tokenizers import Tokenizer
    channel = worker.channel
    output = args.out
    rank = args.rank
    serial = 0
    resident=None
    if os.environ.get("GLM_RESIDENT_SPEC"):
        from activation import Activations
        resident=Activations(worker,audit,output,inputs)
    def boundary(index):
        nonlocal output,serial
        if not resident:raise ValueError("not a resident service")
        if index==-2:
            resident.finish()
        else:
            output=resident.begin(-index-2)
            serial=0
    port = int(os.environ["GLM_HTTP_PORT"])
    def order(command=None):
        index=channel.order(command)
        if not channel.agree(("request",serial,index)):
            raise RuntimeError("worker request sequence mismatch")
        print("IPC_REQUEST",rank,serial,index,flush=True)
        return index

    def run(index, stream=None):
        nonlocal serial
        prompt = inputs[index]
        start = time.monotonic_ns()
        worker.on_commit = stream.emit if stream is not None else None
        try:
            reply=worker.infer(dict(token_ids=prompt,max_new_tokens=1024,dp=0,ignore_eos=True))
        finally:
            worker.on_commit = None
        done=time.monotonic_ns()
        if stream is not None:
            stream.finish(len(prompt),reply["token_ids"])
        # Keep post-request auditing outside the client token window.
        audit.record()
        if resident:
            if not resident.active:raise RuntimeError("no active measurement")
            reply.update(global_serial=resident.cursor.record(reply["submissions"]),
                         epoch=resident.engine.epoch,arm_seq=resident.cursor.arm)
        if not resident and serial==0:
            from service_identity import capture
            capture(worker,output)
        reply.update(index=index,mtp=7,input_digest=to_digest(prompt),serial=serial,
                     seconds=(done-start)*1e-9)
        if stream:
            reply.update(events=stream.events,disconnected=stream.lost,started_ns=start)
        with (output/f"stream-{rank}.jsonl").open("a") as f:
            print(json.dumps(reply,separators=(",",":")),file=f)
        serial+=1
        print("STREAM_READY",rank,serial,index,flush=True)

    if rank:
        while True:
            i=order()
            if i==-1:
                break
            if i < -1:
                boundary(i)
            else:
                run(i)
        if resident:resident.close()
        return
    tokenizer=Tokenizer.from_file(str(Path(os.environ["WEIGHT"])/"tokenizer.json"))
    textmap={json.loads(line)["prompt"]:i for i,line in enumerate((output/"glm.jsonl").read_text().splitlines())}
    if len(textmap)!=16 or any(tokenizer.encode(t,add_special_tokens=False).ids!=inputs[i] for t,i in textmap.items()):
        raise ValueError("text drift")
    class Handler(BaseHTTPRequestHandler):
        def reply(self,obj):
            data=json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path=="/v1/models":
                return self.reply(dict(object="list",data=[dict(id="glm54",object="model",root="glm54")]))
            if self.path=="/health":
                return self.reply(dict(ready=True))
            self.send_error(404)

        def do_POST(self):
            n=int(self.headers.get("Content-Length",0))
            if n<=0 or n>2**20:
                return self.send_error(400)
            req=json.loads(self.rfile.read(n))
            if self.path=="/arm" and resident:
                if req.get("contract")!=resident.spec["contract_id"]:
                    return self.send_error(403)
                command=req["command"]
                if not isinstance(command,int) or not -77<=command<=-2:
                    return self.send_error(400)
                boundary(order(command))
                return self.reply(dict(arm=resident.cursor.arm,epoch=resident.engine.epoch))
            if self.path=="/shutdown":
                self.server.ending=True
                return self.reply(dict(done=True))
            p=req.get("prompt")
            if isinstance(p,list) and len(p)==1 and isinstance(p[0],list):
                p=p[0]
            idx=textmap.get(p,-1) if isinstance(p,str) else inputs.index(p) if p in inputs else -1
            if idx<0:
                return self.send_error(400,"unknown frozen prompt")
            if self.path=="/tokenize":
                return self.reply(dict(tokens=inputs[idx],count=len(inputs[idx])))
            if self.path!="/v1/completions" or not (req.get("stream") and req.get("max_tokens")==1024
                    and req.get("temperature")==0 and req.get("ignore_eos") is True
                    and req.get("model")=="glm54"):
                print("BAD_CONTRACT",self.path,{k:v for k,v in req.items() if k not in ("prompt","messages")},flush=True)
                return self.send_error(400,"expected C1 greedy 1K")
            self.send_response(200)
            self.send_header("Content-Type","text/event-stream")
            self.send_header("Cache-Control","no-cache")
            self.send_header("Connection","close")
            self.end_headers()
            self.connection.settimeout(120)
            run(order(idx),ChunkStream(self.wfile,tokenizer))

    class Service(HTTPServer):
        ending=False
        def handle_error(self,*a):
            traceback.print_exc()
            raise RuntimeError("unrecoverable stream failure")
    with Service(("127.0.0.1",port),Handler) as svc:
        (output/"listening").write_text(str(port))
        svc.timeout=30
        while not svc.ending:
            svc.handle_request()
    order(-1)
    if resident:resident.close()
