"""Check the deployed benchmark's exact request shape using a local wire fixture."""
from http.server import BaseHTTPRequestHandler,HTTPServer
from pathlib import Path
import json
import sys
import time


class Probe(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_error(404)

    def do_POST(self):
        request=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        require=(self.path=="/v1/completions" and request.get("model")=="glm54"
                 and request.get("stream") and request.get("max_tokens")==1024
                 and request.get("temperature")==0 and request.get("ignore_eos") is True
                 and request.get("add_special_tokens")==False and request["prompt"] in texts)
        if not require:
            print("INVALID",self.path,{k:v for k,v in request.items() if k!="prompt"},flush=True)
            return self.send_error(400)
        i=texts.index(request["prompt"])
        print("C1",i,flush=True)
        self.send_response(200)
        self.send_header("Content-Type","text/event-stream")
        self.end_headers()
        def send(row):
            self.wfile.write(("data: "+json.dumps(row)+"\n\n").encode())
        ids=rows[i]['ids']
        for part in (ids[:1],ids[1:]):
            send(dict(choices=[dict(index=0,text="transport",token_ids=part)]))
            time.sleep(.002)
        send(dict(choices=[],usage=dict(completion_tokens=1024,prompt_tokens=len(prompts[i]))))
        self.wfile.write(b"data: [DONE]\n\n")


if __name__=="__main__":
    base=Path(sys.argv[1])
    texts=[json.loads(x)['prompt'] for x in (base/'glm.jsonl').read_text().splitlines()]
    prompts=json.loads((base/'inputs.json').read_text())
    rows=json.loads((base/'c1.json').read_text())
    with HTTPServer(("127.0.0.1",0),Probe) as svc:
        Path("port").write_text(str(svc.server_port))
        svc.serve_forever()
