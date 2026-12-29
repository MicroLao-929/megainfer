import io
import json
import unittest
from stream_rank import ChunkStream


class Tokens(list):
    def reshape(self,*args): return self
    def tolist(self): return list(self)


class Tokenizer:
    @staticmethod
    def decode(ids,**kwargs): return "".join(map(str,ids))


class CommitTest(unittest.TestCase):
    def test_no_speculative_leak(self):
        file=io.BytesIO()
        writer=ChunkStream(file,Tokenizer())
        writer.emit(Tokens([11]))
        self.assertIn(b'"token_ids": [11]',file.getvalue())
        for start in range(1,1024,8):
            writer.emit(Tokens(range(start,min(start+8,1024))))
        writer.finish(512,[11]+list(range(1,1024)))
        wire=file.getvalue().split(b"\n\n")
        self.assertEqual(json.loads(wire[-3][6:])['usage']['completion_tokens'],1024)
        self.assertEqual(wire[-2],b"data: [DONE]")
        self.assertEqual([e[1] for e in writer.events],[1]+[8]*127+[7])

    def test_reject_truncation(self):
        writer=ChunkStream(io.BytesIO(),Tokenizer())
        writer.emit(Tokens([42]))
        with self.assertRaises(ValueError):
            writer.finish(512,[42])

class LoopbackTest(unittest.TestCase):
    """Run the real C1 HTTP handler and correctness client, without importing NPU libraries."""
    def test_end_to_end(self):
        import os
        import socket
        import sys
        import tempfile
        import threading
        import time
        import types
        import urllib.request
        from pathlib import Path
        from unittest.mock import patch
        from stream_rank import serve
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        from verify import generate
        namespace=types.SimpleNamespace
        class MockWorker:
            channel=namespace(order=lambda x:x,agree=lambda x:True)
            def infer(self,req):
                self.on_commit(Tokens([10]))
                for i in range(1,1024,8):
                    self.on_commit(Tokens(range(i,min(1024,i+8))))
                return {"token_ids":[10]+list(range(1,1024))}
        class TextTokenizer(Tokenizer):
            @staticmethod
            def from_file(name):return TextTokenizer()
            def encode(self,text,add_special_tokens=False):
                return namespace(ids=[int(text)]*512)
        group=namespace(cpu_group=object())
        dist=types.ModuleType("torch.distributed")
        dist.broadcast_object_list=lambda packet,src,group:None
        mocks={"service_identity":namespace(capture=lambda *args:None),
               "torch":namespace(distributed=dist),"torch.distributed":dist,
               "vllm.distributed":namespace(get_world_group=lambda:group),
               "tokenizers":namespace(Tokenizer=TextTokenizer)}
        with tempfile.TemporaryDirectory() as tmp, socket.socket() as sock:
            folder=Path(tmp)
            sock.bind(("127.0.0.1",0))
            port=sock.getsockname()[1]
            sock.close()
            (folder/"glm.jsonl").write_text("\n".join(json.dumps({"prompt":str(i)}) for i in range(16)))
            inputs=[[i]*512 for i in range(16)]
            args=namespace(rank=0,out=folder)
            base="http://127.0.0.1:"+str(port)
            with patch.dict(sys.modules,mocks),patch.dict(os.environ,GLM_HTTP_PORT=str(port),WEIGHT=tmp):
                thread=threading.Thread(target=serve,args=(MockWorker(),namespace(record=lambda:None),args,inputs),daemon=True)
                thread.start()
                for step in range(150):
                    if (folder/"listening").exists():break
                    time.sleep(.01)
                try:
                    result=generate(base,inputs[0],1024)
                    self.assertEqual(result["ids"],[10]+list(range(1,1024)))
                    self.assertEqual(result["chunks"],[1]+[8]*127+[7])
                finally:
                    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(base+"/shutdown",b"{}",timeout=3):
                        pass
                    thread.join(4)
                self.assertFalse(thread.is_alive())


class RankChannelTest(unittest.TestCase):
    def test_unanimity_and_stale_votes(self):
        import os
        import socket
        from concurrent.futures import ThreadPoolExecutor
        from unittest.mock import patch
        from rank_channel import RankChannel
        pairs=[socket.socketpair() for i in range(7)]
        channels=[]
        for r in range(8):
            ids=[a.detach() for a,b in pairs] if not r else [pairs[r-1][1].detach()]
            with patch.dict(os.environ,GLM_CONTROL_FDS=",".join(map(str,ids))):
                ch=RankChannel(r)
                for peer in ch.peers:peer.settimeout(3)
                channels.append(ch)
        def check(ch):
            try:
                ch.barrier()
                self.assertEqual(ch.order(8 if not ch.rank else None),8)
                self.assertFalse(ch.agree("stale" if ch.rank==7 else "A"))
                self.assertTrue(ch.agree("B"))
                self.assertEqual(ch.order(-1 if not ch.rank else None),-1)
            finally:
                ch.close()
        with ThreadPoolExecutor(max_workers=8) as p:
            list(p.map(check,channels))
