"""Only the ACL owner thread may cross an arm boundary. No user code is loaded here."""
from pathlib import Path
import json
import os
import shutil
from hybridinfer.core.resident import ArmCursor
from hybridinfer.backends.vllm_ascend.glm54.hot import HotEngine, Variant, fingerprint
from service_identity import capture
from graph_recipes import Recipes,cache_identity


def dump(path, data):
    path.write_text(json.dumps(data,sort_keys=True,allow_nan=False))


class Activations:
    def __init__(self,worker,audit,root,inputs):
        self.owner=worker
        self.audit=audit
        self.root=root
        self.spec=json.loads(Path(os.environ["GLM_RESIDENT_SPEC"]).read_bytes())
        self.inputs=inputs
        self.ref=json.loads((root/"reference.json").read_bytes())
        self.cursor=ArmCursor()
        self.engine=HotEngine(worker,worker.channel)
        self.engine.recovery_target=Variant(**self.spec["variants"][0]["variant"])
        self.recipes=None
        self.cache=cache_identity(worker)
        if self.spec.get("rebuild"):
            self.recipes=Recipes(self.spec,root/"source")
            self.engine.bind_builder=self.recipes.bind
        self.selected=None
        self.weights=audit.path
        self.rank=worker.rank
        self.active=None

    def weights_at(self,folder):
        path=folder/f"weight-audit-{self.rank}"
        path.mkdir()
        for key in ("loaded.json","prefill.json"):
            shutil.copyfile(self.weights/key,path/key)
        self.audit.path=path
        self.audit.steps=[]

    def begin(self,number):
        import torch
        seq,slot=divmod(number,4)
        if not 1<=seq<=18 or not 0<=slot<len(self.spec["variants"]):
            raise RuntimeError("invalid activation")
        entry=self.spec["variants"][slot]
        variant=Variant(**entry["variant"])
        w=self.owner
        mgr=self.engine
        mgr.check_idle()
        torch.npu.synchronize()
        if not mgr.agree(("begin",seq,slot,self.spec["contract_id"],self.cursor.serial)):
            raise RuntimeError("arm request mismatch")
        folder=self.root/f"arm-{seq:02d}"
        trials=[]
        def exercise(index=0):
            result=w.infer(dict(token_ids=self.inputs[index],max_new_tokens=1024,dp=0,ignore_eos=True))
            self.audit.record()
            ok=result["token_ids"]==self.ref[index]["ids"]
            trials.append(dict(index=index,replays=len(result["submissions"]),ok=ok,
                               output_sha=fingerprint(result["token_ids"])))
            return dict(index=index),ok
        previous=mgr.epoch
        if cache_identity(w)!=self.cache:raise RuntimeError("KV identity changed before activation")
        def probe():
            first,ok=exercise()
            if previous and (slot==0 or getattr(mgr,"recovering",False)):
                _,second=exercise(8)
                ok=ok and second
            return first,ok
        if self.selected!=slot:
            if previous:
                self.weights_at(folder/"checks")
            if not mgr.apply(previous,variant,probe):
                if any(not row["ok"] for row in trials):
                    raise ValueError("GLM54_PRECISION_REJECT activation")
                raise RuntimeError("activation failed; isolate before fallback")
        if cache_identity(w)!=self.cache:raise RuntimeError("KV storage changed on build")
        actual=self.recipes.verify() if self.recipes else ""
        if actual!=variant.builder:raise RuntimeError("recipe did not activate")
        if mgr.active!=variant:
            raise RuntimeError("wrong active plan")
        torch.npu.synchronize()
        mgr.check_idle()
        roots=sorted((k,v.untyped_storage().data_ptr(),v.data_ptr()) for k,v in w.session.weights.refs.items())
        row=self.cursor.begin(seq,int(w.session.graph.graph_id),w.session.replays,mgr.epoch,
                              fingerprint(roots),sum(t["replays"] for t in trials))
        self.weights_at(folder)
        capture(w,folder,source_root=self.root)
        dump(folder/f"target-{self.rank}.json",w.session.metrics)
        receipt=mgr.history[-1]
        row.update(rank=self.rank,slot=slot,variant=entry["variant"],version=entry["version"],
                   contract_id=self.spec["contract_id"],pid=os.getpid(),ticket=receipt["ticket"],
                   resident=mgr.load_id,checks=trials,selected=w.assemble_target.__name__,
                   transaction=receipt["transaction"],device_obj=receipt["device_obj"],
                   builder=actual,kv=self.cache,compiled=receipt["compiled"],build_s=receipt["build_s"],
                   graph_digest=receipt["graph_digest"],mk_revision=entry.get("mk_revision"))
        if not mgr.agree(("ack",seq,slot,mgr.epoch,row["ticket"],row["selected"])):
            raise RuntimeError("missing arm activation ACK")
        dump(folder/f"activation-{self.rank}.json",row)
        self.active=folder
        self.selected=slot
        return folder

    def finish(self):
        if not self.active:
            raise RuntimeError("no active arm")
        self.engine.check_idle()
        if cache_identity(self.owner)!=self.cache:raise RuntimeError("KV identity changed after requests")
        row=dict(serial=self.cursor.serial,replays=self.cursor.replay,epoch=self.engine.epoch,
                 arm=self.cursor.arm,session=self.cursor.session,rank=self.rank)
        dump(self.active/f"sealed-{self.rank}.json",row)
        if not self.engine.agree(("sealed",self.cursor.arm,self.cursor.serial,self.cursor.replay)):
            raise RuntimeError("arm counters disagree")
        self.active=None

    def close(self):
        self.engine.retire()
        self.engine.clear()
