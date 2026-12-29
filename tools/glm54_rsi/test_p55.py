"""Portable CPU fixtures; no NPU commands or code from candidates are executed."""
import asyncio
import hashlib
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"3rdparty/HybridRSI"),
              str(ROOT/"3rdparty/megakernel/tools/mk-sim"),str(ROOT/"benchmarks/glm54/full")]
from hybridrsi.workspace.changes import stage, identity
from hybridrsi.workspace.git import snapshot,git
from hybridrsi.evolution.advice import seal,settle,gate,rank
from adapters.glm54 import scope
from audit_semantics import logical_counts,verify_graph
from mk_sim import replay,analyze

spec=importlib.util.spec_from_file_location("tx",ROOT/"3rdparty/HybridInfer/hybridinfer/core/switch_transaction.py")
tx=importlib.util.module_from_spec(spec)
spec.loader.exec_module(tx)


class Trial(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name).resolve()

    def test_change_set(self):
        from hybridrsi.workspace import changes
        root=self.root
        def init(folder):
            folder.mkdir(exist_ok=True,parents=True)
            git(folder,"init","-q")
            git(folder,"config","user.email","fixture@example.invalid")
            git(folder,"config","user.name","fixture")
            git(folder,"config","core.autocrlf","false")
        init(root)
        for sub in (scope.MK,scope.HI):
            folder=root/sub
            init(folder)
            for name in ("x.py","drop.py"):
                (folder/name).write_bytes(b"n = 2\n")
            git(folder,"add",".")
            git(folder,"commit","-qm","base")
            git(root,"update-index","--add","--cacheinfo","160000,"+git(folder,"rev-parse","HEAD")+","+sub)
        git(root,"commit","-qm","base")
        pins=snapshot(root,[".",scope.HI,scope.MK])
        def resolve(name):
            prefix,rel=name.split("/",1)
            return {"mk":scope.MK,"infer":scope.HI,"model":"."}[prefix],rel,prefix=="mk"
        old=hashlib.sha256(b"n = 2\n").hexdigest()
        edits=[dict(action="edit",file="mk/x.py",old="n = 2",new="n = 3",before_sha=old),
               dict(action="delete",file="infer/drop.py",old="",new="",before_sha=old),
               dict(action="add",file="model/operator.py",old="",new="value = 1\n",before_sha=None)]
        bundle=dict(schema_version=2,parent=pins["."],edits=edits)
        actual=changes._change_head
        def fault(path,a,b):
            if path==root:
                raise RuntimeError("simulated parent failure")
            return actual(path,a,b)
        with patch.object(changes,"_change_head",side_effect=fault):
            with self.assertRaises(RuntimeError):
                stage(root,pins,bundle,resolve)
        self.assertEqual(snapshot(root,pins),pins)
        result=stage(root,pins,bundle,resolve)
        self.assertEqual(result["source"],identity(bundle))
        self.assertTrue(result["needs_build"])
        self.assertEqual(result,stage(root,pins,bundle,resolve,recover=True))
        self.assertFalse((root/scope.HI/"drop.py").exists())
        self.assertEqual((root/"operator.py").read_text().strip(),"value = 1")

    def test_budget_namespace(self):
        from adapters.resources.ascend import Pool
        pool=Pool(self.root,dict(pool="dummy/scripts/client",project="test",
                                 campaign="same",budget_seconds=3600,submission_namespace="release"))
        self.assertEqual(pool.prefix,"same-release-")
        self.assertEqual(pool.ledger_prefix,"same-")

    def test_versioned_queue(self):
        from adapters.glm54.campaign import matching_queue
        from tools.glm54_rsi.workspace import schedule
        git(self.root,"init","-q")
        git(self.root,"-c","user.name=test","-c","user.email=t@example.invalid","commit","-qm","origin","--allow-empty")
        self.assertEqual(schedule(self.root),"base")
        f=self.root/"models/glm54/schedule.json"
        f.parent.mkdir(parents=True)
        f.write_text('{"queue":"stagger"}')
        self.assertEqual(schedule(self.root),"base")
        git(self.root,"add",".")
        git(self.root,"-c","user.name=test","-c","user.email=t@example.invalid","commit","-qm","plan")
        self.assertEqual(schedule(self.root),"stagger")
        self.assertEqual(scope.queue_plan(None),"base")
        self.assertEqual(scope.queue_plan(b'{"queue":"stagger"}'),"stagger")
        for raw in [b'{"queue":"unknown"}',b'{"queue":"base","proof":true}',b'[]']:
            with self.assertRaises(ValueError):
                scope.queue_plan(raw)
        a=dict(plan="stagger",queues=[dict(rank=i,plan="stagger",queue="q",upload="b",tiles=7) for i in range(8)])
        self.assertTrue(matching_queue(a,a))
        b=dict(a,queues=[dict(x) for x in a["queues"]])
        b["queues"][7]["upload"]="c"
        self.assertFalse(matching_queue(a,b))
        a["queues"][0]["fused_sites"]=[40]
        self.assertFalse(matching_queue(a,a))

    def test_fused_edges(self):
        from audit_semantics import routed_edges,FUSED
        edges=[("glm54_restore_routes",[]),("all_reduce_publish",[0]),
               ("all_reduce_consume",[1,1]),("glm54_router_fp32",[]),("glm54_mx_linear",[]),
               ("all_reduce_publish",[4]),("all_reduce_consume",[5,5]),
               (FUSED,[2,3,6]),("glm54_add_norm_bias",[7])]
        spans=[(0,0)]*3+[(0,8)]
        self.assertEqual(routed_edges(edges,spans)[0]["index"],7)
        for index,args in [(5,[0]),(2,[1,3]),(7,[2,3,2]),(8,[0])]:
            changed=list(edges)
            changed[index]=(edges[index][0],args)
            with self.assertRaises(ValueError):
                routed_edges(changed,spans)

    def test_profile_transitions(self):
        from audit_semantics import verify_schedule
        import json
        (self.root/"diagnostic_only").touch()
        for rank in range(8):
            meta=self.root/"physical"/str(rank)/f"device_{rank}/worker_9/metadata"
            meta.mkdir(parents=True)
            (meta/"profile_static_graph.json").write_text(json.dumps(dict(device_id=rank,graph_id=7)))
            log=self.root/f"rank-{rank}.log"
            log.write_text("GLM_QUEUE 7 base a12 34\n"+3*"GLM_UPLOADED c02 45\n")
        self.assertEqual(len(verify_schedule(self.root,"base",diagnostic=True)),8)
        with self.assertRaises(ValueError):
            verify_schedule(self.root,"base")
        log.write_text(log.read_text().replace("c02","c03",1))
        with self.assertRaises(ValueError):
            verify_schedule(self.root,"base",diagnostic=True)

    def test_sample(self):
        import json
        from device_sample import audit
        path=self.root/"physical"/"0"
        meta=path/"device_0"/"worker_99"/"metadata"
        meta.mkdir(parents=True)
        files=dict(ops="ops",clock="clock",sync_graph="sync",aicore="events")
        (meta/"profile_static_test.json").write_text(json.dumps(dict(mode="static",files=files,
            clock_mhz=1000,graph_id=25,device_id=0,pid=99,block_dim=32,core_count=96)))
        (path/"identity.json").write_text(json.dumps(dict(rank=0,session=25,pid=99,ops=["glm54_combine_shared_add","add"])))
        (self.root/"rank-0.log").write_text("GLM_QUEUE 25 base 1234 2")
        (meta/"sync").write_text(json.dumps(dict(graph_id=25,queue_offsets=[0]*96+[2],queue_tiles=[1,0])))
        (meta/"clock").write_text("1000")
        (meta/"ops").write_text("glm54_combine_shared_add\nadd")
        (meta/"events").write_text("X aic_op 0_65536 5678 0 1234 35 25\nX aiv_op 1_65536 5678 32 2284 45 25")
        self.assertEqual(audit(self.root,0)["fused_hits"],[0])
        (meta/"events").write_text("X aic_op 0_6663 5678 0 1234 35 25\nX aiv_op 1_65536 5678 32 2284 45 25")
        with self.assertRaises(ValueError):
            audit(self.root,0)

    def test_protection(self):
        for name in ["host/audit_stream.py","model/../../conf","model/.git/config","control/budget.py","ops/../scope.py"]:
            with self.assertRaises(ValueError):
                scope.resolve(name)
        self.assertTrue(scope.resolve("blade/runtime/core/operator_binary.cpp")[2])
        self.assertTrue(scope.resolve("model/operators/my_fusion/op.json")[2])
        self.assertFalse(scope.resolve("infer/mtp.py")[2])

    def test_fusion_witness(self):
        rules={"fusion":dict(sha="abc",expands=["merge","norm"],slots=[2,3],producer="input",consumer="output")}
        evidence=dict(sha="abc",verified=True,sites=[
            dict(op="fusion",slot=i,executed=True,producer="input",consumer="output",edges_verified=True) for i in (2,3)])
        self.assertEqual(logical_counts({"fusion":2},rules,evidence=evidence),{"merge":2,"norm":2})
        for k,v in [("executed",False),("edges_verified",False),("producer","bypass"),("slot",2)]:
            with self.assertRaises(ValueError):
                logical_counts({"fusion":2},rules,evidence=dict(evidence,sites=[evidence["sites"][0],dict(evidence["sites"][1],**{k:v})]))

    def test_schedule_and_shadow(self):
        plan=dict(nodes=[dict(family="a",us=6,notify_after=[1],wait_after=[]),
                         dict(family="b",us=3,notify_after=[],wait_after=[1])],
                  queue_offsets=[0,1,2],queue_tiles=[0,1])
        self.assertEqual(replay(plan)["makespan_us"],9)
        self.assertAlmostEqual(analyze(plan)["sensitivity"][0]["saved_us"],.6)
        with self.assertRaises(ValueError):
            replay(dict(plan,queue_tiles=[1,0],queue_offsets=[0,2]))
        frozen=seal(self.root/"ticket.json","scope","id",dict(predicted_delta_us=-3),["a"])
        self.assertEqual(settle(frozen,dict(scope="other"))["status"],"incomparable")
        receipt=dict(scope="scope",proposal="id",endpoint="physical_schedule_us",unit="us",
                     verified=True,changes=1,delta_us=-2)
        self.assertTrue(settle(frozen,receipt)["sign_match"])
        rows=[dict(group=i,scope="scope",held_out=True,frozen_before_run=True,verified=True,
                   candidate_count=2,sim_gain=.1,base_gain=.01,noise=.02,exploration=True) for i in range(6)]
        self.assertEqual(gate(rows[:1],"scope")["mode"],"shadow")
        q=gate(rows,"scope")
        self.assertEqual(rank(["b","a"],["a"],q,1),["a","b"])
        self.assertEqual(rank(["b","a"],["a"],q,4),["b","a"])
        rows[1]["miss_increase"]=True
        self.assertEqual(gate(rows,"scope")["mode"],"advisory")

    def test_rollback(self):
        x=tx.Switch("ticket",1,"rebuild")
        with self.assertRaises(RuntimeError):
            x.advance("committed")
        for phase in ("drained","activated","reverting","restored"):
            x.advance(phase)
        self.assertEqual(x.record()["phase"],"restored")
        self.assertFalse(tx.unanimous(lambda row:False,"ticket","memory",True))
        self.assertFalse(tx.unanimous(lambda row:True,"ticket","memory",False))


if __name__=="__main__":
    unittest.main()
