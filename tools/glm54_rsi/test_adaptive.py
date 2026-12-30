"""CPU-only acceptance and lease replay tests. No client is invoked."""
import json
import os
import tempfile
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"3rdparty/HybridRSI"),str(ROOT/"benchmarks/glm54/full")]
from adapters.glm54 import admission, search, scope
from hybridrsi.evaluation.adaptive import policy, freeze
from hybridrsi.evaluation.paired import digest
from hybridrsi.store import atomic,get,Blocked
import batch
import importlib.util
s=importlib.util.spec_from_file_location("cursor",ROOT/"3rdparty/HybridInfer/hybridinfer/core/resident.py")
cursor=importlib.util.module_from_spec(s)
s.loader.exec_module(cursor)


def spec(root,misses=0,n=3):
    def item(i):
        return dict(source=str(i),repo="repo",bins="bins",plan="base",pins={".":str(i)},
                    binding=dict(variant={"python":"cat","queue":"base"},manifest="mh"))
    return freeze(dict(misses=misses,policy=policy(misses),mode="cold",commission=False,current=item(0),
        candidates=[item(i+1) for i in range(n)],gold="gold",deployment="env",shmem="share",artifacts="art",
        dataset="ds",out=str(root),observe=True))


class Tests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.path=Path(t.name)

    def test_cross_arm(self):
        c=cursor.ArmCursor()
        c.begin(1,3,9,1,"bound",9)
        self.assertEqual(c.record([(10,5),(11,4)]),0)
        c.begin(2,3,17,2,"bound",6)
        self.assertEqual(c.record([(18,3)]),1)
        for args in [(3,3,4,2,"bound",0),(3,3,18,2,"drift",0),(4,3,18,2,"bound",0),
                     (3,4,0,2,"bound",0)]:
            with self.assertRaises(ValueError):c.begin(*args)
        c.begin(3,4,9,3,"bound",9)
        with self.assertRaises(ValueError):c.record([(11,1)])

    def test_risk(self):
        def risk(name,old,new,**kw):
            return admission.risk(dict(edits=[dict(file=name,action="edit",old=old,new=new)],**kw))
        self.assertEqual(risk("infer/mtp.py","x = 1","x = 2"),"medium")
        self.assertEqual(risk("infer/mtp.py","x","pages.commit()"),"high")
        self.assertEqual(risk("mk/moe.py","x","y"),"high")
        self.assertEqual(risk("infer/rank.py","x = 1","x=1"),"low")
        self.assertEqual(risk("infer/rank.py","x = 1","x=1",members=["a","b"]),"high")
        trial=spec(self.path)["current"]
        proof=dict(scope="env",manifest="mh",queue="base",proof="ok")
        self.assertEqual(admission.qualify_mode("low",proof,trial,"env"),"reuse")
        self.assertEqual(admission.qualify_mode("medium",proof,trial,"env"),"delta")
        self.assertEqual(admission.qualify_mode("high",proof,trial,"env"),"full")
        self.assertEqual(admission.qualify_mode("low",proof,trial,"new"),"full")

    def test_cache(self):
        machine=dict(host="machine",complete=True,driver="1")
        a=dict(dataset="d",ttft_ms=200,fingerprint="a")
        old=dict(scope=digest(machine),native=dict(verified=True,role="native",host="machine",dataset="d",
                      timing_sha="file",ttft_ms=201),timing_sha="file",reference="a",a_ttft=201)
        self.assertTrue(admission.environment_compatible(old,machine,a))
        for key,value in [("host","second"),("complete",False),("driver","2")]:
            self.assertFalse(admission.environment_compatible(old,dict(machine,**{key:value}),a))
        self.assertFalse(admission.environment_compatible(old,machine,dict(a,ttft_ms=242)))
        self.assertFalse(batch.close_enough(old,220))
        self.assertTrue(batch.close_enough(old,201))
        self.assertFalse(admission.ttft_pass(dict(ttft_ms=225),old["native"]))

    def test_cost(self):
        self.assertLess(admission.estimate([{}],True),admission.estimate([{}],False))
        self.assertGreater(admission.estimate([{}]*3,True),admission.estimate([{}],True))
        self.assertGreater(admission.estimate([{}],True,baseline=True),admission.estimate([{}],True))
        self.assertGreater(admission.estimate([{}],True,rates={"request":[40]*3}),admission.estimate([{}],True))
        with self.assertRaises(ValueError):admission.estimate([{}]*4,True)

    def test_no_implicit_reuse(self):
        self.assertEqual(admission.descriptor(None,"base"),dict(python="cat",queue="base"))
        with self.assertRaises(ValueError):admission.descriptor('{"assembly":"other"}',"base")
        search.immutable(self.path/"locked.json",dict(phase=0))
        with self.assertRaises(Blocked):search.immutable(self.path/"locked.json",dict(phase=1))

    def exercise(self,values,expect,n=3):
        self.path=self.path/"runs"
        self.path.mkdir()
        cfg=spec(self.path,n=n)
        job=dict(id="res_test",attempts=1,assigned_host="cpu",status="done",last_exit_code=0)
        def arm(folder,gr,c,u,*args):
            i=u["sequence"]
            return dict(slot=u["slot"],role=u["role"],verified=True,mode="cold",host="cpu",dataset="ds",
                        timing_sha=str(i),measurement_id=str(i),lease="res_test:1",contract_id=c["contract_id"],
                        arm_id="id-"+str(i),ttft_ms=410,tpot_ms=values[i-1],plan="base",
                        build=dict(manifest="ok"),fingerprint=str(u["slot"]),start_ns=u["start_ns"],end_ns=u["end_ns"])
        def cold(cmd,**kw):
            folder=Path(cmd[4])/"set.1"/("native-tp8.1" if cmd[7]=="native" else "stream.1")
            folder.mkdir(parents=True)
        with patch.object(batch,"P",self.path.parent/"megainfer"),patch.dict(os.environ,NPU_POOL_HOST="cpu",NPU_POOL_RESERVATION_ID="res_test",NPU_POOL_ATTEMPT="1"), \
             patch.object(batch,"machine",return_value=dict(host="cpu",complete=False,protocol=batch.PROTOCOL,dataset="ds")), \
             patch.object(batch,"paths",return_value=[cfg["current"],*cfg["candidates"]]), \
             patch.object(batch,"arm_record",side_effect=arm),patch.object(batch.subprocess,"run",side_effect=cold):
            batch.execute(cfg)
            gr=batch.single(self.path,"set.*")
            result=batch.check_batch(cfg,gr,job)
            self.assertEqual([d["verdict"]["action"] for d in result["items"]],expect)
            units=get(gr/"units.json")
            self.assertEqual(len(units),len(values))
            units[-1]["start_ns"]=units[0]["start_ns"]
            atomic(gr/"units.json",units)
            with self.assertRaises(ValueError):batch.check_batch(cfg,gr,job)

    def test_stop_on_first(self):
        self.exercise([20,19.7,19.9,20,16],["provisional"])

    def test_second_wins(self):
        self.exercise([20,19.9,20,19.7,19.9,20,16],["deferred","provisional"])

    def test_early_exit_all(self):
        self.exercise([20,20.5,20,19.9,20,20.2],["rejected","deferred","rejected"])

    def test_third_pair(self):
        self.exercise([20,19.4,20.1,20,20,19.84,16],["provisional"],1)


if __name__=="__main__":
    unittest.main()
