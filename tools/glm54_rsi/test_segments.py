"""Offline tests at the boundary between provider receipts and GLM execution."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from tools.glm54_rsi.test_adaptive import spec,batch,atomic,get,freeze,digest
from hybridrsi.evaluation import adaptive
from hybridrsi.evaluation.paired import decide
from adapters.glm54 import search,segments


class Instance:
    cfg={}
    lifecycle=None
    prefix="test-"
    reserve=0
    def __init__(self,home,doc,values):
        self.home=home
        self.state=dict(best=doc["current"],anchor={"dataset":"ds"},round=4)
        self.doc=doc
        self.values=iter(values)
        self.root="fake"
        self.prefix="runs"
        self.config={**doc,"campaign":"sample","observe_progress":True}
        self.pool=self.bridge=self
        self.requests={}
        self.cache=None

    def admissible(self,*args):return False
    def save(self,*args,**kwargs):pass
    def ensure(self,label,minutes,argv,keep=0,only=None):
        rid="r-"+label
        if rid not in self.requests:
            assert only==("host" if self.requests else None)
            self.requests[rid]=dict(id=rid,attempts=1,task_key=label,assigned_host="host",
                                  status="done",last_exit_code=0)
            atomic(self.home/"intents"/(label+".json"),dict(submission=label,reservation=rid))
        return rid
    def follow(self,rid):return self.requests[rid]
    status=follow
    def attempts(self,rid):
        return [dict(host="host",ended_at=73,exit_code=0,attempt=1)]
    def set_path(self,rid):return rid

    def workspace(self,action,**kw):
        if action=="cached_native":return self.cache
        if action=="segment_anchor":
            self.cache=kw["item"]["anchor"]
            return {}
        assert action=="segment_report"
        part=kw["part"]
        doc=part["contract"]
        rid=kw["group"]
        env=dict(host="host",complete=True,image="test")
        batch.validate_steps(part)
        batch.check_environment(env,part)
        rows=[]
        for i,(slot,mode,native) in enumerate(part["steps"]):
            role="native" if native else "candidate" if slot else "incumbent"
            arm=rid+"-"+str(i)
            rows.append(dict(role=role,verified=True,lease=rid+":1",host="host",mode=mode,
                sequence=i+1,arm=arm,arm_id=arm,measurement_id="sample"+arm,contract_id=doc["contract_id"],
                fingerprint="native" if native else str(slot),queues=[slot],dataset="ds",
                plan="base",build={"manifest":"m"},tpot_ms=next(self.values),
                ttft_ms=10,timing_sha=digest(arm)))
        return dict(rows=rows,verified=True,group=rid,environment=env)


class Segments(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home=Path(tmp.name)
        self.doc=spec(self.home/"runs",n=1)
        published=patch.object(search,"place",return_value="sealed")
        published.start()
        self.addCleanup(published.stop)

    def search(self,values,*,pilot=False,hot=False):
        raw=adaptive.verify(self.doc)
        doc=freeze(dict(raw,commission=pilot,mode="resident" if hot else "cold"))
        c=Instance(self.home,doc,values)
        result,_=search.submit(c,doc,self.home,"run",100)
        return result,c

    def test_defer_does_not_request_any_more_time(self):
        out,c=self.search([20,19.9])
        self.assertEqual(out["items"][0]["verdict"]["action"],"deferred")
        self.assertEqual(len(c.requests),1)
        self.assertIsNone(c.cache)

    def test_two_passes_native_and_restart(self):
        values=[20,19,19,20,15]
        out,c=self.search(values)
        self.assertEqual(out["items"][0]["verdict"]["action"],"provisional")
        self.assertEqual(len(c.requests),3)
        self.assertTrue(c.cache)
        c.values=iter(values)
        again,_=search.submit(c,c.doc,self.home,"run",100)
        self.assertEqual(again,out)
        self.assertEqual(len(c.requests),3)
        self.assertTrue(all(x["request"]["minutes"]<40 for x in again["segments"]))

    def test_third_pair_is_on_demand(self):
        out,c=self.search([20,19,20.1,20,20,19,15],hot=True)
        self.assertEqual(out["items"][0]["verdict"]["pairs"],3)
        self.assertEqual(len(c.requests),4)

    def test_commission_resident_sequence_is_indivisible(self):
        out,c=self.search([20,19,20,19,19,20,15],pilot=True,hot=True)
        self.assertEqual(len(c.requests),4)
        self.assertEqual(len(set(x["lease"] for x in out["items"][0]["rows"])),1)
        self.assertEqual(out["items"][0]["verdict"]["action"],"commission")

    def test_pilot_drift_denies_bootstrap(self):
        with self.assertRaisesRegex(ValueError,"drift"):
            self.search([20,19,13,19,19,13],pilot=True,hot=True)

    def test_final_three_unbroken_pairs(self):
        c=Instance(self.home,self.doc,[20,9,9,20,20,9])
        trial=[("native",c.state["best"]),("candidate",c.state["best"])]
        out,r=segments.review(c,"final",trial+trial[::-1]+trial,0,self.home)
        self.assertEqual(len(c.requests),3)
        self.assertTrue(decide([(r[0],r[1]),(r[3],r[2]),(r[4],r[5])],r[0],0,
                              final=True,parts=out["segments"])["reached"])

    def test_reject_partial_and_reordered_hot_control(self):
        doc=freeze(dict(adaptive.verify(self.doc),commission=True,mode="resident"))
        for pattern in ["AB","BA","ABA","ABAB"]:
            with self.assertRaises(ValueError):
                batch.validate_steps(dict(contract=doc,candidate=1,
                                     steps=[[int(x=="B"),"resident",False] for x in pattern]))

    def test_execute_and_replay_signed_segment_on_cpu(self):
        root=self.home/"runs"
        part=dict(contract=self.doc,candidate=1,steps=[[0,"cold",False],[1,"cold",False]],
                  name="p1",environment=None)
        def cold(cmd,**kw):
            (Path(cmd[4])/"set.1"/"stream.1").mkdir(parents=True)
        def record(folder,group,doc,unit,prior):
            return dict(measurement_id=str(folder),role=unit["role"],tpot_ms=20)
        job=dict(id="r",attempts=1,assigned_host="host",status="done",last_exit_code=0)
        with patch.object(batch,"P",self.home/"megainfer"),patch.dict(os.environ,
             NPU_POOL_HOST="host",NPU_POOL_RESERVATION_ID="r",NPU_POOL_ATTEMPT="1"), \
             patch.object(batch,"paths",return_value=[self.doc["current"],*self.doc["candidates"]]), \
             patch.object(batch,"machine",return_value=dict(host="host",complete=True,protocol=batch.PROTOCOL,dataset="ds")), \
             patch.object(batch,"arm_record",side_effect=record),patch.object(batch.subprocess,"run",side_effect=cold):
            batch.execute(part)
            group=batch.single(root,"set.*")
            self.assertTrue(batch.check_segment(part,group,job)["verified"])
            with self.assertRaises(ValueError):batch.check_batch(self.doc,group,job)
            units=get(group/"units.json")
            atomic(group/"units.json",units[:1])
            with self.assertRaises(ValueError):batch.check_segment(part,group,job)


    def test_admission_forecast_never_uses_an_old_snapshot(self):
        import io,json
        from unittest.mock import Mock
        from adapters.resources.ascend import Pool
        pool=Pool.__new__(Pool)
        pool.project="test"
        pool.prefix="test-"
        pool.preflight=Mock()
        def response(**data):return io.BytesIO(json.dumps(data).encode())
        with patch("adapters.resources.ascend.time.time",return_value=100), \
             patch("adapters.resources.ascend.urllib.request.build_opener") as build:
            op=build.return_value
            for age,status,expected in [(31,"apply",None),(1,"apply",True),(1,"wait",False)]:
                op.open.side_effect=[response(time=100-age),response(arch="A5",action=status,admitted=["host"])]
                self.assertIs(pool.admissible("plan",36,"host"),expected)
                url=op.open.call_args.args[0]
                self.assertIn("expected_minutes=36",url)
                self.assertIn("only=host",url)
                self.assertIn("project=test",url)


    def test_pilot_local_cursor_starts_after_two_cold_controls(self):
        cfg=freeze(dict(adaptive.verify(self.doc),commission=True,mode="resident"))
        calls=[]
        class Service:
            def __init__(self,doc,group):
                self.root=group/"live"/"set.1"/"stream.1"
            def measure(self,local,slot,precision,*,progress_sequence):
                calls.append((local,progress_sequence,slot,precision))
                path=self.root/f"arm-{local:02d}"
                path.mkdir(parents=True)
                return path
            def close(self):pass
        def cold(cmd,**kw):
            output="native-tp8.1" if cmd[7]=="native" else "stream.1"
            (Path(cmd[4])/"set.1"/output).mkdir(parents=True)
        def record(folder,group,doc,unit,prior):
            i=unit["sequence"]
            return dict(arm_id=str(i),measurement_id=str(folder),role=unit["role"],tpot_ms=20,
                        host="host",lease="run:1",dataset="ds",mode=unit["mode"],verified=True,
                        plan="base",contract_id=cfg["contract_id"],fingerprint=str(unit["slot"]),
                        queues=[],build={"manifest":"m"},ttft_ms=10,timing_sha=str(i))
        with patch.object(batch,"P",self.home/"megainfer"),patch.dict(os.environ,
             NPU_POOL_HOST="host",NPU_POOL_RESERVATION_ID="run",NPU_POOL_ATTEMPT="1"), \
             patch.object(batch,"paths",return_value=[cfg["current"],*cfg["candidates"]]), \
             patch.object(batch,"machine",return_value=dict(host="host",complete=True,protocol=batch.PROTOCOL,dataset="ds")), \
             patch.object(batch,"Resident",Service),patch.object(batch,"arm_record",side_effect=record), \
             patch.object(batch.subprocess,"run",side_effect=cold):
            batch.execute(cfg)
            self.assertEqual(calls,[(1,3,0,True),(2,4,1,True),(3,5,1,False),(4,6,0,False)])
            group=batch.single(Path(cfg["out"]),"set.*")
            job=dict(id="run",attempts=1,status="done",last_exit_code=0,assigned_host="host")
            self.assertTrue(batch.check_batch(cfg,group,job)["verified"])
            units=get(group/"units.json")
            units[2]["resident_sequence"]=3
            atomic(group/"units.json",units)
            with self.assertRaisesRegex(ValueError,"non-contiguous resident arm"):
                batch.check_batch(cfg,group,job)


    def test_catalog_and_read_sources_survive_anchor_dispatch(self):
        ws=batch.ws
        source=self.home/"kernel.py"
        source.write_text("source")
        args=dict(dest=str(self.home),pins={".":"test"})
        with patch.object(ws,"where",return_value=self.home), \
             patch.object(ws,"revisions",return_value=args["pins"]), \
             patch.object(ws.scope,"catalog",return_value=["kernel.py"]), \
             patch.object(ws.scope,"location",return_value=source):
            files=ws.main(dict(args,action="catalog"))
            self.assertEqual(files,["kernel.py"])
            data=ws.main(dict(args,action="read_sources",files=files))
            self.assertEqual(data["kernel.py"]["content"],"source")
