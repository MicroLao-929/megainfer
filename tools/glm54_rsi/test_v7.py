import unittest
import tempfile
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from tools.glm54_rsi.test_adaptive import spec,freeze,batch
from hybridrsi.evaluation import adaptive
from adapters.glm54 import segments
from graph_recipes import signature,Recipes
from official import read_report,select_cases,SCREEN

class V7(unittest.TestCase):
    def test_frozen_cases(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/"glm.jsonl").write_text("".join(str(i)+"\n" for i in range(16)))
            select_cases(root,4)
            self.assertEqual([int(x) for x in (root/"screen.jsonl").read_text().splitlines()],list(SCREEN))
            raw=dict(completed=4,failed=0,total_output_tokens=4096,output_lens=[1024]*4,
                     input_lens=[512,512,2048,2048],max_concurrency=1,ttfts=[.4]*4,
                     latencies=[20.86]*4,mean_tpot_ms=20,mean_ttft_ms=400)
            (root/"official.json").write_text(json.dumps(raw))
            self.assertAlmostEqual(read_report(root,SCREEN)["tpot_ms"]["mean"],20)
            with self.assertRaises(ValueError):read_report(root)
            (root/"screen.jsonl").write_text("bad")
            with self.assertRaises(ValueError):read_report(root,SCREEN)

    def test_rebuild_keeps_only_one_session(self):
        log="MK_WORKSPACE 2 allocate persistent 0 0 0\nMK_WORKSPACE 2 allocate recyclable 8192 81 0\n"
        with self.assertRaises(ValueError):batch.workspace_receipt(log,2,closed=True)
        log+=log.replace("allocate","release")
        self.assertEqual(batch.workspace_receipt(log,2,closed=True)["recyclable"],8192)
        with self.assertRaises(ValueError):batch.workspace_receipt(log.replace("81 0","81 1"),2,closed=True)
        with self.assertRaises(ValueError):batch.workspace_receipt(log,3,closed=True)

    def test_formal_pair_is_never_a_quick_screen(self):
        doc=adaptive.verify(spec(Path("/r"),n=1))
        part=dict(contract=freeze(dict(doc,screen=list(SCREEN))),candidate=1,final=False,
                  steps=[[0,"cold",False],[1,"cold",False]])
        batch.validate_steps(part)
        with self.assertRaises(ValueError):batch.validate_steps(dict(part,final=True))
        self.assertFalse(signature([b"unknown",b"source"]))
        self.assertLess(segments.estimate(SimpleNamespace(state={}),part["steps"],fast=True),36)

    def test_graph_probe_requires_return(self):
        doc=adaptive.verify(spec(Path("/r"),n=1))
        part=dict(contract=freeze(dict(doc,mode="resident",screen=list(SCREEN),graph_probe=True,rebuild=True)),
                  candidate=1,steps=[[i,"resident",False] for i in (0,1,0)])
        batch.validate_steps(part)
        with self.assertRaises(ValueError):batch.validate_steps(dict(part,steps=part["steps"][:2]))


from unittest.mock import patch
from tools.glm54_rsi.test_segments import Instance
from adapters.glm54 import search
from hybridrsi.store import get,atomic
from hybridrsi.history.measurement import round_measurement
import time


class LaneInstance(Instance):
    def __init__(self,home,doc,values,*,expand=True):
        super().__init__(home,doc,values)
        self.expand=expand
        self.config["elastic_screens"]=True
        self.hosts={}
        self.events=[]
        self._issued=0
    def snapshot(self,*args):return dict(remaining=60000)
    def admissible(self,*args,**kw):return self.expand
    def guard(self):pass
    def emit(self,*args):self.events.append(args)
    def ensure(self,label,minutes,argv,keep=0,only=None,lane=None):
        rid="r-"+label
        if rid not in self.requests:
            self._issued+=1
            host=only or ("second" if lane and lane["side"]==2 else "first")
            self.hosts[rid]=host
            self.requests[rid]=dict(id=rid,attempts=1,task_key=label,assigned_host=host,
                                  status="done",last_exit_code=0)
            atomic(self.home/"intents"/(label+".json"),dict(submission=label,reservation=rid,
                                                            request={"lane":lane}))
        return rid
    def follow(self,rid,*,on_running=None):
        if on_running:on_running(dict(self.requests[rid],status="running",started_at=time.time()),self.snapshot())
        return self.requests[rid]
    def attempts(self,rid):return [dict(host=self.hosts[rid],ended_at=73,exit_code=0,attempt=1)]
    def workspace(self,action,**kw):
        if action=="wire_references":return {str(i):"receipt" for i in kw["slots"]}
        if action!="segment_report":return super().workspace(action,**kw)
        part=kw["part"]
        host=self.hosts[kw["job"]["id"]]
        old=batch.check_environment
        with patch.object(batch,"check_environment",return_value=None):
            result=super().workspace(action,**kw)
        result["environment"]["host"]=host
        old(result["environment"],part)
        for r in result["rows"]:
            r["host"]=host
            if part["contract"].get("screen"):
                r.update(cases=list(SCREEN),short_ms=r["tpot_ms"],long_ms=r["tpot_ms"])
        return result


class Integration(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        stub=patch.object(search,"place",return_value="sealed")
        stub.start()
        self.addCleanup(stub.stop)

    def sample(self,values,hot=False,expand=True,n=2):
        raw=adaptive.verify(spec(self.root/"runs",n=n))
        doc=freeze(dict(raw,quick_gate=dict(version=1,reject_bp=250),mode="resident" if hot else "cold"))
        c=LaneInstance(self.root,doc,values,expand=expand)
        out,job=search.submit(c,doc,self.root,"batch-e00006",30)
        return out,c

    def test_parallel_and_serial_do_not_merge_different_hosts(self):
        out,c=self.sample([20,23,20,19,20,20])
        self.assertEqual(len(c.requests),3)
        self.assertEqual(out["lane_count"],2)
        self.assertEqual([r["host"] for r in out["items"][1]["rows"]],["second","second"])
        self.assertEqual([x["verdict"]["action"] for x in out["items"]],["rejected","rejected"])
        self.assertEqual(len(c.events),1)

    def test_no_capacity_no_side_job(self):
        out,c=self.sample([20,23,20,24],expand=False)
        self.assertEqual(len(c.requests),2)
        self.assertEqual(len(c.events),0)
        self.assertEqual(out["lane_count"],1)

    def test_two_screen_candidates_share_one_process(self):
        out,c=self.sample([20,23,20,24],hot=True)
        self.assertEqual(len(c.requests),1)
        self.assertEqual(len(out["items"]),2)
        self.assertEqual(out["items"][0]["rows"][0]["lease"],out["items"][1]["rows"][0]["lease"])

    def test_formal_uses_fresh_full_pairs_and_preserves_cross_lease_receipts(self):
        out,c=self.sample([20,19,20,19,19,20,15],n=1)
        item=out["items"][0]
        self.assertEqual(len(item["rows"]),4)
        self.assertTrue(all(not r.get("cases") for r in item["rows"]))
        self.assertEqual(len(item["parts"]),2)
        v=dict(item["verdict"],contract="adaptive-v1")
        sample=dict(rows=item["rows"],policy=c.doc["policy"],parts=item["parts"])
        self.assertTrue(round_measurement(v,sample)["performance_verified"])
        with self.assertRaises(ValueError):round_measurement(v,dict(sample,parts=None))
        self.assertLess(out["segments"][1]["request"]["minutes"],36)


class Timing(unittest.TestCase):
    def test_monotonic_boundaries_and_warmup(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            rows=[dict(started_ns=i*1000000000,events=[[i*1000000000+600000000,1]])
                  for i in range(1,22)]
            (path/"stream-0.jsonl").write_text("".join(json.dumps(x)+"\n" for x in rows))
            timing=batch.arm_timing(path,dict(start_ns=0,end_ns=22000000000),SCREEN)
            self.assertAlmostEqual(sum(timing.values()),22)
            self.assertEqual(timing["precision_seconds"],15.6)
            self.assertEqual(timing["measurement_seconds"],3.6)
            with self.assertRaises(ValueError):
                batch.arm_timing(path,dict(start_ns=9999999999,end_ns=22000000000),SCREEN)
