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
