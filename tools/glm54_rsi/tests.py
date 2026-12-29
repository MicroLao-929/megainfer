"""Host-only regressions. No SSH, inference or pool submissions."""
import os
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch
from budget import Pool, charge, atomic, Blocked, Exhausted, get
from workspace import review_patch


class BudgetTest(unittest.TestCase):
    def test_attempt_ledger(self):
        r=dict(exit_code=77,attempt=1,reservation_id="R",lease_id="L",started_at=100,
               ended_at=130,runtime_s=30,outcome="retry")
        b=dict(r,attempt=2,lease_id="B",runtime_s=None,ended_at=None,outcome="running",started_at=140)
        self.assertEqual(charge([r,r,dict(r,exit_code=75),b],200),90)
        with self.assertRaises(Blocked):charge([r,dict(r,runtime_s=23)],200)
        with self.assertRaises(Blocked):charge([dict(r,runtime_s=None)],200)

    def test_reconnect_and_exhaustion(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            db=p/".npu-pool"/"observations.sqlite3"
            db.parent.mkdir()
            conn=sqlite3.connect(db)
            conn.executescript("""create table reservations (id,task_key,status,assigned_host,attempts,
                started_at,finished_at,last_outcome,last_exit_code,stop_at_epoch,project);
                create table runs(reservation_id,attempt,lease_id,task_key,host,started_at,ended_at,
                    runtime_s,outcome,exit_code,project);
                insert into reservations values ('R','x-one','done','cpu',1,10,90,'done',0,100,'abc');
                insert into runs values ('R',1,'L','x-one','cpu',10,90,80,'done',0,'abc');""")
            cfg=dict(pool=str(p/"scripts/client.ps1"),project="abc",campaign="x",
                     budget_seconds=300,run="/share/runs/abc")
            argv=["bash","/share/run.sh"]
            atomic(p/"intents/one.json",dict(request=dict(key="x-one",minutes=3,argv=argv)))
            pool=Pool(p,cfg)
            with patch("budget.subprocess.run",side_effect=AssertionError("unexpected dispatch")):
                self.assertEqual(pool.ensure("one",3,argv),"R")
                self.assertEqual(pool.follow("R")["last_exit_code"],0)
                with self.assertRaises(Exhausted):pool.ensure("two",3,argv)
                with self.assertRaises(Blocked):pool.ensure("one",4,argv)
                self.assertEqual(pool.snapshot()["remaining"],220)
                conn.execute("delete from runs")
                conn.commit()
                with self.assertRaises(Blocked):pool.snapshot()
            conn.close()

    def test_reject_unauthorized_change(self):
        old="def f(x):\n    return x + 1\n"
        patch1=dict(file="infer/mtp.py",old="return x + 1",new="return x + 2")
        self.assertIn("+ 2",review_patch(old,patch1))
        for new in ("return x.clone()", "return open('log')","return x.copy_(x)","return f.__call__(x)"):
            with self.assertRaises(ValueError):review_patch(old,dict(patch1,new=new))

class RecoveryTest(unittest.TestCase):
    def test_versioned_recovery_preserves_the_original_tree(self):
        import subprocess
        import workspace
        def run(*args):
            subprocess.run(args,check=True,capture_output=True)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"seed"
            root.mkdir()
            run("git","init","--quiet",str(root))
            run("git","-C",str(root),"config","user.email","test@example.invalid")
            run("git","-C",str(root),"config","user.name","Test")
            (root/"a").write_text("a")
            run("git","-C",str(root),"add","a")
            run("git","-C",str(root),"commit","-qm","A")
            with patch.object(workspace,"MAIN",root),patch.object(workspace,"REPOS",(".",)):
                pins=workspace.revisions(root)
                dest=root.parent/"worktrees"/"candidate"
                created=workspace.detached_workspace(root,dest,pins,"rsi-test")
                self.assertEqual(created,workspace.detached_workspace(root,dest,pins,"rsi-test"))
                (dest/"a").write_text("b")
                self.assertEqual((root/"a").read_text(),"a")
                with self.assertRaises(ValueError):workspace.detached_workspace(root,dest,pins,"rsi-test")

    def test_screen_rejection_and_transport_exceptions(self):
        from controller import rejected_trial
        task=dict(status='failed',last_exit_code=1)
        log="ARM stream /candidate /bin base\nValueError: glm54_shared_add coverage None != 103"
        self.assertIn("rejected",rejected_trial(task,"candidate","/candidate",log))
        self.assertIsNone(rejected_trial(task,"candidate","/other",log))
        self.assertIsNone(rejected_trial(task,"incumbent","/candidate",log))
        self.assertIsNone(rejected_trial(dict(task,status="cancelled"),"candidate","/candidate",log))
        self.assertIsNone(rejected_trial(task,"candidate","/candidate","ARM stream /candidate /bin base\nconnection failed"))
        self.assertIn("rejected",rejected_trial(task,"candidate","/candidate","ARM stream /candidate /bin base\nGLM54_PRECISION_REJECT [{}]"))

    def test_json_receipts(self):
        import controller
        with tempfile.TemporaryDirectory() as tmp:
            home=Path(tmp)
            atomic(home/"configuration.json",dict(project="project",campaign="test",
                    checkout="/owner/project",pool="mock/scripts/c",budget_seconds=172800,
                    cpu_reader="127.0.0.1",share="/owner",container="test",run="/owner/runs/test"))
            c=controller.Campaign(home)
            c.save("ready",best={"pins":{".":"parent"}},noise=.01,round=5)
            c=controller.Campaign(home)
            self.assertEqual(c.state["round"],5)
            self.assertEqual(c.state["best"]["pins"]["."],"parent")
            c.record(6,dict(identity="rejected"),dict(promote=False,reason="unit"))
            again=controller.Campaign(home)
            self.assertEqual((again.state["best"],again.state["round"]),({"pins":{".":"parent"}},6))
            self.assertEqual(again.state["seen"],["rejected"])


if __name__=="__main__":unittest.main()
