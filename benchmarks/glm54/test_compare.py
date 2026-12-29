import json
import tempfile
import unittest
from pathlib import Path

from compare import compare, digest, validate_rounds


class Parity(unittest.TestCase):
    def test_acceptance(self):
        self.assertEqual(validate_rounds({"rounds":[[9,7,0,1],[10,7,3,4],[14,7,7,1]]},9,7,7),10)
        for t in ([[9,7,2,3]], [[9,7,0,1],[9,7,6,5]], [[9,7,7,7]], [[9,8,0,1]]):
            with self.assertRaises(ValueError):
                validate_rounds({"rounds":t},9,7,7)

    def test_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            (path/"complete").touch()
            (path/"command.sh").write_text("--tensor-parallel-size 8 --data-parallel-size 1 --enable-expert-parallel")
            prompts=[[i]*n for i,n in enumerate([512]*8+[2048]*8)]
            (path/"inputs.json").write_text(json.dumps(prompts))
            gold=[dict(input_digest=digest(p), ids=[42]*1024) for p in prompts]
            (path/"c1.json").write_text(json.dumps(gold))
            for r in range(8):
                rows=[dict(rank=r, index=i, token_ids=ref["ids"], input_digest=ref["input_digest"],
                           topology="tp8-dp1-ep8", dp=0, mtp=0, rounds=[]) for i,ref in enumerate(gold)]
                (path/f"rank-{r}.jsonl").write_text("\n".join(map(json.dumps,rows)))
            report=compare(path,path,0)
            self.assertTrue(report["token_parity"])
            self.assertEqual(report["total"],16384)
            manifest = path/"mk-binaries.sha256"
            manifest.touch()
            with self.assertRaisesRegex(ValueError, "direct inference"):
                compare(path, path, 0)
            manifest.unlink()
            rank = path/"rank-6.jsonl"
            original = rank.read_text()
            for key in ("mk", "target_end"):
                with self.subTest(key=key):
                    rows = list(map(json.loads, original.splitlines()))
                    rows[-1][key] = 106
                    rank.write_text("\n".join(map(json.dumps, rows)))
                    with self.assertRaisesRegex(ValueError, "direct inference"):
                        compare(path, path, 0)
            rank.write_text(original)
            gold[7]["ids"][-1]=91
            (path/"c1.json").write_text(json.dumps(gold))
            bad=compare(path,path,0)
            self.assertEqual(bad["matched"],16383)
            self.assertEqual(bad["mismatches"][0]["first_token"],1024)
            (path/"rank-6.jsonl").write_text("")
            with self.assertRaises(ValueError):
                compare(path,path,0)

    def test_1k_workload(self):
        from workload import OUTPUT_TOKENS, check_reference, stage_text
        self.assertEqual(OUTPUT_TOKENS, 1024)
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            path = Path(tmp)
            original = path / "archived.jsonl"
            original.write_text(json.dumps(dict(prompt="hello", output_tokens=128)))
            stage_text(original, path/"glm.jsonl")
            self.assertEqual(json.loads(original.read_text())["output_tokens"], 128)
            self.assertEqual(json.loads((path/"glm.jsonl").read_text())["output_tokens"], 1024)
            (path/"complete").touch()
            for n in (128, 1023, 1025, 1024):
                (path/"c1.json").write_text(json.dumps([dict(ids=[9]*n)]*16))
                if n == 1024:
                    check_reference(path)
                else:
                    with self.assertRaises(ValueError):
                        check_reference(path)
        trace = [[2048+i, 7, 7, min(8,1023-i)] for i in range(0,1023,8)]
        self.assertEqual(validate_rounds({"rounds":trace},2048,1024,7),128 * 7)
