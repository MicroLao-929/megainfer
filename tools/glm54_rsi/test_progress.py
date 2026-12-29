"""Real callbacks with local fake outputs; no accelerator, network or vLLM import."""
import asyncio
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

file=Path(__file__).resolve().parents[2]/"benchmarks/glm54/progress.py"
spec=importlib.util.spec_from_file_location("bench_progress",file)
progress=importlib.util.module_from_spec(spec)
spec.loader.exec_module(progress)


class ProgressCases(unittest.TestCase):
    def test_only_formal_completed_tasks(self):
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/"stream"
            async def call():
                return SimpleNamespace(success=True)
            functions={"openai":call}
            async def warmup_limited_request_func():
                return await functions["openai"]()
            async def limited_request_func():
                return await functions["openai"]()
            async def run():
                with progress.observe_official(functions,16):
                    await asyncio.create_task(warmup_limited_request_func())
                    await asyncio.gather(*[limited_request_func() for _ in range(16)])
            with patch.dict(os.environ,GLM_RSI_PROGRESS_FILE=str(f),GLM_RSI_ARM="2",
                            NPU_POOL_RESERVATION_ID="mock",NPU_POOL_ATTEMPT="1"):
                asyncio.run(run())
            self.assertIs(functions["openai"],call)
            events=list(map(json.loads,f.read_text().splitlines()))
            self.assertEqual([e['slot'] for e in events],list(range(1,17)))
            self.assertTrue(all(e["success"] and e["phase"]=="measure" for e in events))

    def test_telemetry_optional(self):
        async def func():return 11
        functions={"openai":func}
        with patch.dict(os.environ,GLM_RSI_PROGRESS_FILE=""):
            with progress.observe_official(functions,2):
                self.assertIs(functions["openai"],func)
                self.assertEqual(asyncio.run(func()),11)


if __name__=="__main__":
    unittest.main()
