"""Optional one-way progress for the pinned client. Absence never changes its output."""
import asyncio
import contextlib
import json
import os
import queue
import threading
import time
from pathlib import Path


class Progress:
    def __init__(self,phase,total):
        self.data=None
        self.next_slot=0
        self.thread=None
        self.queue=queue.Queue(maxsize=256)
        path=os.getenv("GLM_RSI_PROGRESS_FILE")
        if not path:
            return
        self.path=Path(path)
        self.data=dict(phase=phase,total=total,attempt=os.environ.get("NPU_POOL_ATTEMPT"),
                       reservation=os.environ.get("NPU_POOL_RESERVATION_ID"),
                       arm=os.environ.get("GLM_RSI_ARM"),role=os.environ.get("GLM_RSI_ROLE"))
        self.thread=threading.Thread(target=self._drain,daemon=True)
        self.thread.start()

    def _drain(self):
        try:
            with self.path.open("a",encoding="utf-8") as f:
                while True:
                    row=self.queue.get()
                    if row is None:
                        break
                    print(json.dumps(row,separators=(",",":")),file=f,flush=True)
        except OSError:
            return  # dashboard will label progress unknown; the official report wins

    def report(self,slot,success):
        if self.data:
            with contextlib.suppress(queue.Full):
                self.queue.put_nowait(dict(self.data,slot=slot,success=success,observed=time.time()))

    def close(self):
        if self.thread:
            with contextlib.suppress(queue.Full):
                self.queue.put_nowait(None)
            self.thread.join(timeout=0.3)

    def attach(self,task):
        # Warmup, startup and probe tasks have other coroutine identities.
        if not self.data or task is None:
            return
        coro=task.get_coro()
        if getattr(coro,"__name__","")!="limited_request_func":
            return
        self.next_slot+=1
        slot=self.next_slot
        def finished(done):
            good=(not done.cancelled() and done.exception() is None and
                  getattr(done.result(),"success",False) is True)
            self.report(slot,good)
        task.add_done_callback(finished)


@contextlib.contextmanager
def observe_official(functions,total):
    observer=Progress("measure",total)
    original=functions.get("openai")
    if observer.data and original:
        async def watched(*args,**kwargs):
            observer.attach(asyncio.current_task())
            return await original(*args,**kwargs)
        functions["openai"]=watched
    try:
        yield
    finally:
        if original:
            functions["openai"]=original
        observer.close()
