"""Official vLLM CLI using direct loopback transport.

aiohttp trust_env spawns a proxy resolver thread even for literal loopback
addresses. Avoid that thread on this AArch64 build. No dataset, requests,
times, counters, or benchmark functions are patched.
"""
import sys
from urllib.parse import urlsplit
import aiohttp
from vllm.entrypoints.cli.main import main


def run():
    if sys.argv[1:3]!=["bench","serve"] or urlsplit(sys.argv[sys.argv.index("--base-url")+1]).hostname!="127.0.0.1":
        raise ValueError("only the loopback benchmark may use this launcher")
    original=aiohttp.ClientSession.__init__
    def direct(self,*args,**kwargs):
        kwargs["trust_env"]=False
        original(self,*args,**kwargs)
    aiohttp.ClientSession.__init__=direct
    try:
        import os
        if os.environ.get("GLM_RSI_PROGRESS_FILE"):
            from progress import observe_official
            from vllm.benchmarks.lib.endpoint_request_func import ASYNC_REQUEST_FUNCS
            total=int(sys.argv[sys.argv.index("--num-prompts")+1])
            with observe_official(ASYNC_REQUEST_FUNCS,total):
                main()
        else:
            main()
    finally:
        aiohttp.ClientSession.__init__=original


if __name__=="__main__":
    run()
